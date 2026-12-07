# 950DT 双相机 π0.5 的 SigLIP 与 Gemma Attention

沿用 `FLASHRT_NPU_FUSED_OPS=1`。更新后重新执行 `bash scripts/npu/build_950.sh`。本次只替换视觉编码的 27 次 Attention 和 Gemma 前缀的 17 次 Attention。动作专家仍使用 13 核三缓冲。

## 实现

| 模块 | 输入与计算 | 输出 |
|---|---|---|
| [SigLIP](../../../csrc/npu/kernels/vision_fa_950.cpp) | Q、K、V 均为 [2,256,1280]。每个相机的 16 个头独立计算，头宽由 72 补至 80，缩放仍为 1/√72 | [2,256,1280] |
| [Gemma](../../../csrc/npu/kernels/prefix_fa_950.cpp) | Q 为 [L,2048]，K、V 各为 [L,256]。8 个 Q 头共享同一份 KV，按 1/√256 缩放。前 17 层做 Attention，第 18 层只提供 KV | [L,2048] |

- SigLIP 将 2 个相机 × 16 个头分给 32 个 Cube 核。每核把同一头的 K/V 留在片上，分两次处理各 128 行 Q。两个配对 Vector 核分别计算 64 行的 Softmax 和输出归一化。
- Gemma 将位置和 Q 头展平为 8L 行，按 96 行分块，与 SigLIP 共用[向量 Softmax](../../../csrc/npu/kernels/fa_dn_950.h)。

[图捕获时的分派](../../../flash_rt/npu/models/pi05/attention.py)检查形状、头数、缩放、类型和连续布局。Gemma 支持 L=513～768，读取真实前缀，排除后续动作和缓存空行。三相机视觉输入、超出范围的长度等继续使用 CANN。关闭总开关仍走原路径。

## Gemma 性能复测

共享 4 号卡，Ascend 950DT 9582，CANN 9.2.2，BF16。每轮交替回放自研与 CANN 两张图，17 层使用各自的输入。下表是 60 轮中每次调用的中位数。L=666 时，[初版](measurements/initial/micro.json)为 34.31 μs，同轮 CANN 为 30.47 μs。[新版](measurements/micro.json)较同轮 CANN 节省 42.1%。

| 前缀长度 | CANN μs | 新版 μs |
|---:|---:|---:|
| 664 | 30.88 | 17.81 |
| 665 | 31.07 | 17.86 |
| 666 | 31.27 | 18.11 |
| 667 | 30.97 | 17.93 |
| 668 | 30.96 | 17.79 |

[全部长度](measurements/lengths.csv)另测每种 20 轮，256/256 种长度的新版中位数更低。所有长度均逐位对齐。复测入口见[单算子脚本](profile/README.md)。

### 为什么初版慢

长度 666 时的 msprof op 数据如下，每项取 5 次采样的中位数。Vector 时间按 64 个物理核折算，即每个任务块的平均计算时间乘以活跃任务块数再除以 64。各流水可重叠。GM 计数包含命中 L2 的访问。

| 内核 | 任务 μs | Cube 任务块数 | 每物理 Vector 核计算 μs | GM 读 KiB | GM 写 KiB |
|---|---:|---:|---:|---:|---:|
| [初版](measurements/initial/native.json) | 35.49 | 84 | 19.52 | 58671 | 2664 |
| [CANN](measurements/cann.json) | 31.61 | 32 | 6.68 | 67056 | 39528 |
| [新版](measurements/native.json) | 18.85 | 32 | 6.57 | 39984 | 2664 |

初版每块处理 64 行 Q。5328 行需要 84 个任务块，在 32 个 Cube 核上分三轮执行。Softmax 先保存 FP32 指数，再用 Gather 按列收集分母，Vector 开销较高。新版做了以下调整。

1. 参考 CANN 的 [DN 布局与 Cube 分块](https://gitcode.com/cann/ops-transformer/blob/781ef9869c60cd2b1f0d4c61f36df9c30da4ef06/attention/fused_infer_attention_score/op_kernel/arch35/flash_attention_noquant_block_cube_fused_infer.h)，计算 KQᵀ。每个 Vector 通道沿同一个查询累加，生成概率时同步计算分母，保留原有 FP32 求和顺序和 BF16 舍入。
2. 每块处理 96 行 Q，两个配对 Vector 核各处理 48 行。56 个查询块分给 32 个 Cube 核，24 个核各做两块，8 个核各做一块。参考 CANN 的[跨块流水](https://gitcode.com/cann/ops-transformer/blob/781ef9869c60cd2b1f0d4c61f36df9c30da4ef06/attention/fused_infer_attention_score/op_kernel/arch35/flash_attention_noquant_kernel_infer.h)，在上一块 PV 收尾时启动下一块 KQᵀ。每行完整归约，不使用 FlashDecode。
3. KV 每块 128 行。末块有效行数不超过 32 时，仅计算 32 行。L=666 时末块有 26 行，额外 6 行参与屏蔽。PV 中间结果和 FP32 累加留在片上。GM 只写最终输出的 2664 KiB。

本机 CANN 的 tiling key 为 132384257。参考仓库版本为 781ef9869，采用其布局与流水思路，内核在 FlashRT 中独立实现。

## 整图对照

共享 7 号卡，B=1，双相机，50 步动作，10 轮去噪。每轮预热后交替回放同一段 214 帧观测，交换首个执行版本。单独替换 Gemma 的一轮中，两边都使用自研 SigLIP。三轮的原始动作与最终动作均逐字节一致。

| 对照范围 | 整图中位数 ms | 整图 P95 ms | 新版更快 |
|---|---:|---:|---:|
| [仅 Gemma](measurements/gemma.json) | 16.485 → 16.255 | 16.502 → 16.299 | 214/214 |
| [SigLIP 和 Gemma](measurements/paired.json) | 16.564 → 16.254 | 16.598 → 16.275 | 214/214 |
| [SigLIP 和 Gemma 逆序](measurements/reverse.json) | 16.568 → 16.257 | 16.598 → 16.275 | 214/214 |

仅替换 Gemma 时，第 23 帧独立 trace 中 17 次 Gemma Attention 从 0.5237 降到 0.2890 ms。两项一起替换时，44 次 Attention 从 0.8348 降到 0.4861 ms。[整图清单](measurements/inventory.csv)仍为 1353 次自研调用。[逐算子明细](measurements/operators.csv)按内核符号区分 25 种实现，记录调用次数、平均耗时、累计耗时及其占比。[初版整图结果](measurements/initial/paired.json)单独保留。

[独立加载](measurements/serving.json)后的连续观测推理包含分词和图外处理，预热后中位数 16.921 ms，P95 为 17.034 ms。未计入仿真与渲染。

[单算子校验](check.py)禁止回退，逐位对比 CANN，覆盖全部支持的前缀长度、缓存尾部、视觉头填充、双相机隔离与正负舍入中点。另用三个合成三相机观测检查回退路径，开关两侧输出一致。独立加载后的 token、动作和第 23 帧原始输出文件也与仓内基线逐字节相同。未测仿真成功率。

## 复现

从仓库根目录执行，沿用[基线环境与数据](../README.md)，选择可用卡并设置权重路径。

```bash
export PYTHONPATH="$PWD:$PYTHONPATH" FLASHRT_NPU_FUSED_OPS=1
export FLASH_RT_PALIGEMMA_TOKENIZER="$FLASH_RT_PI05_CKPT/paligemma_tokenizer.model"
D=benchmarks/pi05_950
R=$(mktemp -d)
args=(--checkpoint "$FLASH_RT_PI05_CKPT" --data "$D/runtime/data")
bash scripts/npu/build_950.sh
python "$D/prefill_fa/check.py"
python "$D/paired_fusions.py" gemma_fa "${args[@]}" --out "$R/gemma"
python "$D/paired_fusions.py" prefill "${args[@]}" --out "$R/paired"
python "$D/paired_fusions.py" prefill "${args[@]}" --new-first --out "$R/reverse"
python "$D/measure.py" --horizon 50 "${args[@]}" --out "$R/serving" --profile "$R/serving/trace"
python "$D/cann_inventory.py" "$R/serving/trace"
for f in tokens.json actions.npy raw_reference.npy; do
    cmp "$D/baseline/$f" "$R/serving/$f"
done
python "$D/check_three_views.py" "${args[@]}"
```
