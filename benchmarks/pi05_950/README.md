# π0.5 在昇腾 950DT 上的推理测量

**当前主测为 [M=10 动作专家](m10/README.md)**。单卡 950DT，双相机，BF16，每次预测 10 个动作，去噪 10 轮。两个 10 分别由 `action_horizon` 和 `num_steps` 控制。主测脚本 `measure.py` 和 `fixed_prompt/check.py` 默认使用 M=10。复现下方历史 M=50 结果请传 `--horizon 50`。

[多请求调度与并发实测](scheduling/README.md)比较串行、按截止时间排序和动作专家组批，包含 12 种到达负载与多线程对照。

[固定文本分桶与自研 Attention](fixed_prompt/README.md)记录了分离和 Mega 两种构建下的精度、捕图和回放耗时。

[Gemma 单层并行与权重复用](gemma_block/reuse/README.md)包含最新的整图、逐核和分项实测。

[Gemma GateUp 三缓冲与跨阶段预取](encoder_gu/pipeline/README.md)记录了三缓冲版本的整图、单层和硬件计数对照。

[Gemma 单层 MegaKernel 对照](gemma_block/README.md)记录了编译宏、逐层耗时和精度验证。默认保留分离实现。

**[默认双相机整图与 Attention 对照实测](prefill_fa/README.md)**。50 步动作、前缀长度 666 的实测图共 1353 次自研内核调用。此前的[动作专家 FA](action_fa/README.md)和[非 Attention 融合](cann_plan.md)保留各阶段的历史结果。

## M=50 历史基线

2026-12-04，单卡 7，B=1，BF16，双相机，10 轮去噪，输出 50×7。PyTorch 2.10.0、torch-npu 2.10.0.post7、CANN 9.2.2。启动前 7 号卡无运行进程，整机有其他负载。

**对照版本**为上游 `33be2af6` 加[既有 950DT 兼容补丁快照](baseline/compat.patch.gz)。原版启动时找不到 910B4 专用库，[错误记录](baseline/upstream.log)和[硬件检查](../../flash_rt/npu/core/abi.py#L31)说明了适配原因。兼容路径使用 CANN Attention 和已有张量操作，传递 50 步预测长度，按权重配置还原动作。未新增分词器常驻、图预热、长度合并或融合算子。以下数据均在本目录代码上重新测量。

后续实验见[分词器常驻](tokenizer/README.md)、[门控残差与 AdaRMSNorm 融合](gated_ada/README.md)、[动作专家 QKV、RoPE 与 KV 写入融合](decoder_rope/README.md)、[观测 QKV 投影与前缀写入](encoder_qkv/README.md)和[观测 QKV 的 Cube 与 Vector 并行](encoder_cv/README.md)。

当前 950DT 的 π0.5 BF16 推理只使用一个融合开关。启用时设置 `FLASHRT_NPU_FUSED_OPS=1`，默认值为 `0`。切换后重新加载模型。各阶段报告保留当时的对照数据，[整组融合复测](#整组融合复测)记录了加入 Gate 和 Up 融合之前的结果。

[观测编码器 Gate、Up 与 GeGLU 融合](encoder_gu/README.md)已纳入总开关。重新编译 950 库并加载模型后生效。第 23 帧的内核数由 2211 降至 2160。

[动作专家四种矩阵乘基线](action_mm/README.md)对照了模型内耗时、轮换权重和单算子 msprof，并分析 Down 的 Stream-K 分段归约。[Down 静态算子](action_mm/down/README.md)已接入长度 50 的融合路径。[动作专家 Gate+Up 与 GeGLU 融合](action_mm/gate_up/README.md)进一步将整图内核数从 2160 降至 1980。[联合 Gated AdaRMSNorm 和 Gate+Up](action_mm/ada_gu/README.md)后降至 1800。[动作专家 QKV、RoPE 和 KV 写入融合](action_mm/qkv/README.md)后降至 1620。[动作专家 O 投影](action_mm/out/README.md)再替换 180 次 CANN 矩阵乘，内核总数保持 1620。[PaliGemma Down 与残差融合](encoder_down/README.md)进一步降至 1603。[PaliGemma O 投影、残差和 RMSNorm 融合](encoder_out/README.md)后降至 1586。完整结果见[非 Attention 算子替换清单](cann_plan.md)。

## 历史基线（M=50，分词缓存和算子融合前）

当前算子优化请对照 [M=10 的同卡配对结果](m10/README.md)，分开报告图外输入准备和设备回放。下表保留早期框架耗时与算子耗时，便于追溯。第一次遇到新长度时的等待单列。P95 表示约 95% 的调用在该时间内完成。

| 输入场景 | 次数 | predict 中位数 | predict P95 | 最慢一次 | 图回放中位数 | 新捕图 | 加载分词器 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 按时间顺序回放 214 帧，首次遍历 | 214 | 152.60 ms | 178.00 ms | 1756.92 ms | 33.16 ms | 5 | 214 |
| 同样的 214 帧再遍历一次，图已就绪 | 214 | 154.77 ms | 161.37 ms | 168.64 ms | 33.16 ms | 0 | 214 |
| 切回第 0 帧后连续使用相同输入 | 100 | 33.44 ms | 33.58 ms | 158.32 ms | 33.11 ms | 0 | 1 |

- **分词。** 第二遍累计耗时 33.00 秒，其中整个分词调用占 25.58 秒，约 77.5%。单次分词中位数 120.05 ms，其中加载函数本身中位数 75.59 ms。两者嵌套。固定输入只有切回第 0 帧时重新分词，之后 99 次直接跳过。
- **图复用。** 当前代码已经按精确文本长度复用图。首次遍历遇到 152–156 共五种长度，捕图合计 3.92 秒。首次请求 1756.92 ms，其中捕图 1418.00 ms。模型加载另耗时 15.61 秒。后续考察预热时应同时记录启动成本和首次未命中延迟。
- **计时范围。** 同步调用 `model.predict`，包括提示词处理、必要的捕图、数据传输、执行和返回动作。输入为预解码的 224×224 RGB 双视图、已归一化状态和指令。未计仿真、渲染、解码、网络或排队。使用 LIBERO 录制轨迹，未测闭环任务成功率、RLinf 或多请求吞吐。

[逐请求记录](baseline/requests.csv) · [汇总与环境](baseline/summary.json) · [测试脚本](measure.py)

## 算子融合的对照

计时结束后单独采集第 23 帧（从 0 编号，154 个文本位置）的一次回放。共 6355 个计算内核，累计 32.91 ms。矩阵乘占 44.09%，类型转换占 12.73%，Attention 占 12.04%。

| 待优化的操作序列 | 每次推理匹配组数 | 累计耗时 | 占内核时间 |
|---|---:|---:|---:|
| 门控残差与 AdaRMSNorm，含边界归一化 | 370 | 7.54 ms | 22.92% |
| QKV 切分、类型转换和 Q/K RoPE | 180 | 3.91 ms | 11.89% |

两组覆盖 11.45 ms，其中包含必要计算，实际可节省时间需实现后测量。第二组未计独立 KV 复制。按操作序列统计与按内核类别统计有重叠。Profiler 提示停止时仍在记录，已核对导出的层数对应组数、累计耗时以及采集前后的输出。此处仅用于热点定位。

[算子汇总](baseline/operators.csv) · [原始内核明细](baseline/kernel_details.csv.gz) · [匹配规则](summarize_trace.py)

## 数值对照

两遍使用相同的逐帧噪声序列。214 帧的 token ID 和动作逐元素一致，动作最大绝对差为 0。所有计时调用均返回有限的 50×7 动作。已保存[逐帧 token](baseline/tokens.json)、[逐帧动作](baseline/actions.npy)和[第 23 帧独立噪声下的 50×32 原始输出](baseline/raw_reference.npy)。接口及参考数学测试共 43 项通过。

另以相同的 token、图像和固定噪声，对照 FlashRT 的 CPU FP32 参考实现。第 23 帧的归一化原始输出余弦相似度为 0.9999964，最大绝对差为 0.006484。仅核对一个样本。[数值明细](baseline/parity.json) · [核对脚本](verify.py)

## 复测

在仓库根目录使用相同的 PyTorch 和 CANN 环境。数据取自 physical-intelligence/libero 的 episode 0，当前工作区已备好。权重为 lerobot/pi05_libero_finetuned_v044。换卡前确认目标卡空闲，每次选择新的输出目录。若从干净上游提交重建对照，先解压并应用兼容补丁，当前工作区已经包含这些变更。

```bash
export ASCEND_RT_VISIBLE_DEVICES=7
export FLASHRT_NPU_FUSED_OPS=0
export PYTHONPATH="$PWD:${PYTHONPATH:-}" ARROW_USER_SIMD_LEVEL=NONE
D="$PWD/benchmarks/pi05_950"
export TMPDIR="$D/runtime/tmp" ASCEND_CACHE_PATH="$D/runtime/cache"
export XDG_CACHE_HOME="$D/runtime/cache" ASCEND_PROCESS_LOG_PATH="$D/runtime/log"
mkdir -p "$TMPDIR"
OUT="$D/runtime/run-$(date +%Y%m%d-%H%M%S)"
python "$D/measure.py" --horizon 50 --data "$D/runtime/data" --checkpoint ../../.pi05_assets/lerobot_pi05_libero_v044 \
    --out "$OUT" --profile "$OUT/trace"
python "$D/summarize_trace.py" --profile "$OUT/trace" --out "$OUT"
python "$D/verify.py" --data "$D/runtime/data" --out "$OUT"
python -m pytest -q tests/test_npu_contracts.py tests/test_npu_frontend_contract.py tests/test_npu_pi05_reference_math.py
```

## 整组融合复测

先按上节准备设备、数据、权重和环境变量。在本节测量的历史版本中，`0` 使用常规实现，`1` 同时启用观测编码器的 Cube 与 Vector 混合投影、动作专家的 RoPE 与 KV 写入，以及门控残差与 AdaRMSNorm 融合。两组都保留分词器常驻。旧的单算子开关已移除。

2026-12-05 在 950DT 的 6 号卡上分别关闭、开启各测一次。B=1，双相机，10 轮去噪。下表取 LIBERO 连续 214 帧第二遍的耗时，单位 ms。内核数来自计时后单独采集的第 23 帧。

| 总开关 | 图中位数 | 图 P95 | 接口中位数 | 接口 P95 | 内核数 |
|---|---:|---:|---:|---:|---:|
| [关闭](fused_ops/off/summary.json) | 33.205 | 33.248 | 34.058 | 34.269 | [6355](fused_ops/off/operators.csv) |
| [开启](fused_ops/on/summary.json) | 22.230 | 22.285 | 22.924 | 23.118 | [2211](fused_ops/on/operators.csv) |

图回放中位数下降 33.1%。两组的分词结果、逐帧动作和第 23 帧独立噪声下的原始输出均与基线逐字节一致。未测仿真闭环成功率。

以下命令按关闭、开启、开启、关闭的顺序分别启动进程，便于反向复测。比较每个输出目录中 `summary.json` 的 `phases.warm`，并与历史基线逐字节核对输出。各阶段目录中的单算子脚本直接调用内核，仍可独立分析耗时。

```bash
set -e
D="$PWD/benchmarks/pi05_950"
R=$(mktemp -d "$D/runtime/fused.XXXXXXXX")
bash scripts/npu/build_950.sh
for setting in 0 1 1 0; do
    out=$(mktemp -d "$R/fused-$setting.XXXXXXXX")/run
    echo "FLASHRT_NPU_FUSED_OPS=$setting  $out"
    FLASHRT_NPU_FUSED_OPS=$setting python "$D/measure.py" --horizon 50 \
        --checkpoint ../../.pi05_assets/lerobot_pi05_libero_v044 \
        --data "$D/runtime/data" --out "$out" --profile "$out/trace"
    python "$D/summarize_trace.py" --profile "$out/trace" --out "$out"
    for f in tokens.json actions.npy raw_reference.npy; do
        cmp "$out/$f" "$D/baseline/$f"
    done
done
```
