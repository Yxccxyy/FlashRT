# π0.5 动作专家的 QKV 切分、RoPE 与 KV 写入融合

昇腾 950DT 单卡，B=1。两轮整图回放分别减少 14.7% 和 14.6%，降至约 23.01 ms。保留上一轮门控 AdaRMSNorm 融合，在动作专家的 QKV 投影和 Attention 之间增加一个纯 Vector 内核。每层每轮从 9 次内核调用减少到 1 次，18 层、10 轮共减少 1,440 次。观测主干、QKV 矩阵乘和 Attention 保持原实现。

## 内核做了什么

以 50 个动作位置、666 个观测位置为例。每个向量核处理一行，连续读入 2,560 个 BF16 数值，分成下列三段。

| 输入列 | 处理 | 输出 |
|---|---|---|
| Q，前 2,048 列 | 8 个头分别旋转 | BF16 [50,2048]，交给 Attention |
| K，接下来 256 列 | 1 个头旋转 | 写入 K 缓存第 [666,716) 行 |
| V，最后 256 列 | 直接搬运，可与旋转并行 | 写入 V 缓存第 [666,716) 行 |

每个头将前 128 维与后 128 维配对。9 个头共用该位置的 cos、sin，在寄存器中完成 FP32 乘加减，输出舍入为 BF16。省去中间切片、类型转换结果的全局内存读写。观测前缀保持原样，下一轮覆盖相同的动作区间。

[950 内核](../../../csrc/npu/kernels/decoder_rope_950.cpp) · [绑定](../../../flash_rt/npu/core/native_kernels.py) · [调用](../../../flash_rt/npu/models/pi05/fast.py#L483) · [前端开关](../../../flash_rt/npu/frontends/torch/pi05.py)

## 真实模型

同一张 Ascend950DT_9582 的 4 号卡，CANN 9.2.2，torch-npu 2.10.0.post7，BF16，双相机。依次关闭、开启、开启、关闭 RoPE 融合，每组独立加载模型并回放同一条 LIBERO 轨迹两遍。表中单位为 ms，取第二遍 214 帧，全部复用图。接口时间包含预处理与返回动作，P95 表示约 95% 的调用不超过该时间。共享主机有其他进程。

| RoPE 融合 | 接口中位数 | 接口 P95 | 图回放中位数 | 180 组目标操作累计 | 全图内核数 |
|---|---:|---:|---:|---:|---:|
| [off](off/summary.json) | 28.531 | 30.977 | 26.970 | [4.1633](off/operators.csv) | 3795 |
| [on](on/summary.json) | 24.699 | 26.142 | 23.008 | [0.4175](on/operators.csv) | 2355 |
| [repeat-on](repeat-on/summary.json) | 24.472 | 25.386 | 23.016 | [0.4175](repeat-on/operators.csv) | 2355 |
| [repeat-off](repeat-off/summary.json) | 29.142 | 34.066 | 26.937 | [4.1638](repeat-off/operators.csv) | 3795 |

目标操作累计与内核数来自计时结束后第 23 帧的独立追踪。关闭时匹配 3 次 Slice、4 次 Cast、2 次 RoPE，开启时匹配 1 次 decoder_rope_950。Profiler 停止时提示可能未完整记录，已核对匹配组数和全图内核数差值。首轮关闭组使用上轮提交 7df7fab 的库，反序两组使用同一份新库，汇总文件记录了指纹。

四组的 token、214 帧动作和第 23 帧独立噪声下的原始输出与[融合前基线](../baseline/summary.json)逐字节一致。两项融合同时开启时，72 项相关测试通过。单独开启 RoPE 复跑 4 项模型测试也全部通过，包括与 FP32 CPU 参考的余弦相似度检查。验证范围为离线推理，未测闭环成功率。

## 单算子与硬件指标

[单算子脚本](../measure_decoder_rope.py)每轮测试 192 组随机输入，逐位核对 Q、完整 K/V、前缀和缓存两端保护行，覆盖 1 至 129 行、空前缀及多种非空前缀。固定输入图内重复调用 64 次，用 30 次回放计时折算单次中位数。

| 输入 | Torch，µs | 融合，µs |
|---|---:|---:|
| [50 行，前缀 666](micro.json) | 17.676 | 1.645 |
| [同形状复测](repeat-micro.json) | 17.728 | 1.625 |
| 10 行，前缀 659 | 10.969 | 1.080 |

[msprof op 五次采集](msprof/launches.csv)使用 50 行、前缀 666。独立调用耗时中位数 2.613 µs。每次均有 50 个向量块写回，合计 250 KiB。按块取平均、再取五次中位数，向量活跃占比 6.18%，搬入活跃 29.77%，写回活跃 19.93%。这些流水可重叠，不能相加或直接换算成峰值算力利用率。工具提示动态插桩数据可能缺失，已核对逐块表的编号、耗时和写回。目录保留任务耗时居中那次的[流水](msprof/PipeUtilization.csv)、[访存](msprof/Memory.csv)和[等待](msprof/ResourceConflictRatio.csv)。

单算子重复使用同一组地址，实际模型会切换层和缓存。评估整图收益优先看上表。首轮融合后该内核只占全图内核时间约 1.8%，矩阵乘约 63%，Attention 约 17%。

## 复测

在仓库根目录按[基线说明](../README.md)准备数据、权重和 CANN 环境。两个融合开关独立，默认均关闭。切换后重新加载模型并捕图。

```bash
set -e
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
D="$PWD/benchmarks/pi05_950"
mkdir -p "$D/runtime"
out=$(mktemp -d "$D/runtime/rope.XXXXXXXX")
bash scripts/npu/build_950.sh
export FLASHRT_NPU_GATED_ADA=1
python "$D/measure_decoder_rope.py"
for enabled in 0 1; do
    FLASHRT_NPU_DECODER_ROPE="$enabled" python "$D/measure.py" \
        --checkpoint ../../.pi05_assets/lerobot_pi05_libero_v044 \
        --data "$D/runtime/data" --out "$out/$enabled" --profile "$out/$enabled/trace"
    python "$D/summarize_trace.py" --profile "$out/$enabled/trace" --out "$out/$enabled"
    for f in tokens.json actions.npy raw_reference.npy; do
        cmp "$out/$enabled/$f" "$D/baseline/$f"
    done
done
cd "$out"
msprof op --output="$out" --kernel-name='*decoder_rope_950*' \
    --aic-metrics=PipeUtilization,Memory,MemoryUB,L2Cache,ArithmeticUtilization,ResourceConflictRatio \
    --launch-count=5 --warm-up=10 --replay-mode=kernel \
    "$(which python)" "$D/measure_decoder_rope.py" --profile-only --calls 5
python "$D/summarize_gated_ada.py" "$out" > launches.csv
```
