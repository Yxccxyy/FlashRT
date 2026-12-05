# Gemma 注意力前 RMSNorm

950DT 的 BF16 融合路径在观测长度 513 至 1024 时使用[独立 Vector 内核](../../../csrc/npu/kernels/encoder_norm_950.h)。64 个 Vector 核按整行分工，复用 O 投影的 FP32 归约和补偿倒平方根，省去未使用的逆均方根输出。其他长度保留 CANN。

## 选择依据

[单层回放](check.csv)包含 RMSNorm、QKV、RoPE 和 KV 写入。666 行时，CANN RMSNorm 路径为 31.08 µs，独立自研为 29.95 µs，联合内核为 30.87 µs。联合方案需要等待所有 Vector 核写完归一化结果，才可以跨核读取并开始矩阵乘。9 种抽测长度均以独立实现最快。联合版本只在[实验目录](dispatch.cpp)保留。另试过将 QKV 的两级 256 列搬运改为四级 128 列搬运，666 行时独立路径约 30.36 µs，未采用。

[逐长度验证](range.csv)覆盖 512 种长度，归一化和 Q、K、V 均与原路径逐位一致。18 次自研调用替换 18 次 CANN 调用。整图仍为 1586 次，非 Attention 的 CANN 调用从 383 降到 365，Gemma 2B 中已全部替换。

## 真实负载

共享 950DT 0 号卡，CANN 9.2.2。每轮预热后交替回放 214 帧，固定输入和噪声，原始输出和动作逐字节一致。表内整图为中位数，RMSNorm 为第 23 帧的 18 层累计耗时。

| 捕图顺序 | 原整图 ms | 新整图 ms | 原 RMSNorm µs | 新 RMSNorm µs |
|---|---:|---:|---:|---:|
| [原路径优先](model.json) | 19.338 | 19.349 | 117.1 | 92.6 |
| [同顺序复测](repeat.json) | 19.339 | 19.353 | 118.3 | 94.1 |
| [交换顺序](reverse.json) | 19.352 | 19.322 | 117.7 | 92.2 |

目标算子稳定节省约 25 µs。前两轮中其他内核的波动抵消了收益，例如 Attention 累计多约 40 µs。交换捕图顺序后整图快约 30 µs。保留自研路径，单独替换这一项的整图收益尚不稳定。

## 复测

按[基线说明](../README.md)配置环境后在仓库根目录执行。

```bash
export FLASHRT_NPU_FUSED_OPS=1
D="$PWD/benchmarks/pi05_950"
bash scripts/npu/build_950.sh
bash "$D/encoder_norm/build.sh"
python "$D/encoder_norm/check.py"
python "$D/encoder_norm/check.py" --range
for order in old new; do
    flags=()
    if [[ $order == new ]]; then flags+=(--new-first); fi
    python "$D/paired_fusions.py" norm "${flags[@]}" --checkpoint "$FLASH_RT_PI05_CKPT" \
        --data "$D/runtime/data" --out "$D/runtime/encoder_norm/retest-$order"
done
```
