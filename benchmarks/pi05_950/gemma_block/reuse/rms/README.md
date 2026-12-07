# Gemma RMSNorm 多行并行

[归一化实现](../../../../../csrc/npu/kernels/encoder_norm_math_950.h)同时用于层首 RMSNorm 和 O 投影后的残差归一化。每行 2048 个数先按原顺序归约平方和，首项直接赋值，省去加零。原先逐行计算倒均方根，现在利用已有 UB 临时区的空位存放最多 4 行的平方和，一条向量指令同时处理多行。尾批只启用有效行对应的通道。逐行广播后再乘输入和权重。FP32 补偿计算及 BF16 舍入位置不变。

## 单独启用该项的收益

共享 1 号卡，长度 666。[微测](micro.json)轮换 17 份地址不同的权重，每次图回放耗时除以 17。随机交错测试各版本，预热 4 轮，统计 60 轮中位数。

| 单次耗时 | 原版 μs | 多行并行 μs | 降幅 |
|---|---:|---:|---:|
| 层首 RMSNorm | 4.619 | 4.117 | 10.9% |
| O 投影、残差和归一化 | 21.603 | 21.153 | 2.1% |
| 完整 Mega 层 | 399.079 | 398.112 | 0.24% |

本项缩短 Vector 阶段，没有增加 Cube 和 Vector 重叠时间。完整层每次约省 1 μs，17 层的收益在整图中很小。两轮整图只切换这 17 层的库，其余调用共用新版实现。

| 214 帧整图对照 | 整图中位数 ms | 逐帧节省中位数 μs | 更快帧数 |
|---|---:|---:|---:|
| [原版先运行](pair.json) | 15.8670 → 15.8488 | 16.75 | 194 |
| [新版先运行](reverse.json) | 15.8754 → 15.8440 | 29.61 | 206 |

两轮原始动作和最终动作均逐字节一致。单层测试覆盖长度 513 至 768，逐位核对输出、K、V 和缓存末尾保留的 50 行。

## 复测

在仓库根目录加载 CANN 和 PyTorch 环境，设置设备、模型权重和数据路径。

```bash
D=benchmarks/pi05_950
P=$D/gemma_block/reuse
R=$(mktemp -d)
python "$P/build_reference.py" base "$R/base"
python "$P/build_reference.py" rms "$R/rms"
OLD=$R/base/libflashrt_npu_950.so
NEW=$R/rms/libflashrt_npu_950.so
export PYTHONPATH="$PWD:${PYTHONPATH:-}" FLASHRT_NPU_FUSED_OPS=1 FLASHRT_NPU_LIBRARY_950="$NEW"
python "$P/rms/bench.py" "$OLD" "$NEW" "$R/micro.json"
python "$D/gemma_block/check.py" --all --reference-library "$OLD"
args=(--checkpoint "$FLASH_RT_PI05_CKPT" --data "$D/runtime/data" --old-library "$OLD")
python "$D/gemma_block/paired_builds.py" "${args[@]}" --out "$R/pair"
python "$D/gemma_block/paired_builds.py" "${args[@]}" --new-first --out "$R/reverse"
```
