# Gemma GateUp 搬运与计算流水

在昇腾 950DT 9582 上，双相机 π0.5 的前 17 层各执行一次 GateUp。典型输入为 BF16 [666,2048]，输出为 [666,16384]。本轮同时更新独立 GateUp 和单层 MegaKernel。运行时沿用融合总开关，Mega 仍由编译宏选择。

## 数据流

[原实现](../../../../csrc/npu/kernels/encoder_gu_cube_950.h)交替计算 Gate 和 Up。两者共享输入 X。原先权重槽号和投影编号都按奇偶选择，X 只在 Gate 轮搬入，因此分配给 X 的两个 L1 槽只用到一个。

[新实现](../../../../csrc/npu/kernels/encoder_gu_pipeline_950.h)将搬运和计算分开编号。每个 Cube 在 12 个输出块之间连续轮转，首轮先提交三个权重面板，随后每消费一个空位就补入下一个面板。跨输出块保持相同的槽位顺序。每对 Gate 和 Up 只加载一次 X，在 L0A 里复用。两个 FP32 累加器分开保存，两路结果按原顺序舍入 BF16。Gate 完成后提前交给 Vector 计算 GELU，Cube 继续 Up。

| 每个 Cube 的存储 | 使用量 | 容量 | 用途 |
|---|---:|---:|---|
| L1 | 496 KiB | 512 KiB | X 两个 112×256 块，权重三个 256×256 块 |
| L0A | 56 KiB | 64 KiB | 一份 X 面板 |
| L0B | 64 KiB | 64 KiB | 两个 256×64 权重块 |
| L0C | 224 KiB | 256 KiB | 两个 112×256 FP32 累加器 |

666 行分成 6 个行块，16384 列分成 64 个列块。384 对输出块均分到 32 个 Cube 和 64 个 Vector。没有增加核数，也没有改变矩阵乘的累加顺序。

另测了[单层 MegaKernel](../../../../csrc/npu/kernels/gemma_block_950.cpp)跨阶段预取第一批权重的实验版本。O 投影释放 L1 后，Cube 侧 MTE2 可在 Vector 处理残差和 RMSNorm 期间填入前三个权重面板。原阶段屏障保证搬运完成，归一化输入仍在屏障后读取。该项收益单独对照，正式路径不启用。

## 单算子实测

共享 4 号卡，CANN 9.2.2。[msprof 采样](profile/README.md)使用相同权重预热 10 次，取 5 次中位数。流水活跃占比按核统计，各流水可重叠。Cube 活跃占比不能直接换算为峰值算力利用率。

| 指标 | 原实现 | 三缓冲 |
|---|---:|---:|
| 单次耗时 | 238.344 μs | 214.423 μs |
| Cube 活跃占比 | 88.87% | 97.95% |
| MTE2 活跃占比 | 92.98% | 96.54% |
| 每核 MTE2 活跃带宽 | 130.91 GB/s | 138.93 GB/s |
| L2 读命中 | 82.73% | 82.65% |
| 全核 GM → L1 | 934.50 MiB | 934.57 MiB |

按两个矩阵乘的有效计算量 4 × 666 × 2048 × 16384 除以整个融合算子耗时，有效吞吐由 375.0 提升至 416.9 TFLOP/s。Cube 活跃时间仍约 208.5 μs，搬运量也基本相同。流水利用改善使单次耗时下降 10.04%。GM 读取包含 L2 命中。

[另一组实验](sweep.json)在图内轮换 17 份权重，随机交替各候选，舍弃前 5 轮后取 40 轮中位数。预排布仅用于估计收益，排布转换不计时。

| 编号 | K 面板 | 权重槽 | 输入 | μs |
|---|---:|---:|---|---:|
| 0 | 256 | 2 | 原实现 | 242.23 |
| 1 | 256 | 2 | 新流水 | 246.09 |
| 2 | 256 | 3 | 新流水 | 221.04 |
| 3 | 128 | 4 | 新流水 | 218.74 |
| 4 | 128 | 6 | 新流水 | 219.75 |
| 5 | 256 | 3 | 预排布 NZ | 218.45 |
| 6 | 128 | 6 | 预排布 NZ | 219.00 |

保留 K=256 三缓冲。其他候选的耗时分布与它重叠，K=128 会增加面板调度次数，NZ 还需要改造上游写回。此次没有测量它们的整图收益。

## 整图对照

共享卡 4，B=1，双相机、50 步动作、10 轮去噪。两版共享模型权重，每帧使用相同观测和噪声，先预热再交替计时。表中整图是 214 帧图回放中位数，单层是另采第 23 帧前 17 个完整层的平均内核耗时。每个链接含 17 层明细。

| 对照 | 整图 ms | 单层 μs | 后者更快帧数 |
|---|---:|---:|---:|
| [原 Mega → 三缓冲 Mega](pair.json) | 16.2735 → 15.8528 | 423.04 → 398.01 | 214 / 214 |
| [交换先后顺序，同上](reverse.json) | 16.2800 → 15.8472 | 423.46 → 397.56 | 214 / 214 |
| [三缓冲分离 → 三缓冲 Mega](split.json) | 15.8611 → 15.8537 | 398.27 → 397.70 | 114 / 214 |
| [三缓冲 Mega → 再加跨阶段预取](overlap.json) | 15.8542 → 15.8639 | 397.70 → 397.90 | 71 / 214 |
| [交换先后顺序，同上](overlap2.json) | 15.8582 → 15.8619 | 397.42 → 397.53 | 84 / 214 |

正式路径采用三缓冲，保留分离与单层 Mega 两种实现。额外的跨阶段权重预取在两次对照中均未改善整图中位数，仅保留在实验构建中。预取逆序测试期间有其他任务共享卡，双方 P95 都升至约 28 ms。该轮仅作辅助参考。

全部对照逐帧核对原始输出和最终动作，均逐字节一致。独立 GateUp 在 27 种长度上与两次 BF16 线性投影及 GeGLU 逐位一致。单层对照覆盖 513–768 全部长度，输出和 KV 逐位一致，缓存尾部保持原值。默认分离库独立运行的 token、动作和第 23 帧原始输出与仓内基线逐字节一致。未测仿真任务成功率。

## 复现

加载 CANN 和 PyTorch 环境，按[基线说明](../../README.md)设置权重、设备和数据。下列对照库通过临时源码副本构建，不修改工作区。每轮启动新进程。

```bash
export PYTHONPATH="$PWD:$PYTHONPATH" FLASHRT_NPU_FUSED_OPS=1
D=benchmarks/pi05_950
G=$D/encoder_gu/pipeline
B=$D/gemma_block
R=$(mktemp -d)
args=(--checkpoint "$FLASH_RT_PI05_CKPT" --data "$D/runtime/data")
bash "$G/build.sh" "$R/sweep.so"
python "$G/sweep.py" "$R/sweep.so" --out "$R/sweep.json"
python "$G/build_reference.py" original "$R/base"
python "$G/build_reference.py" prime "$R/prime"
python "$B/reuse/build_reference.py" base "$R/new"
export FLASHRT_NPU_LIBRARY_950="$R/new/libflashrt_npu_950.so"
old="$R/base/libflashrt_npu_950.so"
python "$G/check.py"
python "$B/check.py" --all
python "$B/paired_builds.py" "${args[@]}" --old-library "$old" --out "$R/pair"
python "$B/paired_builds.py" "${args[@]}" --old-library "$old" --new-first --out "$R/reverse"
new="$FLASHRT_NPU_LIBRARY_950"
prime="$R/prime/libflashrt_npu_950.so"
FLASHRT_NPU_LIBRARY_950="$prime" python "$B/paired_builds.py" "${args[@]}" --old-library "$new" --out "$R/overlap"
FLASHRT_NPU_LIBRARY_950="$prime" python "$B/paired_builds.py" "${args[@]}" --old-library "$new" --new-first --out "$R/overlap2"
python "$B/paired.py" "${args[@]}" --out "$R/split"
bash "$G/profile/collect.sh" "$old" "$FLASHRT_NPU_LIBRARY_950" "$R/profile"
```
