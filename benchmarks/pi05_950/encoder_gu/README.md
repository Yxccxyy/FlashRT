# π0.5 观测编码器 Gate、Up 与 GeGLU 融合

后续的[三缓冲与跨阶段预取](pipeline/README.md)已更新正式路径。以下数据保留最初融合时的结果。

已接入 950DT BF16 的 `FLASHRT_NPU_FUSED_OPS=1`。更新后重新编译并加载模型。默认值仍为 0。正式库只编入选定配置，参数扫描在独立实验库中完成。

## 整图结果

**两轮图回放中位数的平均值从 22.263 ms 降到 21.864 ms，节省约 0.400 ms（1.8%）。** 第 23 帧中，17 层被融合部分合计从 4.386 ms 降到 4.069 ms（7.2%）。单帧分解与跨帧计时的统计范围不同。

| 顺序 | 图中位数 ms | 图 P95 ms | predict 中位数 ms | predict P95 ms | 17 层融合范围 ms |
|---|---:|---:|---:|---:|---:|
| [旧 1](final/before/summary.json) | 22.259 | 22.304 | 22.946 | 23.049 | 4.385 |
| [新 1](final/candidate/summary.json) | 21.867 | 21.955 | 22.549 | 22.729 | 4.072 |
| [新 2](final/candidate2/summary.json) | 21.861 | 21.888 | 22.617 | 22.722 | 4.067 |
| [旧 2](final/before2/summary.json) | 22.268 | 22.299 | 23.033 | 23.273 | 4.388 |

2026-12-05，Ascend 950DT 9582，CANN 9.2.2，共享物理卡 1。B=1，双相机，10 轮去噪。两版都开启总开关，旧版为 `c776f88a`。按旧、新、新、旧启动四个独立进程。每次按顺序输入 LIBERO 的 214 帧，表中计时取第二遍，图已捕获。P95 表示约 95% 的调用在这个时间内完成。共享负载可能影响计时。

第 23 帧单独采集 trace，输入有 666 行。最后一层写完 KV 就返回，前 17 层各把 4 个内核合为 1 个，共减少 51 次调用。图内核数从 2211 降至 2160。[旧版逐项耗时](final/before/operators.csv)和[新版逐项耗时](final/candidate/operators.csv)可用于核对。Down 仍约 2.02 ms。

[随机对照](parity.json)覆盖 13 种长度，每种 4 份输入，含半块、整块边界和 899 行。与 CANN 分步计算的 BF16 位模式一致。整图逐字节核对分词、214 帧动作和第 23 帧独立噪声的原始输出。未测仿真闭环成功率。

## 数据如何流动

```text
X [M,2048] → L0A，每段 K=256 供两路矩阵乘复用
              ├─ Gate → FP32 L0C → Fixpipe → BF16 UB → GELU → BF16 ─┐
              └─ Up   → FP32 L0C → Fixpipe → BF16 UB ───────────────┤
                                                    Vector 逐元素乘法
                                                            ↓
                                             H [M,16384] 写回 GM
                                                            ↓
                                             CANN Down → [M,2048]
```

- [加载权重](../../../flash_rt/npu/models/pi05/fast.py)时将两份投影按输出列配对，排成 `[64,2,128,256,16]`，释放旧投影引用。推理时无需重排。
- [Cube](../../../csrc/npu/kernels/encoder_gu_cube_950.h)分别累加两路，每个输出块为 112×256。复用 X 后，完整块的 X 读取从 896 KiB 降到 448 KiB，两路权重共 2 MiB。
- [Vector](../../../csrc/npu/kernels/encoder_gu_vec_950.h)每核处理半块行，使用双缓冲。Gate 先到就计算 tanh GELU，按原路径舍入，再乘 Up。**Up 也参与 Vector 乘法**，因此两路都由 Fixpipe 直接写 UB。本轮没有单独比较 Fixpipe 到 L1 的带宽。
- [核间分配](../../../csrc/npu/kernels/encoder_gu_layout_950.h)让相邻核读取同一列权重，分别处理不同的输入行。666 行分为 6 个行块，输出分为 64 个列块。32 个 Cube 和 64 个 Vector 全部参与，各 Cube 处理 12 对块。

## 为什么选这版

[旧版分解](baseline.csv)中，每层 Gate 和 Up 各约 111 µs，GELU 和乘法合计约 36 µs。只比较两个矩阵乘会漏掉被融合的这部分时间。

1. [固定权重扫描](sweep.json)比较 96、112、128 行，是否复用 X，以及是否提前计算 GELU。初始核间顺序下，112 行时，顺序计算耗时 248.43 µs，复用 X 后为 240.08 µs，再提前算 GELU 为 238.86 µs。
2. 连续重复同一份权重容易高估缓存收益。[第一版整图](candidate/summary.json)只比[旧版](before/summary.json)快约 0.14 ms。因此增加轮换 17 份独立地址权重的测试，输入固定，每次图回放遍历 17 份权重。
3. [轮换实验](rotation.csv)中，按行依次处理时每层 254.08 µs。相邻核共用同一权重块的行块数依次改成 2、3、6 后，耗时降至 248.05、242.50、239.65 µs。最后一组旧版为 257.11 µs。表中另保留一次并发干扰明显的记录，旧版超过 970 µs，未用于选型。

[最终配置复测](rotation-final.json)轮换 17 份权重，按每层耗时的中位数比较。899 行需要第 9 个行块，最后一块仅有 3 行。后续可单独评估长输入分块。这里只测了 899 行的单算子。

| 输入行数 | 旧版 µs | 新版 µs | 耗时下降 |
|---:|---:|---:|---:|
| 666 | 257.96 | 239.64 | 7.1% |
| 899 | 358.97 | 352.75 | 1.7% |

[msprof 单算子](msprof.csv)每项采集 5 次。666 行融合内核中位数 237.72 µs。Cube 活跃约 89.3%，MTE2 约 92.9%，Vector 约 6.8%，Cube 侧 L2 读命中约 82.7%。各流水可重叠，比例不能相加。这些数据支持继续检查权重搬运和 Cube 等待，单靠活跃比例无法判定带宽已满。单算子采样、轮换权重计时和整图 trace 各自独立。

## 复测

按[基线说明](../README.md)准备环境、数据和权重。以下命令在仓库根目录执行。选择一张可用物理卡，另备一个已编译 950 库的旧版工作目录。

```bash
export ASCEND_RT_VISIBLE_DEVICES=1
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
D=benchmarks/pi05_950
bash scripts/npu/build_950.sh
bash "$D/encoder_gu/build.sh"
python -m pytest -q "$D/encoder_gu/test_candidate.py"
bash "$D/encoder_gu/compare.sh" baseline
bash "$D/encoder_gu/compare.sh" sweep
python "$D/measure_encoder_gu.py" --layers 17 --rows 666 899
bash "$D/encoder_gu/compare.sh" verify /absolute/path/to/previous/FlashRT
```

脚本打印输出目录，位于 `runtime/gu950`。baseline 采集三个独立 MatMul。verify 运行随机对照、融合内核 msprof 和四次整图对照。用 `python "$D/encoder_gu/profile_summary.py" "$BASE"/{gate,up,down} "$VERIFY/gu"` 汇总两个输出目录。

当前实验库默认每组 6 个行块。若复现早期扫描，在单独副本中修改布局头文件中的 `group` 并重编实验库。[初始](sweep.json)、[2 块](sweep2.json)、[3 块](sweep3.json)、[6 块](sweep6.json)分别保留固定权重记录。根目录的 before、candidate 等为初始顺序的历史记录，正式接入结果在 final 下。

可选离线功能仿真用 `bash "$D/encoder_gu/simulate.sh" 57 112 1 0`。四个参数依次为输入行数、分块行数、是否复用 X、是否提前计算 GELU。dav_3510 PV 使用确定性稀疏输入，对照 CPU 并检查尾部保护区。性能以 950DT 实卡为准。

初始核间顺序下，离线仿真覆盖 1、49、57、97、112 行，五组均无数值差异或尾部保护区写入。最终核间顺序由上述实卡随机对照和完整模型回放验证。
