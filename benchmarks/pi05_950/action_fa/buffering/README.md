# π0.5 动作专家 FA 的缓冲深度与用核数

950DT 9582，6 号卡单卡，B=1，双相机 LIBERO，10 轮去噪。保留每行完整 KV、原有归约顺序和 BF16 舍入。没有启用 FlashDecode。

## 生产选择

采用 **13 个 Cube、26 个 Vector，K 和 V 各三缓冲**。沿用 `FLASHRT_NPU_FUSED_OPS=1`。四个 K 缓冲在两轮测试中一胜一负，三缓冲每核少用 64 KiB。25 和 32 核留在独立实验库。

直接对比旧版紧凑缓存与新版生产路径。每轮 214 帧的原始动作和最终动作均逐字节相同。

| 测试 | 整图中位数 ms | 整图 P95 ms | 新版更快 |
|---|---:|---:|---:|
| [首轮](measurements/deploy.json) | 16.637 → 16.577 | 16.665 → 16.597 | 214/214 |
| [逆序](measurements/deploy_reverse.json) | 16.638 → 16.573 | 16.656 → 16.599 | 214/214 |

首轮第 23 帧，180 次 FA 合计从 1.550 降至 1.482 ms。整图仍为 1353 次内核调用。

[独立加载模型](measurements/serving.json)后，预热后连续 214 帧的 predict 中位数为 17.243 ms，P95 为 17.288 ms，包含分词与图外处理。分词结果、动作和第 23 帧原始输出文件与仓内基线逐字节相同。

## 拆开看收益

[首轮](measurements/paired.json)和[逆序](measurements/reverse.json)各跑同一段 214 帧观测。先遍历一次完成预热，再逐帧轮换各版本的执行顺序。所有版本分配相同大小的缓存。基线只读取有效行并在片上补零，其余版本整块读取。整图列为设备回放中位数，不含分词、仿真和渲染。FA 累计来自单独采集的第 23 帧。

| 配置 | 首轮整图 ms | 逆序整图 ms | 180 次 FA 累计 ms |
|---|---:|---:|---:|
| 13 核紧凑双缓冲 | 16.643 | 16.646 | 1.552 |
| 13 核 K2/V2 | 16.600 | 16.602 | 1.502 |
| 13 核 K3/V3 | 16.579 | 16.595 | 1.484 |
| 13 核 K4/V3 | 16.588 | 16.583 | 1.489 |
| 25 核 K2/V2 | 16.867 | 16.875 | 1.778 |
| 25 核 K3/V3 | 16.875 | 16.870 | 1.779 |
| 25 核 K4/V3 | 16.877 | 16.895 | 1.781 |
| 32 核 K2/V2 | 17.092 | 17.082 | 1.990 |
| 32 核 K3/V3 | 17.087 | 17.080 | 1.993 |
| 32 核 K4/V3 | 17.083 | 17.084 | 1.988 |

在 13 核下，把补零移到建图时，固定六块调度并保留双缓冲，两轮均省约 44 μs。再加到三缓冲，整图另省约 7～21 μs。

## 为什么用满核反而慢

50 个动作位置各有 8 个 Q 头，共 400 行，全部共享一份 K 和一份 V。按 Q 行分核，每个核都要读完同一份 K/V。补齐后每份 K+V 为 768 KiB。

| Cube 核数 | 每核有效 Q 行 | 实际计算的总行数 | 每次 FA 各核合计读取 K/V |
|---:|---:|---:|---:|
| 13 | 32，末核 16 | 416 | 9.75 MiB |
| 25 | 16 | 400 | 18.75 MiB |
| 32 | 12 或 13 | 512 | 24 MiB |

32 核时，Cube 仍按 16 行计算，多算 112 行。25 核虽然没有空行，重复读 K/V 也已经接近翻倍。加深缓冲可以提前发起搬运，无法消除这些重复读取。

以下来自长度 716 的单算子 msprof，每项取 5 次采样的中位数。Cube 和 MTE2 时间按活跃核平均，流水可以重叠。GM 读量包含 Q 与命中 L2 的读取，不能直接当作 HBM 流量。单算子与整图的缓存状态不同，选型以整图为准。

| 配置 | 活跃 Cube / Vector | 任务 μs | Cube 计算 μs | Cube 侧 MTE2 μs | GM 读 KB |
|---|---:|---:|---:|---:|---:|
| [13 核紧凑双缓冲](measurements/pbase.json) | 13 / 26 | 9.04 | 1.86 | 6.66 | 9517.8 |
| [13 核 K2/V2](measurements/p13x2.json) | 13 / 26 | 8.87 | 1.86 | 6.45 | 10192.1 |
| [13 核 K3/V3](measurements/p13x3.json) | 13 / 26 | 8.54 | 1.86 | 6.16 | 10192.1 |
| [13 核 K4/V3](measurements/p13x4.json) | 13 / 26 | 8.70 | 1.86 | 6.45 | 10192.1 |
| [25 核 K4/V3](measurements/p25x4.json) | 25 / 50 | 10.60 | 0.93 | 7.16 | 19415.6 |
| [32 核 K4/V3](measurements/p32x4.json) | 32 / 64 | 11.93 | 0.93 | 8.66 | 24796.0 |

另附[单算子回放数据](measurements/micro.json)。每轮依次执行 18 层，再除以 18 得到单次耗时，使用 24 轮计时。

## 实现边界

- [图缓存分配](../../../../flash_rt/npu/models/pi05/captured.py)只对支持的稠密 BF16 图预留 768 行，创建时清零。以长度 716 为例，18 层每张图多占 936 KiB。前缀和动作只写有效行，Softmax 用真实长度屏蔽尾部。紧凑输入和旧动态库仍可使用原接口。
- [Cube 流水](../../../../csrc/npu/kernels/action_fa_buffered_950.h)每个 K 或 V 块为 128×256 个 BF16，占 64 KiB。每核 32 行时，Q 与两份概率共占 32 KiB。三种配置合计占 288、416、480 KiB。K4/V4 需要 544 KiB，超过 512 KiB。L1 的读写事件跟随各自的环形缓冲，L0C 与 Cube/Vector 交接仍按奇偶块交替。
- [精度检查](check.py)逐位比较 CANN，覆盖 641～768 的全部长度、两种 Q 幅值和正负舍入中点。整图固定每帧噪声，对比原始动作与最终动作，并检查缓存尾部保持为零。未做仿真成功率评测。

## 复现

在仓库根目录加载 CANN 和项目 Python 环境，指定可用卡、权重及 LIBERO 数据。每次使用新的输出目录。

```bash
export PYTHONPATH="$PWD:$PYTHONPATH" FLASHRT_NPU_FUSED_OPS=1
D=benchmarks/pi05_950
J=$D/action_fa/buffering
R=$(mktemp -d)
bash scripts/npu/build_950.sh
bash "$J/build.sh"
python "$J/check.py"
python "$J/micro.py" --out "$R/micro.json"
args=(--checkpoint "$FLASH_RT_PI05_CKPT" --data "$D/runtime/data")
python "$J/replay.py" "${args[@]}" --trace --out "$R/paired"
python "$J/replay.py" "${args[@]}" --new-first --out "$R/reverse"
python "$J/replay.py" "${args[@]}" --serving --trace --out "$R/deploy"
python "$J/replay.py" "${args[@]}" --serving --new-first --out "$R/deploy_reverse"
for s in base 13x2 13x3 13x4 25x4 32x4; do
    bash "$J/profile.sh" "$s" "$R/p$s"
done
```
