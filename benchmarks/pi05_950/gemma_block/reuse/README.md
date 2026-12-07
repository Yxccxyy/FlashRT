# Gemma 单层的 Cube 与 Vector 并行

昇腾 950DT 9582，CANN 9.2.2，π0.5 BF16，B=1，双相机，50 步动作，10 轮去噪。保留分离实现。QKV 和 RMSNorm 在两条路径上生效，跨阶段并行只在编译时开启单层 Mega 后生效。没有新增运行时开关。

## 改了什么

| 独立改动 | 数据流 | L=666 独立微测中位数 |
|---|---|---|
| [FA 尾部与 O 投影并行](../../../../csrc/npu/kernels/gemma_block_950.cpp) | Vector 分两次通知 Cube 哪些行已经写完。末 8 组提前计算 O，其余 24 组继续 FA | [完整层](overlap/micro.json) 398.50 → 397.38 μs |
| [QKV 复用权重](qkv/README.md) | 同一头的两个行块共用 L1 和 L0B 权重，保留两份 FP32 累加结果 | QKV 单算子 28.47 → 25.40 μs |
| [RMSNorm 多行并行](rms/README.md) | Vector 同时处理最多四行的倒均方根，保留每行归约顺序 | 层首归一化 4.62 → 4.12 μs |

各行独立测量，计时范围不同。合并后[轮换 17 份权重地址](combined.json)，单层 398.89 → 393.99 μs，降低 1.23%。

### 哪些工作真正重叠

长度 641–672 时，32 组第一轮各处理 96 个查询。每个 token 有 8 个头，所以前 384 行的全部头都已完成。64 个 Vector 在 MTE3 写回后同步，放行末 8 个 Cube。它们各负责 256 列，共同算完前 224 行的 O 投影。与此同时，前 24 组继续做第二轮 FA，包括 Cube 的矩阵乘和 Vector 的 Softmax、归一化及写回。

第二轮写完后，前 24 个 Cube 分成三组，每组 8 核，各处理最多 160 行。所有列就绪后再做残差和 RMSNorm。其他长度沿用原同步方式。提前处理 240 行的版本在整图上收益不稳定，保留 224 行方案。仅开并行的两轮数据见[正序](overlap/pair.json)和[反序](overlap/reverse.json)。

[让 Vector 额外重排 GateUp 或预处理残差](../layout/README.md)未获得稳定收益。仅等待部分搬运流水的实验出现逐位差异，也未接入。Down 改用 336×128 分块后单层从 399.22 增至 401.69 μs，保留原分块。

## 整图验证

共享 0 号卡，214 帧 LIBERO 真实观测，逐帧交替回放。只替换前 17 个完整层的 Mega 入口，双方共用新版第 18 层及其他模块。表中为设备图中位数，不含分词、捕图和仿真。

| 顺序 | 原三缓冲 Mega | 本版 Mega | 逐帧节省中位数 | 更快帧数 |
|---|---:|---:|---:|---:|
| [原版先](pair.json) | 15.8665 ms | 15.7814 ms | 85.0 μs | 214/214 |
| [新版先](reversepair.json) | 15.8746 ms | 15.7716 ms | 101.4 μs | 214/214 |

两轮动作逐位一致，整图仍为 1268 次调用，Gemma 占 19 次。逐长度校验覆盖 513–768，单层输出、K/V 和预留尾部均与原分离路径逐位一致。另在 3 号卡比较[新版分离与新版 Mega](splitcompare.json)，整图 15.805 → 15.766 ms，1353 → 1268 次调用。

## 硬件计数

2 号卡单层固定权重，预热 10 次，msprof op 采 5 次取中位数。流水时间按核平均，搬运量按核求和。详见[原版](oldhw.csv)、[新版](hw.csv)和[新版逐组计数](groups.csv)。

| 指标 | 原版 | 新版 |
|---|---:|---:|
| 单层耗时 | 398.85 μs | 393.19 μs |
| Cube 活跃时间 | 356.25 μs | 356.25 μs |
| Cube 活跃比例 | 89.81% | 91.07% |
| Vector 活跃时间 | 27.58 μs | 26.74 μs |
| Vector 活跃比例 | 6.95% | 6.83% |
| Cube 侧 MTE2 活跃时间 | 364.28 μs | 358.03 μs |
| GM 到 L1，含 L2 命中 | 1534.86 MiB | 1504.86 MiB |

32 个 Cube 和 64 个 Vector 均参与。Vector 指令活跃比例不包含全部搬运和等待，也无法单独量出两侧重叠时长。此次主要收益来自减少权重搬运。分阶段定位见[分离路径](stages.csv)，Mega 实际逐层数据见[17 层](layers.csv)。

## 复现

在仓库根目录加载 CANN 环境，指定设备和 FLASH_RT_PI05_CKPT。对照库在临时源码副本中构建。将 base 换成 qkv、rms 或 overlap 可单独保留一项改动。

```bash
D=benchmarks/pi05_950
B=$D/gemma_block
R=$(mktemp -d)
export PYTHONPATH="$PWD:${PYTHONPATH:-}" FLASHRT_NPU_FUSED_OPS=1
python "$B/reuse/build_reference.py" base "$R/base"
FLASHRT_NPU_GEMMA_MEGA=1 FLASHRT_NPU_BUILD_DIR="$R/new" bash scripts/npu/build_950.sh
old="$R/base/libflashrt_npu_950.so"
export FLASHRT_NPU_LIBRARY_950="$R/new/libflashrt_npu_950.so"
args=(--checkpoint "$FLASH_RT_PI05_CKPT" --data "$D/runtime/data")
python "$B/check.py" --reference-library "$old" --all
python "$B/reuse/bench.py" base="$old" new="$FLASHRT_NPU_LIBRARY_950" --out "$R/combined.json"
python "$B/paired_builds.py" --old-library "$old" "${args[@]}" --out "$R/pair"
python "$B/paired_builds.py" --old-library "$old" "${args[@]}" --new-first --out "$R/reverse"
bash "$B/profile/hardware/collect.sh" "$FLASHRT_NPU_LIBRARY_950" "$R/hw"
python "$B/profile/capture.py" "${args[@]}" --out "$R/profile"
python "$B/profile/export.py" "$R/profile" "$R/report" --groups "$R/hw/groups.csv"
```
