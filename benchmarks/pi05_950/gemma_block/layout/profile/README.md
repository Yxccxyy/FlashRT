# GateUp 与 Down 布局硬件计数

共享物理卡 7，Ascend 950DT 9582，L=666，BF16，32 Cube 和 64 Vector。布局 0 保持普通行优先，16 由 Vector 重排到 [1024,666,16]。使用固定随机输入与同一份权重分别执行两个独立内核。实验库 SHA-256 为 `d085c635684926e55f9e53c5b7f65bd5fbd19c0c1d75d4346258be921789e93a`。

[逐次记录](launches.csv)来自 msprof op 的 PipeUtilization、Memory、L2Cache 三组计数，预热 10 次后采样 5 次。[中位数](medians.csv)先对各核求均值，再按列取 5 次中位数。搬运量对各核求和。不同流水可重叠，指标也可能由不同回放轮次采得。Cube 非活跃时间由 AIC 时间减去 Cube 活跃时间得到，其中还包含启动、收尾和其他工作，不能直接归因于等待 Vector。

| 指标 | 普通布局 | 16 列分组 |
|---|---:|---:|
| GateUp 耗时 μs | 214.491 | 214.839 |
| GateUp Vector 活跃 μs | 15.847 | 17.203 |
| GateUp AIV MTE3 活跃 μs | 5.282 | 7.364 |
| GateUp AIV 写出 MiB | 20.8125 | 21.5625 |
| GateUp Cube 非活跃 μs | 4.183 | 4.527 |
| Down 耗时 μs | 115.799 | 116.463 |
| Down Cube 非活跃 μs | 4.592 | 4.686 |
| Down MTE1 活跃 μs | 44.805 | 45.770 |
| Down MTE2 活跃 μs | 107.006 | 106.424 |
| Down GM → L1 MiB | 422.508 | 424.508 |

增加 Vector 重排后，GateUp 的 Vector 和写出活跃时间分别增加 1.36 和 2.08 μs，算子耗时只增加 0.35 μs，与大部分新增工作被其他流水掩盖相符。Down 的 MTE2 活跃时间减少 0.58 μs，但 Cube 活跃时间保持 109.23 μs，整体未见加速。两项独立耗时中位数之和增加 1.01 μs。该差值仅用于拆解，应结合轮换权重的串联和整图实验判断取舍。

从仓库根目录加载 CANN 和 PyTorch 环境，将实验库路径赋给 LIB 并选择空闲设备。

```bash
P=benchmarks/pi05_950/gemma_block/layout/profile
R=$(mktemp -d)
ASCEND_RT_VISIBLE_DEVICES=7 bash "$P/collect.sh" "$LIB" "$R/run"
```

脚本保留 msprof 原始采样、库校验值与汇总表。使用新目录复测。
