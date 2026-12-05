# π0.5 门控 AdaRMSNorm 的 50 核与 64 核对照

在 Ascend950DT_9582 的 7 号卡上测试，CANN 9.2.2，B=1。**建议保留每核一行作为默认分配**。正式构建使用每核一行。复现 64 核实验时，在临时副本应用[拆行补丁](split_rows.patch)。

## 为什么 50 行不能直接均分给 64 个核

每行是一个动作位置。输入残差为 FP32 [50,1024]，分支为 BF16 [50,1024]，gate、gamma 为 BF16 [1024]，shift 为 FP32 [1024]。输出为更新后的 FP32 残差和 BF16 归一化结果，各 [50,1024]。每行的 1024 个数共享一个均方根。该算子使用向量核 AIV，无矩阵乘。

| [分核实现](../../../../csrc/npu/kernels/gated_ada_950.cpp) | 每个核做什么 | 总共计算几次整行平方和 |
|---|---|---:|
| 50 核 | 每核读一行，在核内归约并写回两个输出 | 50 |
| 64 核 | 前 36 核仍各处理一行。后 28 核每两个读同一行，各自归约，只读取各自半行的 gamma 和 shift，各写 512 列 | 64 |

拆行后所有核都有有效输出，两个核之间无需同步，也保持了原有归约次序。代价是多算 14 次平方和，且仍有 36 个核承担完整工作。其他行数继续使用原分配。这个实验只检验这一种拆法。

## 实测结果

| 指标 | 50 核 | 64 核 |
|---|---:|---:|
| msprof 单次任务耗时中位数 | 3.152 µs | 3.478 µs |
| 5 次任务耗时范围 | 2.897–3.665 µs | 3.211–4.162 µs |
| 不开 profiler，重复图回放的两轮单次中位数 | 1.917、1.910 µs | 2.109、2.054 µs |
| 整图内 360 次门控调用合计 | 0.9351 ms | 1.0016 ms |
| 整图内单次门控平均耗时 | 2.597 µs | 2.782 µs |
| 另 10 次无门控合计 | 0.0280 ms | 0.0358 ms |
| 214 帧图回放中位数 | 26.785 ms | 26.873 ms |
| 214 帧接口中位数 | 27.683 ms | 27.944 ms |

三种计时分开看。msprof 对独立调用预热 10 次后采硬件计数器。无 profiler 的[单算子脚本](../../measure_gated_ada.py)重复使用相同输入，每张图 64 次调用，30 次计时，两个版本按 50、64、64、50 顺序交叉运行。实际模型会切换层和张量，算子累计取第 23 帧独立追踪。214 帧延迟取第二遍，期间无捕图。共享机器上接口耗时还受 CPU 和其他进程影响，不能把接口差额全部归给算子。两版整图追踪均有 3795 个内核。

[50 核单算子](50/micro.json) · [复测](50/repeat.json) · [整图](50/summary.json) · [内核统计](50/operators.csv)

[64 核单算子](64/micro.json) · [复测](64/repeat.json) · [整图](64/summary.json) · [内核统计](64/operators.csv)

两版各通过 50 行带门控和无门控各 128 组随机输入，另测 1、65、100 行。两种输出与 Torch 逐元素一致。214 帧 token、动作和第 23 帧独立噪声下的原始输出与基线文件逐字节一致。未测闭环成功率。

## msprof 看到的瓶颈

| 硬件指标 | 50 核 | 64 核 |
|---|---:|---:|
| 有非零写回的块数 | 50 | 64 |
| 最慢块耗时 | 2.415 µs | 2.804 µs |
| 向量计算活跃占比 | 12.48% | 10.77% |
| 标量流水活跃占比 | 43.37% | 49.68% |
| 搬入 MTE2 活跃占比 | 36.45% | 34.39% |
| 写回 MTE3 活跃占比 | 10.87% | 9.58% |
| 向量等待占比 | 32.55% | 28.39% |
| 写回等待占比 | 44.49% | 39.04% |
| GM 到 UB 搬入总量 | 712.5 KiB | 828 KiB |
| 写回总量 | 300 KiB | 300 KiB |
| 各块 L2 读命中率均值 | 56.18% | 63.00% |

[每次采集与分组统计](launches.csv)中，all 表示全部块，full 和 half 分别表示 64 核方案的整行和半行组。task_us 是整次任务耗时，分组行重复展示同一个值。表中比例先在各块间取平均，再取 5 次采集的中位数。不同流水可重叠，比例不能相加，向量活跃占比也不能直接换算成峰值算力利用率。[昇腾资源冲突指标说明](https://www.hiascend.com/document/detail/zh/CANNCommunityEdition/850alpha001/devaids/optool/atlasopdev_16_0100.html)

- **多读了 16.2%。** 拆分的每行额外读 4 KiB 残差、2 KiB 分支和 2 KiB gate，14 行共 112 KiB 有效载荷。计数器还包含其他流量，实测多 115.5 KiB。GM 到 UB 的数据可能命中缓存，不能据此判定 HBM 带宽已满。
- **半行并未稳定提前结束。** 整行组每块平均耗时的中位数为 2.211 µs，半行组为 2.440 µs。半行组标量活跃占比约 59.5%，仍有完整归约和额外地址计算。仅凭计数器无法把差额精确归因到某条指令。
- **有优化空间。** 50 核时向量活跃约 12.5%，向量加载和存储冲突分别约 2.83% 和 0.25%。结合代码中搬入、计算和写回之间的两次整段等待，优先验证流水重叠。等待占比只能提示方向，不等于可直接消除的时间。

工具提示子块数超过 108 时动态插桩可能缺失。已核对两组每次的流水、访存、冲突和缓存表均覆盖全部块编号，且每块耗时和写回非零。两组均保留任务耗时居中的第 2 次逐核 CSV。

[50 核流水](50/PipeUtilization.csv) · [访存](50/Memory.csv) · [等待](50/ResourceConflictRatio.csv)

[64 核流水](64/PipeUtilization.csv) · [访存](64/Memory.csv) · [等待](64/ResourceConflictRatio.csv)

## 下一步优先验证什么

1. **把搬入和计算重叠。** 当前 gate、gamma、shift、残差和分支全部搬完才开始计算。先搬残差、分支和 gate，发出第一组完成事件，再搬 gamma 和 shift。第一段向量计算做门控、残差和归约，第二段才等待 gamma 和 shift。比较向量等待、最慢核时间和整图累计时间。拆成两段向量代码也有额外开销，需要实测。
2. **提前写回残差。** FP32 残差在第一段已就绪，可尝试与归一化和调制并行写回。与第一项分别测试，确认 MTE3 等待是否缩短。
3. **缩短核内归约依赖。** 当前把 8 个部分和写入片上缓冲区 UB，经过屏障再读回。可试寄存器内拼接，保留原归约和 BF16 舍入顺序。关注寄存器压力和逐元素精度。
4. **若继续研究 64 核负载均衡**，可将 400 个配对归约块分给 64 核，每核 6 或 7 块。需要共享部分和、跨核同步和第二阶段调制。先测同步成本。当前只有 51,200 个元素，新增开销可能抵消节省的时间。

每次推理有 360 次带门控调用。若每次节省 0.2 µs，合计可省约 0.072 ms。以整图回放和动作一致性作为最终判断依据。

## 复测

在仓库根目录按[基线说明](../../README.md)配置 Python、CANN、可见设备及缓存目录。补丁对应共享数学函数拆分前的单文件实现。下面从提交 `18106fcb` 取出该文件，在独立目录编译，不覆盖默认库。可用 MindStudio Insight 打开各次输出的 `visualize_data.bin`。单算子入口在 CPU 构造固定随机输入后搬到 NPU，采集范围仅匹配目标内核。

```bash
set -e
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
D="$PWD/benchmarks/pi05_950"
mkdir -p "$D/runtime"
out=$(mktemp -d "$D/runtime/cores.XXXXXXXX")
for n in 50 64; do
  src="$out/src-$n"
  mkdir -p "$src/csrc/npu/kernels" "$src/scripts/npu"
  cp scripts/npu/build_950.sh "$src/scripts/npu/"
  cp csrc/npu/{abi.h,dispatch_950.cpp} "$src/csrc/npu/"
  cp csrc/npu/kernels/*950* "$src/csrc/npu/kernels/"
  git show 18106fcb:csrc/npu/kernels/gated_ada_950.cpp > "$src/csrc/npu/kernels/gated_ada_950.cpp"
  if [ "$n" = 64 ]; then
    patch "$src/csrc/npu/kernels/gated_ada_950.cpp" < "$D/gated_ada/cores/split_rows.patch"
  fi
  FLASHRT_NPU_BUILD_DIR="$out/$n" bash "$src/scripts/npu/build_950.sh"
  (
    export FLASHRT_NPU_LIBRARY_950="$out/$n/libflashrt_npu_950.so"
    python "$D/measure_gated_ada.py" > "$out/$n/micro.json"
    cd "$out/$n"
    msprof op --output="$PWD" --kernel-name='*gated_ada_950*' \
      --aic-metrics=PipeUtilization,Memory,MemoryUB,L2Cache,ArithmeticUtilization,ResourceConflictRatio \
      --launch-count=5 --warm-up=10 --replay-mode=kernel \
      "$(which python)" "$D/profile_gated_ada.py" --calls 5
    python "$D/summarize_gated_ada.py" "$PWD" > launches.csv
  )
done
```

比较两种分核方式的整图耗时时，沿用[整组融合复测](../../README.md#整组融合复测)中的模型命令，固定 `FLASHRT_NPU_FUSED_OPS=1`。分别让 `FLASHRT_NPU_LIBRARY_950` 指向两份编译产物，使用独立进程重建图。当前版本还会启用其他融合，整图耗时需重新测量。
