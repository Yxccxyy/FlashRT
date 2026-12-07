# GateUp 硬件流水对照

从仓库根目录运行。先加载 CANN 9.2.2 和 PyTorch 环境，指定优化前后的两个生产库路径。两个版本都需要导出 `flashrt_npu_encoder_mlp`。单独的参数扫描库使用不同接口。

```bash
P=benchmarks/pi05_950/encoder_gu/pipeline/profile
R=$(mktemp -d)
ASCEND_RT_VISIBLE_DEVICES=4 bash "$P/collect.sh" "$OLD_LIB" "$NEW_LIB" "$R/result"
```

脚本在新目录保留原始硬件计数和 launches.csv。可单独运行 `python "$P/summarize.py" "$R/result" "$R/result"` 重新汇总。输入为固定的 BF16 随机激活和同一份打包权重，前缀长 666，32 个 Cube、64 个 Vector。跨层轮换权重和整图耗时需另测。

- [launches.csv](launches.csv) 每行对应一次硬件计数采样。msprof op 预热 10 次，采集 5 次。耗时是设备任务时长，流水指标先对参与核取平均，`mte2_max_us` 取最忙核，GM 到 L1 搬运量对全部 Cube 求和。GM 读可能命中 L2。比较版本时分别取 5 次中位数。
- [pipes.csv](pipes.csv) 仅来自旧版另一次 PipeTimeline 采集。旧版记录到核 0–5，排除报告丢包的 0 和 3。新版的可选 PipeTimeline 在 msprof 记录操作数时出现 507015 错误，未导出 trace.json，无法比较两版时间线。常规计数采集均成功，复测脚本只采集常规计数。每行对应一个未报告丢包的样本核。内段空隙是该流水首次活动和最后一次活动之间的空闲时间。交叠列按时间区间求交。不同采集模式的活跃时间口径可能不同，不能将时间线直接与硬件计数相减，也不能仅凭交叠判定等待原因。

已有独立导出的时间线时，可用 `python "$P/summarize.py" --timeline "$TRACE_DIR" "$R"` 汇总。输入目录应含一次完整采集的 trace.json 和名为 log 的控制台日志，用于剔除丢包核。
