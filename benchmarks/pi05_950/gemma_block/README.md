# Gemma 2B 单层 MegaKernel

[最新实测](reuse/README.md)包含 FA 尾部与 O 投影并行、QKV 权重复用和多行 RMSNorm。

[Vector 与 Cube 并行实验](layout/README.md)记录了四种 GateUp 写回布局和 O 投影残差预处理的实测结果。

以下为首次合并六段计算的基线。当前版本同时优化了分离和 Mega 路径的 GateUp，三缓冲版本的性能及复现命令见[三缓冲与跨阶段预取](../encoder_gu/pipeline/README.md)。

编译宏 `FLASHRT_NPU_GEMMA_MEGA` 默认关闭。开启后，在 950DT 的 BF16 融合路径上，前缀长度 513–768 时，前 17 层各调用一次 [gemma_block_950](../../../csrc/npu/kernels/gemma_block_950.cpp)。其他长度沿用分离路径。第 18 层只执行 RMSNorm 和 QKV，写完 KV 即返回。开启宏的库仍导出全部独立内核。

## 实测

昇腾 950DT 9582，共享物理卡 4，CANN 9.2.2，B=1，双相机，50 步动作，10 轮去噪。两张图共享权重，预热后逐帧交替执行，第二轮交换起始顺序。整图时间为设备图回放，不含分词、建图和仿真。

| 对照 | 分离整图中位数 ms | Mega 整图中位数 ms | 分离 / Mega 整图 P95 ms | Mega 更快帧数 |
|---|---:|---:|---:|---:|
| [分离先运行](pair.json) | 16.2961 | 16.2818 | 16.3127 / 16.3169 | 151 / 214 |
| [Mega 先运行](reverse.json) | 16.2963 | 16.2957 | 16.3416 / 16.3109 | 124 / 214 |

另采第 23 帧，前缀长 666。完整层耗时取前 17 层各自内核执行时间之和的平均值。上表链接中的 `full_layer_us` 保留了每层数据。

| 指标 | 分离 | Mega |
|---|---:|---:|
| 完整层调用次数 | 6 | 1 |
| Gemma 调用次数 | 104 | 19 |
| 整图调用次数 | 1353 | 1268 |
| 第一轮完整层平均 μs | 423.471 | 423.022 |
| 第二轮完整层平均 μs | 423.492 | 423.502 |
| 第一轮 Gemma 累计 ms | 7.2305 | 7.2237 |
| 第二轮 Gemma 累计 ms | 7.2318 | 7.2323 |

调用减少 85 次，整图中位数变化不足 0.1%。两轮单层耗时变化方向不同，目前没有明显提速。保留分离实现为默认。

两轮各 214 帧原始输出和最终动作逐字节一致。[单层测试](check.py)覆盖全部 256 种长度，逐位比较输出、K、V，并确认两条路径均保留缓存尾部 50 行。未测仿真任务成功率。

## 实现范围

每层启动 32 组，每组 1 Cube 和 2 Vector。依次执行 RMSNorm、QKV 与 RoPE、FA、O 与残差归一化、GateUp 与 GeGLU、Down 与残差。QKV 只用其中 30 组，全部组参与阶段间的五次 `SyncAll<false>()`。每层 KV 直接写入动作专家缓存。

本版沿用分离内核的分块、舍入顺序和 GM 中间结果。工作区每行需要 20480 个 BF16，长度 666 时约 26.02 MiB。GateUp 输出复用先前 Q、FA、O 的临时空间。后续可单独测量同步等待，再评估减少 GM 读写或跨阶段预取。

## 复现

`paired.py` 对比分离和 Mega，`paired_builds.py --old-library PATH` 对比两个 Mega 构建（见[构建对照](reuse/README.md#复现)）。两者均可传 `--horizon 10` 运行当前主测配置，省略时仍用 50，便于复现上表。每次对照的两条路径使用相同动作长度、噪声和 10 轮去噪。检查两种起始顺序的 `summary.json`，其中 `horizon` 记录动作长度，`saved_ms.p50` 是逐帧节省时间的中位数。两种动作长度应分别对照。

在仓库根目录加载 CANN 环境，按[基线说明](../README.md)设置设备、权重和数据路径。每次换库需重启推理进程并重新捕获图。若指定了 `FLASHRT_NPU_LIBRARY_950`，确认它指向本次构建的库。

```bash
export PYTHONPATH="$PWD:$PYTHONPATH" FLASHRT_NPU_FUSED_OPS=1
FLASHRT_NPU_GEMMA_MEGA=1 bash scripts/npu/build_950.sh
D=benchmarks/pi05_950
R=$(mktemp -d)
python "$D/gemma_block/check.py" --all
args=(--horizon 10 --checkpoint "$FLASH_RT_PI05_CKPT" --data "$D/runtime/data")
python "$D/gemma_block/paired.py" "${args[@]}" --out "$R/pair"
python "$D/gemma_block/paired.py" "${args[@]}" --out "$R/reverse" --new-first

# 恢复默认分离实现
FLASHRT_NPU_GEMMA_MEGA=0 bash scripts/npu/build_950.sh
```
