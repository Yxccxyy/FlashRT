# 动作专家 Attention 输出投影

## 10 步动作

M=10 时将 Cube 的行块缩至 16，仅写回 10 个动作。32 个 Cube 各负责 32 列，独立完成全 K 归约。每次搬入并计算 256 个 K 通道，使用两份 L0 缓冲。该组合在本轮 7 个候选分块中最快。

[单算子实测](m10.json)在共享 950DT 1 号卡上轮换 18 层权重，计时 42 轮。CANN MatMul 中位数为 5.203 μs，特化后为 3.852 μs，降低 26.0%。每个候选校验 900 个输出，均逐位一致。

加载 CANN 环境并指定设备后，在仓库根目录复测。历史 50 步实验仍采用脚本默认参数。

```bash
P=benchmarks/pi05_950/action_mm/out
bash "$P/build.sh"
PYTHONPATH="$PWD:${PYTHONPATH:-}" python "$P/measure_out.py" --chunk 10
```

## 50 步动作历史实验

950DT 上将每层的 `[50,2048] × [2048,1024]` BF16 投影从 CANN MatMul 换成固定形状的 Cube 内核。Attention 继续使用 CANN。重新编译并加载模型后，动作长度 50 的路径沿用 `FLASHRT_NPU_FUSED_OPS=1`。其他长度保留原实现。

## 整图结果

**图回放中位数从 19.799 ms 降到 19.602 ms，下降约 1.00%。** 在共享卡 0 上，B=1、双相机、10 轮去噪。两条路径使用同一个新编译的库，分别捕图。对照恢复 `4ad7276f` 的稠密 O 权重和 CANN 调用。双方均使用重构后的 QKV，隔离 O 投影的收益。

| 指标 | CANN | 自研 |
|---|---:|---:|
| 回放中位数 ms | 19.799 | 19.602 |
| 回放 P95 ms | 19.867 | 19.639 |
| 第 23 帧 O 投影累计 ms | 1.086 | 0.902 |
| O 投影单次平均 µs | 6.031 | 5.009 |
| O 投影调用次数 | 180 | 180 |
| 整图调用次数 | 1620 | 1620 |

[逐帧对照](frames.csv)先预热一遍，再使用相同输入和噪声逐帧交替先后顺序。214 帧全部更快，逐帧节省时间的中位数为 0.201 ms。两遍原始输出和动作均逐字节一致。计时不含分词和建图，未测闭环成功率。

[单帧采样](summary.json)中 O 投影耗时下降 16.94%。[各投影统计](projections.csv)和[调用分类](inventory.csv)显示，动作专家每层仅剩 Attention 使用 CANN。整图非 Attention 的 CANN 调用从 631 降至 451，见[替换计划](../../cann_plan.md)。

[独立复测](serving.json)的连续观测第二遍回放中位数为 19.582 ms。分词、214 帧动作和第 23 帧固定噪声下的原始输出与历史基线逐字节一致。[独立算子统计](operators.csv)中仍有 218 次 CANN 矩阵乘，包含动作输入输出投影、视觉和观测编码器投影。

## 实现

- [权重准备](../../../../flash_rt/npu/models/pi05/fast.py)在加载时把每层权重排成 `[32,128,32,16]` 的 NZ 分块，释放原始设备权重。
- [O 投影](../../../../csrc/npu/kernels/action_out_950.h)分给 32 个 Cube，每核负责 32 列，独立完成整个 K 维归约。FP32 累加到最后，通过 Fixpipe 舍入至 BF16，直接写出有效的 50 行。无需 Vector 和临时归约空间。
- [QKV 与 O 共用的矩阵乘](../../../../csrc/npu/kernels/action_mm_950.h)按模板固定 K、列宽及两级分块。O 每核在 L1 为对齐至 64 行的输入预留 256 KiB，为权重预留 128 KiB。MTE2 按 K=256 提前发起八组搬运，MTE1 按 K=128 双缓冲送入 Cube。QKV 保留原分块及后续旋转。

## 单算子选择

两轮均在共享卡 0 上轮换 18 层权重，每轮轮换各候选执行顺序。表中为每层耗时中位数。同一轮内比较，逐位校验放在计时范围外。

| [首轮](sweep.json) | Cube 数 | µs | 与 CANN 逐位一致 |
|---|---:|---:|---|
| CANN | 32 | 6.683 | 基准 |
| 每核 32 列，完整 K | 32 | 5.255 | 是 |
| 每核 64 列，完整 K | 16 | 5.499 | 是 |
| Split-K 两段 | 32 | 6.558 | 否 |
| Split-K 四段 | 32 | 5.684 | 否 |
| Split-K 八段 | 32 | 6.703 | 否 |

首轮共九种配置，每种核对 936 组输出。完整 K 的六种配置均通过。三种 Split-K 均改变了 FP32 加法顺序，最大绝对差为 0.015625，仅保留在实验库中。Down 投影此前需要八段归约才能匹配 CANN，本层的结果说明两种形状需要分别验证。

[第二轮](inner.json)固定搬运分块为 256，对比 Cube 单次计算的 K 长度。32 核下 K=64、128、256 分别为 5.903、5.592、5.577 µs。后两者差距约 0.015 µs。正式库采用 128，其 P95 略低，两组 L0A 缓冲合计只占 32 KiB。

## msprof

[独立采样](msprof.csv)每种内核 5 次，流水指标先在参与核之间求平均，表中取 5 次中位数。

| 指标 | CANN | 自研 |
|---|---:|---:|
| 内核耗时 µs | 6.836 | 5.817 |
| Cube 活跃 µs | 0.621 | 0.621 |
| MTE2 活跃 µs | 3.634 | 3.702 |
| MTE2 活跃占比 | 63.82% | 77.53% |
| 每核 GM 到 L1 搬运 KiB | 328.375 | 328.125 |

两者的计算时间与搬运量接近。新内核的总时间缩短，MTE2 活跃占比上升。流水可重叠，该比例不能直接解释为等待时间。若继续优化，可测量提前搬运 O 权重能否掩盖部分延迟，同时留意每核都需要读取整份 200 KiB 输入。

## 复测

在仓库根目录沿用[基线环境](../../README.md)，指定可见卡和模型路径。

```bash
export FLASHRT_NPU_FUSED_OPS=1
D="$PWD/benchmarks/pi05_950"
J="$D/action_mm/out"
bash scripts/npu/build_950.sh
bash "$J/build.sh"
R=$(mktemp -d "$D/runtime/action_out/retest.XXXXXXXX")
python "$J/measure_out.py" --variants 1x{32,64}x{256,512,1024} 2x64x256 4x128x256 8x256x256 --rounds 42 --out "$R/sweep.json"
python "$J/measure_out.py" --variants 1x{32,64}x256x{64,128,256} --rounds 60 --out "$R/inner.json"
python "$J/paired_model.py" --checkpoint "$FLASH_RT_PI05_CKPT" --data "$D/runtime/data" --out "$R/model"
python "$D/cann_inventory.py" "$R/model/new"
bash "$J/profile.sh" 1x32x256
```

候选名称依次为 K 分段数、每核列数、搬运分块和可选的 Cube 计算分块。实验脚本报告所有候选的差异，包括预期有舍入差异的 Split-K。
