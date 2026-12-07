# π0.5 动作专家四种矩阵乘的 950DT 基线

[M=10 和 M=50 动作 MLP 特化与逐位验证](mlp.md)包含当前两种动作长度的单算子对比。下文保留早期 M=50 基线。

2026-12-05，FlashRT `231c810d`，B=1，BF16，动作长度 50。每层 4 次矩阵乘，18 层重复 10 轮，共 720 次。两份完整模型 trace 中合计 **5.479 ms**，约占整图内核时间的 **25.1%**。另有 20 次动作输入输出投影，本表只分析层内四种。调用见 [decoder_step_fast_nocat](../../../flash_rt/npu/models/pi05/fast.py)。

后续已实现[动作专家 Down 静态矩阵乘](down/README.md)和[Gate+Up 与 GeGLU 融合](gate_up/README.md)，随后将 [Gated AdaRMSNorm 与 Gate+Up 联合执行](ada_gu/README.md)，并完成了[动作专家 QKV、RoPE 和 KV 写入融合](qkv/README.md)。随着[动作专家 O 投影](out/README.md)接入，四种投影都使用自研内核。本文保留接入前的 CANN 基线。

## 耗时

单位为每次调用的 µs。逻辑计算为 `[50,K] × [K,N]`，实际权重按 `[N,K]` 连续存放。

| 投影 | K | N | 模型内平均 | 重复同一权重 | 轮换 18 份权重 | msprof 中位数 |
|---|---:|---:|---:|---:|---:|---:|
| QKV | 1024 | 2560 | 5.44 | 6.00 | 6.02 | 5.95 |
| O | 2048 | 1024 | 6.10 | 6.50 | 6.73 | 6.63 |
| Gate+Up | 1024 | 8192 | 9.41 | 7.46 | 9.44 | 8.94 |
| Down | 4096 | 1024 | 9.48 | 8.10 | 8.88 | 10.62 |

- [模型内](model.csv)取前一轮共享卡 1 的两份第 23 帧 trace，每种投影各 360 个样本。图中交错执行归一化、Attention 等操作。
- [独立图回放](replay.json)在物理卡 4 上用随机输入，固定 X，分别重复同一权重或轮换 18 份独立权重。每张图连续执行 18 次同一种投影，预热 5 次图回放后，取 30 次设备计时除以 18 的中位数。Gate+Up 单权重计时比轮换低 21%，后续筛选优先比较轮换，最终以完整模型为准。
- [msprof](msprof.csv)在卡 4 上对每种投影预热 10 次，采集 5 次。每项开始前 npu-smi 均未显示卡 4 有其他进程。工具重放和缓存状态会影响耗时。单独看 Down，采样范围为 9.66–10.86 µs。三种实验只能各自与同口径的候选实现对照。

## 流水与内核选择

Ascend 950DT 9582，CANN 9.2.2，PyTorch 2.10.0，torch-npu 2.10.0.post7。下表为各流水活跃时间比例，每次先按同类核求平均，再取 5 次中位数。各流水可重叠，分母为相应核的执行时间。Scalar 比例不能直接折算成模板化可节省的时间。

| 投影 | CANN key | 核数 | Cube | AIC Scalar | MTE2 | Fixpipe | Vector |
|---|---:|---|---:|---:|---:|---:|---:|
| QKV | 65602 | 32C | 15.66% | 36.47% | 58.16% | 32.02% | — |
| O | 65602 | 32C | 11.08% | 31.67% | 63.53% | 26.71% | — |
| Gate+Up | 65602 | 32C | 31.59% | 30.31% | 75.81% | 34.32% | — |
| Down | 4162 | 32C+64V | 19.73% | 41.63% | 42.37% | 58.64% | 2.29% |

根据本机 CANN 9.2.2 的 MatMulV3 内核名和 tiling key 定义，65602 对应 BASIC、A 全载。三种投影都已经利用了小 M。模板化实验需要保持分块、布局和流水相同，单独比较运行时参数与编译期常量，再测重排和融合。还需检查生成指令，避免过度展开。

### Down 为何使用 Vector

4162 对应 Stream-K。Cube 沿 K 计算部分和，经 Fixpipe 写入 GM 中的 FP32 工作区。Vector 等待同步，读入部分和并依次相加，舍入为 BF16 后写回。Vector 算术活跃约 2.3%，单看这个数无法判断同步和搬运成本。

本机依据位于 `$ASCEND_TOOLKIT_HOME/opp/built-in/op_impl/ai_core/tbe/impl/ops_nn/ascendc/` 下。

- `mat_mul_v3/arch35/mat_mul_tiling_key.h`、`mat_mul_v3_tiling_key_public.h` 和 `mat_mul_v3.cpp` 给出字段、枚举和分派。
- `common/blaze/gemm/kernel/kernel_matmul_streamk.h` 的 ProcessOnAiv 包含跨核等待和 SyncAll。
- `common/blaze/epilogue/block/block_epilogue_matmul_streamk.h` 第 137–176 行执行读取、FP32 顺序归约、转换和写回。

**从计数器反推，最符合数据的是 N 分 4 块、K 分 8 段，每核负责 50×256 输出的一段 K=512。** 未直接读取运行时 tiling 结构。依据如下。

1. 完整 FP32 输出为 200 KiB。实测 32 个 Cube 各写 50 KiB，合计 1600 KiB，恰好是 8 份。
2. 每核 GM→L1 为 306.375 KiB，与输入 50×512 的 50 KiB 和权重 512×256 的 256 KiB 吻合。
3. Vector 合计 GM→UB 约 1616–1632 KiB，写回 100 KiB，与 BF16 输出 50×1024 一致。

### 下一步如何比较 Down 分块

以下均使用 32 个 Cube。假定各核独立读取所需 A，B 合计 8192 KiB，跨核部分和经 GM 读写一次。表中为逻辑搬运估算，未计最终输出、同步及对齐。缓存会影响实际 HBM 流量。

| K 分段 | 每核 N | 每核 K | A 合计 KiB | 部分和往返 KiB | A+B+部分和 KiB |
|---:|---:|---:|---:|---:|---:|
| 1 | 32 | 4096 | 12800 | 0 | 20992 |
| 2 | 64 | 2048 | 6400 | 800 | 15392 |
| 4 | 128 | 1024 | 3200 | 1600 | 12992 |
| 8 | 256 | 512 | 1600 | 3200 | 12992 |

纯 Cube 可以省去归约，但 A 重复读取会增加。先以 8 段顺序归约建立逐位对照，再测其他分块。改变 K 分段可能改变 FP32 累加顺序，即使最后都转 BF16 也应单列精度结果。

## 模板边界和初始试验顺序

1. 动作专家先做 Down，再做 Gate+Up 与 GeGLU、QKV 与 RoPE/KV 写入、O 与后处理。将 M=50 和各投影 K/N、分块、缓冲尺寸作为局部模板参数。其他动作长度保留通用路径。沿用现有总开关。
2. 完成后回看已有动作专家 RoPE、Gated AdaRMSNorm，检查已经常量化的部分，保留动态 KV 偏移。
3. Gemma 观测编码器单独评估已有 QKV、Gate+Up 模板。序列长度随相机和文本变化，优先固定分块及特征维，保留有效行数。
4. 输入处理独立评估固定图像尺寸、通道布局和 patch 分块。相机数、文本长度等变化维度按实际收益选择特化。各模块可复用底层搬运原语，不引入覆盖整条模型的模板类。

## 复测

在仓库根目录加载上述 CANN 和 PyTorch 环境。脚本打印运行目录，包含每次采样的 CSV 和 MindStudio Insight 的 visualize_data.bin。[汇总表](summary.csv)的 launch 列给出耗时居中的样本编号。

```bash
export ASCEND_RT_VISIBLE_DEVICES=4
D=benchmarks/pi05_950/action_mm
bash "$D/profile.sh"
# RUN 指向脚本打印的目录。A、B 分别指向两次完整模型的独立 trace 目录。
python "$D/model_trace.py" "$A" "$B" > "$RUN/model.csv"
python "$D/table.py" "$RUN" > "$RUN/summary.csv"
```
