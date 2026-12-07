# π0.5 动作专家 FlashAttention · Ascend 950DT

## 10 步动作

双相机、B=1 时，10 个动作位置与 8 个查询头组成 80 行。每个 Cube 处理 16 行，与两个 Vector 共用一组流水，5 组刚好覆盖全部查询。每组沿 K/V 按 128 行分块，采用三缓冲。每个查询只在本组内归约，保留 CANN 的累加顺序。精确长度图覆盖 523–778 行 K/V，缓存按 128 行对齐。固定桶在搬入 L1 时跳过填充，动作行紧接有效前缀。

共享物理卡 3，950DT BF16，666 行前缀和 10 行动作，固定桶容量 672 行前缀。用 18 层不同的 K/V 缓存交替回放，预热 10 轮后统计 100 轮中位数，每次回放耗时除以 18。CANN 精确长度为 16.385 μs，自研精确长度为 6.674 μs，固定桶为 6.867 μs。另测双缓冲与静态六面板，典型长度收益均小于 0.03 μs。

在仓库根目录加载 CANN 环境并指定 950 库后复测。精确长度覆盖 256 种长度、两种输入幅度和 BF16 舍入中点。固定桶用 4 张图随机切换全部 192 种文本长度，填充区写入 NaN。两项检查均与 CANN 精确长度输出逐位一致。

```bash
J=benchmarks/pi05_950/action_fa
python "$J/check.py" --horizon 10
python "$J/check_fixed.py" --horizon 10
python "$J/measure_short.py"
```

## 50 步动作

**图回放采用 [13 核三缓冲](buffering/README.md)**。下文保留初版 13 核双缓冲与 CANN 的对照数据。另有 [Split-KV 实验](split/README.md)，未启用。

在双相机 `state_prompt_mode="fixed"` 路径中，50 行动作 KV 在全局缓存中的起始地址由桶容量决定。每次回放由一个设备端 int32 标量给出有效前缀长度。Cube 搬入 L1 时跳过中间填充，紧接有效前缀放置动作行，使 Softmax 和 PV 的归约分组与精确长度路径一致。有效前缀加动作总共需要 5 或 6 个 128 行块。无需额外的缓存整理算子。

运行 `python benchmarks/pi05_950/action_fa/check_fixed.py --horizon 50` 可检查全部 192 种文本长度。脚本只捕获 4 张图，在同一张图中随机切换长度，把填充和尾部写成 NaN，逐位比较精确长度结果。

## 初版实现

在已有的非 Attention 融合基础上，只替换动作专家的 180 次双向 Attention。沿用 `FLASHRT_NPU_FUSED_OPS=1`。生产路径只编译选中的分块。适用范围为 BF16、50 步动作、有效 KV 长度 641～768，其他长度沿用原路径。SigLIP 和 Gemma 的 Attention 保持不变。

## 实测

共享 950DT 9582 的 0 号卡，CANN 9.2.2，π0.5 LIBERO，B=1，双相机，10 轮去噪。下表单位为 ms。两轮都按帧交替执行，两轮之间交换首次捕图和回放顺序。P95 表示 95% 的帧耗时不超过该值。FA 累计时间来自第 23 帧单独采集的 trace。

| CANN → 自研 | 整图回放中位数 | 整图回放 P95 | 180 次 FA 累计 | 自研更快 |
|---|---:|---:|---:|---:|
| [CANN 先捕图](measurements/paired.json) | 18.246 → 16.678 | 18.314 → 16.725 | 3.084 → 1.564 | 214/214 |
| [自研先捕图](measurements/reverse.json) | 18.238 → 16.676 | 18.297 → 16.694 | 3.101 → 1.557 | 214/214 |

[独立加载](measurements/serving.json)后，预热的 predict 中位数为 **17.410 ms**，P95 为 17.596 ms，包含分词与输入输出处理，不含仿真和渲染。[整图清单](measurements/inventory.csv)仍为 1353 次调用。原来每层的 CANN FA 已经是一次调用，本轮逐次替换后有 1309 次自研调用，另有 27 次 SigLIP 和 17 次 Gemma 的 CANN Attention。

### 为什么选每核 32 行

[单算子](measurements/micro.json)在长度 716 时，CANN、16 行、32 行分别为 17.32、7.76、7.98 μs。单独重复执行 FA 时，16 行略快。放回完整模型后，[逐帧对比](measurements/tiles.json)显示 32 行在 214/214 帧更快，整图中位数从 16.962 降到 16.672 ms。生产采用 **32×128**，13 个核组覆盖 400 行，最后一个核组只写有效的 16 行。

下表来自 `msprof op` 的 5 次采样中位数。活跃核指实际执行了 Cube 或 Vector 计算的核。流水时间按活跃核平均，各项存在重叠。GM 读写为各核计数之和，可能命中 L2，不能直接当作 HBM 流量。单算子计时、逐核采样和完整模型内的耗时应分别比较。

| 方案 | 活跃 Cube / Vector | 任务 μs | Cube 计算 μs | AIC MTE2 μs | Vector 计算 μs | GM 读 / 写 KB |
|---|---:|---:|---:|---:|---:|---:|
| [CANN](measurements/cann.json) | 8 / 16 | 18.37 | 5.24 | 6.31 | 3.30 | 8568 / 6344 |
| [16 行](measurements/m16.json) | 25 / 50 | 10.75 | 0.93 | 6.80 | 2.44 | 18119 / 200 |
| [32 行](measurements/m32.json) | 13 / 26 | 9.18 | 1.86 | 6.62 | 3.91 | 9518 / 200 |

32 行方案减少了重复读取 K/V 的核组数量，同时保留片上中间结果。这与整图收益一致。单凭上述计数无法把收益全部归因于某一级缓存。逐核原始指标在 [measurements](measurements/) 的 `*_cores.csv.gz` 中。

当前值得继续分析 K/V 搬入。32 行方案中，活跃 Cube 核的 MTE2 平均忙碌 6.62 μs，占核执行时间约 80%。搬运与计算可能重叠，下一步需要区分已被计算覆盖的搬运和真正阻塞流水的部分。

### 精度

- 两轮配对均对比 214 帧的原始动作和机器人动作，逐字节一致。独立运行的 token、动作文件及第 23 帧原始参考输出与仓库基线逐字节一致。
- 每种分块在长度 714～718 合计检查 248,832,000 个 BF16 输出，均与 CANN 逐位一致。生产库额外覆盖 641～768 每个长度、两档 Q 幅度、无效缓存填 NaN 和正负舍入中点。
- 相关回归测试 193 项通过，开启融合后另跑的 4 项模型测试通过。三组模拟三相机输入走回退路径，开关前后输出一致。
- profiler 停止时提示仍在记录，已核对两轮 trace 的模块和调用次数。整图回放计时与采样分开。
- 数据只覆盖本次硬件、软件版本和样本。没有测仿真成功率或真实机器人闭环。

## 算子怎么执行

以第 23 帧为例，666 个观测位置加 50 个动作位置，共 716 行 K/V。一次预测有 18 层 × 10 轮，每次调用都读取当前层的有效 K/V。观测 K/V 在 10 轮之间复用，动作 K/V 每轮更新。已有的 QKV 算子负责 RoPE 和写缓存。

| 步骤 | 数据与计算 |
|---|---|
| 分核 | Q 的 8 个头共享同一份 K/V 且无因果掩码。直接把连续的 Q 从 `[50,8,256]` 看作 `[400,256]`，每行独立做一次 Softmax。每核 M 行，每次沿 KV 处理 128 行。 |
| Cube 算分数 | Q 常驻 L0A。K/V 从原缓存双缓冲搬入。计算 `Q[M,256] × Kᵀ[256,128]`，Fixpipe 把 FP32 分数按行分给两个 Vector 核的 UB。 |
| Vector 算权重 | 分数乘 1/16，屏蔽末块无效列，维护逐行最大值。将减去最大值后的指数转成 BF16，直接按 NZ 排列并送入 L1。 |
| Cube 算加权和 | 计算 `P[M,128] × V[128,256]`。P 尚未除以分母，所以 Vector 可以同时累加 FP32 分母。QK 与 PV 的执行顺序为 QK₀、QK₁、PV₀、QK₂、PV₁…… |
| Vector 合并 | 最大值变化时，按 `exp(旧最大值 − 新最大值)` 缩放之前的分子和分母，再累加当前块。最后相除、转 BF16，写回 `[50,2048]`，交给原有 O 投影。 |

完整的 `[8,50,716]` 分数矩阵无需写回显存。每行由同一个核组处理所有 KV 块，省去跨核合并。进一步拆 KV 需要额外合并分子、分母和最大值，也会改变浮点加法顺序。

### 两个影响精度的细节

- CANN 9.2.2 在这个形状上使用 arch35 的 DN 路径。每 128 个指数分成 4 个连续的 32 元素组，组内顺序累加，再按 `(组0 + 组2) + (组1 + 组3)` 合并。直接用横向 ReduceSum 会改变舍入结果。
- 概率和输出转 BF16 都使用 `CAST_ROUND`。恰好位于两个数中间时向远离零的方向舍入。将 Q 置零使注意力退化为求平均，可以单独验证这个边界。

临时指数缓冲每行从 128 补到 136 个 FP32 元素，分散 Vector Gather 对 UB 的访问。补齐只改变片上地址。参考 CANN 算子仓 `attention/common/op_kernel/arch35/vf/` 下的 `vf_mul_sel_softmaxflashv2_cast_nz_dn.h` 和 `vf_basic_block_utils.h`。升级 CANN 后应重新对照舍入和归约结果。

[分核和同步](../../../csrc/npu/kernels/action_fa_950.h) · [Cube 流水](../../../csrc/npu/kernels/action_fa_cube_950.h) · [Vector 计算](../../../csrc/npu/kernels/action_fa_vec_950.h) · [模型调用](../../../flash_rt/npu/models/pi05/fast.py)

## 复测

下列整图命令会使用当前生产版本，紧凑双缓冲与新版的直接对照见[缓冲实验](buffering/README.md)。从仓库根目录执行。沿用[基线环境和数据](../README.md)，设置模型路径 `FLASH_RT_PI05_CKPT`、分词器路径和可用卡。微基准使用随机 BF16 输入，18 层分别持有 K/V，每次更新 Q 和末尾 50 行 K/V。每种长度预热 3 轮，再交替测 24 轮，每轮设备图耗时除以 18。整图对照使用真实观测，固定逐帧噪声，预热一遍后计时。

```bash
export PYTHONPATH="$PWD:${PYTHONPATH:-}" FLASHRT_NPU_FUSED_OPS=1
D="$PWD/benchmarks/pi05_950"
J="$D/action_fa"
R=$(mktemp -d "$D/runtime/fa.XXXXXXXX")
args=(--checkpoint "$FLASH_RT_PI05_CKPT" --data "$D/runtime/data")
bash scripts/npu/build_950.sh
bash "$J/build.sh"
python "$J/check.py" --horizon 50
python "$J/measure.py" --out "$R/micro.json"
python "$J/paired_tiles.py" "${args[@]}" --out "$R/tiles"
python "$D/paired_fusions.py" fa "${args[@]}" --out "$R/paired"
python "$D/paired_fusions.py" fa --new-first "${args[@]}" --out "$R/reverse"
python "$D/measure.py" --horizon 50 "${args[@]}" --out "$R/serving" --profile "$R/serving/trace"
python "$D/cann_inventory.py" "$R/serving/trace"
for f in tokens.json actions.npy raw_reference.npy; do
    cmp "$D/baseline/$f" "$R/serving/$f"
done
bash "$J/profile.sh" 716 cann 16x128 32x128
```
