# π0.5 固定文本长度分桶验证

用同一份 950DT BF16 权重对照 `exact` 和 `fixed`。脚本启用自研融合算子，分别用分离库和 Mega 库运行。模型加载时捕获四张固定图，精确长度图在首次遇到对应文本长度时捕获。

当前脚本默认测 [M=10](../m10/README.md)。以下历史数据使用 `--horizon 50`。

## 固定桶输入更新（M=10）

同一个桶连续收到等长提示时，token 内容仍可能改变。每帧更新语言嵌入并清零填充区，只有长度变化时才写有效前缀长度和动作 RoPE。使用稠密掩码时只改有效性发生变化的列。每张图独立记录长度，初始状态为满桶。

在 950DT 9582 的 3 号卡上，按[历史 214 帧](../baseline/tokens.json)的长度顺序生成 BF16 嵌入。全部落在 160 桶，其中 194 帧与前一帧等长。逐帧核对嵌入、有效长度、RoPE 和适用的掩码，均与 `eddbdc5d` 一致。随后交替计时 10 遍，每次更新后同步当前流。CANN 9.2.2，torch_npu 2.13.0。

| 输入更新耗时 | 原版中位数 | 本版中位数 | 原版均值 | 本版均值 |
|---|---:|---:|---:|---:|
| 原生注意力 | 66.94 μs | 28.83 μs | 67.18 μs | 34.52 μs |
| 两张稠密掩码 | 97.77 μs | 29.10 μs | 97.79 μs | 34.43 μs |

在仓库根目录执行 `PYTHONPATH=.:${PYTHONPATH} python benchmarks/pi05_950/fixed_prompt/measure_update.py` 即可复测，无需权重。计时仅覆盖设备上已有嵌入后的输入更新与同步，不含分词、查表、捕图或图回放。

## 950DT 历史整图实测（M=50）

LIBERO 第一条轨迹共 214 帧，文本长度 152–156。精确长度模式在线捕获 5 张图。固定模式预先捕获 4 张图，整条轨迹只使用 160 桶。两遍回放的原始 50×32 动作和最终 50×7 动作均逐位一致。

| 路径 | 首遍主机累计，exact → fixed | 预热后设备回放中位数，exact → fixed | 每次调用内核数，两种模式相同 |
|---|---:|---:|---:|
| [分离，0 号卡](split.json) | 4.781 → 3.733 s | 15.824 → 15.994 ms | 1353 |
| [Mega，4 号卡](mega.json) | 4.573 → 3.717 s | 15.763 → 15.912 ms | 1268 |

固定模式把捕图开销移到了模型加载阶段，表中首遍主机累计不包含加载。两张卡均为共享环境，应在同一行内比较。预热后固定模式的设备回放增加约 1%。第 23 帧（从零计）Mega 路径的 180 次动作 FA 合计由 1.500 增至 1.638 ms，Gemma 19 次调用合计由 6.698 增至 6.702 ms。

[分离](split_boundaries.json)和 [Mega](mega_boundaries.json) 各测 18 个边界案例，两类动作和全部有效 K/V 均逐位一致。长度 1 和 78 的两例也得到一致结果。修改填充区嵌入未改变任何动作。

## 复测

在仓库根目录加载 CANN 和 PyTorch 环境，设置 `ASCEND_RT_VISIBLE_DEVICES` 与 `FLASH_RT_PI05_CKPT`，准备 LIBERO 数据。

```bash
D=benchmarks/pi05_950
R=$(mktemp -d)
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
for mega in 0 1; do
    FLASHRT_NPU_GEMMA_MEGA=$mega FLASHRT_NPU_BUILD_DIR="$R/lib$mega" bash scripts/npu/build_950.sh
    export FLASHRT_NPU_LIBRARY_950="$R/lib$mega/libflashrt_npu_950.so"
    python -u "$D/fixed_prompt/check.py" --horizon 50 --checkpoint "$FLASH_RT_PI05_CKPT" \
        --data "$D/runtime/data" --out "$R/run$mega" --require-bitwise
done
```

`--frames 2 --no-profile` 可缩短真实观测回放，仍覆盖四桶边界。定位数值差异时可去掉 `--require-bitwise`，查看逐项误差。

## 测试范围

- `frames.csv` 记录每帧文本长度、命中桶、两种模式的设备回放耗时与主机耗时，以及原始动作和输出动作的误差。主机计时覆盖 `set_prompt` 和同步 `infer`。图像解码、状态归一化和噪声生成在计时外完成。
- `summary.json` 汇总第一遍和预热后第二遍的数据。两种模式逐帧交替执行，第二遍交换顺序。第一遍包含精确长度模式首次遇到新长度时的捕图成本。固定模式已在模型加载时完成捕图，`load_with_buckets_s` 包含权重加载和四张图的捕获，不能直接看作捕图时间。单独采集一帧的两种模式 trace，检查 Gemma 分离或 Mega 路径，以及 180 次动作专家自研 FA 均按预期运行。
- `boundaries.json` 使用同一帧真实双相机和噪声，截断或重复真实文本 token 来构造不同长度。检查同桶长短切换、跨桶切换、192 上限和 193 拒绝，并逐层比较有效前缀与最后一轮动作的 K/V，跳过填充区。额外将填充区语言嵌入改写为非零值，要求两种动作输出逐位不变。
- 双相机场景下，长度为 1、78 的短文本在 `exact` 模式下分别只有 563、640 个动作 K/V 位置，低于自研动作 FA 支持的 641 下限，因此会走 CANN。对应误差单列，不能作为同一内核两种布局的逐位对比。`--require-bitwise` 对真实观测和两侧均使用自研 FA 的边界案例执行严格比较。
