# Gemma 单层内的 Vector 与 Cube 并行实验

在昇腾 950DT 9582 上测试四种中间布局和一种残差预处理。每层仍只启动一次 MegaKernel，使用 32 个 Cube 和 64 个 Vector，保持 FP32 累加顺序和 BF16 舍入。当前正式路径保留普通行优先布局。实验构建将补丁应用到临时源码副本，不增加运行时开关。

## GateUp 写回与 Down 搬入

当 Cube 计算下一对 Gate 和 Up 时，两个配对 Vector 处理上一对输出。原路径已在此期间计算 GELU 和乘法。本次让 Vector 侧同时准备 Down 的输入，复用已有的双缓冲交接，避免额外启动布局转换内核。

| 构建参数 | Vector 侧工作 | Down 侧工作 |
|---|---|---|
| 0 | 原样写回 [666,16384] | 按行跨 32768 字节读取，搬入时转 NZ |
| 128 | 每块拆两次 DMA，写 [128,666,128] | 行跨度降至 256 字节，仍在搬入时转 NZ |
| 256 | 连续写 [64,666,256] | 行跨度降至 512 字节，仍在搬入时转 NZ |
| 16 | 用 Vector 指令重排为 [1024,666,16] | 直接按 NZ 搬入，跳过 ND 到 NZ 转换 |
| -16 | 在 NZ 基础上按 Down 的行块分区 | 完整行块一次连续搬入整个 K 面板，尾块单独处理 |

128 和 256 主要改变 AIV 的 MTE3 写法。16 和 -16 使用[寄存器分块写入和 UB 双缓冲](encoder_gu_nz_950.h)。每个 Vector 处理最多 56 行，重排区每组按 57 行分配，两个缓冲区共 57 KiB。最后一块只写有效行。-16 在生产块跨越 Down 行块时拆分写回，不扩大 GM 工作区。[补丁](layout.patch)包含生产端与消费端的地址计算。

### 硬件计数

[msprof 逐次数据](profile/README.md)在 7 号卡上独立测量普通布局和 NZ。固定权重，L=666，预热 10 次，采样 5 次取中位数。

| 指标 | 原布局 | Vector 重排 NZ |
|---|---:|---:|
| GateUp 的 Vector 活跃时间 | 15.847 μs | 17.203 μs |
| GateUp 的 AIV 写回活跃时间 | 5.282 μs | 7.364 μs |
| GateUp 总耗时 | 214.491 μs | 214.839 μs |
| Down 的 MTE2 活跃时间 | 107.006 μs | 106.424 μs |
| Down 的 MTE1 活跃时间 | 44.805 μs | 45.770 μs |
| Down 的 Cube 活跃时间 | 109.227 μs | 109.227 μs |
| Down 总耗时 | 115.799 μs | 116.463 μs |

新增 Vector 工作大部分能与 Cube 重叠。Down 原本已使用四缓冲，Cube 活跃约 96%。同一输入仍由 8 个输出列块读取，实际 GM 到 L1 搬入量从 422.51 增至 424.51 MiB。MTE2 节省的时间没有转化为延迟收益。这些计数来自不同回放，不能直接相减得到精确重叠时间。

[另一次分项测试](measurements/layouts.json)在 4 号卡轮换 17 份权重，随机交替五种布局。GateUp 和 Down 两次独立启动串联的中位耗时依次为 340.61、343.34、341.66、342.52、341.91 μs。该测试与整层单次启动分别计时。

## O 投影期间提前处理残差

[残差实验](residual.patch)在 Cube 执行 O 投影期间，由 Vector 读取自己负责的全部残差，提前转为 FP32，暂存在 UB。O 结果就绪后直接相加，原地覆盖 FP32 残差，继续 RMSNorm。每个 Vector 最多处理 16 行，UB 使用 229 KiB。

[独立 O 对照](measurements/residual.json)覆盖 12 个长度。L=666 时中位耗时为 22.324 → 22.405 μs。提前转换需要读写 FP32 临时数据，整体收益不明显。

## 真实观测对照

在共享 950DT 上用 B=1、双相机、50 步动作和 10 轮去噪运行 LIBERO。每次用同一组权重、观测和噪声，预热后逐帧交替回放 214 帧，第二轮交换起始顺序。布局在 4 号卡，残差实验在 0 号卡。两列分别记录各轮整图中位数，均按原版 → 候选排列。末列取两轮中位数差的平均，负数表示节省。

| 方案 | 第一轮 ms | 逆序 ms | 平均变化 μs |
|---|---:|---:|---:|
| 128 列 | [15.8448 → 15.8542](measurements/128_pair.json) | [15.8644 → 15.8383](measurements/128_rev.json) | -8.32 |
| 256 列 | [15.8439 → 15.8613](measurements/256_pair.json) | [15.8609 → 15.8430](measurements/256_rev.json) | -0.28 |
| Vector NZ | [15.8466 → 15.8654](measurements/16_pair.json) | [15.8610 → 15.8455](measurements/16_rev.json) | +1.60 |
| 按行块分区 NZ | [15.8475 → 15.8643](measurements/tile_pair.json) | [15.8614 → 15.8389](measurements/tile_rev.json) | -2.82 |
| O 残差预处理 | [15.8677 → 15.8851](measurements/residual_pair.json) | [15.8836 → 15.8673](measurements/residual_rev.json) | +0.55 |

交换顺序后，微小的整图差异会改变方向。没有一项表现出稳定提速，全部保留为实验构建。每组对照的原始动作和最终动作逐字节一致。另以原分离库为参考逐一检查 513–768 全部 256 种长度，五种候选的整层输出、K、V 和缓存尾部均逐位一致。未测仿真任务成功率。

## 复现

在仓库根目录加载 CANN、PyTorch 环境，指定可用设备和模型权重。构建参数只在实验脚本中生效。

```bash
D=benchmarks/pi05_950
B=$D/gemma_block
L=$B/layout
R=$(mktemp -d)
export PYTHONPATH="$PWD:$PYTHONPATH" FLASHRT_NPU_FUSED_OPS=1
python "$B/reuse/build_reference.py" base "$R/base"
old="$R/base/libflashrt_npu_950.so"
bash "$L/build.sh" "$R/layout.so"
python "$L/bench.py" --library "$R/layout.so" --out "$R/layouts.json"
args=(--checkpoint "$FLASH_RT_PI05_CKPT" --data "$D/runtime/data")
for variant in 128 256 16 -16 residual; do
    python "$L/build_mega.py" "$variant" "$R/$variant"
    export FLASHRT_NPU_LIBRARY_950="$R/$variant/libflashrt_npu_950.so"
    python "$B/check.py" --reference-library "$old" --all
    python "$B/paired_builds.py" --old-library "$old" "${args[@]}" --out "$R/$variant/pair"
    python "$B/paired_builds.py" --old-library "$old" "${args[@]}" --new-first --out "$R/$variant/reverse"
done
python "$L/residual.py" "$old" "$R/residual/libflashrt_npu_950.so" "$R/residual.json"
```
