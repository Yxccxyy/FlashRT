# 动作专家 QKV 投影、RoPE 和 KV 写入融合

## 10 步动作

M=10 时 Cube 按 16 行计算，只读写 10 个动作。20 个 Cube 各处理一个头的半组旋转通道对，两个配对 Vector 分别处理 8 行和 2 行，以满足 L0C 起始地址对齐。每次向 L1 搬入 256 个 K 通道，按 128 个通道分两次累加。该组合在 6 个候选分块中最快。

[单算子实测](m10.json)在共享 950DT 1 号卡上轮换 18 层权重，计时 42 轮。CANN 投影加独立 RoPE 中位数为 6.641 μs，融合后为 4.690 μs，降低 29.4%。每个候选校验 882 组 Q、K、V，含缓存前缀和尾部，均逐位一致。

加载 CANN 环境并指定设备后，在仓库根目录复测。历史 50 步实验仍采用脚本默认参数。

```bash
P=benchmarks/pi05_950/action_mm/qkv
bash "$P/build.sh"
PYTHONPATH="$PWD:${PYTHONPATH:-}" python "$P/measure_qkv.py" --chunk 10
```

## 50 步动作历史实验

**整图回放中位数从 20.230 ms 降到 19.730 ms，下降 2.47%。** 每次推理减少 180 次内核调用。Attention 继续走 CANN。重新编译 950 库并加载模型后，50 步 BF16 图回放通过原有 `FLASHRT_NPU_FUSED_OPS=1` 启用。

## 完整模型

Ascend 950DT 9582 共享卡 0，CANN 9.2.2，B=1，双相机，10 轮去噪。对照沿用 `e28303b9` 的 CANN QKV MatMul 和独立 DecoderRope950。两条路径共用模型，各自捕图。LIBERO 连续 214 帧先预热一遍，再逐帧交替先后顺序计时。图回放不含首次建图、分词和仿真。

| 指标 | 原路径 | 融合 |
|---|---:|---:|
| 回放中位数 ms | 20.230 | 19.730 |
| 回放 P95 ms | 20.274 | 19.775 |
| 第 23 帧全部内核调用 | 1800 | 1620 |
| 其中目标调用 | 360 | 180 |
| 目标累计 ms | 1.424 | 0.925 |
| 每层每轮目标耗时 µs | 7.910 | 5.140 |

[214 帧](frames.csv)全部更快，两遍原始输出和动作逐字节一致。逐帧节省时间的中位数为 0.514 ms。[单帧采样](summary.json)的目标部分耗时下降 35.0%。[其他投影](projections.csv)沿用原实现。[非 Attention 替换清单](../../cann_plan.md)依据[同一帧统计](inventory.csv)。未测试闭环成功率。

[正式库独立复测](serving.json)中，连续观测第二遍图回放中位数为 19.713 ms。分词、214 帧动作和第 23 帧固定噪声的原始输出均与历史基线逐字节一致。[独立采样](operators.csv)也记录了 1620 次调用。

## 实现

- [权重打包](../../../../flash_rt/npu/models/pi05/fast.py)在载入时把每个头中相距 128 的 RoPE 通道放在同一块，按 NZ 排列。正式配置每个头两块，权重无需补齐。
- [Cube](../../../../csrc/npu/kernels/action_qkv_950.h)固定计算 `[50,1024] × [1024,128]`。20 个核覆盖 8 个 Q 头和各一个 K、V 头。MTE2 按 K 分段，MTE1 与 Cube 双缓冲。Fixpipe 按 24 行和 26 行将 FP32 累加结果舍入到 BF16，直接写两个 Vector 核的 UB。
- [Vector](../../../../csrc/npu/kernels/action_qkv_vec_950.h)在等待投影期间预读旋转系数。Q、K 用 FP32 旋转后舍入到 BF16，V 直接写出。K 和 V 仅更新从当前观测长度开始的 50 行。
- 每次省去 `[50,2560]` BF16 中间张量的写入和读回，各 250 KiB。180 次合计约 87.9 MiB 的逻辑访问量。实际 HBM 流量还受缓存影响。

## 分块实验

[单算子实验](sweep.json)轮换 18 份权重，42 轮计时，观测长度 666。每种配置检查 882 组 Q、K、V，随机旋转系数的两个半区独立生成。全部逐字节一致，KV 前缀和尾部均保持原值。

| Cube 核数 | 每核输出列 | K 分块 128 | K 分块 256 | K 分块 512 |
|---:|---:|---:|---:|---:|
| 20 | 128 | **6.181 µs** | 6.192 µs | 6.416 µs |
| 30 | 96 | 6.450 µs | 6.351 µs | 6.613 µs |

同口径原路径为 8.433 µs。30 核方案每头补齐至 288 列，权重增加 12.5%，更多核也会重复读取输入。20 核的前两种分块表现接近，正式库采用本轮中位数和 P95 都最低的 K=128。

## 单算子 msprof

[每个内核独立采样 5 次](msprof.csv)。原 MatMul 和 RoPE 的耗时中位数分别为 5.994 和 2.812 µs，融合后为 5.928 µs。融合内核中，单核 Cube 活跃时间中位数为 1.241 µs，MTE2 为 2.962 µs，MTE2 活跃占比为 66.1%。各流水可以重叠。工具对原 RoPE 提示部分子块可能缺少动态插桩数据，性能收益以配对整图回放为准。

## 复测

在仓库根目录沿用[基线环境](../../README.md)，指定可见卡及模型路径。

```bash
export FLASHRT_NPU_FUSED_OPS=1
D="$PWD/benchmarks/pi05_950"
J="$D/action_mm/qkv"
bash scripts/npu/build_950.sh
bash "$J/build.sh"
R=$(mktemp -d "$D/runtime/action_qkv/retest.XXXXXXXX")
python "$J/measure_qkv.py" --rounds 42 --out "$R/sweep.json"
python "$J/paired_model.py" --checkpoint "$FLASH_RT_PI05_CKPT" --data "$D/runtime/data" --out "$R/model"
python "$D/cann_inventory.py" "$R/model/new"
bash "$J/profile.sh" 64x128
```
