# π0.5 观测编码器的 Cube 与 Vector 并行

在 Ascend 950DT 9582 上，单层 QKV 投影、RoPE 和 KV 写入从 **28.48 降至 25.79 µs**。LIBERO 整图两轮分别节省 0.087 和 0.081 ms，约 0.4%。接口 P95 两轮均有上升。这组数据比较了开发阶段的两内核和混合内核。当前启用整组融合时直接使用混合内核。

## 数据怎样流动

输入为 BF16 的 [666,2048]。加载时把 Q、K、V 权重按 10 个头重排成 [10,128,256,16]，让 Cube 连续读取 NZ 格式的权重。每层只保留这一份设备投影权重。原始 FP32 CPU 参考权重保持不变。

每个 Cube 对一块 112 行、一个完整的 256 维头做投影，沿 K 累加完 2048 维才交给 Vector。两个 Vector 各接收 56 行。下面是每组核可以重叠的工作，具体重叠时长取决于搬运和同步。

```text
                   第一块就绪                        第二块就绪
Cube     [搬运和矩阵乘 0]──Fixpipe──[搬运和矩阵乘 1]──Fixpipe
UB                         Ping                       Pong
Vector   [预取旋转表]       [旋转和写回 0]             [旋转和写回 1]
```

- [Cube](../../../csrc/npu/kernels/encoder_qkv_cube_950.h) 用两套缓存交替读写。Fixpipe 直接把 L0C 的 FP32 结果转成 BF16，写入两个 Vector 的 UB。CANN 9.2.2 的 3510 双目的指令不允许同时做该转换，实际用两次单目的写入。第一次试用双目的加转换时设备报参数错误，已修正。
- [Vector](../../../csrc/npu/kernels/encoder_qkv_vec_950.h) 对 Q、K 做 FP32 旋转后舍入到 BF16，V 直接写回。两个 Vector 都写完才允许复用该槽。尾块只写有效行，空半块也参与同步。
- [入口](../../../csrc/npu/kernels/encoder_cv_950.cpp) 每层启动一个混合内核。省去中间 [666,2560] 的整块写回和读入，每层少约 6.82 MB 逻辑 GM 访问。缓存命中会影响实际 HBM 流量。

## 为什么选 30 个 Cube 和 60 个 Vector

[扫描](sweep.json)使用同一张 6 号卡。每次图回放连续执行 64 次，扣除前两次回放后取 30 次的中位数，单位 µs。原来的两个内核合计 28.48 µs。

| 每块行数 | 总块数 | 28 个 Cube | 30 个 Cube | 32 个 Cube |
|---:|---:|---:|---:|---:|
| 32 | 210 | 64.74 | 58.14 | 57.41 |
| 64 | 110 | 38.18 | 38.14 | 37.95 |
| 96 | 70 | 33.80 | 33.88 | 33.97 |
| 112 | 60 | 35.86 | **25.79** | 25.91 |
| 128 | 60 | 37.07 | 28.07 | 28.05 |

112 行时只补算 6 行，30 个 Cube 各处理两块。32 核也需要两轮，第二轮有 4 个空闲。28 核则需要第三轮。缩小分块虽然延长流水，却增加同一权重的重复读取。[早期普通布局](dense_sweep.json)在 112 行、30 核时为 26.51 µs，最终采用加载时重排。

## 单独衡量流水收益

保持权重布局、Fixpipe 和 RoPE 相同，在每个 Cube 内改变等待位置。各组单独启动进程，基准两个内核均约 28.3 µs。单位 µs。

| 同步方式 | 112 行 | 64 行 |
|---|---:|---:|
| [下一块搬运等待上一块写完](wait_load.json) | 27.89 | 42.29 |
| [允许搬运，下一块矩阵乘等待](wait_math.json) | 25.82 | 38.35 |
| [双缓冲，只在复用槽时等待](overlap.json) | 25.68 | 38.14 |

提前搬运已获得大部分收益。这里测到的是不同等待策略对总耗时的影响，不能据此精确推算两条计算流水重叠的时长。

## msprof 与下一步

[5 次独立采集](msprof.csv)的任务耗时中位数为 28.95 µs。每次先对同类核求平均，再取五次的中位数。独立采集与连续图回放的计时口径不同。[中位耗时那次的流水明细](msprof/PipeUtilization.csv)覆盖 30 个 Cube 和 60 个 Vector。

| 流水 | 活跃比例 |
|---|---:|
| Cube 矩阵乘 | 65.1% |
| Cube MTE2，GM 到 L1 | 83.7% |
| Cube MTE1，L1 到 L0 | 35.3% |
| Fixpipe | 2.6% |
| Vector 计算 | 3.3% |
| Vector MTE2 | 11.6% |
| Vector MTE3 | 3.0% |

这些比例可以重叠，不能相加或换算为峰值算力利用率。[搬运明细](msprof/Memory.csv)显示 30 个 Cube 的 GM 到 L1 合计约 86 MiB，包含缓存命中。112 行、30 核时，同一个核的两块属于同一头，权重相同，却要读两遍。下一步值得尝试让两个 M 块共用一次 B 面板加载，同时测量双累加器对流水的影响。

## 真实模型回放

CANN 9.2.2，BF16，B=1，双相机，50 步动作，10 轮去噪。保持门控 AdaRMSNorm 和动作专家 RoPE 融合开启。每组独立加载模型，两次遍历 LIBERO 第 0 条轨迹，取第二遍 214 帧。五种长度均复用图。按运行顺序列出，单位 ms。

| 方案 | 图中位数 | 图 P95 | 接口中位数 | 接口 P95 | 18 层目标算子合计 |
|---|---:|---:|---:|---:|---:|
| [两内核](packed/summary.json) | 22.341 | 22.437 | 23.055 | 23.158 | [0.598](packed/operators.csv) |
| [混合](mixed/summary.json) | 22.254 | 22.303 | 22.969 | 23.188 | [0.496](mixed/operators.csv) |
| [混合复测](mixed2/summary.json) | 22.258 | 22.301 | 22.973 | 23.424 | [0.498](mixed2/operators.csv) |
| [两内核复测](packed2/summary.json) | 22.339 | 22.434 | 23.077 | 23.246 | [0.599](packed2/operators.csv) |

每次回放内核数从 2229 减到 2211。18 层累计耗时来自计时后单独采集的第 23 帧，下降约 17%。Profiler 停止时提示可能记录不全，四组均匹配到 18 层。接口还包括预处理与结果返回，当前数据不足以说明接口尾延迟改善。

[精度检查](check.json)覆盖 13 种长度、每种 4 组输入，Q、K、V 与原两内核逐位一致，动作区 50 行未被改写。四组整图回放的 token、动作和第 23 帧独立噪声下的原始输出均与基线文件逐字节一致。80 项相关回归测试通过。仅开启 CV、关闭另外三项优化时，另有 4 项模型测试通过，包含 CPU FP32 参考对照。未测闭环任务成功率。

## 复现

按[基线](../README.md)准备数据、CANN 环境及空闲卡。在仓库根目录执行。下列单算子脚本直接调用内核，可独立比较两种实现。当前模型只支持[整组融合复测](../README.md#整组融合复测)。

```bash
set -e
export PYTHONPATH="$PWD:${PYTHONPATH:-}" ARROW_USER_SIMD_LEVEL=NONE
D="$PWD/benchmarks/pi05_950"
R=$(mktemp -d "$D/runtime/cv.XXXXXXXX")
bash scripts/npu/build_950.sh
python "$D/measure_encoder_cv.py" --tile-m 112 128 96 64 32 --blocks 30 32 28 --out "$R/sweep.json"
python "$D/measure_encoder_cv.py" --check-only --rows 1 55 56 57 111 112 113 664 665 666 667 668 899 --trials 4
# 跳过加载阶段的一次权重转置，只分析混合内核。
msprof op --output="$R" --launch-skip-before-match=1 --launch-count=5 --warm-up=10 \
    --aic-metrics=PipeUtilization,Memory,ArithmeticUtilization,L2Cache --replay-mode=kernel \
    "$(which python)" "$D/measure_encoder_cv.py" --profile cv --calls 5
```

复测等待策略时，在临时目录构建两个对照库，保持正式库不变。

```bash
for pipe in PIPE_M PIPE_MTE2; do
    t="$R/$pipe"
    mkdir -p "$t/csrc/npu/kernels" "$t/scripts/npu"
    cp csrc/npu/{dispatch_950.cpp,abi.h} "$t/csrc/npu/"
    cp csrc/npu/kernels/*950* "$t/csrc/npu/kernels/"
    cp scripts/npu/build_950.sh "$t/scripts/npu/"
    sed "s/CrossCoreWaitFlag<4, PIPE_M>/CrossCoreWaitFlag<4, $pipe>/g" \
        "$D/encoder_cv/serial.patch" | patch -d "$t" -p1
    FLASHRT_NPU_BUILD_DIR="$t" bash "$t/scripts/npu/build_950.sh"
    FLASHRT_NPU_LIBRARY_950="$t/libflashrt_npu_950.so" \
        python "$D/measure_encoder_cv.py" --tile-m 112 64 --blocks 30
done
python "$D/measure_encoder_cv.py" --tile-m 112 64 --blocks 30
```
