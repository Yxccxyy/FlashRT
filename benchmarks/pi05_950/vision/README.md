# SigLIP 双相机算子融合

950DT 上开启 `FLASHRT_NPU_FUSED_OPS=1` 后，两路相机共 512 个视觉位置走自研路径。三相机保留原 CANN 路径。27 层 Attention 继续调用 CANN，输入为三份连续的 `[2,256,1280]`，16 个头各补齐到 80 维，缩放仍按原始头宽 72 计算。

## 覆盖范围

| 原操作 | 原调用 | 新调用 | 实现 |
|---|---:|---:|---|
| 首层 LayerNorm | 1 | 1 | 64 个 Vector 核各处理 8 行 |
| 三路 Q/K/V 投影 | 81 | 27 | 合并权重，Cube 在第一次 MMAD 加入偏置，直接写入三块独立的 Attention 输入区域 |
| O 投影、残差和 LayerNorm | 81 | 27 | Cube 输出 BF16，Vector 先舍入残差再归一化 |
| FC1 和 tanh GELU | 54 | 27 | Fixpipe 直接写入 UB，Vector 双缓冲处理 GELU |
| FC2、残差和下一次 LayerNorm | 81 | 27 | 保留 CANN 分段累加顺序，最后一层执行 post LayerNorm |
| 视觉投影和语言拼接 | 2 | 1 | Cube 写前 512 行，同时由 Vector 写语言部分 |
| 合计 | 300 | 110 | 每次图回放减少 190 次调用 |

[模型接入](../../../flash_rt/npu/models/pi05/vision_950.py)在加载时替换原权重，按列块和 K 方向的 16 元素分组打包。三路 QKV 合并时顺序保持 Q、K、V。FC1 和 FC2 沿用原图补齐后的 4352 宽度。

## FC2 的精度约束

直接沿 K 连续累加会产生少量 BF16 差异，见[首轮实验](unsplit.json)。在 CANN 9.2.2 的 950DT 上，msprof 显示该矩阵乘使用 MatMulV3 的 4098 路径，30 个活跃 Cube 的访存量呈三核一组。用分段 FP32 输出对照后，确认 K 的三段长度为 1456、1456、1440。

[Cube 实现](../../../csrc/npu/kernels/vision_cube_950.h)在 64 宽的 L0 块内精确切分，只有首段累加偏置。三个 FP32 部分和占用 6.75 MiB 临时空间。[Vector 实现](../../../csrc/npu/kernels/vision_norm_950.h)顺序相加后舍入为 BF16，残差相加后再舍入一次，然后按 1152 列的归约顺序做 LayerNorm。更换硬件或 CANN 版本后需要重新对照分段和舍入。

## 整图验证

[正式库配对结果](paired.json)使用 LIBERO 的 [214 帧连续观测](frames.csv)，逐帧交替执行顺序。两条路径使用相同输入和噪声，均开启前面的图像、Gemma 和动作专家融合。原始输出和动作逐字节一致，214 帧全部更快。

| 指标 | 原实现 | 自研融合 |
|---|---:|---:|
| 整图回放中位数 ms | 19.097 | 18.225 |
| 整图回放 P95 ms | 19.142 | 18.256 |
| 第 23 帧视觉部分耗时，排除 Attention，ms | 2.805 | 1.932 |
| 整图调用数 | 1543 | 1353 |
| 非 Attention 的 CANN 调用数 | 300 | 0 |

视觉目标部分耗时下降 31.1%，整图回放中位数下降 4.56%。整图回放不含分词、捕图和仿真。

## 单项性能验证

[单项对照](joint.json)在共享卡 0 上轮换 12 组随机权重，每项预热 2 轮，计时 10 轮。交替回放两个图，每轮更换输入，逐位检查输出。以下为每次操作的中位耗时，包含按 12 次操作平摊的图回放开销。

| 操作 | CANN µs | 自研 µs |
|---|---:|---:|
| 首层 LayerNorm | 6.88 | 4.49 |
| QKV | 26.05 | 19.38 |
| O、残差、LayerNorm | 19.64 | 12.74 |
| FC1、GELU | 24.95 | 21.48 |
| FC2、残差、LayerNorm | 37.54 | 25.10 |
| 视觉投影和拼接 | 15.84 | 11.47 |

另测了[提前读回 FC2 部分和](early.json)。前两段各自完成后即通知 Vector 读取，增加了两次跨核同步。中位数为 25.14 µs，与最终统一读取的 25.10 µs 相近，保留同步更少的实现。提前读回和未分段版本仅保留实验记录。

[msprof 单算子采样](msprof.csv)每种内核采集 3 次。FC2 和 QKV 的 Cube 侧 MTE2 活跃比例中位数分别为 81.6% 和 81.4%，Cube 计算活跃比例为 62.4% 和 63.2%。两个流水可以重叠，后续可比较增大 L1 复用和减少权重搬运的收益。表中比例按核取平均，插桩时间与图回放分开统计。

[语言拼接边界检查](prefix.csv)覆盖 0、1、7、8、9、147、154、511、512、513、1024 和 1025 个语言位置，投影和拼接结果与原图逐位一致。

## 复测

按[基线说明](../README.md)配置设备和环境，在仓库根目录运行。也可执行 `bash "$J/build.sh"` 单独编译，并给测量和采样脚本传入 `--library "$D/runtime/vision/bench.so"`。

```bash
export FLASHRT_NPU_FUSED_OPS=1
D="$PWD/benchmarks/pi05_950"
J="$D/vision"
bash scripts/npu/build_950.sh
mkdir -p "$D/runtime/vision"
python "$J/measure.py" --ops fc2 out qkv fc1 norm project --layers 12 --rounds 10 --out "$D/runtime/vision/retest.json"
python "$J/check_prefix.py" > "$D/runtime/vision/prefix.csv"
bash "$J/profile.sh"
python "$D/paired_fusions.py" vision --checkpoint "$FLASH_RT_PI05_CKPT" --data "$D/runtime/data" --out "$D/runtime/vision/paired"
```
