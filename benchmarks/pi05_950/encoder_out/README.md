# PaliGemma 输出投影、残差和 RMSNorm 融合

在 950DT 上，π0.5 的 Gemma 2B 前 17 层各用一次自研内核完成 O 投影和 AddRMSNorm。第 18 层写完观测 KV 即结束。SigLIP、Attention 和动作专家保持原实现。重新编译后沿用总开关 `FLASHRT_NPU_FUSED_OPS=1`。

## 整图结果

Ascend 950DT 9582 共享卡 0，CANN 9.2.2，B=1，双相机，10 轮去噪。对照恢复 `7c04dee7` 的 O 投影与 AddRMSNorm，其他融合保持开启。两条路径分别捕图，先预热 214 帧，再用相同输入和噪声逐帧交替执行。图回放耗时不含分词、捕图和仿真。

| 214 帧配对回放 | 原中位数 ms | 新中位数 ms | 原 P95 ms | 新 P95 ms | 更快帧数 |
|---|---:|---:|---:|---:|---:|
| [第一轮](frames.csv) | 19.431 | 19.327 | 19.483 | 19.367 | 214 |
| [第二轮](repeat.csv) | 19.471 | 19.380 | 19.533 | 19.406 | 214 |

两轮原始输出和动作均逐字节一致，整图中位数分别下降 0.53% 和 0.47%。逐帧节省时间的中位数分别为 0.099 和 0.087 ms。[第二轮采样](repeat.json)的目标部分从 0.447 降至 0.354 ms。

[第一轮第 23 帧](summary.json)中，17 层目标部分从 0.450 降至 0.354 ms，下降 21.2%。17 次 MatMul 和 17 次 AddRMSNorm 合为 17 次调用。整图从 1603 降至 1586 次，[非 Attention 的 CANN 调用](inventory.csv)从 417 降至 383 次。Gemma 2B 中只剩 18 次注意力前 RMSNorm 需要替换，合计 0.115 ms。

独立跑[正式推理入口](serving.json)时，预热后连续观测的 predict 中位数为 20.081 ms，图回放为 19.334 ms。[算子统计](operators.csv)来自单帧采样。分词结果、原始参考输出和动作文件与仓库基线逐字节一致。

## 算子选择

[单层对比](joint.json)使用 BF16 输入 `[666,2048]`，轮换 17 组随机权重，预热后测 24 轮。每轮图回放耗时除以 17。投影、归一化和残差均与 CANN 逐位一致。

| 实现 | 中位数 µs | P95 µs |
|---|---:|---:|
| CANN MatMul 和 AddRMSNorm | 27.93 | 29.41 |
| 自研 MatMul 和 CANN AddRMSNorm | 25.06 | 26.80 |
| 自研联合内核 | 22.53 | 24.21 |

单层中位数下降 19.3%。[分块对比](mm.json)选出 176×256。另一次实验将整批残差提前搬到 UB，[预取](preload.json)和[分块双缓冲](no_preload.json)分别为 22.98 和 22.10 µs。两次独立测量未显示预取优势，正式库保留双缓冲。

[msprof 单算子采样](msprof.csv)各取 5 次。MatMul 和 AddRMSNorm 各自的中位数为 20.27 和 6.93 µs，联合内核为 23.36 µs。联合内核每核平均计数的中位数为 Cube 13.65、MTE2 11.97、Vector 2.21 µs。流水可重叠，不能把这三项相加。采集 CANN 时工具提示部分子块的动态插桩数据可能缺失，性能结论以无插桩图回放为准。

- [Cube 投影](../../../csrc/npu/kernels/encoder_projection_950.h)与 Down 共享模板。32 个 Cube 按 4 行块、8 列块分工，K 方向按 128 搬入、64 计算。行块按观测长度选择编译期常量。
- [联合内核](../../../csrc/npu/kernels/encoder_out_950.h)仍把 BF16 投影写入全局内存。每行横跨 8 个 Cube，64 个 Vector 核同步后按整行读取。融合省去一次启动，跨核同步和中间结果读写仍有开销。
- [Vector 归一化](../../../csrc/npu/kernels/encoder_out_vec_950.h)在 FP32 中相加，分两路输出。一路舍入为 BF16 残差供 Down 使用，另一路直接用未舍入的和做 RMSNorm，乘 gamma 后转 BF16 送给 Gate/Up。
- [模型接入](../../../flash_rt/npu/models/pi05/fast.py)加载时重排权重。513 至 1024 个观测位置走联合内核，其他长度回退 CANN，首次回退额外缓存 136 MiB 的 O 权重。666 行时投影临时张量约 2.6 MiB。

[逐长度检查](lengths.csv)使用一组固定随机权重，覆盖支持区间的每个整数长度及 512、1025 两个回退点。归一化和残差均逐位一致。[长度抽测](timing.csv)在 22 种长度上均更快。该实验重复使用同一权重，适合比较分块边界，和轮换权重的耗时分开看。

## 复测

在仓库根目录按[基线说明](../README.md)配置设备、权重和数据。

```bash
export FLASHRT_NPU_FUSED_OPS=1
D="$PWD/benchmarks/pi05_950"
J="$D/encoder_out"
bash scripts/npu/build_950.sh
bash "$J/build.sh"
R=$(mktemp -d "$D/runtime/encoder_out/retest.XXXXXXXX")
python "$J/measure_out.py" --variants 112x128x0 176x128x0 176x256x0 192x256x0 --layers 17 --rounds 12 --out "$R/mm.json"
python "$J/measure_out.py" --layers 17 --rounds 24 --out "$R/joint.json"
python "$J/check_lengths.py" > "$R/lengths.csv"
python "$J/check_lengths.py" --timing > "$R/timing.csv"
python "$J/paired_model.py" --checkpoint "$FLASH_RT_PI05_CKPT" --data "$D/runtime/data" --out "$R/model"
python "$D/cann_inventory.py" "$R/model/new"
bash "$J/profile.sh"
```

候选名称依次表示行块、列块和是否融合 AddRMSNorm。预取版本仅保留实验记录。
