# π0.5 在 950DT 上的非 Attention 算子融合

> 本页保留替换动作 Attention 之前的结果。后续的 [动作专家 FA](action_fa/README.md) 替换其中 180 次调用。下方 `paired_fusions.py all` 仍复现本页对照，直接运行当前版本的 `measure.py` 会包含新的 FA。

在 **B=1、双相机、BF16、50 步动作、10 轮去噪** 的实测图中，非 Attention 的 CANN 调用已全部替换。开启 `FLASHRT_NPU_FUSED_OPS=1` 并重新加载模型即可使用。编译、图运行时和自研 Ascend C 内核仍依赖 CANN。

## 性能

共享 Ascend 950DT 9582 0 号卡，CANN 9.2.2，LIBERO 第一个 episode 的 214 帧。表中时间单位均为 ms。整图回放仅统计设备图执行，predict 包含分词、输入输出处理和回放，不含仿真和渲染。连续观测使用已预热的图。

| 总开关 | 回放中位数 | 回放 P95 | predict 中位数 | predict P95 | 第 23 帧调用次数 |
|---|---:|---:|---:|---:|---:|
| [关闭](integrated/off.json) | 33.113 | 33.159 | 34.046 | 34.261 | 6355 |
| [开启](integrated/serving.json) | 18.219 | 18.242 | 18.862 | 19.145 | 1353 |

开启全部融合后，回放中位数下降 **45.0%**，predict 中位数下降 **44.6%**，整图少 5002 次调用。

[关闭时的算子统计](integrated/off_operators.csv)和[开启时的算子统计](integrated/operators.csv)均取第 23 帧。总开关对比使用两次独立加载，两边均复用分词器。关闭时视觉改动已暂存，记录的 HEAD 为 `9612af77`。其源码差异哈希与 `git diff 9612af77 8c0ac5ee -- flash_rt` 一致，开启时同一份推理代码已经提交。首次请求包含建图，单独记录在各自的 summary 中。

### 本轮增量

以 `76c03705` 的 O 投影融合为起点，在同一进程内恢复对应旧路径。每轮先预热 214 帧，随后逐帧交替执行两条图，输入和噪声相同。第二轮交换首次捕图和回放顺序。

| 整图回放 | 原中位数 | 新中位数 | 原 P95 | 新 P95 | 更快帧数 |
|---|---:|---:|---:|---:|---:|
| [原路径先捕图](integrated/all.json) | 19.309 | 18.257 | 19.373 | 18.281 | [214/214](integrated/all.csv) |
| [新路径先捕图](integrated/reverse.json) | 19.285 | 18.199 | 19.338 | 18.224 | [214/214](integrated/reverse.csv) |

两轮整图中位数分别下降 5.45% 和 5.63%，原始输出和最终动作逐字节一致。各阶段独立运行，单项收益受图内存布局及共享卡负载影响，不能直接相加。

| 阶段 | 被替换的调用 | 自研调用 | 整图调用 | 剩余非 Attention CANN |
|---|---:|---:|---:|---:|
| [起点，Gemma O 投影融合](encoder_out/README.md) | — | — | 1586 | 383 |
| [Gemma 注意力前 RMSNorm](encoder_norm/README.md) | 18 | 18 | 1586 | 365 |
| [动作投影、Euler 更新和反归一化](action_tail/README.md) | 52 | 20 | 1554 | 313 |
| [图像预处理和 Patch 投影](image/README.md) | 13 | 2 | 1543 | 300 |
| [SigLIP、视觉投影和语言拼接](vision/README.md) | 300 | 110 | 1353 | 0 |

Gemma 单独保留 RMSNorm，实测比并入 QKV 更快，但单项整图收益随捕图顺序波动。SigLIP 贡献最大，单项回放中位数从 19.097 降至 18.225 ms。FC2 按 1456、1456、1440 分段累加以匹配当前 CANN 的舍入。

## 图内耗时分布

第 23 帧包含 512 个图像位置和 154 个语言位置。[按模块统计](integrated/inventory.csv)和[逐算子统计](integrated/operators.csv)来自一次单帧采样。内核累计耗时与整图计时分别统计。

| 模块 | 自研调用 | 自研 ms | CANN Attention 调用 | Attention ms |
|---|---:|---:|---:|---:|
| 图像入口 | 2 | 0.035 | 0 | 0.000 |
| SigLIP 和视觉投影 | 110 | 1.935 | 27 | 0.320 |
| Gemma 2B | 87 | 6.940 | 17 | 0.524 |
| 动作专家及输入输出 | 930 | 5.283 | 180 | 3.150 |
| 合计 | 1129 | 14.193 | 224 | 3.994 |

覆盖范围只计算预热后的设备图。模型加载、权重重排、分词、语言嵌入、捕图和主机操作不在清单内。三相机保留原 SigLIP，其他动作长度保留部分 CANN 运算。Gemma 观测长度超出 513～1024 时，RMSNorm、O 和 Down 回退。更换硬件、精度、模型或 CANN 版本后应重新验证。

## 验证边界

- 总开关两种设置下，分词结果、动作文件及第 23 帧原始参考输出均与仓库基线逐字节一致。
- [三相机检查](check_three_views.py)使用第 0、23、213 帧，将腕部图像镜像作为第三路。两种设置的原始输出和动作逐字节一致。此项仅检查回退路径，不代表真实三相机任务成功率。
- 这些实验没有运行仿真闭环或真实机器人。共享卡上的小幅差异应结合多轮结果判断。
- 扩展回归首轮 187 项通过，18 项因缺少 910B4 专用库而失败，来自 `test_npu_decode_attention.py` 和 `test_npu_decoder_int8.py`。当前机器只有 950DT。排除这 18 项后复测 187 项通过。开启融合后另跑 π0.5 模型测试，4 项通过。

## 复测

在仓库根目录按[基线环境](README.md)准备依赖、权重、分词器和数据，并选择可见卡。以下命令生成新的输出目录。配对脚本的阶段参数只用于实验，服务入口仍只有一个总开关。

```bash
set -e
D="$PWD/benchmarks/pi05_950"
mkdir -p "$D/runtime"
R=$(mktemp -d "$D/runtime/retest.XXXXXXXX")
args=(--checkpoint "$FLASH_RT_PI05_CKPT" --data "$D/runtime/data")
bash scripts/npu/build_950.sh
export FLASHRT_NPU_FUSED_OPS=1
python "$D/paired_fusions.py" all "${args[@]}" --out "$R/all"
python "$D/paired_fusions.py" all --new-first "${args[@]}" --out "$R/reverse"
for mode in 0 1; do
    FLASHRT_NPU_FUSED_OPS=$mode python "$D/measure.py" "${args[@]}" \
        --out "$R/$mode" --profile "$R/$mode/trace"
    python "$D/summarize_trace.py" --profile "$R/$mode/trace" --out "$R/$mode"
    for f in tokens.json actions.npy raw_reference.npy; do
        cmp "$D/baseline/$f" "$R/$mode/$f"
    done
done
python "$D/cann_inventory.py" "$R/1/trace"
python "$D/check_three_views.py" "${args[@]}"
```
