# 950DT 第一项融合实验 · Gate、残差和 AdaRMSNorm

在昇腾 950DT_9582 的 4 号卡上，开启融合后，连续观测的接口中位耗时从 **33.90 ms 降到 27.71 ms**，降低 **18.3%**。214 帧的动作输出逐字节一致。开关默认为关闭，便于逐项对照。

## 整图收益

两组均基于 `4d792a4`，启用分词器常驻。配置为 CANN 9.2.2、torch-npu 2.10.0.post7、BF16、B=1、双相机、50 步动作、10 轮去噪。每组使用独立进程，按相同顺序和噪声回放 LIBERO 第 0 条轨迹两遍。表中延迟取图已就绪的第二遍。接口计时从输入预处理好的图像和状态到返回动作。

| 指标 | 关闭融合 | 开启融合 |
|---|---:|---:|
| 接口中位数 | 33.90 ms | 27.71 ms |
| 接口 P95 | 34.04 ms | 28.22 ms |
| 图回放中位数 | 33.20 ms | 26.80 ms |
| 214 帧接口总时间 | 7.26 s | 5.99 s |
| 单次推理计算内核数 | 6,355 | 3,795 |
| 门控归一化相关内核数 | 2,930 | 370 |
| 这组内核累计时间 | 7.546 ms | 0.966 ms |

交换运行顺序后，先开融合测得接口中位数 27.72 ms，再关闭测得 34.17 ms。两轮均在共享主机运行，单次最慢请求会受主机抖动影响。复测汇总记录了实际执行路径和融合库指纹。[开启复测](on/repeat.json) · [关闭复测](off/repeat.json)

内核数据来自计时结束后第 23 帧的独立采集。原路径每轮有 36 组带门控操作和 1 组首层归一化，分别需要 8 和 5 个内核，融合后每组只需 1 次下发。Profiler 在停止时提示仍处于记录状态，导出结果中两种分支分别匹配 360 和 10 次，内核总数变化与预期一致。整图耗时使用独立设备事件测量。

[关闭时的逐请求数据](off/requests.csv) · [开启时的逐请求数据](on/requests.csv) · [关闭时的算子统计](off/operators.csv) · [开启时的算子统计](on/operators.csv)

## 纯 Vector 流水优化

当前内核采用分阶段搬入和提前写回。[三版对照、msprof 与复测步骤](vector/README.md)。下方首次融合和分核实验均使用流水调整前的实现。

## 50 核和 64 核对照

[分核实验、逐核 msprof 数据和复测命令](cores/README.md)。默认按整行分配，编译时可启用 64 核拆行。

## 为什么选择这一版

- **按行并行。** 本机 CANN 平台配置 `Ascend950DT_9582.ini` 给出 64 个向量核。每行 1024 个元素，256 字节的向量寄存器一次处理 64 个 FP32 值。50 行分别交给 50 个向量核，归约在核内完成。行数更大时按核数跨行处理，并复用同一组调制参数。[昇腾 RegTensor 文档](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/ascendcopapi/docs/en/api/SIMD-API/basic_api/reg_vector_compute/register_data_types/RegTensor.md)
- **减少搬运。** 在片上缓冲区保存舍入后的归一化输入和 8 个局部和，在寄存器内广播倒数平方根。直接写出 FP32 残差和 BF16 调制结果。首层单独编译，跳过门控计算和残差写回。[Ascend C 实现](../../../csrc/npu/kernels/gated_ada_950.cpp)
- **保留舍入顺序。** 门控乘法后、归一化输入、乘 gamma 后和最终输出各按原路径舍入。对照 CANN 9.2.2 的 `norm_common/reduce_common_regbase_part1.h` 和 `part2.h`，按前后半行配对归约，并对倒数平方根做 Newton 修正和误差补偿。128 组带门控随机输入中，直接用 1/sqrt 有 11 个元素不同，补偿后为 0。
- **分块实测。** 同一输入重复捕获 64 次调用，在 30 次计时回放中取中位数并折算每次耗时。带门控时，每核一行 1.89 µs，每核两行 1.96 µs，Torch 组合 16.60 µs。额外请求四倍循环展开测得 1.86 µs，编译器仅部分接受，保留每核一行的常规实现。单算子重复读取相同数据，整图中的每次调用会访问不同层的张量。[每核一行](micro.json) · [每核两行](two_rows.json) · [额外展开实验](unroll.json)

## 精度与验证

- 测试 1、50、65、100 行，分别覆盖带门控和首层无门控。50 行两种分支各测 128 组随机输入，其他尺寸各测 4 组。归一化输出与 FP32 残差均逐元素一致。74 项相关回归测试通过。
- 逐帧核对两种配置与[基线](../baseline/summary.json)的 token、50×7 动作以及第 23 帧独立噪声的 50×32 原始输出，文件逐字节一致。验证范围为离线回放，闭环任务成功率待测。
- 首次请求仍包含捕图，开启融合时约 1.29 秒。两组首次遍历均捕获 5 张图，第二遍全部复用。

## 存量算子

融合后单次追踪中，矩阵乘合计 14.53 ms，占计算内核时间的 54.6%。动作专家 QKV 切分和 RoPE 组合占 4.14 ms。针对四组耗时较高的矩阵乘，另用相同形状的随机 BF16 张量对照普通 ND 权重和预转换的 NZ 权重。轮换至少 256 MiB 权重，交替测量两种布局，表内单位为微秒。

| 位置 | M × K × N | ND | NZ |
|---|---|---:|---:|
| 观测主干 Gate 或 Up 投影 | 666 × 2048 × 16384 | 113.72 | 113.88 |
| 观测主干 Down 投影 | 666 × 16384 × 2048 | 124.77 | 120.29 |
| 动作专家 Gate 和 Up 合并投影 | 50 × 1024 × 8192 | 10.37 | 10.03 |
| 动作专家 Down 投影 | 50 × 4096 × 1024 | 9.72 | 9.60 |

最大收益约 3.6%，出现在观测主干 Down 投影。该实验只计矩阵乘，逐形状检查首个输出，后续可单独验证整图收益。当前模型沿用原权重布局。[测量脚本](../measure_mlp_layout.py) · [结果](mlp_layout.csv)

## 编译和复测

在仓库根目录按[部署说明](../../../docs/deployment_npu.md)配置 CANN 和 PyTorch，并沿用[基线说明](../README.md)的设备、数据和临时目录环境变量。构建产物位于 `flash_rt/npu/lib/libflashrt_npu_950.so`。前端在建图前选择实现，修改开关后重新加载模型。[前端入口](../../../flash_rt/npu/frontends/torch/pi05.py#L96) · [动态库绑定](../../../flash_rt/npu/core/native_kernels.py#L124)

```bash
set -e
bash scripts/npu/build_950.sh
D="$PWD/benchmarks/pi05_950"
OUT="$(mktemp -d "$D/runtime/gated-ada.XXXXXXXX")"
python "$D/measure_gated_ada.py"
for enabled in 0 1; do
    FLASHRT_NPU_GATED_ADA="$enabled" python "$D/measure.py" \
        --data "$D/runtime/data" --checkpoint ../../.pi05_assets/lerobot_pi05_libero_v044 \
        --out "$OUT/$enabled" --profile "$OUT/$enabled/trace"
    python "$D/summarize_trace.py" --profile "$OUT/$enabled/trace" --out "$OUT/$enabled"
done
for file in tokens.json actions.npy raw_reference.npy; do
    cmp "$OUT/0/$file" "$OUT/1/$file"
done
python "$D/measure_mlp_layout.py"
```
