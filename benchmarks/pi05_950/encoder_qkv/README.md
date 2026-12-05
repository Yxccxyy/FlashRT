# π0.5 观测主干 QKV 投影与前缀写入

Ascend950DT_9582，B=1，BF16，双相机，50 步动作，10 轮去噪。本阶段保持门控 AdaRMSNorm 和动作专家 RoPE 融合开启，单独对比观测编码器合并投影前后的耗时。两轮整图回放均缩短约 **0.53 ms（2.3%）**。当前整组融合使用后续的 [Cube 与 Vector 混合内核](../encoder_cv/README.md)。本文保留两内核方案的历史数据。

## 每层做了什么

以 512 个图像位置和 154 个文本位置为例。加载时沿输出维拼接 Q、K、V 权重，原键改为合并权重的连续视图。每层仍保存 10 MiB BF16 投影权重，拼接时需要临时空间。CPU 参考权重保持原样。

```text
归一化输入 [666,2048]
            │
            ▼
Cube     一次 MatMul，权重 [2560,2048]
            │
            ▼
Vector   读取 [666,2560]，按位置复用旋转参数
            ├─ Q [666,2048] → RoPE → 当前层 Attention
            ├─ K [666,256]  → RoPE → K 缓存前 666 行
            └─ V [666,256]         → V 缓存前 666 行
```

观测 Attention 只读取前缀视图。动作专家沿用同一层缓存，逐轮更新后 50 行。原有的整段前缀复制可以省去。仍有两个计算内核，矩阵乘的结果经过全局内存传给已有的 950 旋转内核。最后一层沿用原来的提前返回，仍计算 Q。

[权重处理和编码器](../../../flash_rt/npu/models/pi05/fast.py) · [缓存接入](../../../flash_rt/npu/models/pi05/captured.py) · [复用的旋转内核](../../../csrc/npu/kernels/decoder_rope_950.cpp)

## 同卡真实回放

6 号卡，CANN 9.2.2，torch-npu 2.10.0.post7。每组在独立进程回放 LIBERO 第 0 条轨迹两遍，固定动作噪声。下表单位为 ms，取第二遍 214 帧，5 种长度全部复用图。接口计时含预处理与动作返回。

| 运行顺序 | 图回放中位数 | 接口中位数 | 接口 P95 |
|---|---:|---:|---:|
| [开启](on/summary.json) | 22.430 | 23.265 | 23.646 |
| [关闭](off/summary.json) | 22.957 | 23.750 | 23.901 |
| [关闭复测](off/repeat.json) | 22.954 | 23.924 | 24.114 |
| [开启复测](on/repeat.json) | 22.426 | 23.376 | 24.062 |

第 23 帧单独追踪，按编码器 RMSNorm 之后的序列识别，避免混入 180 次动作侧旋转。每层从 3 次投影、4 次转换和 2 次旋转变成 1 次投影和 1 次旋转写入。下表只统计计算内核。省掉的 36 次前缀拷贝没有另算成计算内核。

| 指标 | [关闭](off/operators.csv) | [开启](on/operators.csv) |
|---|---:|---:|
| 18 层投影累计 | 0.635 ms | 0.404 ms |
| 18 层旋转及类型转换累计 | 0.464 ms | 0.196 ms |
| 两部分合计 | 1.099 ms | 0.600 ms |
| 整图计算内核数 | 2355 | 2229 |

四组 token 和 214 帧动作均与[基线](../baseline/summary.json)逐字节一致。首轮两组另核对第 23 帧独立噪声的原始动作，逐字节一致。共享主机上有进程中断，关闭复测在计时和动作保存完成后中断，反序两组只使用计时、token 和动作。Profiler 提示停止时可能记录不全，首轮已核对 18 层匹配数量和内核数差值。74 项回归测试通过，单独开启本项另通过 4 项模型测试，包含 FP32 参考。未测试闭环成功率。

## 单层与 msprof

4 号卡独立测量。固定输入重复图回放，原路径包括前缀写入。单层中位数从 51.29 降至 28.33 µs。覆盖 664–668 行和 899 行共 24 组，逐位核对 Q、完整 K/V 和动作后缀。[结果](micro.json) · [脚本](../measure_encoder_qkv.py)

| 优化后内核 | 分块数 | 独立任务耗时 | 计算流水活跃 | 搬入活跃 |
|---|---:|---:|---:|---:|
| [投影](msprof/projection_PipeUtilization.csv) | 30 | 22.88 µs | Cube 80.0% | 71.2% |
| [旋转和写入](msprof/rope_PipeUtilization.csv) | 64 | 10.91 µs | Vector 10.7% | 52.7% |

[每项预热 10 次，采集 5 次](msprof/launches.csv)。活跃比例先按块平均，再取五次中位数。不同流水可以重叠，活跃比例不能直接换算成峰值算力利用率。独立任务包含不同于图内连续调用的调度开销。

## 排除的动作 Attention 方案

400 个查询共享同一个 KV 头，可将 [50,8,256] 无复制地看成 [20,20,256]，再还原输出。[扫描](attention_sweep.json)中单算子从 16.82 降至 16.32 µs，但[真实图追踪](attention_replay.csv)中 180 次累计从 3.10–3.12 增至 3.14 ms，两轮整图均变慢。仅保留[扫描脚本](../measure_decoder_attention.py)和记录，产品路径维持原布局。

## 复测

在仓库根目录按[基线说明](../README.md)准备数据和环境。使用 9.2.2 的环境脚本及同版本编译的动态库。以下脚本直接测量两内核方案。当前模型对照见[整组融合复测](../README.md#整组融合复测)。

```bash
set -e
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
D="$PWD/benchmarks/pi05_950"
mkdir -p "$D/runtime"
out=$(mktemp -d "$D/runtime/encoder.XXXXXXXX")
bash scripts/npu/build_950.sh
python "$D/measure_encoder_qkv.py"
for op in projection rope; do
    mkdir -p "$out/$op"
    (cd "$out/$op" && msprof op --output="$PWD" \
        --aic-metrics=PipeUtilization,Memory,ArithmeticUtilization,L2Cache \
        --launch-count=5 --warm-up=10 --replay-mode=kernel \
        "$(which python)" "$D/measure_encoder_qkv.py" --profile "$op" --calls 5)
done
```
