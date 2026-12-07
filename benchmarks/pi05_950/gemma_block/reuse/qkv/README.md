# Gemma QKV 跨行块复用权重

950DT 9582，CANN 9.2.2，BF16，B=1，共享物理卡 0。以下测量单独比较 QKV 变更。原库 SHA-256 为 `b60ddb34ae08847ffb064fcbb813dfb6e7dc0211f05496084557e0e6e26b4127`。

## 数据流

[QKV 内核](../../../../../csrc/npu/kernels/encoder_qkv_cube_950.h)在 M=112、30 组、561–672 行时，6 个行块与 10 个头组合出 60 个任务。每个 Cube 原本依次处理编号相差 30 的两个任务，二者读取相同头的权重。现在沿 K 每次推进 64 个通道，同时搬入两块输入，只搬一块权重。权重进入 L0B 后供两次矩阵乘使用，两个结果在各自的 L0C 区域按原顺序 FP32 累加。Vector 仍按原顺序处理 RoPE 和缓存写回。其他尺寸或分核沿用原有实现。

L1 每槽包含两个 112×64 输入块和一个 256×64 权重块，共 60 KiB。六槽合计 360 KiB。L0A、L0B、L0C 分别使用 56、64、224 KiB。L=666 时，输入仍按 10 个头读取，约 26.02 MiB。权重从重复读取 6 次减为 3 次，节省 30 MiB。该数字包括 L2 命中。

## 实测

[单算子硬件计数](launches.csv)使用固定权重，预热 10 次，采集 5 次。各流水时间先按核平均再取 5 次中位数，搬运量按核求和。

| 指标 | 原实现 | 复用权重 |
|---|---:|---:|
| 单次耗时 | 28.473 μs | 25.404 μs |
| GM 到 L1 | 86.023 MiB | 56.023 MiB |
| Cube 活跃时间 | 17.377 μs | 17.377 μs |
| Cube 活跃占比 | 65.73% | 74.00% |
| MTE1 活跃时间 | 9.435 μs | 6.200 μs |
| MTE2 活跃时间 | 22.311 μs | 16.749 μs |
| L2 读命中率 | 78.34% | 66.98% |

[直接对照](compare.json)在 513–768 的每个长度上逐位比较 Q、K、V 和缓存尾部。另在若干边界和常见长度轮换 17 份独立权重，交替回放两张图。L=666 时中位数由 28.749 降至 25.569 μs。单层 Mega 与原分离库的 256 种长度对照也逐位一致。

| 双相机 214 帧交替回放 | 整图中位数 ms | 17 个完整层累计 ms | 更快帧数 |
|---|---:|---:|---:|
| [原版先运行](forward.json) | 15.8666 → 15.8146 | 6.7587 → 6.6980 | 212 |
| [新版先运行](reverse.json) | 15.8805 → 15.8095 | 6.7612 → 6.7053 | 214 |

完整层累计时间单独采自第 23 帧。两侧共用最后一层的新版独立 QKV，仅前 17 层切换 Mega 库。两轮原始动作与最终动作均逐字节一致。

## 复测

在仓库根目录加载 CANN、PyTorch 和数据环境。按上层说明构建两版启用 Mega 的库，OLD 指向基线库，NEW 指向仅优化 QKV 的库。设置可用设备 ASCEND_RT_VISIBLE_DEVICES 和权重路径 FLASH_RT_PI05_CKPT。

```bash
D=benchmarks/pi05_950
P=$D/gemma_block/reuse/qkv
OLD=$(realpath "$OLD")
NEW=$(realpath "$NEW")
export PYTHONPATH="$PWD:${PYTHONPATH:-}" FLASHRT_NPU_FUSED_OPS=1 FLASHRT_NPU_LIBRARY_950="$NEW"
R=$(mktemp -d)
python "$P/compare.py" "$OLD" "$NEW" "$R/compare.json"
bash "$P/collect.sh" "$OLD" "$NEW" "$R/profile"
python "$D/gemma_block/check.py" --all --reference-library "$OLD"
args=(--checkpoint "$FLASH_RT_PI05_CKPT" --data "$D/runtime/data" --old-library "$OLD")
python "$D/gemma_block/paired_builds.py" "${args[@]}" --out "$R/forward"
python "$D/gemma_block/paired_builds.py" "${args[@]}" --new-first --out "$R/reverse"
```
