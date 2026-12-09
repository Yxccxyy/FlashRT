# π0.5 在昇腾 950DT 上的 M=10 推理

后续以双相机、B=1、BF16、10 个动作、10 轮去噪为主测配置。动作专家每轮处理 10 行，初始噪声为 `[10,32]`，最终输出 `[10,7]`。NPU 前端默认使用这一长度。通过 `action_horizon=50` 可继续运行原有 50 行路径。

两种预测长度分别对照各自的旧实现。改变预测长度会改变动作之间的双向注意力，直接预测 10 步与预测 50 步后截取前 10 步不保证等价。这里验证推理实现的数值一致性，未评估改变预测长度后的闭环任务成功率。

## 2026-12-08 迁移后复测

从 `eddbdc5d` 继续开发，保留 M=10 主测和 M=50 兼容路径。本轮减少了[固定桶提示更新](../fixed_prompt/README.md)的图外写入，并给 [Gemma 配对脚本](../gemma_block/README.md#复现)增加动作长度选项。后续可用[本次同卡结果](recheck.json)对照，文件中记录了模型版本、权重和动态库校验值。

950DT 9582 的 3 号卡，CANN 9.2.2，torch_npu 2.13.0，启用融合并编译 Mega。精确长度模式下，两条路径共享权重，按帧交替执行。每轮预热 214 帧，再测 214 帧。原始动作与最终动作均逐位一致。

| 捕图顺序 | 分离回放中位数 | Mega 回放中位数 | 逐帧节省中位数 | Mega 更快 |
|---|---:|---:|---:|---:|
| 分离先 | 14.531 ms | 14.493 ms | 37.17 μs | 213/214 |
| Mega 先 | 14.527 ms | 14.493 ms | 34.30 μs | 212/214 |

同一构建下，Mega 的精确长度与固定桶在首遍和预热后的 214 帧上均逐位一致，18 个边界案例也通过。预热后设备回放中位数分别为 14.494 和 14.660 ms，包含设置提示和推理的主机用时分别为 14.863 和 15.057 ms。固定桶可避免首次遇到新长度时在线捕图。图外更新的优化幅度由独立微测衡量。另用随机权重逐长度检查 513–768 行，分离和 Mega 的单层输出、K/V 和预留尾部均逐位一致。

复测使用下方环境及参数，构建时设置 `FLASHRT_NPU_GEMMA_MEGA=1`。三次整图对照均关闭额外的 profiler 采集。

```bash
python "$D/fixed_prompt/check.py" "${args[@]}" --horizon 10 --no-profile --require-bitwise --out "$R/fixed10"
python "$D/gemma_block/paired.py" "${args[@]}" --horizon 10 --no-profile --out "$R/gemma10"
python "$D/gemma_block/paired.py" "${args[@]}" --horizon 10 --no-profile --new-first --out "$R/gemma10_reverse"
```

## M=10 适配时的整图实测

单卡 950DT 9582，CANN 9.2.2，共享环境。LIBERO 第一条轨迹 214 帧，文本长度 152–156。设备时间取预热后的回放中位数，不含分词、首次捕图、仿真和控制。调用次数来自第 23 帧（从零计）。

| [0 号卡独立进程测量](serving.json) | 设备回放 | 每次内核调用 |
|---|---:|---:|
| M=10，关闭全部可选融合 | 28.628 ms | 6355 |
| M=10，适配前，已开启原有融合 | 18.202 ms | 1925 |
| M=10，本版，分离式 Gemma | 14.542 ms | 1353 |
| M=50，本版，分离式 Gemma | 15.826 ms | 1353 |

M=10 相对关闭融合约 1.97 倍加速。两次独立运行的 214 帧最终动作逐位一致。第 23 帧另与 [CPU FP32 参考](parity.json)对照，32 维原始动作的余弦相似度为 0.9999968。旧版本 `893a345b` 的融合开关已覆盖视觉、Gemma 和部分动作处理，但完整动作专家融合只在 M=50 启用。本次新增收益用下面的同帧交替回放衡量。

| 6 号卡 M=10 配对对照 | 适配前 | 本版 | 更快帧数 |
|---|---:|---:|---:|
| [原版先捕图](forward.json) | 18.189 ms | 14.512 ms | 214/214 |
| [新版先捕图](reverse.json) | 18.185 ms | 14.517 ms | 214/214 |

两轮均降低约 20.2%。每帧使用相同观测、权重和噪声。原始动作与最终动作均逐位一致。第一轮第 23 帧的动作专家内核耗时之和由 9.180 ms 降至 5.539 ms，调用由 1682 降至 1110 次。图像与观测编码路径保持不变。此时 Gemma 约 6.74 ms，已超过动作专家。

## 适配范围

- [输入投影与动作更新](../action_tail/README.md)按 10 行读写。矩阵乘按 16 行对齐，避免沿用 50 行路径的 64 行计算块。参见[单算子对照](tail.json)和 [msprof 数据](tail_msprof.csv)。
- [QKV 与旋转位置编码](../action_mm/qkv/README.md)和 [O 投影](../action_mm/out/README.md)针对短矩阵分别选择权重分块和流水参数。
- [动作注意力](../action_fa/README.md)把 10 个位置的 8 个查询头排成 80 行，5 个 Cube 各处理 16 行。支持 523–778 行 K/V。固定桶在搬入 L1 时跳过填充，保留归约顺序。
- [动作 MLP](../action_mm/mlp.md)复用权重布局，缩小片上工作区，保留归一化与门控投影的并行和 Down 的八段 FP32 归约。

短序列仍需读取同样大小的模型权重，视觉和 Gemma 计算量也没有随动作数缩小。不能按 50/10 直接推算加速比。

## 固定分桶与回归

| M=10 | 精确长度 | 固定分桶 | 内核调用 |
|---|---:|---:|---:|
| [分离，5 号卡](split.json) | 14.512 ms | 14.683 ms | 1353 |
| [Mega，3 号卡](mega.json) | 14.489 ms | 14.656 ms | 1268 |

两种构建都通过 214 帧和 18 个边界案例的逐位对照，包括同桶切换、跨桶切换及有效 K/V 检查。固定桶把捕图移至模型加载阶段，预热回放约多 0.17 ms。不同卡的微小差异不能单独归因于 Mega。M=50 的 214 帧动作和第 23 帧原始输出与历史基线逐位相同。M=50 也通过了 Mega 的固定分桶回归。

## 使用与复测

在仓库根目录加载 CANN 和 PyTorch 环境，设置 `ASCEND_RT_VISIBLE_DEVICES`、`FLASH_RT_PI05_CKPT`，准备 LIBERO 数据。升级后重新编译动态库并重启进程。使用同一融合开关，模型按动作长度选择内核，其他长度保留原有路径。

```bash
D=benchmarks/pi05_950
R=$(mktemp -d)
export PYTHONPATH="$PWD:${PYTHONPATH:-}" FLASHRT_NPU_FUSED_OPS=1
export FLASHRT_PI05_STATE_PROMPT_MODE=exact
args=(--checkpoint "$FLASH_RT_PI05_CKPT" --data "$D/runtime/data")
FLASHRT_NPU_GEMMA_MEGA=0 FLASHRT_NPU_BUILD_DIR="$R/lib" bash scripts/npu/build_950.sh
export FLASHRT_NPU_LIBRARY_950="$R/lib/libflashrt_npu_950.so"

python "$D/m10/paired.py" "${args[@]}" --out "$R/forward"
python "$D/m10/paired.py" "${args[@]}" --new-first --out "$R/reverse"
python "$D/measure.py" "${args[@]}" --horizon 10 --out "$R/m10" --profile "$R/m10/trace"
FLASHRT_NPU_FUSED_OPS=0 python "$D/measure.py" "${args[@]}" --horizon 10 --out "$R/off" --profile "$R/off/trace"
python "$D/verify.py" --data "$D/runtime/data" --out "$R/m10"
python "$D/fixed_prompt/check.py" "${args[@]}" --horizon 10 --require-bitwise --out "$R/fixed"
```

配对脚本在权重打包前保存稠密动作权重，复现旧路径，同时共用视觉和观测编码权重。复测 Mega 时将编译宏设为 1 并使用新的输出目录。复测 M=50 时给 `measure.py` 和 `fixed_prompt/check.py` 传入 `--horizon 50`。
