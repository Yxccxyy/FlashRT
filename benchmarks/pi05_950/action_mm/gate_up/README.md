# π0.5 动作专家 Gate+Up 和 GeGLU 融合

**图回放中位数从 21.491 ms 降至 20.588 ms，下降 4.2%。每次推理减少 180 次内核调用。** 对照版本为 `e6c076f4`，两条路径均保留静态 Down。950DT BF16、动作长度 50、`FLASHRT_NPU_FUSED_OPS=1` 时生效。其他长度沿用 CANN。更新后重新编译 950 库并加载模型。

后续的[搬运与计算重叠实验](overlap_results/README.md)比较了 2 至 6 个权重缓冲区，正式路径已采用四缓冲和分段输入。下文记录初始双缓冲方案与 CANN 的对照。

## 模型内实测

2026-12-05，Ascend 950DT 9582，共享物理卡 0，CANN 9.2.2，PyTorch 2.10.0，torch-npu 2.10.0.post7。B=1，双相机，10 轮去噪。

[逐帧对照](paired_model.py)从配对权重还原原始稠密权重，分别捕获两组完整图。LIBERO 同一帧使用相同输入和噪声，奇偶帧交替先后顺序。第一遍预热，第二遍计时。比较两遍的原始输出和 50×7 动作，全部逐字节一致。[独立复测](model/independent.json)的图回放中位数为 20.545 ms，分词、214 帧动作和第 23 帧独立噪声下的原始输出均与历史基线逐字节一致。未测闭环成功率。

| [214 帧图回放](model/frames.csv) | 中位数 ms | P95 ms | 最慢 ms |
|---|---:|---:|---:|
| CANN MatMul + GeGLU | 21.491 | 21.572 | 95.058 |
| 融合 | 20.588 | 21.035 | 90.746 |

207 帧更快。逐帧节省时间的中位数为 0.904 ms。共享负载有波动，保留全部样本。以上计时不含分词、首次捕图和 Python 接口。

[第 23 帧独立采样](model/summary.json)中，180 次 Gate+Up MM 共 1.673 ms，180 次 GeGLU 共 0.862 ms。合为 180 次调用后共 1.585 ms，**这部分下降 37.5%**。整图内核数由 [2160](model/old.csv) 降至 [1980](model/new.csv)。[其他投影](model/projections.csv)保持相同实现。

## 数据流

```text
X [50,1024] BF16 → 每个 Cube 全载到 L1
   32 个 Cube 各负责 128 个输出通道
   每段 K=256 复用 L0A，分别累加两路 FP32 结果
             Gate                       Up
               ↓ Fixpipe 转 BF16         ↓ Fixpipe 转 BF16
               UB                        UB
               ↓ 提前计算 GELU            │
             FP32 ──────────── 逐元素乘 ──┘
                                ↓ 转 BF16
                     GM [50,4096] → 静态 Down
```

- [权重加载](../../../../flash_rt/npu/models/pi05/fast.py)将每层两份权重排成 `[32,2,64,128,16]`，按输出列配对。释放原始设备投影引用，跳过原路径的 Gate/Up 拼接。省去每层一份 16 MiB 拼接权重，18 层共 288 MiB 逻辑存储。实际进程占用受分配器缓存影响。
- [Cube](../../../../csrc/npu/kernels/action_gu_cube_950.h)将 50 行对齐到 64 行，按 K=128 执行 MMAD。两个投影分别用 Fixpipe 将有效行直接送入配对 Vector 的 UB。每个 Vector 处理 64 列，共 64 个 Vector。
- [Vector](../../../../csrc/npu/kernels/action_gu_vec_950.h)按 CANN 9.2.2 GeGluV2 的 tanh 路径计算。两路投影先舍入到 BF16，激活在 FP32 中计算，乘完 Up 再舍入。观测编码器单独调用 BF16 GELU，在乘法前另有一次舍入，不能直接套用其 Vector 实现。
- 每层省去 `[50,8192]` BF16 中间投影的一次 GM 写回和一次读取。180 次共减少 281.25 MiB 逻辑读写，实际 HBM 流量取决于缓存。
- 模板仅覆盖这一个动作专家算子。与 Down 共用 [L1 到 L0 搬运原语](../../../../csrc/npu/kernels/action_mm_950.h)。

## 流水选择

[首轮](sweep.json)、[反向扫描](reverse.json)和[较大分块](sweep512.json)均轮换 18 份权重，取 30 次图回放折算到每层的中位数，单位 µs。各配置与 CANN 逐位一致。选用 K=256、复用 L0A、提前计算 GELU。K=512 增加缓冲占用，实测没有明显优势。

| 投影顺序 | 激活时机 | K=256 首轮 | K=256 反向 | K=512 |
|---|---|---:|---:|---:|
| 先 Gate 再 Up | 等两路到齐 | 10.21 | 11.01 | 10.38 |
| 先 Gate 再 Up | 提前 | 10.04 | 9.95 | 10.01 |
| 交错复用 L0A | 等两路到齐 | 10.16 | 10.57 | 10.28 |
| 交错复用 L0A | 提前 | 9.96 | 9.80 | 9.97 |
| CANN 两次基线 | | 14.05 / 14.08 | 13.84 / 13.76 | 14.42 / 14.34 |

[最终复测](final.json)使用另一随机种子，每组对照 16 份随机输入与 18 份图回放输出，四种配置皆逐位一致。提前激活时，顺序投影和交错复用分别为 10.048 和 10.048 µs，差异很小。前两次扫描交错复用略快，因此保留该配置。

[单算子 msprof](msprof.csv)每项预热 10 次、采集 5 次。CANN MatMul 和 GeGLU 各自的中位数为 9.82 和 4.71 µs，融合内核为 9.55 µs。融合内核的 Cube、MTE2、Vector 活跃比例分别约 32.6%、75.3%、4.4%。各流水可重叠。工具提示部分子块的动态插桩数据可能缺失，性能结论以模型内对照为主。

## 复测

按[基线说明](../../README.md)配置环境、数据与权重，选择一张物理卡。在仓库根目录执行。正式库只包含四缓冲方案，历史参数扫描使用独立实验库。重新运行模型对照和 serving 采样会测到当前正式版本。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
D=benchmarks/pi05_950
B="$D/action_mm/gate_up"
bash scripts/npu/build_950.sh
bash "$B/build.sh" 256
R=$(mktemp -d "$D/runtime/action_gu/check.XXXXXXXX")
python -m pytest -q tests/test_npu_action_gu.py "$B/test_gu_candidates.py"
python "$B/measure_gu.py" --out "$R/sweep.json"
python "$B/measure_gu.py" --seed 93 --early 1 0 --reuse 1 0 --out "$R/reverse.json"
bash "$B/build.sh" 512
python "$B/measure_gu.py" --out "$R/sweep512.json"
bash "$B/build.sh" 256
python "$B/measure_gu.py" --seed 217 --trials 16 --out "$R/final.json"
bash "$B/profile.sh"
python "$B/paired_model.py" --checkpoint ../../.pi05_assets/lerobot_pi05_libero_v044 \
    --data "$D/runtime/data" --out "$R/model"
```

profile.sh 打印采样目录，其中 matmul.bin、geglu.bin 和 action_gu.bin 分别为各自耗时居中的样本，可用 MindStudio Insight 打开。
