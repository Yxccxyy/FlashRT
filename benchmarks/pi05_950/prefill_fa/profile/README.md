# Gemma 前缀 Attention 单算子对照

从仓库根目录加载 CANN 和 PyTorch 环境，指定空闲卡。采集 msprof 时可按机器情况调整示例中的 CPU 核范围，限制 CANN 大型内核首次插桩的主机开销。脚本默认使用仓内 950 动态库，可通过 `FLASHRT_NPU_LIBRARY_950` 指定待测库的绝对路径。

```bash
export PYTHONPATH="$PWD:$PYTHONPATH"
J=benchmarks/pi05_950/prefill_fa/profile
R=$(mktemp -d)
python "$J/micro.py" --lengths 666 664 665 667 668 --out "$R/micro.json"
python "$J/micro.py" --lengths $(seq 513 768) --rounds 20 --out "$R/sweep.json"
OMP_NUM_THREADS=4 taskset -c 0-7 bash "$J/profile.sh" "$R" 666
```

- `micro.py` 为 17 层分别生成固定 BF16 输入，逐位比较自研和 CANN 输出，并禁止自研路径回退。两张图每轮交换执行顺序。预热 10 轮后计时 60 轮，每轮设备时间除以 17 得到单次耗时。可传多个前缀长度，例如 `--lengths 664 665 666 667 668`。
- `profile.sh` 测一个长度，分别写入 `cann/` 和 `native/`，每次使用新的输出目录。可传入第三个参数 `native` 或 `cann` 单独采集一侧。`summary.json` 取 5 次 msprof op 样本的中位数。`launches.csv` 和 `cores.csv` 为明细。核统计按实际任务块计数，多轮分块时可能超过物理核数。流水时间允许重叠，GM 读取包含命中 L2 的请求。
- 单算子计时和整图回放分别对照。完整支持范围的逐位检查见 [check.py](../check.py)。
