"""Compare per-core pipeline counters for the two Gate/Up schedules."""
import argparse
import csv
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from summarize import avg, read


def collect(root, variant):
    for name, expected in (("prof-1", "action_gu_950"), (f"prof{variant}", "test_gu")):
        paths = sorted((root / name).rglob("OpBasicInfo_*.csv"))
        if len(paths) != 5:
            raise ValueError(f"expected 5 launches in {name}")
        launches = []
        for path in paths:
            d = path.parent
            info, = read(d, "OpBasicInfo")
            if expected not in info["Op Name"]:
                raise ValueError(info["Op Name"])
            pipes = read(d, "PipeUtilization")
            memory = read(d, "Memory")
            cache = read(d, "L2Cache")
            us = float(info["Task Duration(us)"])
            launches.append((us, d))
            yield dict(schedule=name, launch=d.name, us=us,
                       aic_us=avg(pipes, "aic_time(us)"),
                       cube_us=avg(pipes, "aic_cube_time(us)"),
                       cube_pct=avg(pipes, "aic_cube_ratio", 100),
                       mte2_us=avg(pipes, "aic_mte2_time(us)"),
                       mte2_pct=avg(pipes, "aic_mte2_ratio", 100),
                       mte1_us=avg(pipes, "aic_mte1_time(us)"),
                       aiv_us=avg(pipes, "aiv_time(us)"),
                       vec_us=avg(pipes, "aiv_vec_time(us)"),
                       gm_l1_kib=avg(memory, "GM_to_L1_datas(KB)"),
                       l2_hit_pct=avg(cache, "aic_read_hit_rate(%)"))
        shutil.copyfile(sorted(launches)[2][1] / "visualize_data.bin", root / (name + ".bin"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--variant", type=int, default=11)
    args = parser.parse_args()
    data = list(collect(args.root, args.variant))
    writer = csv.DictWriter(sys.stdout, fieldnames=data[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
