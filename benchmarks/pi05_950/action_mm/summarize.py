"""Export each launch, averaging active cores separately for Cube and Vector."""
import argparse
import csv
from pathlib import Path
import statistics
import sys

from measure import SHAPES


def read(folder, table):
    path, = folder.glob(table + "_*.csv")
    with path.open() as f:
        return list(csv.DictReader(f))


def avg(rows, field, scale=1):
    values = [float(r[field]) for r in rows if r[field] not in ("NA", "")]
    return round(statistics.mean(values) * scale, 4) if values else ""


def total(rows, field):
    values = [float(r[field]) for r in rows if r[field] not in ("NA", "")]
    return round(sum(values), 3) if values else ""


def collect(root, down_pair=False):
    shapes = {"down-cann": SHAPES["down"], "down-static": SHAPES["down"]} if down_pair else SHAPES
    for op, (k, n) in shapes.items():
        paths = sorted((root / op).rglob("OpBasicInfo_*.csv"))
        if len(paths) != 5:
            raise ValueError(f"{op}: expected five launches, found {len(paths)}")
        for path in paths:
            folder = path.parent
            info, = read(folder, "OpBasicInfo")
            expected = "down_split" if op == "down-static" else "MatMulV3"
            if expected not in info["Op Name"]:
                raise ValueError(f"unexpected kernel in {path}")
            pipes = read(folder, "PipeUtilization")
            memory = read(folder, "Memory")
            cache = read(folder, "L2Cache")
            arith = read(folder, "ArithmeticUtilization")
            yield dict(op=op, m=50, k=k, n=n, launch=folder.name,
                       us=info["Task Duration(us)"], cube_blocks=info["Block Dim"],
                       vector_blocks=info["Mix Block Dim"], kernel=info["Op Name"],
                       cube_time_us=avg(pipes, "aic_time(us)"),
                       cube_busy_us=avg(pipes, "aic_cube_time(us)"),
                       vector_time_us=avg(pipes, "aiv_time(us)"),
                       gm_l1_kib=total(memory, "GM_to_L1_datas(KB)"),
                       l0c_gm_kib=total(memory, "L0C_to_GM_datas(KB)"),
                       gm_ub_kib=total(memory, "GM_to_UB_datas(KB)"),
                       gm_write_kib=total(memory, "write_main_memory_datas(KB)"),
                       cube_pct=avg(pipes, "aic_cube_ratio", 100),
                       scalar_pct=avg(pipes, "aic_scalar_ratio", 100),
                       mte1_pct=avg(pipes, "aic_mte1_ratio", 100),
                       mte2_pct=avg(pipes, "aic_mte2_ratio", 100),
                       fix_pct=avg(pipes, "aic_fixpipe_ratio", 100),
                       vector_pct=avg(pipes, "aiv_vec_ratio", 100),
                       vector_mte2_pct=avg(pipes, "aiv_mte2_ratio", 100),
                       vector_mte3_pct=avg(pipes, "aiv_mte3_ratio", 100),
                       cube_l2_read_hit_pct=avg(cache, "aic_read_hit_rate(%)"),
                       cube_instr=avg(arith, "aic_cube_total_instr_number"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--down-pair", action="store_true")
    args = parser.parse_args()
    data = list(collect(args.root, args.down_pair))
    writer = csv.DictWriter(sys.stdout, fieldnames=data[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
