"""Summarize msprof op runs, keeping each launch and the per-engine averages."""
import argparse
import csv
from pathlib import Path
import statistics
import sys


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def mean(rows, key, scale=1):
    values = [float(r[key]) for r in rows if r[key] not in ("", "NA")]
    return round(statistics.mean(values) * scale, 4) if values else ""


def summarize(directory):
    for path in sorted(directory.glob("OPPROF_*/*/*/OpBasicInfo_*.csv")):
        info, = read_csv(path)
        pipes = read_csv(next(path.parent.glob("PipeUtilization_*.csv")))
        cache = read_csv(next(path.parent.glob("L2Cache_*.csv")))
        yield dict(op=directory.name, launch=path.parent.name, us=info["Task Duration(us)"],
                   cube_blocks=info["Block Dim"], vector_blocks=info["Mix Block Dim"],
                   cube_pct=mean(pipes, "aic_cube_ratio", 100),
                   mte1_pct=mean(pipes, "aic_mte1_ratio", 100),
                   mte2_pct=mean(pipes, "aic_mte2_ratio", 100),
                   fix_pct=mean(pipes, "aic_fixpipe_ratio", 100),
                   vector_pct=mean(pipes, "aiv_vec_ratio", 100),
                   cube_l2_read_hit_pct=mean(cache, "aic_read_hit_rate(%)"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    args = parser.parse_args()
    rows = [row for directory in args.directories for row in summarize(directory)]
    if not rows:
        parser.error("no msprof op exports found")
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
