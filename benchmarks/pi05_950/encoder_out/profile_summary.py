"""Summarize per-core pipeline counters for the Gemma O comparison."""
from collections import Counter
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "action_mm"))
from summarize import avg, read


def collect(root):
    for path in sorted(root.rglob("OpBasicInfo_*.csv")):
        info, = read(path.parent, "OpBasicInfo")
        name = info["Op Name"].lower()
        op = next(k for k in ("encoder_out", "matmul", "addrmsnorm") if k in name)
        pipes = read(path.parent, "PipeUtilization")
        yield dict(op=op, launch=path.parent.name, us=float(info["Task Duration(us)"]),
                   cube_us=avg(pipes, "aic_cube_time(us)") if op != "addrmsnorm" else "",
                   cube_pct=avg(pipes, "aic_cube_ratio", 100) if op != "addrmsnorm" else "",
                   mte2_us=avg(pipes, "aic_mte2_time(us)") if op != "addrmsnorm" else "",
                   mte2_pct=avg(pipes, "aic_mte2_ratio", 100) if op != "addrmsnorm" else "",
                   vec_us=avg(pipes, "aiv_vec_time(us)") if op != "matmul" else "")


if __name__ == "__main__":
    rows = list(collect(Path(sys.argv[1])))
    counts = Counter(r["op"] for r in rows)
    if counts != {"encoder_out": 5, "matmul": 5, "addrmsnorm": 5}:
        raise ValueError(counts)
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
