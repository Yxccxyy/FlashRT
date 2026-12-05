"""Report individual output projection launches and average active core counters."""
from collections import Counter
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from summarize import avg, read


def collect(root):
    for path in sorted(root.rglob("OpBasicInfo_*.csv")):
        info, = read(path.parent, "OpBasicInfo")
        name = info["Op Name"].lower()
        variant = path.relative_to(root).parts[0]
        op = "matmul" if variant == "cann" else "action_out"
        expected = ("matmul",) if op == "matmul" else ("action_out", "out_split")
        if not any(k in name for k in expected):
            raise ValueError(f"Unexpected kernel in {path}: {name}")
        pipes = read(path.parent, "PipeUtilization")
        yield dict(variant=variant, op=op, launch=path.parent.name, us=float(info["Task Duration(us)"]),
                   cube_us=avg(pipes, "aic_cube_time(us)"),
                   mte2_us=avg(pipes, "aic_mte2_time(us)"),
                   mte2_pct=avg(pipes, "aic_mte2_ratio", 100),
                   vec_us=avg(pipes, "aiv_vec_time(us)") if "aiv_vec_time(us)" in pipes[0] else "",
                   gm_l1_kib=avg(read(path.parent, "Memory"), "GM_to_L1_datas(KB)"))


if __name__ == "__main__":
    rows = list(collect(Path(sys.argv[1])))
    counts = Counter(r["op"] for r in rows)
    if counts != {"action_out": 5, "matmul": 5}:
        raise ValueError(counts)
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
