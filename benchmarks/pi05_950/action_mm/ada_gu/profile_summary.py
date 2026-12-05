"""Report per-launch counters averaged over the corresponding core type."""
from collections import Counter
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from summarize import avg, read


def collect(root):
    for name in ("split", "6x0", "6x4"):
        for path in sorted((root / name).rglob("OpBasicInfo_*.csv")):
            info, = read(path.parent, "OpBasicInfo")
            op = next(k for k in ("gated_ada_950", "action_gu_950", "action_ada_gu_950")
                      if k in info["Op Name"])
            pipes = read(path.parent, "PipeUtilization")
            cube = op != "gated_ada_950"
            yield dict(schedule=name, op=op, launch=path.parent.name,
                       us=float(info["Task Duration(us)"]),
                       cube_us=avg(pipes, "aic_cube_time(us)") if cube else "",
                       mte2_us=avg(pipes, "aic_mte2_time(us)") if cube else "",
                       mte2_pct=avg(pipes, "aic_mte2_ratio", 100) if cube else "",
                       vec_us=avg(pipes, "aiv_vec_time(us)"),
                       gm_l1_kib=avg(read(path.parent, "Memory"), "GM_to_L1_datas(KB)") if cube else "")


if __name__ == "__main__":
    rows = list(collect(Path(sys.argv[1])))
    counts = Counter((r["schedule"], r["op"]) for r in rows)
    if len(counts) != 4 or set(counts.values()) != {5}:
        raise ValueError(counts)
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
