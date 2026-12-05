"""Summarize per-core pipeline counters for the RGB patch embedding."""
from collections import Counter
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "action_mm"))
from summarize import avg, read


def collect(root):
    for path in sorted(root.rglob("OpBasicInfo_*.csv")):
        info, = read(path.parent, "OpBasicInfo")
        op = next(k for k in ("image_pack_950", "image_embed_950") if k in info["Op Name"])
        pipes = read(path.parent, "PipeUtilization")
        yield dict(op=op, launch=path.parent.name, us=float(info["Task Duration(us)"]),
                   cube_us=avg(pipes, "aic_cube_time(us)") if op == "image_embed_950" else "",
                   cube_mte2_us=avg(pipes, "aic_mte2_time(us)") if op == "image_embed_950" else "",
                   vec_us=avg(pipes, "aiv_vec_time(us)"), vec_mte2_us=avg(pipes, "aiv_mte2_time(us)"),
                   vec_mte3_us=avg(pipes, "aiv_mte3_time(us)"))


if __name__ == "__main__":
    rows = list(collect(Path(sys.argv[1])))
    counts = Counter(r["op"] for r in rows)
    if counts != {"image_pack_950": 5, "image_embed_950": 5}:
        raise ValueError(counts)
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
