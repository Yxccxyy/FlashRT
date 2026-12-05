"""Collect individual launches for CANN Gate/Up, GeGLU and the fused kernel."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import shutil
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from summarize import read


def metric(rows, field):
    values = [float(r[field]) for r in rows if r.get(field) not in (None, "", "NA")]
    return round(statistics.mean(values) * 100, 3) if values else ""


def collect(root):
    records = []
    for path in sorted(root.rglob("OpBasicInfo_*.csv")):
        info, = read(path.parent, "OpBasicInfo")
        name = info["Op Name"].lower()
        op = next((key for key in ("action_gu", "matmul", "geglu") if key in name.replace("ge_glu", "geglu")), None)
        if op is None:
            raise ValueError(info["Op Name"])
        pipes = read(path.parent, "PipeUtilization")
        records.append((dict(op=op, launch=path.parent.name, us=float(info["Task Duration(us)"]),
                             cube_pct=metric(pipes, "aic_cube_ratio"),
                             scalar_pct=metric(pipes, "aic_scalar_ratio"),
                             mte2_pct=metric(pipes, "aic_mte2_ratio"),
                             fix_pct=metric(pipes, "aic_fixpipe_ratio"),
                             vector_pct=metric(pipes, "aiv_vec_ratio"), kernel=info["Op Name"]), path.parent))
    counts = Counter(r["op"] for r, _ in records)
    if counts != {"action_gu": 5, "matmul": 5, "geglu": 5}:
        raise ValueError(counts)
    for op in counts:
        launches = sorted((r["us"], p) for r, p in records if r["op"] == op)
        shutil.copyfile(launches[2][1] / "visualize_data.bin", root / (op + ".bin"))
    return [r for r, _ in records]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    rows = collect(parser.parse_args().root)
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
