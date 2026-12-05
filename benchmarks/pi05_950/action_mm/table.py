"""Join isolated profiles, graph microbenchmarks and full-model traces."""
import csv
import json
from pathlib import Path
import statistics as st

from measure import SHAPES


def read(root, name):
    with (root / name).open() as f:
        return list(csv.DictReader(f))


def compare(root):
    profile = read(root, "msprof.csv")
    model = read(root, "model.csv")
    replay = json.loads((root / "replay.json").read_text())["cases"]
    for op in SHAPES:
        rows = [r for r in profile if r["op"] == op]
        if len(rows) != 5 or len({r["kernel"] for r in rows}) != 1:
            raise ValueError(f"expected five launches of one kernel for {op}")
        representative = sorted(rows, key=lambda r: float(r["us"]))[2]
        totals = [r for r in model if r["op"] == op]
        stats = {r["weights"]: st.median(r["samples_us"]) for r in replay if r["op"] == op}
        result = dict(op=op, model_mean_us=round(st.mean(float(r["mean_us"]) for r in totals), 4),
                      one_weight_us=round(stats[1], 4), rotating_us=round(stats[18], 4),
                      msprof_us=representative["us"], launch=representative["launch"])
        for field in ("cube_pct", "scalar_pct", "mte2_pct", "fix_pct", "vector_pct"):
            values = [float(r[field]) for r in rows if r[field]]
            result[field] = round(st.median(values), 2) if values else ""
        yield result


if __name__ == "__main__":
    import argparse
    import sys
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    data = list(compare(parser.parse_args().directory))
    writer = csv.DictWriter(sys.stdout, fieldnames=data[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
