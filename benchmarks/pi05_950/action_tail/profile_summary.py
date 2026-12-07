"""Summarize the input and ordinary/final update kernel counters."""
from collections import Counter
import csv
import re
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "action_mm"))
from summarize import avg, read


def collect(root):
    for path in sorted(root.rglob("OpBasicInfo_*.csv")):
        info, = read(path.parent, "OpBasicInfo")
        name = info["Op Name"]
        if "action_input_950" in name:
            op = "input"
        elif "action_update_950" in name:
            # The row-count template parameter precedes Final in new builds.
            match = re.search(r"action_update_950I(?:Li(?:10|50)E)?Lb([01])E", name)
            if not match:
                raise ValueError(name)
            op = "mean" if match[1] == "1" else "step"
        else:
            raise ValueError(name)
        pipes = read(path.parent, "PipeUtilization")
        yield dict(op=op, launch=path.parent.name, us=float(info["Task Duration(us)"]),
                   cube_us=avg(pipes, "aic_cube_time(us)"),
                   mte2_us=avg(pipes, "aic_mte2_time(us)"),
                   vec_us=avg(pipes, "aiv_vec_time(us)") if op != "input" else "")


if __name__ == "__main__":
    rows = list(collect(Path(sys.argv[1])))
    counts = Counter(r["op"] for r in rows)
    if counts != {"input": 5, "step": 5, "mean": 5}:
        raise ValueError(counts)
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
