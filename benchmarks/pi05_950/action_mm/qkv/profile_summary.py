"""Average each engine's active counters across its participating cores."""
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
        op = next(k for k in ("decoder_rope", "action_qkv", "matmul") if k in name)
        pipes = read(path.parent, "PipeUtilization")
        cube = op != "decoder_rope"
        yield dict(op=op, launch=path.parent.name, us=float(info["Task Duration(us)"]),
                   cube_us=avg(pipes, "aic_cube_time(us)") if cube else "",
                   mte2_us=avg(pipes, "aic_mte2_time(us)") if cube else "",
                   mte2_pct=avg(pipes, "aic_mte2_ratio", 100) if cube else "",
                   vec_us=avg(pipes, "aiv_vec_time(us)") if op != "matmul" else "",
                   gm_l1_kib=avg(read(path.parent, "Memory"), "GM_to_L1_datas(KB)") if cube else "")


if __name__ == "__main__":
    rows = list(collect(Path(sys.argv[1])))
    counts = Counter(r["op"] for r in rows)
    if counts != {"decoder_rope": 5, "action_qkv": 5, "matmul": 5}:
        raise ValueError(counts)
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
