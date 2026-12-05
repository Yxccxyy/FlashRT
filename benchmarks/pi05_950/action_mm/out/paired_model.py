"""Compare CANN and fixed action output projections in otherwise identical graphs."""
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paired_replay


def summarize(root, custom):
    path, = root.rglob("kernel_details.csv")
    groups = {k: [] for k in ("cann_out", "action_out", "qkv", "attention")}
    with path.open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        name, shape = row["Name"], row["Input Shapes"].strip('"')
        if "action_out_950" in name:
            key = "action_out"
        elif "MatMul" in name and shape == "50,2048;1024,2048":
            key = "cann_out"
        elif "action_qkv_950" in name:
            key = "qkv"
        elif "FusedInferAttentionScore" in name and shape.startswith("1,50,2048;"):
            key = "attention"
        else:
            continue
        groups[key].append(float(row["Duration(us)"]))
    counts = {k: len(v) for k, v in groups.items()}
    expected = dict(cann_out=0 if custom else 180, action_out=180 if custom else 0,
                    qkv=180, attention=180)
    if counts != expected or len(rows) != 1620:
        raise ValueError(f"Unexpected frame 23 trace in {path}: {len(rows)} kernels, {counts}")
    ms = {k: round(sum(v) / 1000, 6) for k, v in groups.items()}
    return dict(kernels=len(rows), counts=counts, ms=ms,
                target_ms=ms["action_out" if custom else "cann_out"],
                kernel_sum_ms=round(sum(float(r["Duration(us)"]) for r in rows) / 1000, 6))


def profile(out, old, new, prompt, frame):
    return paired_replay.profile_pair(out, old, new, prompt, frame, summarize)


if __name__ == "__main__":
    paired_replay.main(__doc__, paired_replay.restore_action_out, profile,
                       keep_action_qkv=True, keep_action_out=True)
