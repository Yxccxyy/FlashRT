"""Compare CANN Gemma Down + residual with the joint 950DT kernel in complete graphs."""
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "action_mm"))
import paired_replay


def summarize(root, fused):
    path, = root.rglob("kernel_details.csv")
    with path.open() as f:
        rows = sorted(csv.DictReader(f), key=lambda r: float(r["Start Time(us)"]))
    groups = {k: [] for k in ("down_mm", "residual", "joint", "gate_up")}
    for i, row in enumerate(rows):
        name = row["Name"]
        shape = row["Input Shapes"].strip('"')
        if "encoder_down_950" in name:
            key = "joint"
        elif "encoder_gu_950" in name:
            key = "gate_up"
        elif "MatMul" in name and shape.endswith(",16384;2048,16384"):
            key = "down_mm"
            if i + 1 >= len(rows) or not rows[i + 1]["Name"].startswith("aclnnAdd_"):
                raise ValueError(f"{path}: expected residual addition after Down at {i}")
            groups["residual"].append(float(rows[i + 1]["Duration(us)"]))
        else:
            continue
        groups[key].append(float(row["Duration(us)"]))
    counts = {k: len(v) for k, v in groups.items()}
    expected = dict(down_mm=0 if fused else 17, residual=0 if fused else 17,
                    joint=17 if fused else 0, gate_up=17)
    if counts != expected or len(rows) != (1603 if fused else 1620):
        raise ValueError(f"Unexpected frame 23 trace in {path}: {len(rows)} kernels, {counts}")
    ms = {k: round(sum(v) / 1000, 6) for k, v in groups.items()}
    target = sum(sum(groups[k]) for k in ("down_mm", "residual", "joint"))
    return dict(kernels=len(rows), counts=counts, ms=ms, target_ms=round(target / 1000, 6),
                kernel_sum_ms=round(sum(float(r["Duration(us)"]) for r in rows) / 1000, 6))


def profile(out, old, new, prompt, frame):
    return paired_replay.profile_pair(out, old, new, prompt, frame, summarize)


if __name__ == "__main__":
    paired_replay.main(__doc__, profile=profile, keep_action_qkv=True, keep_action_out=True,
                       compare_encoder_down=True)
