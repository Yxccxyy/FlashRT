"""Compare separate gated AdaRMS + Gate/Up with their joint action kernel."""
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paired_replay


def separate(weights, fast):
    weights.pop("action_ada_gu_kernel")


def summarize(root, fused):
    path, = root.rglob("kernel_details.csv")
    with path.open() as f:
        rows = sorted(csv.DictReader(f), key=lambda r: float(r["Start Time(us)"]))
    groups = {key: [] for key in ("mlp_ada", "other_ada", "gu", "joint", "down")}
    for i, row in enumerate(rows):
        name = row["Name"]
        if "action_ada_gu" in name:
            key = "joint"
        elif "action_gu_950" in name:
            if i == 0 or "gated_ada_950" not in rows[i - 1]["Name"]:
                raise ValueError(f"{path}: missing gated AdaRMS before Gate/Up at {i}")
            key = "gu"
        elif "gated_ada_950" in name:
            before_gu = i + 1 < len(rows) and "action_gu_950" in rows[i + 1]["Name"]
            key = "mlp_ada" if before_gu else "other_ada"
        elif "action_down" in name:
            key = "down"
        else:
            continue
        groups[key].append(float(row["Duration(us)"]))
    counts = {k: len(v) for k, v in groups.items()}
    expected = dict(mlp_ada=0 if fused else 180, other_ada=190, gu=0 if fused else 180,
                    joint=180 if fused else 0, down=180)
    if counts != expected or len(rows) != (1800 if fused else 1980):
        raise ValueError(f"Unexpected frame 23 trace in {path}: {len(rows)} kernels, {counts}")
    ms = {k: round(sum(v) / 1000, 6) for k, v in groups.items()}
    target = sum(sum(groups[k]) for k in ("mlp_ada", "gu", "joint"))
    return dict(kernels=len(rows), counts=counts, ms=ms, target_ms=round(target / 1000, 6),
                kernel_sum_ms=round(sum(float(r["Duration(us)"]) for r in rows) / 1000, 6))


def profile(out, old, new, prompt, frame):
    return paired_replay.profile_pair(out, old, new, prompt, frame, summarize)


if __name__ == "__main__":
    paired_replay.main(__doc__, separate, profile)
