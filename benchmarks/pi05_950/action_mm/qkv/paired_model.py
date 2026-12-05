"""Compare CANN action QKV + DecoderRope950 with one fused projection in full graphs."""
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paired_replay


def summarize(root, fused):
    path, = root.rglob("kernel_details.csv")
    groups = {k: [] for k in ("qkv_mm", "rope", "joint", "attention")}
    with path.open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        name, shape = row["Name"], row["Input Shapes"].strip('"')
        if "action_qkv_950" in name:
            key = "joint"
        elif "decoder_rope_950" in name:
            key = "rope"
        elif "MatMul" in name and shape == "50,1024;2560,1024":
            key = "qkv_mm"
        elif "FusedInferAttentionScore" in name and shape.startswith("1,50,2048;"):
            key = "attention"
        else:
            continue
        groups[key].append(float(row["Duration(us)"]))
    counts = {k: len(v) for k, v in groups.items()}
    expected = dict(qkv_mm=0 if fused else 180, rope=0 if fused else 180,
                    joint=180 if fused else 0, attention=180)
    if counts != expected or len(rows) != (1620 if fused else 1800):
        raise ValueError(f"Unexpected frame 23 trace in {path}: {len(rows)} kernels, {counts}")
    ms = {k: round(sum(v) / 1000, 6) for k, v in groups.items()}
    target = sum(sum(groups[k]) for k in ("qkv_mm", "rope", "joint"))
    return dict(kernels=len(rows), counts=counts, ms=ms, target_ms=round(target / 1000, 6),
                kernel_sum_ms=round(sum(float(r["Duration(us)"]) for r in rows) / 1000, 6))


def profile(out, old, new, prompt, frame):
    return paired_replay.profile_pair(out, old, new, prompt, frame, summarize)


if __name__ == "__main__":
    paired_replay.main(__doc__, paired_replay.restore_action_qkv, profile, keep_action_qkv=True)
