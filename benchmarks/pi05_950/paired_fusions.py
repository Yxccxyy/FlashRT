"""Measure one incremental fusion using identical observations and noise."""
import argparse
import csv
from pathlib import Path
import sys

from cann_inventory import inventory

sys.path.insert(0, str(Path(__file__).resolve().parent / "action_mm"))
import paired_replay


def configure(old, new, stage):
    old.wfe = dict(new.wfe)
    new.wb = dict(new.wb)
    old.wb = dict(new.wb)
    if stage in ("norm", "action"):
        new._image_patches = None
    if stage in ("norm", "action", "image"):
        old._image_patches = None
    if stage == "norm":
        new.wb.pop("action_tail", None)
    if stage in ("norm", "action"):
        old.wb.pop("action_tail", None)
    if stage == "norm":
        old.wfe.pop("encoder_norm")


def summarize(root, fused):
    path, = root.rglob("kernel_details.csv")
    with path.open() as f:
        rows = list(csv.DictReader(f))
    def elapsed(selected):
        return round(sum(float(r["Duration(us)"]) for r in selected) / 1000, 6)
    counts = list(inventory(root))
    norm = [r for r in rows if r["Name"] == "RmsNorm" or "encoder_rms_950" in r["Name"]]
    return dict(kernels=len(rows), kernel_sum_ms=elapsed(rows), norm_ms=elapsed(norm),
                remaining=sum(n for _, kind, n, _ in counts if kind.startswith("cann_")),
                stages=counts)


def profile(out, old, new, prompt, frame):
    return paired_replay.profile_pair(out, old, new, prompt, frame, summarize)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("stage", choices=["norm", "action", "image"])
    args, remaining = parser.parse_known_args()
    paired_replay.main(__doc__, profile=profile, keep_action_qkv=True, keep_action_out=True,
                       compare_latest=lambda old, new: configure(old, new, args.stage), argv=remaining)
