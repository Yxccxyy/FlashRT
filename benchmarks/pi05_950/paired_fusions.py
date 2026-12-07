"""Measure one incremental fusion using identical observations and noise."""
import argparse
import csv
from pathlib import Path
import sys

from cann_inventory import inventory

sys.path.insert(0, str(Path(__file__).resolve().parent / "action_mm"))
import paired_replay


# (total device launches, non-attention CANN launches) on LIBERO frame 23.
BASE = (1586, 383)
NORM = (1586, 365)
ACTION = (1554, 313)
IMAGE = (1543, 300)
VISION = (1353, 0)
EXPECTED = {"norm": (BASE, NORM), "action": (NORM, ACTION), "image": (ACTION, IMAGE),
            "vision": (IMAGE, VISION), "fa": (VISION, VISION), "all": (BASE, VISION)}


def configure(old, new, stage):
    # Recreate the historical paths in implementation order without
    # adding per-kernel switches to the serving runtime.
    old.wfast.pop("action_fa_kernel", None)
    # "all" reproduces the original non-attention comparison in cann_plan.md.
    if stage != "fa":
        new.wfast.pop("action_fa_kernel", None)
    new.wb = dict(new.wb)
    if "vision.native" in new.wb and stage not in ("vision", "fa", "all"):
        from flash_rt.npu.models.pi05.vision_950 import restore_vision_
        restore_vision_(new.wb)
    if stage in ("norm", "action"):
        new._image_patches = None
    if stage == "norm":
        new.wb.pop("action_tail", None)
    active = {"norm": "encoder_norm" in new.wfe, "action": "action_tail" in new.wb,
              "image": new._image_patches is not None, "vision": "vision.native" in new.wb,
              "fa": new.wfast.get("action_fa_kernel") is not None}
    required = ("norm", "action", "image", "vision") if stage == "all" else (stage,)
    if not all(active[key] for key in required):
        raise ValueError(f"Missing implementation for {stage}: {active}")
    old.wfe = dict(new.wfe)
    old.wb = dict(new.wb)
    if stage in ("vision", "all"):
        from flash_rt.npu.models.pi05.vision_950 import restore_vision_
        restore_vision_(old.wb)
    if stage not in ("vision", "fa"):
        old._image_patches = None
    if stage in ("norm", "action", "all"):
        old.wb.pop("action_tail", None)
    if stage in ("norm", "all"):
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
                action_attention_ms=round(sum(ms for stage, kind, _, ms in counts
                                              if stage == "action" and kind in ("attention", "custom_attention")), 6),
                remaining=sum(n for _, kind, n, _ in counts if kind.startswith("cann_")),
                stages=counts)


def profile(stage, out, old, new, prompt, frame):
    reports = paired_replay.profile_pair(out, old, new, prompt, frame, summarize)
    for name, expected in zip(("old", "new"), EXPECTED[stage]):
        report = reports[name]
        actual = report["kernels"], report["remaining"]
        native = name == "new" and stage == "fa"
        attention = {(part, kind): n for part, kind, n, _ in report["stages"]
                     if kind in ("attention", "custom_attention")}
        expected_attention = {("vision", "attention"): 27, ("gemma", "attention"): 17,
                              ("action", "custom_attention" if native else "attention"): 180}
        if actual != expected or attention != expected_attention:
            raise ValueError(f"Unexpected {name} trace for {stage}: {report}")
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("stage", choices=EXPECTED)
    args, remaining = parser.parse_known_args()
    paired_replay.main(__doc__, profile=lambda *a: profile(args.stage, *a),
                       keep_action_qkv=True, keep_action_out=True,
                       compare_latest=lambda old, new: configure(old, new, args.stage), argv=remaining)
