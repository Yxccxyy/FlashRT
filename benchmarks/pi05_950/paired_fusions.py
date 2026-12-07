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
            "vision": (IMAGE, VISION), "fa": (VISION, VISION), "prefill": (VISION, VISION), "gemma_fa": (VISION, VISION),
            "all": (BASE, VISION)}


def configure(old, new, stage):
    # Recreate the historical paths in implementation order without
    # adding per-kernel switches to the serving runtime.
    if stage in ("prefill", "gemma_fa"):
        from flash_rt.npu.models.pi05.attention import fused_infer_attention
        if (new._full_attention is fused_infer_attention or "vision.native" not in new.wb
                or new.wfast.get("action_fa_kernel") is None):
            raise ValueError("Expected native vision, prefix and action attention")
        # Isolate Gemma by retaining native SigLIP on both sides.
        def vendor_prefix(q, k, v, nh, nkv, scale=None):
            op = new._full_attention if q.ndim == 3 else fused_infer_attention
            return op(q, k, v, nh, nkv, scale)

        old._full_attention = vendor_prefix if stage == "gemma_fa" else fused_infer_attention
        return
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
    attention = [(stage, ms) for stage, kind, _, ms in counts if kind in ("attention", "custom_attention")]
    return dict(kernels=len(rows), kernel_sum_ms=elapsed(rows), norm_ms=elapsed(norm),
                action_attention_ms=round(sum(ms for stage, ms in attention if stage == "action"), 6),
                prefill_attention_ms=round(sum(ms for stage, ms in attention if stage in ("vision", "gemma")), 6),
                cann_calls=sum(n for _, kind, n, _ in counts if kind not in ("custom", "custom_attention")),
                remaining=sum(n for _, kind, n, _ in counts if kind.startswith("cann_")),
                stages=counts)


def profile(stage, out, old, new, prompt, frame):
    reports = paired_replay.profile_pair(out, old, new, prompt, frame, summarize)
    for name, expected in zip(("old", "new"), EXPECTED[stage]):
        report = reports[name]
        actual = report["kernels"], report["remaining"]
        native_action = stage in ("prefill", "gemma_fa") or (name == "new" and stage == "fa")
        prefill_kind = "custom_attention" if name == "new" and stage in ("prefill", "gemma_fa") else "attention"
        attention = {(part, kind): n for part, kind, n, _ in report["stages"]
                     if kind in ("attention", "custom_attention")}
        vision_kind = "custom_attention" if stage == "gemma_fa" else prefill_kind
        expected_attention = {("vision", vision_kind): 27, ("gemma", prefill_kind): 17,
                              ("action", "custom_attention" if native_action else "attention"): 180}
        if actual != expected or attention != expected_attention:
            raise ValueError(f"Unexpected {name} trace for {stage}: {report}")
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("stage", choices=EXPECTED)
    args, remaining = parser.parse_known_args()
    paired_replay.main(__doc__, profile=lambda *a: profile(args.stage, *a),
                       keep_action_qkv=True, keep_action_out=True, keep_prefill=args.stage in ("prefill", "gemma_fa"),
                       compare_latest=lambda old, new: configure(old, new, args.stage), argv=remaining)
