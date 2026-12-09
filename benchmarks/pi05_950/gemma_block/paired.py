"""Compare separate and single-block Gemma graphs with identical weights and inputs."""
import copy
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cann_inventory import inventory
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "action_mm"))
import paired_replay


def configure(old, new):
    if getattr(new._prefix_projection, "gemma_block", None) is None:
        raise RuntimeError("Build with FLASHRT_NPU_GEMMA_MEGA=1 before running this comparison")
    old._prefix_projection = copy.copy(new._prefix_projection)
    old._prefix_projection.gemma_block = None


def summarize(root, mega):
    path, = root.rglob("kernel_details.csv")
    with path.open() as stream:
        rows = sorted(csv.DictReader(stream), key=lambda r: float(r["Start Time(us)"]))
    stages = list(inventory(root))
    gemma = [(n, ms) for stage, _, n, ms in stages if stage == "gemma"]
    blocks = [r for r in rows if "gemma_block_950" in r["Name"]]
    calls = sum(n for n, _ in gemma)
    if (calls, len(blocks)) != ((19, 17) if mega else (104, 0)):
        raise ValueError(f"Unexpected Gemma dispatch: {stages}")
    first = next(i for i, r in enumerate(rows) if
                 ("gemma_block_950" if mega else "encoder_rms_950") in r["Name"])
    names = ("gemma_block_950",) if mega else (
        "encoder_rms_950", "encoder_cv_950", "prefix_fa_950",
        "encoder_out_950", "encoder_gu_950", "encoder_down_950")
    layers = []
    for i in range(17):
        start = first + i * len(names)
        group = rows[start:start + len(names)]
        if any(name not in r["Name"] for name, r in zip(names, group, strict=True)):
            raise ValueError(f"Unexpected kernel sequence in Gemma layer {i}")
        layers.append(round(sum(float(r["Duration(us)"]) for r in group), 3))
    return dict(full_layer_us=layers, kernels=len(rows), gemma_calls=calls, blocks=len(blocks),
                gemma_ms=round(sum(ms for _, ms in gemma), 6),
                block_ms=round(sum(float(r["Duration(us)"]) for r in blocks) / 1000, 6),
                stages=stages)


def profile(out, *args):
    return paired_replay.profile_pair(out, *args, summarize)


if __name__ == "__main__":
    paired_replay.main(__doc__, profile=profile, keep_action_qkv=True, keep_action_out=True,
                       keep_prefill=True, compare_latest=configure, horizon=None)
