"""Count remaining CANN calls in a single Pi0.5 950DT fused graph trace."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import sys


CUSTOM = (
    "gemma_block_950", "image_pack_950", "image_embed_950", "vision_norm_950", "vision_qkv_950",
    "vision_residual_950", "vision_fc1_950", "vision_project_950", "encoder_rms_950",
    "encoder_cv_950", "encoder_gu_950", "encoder_down_950", "encoder_out_950",
    "gated_ada_950", "decoder_rope_950", "action_qkv_950", "action_ada_gu_950",
    "action_input_950", "action_update_950", "action_gu_950", "action_out_950", "down_split",
)
CUSTOM_ATTENTION = {"vision": "vision_fa_950", "gemma": "prefix_fa_950", "action": "action_fa_950"}


def inventory(root):
    path, = root.rglob("kernel_details.csv")
    with path.open() as f:
        rows = sorted(csv.DictReader(f), key=lambda r: float(r["Start Time(us)"]))
    groups = defaultdict(list)
    stage = "image"
    for r in rows:
        name = r["Name"]
        shape = r["Input Shapes"].strip('"')
        if stage == "image" and (name == "AddLayerNorm" or "vision_norm_950" in name):
            stage = "vision"
        if stage == "vision" and (name == "RmsNorm" or "encoder_rms_950" in name or "gemma_block_950" in name):
            stage = "gemma"
        if stage == "gemma" and (shape.startswith(("10,32;1024,32", "50,32;1024,32")) or "action_input_950" in name):
            stage = "action"
        if "FusedInferAttentionScore" in name:
            kind = "attention"
        elif stage in CUSTOM_ATTENTION and CUSTOM_ATTENTION[stage] in name:
            kind = "custom_attention"
        elif any(k in name for k in CUSTOM):
            kind = "custom"
        elif name.startswith("aclnn") or name in ("AddLayerNorm", "RmsNorm"):
            kind = "cann_mm" if "MatMul" in name else "cann_other"
        else:
            raise ValueError(f"Classify new kernel {name} before reporting coverage")
        groups[stage, kind].append(float(r["Duration(us)"]))
    if stage != "action":
        raise ValueError("Missing stage boundary in Pi0.5 trace")
    for (stage, kind), times in groups.items():
        yield stage, kind, len(times), round(sum(times) / 1000, 6)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("stage", "kind", "calls", "ms"))
    writer.writerows(inventory(parser.parse_args().trace))
