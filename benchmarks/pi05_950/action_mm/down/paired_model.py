"""Compare the fixed action Down projection with CANN, preserving other kernels."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paired_replay import main


def restore_dense(weights, fast):
    weights.pop("action_down_kernel")
    for i in range(fast.DEC_L):
        p = f"{fast._DP}.{i}.mlp.down_proj"
        panels = weights.pop(p + ".packed")
        weights[p + ".weight"] = panels.transpose(1, 2).reshape(1024, 4096).contiguous()


if __name__ == "__main__":
    main(__doc__, restore_dense)
