"""Compare 16 and 32 query rows per Cube in the full action graph."""
from pathlib import Path
import sys

from measure import Candidate

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "action_mm"))
import paired_replay


def configure(old, new):
    op = Candidate("16x128")
    op.supports = old.wfast["action_fa_kernel"].supports
    old.wfast["action_fa_kernel"] = op


if __name__ == "__main__":
    paired_replay.main(__doc__, keep_action_qkv=True, keep_action_out=True, compare_latest=configure)
