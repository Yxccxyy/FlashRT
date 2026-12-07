"""Compare the original 10-row action path and native kernels with shared weights."""
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "action_mm")]

from cann_inventory import inventory
import paired_replay
from flash_rt.npu.frontends.torch.pi05 import Pi05TorchFrontendNpu
from flash_rt.npu.models.pi05 import fast


def profile(out, *inputs):
    def summarize(root, native):
        stages = list(inventory(root))
        if native and any(kind not in ("custom", "custom_attention") for _, kind, _, _ in stages):
            raise AssertionError(stages)
        return dict(kernels=sum(n for _, _, n, _ in stages), stages=stages)
    return paired_replay.profile_pair(out, *inputs, summarize)


def main():
    # Save the original dense weights before packing. Both graphs retain the
    # same vision, prefix, rotary and gated normalization implementations.
    dense = {}
    install = Pi05TorchFrontendNpu._install_action_kernels

    def remember(pipe):
        dense.update(pipe.wb)
        install(pipe)

    def configure(old, new):
        if new.chunk_size != 10 or "action_tail" not in new.wb:
            raise ValueError("Expected the native ten-action path")
        old.wb = dense
        old.wfast = fast.make_fast_weights(dense)

    with patch.object(Pi05TorchFrontendNpu, "_install_action_kernels", remember):
        paired_replay.main(__doc__, profile=profile, compare_latest=configure,
                           keep_action_qkv=True, keep_action_out=True, keep_prefill=True,
                           horizon=10)


if __name__ == "__main__":
    main()
