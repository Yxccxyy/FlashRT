"""CPU-only tests for the experiment. No NPU runtime or checkpoint required."""
import pytest
import torch

from candidate import EncoderGU950
from flash_rt.npu.models.pi05.fast import encoder_gu_weight


def test_panels_match_cube_offsets():
    # Make both projections distinguishable, including the last K panel.
    torch.set_num_threads(2)
    torch.manual_seed(17)
    gate, up = torch.randn(2, 16384, 2048, dtype=torch.bfloat16)
    packed = encoder_gu_weight(gate, up)
    assert packed.shape == (64, 2, 128, 256, 16)
    assert packed.is_contiguous()
    raw = packed.flatten()
    for part, source in enumerate((gate, up)):
        for col in (0, 1, 31, 63):
            for k in range(0, 2048, 256):
                offset = ((2 * col + part) * 2048 + k) * 256
                block = raw[offset:offset + 256 * 256].view(16, 256, 16)
                expected = source[col * 256:(col + 1) * 256, k:k + 256]
                assert torch.equal(block.transpose(0, 1).reshape(256, 256), expected)


def test_bad_layout_rejected():
    with pytest.raises(ValueError, match="BF16"):
        encoder_gu_weight(torch.empty(1), torch.empty(1))


@pytest.mark.parametrize("config", [(64, 32, 1, 0), (112, 0, 1, 0), (112, 33, 0, 1),
                                    (128, 32, 2, 1), (96, 32, 1, -1)])
def test_invalid_schedule_rejected_before_loading_library(config):
    with pytest.raises(ValueError, match="tiling"):
        EncoderGU950(*config)


def test_packing_only_replaces_live_mlp_weights(monkeypatch):
    from flash_rt.npu.models.pi05 import fast

    monkeypatch.setattr(fast, "ENC_L", 2)
    monkeypatch.setattr(fast, "encoder_gu_weight", lambda gate, up: (gate, up))
    p, last = (f"{fast._EP}.{i}.mlp" for i in range(2))
    weights = {f"{prefix}.{part}_proj.weight": object()
               for prefix in (p, last) for part in ("gate", "up", "down")}
    original = dict(weights)
    kernel = object()
    fast.pack_encoder_mlp_(weights, kernel)
    mlp = weights.pop(p + ".native")
    assert mlp.kernel is kernel
    assert mlp.down is original[p + ".down_proj.weight"]
    assert mlp.panels == (original.pop(p + ".gate_proj.weight"), original.pop(p + ".up_proj.weight"))
    assert weights == original
