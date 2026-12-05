"""CPU checks for the fixed two-camera SigLIP layout and layer routing."""
import pytest
import torch

from flash_rt.npu.models.pi05 import vision_950 as v


@pytest.mark.parametrize("tile", [v.QKV_TILE, v.RESIDUAL_TILE, v.FC1_TILE, v.PROJECT_TILE])
def test_panel_order_and_bias_round_trip(tile):
    w = torch.randn(2 * tile, 48).bfloat16()
    b = torch.randn(2 * tile)
    packed, bias = v.pack(w, b, tile)
    assert packed.shape == (2, 3, tile, 16)
    assert packed.is_contiguous()
    assert torch.equal(packed[1, 2], w[tile:, 32:])
    dense, restored = v.unpack((packed, bias))
    assert torch.equal(w, dense)
    assert torch.equal(b, restored)


def test_reject_invalid_shapes_before_raw_pointer_launch():
    kernel = v.Vision950.__new__(v.Vision950)
    x = torch.empty(512, 1152, dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        kernel.norm(x[:, :-1], ())
    with pytest.raises(ValueError):
        kernel.fc1(x, (x, x))
    with pytest.raises(ValueError):
        kernel.residual(x, (), x, ())
    with pytest.raises(ValueError):
        v.pack(x, torch.ones(512), 144)


def test_two_view_attention_and_next_norm_routing():
    events = []

    class Kernel:
        def norm(self, x, norm):
            events.append(("norm", norm))
            return 1

        def qkv(self, x, pair):
            events.append(("qkv", x, pair))
            return ("q", "k", "v")

        def residual(self, x, pair, skip, params):
            events.append(("residual", pair, params))
            return skip, params

        def fc1(self, x, pair):
            events.append(("fc1", x, pair))
            return 0

        def project(self, x, pair, lang):
            return x, pair, lang

    def attention(q, k, value, nh, nkv, scale):
        assert (q, k, value, nh, nkv) == ("q", "k", "v", 16, 16)
        assert scale == 72 ** -0.5
        return torch.empty((2, 256, 1280), device="meta")

    tower = v.VisionTower.__new__(v.VisionTower)
    tower.kernel = Kernel()
    tower.initial = "first"
    tower.layers = [("qkv", "o", "ln2", "fc1", "fc2", nxt) for nxt in ("next", "post")]
    tower.projector = "projector"
    patches = torch.empty((2, 256, 1152), device="meta")
    assert tower(patches, attention, "text") == ("post", "projector", "text")
    assert events == [
        ("norm", "first"), ("qkv", 1, "qkv"), ("residual", "o", "ln2"),
        ("fc1", "ln2", "fc1"), ("residual", "fc2", "next"),
        ("qkv", "next", "qkv"), ("residual", "o", "ln2"),
        ("fc1", "ln2", "fc1"), ("residual", "fc2", "post"),
    ]
