"""CPU checks of the image kernel's gather and packed FP32 layout."""
import torch

from flash_rt.npu.core.image_950 import _indices, _pack


def test_patch_indices_are_chw_within_each_patch():
    strip = torch.arange(14 * 352).reshape(14, 352)
    expected = strip[:, :336].reshape(14, 8, 14, 3).permute(1, 3, 0, 2).reshape(8, 588)
    offsets = torch.tensor(_indices())
    assert torch.all(offsets % 4 == 0)
    gathered = strip.flatten()[offsets // 4].reshape(8, 640)
    assert torch.equal(gathered[:, :588], expected)
    assert torch.all(gathered[:, 588:] == 0)


def test_patch_weight_padding_and_bias_repetition():
    weight = torch.randn(1152, 3, 14, 14)
    bias = torch.randn(1152)
    packed, repeated = _pack(weight, bias)
    assert packed.shape == (8, 80, 144, 8) and packed.is_contiguous()
    restored = packed.transpose(1, 2).reshape(1152, 640)
    assert torch.equal(restored[:, :588], weight.flatten(1))
    assert torch.all(restored[:, 588:] == 0)
    for copy in repeated.reshape(8, 4, 144).unbind(1):
        assert torch.equal(copy.flatten(), bias)


def test_vision_accepts_projected_or_unprojected_patches(monkeypatch):
    import sys
    from types import SimpleNamespace
    from flash_rt.npu.models.pi05 import fast

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(
        npu_add_layer_norm=lambda x, *args: (x,)))
    monkeypatch.setattr(fast, "VIS_L", 0)
    monkeypatch.setattr(fast, "ENC_D", 1152)
    monkeypatch.setattr(fast, "linear", lambda x, *args: x)
    images = torch.zeros(1, 3, 224, 224, dtype=torch.bfloat16)
    projected = torch.ones(1, 256, 1152, dtype=torch.bfloat16)
    zeros = torch.zeros_like(projected[0])
    weights = {fast._VP + ".post_layernorm." + name: zeros[0] for name in ("weight", "bias")}
    weights.update({fast._MP + ".weight": None, fast._MP + ".bias": None})
    actual = fast.vision_tower_opt(images, weights, zeros, projected)
    assert torch.equal(actual, projected[0])

    prefix = fast._VP + ".embeddings."
    weights.update({
        prefix + "patch_embedding.weight": torch.zeros(1152, 3, 14, 14),
        prefix + "patch_embedding.bias": torch.full((1152,), 2.0),
        prefix + "position_embedding.weight": projected[0],
    })
    for patches in (None, torch.zeros(1, 256, 588)):
        actual = fast.vision_tower_opt(images, weights, zeros, patches)
        assert torch.equal(actual, projected[0] * 3)
