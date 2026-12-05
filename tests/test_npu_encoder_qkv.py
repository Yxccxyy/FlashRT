"""CPU contracts for packed Pi0.5 encoder projections and direct prefix writes."""
import torch
import torch.nn.functional as F

from flash_rt.npu.models.pi05 import fast
from flash_rt.npu.models.pi05.captured import _CapturedRunner


def test_project_prefix_writes_only_selected_layer_and_returns_cache_views():
    # Bypass device allocation. Keep real head widths but use a small input.
    runner = _CapturedRunner.__new__(_CapturedRunner)
    xn = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    weight = torch.arange(2560 * 4, dtype=torch.float32).reshape(2560, 4) % 13
    runner.wfe = {f"{fast._EP}.0.qkv.weight": torch.zeros_like(weight),
                  f"{fast._EP}.1.qkv.weight": weight}
    runner.cos_t, runner.sin_t = torch.ones(5, 256), torch.zeros(5, 256)
    runner.kbufs = [torch.full((5, 256), -1.) for _ in range(2)]
    runner.vbufs = [torch.full((5, 256), -2.) for _ in range(2)]
    q, k, v = (F.linear(xn, w) for w in weight.split((2048, 256, 256)))
    rotated = q + 1

    def fake_projection(x, panels, cos, sin, keys, values):
        assert x is xn and panels is weight
        assert cos is runner.cos_t and sin is runner.sin_t
        assert keys is runner.kbufs[1] and values is runner.vbufs[1]
        keys[:len(xn)].copy_(k + 2)
        values[:len(xn)].copy_(v)
        return rotated

    runner.prefix_projection = fake_projection
    query, keys, values = runner._project_prefix(1, xn)
    assert query is rotated
    torch.testing.assert_close(keys, k + 2)
    torch.testing.assert_close(values, v)
    for output, buffers, sentinel in ((keys, runner.kbufs, -1.), (values, runner.vbufs, -2.)):
        assert output.data_ptr() == buffers[1].data_ptr()
        assert torch.all(buffers[0] == sentinel)
        assert torch.all(buffers[1][len(xn):] == sentinel)


def test_cv_weight_layout_and_storage(monkeypatch):
    monkeypatch.setattr(fast, "ENC_L", 1)
    prefix = f"{fast._EP}.0"
    packed = torch.arange(2560 * 2048, dtype=torch.int32).view(2560, 2048)
    weights = {f"{prefix}.self_attn.{part}_proj.weight": tensor
               for part, tensor in zip("qkv", packed.split((2048, 256, 256)))}
    fast.pack_encoder_qkv_(weights)
    assert list(weights) == [f"{prefix}.qkv.weight"]
    panels = weights[f"{prefix}.qkv.weight"]
    assert panels.shape == (10, 128, 256, 16)
    assert panels.is_contiguous()
    assert torch.equal(panels.transpose(1, 2).reshape_as(packed), packed)


def test_cv_rejects_invalid_launch_before_loading_library():
    import pytest
    from flash_rt.npu.core.native_kernels import EncoderCV950
    for tile, blocks in ((0, 30), (48, 30), (112, 0), (112, 33)):
        with pytest.raises(ValueError, match="tile_m"):
            EncoderCV950(tile, blocks)


def test_fused_mlp_preserves_down_and_residual_rounding(monkeypatch):
    import sys
    from types import SimpleNamespace

    torch.manual_seed(7)
    x, other = torch.randn(2, 3, 4).bfloat16()
    gamma = torch.ones(4)
    residual = x.float() + other.float()
    xn = residual.bfloat16()
    gate, up = torch.randn(2, 8, 4).bfloat16()
    down = torch.randn(4, 8).bfloat16()

    def add_norm(a, b, scale, eps):
        assert a is x and b is other and scale is gamma and eps == fast.EPS
        return xn, None, residual

    def fused(hidden, panels):
        assert hidden is xn and panels[0] is gate and panels[1] is up
        return F.gelu(F.linear(hidden, gate), approximate="tanh") * F.linear(hidden, up)

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_add_rms_norm=add_norm))
    monkeypatch.setattr(fast, "encoder_gu_weight", lambda g, u: (g, u))
    mlp = fast.EncoderMLP950(fused, {"p.gate_proj.weight": gate, "p.up_proj.weight": up,
                                    "p.down_proj.weight": down}, "p")
    actual, saved = mlp(x, other, gamma)
    assert torch.equal(actual, F.linear(fused(xn, (gate, up)), down))
    assert saved.dtype == torch.bfloat16 and torch.equal(saved, residual.bfloat16())
