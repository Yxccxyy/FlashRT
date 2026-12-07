"""CPU contracts for the 10- and 50-row Pi0.5 action projection."""
import pytest
import torch

from flash_rt.npu.core.native_kernels import ActionDown950
from flash_rt.npu.models.pi05 import fast


@pytest.mark.parametrize("rows", [10, 50])
def test_down_replaces_dense_weights_before_overlays(monkeypatch, rows):
    monkeypatch.setattr(fast, "DEC_L", 1)
    prefix = f"{fast._DP}.0"
    name = prefix + ".mlp.down_proj.weight"
    weight = torch.randn(1024, 4096, dtype=torch.bfloat16)
    weights = {name: weight}
    hidden = torch.empty(rows, 4096, dtype=torch.bfloat16)
    expected = object()

    def kernel(x, packed):
        assert x is hidden
        assert packed.shape == (4, 256, 256, 16) and packed.is_contiguous()
        assert torch.equal(packed.transpose(1, 2).reshape_as(weight), weight)
        return expected

    fast.pack_action_down_(weights, kernel)
    assert name not in weights
    assert fast.action_down(hidden, dict(weights), prefix) is expected


@pytest.mark.parametrize("rows", [10, 50])
def test_generic_down_keeps_dense_linear(rows):
    x, w = torch.randn(rows, 8), torch.randn(4, 8)
    assert torch.equal(fast.action_down(x, {"p.mlp.down_proj.weight": w}, "p"),
                       torch.nn.functional.linear(x, w))


def test_fixed_kernel_rejects_wrong_rows_before_launch():
    kernel = ActionDown950.__new__(ActionDown950)
    with pytest.raises(ValueError, match="50,4096"):
        kernel(torch.empty(49, 4096, dtype=torch.bfloat16), None)


def test_action_down_static_entry(monkeypatch):
    from flash_rt.npu.core import native_kernels
    from unittest.mock import Mock

    lib = Mock()
    monkeypatch.setattr(native_kernels._NativeLibrary, "__init__", lambda self: setattr(self, "library", lib))
    assert ActionDown950(10).launch is lib.flashrt_npu_action_down_10
    assert ActionDown950().launch is lib.flashrt_npu_action_down
    with pytest.raises(ValueError, match="10 or 50"):
        ActionDown950(11)
    with pytest.raises(ValueError, match="10,4096"):
        ActionDown950(10)(torch.empty(50, 4096), None)
