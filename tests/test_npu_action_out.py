"""CPU contracts for the fixed Pi0.5 action attention output projection."""
from unittest.mock import Mock

import pytest
import torch

from flash_rt.npu.core.native_kernels import _NativeLibrary, ActionOut950
from flash_rt.npu.models.pi05 import fast


def test_action_out_replaces_dense_weight_and_dispatches_packed(monkeypatch):
    monkeypatch.setattr(fast, "DEC_L", 1)
    prefix = f"{fast._DP}.0"
    key = prefix + ".self_attn.o_proj.weight"
    dense = torch.randn(1024, 2048, dtype=torch.bfloat16)
    x = torch.empty(50, 2048, dtype=torch.bfloat16)
    expected = object()

    def kernel(actual, panels):
        assert actual is x
        assert panels.shape == (1024 // kernel.N, 128, kernel.N, 16)
        assert panels.is_contiguous()
        assert torch.equal(panels.transpose(1, 2).reshape_as(dense), dense)
        return expected

    kernel.N = ActionOut950.N
    weights = {key: dense}
    fast.pack_action_out_(weights, kernel)
    assert key not in weights
    assert fast.action_out(x, dict(weights), prefix) is expected


def test_action_out_rejects_invalid_weights_before_replacing(monkeypatch):
    monkeypatch.setattr(fast, "DEC_L", 1)
    key = f"{fast._DP}.0.self_attn.o_proj.weight"
    weights = {key: torch.empty(2048, 1024, dtype=torch.bfloat16)}
    with pytest.raises(ValueError, match="1024,2048"):
        fast.pack_action_out_(weights, ActionOut950.__new__(ActionOut950))
    assert list(weights) == [key]


@pytest.mark.parametrize("rows", [10, 50])
def test_generic_action_out_keeps_dense_linear(rows):
    x, w = torch.randn(rows, 8), torch.randn(4, 8)
    assert torch.equal(fast.action_out(x, {"p.self_attn.o_proj.weight": w}, "p"),
                       torch.nn.functional.linear(x, w))


@pytest.mark.parametrize("chunk", [10, 50])
def test_fixed_action_out_rejects_wrong_rows_before_launch(chunk):
    kernel = ActionOut950.__new__(ActionOut950)
    kernel.chunk = chunk
    with pytest.raises(ValueError, match=f"{chunk},2048"):
        kernel(torch.empty(49, 2048, dtype=torch.bfloat16), None)


def test_out_dispatch_uses_matching_row_specialization(monkeypatch):
    library = Mock()
    monkeypatch.setattr(_NativeLibrary, "__init__", lambda self: setattr(self, "library", library))
    assert ActionOut950().launch is library.flashrt_npu_action_out
    assert ActionOut950(chunk=10).launch is library.flashrt_npu_action_out_10
    with pytest.raises(ValueError, match="10 or 50"):
        ActionOut950(chunk=11)
