"""CPU contracts for the 50-row action expert Gate/Up fusion."""
import sys
from types import SimpleNamespace

import pytest
import torch

from flash_rt.npu.core.native_kernels import ActionGU950
from flash_rt.npu.models.pi05 import fast


def test_paired_action_weights_replace_dense_projections(monkeypatch):
    monkeypatch.setattr(fast, "DEC_L", 1)
    prefix = f"{fast._DP}.0"
    gate, up = torch.randn(2, 4096, 1024, dtype=torch.bfloat16)
    weights = {prefix + ".mlp.gate_proj.weight": gate, prefix + ".mlp.up_proj.weight": up}
    for part in "qkv":
        weights[f"{prefix}.self_attn.{part}_proj.weight"] = torch.ones(1, 1)
    x = torch.empty(50, 1024)
    expected = object()

    def kernel(hidden, panels):
        assert hidden is x
        assert panels.shape == (32, 2, 64, 128, 16) and panels.is_contiguous()
        for part, dense in enumerate((gate, up)):
            restored = panels[:, part].transpose(1, 2).reshape_as(dense)
            assert torch.equal(restored, dense)
        return expected

    fast.pack_action_gu_(weights, kernel)
    overlay = fast.make_fast_weights(weights)
    assert prefix + ".mlp.gate_proj.weight" not in weights
    assert prefix + ".mlp.up_proj.weight" not in weights
    assert prefix + ".gu.weight" not in overlay
    assert fast.action_gu(x, overlay, prefix) is expected


@pytest.mark.parametrize("rows", [10, 50])
def test_generic_action_gu_keeps_cann_activation(monkeypatch, rows):
    x, w = torch.randn(rows, 8), torch.randn(12, 8)
    expected = object()

    def geglu(gu, *, dim, approximate, activate_left):
        assert torch.equal(gu, torch.nn.functional.linear(x, w))
        assert dim == -1 and approximate == 1 and activate_left
        return expected, None

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_geglu=geglu))
    assert fast.action_gu(x, {"p.gu.weight": w}, "p") is expected


def test_reject_wrong_input_before_launch():
    kernel = ActionGU950.__new__(ActionGU950)
    with pytest.raises(ValueError, match="50,1024"):
        kernel(torch.empty(49, 1024, dtype=torch.bfloat16), None)
