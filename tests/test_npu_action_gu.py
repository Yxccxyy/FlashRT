"""CPU contracts for the 10- and 50-row action expert Gate/Up fusion."""
import sys
from types import SimpleNamespace

import pytest
import torch

from flash_rt.npu.core.native_kernels import ActionAdaGU950, ActionGU950
from flash_rt.npu.models.pi05 import fast


@pytest.mark.parametrize("rows", [10, 50])
def test_paired_action_weights_replace_dense_projections(monkeypatch, rows):
    monkeypatch.setattr(fast, "DEC_L", 1)
    prefix = f"{fast._DP}.0"
    gate, up = torch.randn(2, 4096, 1024, dtype=torch.bfloat16)
    weights = {prefix + ".mlp.gate_proj.weight": gate, prefix + ".mlp.up_proj.weight": up}
    for part in "qkv":
        weights[f"{prefix}.self_attn.{part}_proj.weight"] = torch.ones(1, 1)
    x = torch.empty(rows, 1024)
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


def test_joint_rejects_wrong_rows_before_launch():
    kernel = ActionAdaGU950.__new__(ActionAdaGU950)
    with pytest.raises(ValueError, match="50,1024"):
        kernel(torch.empty(49, 1024), None, None, None, None, None)


@pytest.mark.parametrize("joint", [False, True])
def test_decoder_preserves_residual_and_uses_the_correct_gate(monkeypatch, joint):
    monkeypatch.setattr(fast, "DEC_L", 1)
    monkeypatch.setattr(fast, "linear", lambda x, w: x)
    p = f"{fast._DP}.0"
    calls = []

    def ada(x, branch, gate, gamma, shift):
        calls.append(gamma)
        updated = x if branch is None else x + branch * gate
        return updated, updated

    def combined(x, branch, gate, gamma, shift, packed):
        assert (gamma, shift, packed) == ("mlp", 1, "panels")
        calls.append("joint")
        updated = x + branch * gate
        return 2 * updated, updated

    weights = {
        p + ".qkv.weight": None, p + ".self_attn.o_proj.weight": None,
        p + ".gu.packed": "panels", p + ".mlp.down_proj.weight": None,
        "action_gu_kernel": lambda x, packed: 2 * x,
    }
    if joint:
        weights["action_ada_gu_kernel"] = combined
    result = fast.decoder_step_fast_nocat(
        torch.tensor(1.), [None], [None], weights, [("attention", 0, 2)], [("mlp", 1, 5)],
        ("top", 0), prefix_len=0, chunk=50, rope_kernel=lambda *args: None,
        attention_kernel=lambda *args: 3, ada_kernel=ada)
    assert calls == ["attention", "joint" if joint else "mlp", "top"]
    # Updated residual is 1 + 3 * 2. Down receives twice that value.
    assert result == 7 + 14 * 5


@pytest.mark.parametrize("cls", [ActionGU950, ActionAdaGU950])
def test_action_gu_static_entry(monkeypatch, cls):
    from flash_rt.npu.core import native_kernels
    from unittest.mock import Mock

    name = "flashrt_npu_action_ada_gu" if cls is ActionAdaGU950 else "flashrt_npu_action_gu"
    lib = Mock()
    monkeypatch.setattr(native_kernels._NativeLibrary, "__init__", lambda self: setattr(self, "library", lib))
    assert cls(10).launch is getattr(lib, name + "_10")
    assert cls().launch is getattr(lib, name)
    with pytest.raises(ValueError, match="10 or 50"):
        cls(11)
    with pytest.raises(ValueError, match="10,1024"):
        if cls is ActionAdaGU950:
            cls(10)(torch.empty(50, 1024), None, None, None, None, None)
        else:
            cls(10)(torch.empty(50, 1024), None)
