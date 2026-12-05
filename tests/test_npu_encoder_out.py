"""CPU contracts for Gemma O projection, residual and RMSNorm on 950DT."""
import sys
from types import SimpleNamespace

import pytest
import torch

from flash_rt.npu.core.native_kernels import EncoderOut950
from flash_rt.npu.models.pi05 import fast


@pytest.mark.parametrize("rows, expected", [(512, False), (513, True), (1024, True), (1025, False)])
def test_output_projection_dispatch_limits(rows, expected):
    assert EncoderOut950.supports_rows(rows) is expected


def test_output_rejects_invalid_input_before_launch():
    kernel = EncoderOut950.__new__(EncoderOut950)
    with pytest.raises(ValueError, match="rows,2048"):
        kernel(torch.empty(1, 2048), None, None, None)


def test_pack_and_restore_attention_output(monkeypatch):
    monkeypatch.setattr(fast, "ENC_L", 2)
    first, last = (f"{fast._EP}.{i}" for i in range(2))
    weight = torch.randn(2048, 2048, dtype=torch.bfloat16)
    weights = {first + ".self_attn.o_proj.weight": weight,
               last + ".self_attn.o_proj.weight": "unused"}
    fast.pack_encoder_out_(weights, EncoderOut950.__new__(EncoderOut950))
    assert first + ".self_attn.o_proj.weight" not in weights
    assert weights[last + ".self_attn.o_proj.weight"] == "unused"
    assert last + ".out.native" not in weights
    projection = weights[first + ".out.native"]
    n = EncoderOut950.N
    assert projection.packed.shape == (2048 // n, 128, n, 16)
    assert projection.packed.is_contiguous() and projection.dense is None

    seen = []

    def linear(attention, dense):
        seen.append(dense)
        return attention * 2

    def add_norm(residual, projected, gamma, eps):
        assert gamma == 5 and eps == fast.EPS
        return gamma * projected, None, residual.float() + projected.float()

    monkeypatch.setattr(fast, "linear", linear)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_add_rms_norm=add_norm))
    for rows in (512, 1025):
        x = torch.ones(rows, 1, dtype=torch.bfloat16)
        norm, updated = projection(x, x, 5)
        assert torch.all(norm == 10)
        assert updated.dtype == torch.bfloat16 and torch.all(updated == 3)
    assert seen[0] is seen[1] and torch.equal(seen[0], weight)


def test_joint_output_feeds_normalized_mlp_and_updated_residual(monkeypatch):
    monkeypatch.setattr(fast, "ENC_L", 2)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(
        npu_rms_norm=lambda x, gamma, eps: (x, None)))
    first, last = (f"{fast._EP}.{i}" for i in range(2))

    def project(attention, residual, gamma):
        assert torch.all(attention == 2) and torch.all(residual == 1) and gamma == 3
        return attention * gamma, residual + attention

    def mlp(norm, updated):
        assert torch.all(norm == 6) and torch.all(updated == 3)
        return None, updated + norm

    weights = {first + ".gamma_a": 1, last + ".gamma_a": 1, first + ".gamma_f": 3,
               first + ".out.native": project, first + ".mlp.native": SimpleNamespace(forward_normalized=mlp)}
    x = torch.ones(3, 4, dtype=torch.bfloat16)
    cache = fast.encoder_pass_opt(
        x, weights, None, None, cache_only=True,
        full_attention=lambda q, *args: q * 2,
        project_prefix=lambda i, hidden: (hidden, hidden, hidden))
    assert torch.equal(cache[1][0], x * 9)
