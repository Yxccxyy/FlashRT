"""CPU contracts for Gemma Down and residual fusion on 950DT."""
import sys
from types import SimpleNamespace

import pytest
import torch

from flash_rt.npu.core.native_kernels import EncoderDown950
from flash_rt.npu.models.pi05 import fast


def test_down_packs_output_columns_and_k_groups():
    n = EncoderDown950.N
    dense = torch.randn(2048, 16384, dtype=torch.bfloat16)
    packed = fast.encoder_down_weight(dense, n)
    assert packed.is_contiguous() and packed.shape == (2048 // n, 1024, n, 16)
    assert torch.equal(packed.transpose(1, 2).reshape_as(dense), dense)


@pytest.mark.parametrize("n", [0, 8, 96])
def test_invalid_down_column_tile(n):
    with pytest.raises(ValueError, match="column tiles"):
        fast.encoder_down_weight(torch.empty(2048, 16384, dtype=torch.bfloat16, device="meta"), n)


def test_invalid_down_input_rejected_before_launch():
    kernel = EncoderDown950.__new__(EncoderDown950)
    with pytest.raises(ValueError, match="rows,16384"):
        kernel(torch.empty(0, 16384, dtype=torch.bfloat16), None, None)


def test_fused_down_updates_next_layer_once_and_skips_last_mlp(monkeypatch):
    monkeypatch.setattr(fast, "ENC_L", 2)
    monkeypatch.setattr(fast, "encoder_gu_weight", lambda g, u: (g, u))
    monkeypatch.setattr(fast, "encoder_down_weight", lambda w, n: (w, n))
    monkeypatch.setattr(fast, "linear", lambda x, w: x)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(
        npu_rms_norm=lambda x, gamma, eps: (x, None),
        npu_add_rms_norm=lambda x, o, gamma, eps: (x, None, x.float() + o.float())))
    first, last = (f"{fast._EP}.{i}" for i in range(2))
    weights = {f"{first}.mlp.{name}_proj.weight": name for name in ("gate", "up", "down")}
    weights.update({first + ".gamma_a": 1, first + ".gamma_f": 1, last + ".gamma_a": 1,
                    first + ".self_attn.o_proj.weight": 1, last + ".mlp.down_proj.weight": "dead"})

    def down(hidden, packed, residual):
        assert packed == ("down", 128)
        assert residual.dtype == torch.bfloat16
        return residual + hidden

    down.N = 128
    down.supports_rows = lambda rows: True
    fast.pack_encoder_mlp_(weights, lambda x, panels: x * 3, down)
    assert first + ".mlp.down_proj.weight" not in weights
    assert weights[last + ".mlp.down_proj.weight"] == "dead"
    assert last + ".mlp.native" not in weights

    x = torch.ones(3, 4, dtype=torch.bfloat16)
    cache = fast.encoder_pass_opt(
        x, weights, None, None, cache_only=True,
        full_attention=lambda q, *args: q * 2,
        project_prefix=lambda i, hidden: (hidden, hidden, hidden))
    assert torch.equal(cache[1][0], x * 6)


@pytest.mark.parametrize("rows, supported", [(512, False), (513, True), (1024, True), (1025, False)])
def test_encoder_down_dispatch_range(rows, supported):
    assert EncoderDown950.supports_rows(rows) is supported


def test_fallback_reconstructs_dense_weight_once(monkeypatch):
    kernel = EncoderDown950.__new__(EncoderDown950)
    weight = torch.randn(2048, 16384, dtype=torch.bfloat16)
    projection = fast.EncoderDownProjection(kernel, weight)
    assert projection.dense is None
    seen = []

    def linear(x, w):
        seen.append(w)
        return torch.ones(x.shape[0], 1)

    monkeypatch.setattr(fast, "linear", linear)
    for rows in (512, 1025):
        assert torch.all(projection(torch.empty(rows, 1), torch.ones(rows, 1)) == 2)
    assert seen[0] is seen[1] and torch.equal(seen[0], weight)
