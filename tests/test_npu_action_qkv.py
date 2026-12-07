"""CPU contracts for action QKV panel packing, dispatch and KV bounds."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from flash_rt.npu.core.native_kernels import _NativeLibrary, ActionQKV950, _check_decoder_cache
from flash_rt.npu.models.pi05 import fast


@pytest.mark.parametrize("half", [48, 64])
def test_action_qkv_pairs_rotary_channels_and_pads_each_head(monkeypatch, half):
    monkeypatch.setattr(fast, "DEC_L", 1)
    prefix = f"{fast._DP}.0"
    dense = torch.randn(2560, 1024, dtype=torch.bfloat16)
    weights = {"action_qkv_kernel": SimpleNamespace(HALF=half), "action_gu_kernel": object()}
    for name, part in zip("qkv", dense.split([2048, 256, 256])):
        weights[f"{prefix}.self_attn.{name}_proj.weight"] = part

    overlay = fast.make_fast_weights(weights)
    assert prefix + ".qkv.weight" not in overlay
    assert torch.equal(fast.dense_action_qkv(overlay, prefix), dense)
    packed = overlay[prefix + ".qkv.packed"]
    groups = (128 + half - 1) // half
    assert packed.shape == (10 * groups, 64, 2 * half, 16) and packed.is_contiguous()
    heads = dense.view(10, 2, 128, 1024)
    for i, panel in enumerate(packed):
        head, group = divmod(i, groups)
        start = group * half
        width = min(half, 128 - start)
        cols = panel.transpose(0, 1).reshape(2, half, 1024)
        assert torch.equal(cols[:, :width], heads[head, :, start:start + width])
        assert torch.count_nonzero(cols[:, width:]) == 0


@pytest.mark.parametrize("chunk", [10, 50])
def test_action_qkv_rejects_wrong_rows_before_launch(chunk):
    kernel = ActionQKV950.__new__(ActionQKV950)
    kernel.chunk = chunk
    with pytest.raises(ValueError, match=f"{chunk},1024"):
        kernel(torch.empty(49, 1024), None, None, None, None, None, 0)


def test_rotary_and_kv_buffers_must_cover_prefix_and_all_actions():
    table = torch.empty(67, 256)
    cache = table.bfloat16()
    _check_decoder_cache(table, table, cache, cache, 17, 50, table.device)
    with pytest.raises(ValueError, match="rotary table or KV buffer"):
        _check_decoder_cache(table, table, cache[:-1], cache, 17, 50, table.device)


def test_action_qkv_writes_suffix_before_attention(monkeypatch):
    monkeypatch.setattr(fast, "DEC_L", 1)
    monkeypatch.setattr(fast, "linear", lambda x, w: x)
    p = f"{fast._DP}.0"
    k, v = torch.zeros(52), torch.zeros(52)

    def project(x, packed, cos, sin, keys, values, prefix):
        assert (packed, cos, sin, prefix) == ("panels", "cos", "sin", 2)
        keys[prefix:] = 3
        values[prefix:] = 4
        return x + 1

    def attention(query, keys, values):
        assert query == 2
        assert not keys[:2].any() and not values[:2].any()
        assert (keys[2:] == 3).all() and (values[2:] == 4).all()
        return query

    def ada(x, branch, gate, gamma, shift):
        updated = x if branch is None else x + branch * gate
        return updated, updated

    weights = {
        "action_qkv_kernel": project, p + ".qkv.packed": "panels",
        p + ".self_attn.o_proj.weight": None, p + ".mlp.down_proj.weight": None,
        "action_gu_kernel": lambda x, packed: x, p + ".gu.packed": None,
    }
    result = fast.decoder_step_fast_nocat(
        torch.tensor(1.), [k], [v], weights, [(0, 0, 1)], [(0, 0, 1)], (0, 0),
        prefix_len=2, chunk=50, cos_t="cos", sin_t="sin", ada_kernel=ada,
        rope_kernel=lambda *args: pytest.fail("duplicate RoPE"), attention_kernel=attention)
    assert result == 6


def test_qkv_dispatch_uses_matching_row_specialization(monkeypatch):
    library = Mock()
    monkeypatch.setattr(_NativeLibrary, "__init__", lambda self: setattr(self, "library", library))
    assert ActionQKV950().launch is library.flashrt_npu_action_qkv
    assert ActionQKV950(chunk=10).launch is library.flashrt_npu_action_qkv_10
    with pytest.raises(ValueError, match="10 or 50"):
        ActionQKV950(chunk=11)
