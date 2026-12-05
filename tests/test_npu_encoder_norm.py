"""CPU checks for the 950DT pre-attention normalization path."""
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from flash_rt.npu.core.native_kernels import EncoderNorm950
from flash_rt.npu.models.pi05 import fast


def test_rejects_host_input_before_launch():
    op = EncoderNorm950.__new__(EncoderNorm950)
    with pytest.raises(ValueError, match="contiguous BF16 NPU"):
        op(torch.zeros(666, 2048), torch.ones(2048))


def test_last_layer_normalizes_before_cache_write(monkeypatch):
    monkeypatch.setattr(fast, "ENC_L", 1)
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    x = torch.ones(3, 4, dtype=torch.bfloat16)
    weights = {f"{fast._EP}.0.gamma_a": 3, "encoder_norm": lambda x, gamma: x * gamma}
    cache = fast.encoder_pass_opt(x, weights, None, None, cache_only=True,
                                  project_prefix=lambda i, xn: (xn, xn, xn))
    assert torch.equal(cache[0][0], x * 3)
