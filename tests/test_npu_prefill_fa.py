"""Check graph capture dispatch without an installed CANN runtime."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from flash_rt.npu.models.pi05 import attention


def tensor(shape, ptr, *, contiguous=True, dtype=torch.bfloat16):
    return SimpleNamespace(shape=shape, ndim=len(shape), device=SimpleNamespace(type="npu"),
                           dtype=dtype, is_contiguous=lambda: contiguous, data_ptr=lambda: ptr)


@pytest.fixture
def kernel(monkeypatch):
    fa = attention.PrefillFA950.__new__(attention.PrefillFA950)
    fa.vision = Mock(return_value=0)
    fa.prefix = Mock(return_value=0)
    monkeypatch.setattr(attention, "fused_infer_attention", Mock())
    monkeypatch.setattr(torch, "empty_like", lambda q: tensor(q.shape, 4))
    monkeypatch.setattr(torch, "npu", SimpleNamespace(
        current_stream=lambda device: SimpleNamespace(npu_stream=5)), raising=False)
    return fa


@pytest.mark.parametrize("length", [513, 666, 768])
def test_prefix_passes_live_length(kernel, length):
    q = tensor((length, 2048), 1)
    kv = (length, 256)
    assert kernel(q, tensor(kv, 2), tensor(kv, 3), 8, 1).shape == q.shape
    kernel.prefix.assert_called_once_with(5, 1, 2, 3, 4, length)
    kernel.vision.assert_not_called()
    attention.fused_infer_attention.assert_not_called()


def test_two_cameras_use_unpadded_scale(kernel):
    qkv = [tensor((2, 256, 1280), i) for i in (1, 2, 3)]
    kernel(*qkv, 16, 16, scale=72 ** -0.5)
    kernel.vision.assert_called_once_with(5, 1, 2, 3, 4)
    kernel.prefix.assert_not_called()
    attention.fused_infer_attention.assert_not_called()


@pytest.mark.parametrize("n,kv,heads,scale", [
    (512, 512, (8, 1), None), (769, 769, (8, 1), None),
    (50, 716, (8, 1), None), (666, 716, (8, 1), None),
    (666, 666, (4, 1), None), (666, 666, (8, 1), 0.1),
])
def test_other_attention_keeps_vendor_path(kernel, n, kv, heads, scale):
    args = (tensor((n, 2048), 1), tensor((kv, 256), 2), tensor((kv, 256), 3), *heads, scale)
    assert kernel(*args) is attention.fused_infer_attention.return_value
    attention.fused_infer_attention.assert_called_once_with(*args)
    kernel.prefix.assert_not_called()
    kernel.vision.assert_not_called()


@pytest.mark.parametrize("views,scale,contiguous,dtype", [
    (3, 72 ** -0.5, True, torch.bfloat16),
    (2, None, True, torch.bfloat16),
    (2, 80 ** -0.5, True, torch.bfloat16),
    (2, 72 ** -0.5, False, torch.bfloat16),
    (2, 72 ** -0.5, True, torch.float16),
])
def test_other_vision_layouts_keep_vendor_path(kernel, views, scale, contiguous, dtype):
    shape = (views, 256, 1280)
    args = (tensor(shape, 1), tensor(shape, 2, contiguous=contiguous, dtype=dtype),
            tensor(shape, 3), 16, 16, scale)
    kernel(*args)
    attention.fused_infer_attention.assert_called_once_with(*args)
    kernel.vision.assert_not_called()


def test_fixed_prefix_passes_device_address_and_preserves_dense_fallback(kernel):
    q, k, v = tensor((672, 2048), 1), tensor((672, 256), 2), tensor((672, 256), 3)
    length = tensor((), 6, dtype=torch.int32)
    length.numel = lambda: 1
    kernel.prefix_valid = None
    assert kernel.bind_prefix(672, length) is None
    mask = object()
    kernel(q, k, v, 8, 1, atten_mask=mask)
    attention.fused_infer_attention.assert_called_once_with(q, k, v, 8, 1, None, atten_mask=mask)
    kernel.prefix_valid = Mock(return_value=0)
    assert kernel.bind_prefix(512, length) is None
    bound = kernel.bind_prefix(672, length)
    bound(q, k, v, 8, 1)
    kernel.prefix_valid.assert_called_once_with(5, 1, 2, 3, 4, 672, 6)
    kernel.prefix.assert_not_called()
    length.dtype = torch.float32
    with pytest.raises(ValueError, match="int32"):
        bound(q, k, v, 8, 1)
