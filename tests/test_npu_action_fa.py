"""Action MQA routing and the 950DT BF16 rounding contract."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from flash_rt.npu.core.native_kernels import ActionFA950
from flash_rt.npu.models.pi05 import fast


@pytest.mark.parametrize("chunk,length,expected", [
    (50, 640, False), (50, 641, True), (50, 716, True),
    (50, 768, True), (50, 769, False), (10, 716, True),
    (10, 522, False), (10, 523, True), (10, 640, True), (10, 641, True),
    (10, 778, True), (10, 779, False), (20, 716, False),
])
def test_action_fa_range(chunk, length, expected):
    assert ActionFA950.supports(chunk, length) is expected


def test_cpu_buffers_never_reach_pointer_abi():
    op = ActionFA950.__new__(ActionFA950)
    op.chunk = 50
    q = torch.empty(50, 2048, dtype=torch.bfloat16)
    k = torch.empty(716, 256, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="BF16 NPU"):
        op(q, k, k)


@pytest.mark.parametrize("total,available,padded", [
    (716, True, True), (716, False, False), (769, True, False),
])
def test_graph_owns_padding(monkeypatch, total, available, padded):
    from flash_rt.npu.models.pi05.captured import _CapturedRunner

    op = ActionFA950.__new__(ActionFA950)
    op.chunk = 50
    op.launch_padded = Mock() if available else None
    monkeypatch.setattr(fast, "DEC_L", 1)
    monkeypatch.setattr(fast, "make_rope_tables", lambda *a, **kw: (None, None))
    for name in ("zeros", "empty"):
        alloc = getattr(torch, name)
        monkeypatch.setattr(torch, name, lambda *a, device, fn=alloc, **kw: fn(*a, **kw))
    runner = _CapturedRunner({}, 2, total - 512 - 50, 50, 10, None,
                             wfast={"action_fa_kernel": op}, styles=())
    assert (runner.attention_kernel is not None) == padded
    for cache in (runner.kbufs[0], runner.vbufs[0]):
        assert cache.shape == (768 if padded else total, 256)
        assert not cache[total:].count_nonzero()


def test_padded_launch_requires_full_storage_but_passes_live_length(monkeypatch):
    op = ActionFA950.__new__(ActionFA950)
    op.chunk = 50
    op.launch_padded = Mock(return_value=0)
    bound = op.bind_padded(50, 716)
    device = SimpleNamespace(type="npu")

    def tensor(shape, ptr):
        return SimpleNamespace(shape=shape, size=lambda i: shape[i], device=device,
                               dtype=torch.bfloat16, is_contiguous=lambda: True, data_ptr=lambda: ptr)

    q = tensor((50, 2048), 1)
    k, v = tensor((768, 256), 2), tensor((768, 256), 3)
    monkeypatch.setattr(torch, "empty_like", lambda x: tensor(x.shape, 4))
    stream = SimpleNamespace(npu_stream=5)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda _: stream), raising=False)
    with pytest.raises(ValueError, match="768"):
        bound(q, tensor((716, 256), 2), v)
    bound(q, k, v)
    op.launch_padded.assert_called_once_with(5, 1, 2, 3, 4, 716)

    valid = SimpleNamespace(device=device, dtype=torch.int32, numel=lambda: 1, data_ptr=lambda: 6)
    # An older library must fall back to masked attention, never the unmasked kernel.
    op.launch_padded_valid = None
    assert op.bind_padded(50, 722, valid=valid) is None
    op.launch_padded_valid = Mock(return_value=0)
    fixed = op.bind_padded(50, 722, valid=valid)
    assert fixed.capacity == 768
    fixed(q, k, v)
    op.launch_padded_valid.assert_called_once_with(5, 1, 2, 3, 4, 722, 6)
    assert op.launch_padded.call_count == 1
    valid.dtype = torch.int64
    with pytest.raises(ValueError, match="int32"):
        fixed(q, k, v)


@pytest.mark.parametrize("total,route", [(716, "native"), (769, "fallback"), (716, "explicit")])
def test_decoder_routes_only_live_kv(monkeypatch, total, route):
    monkeypatch.setattr(fast, "DEC_L", 1)
    monkeypatch.setattr(fast, "_ada_opt", lambda x, style: (x, 1))
    for name in ("action_out", "action_gu", "action_down"):
        monkeypatch.setattr(fast, name, lambda x, *_: x)
    x = torch.zeros(50, 1)
    cache = torch.empty(800, 256)
    calls = {name: Mock(return_value=x) for name in ("native", "fallback", "explicit")}
    calls["native"].supports = ActionFA950.supports
    weights = {"action_fa_kernel": calls["native"], "action_qkv_kernel": lambda *_: x,
               f"{fast._DP}.0.qkv.packed": None}
    fast.decoder_step_fast_nocat(
        x, [cache], [cache], weights, [None], [None], None, total - 50, 50,
        cos_t=x, sin_t=x, full_attention=calls["fallback"],
        attention_kernel=calls["explicit"] if route == "explicit" else None)
    assert [name for name, call in calls.items() if call.called] == [route]
    _, k, v, *heads = calls[route].call_args.args
    assert k.shape == v.shape == (800 if route == "explicit" else total, 256)
    assert k.data_ptr() == v.data_ptr() == cache.data_ptr()
    assert heads == ([8, 1] if route == "fallback" else [])


@pytest.mark.parametrize("length,capacity", [(523, 640), (640, 640), (641, 768), (778, 896)])
def test_short_fa_dispatch(monkeypatch, length, capacity):
    import ctypes
    from flash_rt.npu.core import abi

    library = SimpleNamespace(flashrt_npu_action_fa_10=Mock(return_value=0),
                              flashrt_npu_action_fa_padded_10=Mock(return_value=0),
                              flashrt_npu_action_fa_padded_valid_10=Mock(return_value=0))
    monkeypatch.setattr(ctypes, "CDLL", lambda path: library)
    monkeypatch.setattr(abi, "verify", lambda *a, **kw: None)
    op = ActionFA950(chunk=10)
    assert op.bind_padded(50, 716) is None
    assert op.bind_padded(10, length).capacity == capacity
    device = SimpleNamespace(type="npu")

    def tensor(shape, ptr):
        return SimpleNamespace(shape=shape, size=lambda i: shape[i], device=device,
                               dtype=torch.bfloat16, is_contiguous=lambda: True, data_ptr=lambda: ptr)

    monkeypatch.setattr(torch, "empty_like", lambda x: tensor(x.shape, 4))
    stream = SimpleNamespace(npu_stream=5)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda _: stream), raising=False)
    q = tensor((10, 2048), 1)
    op(q, tensor((length, 256), 2), tensor((length, 256), 3))
    library.flashrt_npu_action_fa_10.assert_called_once_with(5, 1, 2, 3, 4, length)
    k, v = tensor((capacity, 256), 2), tensor((capacity, 256), 3)
    op.bind_padded(10, length)(q, k, v)
    library.flashrt_npu_action_fa_padded_10.assert_called_once_with(5, 1, 2, 3, 4, length)
    valid = SimpleNamespace(device=device, dtype=torch.int32, numel=lambda: 1, data_ptr=lambda: 6)
    op.bind_padded(10, length, valid)(q, k, v)
    library.flashrt_npu_action_fa_padded_valid_10.assert_called_once_with(5, 1, 2, 3, 4, length, 6)
    with pytest.raises(ValueError, match="BF16 NPU"):
        op.bind_padded(10, length)(tensor((50, 2048), 1), k, v)


def test_action_fa_writes_supplied_slice_and_rejects_unsafe_outputs(monkeypatch):
    op = ActionFA950.__new__(ActionFA950)
    op.chunk = 10
    op.launch_padded = None
    op.launch_padded_valid = Mock(return_value=0)
    device = SimpleNamespace(type="npu")
    stream = SimpleNamespace(npu_stream=5)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda _: stream), raising=False)

    def tensor(t):
        return SimpleNamespace(shape=t.shape, size=t.size, device=device, dtype=t.dtype,
                               is_contiguous=t.is_contiguous, data_ptr=t.data_ptr,
                               numel=t.numel, nbytes=t.nbytes)

    buf = torch.empty(50, 2048, dtype=torch.bfloat16)
    q = tensor(buf[:10])
    k = tensor(torch.empty(768, 256, dtype=buf.dtype))
    v = tensor(torch.empty(768, 256, dtype=buf.dtype))
    valid = tensor(torch.tensor(600, dtype=torch.int32))
    bound = op.bind_padded(10, 676, valid)
    out = tensor(buf[10:20])
    assert bound(q, k, v, out=out) is out
    op.launch_padded_valid.assert_called_once_with(
        5, q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(), 676, valid.data_ptr())

    wrong_device = tensor(buf[20:30])
    wrong_device.device = torch.device("cpu")
    for bad in (tensor(buf[:9]), tensor(buf[10:20].float()), tensor(buf[::5]), wrong_device):
        with pytest.raises(ValueError, match="output must match"):
            bound(q, k, v, out=bad)
    with pytest.raises(ValueError, match="overlap"):
        bound(q, k, v, out=tensor(buf[1:11]))
    assert op.launch_padded_valid.call_count == 1
