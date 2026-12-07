"""CPU contracts for optional per-layer Gemma fusion."""
import sys
from types import SimpleNamespace

import torch

from flash_rt.npu.core.native_kernels import GemmaBlock950
from flash_rt.npu.models.pi05 import fast
from flash_rt.npu.models.pi05.captured import _CapturedRunner


def test_optional_symbol_and_prefix_limits():
    assert GemmaBlock950.try_create(SimpleNamespace()) is None
    library = SimpleNamespace(flashrt_npu_gemma_block=lambda *args: 0)
    op = GemmaBlock950.try_create(library)
    assert op.launch is library.flashrt_npu_gemma_block
    assert op.launch_valid is None
    library.flashrt_npu_gemma_block_valid = lambda *args: 0
    assert GemmaBlock950.try_create(library).launch_valid is library.flashrt_npu_gemma_block_valid
    assert [op.supports_rows(n) for n in (512, 513, 666, 768, 769)] == [
        False, True, True, True, False]


def test_full_blocks_chain_hidden_states_and_keep_final_kv_only(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    runner = _CapturedRunner.__new__(_CapturedRunner)
    runner.valid_prefix = torch.tensor(2, dtype=torch.int32)
    runner.cos_t, runner.sin_t = object(), object()
    runner.kbufs = torch.full((18, 5, 1), -1.)
    runner.vbufs = torch.full_like(runner.kbufs, -1.)
    runner.wfe = {"encoder_norm": lambda x, gamma: x + gamma}
    for i in range(18):
        p = f"{fast._EP}.{i}"
        runner.wfe[p + ".gamma_a"] = i
        runner.wfe[p + ".qkv.weight"] = i + 100
        if i < 17:
            runner.wfe[p + ".gamma_f"] = i + 200
            runner.wfe[p + ".out.native"] = SimpleNamespace(packed=i + 300)
            runner.wfe[p + ".mlp.native"] = SimpleNamespace(
                panels=i + 400, down=SimpleNamespace(packed=i + 500))

    def block(x, i, qkv, cos, sin, k, v, o, gamma_f, gu, down, *, valid):
        assert valid is runner.valid_prefix
        assert (cos, sin) == (runner.cos_t, runner.sin_t)
        assert (qkv, gamma_f, o, gu, down) == tuple(i + n * 100 for n in range(1, 6))
        assert torch.all(x == i)
        k[:3], v[:3] = i, i + 1
        return x + 1

    def project(x, qkv, cos, sin, k, v):
        assert qkv == 117 and torch.all(x == 34)
        k[:3], v[:3] = 17, 18
        return x

    project.gemma_block = block
    runner.prefix_projection = project
    cache = fast.encoder_pass_opt(
        torch.zeros(3, 1), runner.wfe, runner.cos_t, runner.sin_t, cache_only=True,
        project_prefix=runner._project_prefix, full_block=runner._gemma_block)
    assert len(cache) == 18
    for i, (k, v) in enumerate(cache):
        assert k.shape == v.shape == (3, 1)
        assert torch.all(k == i) and torch.all(v == i + 1)
        assert k.data_ptr() == runner.kbufs[i].data_ptr()
        assert v.data_ptr() == runner.vbufs[i].data_ptr()
    assert torch.all(runner.kbufs[:, 3:] == -1) and torch.all(runner.vbufs[:, 3:] == -1)
