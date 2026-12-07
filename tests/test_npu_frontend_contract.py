"""Check NPU frontend contracts without a device or checkpoint."""
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
import torch

from flash_rt.npu.frontends.torch.pi05 import Pi05TorchFrontendNpu


def test_sentencepiece_reuses_processor_but_encodes_each_observation(monkeypatch):
    from flash_rt.core.utils.pi05_prompt import format_pi05_prompt
    from flash_rt.utils import paligemma_tokenizer

    monkeypatch.setitem(sys.modules, "openpi.models.tokenizer", None)
    sp = Mock()
    sp.bos_id.return_value = 2
    sp.Encode.side_effect = [[3], [4], [5]]
    load = Mock(return_value=sp)
    monkeypatch.setattr(paligemma_tokenizer, "load_paligemma_sentencepiece", load)
    pipe = Pi05TorchFrontendNpu.__new__(Pi05TorchFrontendNpu)

    assert pipe._tokenize("pick", [0.0]) == [3]
    assert pipe._tokenize("pick", [0.5]) == [4]
    assert pipe._tokenize("place", None) == [2, 5, 108]
    load.assert_called_once_with()
    assert sp.Encode.call_args_list == [
        call(format_pi05_prompt("pick", [0.0]), add_bos=True),
        call(format_pi05_prompt("pick", [0.5]), add_bos=True),
        call("place"),
    ]


def test_sentencepiece_retries_failed_load_and_isolates_instances(monkeypatch):
    from flash_rt.utils import paligemma_tokenizer

    monkeypatch.setitem(sys.modules, "openpi.models.tokenizer", None)
    first, second = Mock(), Mock()
    first.Encode.return_value = [11]
    second.Encode.return_value = [22]
    load = Mock(side_effect=[FileNotFoundError("missing model"), first, second])
    monkeypatch.setattr(paligemma_tokenizer, "load_paligemma_sentencepiece", load)
    a = Pi05TorchFrontendNpu.__new__(Pi05TorchFrontendNpu)
    b = Pi05TorchFrontendNpu.__new__(Pi05TorchFrontendNpu)

    with pytest.raises(FileNotFoundError, match="missing model"):
        a._tokenize("pick", [0.0])
    assert a._tokenize("pick", [0.0]) == [11]
    assert b._tokenize("pick", [0.0]) == [22]
    assert a._tokenize("place", [0.0]) == [11]
    assert load.call_count == 3


def test_openpi_reuses_each_prompt_length_and_preserves_mask(monkeypatch):
    created = []

    class Tokenizer:
        def __init__(self, max_len):
            created.append(max_len)
            self.max_len = max_len

        def tokenize(self, prompt, state):
            value = 0 if state is None else state[0]
            return [self.max_len, len(prompt), value, 99], np.array([1, 1, 1, 0])

    monkeypatch.setitem(sys.modules, "openpi.models.tokenizer",
                        SimpleNamespace(PaligemmaTokenizer=Tokenizer))
    pipe = Pi05TorchFrontendNpu.__new__(Pi05TorchFrontendNpu)
    assert pipe._tokenize("pick", None) == [48, 4, 0]
    assert pipe._tokenize("pick", [1]) == [200, 4, 1]
    assert pipe._tokenize("place", None) == [48, 5, 0]
    assert pipe._tokenize("place", [2]) == [200, 5, 2]
    assert sorted(created) == [48, 200]


def test_openpi_initialization_failure_selects_fallback_once(monkeypatch):
    from flash_rt.utils import paligemma_tokenizer

    create = Mock(side_effect=OSError("unavailable"))
    monkeypatch.setitem(sys.modules, "openpi.models.tokenizer",
                        SimpleNamespace(PaligemmaTokenizer=create))
    sp = Mock()
    sp.Encode.side_effect = [[1], [2]]
    monkeypatch.setattr(paligemma_tokenizer, "load_paligemma_sentencepiece", lambda: sp)
    pipe = Pi05TorchFrontendNpu.__new__(Pi05TorchFrontendNpu)
    assert pipe._tokenize("pick", [0.0]) == [1]
    assert pipe._tokenize("place", [0.5]) == [2]
    create.assert_called_once_with(max_len=200)


def test_openpi_encoding_failure_falls_back_for_one_input(monkeypatch):
    from flash_rt.utils import paligemma_tokenizer

    tokenizer = Mock()
    tokenizer.tokenize.side_effect = [ValueError("bad input"), ([7], np.array([1]))]
    monkeypatch.setitem(sys.modules, "openpi.models.tokenizer",
                        SimpleNamespace(PaligemmaTokenizer=Mock(return_value=tokenizer)))
    sp = Mock()
    sp.Encode.return_value = [6]
    monkeypatch.setattr(paligemma_tokenizer, "load_paligemma_sentencepiece", lambda: sp)
    pipe = Pi05TorchFrontendNpu.__new__(Pi05TorchFrontendNpu)
    assert pipe._tokenize("pick", [0.0]) == [6]
    assert pipe._tokenize("place", [0.5]) == [7]
    sp.Encode.assert_called_once()


def test_fixed_prompt_mode_is_not_silently_ignored():
    with pytest.raises(NotImplementedError, match="fixed padded prompts"):
        Pi05TorchFrontendNpu("missing-checkpoint", state_prompt_mode="fixed")


def test_950dt_bf16_loads_checkpoint_without_910b_kernels(monkeypatch, tmp_path):
    from flash_rt.npu.core import device
    from flash_rt.npu.core import native_kernels

    monkeypatch.setattr(device, "ensure_npu", lambda: None)
    monkeypatch.setattr(device, "device_name", lambda _: "Ascend950DT_9582")
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_device=lambda: 0),
                        raising=False)
    monkeypatch.setattr(native_kernels, "DecoderRope",
                        lambda: pytest.fail("950DT attempted to load the 910B4 dispatch library"))
    monkeypatch.delenv("FLASHRT_NPU_FUSED_OPS", raising=False)
    monkeypatch.setenv("FLASHRT_NPU_LIBRARY_950", str(tmp_path / "missing.so"))

    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        Pi05TorchFrontendNpu(tmp_path)
    with pytest.raises(NotImplementedError, match="supports BF16 only"):
        Pi05TorchFrontendNpu(tmp_path, use_int8=True)

    monkeypatch.setenv("FLASHRT_NPU_FUSED_OPS", "0")
    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        Pi05TorchFrontendNpu(tmp_path)
    monkeypatch.setenv("FLASHRT_NPU_FUSED_OPS", "1")
    with pytest.raises(ImportError, match=r"missing.so.*build_950.sh"):
        Pi05TorchFrontendNpu(tmp_path)
    monkeypatch.setenv("FLASHRT_NPU_FUSED_OPS", "invalid")
    with pytest.raises(ValueError, match="FLASHRT_NPU_FUSED_OPS"):
        Pi05TorchFrontendNpu(tmp_path)


def test_950dt_fused_ops_selects_all_kernels(monkeypatch, tmp_path):
    from flash_rt.npu.core import device, native_kernels
    from flash_rt.npu.models.pi05 import attention

    monkeypatch.setattr(device, "ensure_npu", lambda: None)
    monkeypatch.setattr(device, "device_name", lambda _: "Ascend950DT_9582")
    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_device=lambda: 0), raising=False)
    monkeypatch.setenv("FLASHRT_NPU_FUSED_OPS", "1")
    prefill = Mock()
    monkeypatch.setattr(attention, "PrefillFA950", prefill)
    kernels = [Mock() for _ in range(4)]
    for name, factory in zip(("EncoderCV950", "EncoderGU950", "DecoderRope950", "GatedAdaRms950"), kernels):
        monkeypatch.setattr(native_kernels, name, factory)
    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        Pi05TorchFrontendNpu(tmp_path)
    prefill.assert_called_once_with()
    for factory in kernels:
        factory.assert_called_once_with()


def test_compiled_architecture_must_match_current_device(monkeypatch):
    """The check moved out of this frontend and into the loader that every
    shared object goes through, so it now covers all four rather than one."""
    from flash_rt.npu.core import abi

    class _Symbol:
        def __init__(self, value):
            self._value = value
            self.restype = None
            self.argtypes = None

        def __call__(self):
            return self._value

    library = SimpleNamespace(
        flashrt_npu_abi_version=_Symbol(abi.ABI_VERSION),
        flashrt_npu_soc_version=_Symbol(abi.SOC_VERSION.encode()))
    monkeypatch.setattr(abi, "_running_soc", lambda: "Ascend310P3")
    with pytest.raises(RuntimeError, match="targets Ascend910B4.*Ascend310P3"):
        abi.verify(library, "dispatch")
