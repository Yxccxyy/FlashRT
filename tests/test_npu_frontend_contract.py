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


def test_fixed_prompt_buckets_are_captured_once_and_reused(monkeypatch):
    from flash_rt.npu.models.pi05 import pipeline as npu_pl

    pipe = Pi05TorchFrontendNpu.__new__(Pi05TorchFrontendNpu)
    pipe._state_prompt_mode = "fixed"
    pipe._fixed_runners = {}
    pipe._runners = {}
    pipe.use_int8 = False
    pipe.wb = {npu_pl._LM: torch.tensor([[0.], [1.], [2.]])}
    monkeypatch.setattr(torch, "npu", Mock(), raising=False)
    pipe._tokenize = lambda prompt, state: [int(prompt)] * (144 if state is None else state[0])

    def make_runner(capacity, *, fixed=False):
        runner = Mock(native=None, _graph=None)
        runner.capture.side_effect = lambda: setattr(runner, "_graph", object())
        return runner

    pipe._make_runner = Mock(side_effect=make_runner)
    pipe._capture_fixed_buckets()
    capacities = (144, 160, 176, 192)
    assert pipe._make_runner.call_args_list == [call(n, fixed=True) for n in capacities]
    for length, capacity in ((1, 144), (144, 144), (145, 160), (160, 160),
                             (161, 176), (176, 176), (177, 192), (192, 192), (145, 160)):
        pipe.set_prompt("1", [length])
        assert pipe.current_prompt_len == length
        assert pipe._active_runner is pipe._fixed_runners[capacity]
    with pytest.raises(ValueError, match="193.*192"):
        pipe.set_prompt("2", [193])
    assert pipe.current_prompt_len == 145
    pipe.set_prompt("1")
    assert pipe._active_runner is pipe._runners[144]
    pipe.set_prompt("2", [144])
    assert pipe._active_runner is pipe._fixed_runners[144]
    emb, = pipe._active_runner.set_language_embeddings.call_args.args
    assert torch.all(emb == 2 * npu_pl.ENC_D ** 0.5)
    assert pipe._make_runner.call_count == 5
    for runner in pipe._fixed_runners.values():
        runner.capture.assert_called_once_with()


def test_fixed_int8_calibration_recaptures_buckets_and_restores_prompt(monkeypatch):
    from flash_rt.npu.core import native_kernels
    from flash_rt.npu.models.pi05 import pipeline as npu_pl, quantization

    pipe = Pi05TorchFrontendNpu.__new__(Pi05TorchFrontendNpu)
    pipe._state_prompt_mode = "fixed"
    pipe.use_int8, pipe._int8_calibrated = True, False
    pipe._fixed_runners, pipe._runners = {}, {}
    pipe._encoder_bf16, pipe.wfast = {}, {}
    pipe.num_views, pipe.num_steps, pipe.chunk_size = 2, 1, 10
    pipe._tokenize = lambda prompt, state: [0] * 145
    pipe.wb = {npu_pl._LM: torch.zeros(1, 1)}
    pipe._make_runner = Mock(side_effect=lambda *a, **kw: Mock(native=None))
    monkeypatch.setattr(torch, "npu", Mock(), raising=False)
    for name in ("RowQuantizer", "GeluMulQuant", "RmsRowQuant"):
        monkeypatch.setattr(native_kernels, name, Mock())
    monkeypatch.setattr(quantization, "calibrate_encoder", lambda *a, **kw: ({}, {}))
    monkeypatch.setattr(quantization, "calibrate_decoder", lambda *a: (object(), {}))

    pipe.set_prompt("pick", [0.5])
    pipe._make_runner.assert_not_called()
    previous = None
    for _ in range(2):
        pipe.calibrate([{}])
        assert set(pipe._fixed_runners) == {144, 160, 176, 192}
        assert pipe._active_runner is pipe._fixed_runners[160]
        assert pipe._active_runner is not previous
        previous = pipe._active_runner
        for runner in pipe._fixed_runners.values():
            runner.capture.assert_called_once_with()
    assert pipe._make_runner.call_count == 8


@pytest.mark.parametrize("dense_encoder,dense_decoder", [(True, True), (False, False), (True, False), (False, True)])
def test_fixed_prompt_updates_padding_and_decoder_positions_in_place(dense_encoder, dense_decoder):
    from flash_rt.npu.models.pi05.captured import _CapturedRunner
    from flash_rt.npu.models.pi05.pipeline import VIS_TOKENS_PER_VIEW

    runner = _CapturedRunner.__new__(_CapturedRunner)
    runner.num_views, runner.lang_len, runner.chunk = 2, 160, 10
    plen = runner.prefix_len
    vision = runner.num_views * VIS_TOKENS_PER_VIEW
    runner.lang = torch.zeros(runner.lang_len, 1)
    runner.encoder_mask = torch.zeros(1, 1, plen, plen, dtype=torch.bool)
    runner.decoder_mask = torch.zeros(1, 1, runner.chunk, plen + runner.chunk, dtype=torch.bool)
    if not dense_encoder:
        runner.encoder_mask = None
    if not dense_decoder:
        runner.decoder_mask = None
    runner._active_lang_len = runner.lang_len
    runner.valid_prefix = torch.tensor(plen, dtype=torch.int32)
    ptr = runner.valid_prefix.data_ptr()
    positions = torch.arange(plen + runner.chunk)
    runner.cos_t, runner.sin_t = positions.clone(), -positions
    runner.prompt_rope = tuple(t[vision:].clone() for t in (runner.cos_t, runner.sin_t))
    layout = [t for t in (runner.valid_prefix, runner.cos_t, runner.sin_t,
                          runner.encoder_mask, runner.decoder_mask) if t is not None]
    for value, length in enumerate((160, 145, 145, 159, 1, 160), start=1):
        previous = runner._active_lang_len
        versions = [t._version for t in layout]
        runner.lang[length:].fill_(2)  # The device parity check also poisons padding.
        runner.set_language_embeddings(torch.full((length, 1), float(value)))
        if length == previous:
            assert [t._version for t in layout] == versions
        assert (runner.lang[:length] == value).all() and not runner.lang[length:].any()
        valid = vision + length
        assert runner.valid_prefix.data_ptr() == ptr
        assert runner.valid_prefix.item() == valid
        for mask in (runner.encoder_mask, runner.decoder_mask):
            if mask is None:
                continue
            assert not mask[..., :valid].any()
            assert mask[..., valid:plen].all()
            assert not mask[..., plen:].any()
        assert torch.equal(runner.cos_t[:plen], positions[:plen])
        assert torch.equal(runner.cos_t[plen:], positions[valid:valid + runner.chunk])
        assert torch.equal(runner.sin_t[plen:], -positions[valid:valid + runner.chunk])


def test_npu_rejects_unknown_mode_or_custom_capacity(monkeypatch):
    monkeypatch.setenv("FLASHRT_PI05_STATE_PROMPT_MODE", "invalid")
    with pytest.raises(ValueError, match="invalid"):
        Pi05TorchFrontendNpu("missing-checkpoint")
    monkeypatch.delenv("FLASHRT_PI05_STATE_PROMPT_MODE")
    with pytest.raises(ValueError, match="fixed state prompt buckets"):
        Pi05TorchFrontendNpu("missing-checkpoint", state_prompt_fixed_max_len=200)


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


@pytest.mark.parametrize("chunk", [10, 50])
def test_950dt_action_kernels_share_the_requested_horizon(monkeypatch, chunk):
    from flash_rt.npu.core import action_tail, native_kernels
    from flash_rt.npu.models.pi05 import fast

    pipe = Pi05TorchFrontendNpu.__new__(Pi05TorchFrontendNpu)
    pipe.chunk_size, pipe.wb = chunk, {}
    tail = Mock()
    monkeypatch.setattr(action_tail, "ActionTail950", tail)
    factories = {}
    for name in ("QKV", "FA", "Out", "GU", "AdaGU", "Down"):
        factories[name] = Mock()
        monkeypatch.setattr(native_kernels, f"Action{name}950", factories[name])
    for name in ("out", "gu", "down"):
        monkeypatch.setattr(fast, f"pack_action_{name}_", Mock())

    pipe._install_action_kernels()
    tail.assert_called_once_with(pipe.wb, chunk=chunk)
    for factory in factories.values():
        factory.assert_called_once_with(chunk=chunk)
    assert pipe.wb["action_tail"] is tail.return_value
    assert pipe.wb["action_qkv_kernel"] is factories["QKV"].return_value
    assert pipe.wb["action_fa_kernel"] is factories["FA"].return_value
    assert pipe.wb["action_ada_gu_kernel"] is factories["AdaGU"].return_value
    fast.pack_action_out_.assert_called_once_with(pipe.wb, factories["Out"].return_value)
    fast.pack_action_gu_.assert_called_once_with(pipe.wb, factories["GU"].return_value)
    fast.pack_action_down_.assert_called_once_with(pipe.wb, factories["Down"].return_value)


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
