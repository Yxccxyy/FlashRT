"""Pi0.5 Ascend NPU frontend (torch_npu / CANN).

Mirrors the AMD frontend's public contract
(``flash_rt.amd.frontends.torch.pi05.Pi05TorchFrontendAmd``) but drives
the captured NPU pipeline in ``flash_rt/npu/models/pi05/captured.py``
and replaces CUDA/HIP-graph capture with ``torch.npu.graph`` capture.

Execution model (BF16 or real-data calibrated static encoder INT8):

- the checkpoint's BF16 weights live on the NPU;
- ``set_prompt`` tokenizes the prompt (openpi layout, SentencePiece
  fallback), computes its language embeddings into a static NPU buffer,
  and selects a per-length ``_CapturedRunner`` that captures the whole
  fixed frame (vision + encoder + num_steps denoise) into one NPU graph;
- ``infer`` only refills the static image/noise buffers, replays the
  graph and reads the actions back (unnormalised to robot space).

Ascend950DT uses BF16 with CANN attention. Set FLASHRT_NPU_FUSED_OPS=1
before loading the model to enable the full 950DT fusion path. The default
uses the Torch/CANN implementation without the custom library.
The fp32 CPU weights are kept as
``self.wref`` so an eager fp32 CPU pass
is available for cosine gating (``reference_actions``).

In fixed mode the four state-prompt graphs are captured during setup.
Text-only prompts use exact-length graphs.
"""

from __future__ import annotations

import json
import logging
import os
import pathlib
from contextlib import nullcontext
from functools import cached_property
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from flash_rt.core.utils.actions import unnormalize_actions, LIBERO_ACTION_DIM
from flash_rt.core.utils.norm_stats import load_norm_stats, pi05_candidates
from flash_rt.npu.models.pi05 import pipeline as npu_pl
from flash_rt.npu.models.pi05 import fast as npu_fast
from flash_rt.npu.models.pi05.captured import _CapturedRunner

logger = logging.getLogger(__name__)

_FIXED_PROMPT_BUCKETS = (144, 160, 176, 192)


def _fused_ops_enabled() -> bool:
    name = "FLASHRT_NPU_FUSED_OPS"
    value = os.environ.get(name, "0")
    if value not in ("0", "1"):
        raise ValueError(f"{name} must be 0 or 1")
    return value == "1"


class Pi05TorchFrontendNpu:
    """Pi0.5 on Huawei Ascend via torch_npu + NPU graph capture."""

    def __init__(self, checkpoint_dir, num_views=2, chunk_size=10,
                 max_prompt_len=48, num_steps=10, vision_pool_factor=1,
                 vision_num_layers=None, cache_frames=1, use_fp8=False,
                 hardware=None, fp8_layout=None, state_prompt_mode="exact",
                 state_prompt_fixed_max_len=None, use_int8=False, **kwargs):
        self._state_prompt_mode = os.environ.get("FLASHRT_PI05_STATE_PROMPT_MODE", state_prompt_mode)
        if self._state_prompt_mode not in ("exact", "fixed"):
            raise ValueError(f"state_prompt_mode must be 'exact' or 'fixed', got {self._state_prompt_mode!r}")
        if state_prompt_fixed_max_len is not None:
            raise ValueError(f"NPU uses fixed state prompt buckets {_FIXED_PROMPT_BUCKETS}")
        if vision_num_layers not in (None, npu_pl.VIS_L):
            raise NotImplementedError("NPU inference requires the complete vision tower")
        if int(chunk_size) <= 0 or int(num_steps) <= 0:
            raise ValueError("chunk_size and num_steps must be positive")
        from flash_rt.npu.core import abi, device
        device.ensure_npu()
        soc = device.device_name(torch.npu.current_device())
        self._is_950dt = soc.split("_", 1)[0] == abi.SOC_950DT
        if self._is_950dt and use_int8:
            raise NotImplementedError("Pi0.5 on Ascend950DT currently supports BF16 only")
        ckpt = pathlib.Path(checkpoint_dir)
        self.checkpoint_dir = ckpt
        if num_views not in (2, 3):
            raise ValueError("num_views must be 2 or 3")
        self.num_views = num_views
        self.chunk_size = int(chunk_size)
        self.num_steps = int(num_steps)
        self.use_int8 = bool(use_int8)
        self._int8_calibrated = False
        self.decoder_int8 = None
        if use_fp8:
            logger.warning("NPU backend has no FP8 tier; ignoring use_fp8=True")
        if vision_pool_factor != 1:
            raise NotImplementedError("vision_pool_factor != 1 not ported")
        if cache_frames != 1:
            raise NotImplementedError("temporal K/V caching not ported yet")

        self._prefix_projection = None
        self._fused_ops = self._is_950dt and _fused_ops_enabled()
        if self._is_950dt:
            from flash_rt.npu.models.pi05.attention import PrefillFA950, fused_infer_attention
            self._encoder_rope = self._euler_kernel = self._image_patches = None
            if self._fused_ops:
                from flash_rt.npu.core.native_kernels import (
                    DecoderRope950, EncoderCV950, EncoderDown950, EncoderGU950, EncoderNorm950, EncoderOut950, GatedAdaRms950,
                )
                self._prefix_projection = EncoderCV950()
                encoder_gu = EncoderGU950()
                self._decoder_rope = DecoderRope950()
                self._ada_kernel = GatedAdaRms950()
            else:
                self._decoder_rope = None
                self._ada_kernel = npu_fast.gated_ada_torch
            self._full_attention = PrefillFA950() if self._fused_ops else fused_infer_attention
        else:
            from flash_rt.npu.core.native_kernels import (
                DecoderRope, EncoderRope, EulerUpdate, GatedAdaRms, ImagePatches,
            )
            self._decoder_rope = DecoderRope()
            self._ada_kernel = GatedAdaRms()
            self._encoder_rope = EncoderRope()
            self._euler_kernel = EulerUpdate()
            self._image_patches = ImagePatches()
            self._full_attention = npu_fast.attention_flash

        # weights: fp32 CPU reference kept for gating; BF16/NPU for serving
        self.wref = npu_pl.load_weights_fp32(ckpt / "model.safetensors")
        self.wb = npu_fast.make_vision_padded_weights(
            {k: self._to_serving(k, v) for k, v in self.wref.items()})
        if self._fused_ops and num_views == 2:
            from flash_rt.npu.models.pi05.vision_950 import Vision950, VisionTower

            self.wb["vision.native"] = VisionTower(self.wb, Vision950())
        else:
            self.wb = npu_fast.make_vision_mlp_nz_weights(self.wb)
            self.wb = npu_fast.make_vision_attn_nz_weights(self.wb)

        # per-step time conditioning (computed once, fp32/npu)
        self.conds = []
        for s in range(self.num_steps):
            te = npu_pl.time_embedding(1.0 - s / self.num_steps,
                                       npu_pl.DEC_D).to("npu")
            c = F.silu(F.linear(te, self.wb["time_mlp_in.weight"],
                                self.wb["time_mlp_in.bias"]))
            c = F.silu(F.linear(c, self.wb["time_mlp_out.weight"],
                                self.wb["time_mlp_out.bias"]))
            self.conds.append(c)

        # Rebind individual projections before any shallow weight overlays
        # retain the original allocations. CPU reference weights stay separate.
        if self._fused_ops:
            from flash_rt.npu.core.image_950 import Image950

            self._image_patches = Image950(self.wb, npu_fast._VP)
            self.wb["encoder_norm"] = EncoderNorm950()
            npu_fast.pack_encoder_qkv_(self.wb)
            npu_fast.pack_encoder_mlp_(self.wb, encoder_gu, EncoderDown950())
            npu_fast.pack_encoder_out_(self.wb, EncoderOut950())
            if self.chunk_size in (10, 50):
                self._install_action_kernels()
        self.wfast = npu_fast.make_fast_weights(self.wb)
        self.styles = npu_fast.make_styles_opt(self.wb, self.conds)
        self.wfe = npu_fast.make_encoder_opt_weights(self.wb)
        self._encoder_bf16 = dict(self.wfe)

        # observation normalisation stats (openpi assets or lerobot meta)
        self.norm_stats = load_norm_stats(
            pi05_candidates(ckpt), checkpoint_dir=ckpt, strict=True)
        self._mean_std_actions = False
        if self._is_950dt and (ckpt / "policy_postprocessor.json").is_file():
            processor = json.loads((ckpt / "policy_postprocessor.json").read_text())
            for step in processor["steps"]:
                if step.get("registry_name") != "unnormalizer_processor":
                    continue
                mode = step["config"]["norm_map"]["ACTION"]
                if mode not in ("MEAN_STD", "QUANTILES"):
                    raise ValueError(f"Unsupported Pi0.5 action normalization: {mode}")
                self._mean_std_actions = mode == "MEAN_STD"
                break

        # prompt-length → captured runner cache
        self._runners = {}
        self._fixed_runners = {}
        self._active_runner = None
        self.current_prompt_len = 0
        self._lat = []
        self._current_prompt_text = None
        self._current_state = None
        self._native_io = True
        if self._state_prompt_mode == "fixed" and not self.use_int8:
            self._capture_fixed_buckets()

    # ── weight conversion ──────────────────────────────────────────────
    @staticmethod
    def _to_serving(key: str, t: torch.Tensor) -> torch.Tensor:
        """Keep serving GEMMs BF16; retain explicit FP32 setup operations."""
        if key == "action_in_proj.weight":
            return t.to(torch.bfloat16).to(torch.float32).to("npu")
        if ".vision_model." in key and ("layer_norm" in key or "post_layernorm" in key):
            # Native vision normalization always consumes BF16 parameters.
            return t.to(torch.bfloat16).to("npu")
        if ".vision_model.encoder.layers." in key and key.endswith(".bias"):
            # Preserve BF16 bias values; native biased GEMM consumes FP32 bias.
            return t.to(torch.bfloat16).to(torch.float32).to("npu")
        if (".dense." in key or "layer_norm" in key or key.endswith(".bias")
                or "patch_embedding" in key):
            return t.to(torch.float32).to("npu")
        return t.to(torch.bfloat16).to("npu")

    def _install_action_kernels(self):
        """Pack once for the requested action horizon before creating overlays."""
        from flash_rt.npu.core.native_kernels import (
            ActionAdaGU950, ActionDown950, ActionFA950, ActionGU950, ActionOut950, ActionQKV950,
        )
        from flash_rt.npu.core.action_tail import ActionTail950

        chunk = self.chunk_size
        self.wb["action_tail"] = ActionTail950(self.wb, chunk=chunk)
        self.wb["action_qkv_kernel"] = ActionQKV950(chunk=chunk)
        self.wb["action_fa_kernel"] = ActionFA950(chunk=chunk)
        npu_fast.pack_action_out_(self.wb, ActionOut950(chunk=chunk))
        npu_fast.pack_action_gu_(self.wb, ActionGU950(chunk=chunk))
        self.wb["action_ada_gu_kernel"] = ActionAdaGU950(chunk=chunk)
        npu_fast.pack_action_down_(self.wb, ActionDown950(chunk=chunk))

    # ── prompt handling ────────────────────────────────────────────────
    def set_prompt(self, prompt_text: str, state: Optional[np.ndarray] = None):
        """Tokenise the (state-conditional) prompt and build the captured graph."""
        tokens = self._tokenize(prompt_text, state)
        self._activate_prompt(tokens, state)
        self._current_tokens = tokens
        self.current_prompt_len = len(tokens)
        self._current_prompt_text = prompt_text
        self._current_state = None if state is None else np.asarray(state).copy()

    # Keep a frontend reference to each tokenizer. Equal-length prompts
    # can encode different robot states and still require fresh token IDs.
    @cached_property
    def _sentencepiece(self):
        from flash_rt.utils.paligemma_tokenizer import load_paligemma_sentencepiece
        return load_paligemma_sentencepiece()

    @staticmethod
    def _make_openpi_tokenizer(max_len):
        try:
            from openpi.models.tokenizer import PaligemmaTokenizer
            return PaligemmaTokenizer(max_len=max_len)
        except Exception:
            logger.debug("OpenPI tokenizer unavailable, using SentencePiece", exc_info=True)
            return None

    @cached_property
    def _prompt_tokenizer(self):
        return self._make_openpi_tokenizer(max_len=48)

    @cached_property
    def _state_tokenizer(self):
        return self._make_openpi_tokenizer(max_len=200)

    def _tokenize(self, prompt_text: str, state) -> list:
        tokenizer = self._prompt_tokenizer if state is None else self._state_tokenizer
        if tokenizer is not None:
            try:
                t, m = tokenizer.tokenize(prompt_text, state=state)
                return [int(x) for x in t[: int(m.sum())]]
            except Exception:
                logger.debug("OpenPI encoding failed, using SentencePiece", exc_info=True)

        sp = self._sentencepiece
        if state is None:
            # 108 is PaliGemma's '\n' prompt-end separator (openpi layout)
            return [sp.bos_id()] + sp.Encode(prompt_text) + [108]
        from flash_rt.core.utils.pi05_prompt import format_pi05_prompt
        return sp.Encode(format_pi05_prompt(prompt_text, state), add_bos=True)

    def _make_runner(self, capacity, *, fixed=False):
        return _CapturedRunner(
            self.wb, self.num_views, capacity, self.chunk_size, self.num_steps,
            self.conds, wfast=self.wfast, styles=self.styles, wfe=self.wfe,
            norm_stats=self.norm_stats if self._native_io else None,
            prefix_projection=self._prefix_projection,
            decoder_rope=self._decoder_rope, ada_kernel=self._ada_kernel,
            encoder_rope=self._encoder_rope, euler_kernel=self._euler_kernel,
            cache_only=True, defer_residual=True, paged_attention=not self._is_950dt,
            full_attention=self._full_attention, mean_std_actions=self._mean_std_actions,
            clip_quantile_actions=not self._is_950dt, image_patches=self._image_patches,
            decoder_int8=self.decoder_int8, fixed_prompt=fixed)

    def _capture_fixed_buckets(self):
        for capacity in _FIXED_PROMPT_BUCKETS:
            runner = self._make_runner(capacity, fixed=True)
            runner.capture()
            self._fixed_runners[capacity] = runner

    def _activate_prompt(self, tokens, state):
        length = len(tokens)
        fixed = self._state_prompt_mode == "fixed" and state is not None
        if fixed:
            capacity = next((n for n in _FIXED_PROMPT_BUCKETS if n >= length), None)
            if capacity is None:
                raise ValueError(f"state prompt has {length} tokens, exceeding NPU fixed "
                                 f"capacity {_FIXED_PROMPT_BUCKETS[-1]}")
            if self.use_int8 and not self._int8_calibrated:
                # Calibration can take its prompt from set_prompt before weights are frozen.
                self._active_runner = None
                return
            runner = self._fixed_runners[capacity]
        else:
            runner = self._runners.get(length)
            if runner is None:
                runner = self._make_runner(length)

        emb = self._language_embeddings(tokens)
        with runner.native.lock if runner.native is not None else nullcontext():
            runner.set_language_embeddings(emb)
            if runner._graph is not None:
                # Finish the upload before replay on the graph's dedicated stream.
                torch.npu.current_stream().synchronize()
            else:
                runner.capture()
                self._runners[length] = runner
        self._active_runner = runner

    def _language_embeddings(self, tokens):
        ids = torch.tensor(tokens, dtype=torch.long, device=self.wb[npu_pl._LM].device)
        return F.embedding(ids, self.wb[npu_pl._LM]) * float(npu_pl.ENC_D ** 0.5)

    # ── observation contract ───────────────────────────────────────────
    def _stack_observation(self, observation: dict) -> torch.Tensor:
        keys = ("image", "wrist_image", "wrist_image_right")
        if "images" in observation:
            imgs = list(observation["images"])
        else:
            imgs = [observation[k] for k in keys[: self.num_views]]
        if len(imgs) != self.num_views:
            raise ValueError(
                f"observation must carry {self.num_views} views; got {len(imgs)}")
        out = []
        for img in imgs:
            a = np.asarray(img)
            if a.dtype != np.uint8 or a.shape != (224, 224, 3):
                raise ValueError(
                    "each view must be a uint8 (224,224,3) array")
            f = a.astype(np.float32) / 127.5 - 1.0          # [-1,1]
            out.append(torch.from_numpy(f).permute(2, 0, 1))  # CHW
        return torch.stack(out).to("npu")                    # (nv,3,224,224)

    # ── serving API (mirrors the AMD frontend) ─────────────────────────
    def calibrate(self, observations=None, *, percentile=99.9,
                  max_samples=None, verbose=False):
        """Freeze encoder and decoder INT8 scales from real observations.

        This is the repo's unified calibration signature, so the INT8 tier is
        reachable through ``VLAModel.calibrate`` rather than only by holding
        the frontend directly.

        Samples contain camera arrays and may supply ``prompt``, normalized
        ``state`` and ``noise``. Missing prompts use the current prompt;
        missing diffusion noise uses a reproducible model noise draw.
        Call only while this frontend is idle, before serving requests.

        One observation will produce scales and they will be bad ones: the
        frozen tier reads its range from what it is shown, so show it the
        distribution the robot will actually run.
        """
        if not self.use_int8:
            return None
        if observations is None:
            raise ValueError("INT8 calibration requires real observations")
        observations = list(observations)
        if max_samples is not None:
            observations = observations[:int(max_samples)]
        if verbose:
            logger.info("NPU INT8 calibration over %d observations at "
                        "percentile %.4g", len(observations), percentile)
        import hashlib
        from flash_rt.npu.models.pi05.quantization import (calibrate_decoder,
                                                          calibrate_encoder)
        from flash_rt.npu.core.native_kernels import RowQuantizer, GeluMulQuant, RmsRowQuant
        quantizer = RowQuantizer()
        fingerprints = []
        rng = np.random.default_rng(0)

        def make_runner(sample, weights, overlay=None):
            prompt = sample.get("prompt", self._current_prompt_text)
            if prompt is None:
                raise ValueError("set a prompt or include prompt in every sample")
            tokens = self._tokenize(str(prompt), sample.get("state", self._current_state))
            images = self._stack_observation(sample)
            noise = np.asarray(sample.get("noise", rng.standard_normal(
                (self.chunk_size, npu_pl.ACTION_DIM))), dtype=np.float32)
            if noise.shape != (self.chunk_size, npu_pl.ACTION_DIM) or not np.isfinite(noise).all():
                raise ValueError("invalid calibration diffusion noise")
            digest = hashlib.sha256()
            digest.update(images.cpu().numpy().tobytes())
            digest.update(np.asarray(tokens, dtype=np.int64).tobytes())
            digest.update(noise.tobytes())
            fingerprints.append(digest.hexdigest())
            runner = _CapturedRunner(self.wb, self.num_views, len(tokens),
                self.chunk_size, self.num_steps, self.conds,
                wfast=self.wfast if overlay is None else overlay,
                styles=self.styles, wfe=weights, decoder_rope=self._decoder_rope,
                ada_kernel=self._ada_kernel, encoder_rope=self._encoder_rope)
            ids = torch.tensor(tokens, device="npu", dtype=torch.long)
            runner.lang.copy_(F.embedding(ids, self.wb[npu_pl._LM]) * npu_pl.ENC_D ** 0.5)
            runner.fill(images, torch.tensor(noise, device="npu"))
            return runner

        bound, report = calibrate_encoder(self._encoder_bf16, observations,
            make_runner, self.num_views * npu_pl.VIS_TOKENS_PER_VIEW,
            percentile, quantizer, GeluMulQuant(), RmsRowQuant(), attention_output_quant=True)
        report["sample_sha256"] = fingerprints
        # The decoder is calibrated against the bound encoder, so its per-step
        # activation maxima are the ones the served frame will actually see.
        island, decoder_report = calibrate_decoder(
            self.wfast, observations,
            lambda sample, overlay: make_runner(sample, bound, overlay),
            npu_pl.DEC_L, self.num_steps, self.chunk_size, percentile)
        self.wfe = bound
        self.decoder_int8 = island
        report["decoder"] = decoder_report
        self._calibration_report = report
        self._active_runner = None
        self._runners.clear()
        self._fixed_runners.clear()
        self._int8_calibrated = False
        if self._state_prompt_mode == "fixed":
            self._capture_fixed_buckets()
        self._int8_calibrated = True
        if self._current_prompt_text is not None:
            self._activate_prompt(self._current_tokens, self._current_state)
        return report

    def calibrate_with_real_data(self, *args, **kwargs):
        return self.calibrate(*args, **kwargs)

    def warm_state_prompt_buckets(self, prompt_text, states, sample_observation):
        lens = []
        for s in states:
            self.set_prompt(prompt_text, state=s)
            lens.append(self.current_prompt_len)
        return lens

    def infer(self, observation: dict, noise: Optional[np.ndarray] = None,
              debug: bool = False):
        if self.use_int8 and not self._int8_calibrated:
            raise RuntimeError(
                "the INT8 tier serves only from frozen scales: call "
                "VLAModel.calibrate(observations) — or this frontend's "
                "calibrate_with_real_data(observations) — with several real "
                "observations before the first infer()")
        runner = self._active_runner
        if runner is None or runner._graph is None:
            raise RuntimeError("call set_prompt(...) before infer()")
        if runner.native is not None:
            return self._infer_native(runner, observation, noise)
        imgs = self._stack_observation(observation)
        noise_t = None
        if noise is not None:
            noise_t = torch.tensor(np.asarray(noise, dtype=np.float32),
                                   device="npu")
        t0 = torch.npu.Event(enable_timing=True)
        t1 = torch.npu.Event(enable_timing=True)
        torch.npu.synchronize()
        runner.fill(imgs, noise_t)
        t0.record()
        runner.replay()
        t1.record()
        torch.npu.synchronize()
        self._lat.append(t0.elapsed_time(t1))
        raw = runner.out.cpu().numpy()                     # (chunk,32) fp32
        unnorm = unnormalize_actions(raw, self.norm_stats)
        robot = unnorm[:, :LIBERO_ACTION_DIM]
        return {"actions": robot, "raw_actions": raw}

    def _stage_native(self, runner, observation, noise):
        images = observation.get("images")
        if images is None:
            keys = ("image", "wrist_image", "wrist_image_right")
            images = [observation[key] for key in keys[:self.num_views]]
        if len(images) != self.num_views:
            raise ValueError(f"expected {self.num_views} camera views")
        for index, image in enumerate(images):
            image = np.asarray(image)
            if image.dtype != np.uint8 or image.shape != (224, 224, 3):
                raise ValueError("each view must be a uint8 (224,224,3) array")
            np.copyto(runner.host_images.array[index], image)
        if noise is None:
            runner.host_noise.array[:] = np.random.standard_normal(runner.host_noise.shape)
        else:
            noise = np.asarray(noise, dtype=np.float32)
            if noise.shape != runner.host_noise.shape:
                raise ValueError(f"noise must have shape {runner.host_noise.shape}")
            np.copyto(runner.host_noise.array, noise)

    @staticmethod
    def _native_result(runner):
        # Returned arrays own their storage and survive the next replay.
        return {"actions": runner.host_robot.array.copy(),
                "raw_actions": runner.host_raw.array.copy()}

    def _infer_native(self, runner, observation, noise):
        with runner.native.lock:
            self._stage_native(runner, observation, noise)
            runner.native.execute()
            self._lat.append(runner.native.last_replay_ms)
            return self._native_result(runner)

    # ── reports / precision ────────────────────────────────────────────
    def reference_actions(self, observation: dict, noise: Optional[np.ndarray]):
        """fp32 CPU reference over the same observation/noise (gating arm)."""
        dev = "cpu"
        imgs = self._stack_observation(observation).to(dev)
        tokens = self._runner_tokens()
        ids = torch.tensor(tokens, dtype=torch.long)
        noise_t = None
        if noise is not None:
            noise_t = torch.tensor(np.asarray(noise, dtype=np.float32))
        a = npu_pl.sample(imgs, ids, noise_t, self.wref,
                          num_steps=self.num_steps)
        return a.numpy()

    def _runner_tokens(self):
        return self._current_tokens

    def get_latency_stats(self) -> dict:
        lat = np.array(self._lat[-500:], dtype=np.float64)
        if lat.size == 0:
            return {}
        lat = np.sort(lat)
        n = lat.size
        return {
            "count": int(n), "mean_ms": float(lat.mean()),
            "std_ms": float(lat.std()), "min_ms": float(lat.min()),
            "max_ms": float(lat.max()), "p50_ms": float(lat[n // 2]),
            "p95_ms": float(lat[min(n - 1, int(n * 0.95))]),
            "hz": float(1000.0 / lat.mean()),
        }

    @property
    def precision_spec(self):
        from flash_rt.core.precision_spec import ModelPrecisionSpec, PrecisionSpec
        from flash_rt.npu.core.linear import StaticRowInt8Weight
        if not self._int8_calibrated:
            return ModelPrecisionSpec(source="manual")
        spec = ModelPrecisionSpec(source="calibration")
        report = self._calibration_report
        for key, weight in self.wfe.items():
            if not isinstance(weight, StaticRowInt8Weight):
                continue
            if (key.startswith(f"{npu_pl._EP}.{npu_pl.ENC_L - 1}.")
                    and (".mlp." in key or ".self_attn.o_proj." in key)):
                continue  # These calibrated bindings are dead in cache-only serving.
            spec.weight_specs[key] = PrecisionSpec(dtype="int8", granularity="per_channel",
                axis=0, scale_source="manual", scale=weight.weight_scales.cpu().numpy().copy())
            scales = weight.activation_scales.cpu().numpy()
            metadata = dict(dtype="int8", scale_source="calibration",
                calibration_method=report["method"], calibration_samples=report["samples"],
                calibration_percentile=report["percentile"])
            spec.activation_specs[key + ".image_tokens"] = PrecisionSpec(
                granularity="per_channel", axis=0, scale=scales[:-1].copy(), **metadata)
            spec.activation_specs[key + ".language_tokens"] = PrecisionSpec(
                scale=scales[-1:].copy(), **metadata)
        spec.validate()
        return spec

    # RTX-only / not-yet-ported surfaces fail loudly
    def set_rl_mode(self, *a, **k):
        raise NotImplementedError("set_rl_mode is not ported to the NPU backend")

    def set_batched_mode(self, *a, **k):
        raise NotImplementedError("batched serving is not ported to the NPU backend")
