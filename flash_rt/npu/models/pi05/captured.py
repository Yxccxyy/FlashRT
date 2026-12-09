"""Pi0.5 NPU graph construction; tensor work runs only during setup/capture."""
from functools import partial
from typing import Optional
import torch
import torch.nn.functional as F
from flash_rt.npu.core.linear import linear
from flash_rt.npu.models.pi05 import pipeline as npu_pl
from flash_rt.npu.models.pi05 import fast as npu_fast

# Eager replays before capture, so aclnn workspace/layouts are stable when the
# graph is recorded. One pass is enough for layout stabilisation; more only
# re-runs the (shared across buckets) vision+encoder work during fixed setup.
CAPTURE_WARMUP_ITERS = 1


class _CapturedRunner:
    """One captured full-frame execution at a fixed prompt length.

    All device buffers are allocated once; between frames only the
    image/noise contents change (``copy_`` into the same storage), which
    is exactly what the captured graph replays.
    """

    def __init__(self, wb, num_views: int, lang_len: int, chunk: int,
                 num_steps: int, conds, wfast=None, styles=None, wfe=None,
                 norm_stats=None, decoder_rope=None, ada_kernel=None, encoder_rope=None,
                 euler_kernel=None, cache_only=False, defer_residual=False,
                 paged_attention=False, image_patches=None, decoder_int8=None,
                 full_attention=npu_fast.attention_flash, mean_std_actions=False,
                 clip_quantile_actions=True, prefix_projection=None,
                 fixed_prompt=False):
        self.num_steps = num_steps
        self.prefix_projection = prefix_projection
        self.decoder_rope = decoder_rope
        self.encoder_rope = encoder_rope
        self.euler_kernel = euler_kernel
        self.image_patches = image_patches
        self.cache_only = cache_only
        self.defer_residual = defer_residual
        self.ada_kernel = ada_kernel
        self.decoder_int8 = decoder_int8
        self.full_attention = full_attention
        self.chunk = chunk
        self.num_views = num_views
        self.lang_len = lang_len
        self.wb = wb
        self.conds = conds
        self.wfast = wfast            # merged-GEMM decoder overlay (or None)
        self.styles = styles          # precomputed AdaRMS styles (or None)
        self.attention_kernel = None
        self.encoder_attention = full_attention
        self.encoder_mask = self.decoder_mask = None
        self.valid_prefix = None
        from .quantization import prepare_encoder_mlp
        self.wfe = prepare_encoder_mlp(wfe, num_views * npu_pl.VIS_TOKENS_PER_VIEW + lang_len)
        if prefix_projection is not None and (wfe is None or wfast is None or styles is None
                                        or paged_attention or decoder_int8 is not None):
            raise ValueError("Direct prefix writes require BF16 serving weights and a dense KV cache")
        if wfast is not None and styles is not None:
            plen = (num_views * npu_pl.VIS_TOKENS_PER_VIEW + lang_len)
            if fixed_prompt:
                # The graph owns this address. Both FA stages read its current
                # value on device, including during warmup before the first prompt.
                # Initial masks and rotary positions also describe a full bucket.
                self._active_lang_len = lang_len
                self.valid_prefix = torch.full((), plen, dtype=torch.int32, device="npu")
            if paged_attention and not fixed_prompt:
                from .attention import (PagedDecoderAttention, TransposedDecoderAttention,
                                        transposed_attention_enabled)
                # The transposed cache rides on the INT8 decoder's rotary, which
                # is the only producer that writes the NZ value block. The BF16
                # arm keeps the vendor operator and the row-major cache, so it
                # stays a control of the shipped path rather than a variant.
                if decoder_int8 is not None and transposed_attention_enabled():
                    self.attention_kernel = TransposedDecoderAttention.create(plen, chunk)
                else:
                    self.attention_kernel = PagedDecoderAttention.create(plen + chunk, chunk)
            elif decoder_int8 is None:
                # Explicit capacity zero-initializes the cache once. Prefix and
                # action writes stop at plen + chunk for this graph's lifetime.
                bind = getattr(wfast.get("action_fa_kernel"), "bind_padded", None)
                if bind is not None:
                    self.attention_kernel = (bind(chunk, plen + chunk, valid=self.valid_prefix)
                                             if fixed_prompt else bind(chunk, plen + chunk))
            transposed = getattr(self.attention_kernel, "transposed", False)
            capacity = (None if transposed else
                        (self.attention_kernel.capacity if self.attention_kernel else None))
            self.kbufs, self.vbufs = npu_fast.make_kv_buffers(
                plen, chunk, capacity, cache=self.attention_kernel if transposed else None)
            self.cos_t, self.sin_t = npu_fast.make_rope_tables(
                plen + chunk, npu_pl.DEC_HD, device="npu")
            if fixed_prompt:
                # Bind the two stages independently. Older libraries and
                # unsupported shapes use dense masks with logical-size KV.
                mask_args = dict(dtype=torch.bool, device=self.cos_t.device)
                bind_prefix = getattr(full_attention, "bind_prefix", None)
                prefix = bind_prefix(plen, self.valid_prefix) if bind_prefix is not None else None
                if prefix is None:
                    self.encoder_mask = torch.zeros((1, 1, plen, plen), **mask_args)
                else:
                    self.encoder_attention = prefix
                if self.attention_kernel is None:
                    self.decoder_mask = torch.zeros((1, 1, chunk, plen + chunk), **mask_args)
                    self.attention_kernel = partial(full_attention, nh=npu_pl.DEC_NH,
                                                    nkv=npu_pl.DEC_NKV, atten_mask=self.decoder_mask)
                vision_rows = plen - lang_len
                self.prompt_rope = tuple(t[vision_rows:].clone() for t in (self.cos_t, self.sin_t))
        else:
            self.kbufs = self.vbufs = None
            self.cos_t = self.sin_t = None
        # one persistent zero row, expanded per call inside the fused LN
        self.z = torch.zeros(num_views * npu_pl.VIS_TOKENS_PER_VIEW, npu_pl.VIS_D,
                             dtype=torch.bfloat16,
                             device="npu")
        self.imgs = torch.zeros(num_views, 3, npu_pl.IMG_HW, npu_pl.IMG_HW,
                                dtype=torch.bfloat16, device="npu")
        self.lang = torch.zeros(lang_len, npu_pl.ENC_D, dtype=torch.bfloat16,
                                device="npu")
        self.noise = torch.zeros(chunk, npu_pl.ACTION_DIM, dtype=torch.float32,
                                 device="npu")
        self.out = torch.empty(chunk, npu_pl.ACTION_DIM, dtype=torch.float32,
                               device="npu")
        self._graph = None
        self.native = None
        self.action_tail = wb.get("action_tail")
        self.robot_params = None
        self.norm_stats = norm_stats
        self.mean_std_actions = mean_std_actions
        self.clip_quantile_actions = clip_quantile_actions
        if norm_stats is not None:
            import numpy as np
            from flash_rt.npu.core.acl_runtime import AclRuntime, PinnedBuffer
            self.runtime = AclRuntime()
            self.stream = torch.npu.Stream()
            self.raw_images = torch.zeros(num_views, npu_pl.IMG_HW, npu_pl.IMG_HW, 3,
                                          dtype=torch.uint8, device="npu")
            self.host_images = PinnedBuffer(self.runtime, tuple(self.raw_images.shape), np.uint8)
            self.host_noise = PinnedBuffer(self.runtime, (chunk, npu_pl.ACTION_DIM), np.float32)
            self.host_raw = PinnedBuffer(self.runtime, (chunk, npu_pl.ACTION_DIM), np.float32)
            self.host_robot = PinnedBuffer(self.runtime, (chunk, 7), np.float32)
            self.robot = torch.empty(chunk, 7, device="npu", dtype=torch.float32)
            actions = norm_stats["actions"]
            if mean_std_actions:
                self.action_offset = torch.tensor(actions["mean"][:7], device="npu", dtype=torch.float32)
                self.action_scale = torch.tensor(actions["std"][:7], device="npu", dtype=torch.float32)
            else:
                low = torch.tensor(actions["q01"][:7], device="npu", dtype=torch.float32)
                high = torch.tensor(actions["q99"][:7], device="npu", dtype=torch.float32)
                self.action_offset = low
                self.action_scale = high - low + 1e-6
            if self.action_tail is not None and (mean_std_actions or not clip_quantile_actions):
                from flash_rt.npu.core.action_tail import robot_parameters
                self.robot_params = robot_parameters(self.action_scale, self.action_offset,
                                                     mean_std_actions, self.robot)

    # -- static prefix length used by the captured graph -----------------
    @property
    def prefix_len(self) -> int:
        return self.num_views * npu_pl.VIS_TOKENS_PER_VIEW + self.lang_len

    def _project_prefix(self, i, xn):
        """Write rotated K and unmodified V directly into this layer's cache."""
        weight = self.wfe[f"{npu_pl._EP}.{i}.qkv.weight"]
        keys, values = self.kbufs[i], self.vbufs[i]
        query = self.prefix_projection(xn, weight, self.cos_t, self.sin_t, keys, values)
        rows = xn.shape[0]
        return query, keys[:rows], values[:rows]

    def _gemma_block(self, i, x):
        """Run one full layer with the same direct KV writes as _project_prefix."""
        p = f"{npu_pl._EP}.{i}"
        keys, values = self.kbufs[i], self.vbufs[i]
        mlp = self.wfe[f"{p}.mlp.native"]
        out = self.prefix_projection.gemma_block(
            x, self.wfe[f"{p}.gamma_a"], self.wfe[f"{p}.qkv.weight"],
            self.cos_t, self.sin_t, keys, values, self.wfe[f"{p}.out.native"].packed,
            self.wfe[f"{p}.gamma_f"], mlp.panels, mlp.down.packed, valid=self.valid_prefix)
        return out, keys[:x.shape[0]], values[:x.shape[0]]

    def set_language_embeddings(self, embeds):
        """Refresh the captured inputs while preserving their device addresses."""
        if self.valid_prefix is None:
            self.lang.copy_(embeds)
            return
        length = embeds.shape[0]
        if not 0 < length <= self.lang_len:
            raise ValueError("fixed prompt must be nonempty and fit its bucket")
        self.lang[:length].copy_(embeds)
        if length < self.lang_len:
            self.lang[length:].zero_()
        # Embeddings depend on token IDs. Only the layout depends on length.
        previous = self._active_lang_len
        if length == previous:
            return
        plen = self.prefix_len
        vision_rows = plen - self.lang_len
        valid = vision_rows + length
        self.valid_prefix.fill_(valid)
        start = vision_rows + min(previous, length)
        stop = vision_rows + max(previous, length)
        for mask in (self.encoder_mask, self.decoder_mask):
            if mask is not None:
                mask[..., start:stop].fill_(length < previous)
        for table, source in zip((self.cos_t, self.sin_t), self.prompt_rope):
            table[plen:].copy_(source[length:length + self.chunk])
        self._active_lang_len = length

    def _encode(self):
        """Populate the request KV cache, including the direct-write path."""
        patch_tokens = None
        if self.norm_stats is not None:
            if self.image_patches is not None:
                patch_tokens = self.image_patches(self.raw_images)
            else:
                self.imgs.copy_((self.raw_images.permute(0, 3, 1, 2).float() / 127.5 - 1.0)
                                .to(torch.bfloat16))
        pref = npu_fast.vision_tower_opt(self.imgs, self.wb, self.z, patch_tokens,
                                         self.full_attention, lang=self.lang)
        if self.wfe is not None:
            project = self._project_prefix if self.prefix_projection is not None else None
            block = getattr(self.prefix_projection, "gemma_block", None)
            use_block = (self.cache_only and block is not None and block.supports_rows(pref.shape[0])
                         and (self.valid_prefix is None or block.launch_valid is not None))
            cache = npu_fast.encoder_pass_opt(pref, self.wfe,
                                              self.cos_t, self.sin_t, self.encoder_rope,
                                              cache_only=self.cache_only, defer_residual=self.defer_residual,
                                              full_attention=self.encoder_attention,
                                              project_prefix=project,
                                              full_block=self._gemma_block if use_block else None,
                                              atten_mask=self.encoder_mask)
        else:
            cache = npu_pl.encoder_pass(pref, self.wb)
        plen = pref.shape[0]
        fast = self.wfast is not None and self.styles is not None
        if fast and self.prefix_projection is None:
            if getattr(self.attention_kernel, "transposed", False):
                npu_fast.fill_kv_prefix(cache, self.kbufs, self.vbufs, plen,
                                        cache=self.attention_kernel,
                                        kernels=self.decoder_int8.kernels)
            else:
                npu_fast.fill_kv_prefix(cache, self.kbufs, self.vbufs, plen)
        return cache, plen

    def _run(self):
        cache, plen = self._encode()
        fast = self.wfast is not None and self.styles is not None
        x_t = self.noise
        for s in range(self.num_steps):
            if self.action_tail is not None:
                act = self.action_tail.input(x_t)
            else:
                act = F.linear(x_t, self.wb["action_in_proj.weight"],
                               self.wb["action_in_proj.bias"])
            if fast and self.decoder_int8 is not None:
                attn, mlp, top = self.styles
                out = npu_fast.decoder_step_int8(
                    act, self.kbufs, self.vbufs, attn[s], mlp[s], top[s],
                    plen, self.chunk, self.cos_t, self.sin_t, self.decoder_int8,
                    s, attention_kernel=self.attention_kernel)
            elif fast:
                attn, mlp, top = self.styles
                out = npu_fast.decoder_step_fast_nocat(
                    act, self.kbufs, self.vbufs, self.wfast, attn[s], mlp[s],
                    top[s], plen, self.chunk, self.cos_t, self.sin_t,
                    rope_kernel=self.decoder_rope, ada_kernel=self.ada_kernel,
                    attention_kernel=self.attention_kernel,
                    full_attention=self.full_attention)
            else:
                out = npu_pl._decoder_step(act, cache, self.conds[s], self.wb,
                                           plen, self.chunk)
            if self.action_tail is not None:
                final = s == self.num_steps - 1
                x_t = self.action_tail.update(out, x_t, 1.0 / self.num_steps,
                                              self.out if final else None,
                                              self.robot_params if final else None)
            elif self.euler_kernel is not None:
                import torch_npu
                # F.linear with this mixed bias dtype returns the native
                # BF16 biased result promoted to FP32. Keep that conversion
                # inside the update kernel; multiply and subtract remain FP32.
                v = torch_npu.npu_linear(out, self.wb["action_out_proj.weight"],
                                        self.wb["action_out_proj.bias"])
                x_t = self.euler_kernel(x_t, v, 1.0 / self.num_steps)
            else:
                v = linear(out, self.wb["action_out_proj.weight"],
                           self.wb["action_out_proj.bias"])
                x_t = x_t - (1.0 / self.num_steps) * v.float()
        if self.action_tail is None:
            self.out.copy_(x_t)
        if self.norm_stats is not None and self.robot_params is None:
            action = self.out[:, :7]
            if not self.mean_std_actions:
                if self.clip_quantile_actions:
                    action = action.clamp(-1.0, 1.0)
                action = (action + 1.0) / 2.0
            self.robot.copy_(action * self.action_scale + self.action_offset)

    def capture(self):
        from flash_rt.npu.core.npu_graph import NpuGraph
        # warm-up replays so aclnn workspace/layouts are stable before capture
        for _ in range(CAPTURE_WARMUP_ITERS):
            self._run()
        torch.npu.synchronize()
        g = NpuGraph(stream=getattr(self, "stream", None))
        with g:
            self._run()
            if self.norm_stats is not None:
                handle = self.runtime.capture_handle(self.stream.npu_stream)
        torch.npu.synchronize()
        self._graph = g
        if self.norm_stats is not None:
            from flash_rt.npu.core.acl_runtime import NativeReplay
            # Snapshot every external tensor dependency, including weights
            # and setup constants. The borrower can outlive this runner.
            def tensors(value):
                if isinstance(value, torch.Tensor):
                    yield value
                elif isinstance(value, dict):
                    for item in value.values():
                        yield from tensors(item)
                elif isinstance(value, (tuple, list)):
                    for item in value:
                        yield from tensors(item)
                elif hasattr(value, "__dataclass_fields__"):
                    for name in value.__dataclass_fields__:
                        yield from tensors(getattr(value, name))
            dependencies = tuple(tensors(tuple(self.__dict__.values())))
            self.native = NativeReplay(
                self.runtime, handle, self.stream.npu_stream,
                owner=(g, self.stream, dependencies,
                       tuple(v for k, v in self.__dict__.items() if k != "native")),
                inputs=[(self.host_images, self.raw_images.data_ptr()),
                        (self.host_noise, self.noise.data_ptr())],
                outputs=[(self.out.data_ptr(), self.host_raw),
                         (self.robot.data_ptr(), self.host_robot)])

    def replay(self):
        self._graph.replay()

    def fill(self, imgs_norm: torch.Tensor, noise: Optional[torch.Tensor]):
        """imgs_norm (num_views,3,224,224) on npu; noise (chunk,32) npu or None."""
        self.imgs.copy_(imgs_norm)
        if noise is None:
            self.noise.normal_()
        else:
            self.noise.copy_(noise)
        torch.npu.synchronize()
