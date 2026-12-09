# Pi0.5 on Ascend

The NPU backend keeps its code in `flash_rt/npu`, native kernels in
`csrc/npu`, and build scripts in `scripts/npu`. Its build does not enter the
CUDA or AMD build trees. Tested environment: Ascend 910B4, CANN 8.5.2,
PyTorch 2.7.1 and matching torch_npu 2.7.1.post2.

This page is Pi0.5. The build section below is shared by every model on this
backend; for GR00T N1.7 see
[deployment_npu_groot_n17.md](deployment_npu_groot_n17.md).

## Ascend 950DT BF16

The optional Pi0.5 kernels target Ascend950DT and were tested on
the 9582 SKU with CANN 9.2.2, PyTorch 2.10.0 and torch-npu 2.10.0.post7.
Activate that environment and run these commands from the repository root.

```bash
bash scripts/npu/build_950.sh
export FLASHRT_NPU_FUSED_OPS=1
```

Set `FLASHRT_NPU_FUSED_OPS` before loading the model. The default `0` keeps
the standard 950DT BF16 path. Value `1` enables the full set together.

The [primary 950DT benchmark](../benchmarks/pi05_950/m10/README.md) uses
the NPU default `action_horizon=10` with `num_steps=10`. The first sets the
number of action rows per prediction and the second sets the number of
denoising iterations. Use `action_horizon=50` to reproduce the older LIBERO
measurements. The frontend selects the corresponding kernels when packing
the weights. Rebuild the library and restart the process after upgrading.

To try the [single-layer Gemma kernel](../benchmarks/pi05_950/gemma_block/README.md),
build with `FLASHRT_NPU_GEMMA_MEGA=1 bash scripts/npu/build_950.sh`, keep
`FLASHRT_NPU_FUSED_OPS=1`, and restart the process. This combines six kernels
per complete layer for prefix lengths 513 through 768. The final KV-only
layer and other lengths retain separate kernels. Rebuild with the default
`FLASHRT_NPU_GEMMA_MEGA=0` to use separate kernels throughout.

Both builds use the [three-buffer Gemma Gate/Up pipeline](../benchmarks/pi05_950/encoder_gu/pipeline/README.md).
The report also measures an experimental weight prefetch across stages.

The [950DT trace and paired replay report](../benchmarks/pi05_950/prefill_fa/README.md)
covers batch 1, two cameras, BF16, 50 actions and 10 denoising steps. All
1,353 device kernels in the measured graph use the native 950 implementation.
Setup, tokenization and graph capture are outside that count. CANN still
provides the runtime and fallback operators. Rebuild the 950 library after
upgrading to pick up the new attention entry points.

- SigLIP attention processes the two cameras independently. Each of the
  16 heads per camera uses 80 stored channels and the original scale based
  on 72 channels. Gemma prefix attention handles 513 through 768 positions
  with eight query heads sharing one KV head. Other layouts retain the
  vendor attention path.
- [Image input](../benchmarks/pi05_950/image/README.md) uses two kernels for
  RGB normalization, patch packing, projection and positional embeddings
  with two or three cameras.
- [SigLIP](../benchmarks/pi05_950/vision/README.md) uses packed QKV, fused
  residual and LayerNorm projections, FC1 with GELU, and a visual projection
  that also copies the language prefix. This path requires two cameras.
  Three cameras retain the original SigLIP implementation.
- [Pre-attention RMSNorm](../benchmarks/pi05_950/encoder_norm/README.md)
  uses a separate Vector kernel for 513 to 1024 observation positions.
- The observation encoder packs QKV weights into per-head NZ panels at load
  time. One mixed Cube/Vector kernel projects QKV, applies RoPE and writes
  the KV prefix.
- In the first 17 encoder layers, one kernel computes the Gate and Up
  projections, tanh GELU and multiplication. For 513 to 1024 observation
  positions inclusive, one kernel combines the attention output projection,
  residual addition and RMSNorm. Another fuses Down and residual addition.
  Other lengths use CANN for these two operations. The first fallback caches
  extra dense weights (136 MiB for O and about 1.06 GiB for Down). See the
  [O projection](../benchmarks/pi05_950/encoder_out/README.md),
  [Gate/Up](../benchmarks/pi05_950/encoder_gu/README.md)
  and [Down](../benchmarks/pi05_950/encoder_down/README.md) measurements.
- The action expert fuses QKV splitting, RoPE and KV writes. It also fuses
  gated residual updates with AdaRMSNorm.
- For 10 and 50 actions, [action input and output](../benchmarks/pi05_950/action_tail/README.md)
  use a packed input projection and a combined velocity projection and Euler
  update. The last update can also write the seven denormalized action channels.
- The [QKV projection](../benchmarks/pi05_950/action_mm/qkv/README.md) rotates
  Q/K and writes the action suffix in one launch. The
  [output projection](../benchmarks/pi05_950/action_mm/out/README.md) divides
  the output columns across 32 Cube cores.
- [Action FlashAttention](../benchmarks/pi05_950/action_fa/README.md) uses
  five Cube cores for 10 actions and 523–778 total KV rows, or 13 Cube cores
  for 50 actions and 641–768 rows. Graph-owned caches round the storage up
  to a multiple of 128. Softmax excludes unused positions. Other shapes
  use the standard attention path.
- The [action MLP](../benchmarks/pi05_950/action_mm/mlp.md) combines gated
  residual addition, AdaRMSNorm, Gate, Up and GeGLU. Down uses eight FP32
  partial sums. The ten-action path uses 16-row Cube tiles and writes only
  ten rows. Horizons other than 10 and 50 keep the separate projections.

Reload the model after changing the setting so it rebuilds weights and
captures the matching graph. The old per-operator settings no longer select
kernels. Tokenizer reuse is independent of this setting.

Rebuild the library when upgrading. The loader checks the target and ABI of
`flash_rt/npu/lib/libflashrt_npu_950.so`. For a separate build directory,
set `FLASHRT_NPU_BUILD_DIR` when building and point `FLASHRT_NPU_LIBRARY_950`
at the resulting file when running.

See the [full on/off comparison](../benchmarks/pi05_950/cann_plan.md)
for reproduction commands. The [AdaRMS](../benchmarks/pi05_950/gated_ada/README.md),
[decoder RoPE](../benchmarks/pi05_950/decoder_rope/README.md),
[encoder QKV](../benchmarks/pi05_950/encoder_qkv/README.md) and
[Cube/Vector](../benchmarks/pi05_950/encoder_cv/README.md) reports document
individual development stages.

## Ascend 910B4 build and run

Activate the matching PyTorch environment and source the CANN toolkit's
`set_env.sh`, then build the native kernels:

```bash
bash scripts/npu/build.sh
```

That produces the four shared objects Pi0.5 loads in `flash_rt/npu/lib`: the
vector dispatch unit, the gate/up cube unit, the decoder GEMM and the decode
attention. They are separate because the CANN kernel headers define a
per-translation-unit tiling symbol and a cube-only unit cannot share a file scope
with a mixed cube/vector one.

Which models' units are compiled is chosen, because a shared object no selected
model loads has no business being built:

| variable | default | sources | artifacts |
|---|---|---|---|
| `FLASHRT_ENABLE_NPU_PI05` | `ON` | `csrc/npu/kernels/` | the four above |
| `FLASHRT_ENABLE_NPU_GROOT_N17` | `OFF` | `csrc/npu/kernels/groot_n17/` | `libflashrt_npu_groot_n17_*.so` |

At least one has to be `ON`, and a value that is neither `ON` nor `OFF` — an
empty one included — is refused by name rather than treated as a default.
**A deselected model's libraries are removed rather than left behind**, so the
output directory always agrees with the selection that produced it; only the
standard names are touched. See
[deployment_npu_groot_n17.md](deployment_npu_groot_n17.md) for the second group.

`ASCEND_TOOLKIT_HOME` selects the toolkit and `FLASHRT_NPU_BUILD_DIR` the output
directory. `ASCEND_SOC_VERSION` exists but accepts only `Ascend910B4`: the host
tiling names that part and several kernels divide work by its twenty cube cores,
so the build refuses to emit libraries whose tiling would be wrong for another
target. Individual libraries can be overridden with `FLASHRT_NPU_LIBRARY`,
`FLASHRT_NPU_CUBE_LIBRARY`, `FLASHRT_NPU_DECODER_LIBRARY` and
`FLASHRT_NPU_ATTENTION_LIBRARY`; the GR00T N1.7 group's overrides are listed on
its own page.

Every library exports its SoC target and an ABI number, and every loader checks
both against each other and against the running device before binding an entry
point. A partial rebuild or a mismatched override therefore fails at load with a
message naming the library, rather than calling a stale contract behind
identical symbol names.

## Selecting a tier

```python
from flash_rt.api import load_model

model = load_model(checkpoint_dir, hardware="npu", precision="int8", num_views=2)
model.calibrate(real_calibration_observations, percentile=90)
actions = model.predict(images, prompt=task, state=normalized_state)
```

`precision` takes `"bf16"` (the default tier for this part), `"int8"`, or
`"auto"`. 910/A2 parts have no FP8 hardware, so `precision="fp8"` is refused
rather than silently downgraded.

The INT8 tier freezes its scales at setup and cannot serve until it has seen
real data, so `predict()` raises until `calibrate()` has run. Give it
observations from the distribution the robot will actually run: one frame will
produce scales, and they will be bad ones.

Parity work needs the diffusion noise pinned to the reference's draw, which
`predict()` deliberately does not expose. `model.pipeline` reaches the
frontend's own `set_prompt`/`infer`/`precision_spec` surface for that:

```python
pipe = model.pipeline
pipe.set_prompt(task, state=normalized_state)
result = pipe.infer(observation, noise=fixed_noise)
pipe.precision_spec.to_json("precision.json")
```

Each observation contains `image` and `wrist_image`: real `uint8` HWC
camera arrays of shape `(224,224,3)`. Resize/pad using the model's official
preprocessing before calling this API. Calibration samples can supply
`prompt`, normalized `state`, and `(chunk_size,32)` float32 `noise`.
Otherwise the current prompt and deterministic model diffusion noise are
used. Samples must be nonempty real observations; no synthetic camera
fallback exists. Perform calibration and prompt changes while the frontend
is idle. Set `use_int8=False` for the BF16 path, which needs no calibration.

## Precision and execution

Encoder linear weights use symmetric INT8 per output channel. Real
calibration collects per-image-token activation maxima and a shared maximum
for language tokens, first across calls within each sample and then through
`flash_rt.core.calibration.accumulate_amax` across samples. Scales are frozen
before capture. An unseen prompt length reuses the calibrated language
scale; it does not collect statistics from a serving request. The vision
tower remains BF16, with explicit FP32 setup/reference operations.
QKV and gate/up projections share quantized inputs while keeping separate
GEMMs. Their inputs come directly from fused RMSNorm and frozen row
quantization, including the attention residual update before the MLP.
The encoder down projection consumes INT8 produced directly by fused
GELU, multiplication and static quantization. Encoder attention writes INT8
directly for its output projection, using the maximum of frozen row scales
after house aggregation as its scalar output scale. Q/K rotary embedding
shares one native kernel and retains FP32 arithmetic before BF16 rounding. Decoder kernels fuse rotary
embedding with KV writes and gated residual updates with AdaRMS normalization.

The action decoder's four projections — QKV, attention output, gate/up and the
MLP down projection — are INT8 as well, on the same frozen-scale contract, with
one activation scale per (layer, denoise step, projection). Their quantization
rides in the AdaRMS and the GELU that already write the activation rather than
adding a kernel to feed them, and the FP16 the cube emits is consumed directly
by the rotary. The decoder's cross attention runs on the raw cube path over a
KV cache that keeps the values transposed in fractal NZ; that layout is what
lets both of its GEMMs take the operand form a raw `Mmad` wants, with nothing
to convert. Selecting `precision="bf16"` leaves the whole decoder, and the
encoder, in BF16.

Vision attention weights are padded at setup from 72 to 80 channels per
head, including zero QKV bias channels and zero input columns in the output
projection. Attention still uses the original 72-channel scale. The aligned
GEMM outputs eliminate runtime padding, clearing and output slicing without
changing the real-valued attention expression. Vendor kernel tiling can alter
floating-point rounding, so the complete padded path is qualified separately.
Uint8 normalization and CHW patch gathering share a native input kernel. A
256-entry setup lookup preserves the original FP32 divide/subtract and BF16
rounding exactly for every byte value. The kernel writes FP32 patch tokens
directly for the patch projection.

Vision normalization parameters are converted to BF16 once during setup; a
persistent full-size zero operand also avoids per-normalization broadcasting.
This constant preparation was bit-exact on all 56 BF16 and 56 INT8 frames.

This follows the useful parts of the Orin W8A8 pipeline: row/channel scale
separation, native quantization producers, shape-aware kernels, and immutable
replay buffers. The Ascend implementation uses its own kernels and ABI.
Missing native libraries fail explicitly rather than selecting a fallback.
INT8 inference before real-data calibration also fails explicitly.

`set_prompt` computes language embeddings and constructs a graph for the
prompt length. Cached prompt updates complete their producer stream before
replay. The graph covers image normalization, all vision and encoder layers,
all denoising steps, and action unnormalization. All 18 encoder K/V pairs
are preserved. Once the final pair is produced, its unused attention output
and MLP calculations are omitted because the action API never consumes the
final encoder hidden state. Calibration still executes every observer site;
precision metadata describes only live serving bindings. In the INT8 path,
MLP residual additions enter the following layer's fused RMS quantizer.
No temporal KV reuse or step reduction is enabled.

The decoder treats action queries as separate single-query batches sharing
the same current-frame K/V page table. This retains the original fully
bidirectional attention expression with one KV head. It uses CANN's
incremental attention kernel; its rounding is qualified by full-model E2E,
not assumed bit-exact. The vendor API requires page capacity summed over
queries even when page indices are shared. For the tested ten-query shapes,
K/V storage is about 112.5 MiB per prompt bucket, roughly 102 MiB more than
the contiguous baseline. This implementation is specific to Pi0.5's single
KV head and does not claim a general multi-KV-head paging layout.

The action input weight is rounded to BF16 and promoted to FP32 once at
setup. The biased action output GEMM rounds to BF16; the update kernel
promotes that velocity and performs multiplication and subtraction
separately in FP32. It introduces no BF16 rounding of the scaled velocity.

Pi0.5 defaults to `state_prompt_mode="exact"`. Warm representative state
prompts before serving to cache their exact token lengths. With
`state_prompt_mode="fixed"`, BF16 captures four graphs at model load and
INT8 captures them after calibration with the frozen weights. Each state
prompt selects the smallest capacity that fits its token count (144, 160,
176 or 192). Longer state prompts raise `ValueError`. Text-only prompts
use their exact length in both modes.

To enable fixed buckets without changing application code, set
`FLASHRT_PI05_STATE_PROMPT_MODE=fixed`. Rebuild the 950 library and restart
the process after upgrading. With two cameras, BF16, 10 or 50 actions and
`FLASHRT_NPU_FUSED_OPS=1`, both split and Mega builds keep native attention.
The graph reads a persistent int32 tensor containing the live prefix length.
Gemma reads only live keys and values. Action attention joins the live prefix
and the action rows during the transfer into L1, skipping the padding gap.
Action RoPE starts at the live prefix length. Paths without a compatible
native entry point use dense masks for the affected attention stage.

The [50-action bucket comparison](../benchmarks/pi05_950/fixed_prompt/README.md)
reports the first pass after loading and warmed replay separately. Pre-capture avoids online capture
stalls at unseen lengths. It costs memory and setup time, and padded replay
was about 1% slower on the measured episode once both modes were warm.

Steady-state execution uses AscendCL host copies and native graph replay.
`NativeReplay.enqueue()` submits without a CPU wait; `wait()` completes
host output access. Synchronous `infer()` necessarily waits once before
returning independent NumPy output arrays. Graph construction and tensor
allocation occur during setup. Replay retains its graph dependencies and
pinned buffers even if the builder is released.

## Serving concurrent Pi0.5 requests on 950DT

The opt-in [Pi0.5 scheduler](../flash_rt/npu/models/pi05/scheduler.py) accepts
independent state-conditioned observations. Use two cameras, BF16, ten actions,
`FLASHRT_NPU_FUSED_OPS=1` and `FLASHRT_PI05_STATE_PROMPT_MODE=fixed` when
loading the model. The [measurements and reproduction steps](../benchmarks/pi05_950/scheduling/README.md)
use ten denoising steps and a Mega build. Existing synchronous callers can
continue to use `predict`. The scheduler has its own request API.

```python
from time import perf_counter
from flash_rt.npu.models.pi05.scheduler import Pi05Queue, Pi05Request, Pi05Scheduler

# On the NPU owner thread, after loading the model.
scheduler = Pi05Scheduler(model.pipeline, capacity=192)
queue = Pi05Queue(scheduler, max_pending=128)

# Each producer can submit independently. Keep the input arrays alive and
# unchanged until its future completes. State is already normalized.
future = queue.submit(Pi05Request(
    prompt=instruction, state=state, obs={"images": [front_rgb, wrist_rgb]},
    deadline_ms=perf_counter() * 1000 + 100,
))

# In a service, run this repeatedly on the NPU owner while producers submit.
queue.dispatch_once(timeout=0.1)
actions = future.result()["actions"]
```

Only one thread may dispatch on a scheduler. Its graphs share writable slots.
The owner waits for work when idle and dispatches immediately when work is
available by default. For near-synchronous clients, pass `coalesce_ms=0.3`
to `Pi05Queue` to allow up to 0.3 ms from the oldest pending submission for
more work to arrive. A full group or any explicit deadline ends the wait early.
A full waiting queue raises `queue.Full`. A queued future can be
cancelled before dispatch. A missed deadline does not discard the request.
Deadlines are optional absolute times on the local `perf_counter` clock.
The result includes independent `actions` and `raw_actions` arrays.

The scheduler captures sizes 1 through 5 at startup. Pass `sizes=(2, 4)`, for
example, to retain only 1, 2 and 4. Choose a common text capacity from 144, 160,
176 and 192. Oversized requests fail explicitly. Startup measurements estimate
each group's host-synchronized replay time. The default adds 0.4 ms per request
for input preparation. Tune `host_margin_ms` for the deployment. These estimates
guide dispatch and do not guarantee deadlines. Applications with their own
arrival queues can call `select(ready, now_ms)` and `run(batch)` directly.

## Validation and measurement scope

Use an independent official full-model reference and disjoint calibration
and heldout episodes. Judge per-sample full raw-action cosine, and also
report the seven action channels and unnormalized robot actions. Layer
comparisons are diagnostics, not the final accuracy gate.

Both tiers were built through `load_model` and judged against an independent
official FP32 host, on a 910B4. INT8 calibration used 80 real frames covering
40 tasks at house percentile 90. Two evaluation groups: 16 in-distribution
frames, and 40 held-out frames one per task from separate episodes. No
evaluation frame appears in the calibration set; the check is by content hash,
not by construction.

Per-frame full raw-action cosine:

| tier | group | minimum | median | below 0.995 |
|---|---|---|---|---|
| bf16 | in-distribution (16) | 0.999983 | 0.999997 | 0 |
| bf16 | held-out (40) | 0.999992 | 0.999997 | 0 |
| int8 | in-distribution (16) | 0.996836 | 0.999293 | 0 |
| int8 | held-out (40) | **0.994491** | 0.999231 | **1** |

The seven action channels track raw within 1e-4 throughout. All outputs finite.

**The accepted standard, stated rather than implied.** The BF16 tier clears the
0.995 bring-up target on every frame with three orders of magnitude to spare,
and it is the default. The INT8 tier is opt-in, clears 0.99 everywhere, and has
a median of 0.9992 — but one of the 40 held-out frames sits at 0.9945, below
0.995. That frame's BF16 result is 0.99999, so the shortfall belongs to the
INT8 tier, not to this port's numerics. Ship INT8 where a 1.25x frame-rate gain
is worth a tail frame at 0.9945 and measure task success before relying on it;
otherwise stay on BF16. Raising percentile to 99.9, and the earlier
eight-frame calibration recipe, were both measured and neither removed the
frame. These are numerical agreement results, not task-success measurements.

Steady-state frame latency, production form — one prompt, one observation, graph
captured, timed after warm-up, 50 frames:

| tier | median | p90 | frame-0 cosine |
|---|---|---|---|
| bf16 | 45.131 ms | 45.231 ms | 0.9999963 |
| int8 | **36.028 ms** | 36.176 ms | 0.9992928 |

Timings include host image/noise upload, normalization, complete model
execution, output unnormalization and download. They exclude checkpoint
loading, camera resize, tokenization, calibration and capture. A per-frame
benchmark that changes prompt every frame reads higher — 41.0 ms INT8 and
49.9 ms BF16 over the 56 evaluation frames — because a new token length pays
graph capture.

Replay is bit-exact: 300 replays of the captured INT8 frame produce one
distinct answer, with the BF16 decoder arm through the same harness as the
control. Judge determinism on at least 300 replays; a five-replay check passes
about half the time on a broken arrangement and has signed one off before.

This result does not establish a hardware limit. `cube_utilization` on the
decode attention reads 24% and the kernel is still the frame's most idle
bucket; splitting its key range takes occupancy to 95% and does not move the
wall, because 9.4 us of its 19 us is spent before the kernel does any work.

The historical 200-to-86 ms report used a local golden that shared model
errors with its serving path: incorrect vision attention axes and an omitted
encoder attention output projection. Do not use that golden or its cosine
as validation for the corrected model. Preserve historical artifacts when
reproducing the investigation, and generate independent references for new
checkpoints.
