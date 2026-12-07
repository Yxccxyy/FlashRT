"""Reproducible B=1 LIBERO playback. Run from the repository root."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

os.environ.setdefault("ARROW_USER_SIMD_LEVEL", "NONE")
import numpy as np
import pyarrow.parquet as pq
import torch
import torch_npu
import flash_rt
from flash_rt.datasets.libero import _decode_image
from flash_rt.npu.models.pi05 import fast
from flash_rt.npu.models.pi05.captured import _CapturedRunner
from flash_rt.utils import paligemma_tokenizer

root = Path(__file__).resolve().parents[2]
assert Path(flash_rt.__file__).resolve().parent == root / "flash_rt"
parser = argparse.ArgumentParser()
parser.add_argument("--data", type=Path, required=True)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--profile", type=Path, help="Separate, untimed profiler output")
parser.add_argument("--horizon", type=int, choices=(10, 50), default=os.environ.get("FLASHRT_BENCH_HORIZON", "10"),
                    help="action rows per inference (use 50 for the historical baseline)")
args = parser.parse_args()
out = args.out
out.mkdir(parents=True, exist_ok=True)
if (out / "summary.json").exists():
    raise FileExistsError("Use a new output directory to preserve previous results")
os.environ["FLASH_RT_PALIGEMMA_TOKENIZER"] = str(args.checkpoint / "paligemma_tokenizer.model")
torch.set_num_threads(8)
torch.manual_seed(17)
episode = json.loads((args.data / "episodes.jsonl").read_text().splitlines()[0])
data = args.data / "episode_000000.parquet"
rows = pq.read_table(data).to_pylist()
assert len(rows) == episode["length"]
assert all(r["episode_index"] == 0 and r["frame_index"] == i for i, r in enumerate(rows))
prompt = episode["tasks"][0]
clock = time.perf_counter
start = clock()
model = flash_rt.load_model(str(args.checkpoint), config="pi05", hardware="npu",
                            precision="bf16", use_fp8=False, action_horizon=args.horizon,
                            num_steps=10, num_views=2)
torch.npu.synchronize()
load_ms = (clock() - start) * 1000
pipe = model.pipeline
stats = pipe.norm_stats["state"]
mean, std = (np.asarray(stats[k], np.float32) for k in ("mean", "std"))
frames = [([_decode_image(r[k]) for k in ("image", "wrist_image")],
           (np.asarray(r["state"], np.float32) - mean) / (std + 1e-8)) for r in rows]
meta = dict(commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            source_diff_sha256=hashlib.sha256(subprocess.check_output(["git", "diff", "HEAD", "--", "flash_rt"])).hexdigest(),
            card=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"), device=torch.npu.get_device_name(0),
            torch=torch.__version__, torch_npu=torch_npu.__version__, cann=os.getenv("ASCEND_HOME_PATH"),
            checkpoint=str(args.checkpoint), data_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
            episode=episode, load_ms=load_ms, seed=17, batch=1, steps=10, horizon=args.horizon, precision="bf16")
meta["gated_ada"] = getattr(pipe._ada_kernel, "__name__", type(pipe._ada_kernel).__name__)
if hasattr(pipe._ada_kernel, "library"):
    library = Path(pipe._ada_kernel.library._name)
    meta["gated_ada_library_sha256"] = hashlib.sha256(library.read_bytes()).hexdigest()
meta["fused_ops"] = getattr(pipe, "_fused_ops", False)
meta["prefill_attention"] = getattr(pipe._full_attention, "__name__", type(pipe._full_attention).__name__)
for key in ("encoder_norm", "action_tail", "vision.native"):
    meta[key] = type(pipe.wb[key]).__name__ if key in pipe.wb else "torch"
meta["image_input"] = type(pipe._image_patches).__name__ if pipe._image_patches is not None else "torch"
gu = pipe.wfast.get("action_ada_gu_kernel", pipe.wfast.get("action_gu_kernel"))
meta["action_gu"] = type(gu).__name__ if gu is not None else "torch"
meta["action_down"] = type(pipe.wfast["action_down_kernel"]).__name__ if "action_down_kernel" in pipe.wfast else "torch"
meta["encoder_mlp"] = "EncoderGU950" if meta["fused_ops"] else "torch"
encoder_out = getattr(pipe.wfe.get(f"{fast._EP}.0.out.native"), "kernel", None)
meta["encoder_out"] = type(encoder_out).__name__ if encoder_out is not None else "torch"
encoder_down = getattr(pipe.wfe.get(f"{fast._EP}.0.mlp.native"), "down_kernel", None)
meta["encoder_down"] = type(encoder_down).__name__ if encoder_down is not None else "torch"
meta["encoder_projection"] = (type(pipe._prefix_projection).__name__
                              if getattr(pipe, "_prefix_projection", None) is not None else "torch")
out_kernel = pipe.wfast.get("action_out_kernel")
meta["action_out"] = type(out_kernel).__name__ if out_kernel is not None else "torch"
fa = pipe.wfast.get("action_fa_kernel")
meta["action_fa"] = type(fa).__name__ if fa is not None else "cann"
qkv = pipe.wfast.get("action_qkv_kernel")
meta["action_qkv"] = type(qkv).__name__ if qkv is not None else "torch"
rope = qkv if qkv is not None else pipe._decoder_rope
meta["decoder_rope"] = type(rope).__name__ if rope is not None else "torch"
if hasattr(rope, "library"):
    library = Path(rope.library._name)
    meta["decoder_rope_library_sha256"] = hashlib.sha256(library.read_bytes()).hexdigest()
print(meta, flush=True)
current = {}
def monitor(obj, attr, key):
    original = getattr(obj, attr)
    def timed(*a, **kw):
        start = clock()
        result = original(*a, **kw)
        current[key] += (clock() - start) * 1000
        current[key + "_calls"] += 1
        return result
    setattr(obj, attr, timed)

monitor(pipe, "_tokenize", "token_ms")
monitor(paligemma_tokenizer, "load_paligemma_sentencepiece", "sp_load_ms")
monitor(_CapturedRunner, "capture", "capture_ms")
records, actions, tokens = [], [], []
def run(phase, i):
    current.update({key + suffix: 0 for key in ("token_ms", "sp_load_ms", "capture_ms")
                    for suffix in ("", "_calls")})
    images, state = frames[i]
    start = clock()
    action = model.predict(images, prompt=prompt, state=state)
    elapsed = (clock() - start) * 1000
    assert action.shape == (args.horizon, 7) and np.isfinite(action).all()
    records.append(dict(phase=phase, frame=i, length=pipe.current_prompt_len,
                        predict_ms=elapsed, replay_ms=pipe._lat[-1], **current))
    actions.append(action.copy())
    tokens.append(list(map(int, pipe._current_tokens)))
    if current["capture_ms_calls"]:
        print("capture", records[-1], flush=True)

summary = {"metadata": meta, "phases": {}}
for phase, indices in [("first", range(len(frames))), ("warm", range(len(frames))),
                       ("fixed", [0] * 100)]:
    # Identical action noise per corresponding frame across both passes.
    np.random.seed(17)
    for i in indices:
        if phase == "fixed":
            np.random.seed(17)
        run(phase, i)
    block = [r for r in records if r["phase"] == phase]
    result = dict(n=len(block), lengths=dict(Counter(r["length"] for r in block)),
                  captures=sum(r["capture_ms_calls"] for r in block),
                  loads=sum(r["sp_load_ms_calls"] for r in block),
                  total_ms=sum(r["predict_ms"] for r in block))
    for key in ("predict_ms", "token_ms", "sp_load_ms", "replay_ms"):
        result[key] = dict(zip(("p50", "p95", "max"),
                               np.percentile([r[key] for r in block], [50, 95, 100]).tolist()))
    summary["phases"][phase] = result
    print(phase, result, flush=True)
    with (out / "requests.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)

n = len(frames)
assert tokens[:n] == tokens[n:2*n]
values = np.stack(actions)
summary["repeat_max_abs_diff"] = float(np.max(np.abs(values[:n] - values[n:2*n])))
summary["first_request"] = records[0]
(out / "tokens.json").write_text(json.dumps(tokens[:n]))
np.save(out / "actions.npy", values[:n], allow_pickle=False)
(out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
if args.profile:
    # Profile separately so the trace cannot affect any latency measurement.
    from torch_npu import profiler
    length = Counter(r["length"] for r in records[:n]).most_common(1)[0][0]
    i = next(r["frame"] for r in records if r["length"] == length)
    images, state = frames[i]
    model.set_prompt(prompt, state=state)
    noise = np.random.default_rng(19).standard_normal((args.horizon, 32), dtype=np.float32)
    def infer():
        return pipe.infer({"images": images}, noise=noise)["raw_actions"]
    ref = infer()
    with profiler.profile(activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
                          record_shapes=True,
                          on_trace_ready=profiler.tensorboard_trace_handler(str(args.profile))) as trace:
        actual = infer()
        trace.step()
    np.testing.assert_array_equal(actual, ref)
    np.save(out / "raw_reference.npy", ref, allow_pickle=False)
    print("profile verified", i, length, flush=True)
