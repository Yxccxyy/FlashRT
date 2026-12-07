"""Interleave full LIBERO graphs over identical observations and noise."""
import argparse
import copy
import csv
import json
import os
from pathlib import Path

from micro import Buffered, CAPACITY, DEFAULT


def compare(expected, actual, label):
    import numpy as np

    for key in ("raw_actions", "actions"):
        a, b = expected[key], actual[key]
        if (a.shape != b.shape or a.dtype != b.dtype or not np.isfinite(a).all()
                or a.tobytes() != b.tobytes()):
            raise AssertionError(f"{label} changed {key} or produced a nonfinite reference")


def trace_one(root, pipe, prompt, frame, variant, expected):
    from torch_npu import profiler

    obs, state, noise = frame
    pipe.set_prompt(prompt, state=state)
    with profiler.profile(activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
                          record_shapes=True,
                          on_trace_ready=profiler.tensorboard_trace_handler(str(root))) as trace:
        actual = pipe.infer(obs, noise=noise)
        trace.step()
    compare(expected, actual, ("trace", variant))
    path, = root.rglob("kernel_details.csv")
    with path.open() as f:
        rows = list(csv.DictReader(f))
    name = {"base": "action_fa_950", "serving": "action_fa_950_padded"}.get(variant, "buffered_fa_950")
    fa = [r for r in rows if name in r["Name"]]
    if variant == "base" and any("action_fa_950_padded" in r["Name"] for r in fa):
        raise RuntimeError("compact baseline unexpectedly used the padded kernel")
    if len(fa) != 180:
        raise RuntimeError(f"expected 180 {name} launches, found {len(fa)} in {path}")
    return dict(frame=23, kernels=len(rows), fa_calls=len(fa),
                fa_ms=sum(float(r["Duration(us)"]) for r in fa) / 1000,
                kernel_sum_ms=sum(float(r["Duration(us)"]) for r in rows) / 1000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", default=DEFAULT)
    parser.add_argument("--serving", action="store_true", help="compare actual compact and padded allocations")
    parser.add_argument("--trace", action="store_true", help="collect separate frame 23 profiles")
    parser.add_argument("--new-first", action="store_true", help="reverse the order before rotation")
    args = parser.parse_args()
    if args.serving:
        args.variants = ["serving"]
    if "base" in args.variants or len(set(args.variants)) != len(args.variants):
        parser.error("supply distinct candidate variants")
    args.out.mkdir(parents=True, exist_ok=False)
    # These comparisons swap kernels after loading. Pre-captured buckets
    # would replay the original kernels on both sides of the comparison.
    os.environ["FLASHRT_PI05_STATE_PROMPT_MODE"] = "exact"
    os.environ["FLASHRT_NPU_FUSED_OPS"] = "1"
    os.environ["FLASH_RT_PALIGEMMA_TOKENIZER"] = str(args.checkpoint / "paligemma_tokenizer.model")
    os.environ.setdefault("ARROW_USER_SIMD_LEVEL", "NONE")
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    import flash_rt
    from flash_rt.datasets.libero import _decode_image
    from flash_rt.npu.models.pi05 import fast

    # The sweep holds allocation size constant. The serving comparison
    # exercises the actual cache allocation of both implementations.
    allocate = fast.make_kv_buffers
    tails = []

    def padded(prefix_len, chunk_cap, capacity=None, cache=None):
        n = prefix_len + chunk_cap
        if capacity not in (None, CAPACITY) or cache is not None or not Buffered.supports(chunk_cap, n):
            raise ValueError("expected dense six-panel action KV")
        keys, values = allocate(prefix_len, chunk_cap, capacity if args.serving else CAPACITY)
        tails.extend(t[n:] for t in (*keys, *values) if len(t) > n)
        return keys, values

    fast.make_kv_buffers = padded
    torch.set_num_threads(8)
    torch.manual_seed(17)
    model = flash_rt.load_model(str(args.checkpoint), config="pi05", hardware="npu",
                                precision="bf16", use_fp8=False, action_horizon=50,
                                num_steps=10, num_views=2)
    base = model.pipeline
    pipes = {"base": base}
    if type(base.wfast.get("action_fa_kernel")).__name__ != "ActionFA950":
        raise RuntimeError("expected the deployed 13-Cube action attention baseline")
    deployed = base.wfast["action_fa_kernel"]
    compact = copy.copy(deployed)
    compact.launch_padded = None
    base.wfast["action_fa_kernel"] = compact
    if args.serving and deployed.bind_padded(50, 716) is None:
        raise RuntimeError("rebuild the 950 serving library first")
    for name in args.variants:
        pipe = copy.copy(base)
        pipe._runners, pipe._lat, pipe.wfast = {}, [], dict(base.wfast)
        pipe.wfast["action_fa_kernel"] = deployed if args.serving else Buffered(name)
        pipes[name] = pipe

    episode = json.loads((args.data / "episodes.jsonl").read_text().splitlines()[0])
    rows = pq.read_table(args.data / "episode_000000.parquet").to_pylist()
    if len(rows) != episode["length"]:
        raise ValueError("incomplete LIBERO episode")
    prompt = episode["tasks"][0]
    stats = base.norm_stats["state"]
    mean, std = (np.asarray(stats[k], np.float32) for k in ("mean", "std"))
    rng = np.random.default_rng(19)
    frames = [({"images": [_decode_image(r[k]) for k in ("image", "wrist_image")]},
               (np.asarray(r["state"], np.float32) - mean) / (std + 1e-8),
               rng.standard_normal((50, 32), dtype=np.float32)) for r in rows]
    labels = list(pipes)
    if args.new_first:
        labels.reverse()
    expected, records = [], []
    for phase in ("warmup", "timed"):
        for i, (obs, state, noise) in enumerate(frames):
            shift = i % len(labels)
            order = labels[shift:] + labels[:shift]
            row = dict(frame=i, first=order[0])
            outputs = {}
            for name in order:
                pipe = pipes[name]
                count = len(pipe._runners)
                pipe.set_prompt(prompt, state=state)
                if phase == "timed" and len(pipe._runners) != count:
                    raise RuntimeError("unexpected capture during timed measurement")
                if not Buffered.supports(50, 512 + pipe.current_prompt_len + 50):
                    raise RuntimeError("frame would use fallback attention")
                result = pipe.infer(obs, noise=noise)
                row[name + "_ms"] = pipe._lat[-1]
                outputs[name] = {k: result[k].copy() for k in ("raw_actions", "actions")}
            if phase == "warmup":
                expected.append(outputs["base"])
            for name in order:
                compare(expected[i], outputs[name], (phase, i, name))
            if phase == "timed":
                records.append(row)
        print(phase, len(frames), flush=True)

    if not tails or any(torch.count_nonzero(t.cpu()) for t in tails):
        raise RuntimeError("expected unchanged zero padding in all captured KV caches")
    with (args.out / "frames.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    summary = dict(card=os.getenv("ASCEND_RT_VISIBLE_DEVICES"), device=torch.npu.get_device_name(0),
                   frames=len(frames), baseline="base", noise_seed=19, new_first=args.new_first,
                   bitwise_equal=True, checked_cache_tails=len(tails), variants={})
    ref_ms = np.array([r["base_ms"] for r in records])
    path = args.out / "summary.json"
    for name in pipes:
        samples = np.array([r[name + "_ms"] for r in records])
        entry = dict(p50_ms=float(np.median(samples)), p95_ms=float(np.percentile(samples, 95)))
        if name != "base":
            entry.update(faster=int((samples < ref_ms).sum()), saved_p50_ms=float(np.median(ref_ms - samples)))
        summary["variants"][name] = entry
        print(name, entry, flush=True)
    path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    if args.trace:
        for name, pipe in pipes.items():
            profile = trace_one(args.out / name / "trace", pipe, prompt, frames[23], name, expected[23])
            summary["variants"][name]["profile"] = profile
            path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
            print(name, profile, flush=True)


if __name__ == "__main__":
    main()
