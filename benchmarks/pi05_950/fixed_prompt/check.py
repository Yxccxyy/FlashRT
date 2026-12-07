"""Check fixed vs exact Pi0.5 BF16 replay on 950DT with shared model weights."""
import argparse
from collections import Counter
import copy
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

BUCKETS = (144, 160, 176, 192)
OUTPUTS = ("raw_actions", "actions")


def compare(a, b):
    if a.shape != b.shape or a.dtype != b.dtype:
        raise AssertionError((a.shape, b.shape, a.dtype, b.dtype))
    delta = np.abs(a.astype(np.float32) - b.astype(np.float32))
    if not np.isfinite(delta).all():
        raise AssertionError("Nonfinite output")
    return dict(bitwise=a.tobytes() == b.tobytes(), max_abs=float(delta.max()),
                mean_abs=float(delta.mean()))


def same(a, b):
    for key in OUTPUTS:
        diff = compare(a[key], b[key])
        if not diff["bitwise"]:
            raise AssertionError((key, diff))


def check_runner(pipe, graphs, length):
    cap = next(n for n in BUCKETS if n >= length)
    runner = pipe._active_runner
    if (runner is not pipe._fixed_runners[cap] or runner._graph is not graphs[cap]
            or pipe._runners or runner.prefix_len != 512 + cap):
        raise AssertionError(f"Unexpected graph for {length} tokens")
    return cap


def kv_diff(a, b):
    """Compare all live BF16 prefix rows and the last denoising step's action rows."""
    result = {}
    for part in ("prefix", "action"):
        maximum = 0.
        first = None
        for name in ("kbufs", "vbufs"):
            for i, (x, y) in enumerate(zip(getattr(a, name), getattr(b, name), strict=True)):
                if part == "prefix":
                    x, y = x[:a.prefix_len], y[:a.prefix_len]
                else:
                    x = x[a.prefix_len:a.prefix_len + a.chunk]
                    y = y[b.prefix_len:b.prefix_len + b.chunk]
                diff = compare(x.cpu().float().numpy(), y.cpu().float().numpy())
                maximum = max(maximum, diff["max_abs"])
                if first is None and not diff["bitwise"]:
                    first = [name, i]
        result[part] = dict(bitwise=first is None, max_abs=maximum, first_mismatch=first)
    return result


def boundaries(exact, fixed, graphs, sample, out):
    import torch

    obs, state, noise = sample
    tokens = list(fixed._current_tokens)
    # Alternate full and short inputs, including empty final KV panels, the
    # exact action-FA threshold (79), and both sides of each bucket boundary.
    lengths = (144, 1, 78, 79, 128, 129, 143, 144, 160, 145, 159,
               176, 161, 175, 192, 177, 191, 145)
    records = []
    previous = {}
    for n in lengths:
        ids = (tokens * (192 // len(tokens) + 1))[:n]
        # Only keep one synthetic exact graph alive at a time.
        exact._active_runner = None
        exact._runners.clear()
        gc.collect()
        exact._activate_prompt(ids, state)
        fixed._activate_prompt(ids, state)
        cap = check_runner(fixed, graphs, n)
        runner = fixed._active_runner
        if (runner.encoder_mask is not None or runner.decoder_mask is not None
                or int(runner.valid_prefix.item()) != 512 + n):
            raise AssertionError("Expected native FA and the current device-side prefix length")
        a = exact.infer(obs, noise=noise)
        b = fixed.infer(obs, noise=noise)
        custom = exact.wfast["action_fa_kernel"].supports(runner.chunk, 512 + n + runner.chunk)
        record = dict(length=n, capacity=cap, exact_custom_action_fa=custom,
                      kv=kv_diff(exact._active_runner, runner),
                      **{key: compare(a[key], b[key]) for key in OUTPUTS})
        if n == cap:
            same(a, b)
            if not all(d["bitwise"] for d in record["kv"].values()):
                raise AssertionError(record)
        if n in previous:
            same(previous[n], b)
        previous[n] = b
        if n < cap:
            # Change all padded embeddings after capture. Neither the encoder
            # nor the decoder may depend on any of these positions.
            runner.lang[n:].fill_(2.0)
            torch.npu.synchronize()
            same(b, fixed.infer(obs, noise=noise))
        records.append(record)
        (out / "boundaries.json").write_text(json.dumps(records, indent=2) + "\n")
        print("boundary", record, flush=True)
    try:
        fixed._activate_prompt([tokens[0]] * 193, state)
    except ValueError as exc:
        if "193" not in str(exc):
            raise
    else:
        raise AssertionError("Accepted a prompt larger than the largest bucket")
    return records


def replay(exact, fixed, graphs, prompt, frames, out):
    records = []
    for phase in ("first", "warm"):
        for index, (obs, state, noise) in enumerate(frames):
            row = dict(phase=phase, frame=index)
            outputs = {}
            modes = [("exact", exact), ("fixed", fixed)]
            if (index % 2) == (phase == "warm"):
                modes.reverse()
            for name, pipe in modes:
                count = len(pipe._runners)
                start = perf_counter()
                pipe.set_prompt(prompt, state=state)
                outputs[name] = pipe.infer(obs, noise=noise)
                row[name + "_wall_ms"] = 1000 * (perf_counter() - start)
                row[name + "_replay_ms"] = float(pipe._lat[-1])
                if (phase == "warm" or name == "fixed") and len(pipe._runners) != count:
                    raise AssertionError("Unexpected graph capture")
            if list(exact._current_tokens) != list(fixed._current_tokens):
                raise AssertionError("Token mismatch")
            row["length"] = fixed.current_prompt_len
            row["capacity"] = check_runner(fixed, graphs, row["length"])
            for key in OUTPUTS:
                diff = compare(outputs["exact"][key], outputs["fixed"][key])
                row.update({key + "_" + k: v for k, v in diff.items()})
            records.append(row)
    with (out / "frames.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    result = {}
    for phase in ("first", "warm"):
        rows = [r for r in records if r["phase"] == phase]
        summary = dict(lengths=Counter(r["length"] for r in rows),
                       capacities=Counter(r["capacity"] for r in rows))
        for key in OUTPUTS:
            summary[key] = dict(bitwise_frames=sum(r[key + "_bitwise"] for r in rows),
                                max_abs=max(r[key + "_max_abs"] for r in rows),
                                mean_abs=float(np.mean([r[key + "_mean_abs"] for r in rows])))
        for k in rows[0]:
            if k.endswith("_ms"):
                times = [r[k] for r in rows]
                summary[k] = dict(total=sum(times), p50=float(np.median(times)),
                                  p95=float(np.percentile(times, 95)))
        result[phase] = summary
    return result


def profile(pipe, prompt, sample, root, mega):
    from torch_npu import profiler

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from cann_inventory import inventory

    obs, state, noise = sample
    pipe.set_prompt(prompt, state=state)
    ref = pipe.infer(obs, noise=noise)
    with profiler.profile(activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
                          record_shapes=True,
                          on_trace_ready=profiler.tensorboard_trace_handler(str(root))) as trace:
        actual = pipe.infer(obs, noise=noise)
        trace.step()
    same(ref, actual)
    stages = list(inventory(root))
    counts = {(s, kind): n for s, kind, n, _ in stages}
    expected = {("image", "custom"): 2, ("vision", "custom"): 110,
                ("vision", "custom_attention"): 27, ("action", "custom"): 930,
                ("action", "custom_attention"): 180, ("gemma", "custom"): 19 if mega else 87}
    if not mega:
        expected["gemma", "custom_attention"] = 17
    if counts != expected:
        raise AssertionError((counts, expected))
    return dict(kernels=sum(counts.values()), stages=stages, length=pipe.current_prompt_len,
                prefix_capacity=pipe._active_runner.prefix_len)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "data", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--horizon", type=int, choices=(10, 50), default=10)
    parser.add_argument("--frames", type=int, help="Use only the first N real frames")
    parser.add_argument("--no-profile", action="store_true")
    parser.add_argument("--require-bitwise", action="store_true",
                        help="Require exact parity wherever both modes use native action FA")
    args = parser.parse_args()
    if args.frames is not None and args.frames < 1:
        parser.error("--frames must be positive")
    args.out.mkdir(parents=True, exist_ok=False)
    os.environ.update(FLASHRT_NPU_FUSED_OPS="1", FLASHRT_PI05_STATE_PROMPT_MODE="fixed",
                      FLASH_RT_PALIGEMMA_TOKENIZER=str(args.checkpoint / "paligemma_tokenizer.model"))
    os.environ.setdefault("ARROW_USER_SIMD_LEVEL", "NONE")
    import pyarrow.parquet as pq
    import torch
    import flash_rt
    from flash_rt.datasets.libero import _decode_image

    torch.set_num_threads(8)
    torch.manual_seed(17)
    start = perf_counter()
    model = flash_rt.load_model(str(args.checkpoint), config="pi05", hardware="npu",
                                precision="bf16", use_fp8=False, action_horizon=args.horizon,
                                num_steps=10, num_views=2)
    torch.npu.synchronize()
    fixed = model.pipeline
    graphs = {n: r._graph for n, r in fixed._fixed_runners.items()}
    if tuple(sorted(graphs)) != BUCKETS or any(g is None for g in graphs.values()):
        raise AssertionError("Expected four pre-captured fixed graphs")
    exact = copy.copy(fixed)
    exact._state_prompt_mode = "exact"
    exact._runners, exact._fixed_runners, exact._lat, exact._active_runner = {}, {}, [], None
    mega = getattr(fixed._prefix_projection, "gemma_block", None) is not None
    lib = Path(fixed._prefix_projection.library._name)
    summary = dict(horizon=args.horizon, load_with_buckets_s=perf_counter() - start, mega=mega,
                   card=os.getenv("ASCEND_RT_VISIBLE_DEVICES"),
                   library_sha256=hashlib.sha256(lib.read_bytes()).hexdigest())
    print("loaded", summary, flush=True)
    prompt = json.loads((args.data / "episodes.jsonl").read_text().splitlines()[0])["tasks"][0]
    rows = pq.read_table(args.data / "episode_000000.parquet").to_pylist()[:args.frames]
    mean, std = (np.asarray(fixed.norm_stats["state"][k], np.float32) for k in ("mean", "std"))
    rng = np.random.default_rng(19)
    frames = [({"images": [_decode_image(r[k]) for k in ("image", "wrist_image")]},
               (np.asarray(r["state"], np.float32) - mean) / (std + 1e-8),
               rng.standard_normal((args.horizon, 32), dtype=np.float32)) for r in rows]
    summary["frames"] = len(frames)
    summary.update(replay(exact, fixed, graphs, prompt, frames, args.out))
    print("real", summary["warm"], flush=True)
    sample = frames[min(23, len(frames) - 1)]
    if not args.no_profile:
        summary["profiles"] = {name: profile(pipe, prompt, sample, args.out / name, mega)
                               for name, pipe in (("exact", exact), ("fixed", fixed))}
    path = args.out / "summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n")
    checks = boundaries(exact, fixed, graphs, sample, args.out)
    custom = [r for r in checks if r["exact_custom_action_fa"]]
    summary["custom_boundaries"] = len(custom)
    summary["custom_bitwise"] = sum(all(item["bitwise"] for item in
                                       (r["actions"], r["raw_actions"], *r["kv"].values()))
                                    for r in custom)
    path.write_text(json.dumps(summary, indent=2) + "\n")
    if args.require_bitwise and (
            summary["custom_bitwise"] != len(custom)
            or any(summary[phase][key]["bitwise_frames"] != len(frames)
                   for phase in ("first", "warm") for key in OUTPUTS)):
        raise AssertionError("Native exact/fixed mismatch. See frames.csv and boundaries.json")
    print(path, flush=True)


if __name__ == "__main__":
    main()
