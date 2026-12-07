"""Compare Split-KV graphs on identical LIBERO observations and noise."""
import argparse
import copy
import csv
import json
import os
from pathlib import Path

from micro import SPLITS, Split, metrics


def errors(ref, actual, robot):
    import numpy as np

    if actual.shape != ref.shape or actual.dtype != ref.dtype or not np.isfinite(actual).all():
        raise ValueError("unexpected or non-finite action output")
    a, b = ref.astype(np.float64), actual.astype(np.float64)
    delta = np.abs(b - a)
    worst = np.unravel_index(delta.argmax(), delta.shape)
    result = dict(**metrics(a, b), elements=a.size, bitwise_equal=ref.tobytes() == actual.tobytes(),
                  different_fraction=float(np.mean(a != b)),
                  p95_abs=float(np.percentile(delta, 95)), p99_abs=float(np.percentile(delta, 99)),
                  worst_frame_step_channel=[int(i) for i in worst],
                  reference_at_worst=float(a[worst]), actual_at_worst=float(b[worst]))
    if robot:
        result.update(per_channel_mean_abs=delta.mean((0, 1)).tolist(),
                      per_channel_max_abs=delta.max((0, 1)).tolist(),
                      first_action_mean_abs=delta[:, 0].mean(0).tolist(),
                      first_action_max_abs=delta[:, 0].max(0).tolist())
        # Diagnostic only. The deployed controller may use another threshold.
        changes = (a[..., 6] > 0) != (b[..., 6] > 0)
        result["gripper_zero_crossings"] = dict(total=int(changes.sum()), steps=changes.size,
                                               frames=int(changes.any(axis=1).sum()),
                                               first_step=int(changes[:, 0].sum()))
        half = (a[..., 6] > 0.5) != (b[..., 6] > 0.5)
        result["gripper_half_crossings"] = dict(total=int(half.sum()), steps=half.size,
                                               frames=int(half.any(axis=1).sum()),
                                               first_step=int(half[:, 0].sum()),
                                               first_ten=int(half[:, :10].sum()),
                                               indices=np.argwhere(half).tolist())
        result["first_ten_max_abs"] = delta[:, :10].max((0, 1)).tolist()
    return result


def trace_one(root, pipe, prompt, frame, split, expected):
    import numpy as np
    from torch_npu import profiler

    obs, state, noise = frame
    pipe.set_prompt(prompt, state=state)
    with profiler.profile(activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
                          record_shapes=True,
                          on_trace_ready=profiler.tensorboard_trace_handler(str(root))) as trace:
        actual = pipe.infer(obs, noise=noise)
        trace.step()
    for key in expected:
        if not np.array_equal(actual[key], expected[key]):
            raise RuntimeError(f"trace changed {key} for split {split}")
    path, = root.rglob("kernel_details.csv")
    with path.open() as f:
        rows = list(csv.DictReader(f))
    name = "action_fa_950" if split == 1 else "split_attention_950"
    fa = [r for r in rows if name in r["Name"]]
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
    parser.add_argument("--splits", type=int, nargs="+", choices=SPLITS, default=list(SPLITS))
    parser.add_argument("--trace", action="store_true", help="collect separate frame 23 profiles")
    parser.add_argument("--new-first", action="store_true", help="reverse the order before rotation")
    args = parser.parse_args()
    if len(set(args.splits)) != len(args.splits):
        parser.error("supply distinct splits")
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

    torch.set_num_threads(8)
    torch.manual_seed(17)
    model = flash_rt.load_model(str(args.checkpoint), config="pi05", hardware="npu",
                                precision="bf16", use_fp8=False, action_horizon=50,
                                num_steps=10, num_views=2)
    base = model.pipeline
    pipes = {1: base}
    if type(base.wfast.get("action_fa_kernel")).__name__ != "ActionFA950":
        raise RuntimeError("expected the deployed 13-Cube action attention baseline")
    for s in args.splits:
        pipe = copy.copy(base)
        pipe._runners, pipe._lat, pipe.wfast = {}, [], dict(base.wfast)
        pipe.wfast["action_fa_kernel"] = Split(s)
        pipes[s] = pipe

    episode = json.loads((args.data / "episodes.jsonl").read_text().splitlines()[0])
    rows = pq.read_table(args.data / "episode_000000.parquet").to_pylist()
    assert len(rows) == episode["length"]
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
    outputs = {s: [] for s in pipes}
    records = []
    for phase in ("warmup", "timed"):
        for i, (obs, state, noise) in enumerate(frames):
            shift = i % len(labels)
            order = labels[shift:] + labels[:shift]
            row = dict(frame=i, first=order[0])
            for s in order:
                pipe = pipes[s]
                count = len(pipe._runners)
                pipe.set_prompt(prompt, state=state)
                if phase == "timed" and len(pipe._runners) != count:
                    raise RuntimeError("unexpected capture during timed measurement")
                if not Split.supports(50, 512 + pipe.current_prompt_len + 50):
                    raise RuntimeError("frame would use fallback attention")
                result = pipe.infer(obs, noise=noise)
                row[f"split{s}_ms"] = pipe._lat[-1]
                if phase == "warmup":
                    if not all(np.isfinite(v).all() for v in result.values()):
                        raise ValueError(f"non-finite split {s} frame {i}")
                    outputs[s].append({k: a.copy() for k, a in result.items()})
                elif any(a.tobytes() != outputs[s][i][k].tobytes() for k, a in result.items()):
                    raise RuntimeError(f"nondeterministic split {s} frame {i}")
            if phase == "timed":
                for s in args.splits:
                    ref, got = outputs[1][i]["actions"], outputs[s][i]["actions"]
                    row[f"split{s}_max_abs"] = float(np.max(np.abs(ref - got)))
                    row[f"split{s}_gripper_zero_crossings"] = int(((ref[:, 6] > 0) != (got[:, 6] > 0)).sum())
                records.append(row)
        print(phase, len(frames), flush=True)

    with (args.out / "frames.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    summary = dict(card=os.getenv("ASCEND_RT_VISIBLE_DEVICES"), device=torch.npu.get_device_name(0),
                   frames=len(frames), baseline=1, noise_seed=19, new_first=args.new_first,
                   warmup_matches_timed=True, variants={})
    stacked = {s: {k: np.stack([v[k] for v in values]) for k in ("raw_actions", "actions")}
               for s, values in outputs.items()}
    ref_ms = np.array([r["split1_ms"] for r in records])
    path = args.out / "summary.json"
    for s in pipes:
        samples = np.array([r[f"split{s}_ms"] for r in records])
        entry = dict(p50_ms=float(np.median(samples)), p95_ms=float(np.percentile(samples, 95)))
        if s != 1:
            entry.update(faster=int((samples < ref_ms).sum()), saved_p50_ms=float(np.median(ref_ms - samples)))
            for k in stacked[s]:
                entry[k] = errors(stacked[1][k], stacked[s][k], k == "actions")
        summary["variants"][str(s)] = entry
        print(s, entry, flush=True)
    path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    if args.trace:
        for s, pipe in pipes.items():
            profile = trace_one(args.out / f"split{s}" / "trace", pipe, prompt, frames[23], s, outputs[s][23])
            summary["variants"][str(s)]["profile"] = profile
            path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
            print(s, profile, flush=True)


if __name__ == "__main__":
    main()
