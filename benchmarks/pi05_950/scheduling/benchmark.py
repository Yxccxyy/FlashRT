"""Single-device Pi0.5 replay with deterministic inputs and timed request arrivals."""
import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter, sleep

import numpy as np


# Fixed-rate arrivals use scheduled timestamps even when the worker is busy.
# Bursts refill only after draining. Closed loops refill one slot per completion.
CASES = {**{f"burst{n}": ("burst", n) for n in (1, 2, 4, 5, 8)},
         "closed4": ("closed", 4), "closed5": ("closed", 5), "closed8": ("closed", 8),
         "interval25": ("interval", 25), "interval14": ("interval", 14),
         "interval10": ("interval", 10),
         "mixed8": ("burst", 8)}
OUTPUTS = ("raw_actions", "actions")


@dataclass(eq=False)
class Request:
    id: int
    arrival_ms: float
    deadline_ms: float
    prompt: str
    obs: dict
    state: np.ndarray
    noise: np.ndarray


def fcfs(ready, now_ms):
    return [ready[0]]


def edf(ready, now_ms):
    return [min(ready, key=lambda r: r.deadline_ms)]


def infer(pipe, request):
    pipe.set_prompt(request.prompt, state=request.state)
    return pipe.infer(request.obs, noise=request.noise)


def replay(case, frames, pipe, select=fcfs, *, run=None, clock=perf_counter, wait=sleep):
    mode, size = CASES[case]
    ready, rows, outputs = [], [], {}
    issued = 0

    def admit(count, arrival):
        nonlocal issued
        end = min(issued + count, len(frames))
        for i in range(issued, end):
            # Include the final partial burst and put its urgent requests last too.
            budget = (45 if i >= end - 2 else 150) if case == "mixed8" else 100
            ready.append(Request(i, arrival, arrival + budget, *frames[i]))
        issued = end

    origin = clock()

    def now():
        return (clock() - origin) * 1000

    if mode != "interval":
        admit(size, 0.)
    while len(rows) < len(frames):
        if mode == "interval":
            while not ready and now() < issued * size:
                wait(max(0., issued * size - now()) / 1000)
            while issued < len(frames) and issued * size <= now():
                admit(1, issued * size)
        batch = list(select(tuple(ready), now()))
        if not batch or (run is None and len(batch) != 1):
            raise ValueError("Expected a nonempty runnable batch")
        for req in batch:
            ready.remove(req)
        start = now()
        results = run(batch) if run is not None else [infer(pipe, batch[0])]
        finish = now()
        for req, output in zip(batch, results, strict=True):
            outputs[req.id] = output
            budget = round(req.deadline_ms - req.arrival_ms)
            rows.append(dict(id=req.id, batch_size=len(batch), arrival_ms=req.arrival_ms,
                             start_ms=start, finish_ms=finish, deadline_ms=req.deadline_ms,
                             budget_ms=budget, queue_ms=start - req.arrival_ms,
                             service_ms=finish - start, latency_ms=finish - req.arrival_ms,
                             missed=int(finish > req.deadline_ms)))
        if mode == "closed":
            admit(len(batch), finish)
        elif mode == "burst" and not ready:
            admit(size, finish)
    return rows, outputs


def stats(rows):
    result = dict(requests=len(rows), missed=sum(r["missed"] for r in rows))
    result["miss_rate"] = result["missed"] / len(rows)
    for key in ("latency_ms", "queue_ms", "service_ms"):
        p50, p95 = np.percentile([r[key] for r in rows], [50, 95])
        result[key] = dict(p50=float(p50), p95=float(p95))
    return result


def summarize(rows):
    batches = Counter(r["batch_size"] for r in rows)
    return dict(**stats(rows), batch_counts={str(n): count // n for n, count in sorted(batches.items())},
                throughput_rps=1000 * len(rows) / max(r["finish_ms"] for r in rows),
                by_budget_ms={str(b): stats([r for r in rows if r["budget_ms"] == b])
                              for b in sorted({r["budget_ms"] for r in rows})})


def save(out, case, rows, outputs, reference):
    # Compare by request ID, independently of dispatch order and outside timing.
    arrays = {}
    for key in OUTPUTS:
        values = [outputs[i][key] for i in range(len(rows))]
        if any(v.dtype != values[0].dtype or not np.isfinite(v).all() for v in values):
            raise AssertionError((case, key, "dtype changed or nonfinite output"))
        arrays[key] = np.stack(values)
    with (out / f"{case}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    np.savez(out / f"{case}.npz", **arrays)
    if reference is not None:
        with np.load(reference / f"{case}.npz") as expected:
            for key, actual in arrays.items():
                ref = expected[key]
                if actual.shape != ref.shape or actual.dtype != ref.dtype:
                    raise AssertionError((case, key, "shape or dtype mismatch"))
                for i, (a, b) in enumerate(zip(actual, ref)):
                    if a.tobytes() != b.tobytes():
                        raise AssertionError((case, key, "bit mismatch", i))


def load(args):
    os.environ.update(FLASHRT_NPU_FUSED_OPS="1", FLASHRT_PI05_STATE_PROMPT_MODE="fixed",
                      FLASH_RT_PALIGEMMA_TOKENIZER=str(args.checkpoint / "paligemma_tokenizer.model"))
    os.environ.setdefault("ARROW_USER_SIMD_LEVEL", "NONE")
    import pyarrow.parquet as pq
    import torch
    import flash_rt
    from flash_rt.datasets.libero import _decode_image

    torch.set_num_threads(8)
    torch.manual_seed(17)
    pipe = flash_rt.load_model(str(args.checkpoint), config="pi05", hardware="npu", precision="bf16",
                               use_fp8=False, action_horizon=10, num_steps=10, num_views=2).pipeline
    if (getattr(pipe._prefix_projection, "gemma_block", None) is None
            or sorted(pipe._fixed_runners) != [144, 160, 176, 192]
            or any(r._graph is None for r in pipe._fixed_runners.values())):
        raise RuntimeError("Expected Mega and four pre-captured prompt buckets")
    episode = json.loads((args.data / "episodes.jsonl").read_text().splitlines()[0])
    rows = pq.read_table(args.data / "episode_000000.parquet").to_pylist()
    if len(rows) != episode["length"]:
        raise ValueError("Incomplete episode")
    mean, std = (np.asarray(pipe.norm_stats["state"][k], np.float32) for k in ("mean", "std"))
    rng = np.random.default_rng(19)
    frames = [(episode["tasks"][0], {"images": [_decode_image(r[k]) for k in ("image", "wrist_image")]},
               (np.asarray(r["state"], np.float32) - mean) / (std + 1e-8),
               rng.standard_normal((10, 32), dtype=np.float32)) for r in rows]
    return pipe, frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path, help="Prior output directory for bitwise checks")
    parser.add_argument("--policy", default="fcfs", choices=("fcfs", "edf", "grouped"))
    parser.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    pipe, frames = load(args)
    select, run = (edf if args.policy == "edf" else fcfs), None
    if args.policy == "grouped":
        from flash_rt.npu.models.pi05.scheduler import Pi05Scheduler
        import torch
        before = torch.npu.memory_allocated()
        start = perf_counter()
        scheduler = Pi05Scheduler(pipe, capacity=160)
        setup_s = perf_counter() - start
        extra_mib = (torch.npu.memory_allocated() - before) / 2**20
        select, run = scheduler.select, scheduler.run
    lib = Path(pipe._prefix_projection.library._name)
    summary = dict(policy=args.policy, card=os.getenv("ASCEND_RT_VISIBLE_DEVICES"), frames=len(frames),
                   horizon=10, steps=10, seed=19, mega=True, mode="fixed",
                   library_sha256=hashlib.sha256(lib.read_bytes()).hexdigest(),
                   reference=str(args.reference) if args.reference else None, cases={})
    if args.policy == "grouped":
        summary.update(capacity=160, scheduler_setup_s=setup_s, extra_allocated_mib=extra_mib,
                       costs_ms=dict(scheduler.costs_ms))
    print("loaded", summary, flush=True)
    for i, frame in enumerate(frames):
        infer(pipe, Request(i, 0., 0., *frame))
    for case in args.cases:
        rows, outputs = replay(case, frames, pipe, select, run=run)
        save(args.out, case, rows, outputs, args.reference)
        report = summarize(rows)
        if args.reference:
            report["bitwise_equal"] = True
        summary["cases"][case] = report
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(case, report, flush=True)


if __name__ == "__main__":
    main()
