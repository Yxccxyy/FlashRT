"""Compare serial and grouped Pi0.5 dispatch with independent closed-loop clients.

Each client submits one request, waits for its Future and immediately submits
its next frame. Only the main thread touches the pipeline. Measure from submit
through Future.result(), including queueing, execution and client wakeup.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
from threading import Barrier
from time import perf_counter

import numpy as np

from benchmark import OUTPUTS, fcfs, infer, load


TIMEOUT_S = 30


class Serial:
    select = staticmethod(fcfs)

    def __init__(self, pipe):
        self.pipe = pipe

    def run(self, batch):
        request, = batch
        return [infer(self.pipe, request)]


def measure(scheduler, requests, clients, coalesce_ms=0.):
    from flash_rt.npu.models.pi05.scheduler import Pi05Queue

    queue = Pi05Queue(scheduler, coalesce_ms=coalesce_ms)
    start = Barrier(clients + 1, timeout=TIMEOUT_S)
    batches = Counter()

    def client(worker):
        records = []
        start.wait()
        for i in range(worker, len(requests), clients):
            arrival = perf_counter()
            result = queue.submit(requests[i]).result(timeout=TIMEOUT_S)
            records.append((i, worker, arrival, perf_counter(), result))
        return records

    with ThreadPoolExecutor(max_workers=clients) as pool:
        jobs = [pool.submit(client, i) for i in range(clients)]
        start.wait()
        served = 0
        while served < len(requests):
            count = queue.dispatch_once(timeout=0.1)
            if count:
                batches[count] += 1
                served += count
            else:
                # A failed producer will never submit the remaining frames.
                for job in jobs:
                    if job.done():
                        job.result()
                if all(job.done() for job in jobs):
                    raise RuntimeError("Clients stopped before all requests were served")
        records = sorted(row for job in jobs for row in job.result(timeout=TIMEOUT_S))

    if [r[0] for r in records] != list(range(len(requests))):
        raise AssertionError("Missing or duplicate request IDs")
    origin = min(r[2] for r in records)
    elapsed = max(r[3] for r in records) - origin
    rows = [dict(id=i, client=worker, arrival_ms=(arrival - origin) * 1000,
                 finish_ms=(finish - origin) * 1000, latency_ms=(finish - arrival) * 1000)
            for i, worker, arrival, finish, _ in records]
    p50, p95 = np.percentile([r["latency_ms"] for r in rows], [50, 95])
    summary = dict(requests=len(rows), throughput_rps=len(rows) / elapsed,
                   latency_ms=dict(p50=float(p50), p95=float(p95)),
                   batch_counts=dict(sorted(batches.items())))
    return summary, rows, [r[4] for r in records]


def compare(reference, candidate):
    for i, (a, b) in enumerate(zip(reference, candidate, strict=True)):
        for key in OUTPUTS:
            x, y = a[key], b[key]
            if (x.shape != y.shape or x.dtype != y.dtype or not np.isfinite(x).all()
                    or x.tobytes() != y.tobytes()):
                raise AssertionError(f"Request {i} differs or is nonfinite in {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "data", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--coalesce-ms", type=float, default=0., help="Grouped queue only")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    pipe, frames = load(args)
    from flash_rt.npu.models.pi05.scheduler import Pi05Request, Pi05Scheduler

    requests = [Pi05Request(prompt=prompt, state=state, obs=obs, noise=noise)
                for prompt, obs, state, noise in frames]
    schedulers = dict(fcfs=Serial(pipe), grouped=Pi05Scheduler(pipe, capacity=160))
    lib = Path(pipe._prefix_projection.library._name)
    windows = dict(fcfs=0., grouped=args.coalesce_ms)
    summary = dict(coalesce_ms=args.coalesce_ms, card=os.getenv("ASCEND_RT_VISIBLE_DEVICES"), frames=len(requests),
                   horizon=10, steps=10, seed=19, mode="fixed", mega=True, capacity=160,
                   library_sha256=hashlib.sha256(lib.read_bytes()).hexdigest(),
                   costs_ms=schedulers["grouped"].costs_ms, runs=[])
    for clients in (4, 5, 8):
        # Prime both queue paths before measuring each pair in both orders.
        for name, scheduler in schedulers.items():
            measure(scheduler, requests[:3 * clients], clients, windows[name])
        for order in (("fcfs", "grouped"), ("grouped", "fcfs")):
            run = dict(clients=clients, first=order[0])
            outputs = {}
            for name in order:
                run[name], rows, outputs[name] = measure(schedulers[name], requests, clients, windows[name])
                path = args.out / f"{clients}_{order[0]}_first_{name}.csv"
                with path.open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, rows[0].keys())
                    writer.writeheader()
                    writer.writerows(rows)
            compare(outputs["fcfs"], outputs["grouped"])
            run["bitwise_equal"] = True
            summary["runs"].append(run)
            (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            print(run, flush=True)


if __name__ == "__main__":
    main()
