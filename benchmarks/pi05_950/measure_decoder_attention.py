"""Sweep zero-copy query layouts for Pi0.5 bidirectional decoder attention."""
import argparse
import json
import os

import numpy as np
import torch
import torch_npu  # noqa: F401

from flash_rt.npu.models.pi05.attention import fused_infer_attention


HEADS = (1, 4, 8, 10, 16, 20, 25, 40)


def inputs(length, seed):
    generator = torch.Generator().manual_seed(seed)

    def rand(rows, cols):
        return torch.randn(rows, cols, generator=generator).bfloat16().npu()

    return rand(50, 2048), rand(length, 256), rand(length, 256)


def run(heads, q, k, v):
    # Every query attends to the same single K/V head, without a mask.
    grouped = q.view(400 // heads, heads * 256)
    return fused_infer_attention(grouped, k, v, heads, 1).view_as(q)


def check():
    trials = 0
    for length in range(714, 719):
        for seed in (17, 125, 257, 911):
            args = inputs(length, seed)
            expected = fused_infer_attention(*args, 8, 1).cpu().view(torch.int16)
            for heads in HEADS:
                actual = run(heads, *args).cpu().view(torch.int16)
                count = torch.count_nonzero(actual != expected).item()
                if count:
                    raise AssertionError(f"{length=} {seed=} {heads=} {count} BF16 bit mismatches")
            trials += 1
    return trials


def measure(args):
    # Rotate the starting layout and reverse the order to limit drift.
    calls = 32
    stream = torch.npu.Stream()
    torch.npu.synchronize()
    graphs = {}
    samples = {n: [] for n in HEADS}
    with torch.npu.stream(stream):
        for n in HEADS:
            for _ in range(4):
                run(n, *args)
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                for _ in range(calls):
                    run(n, *args)
            graphs[n] = graph
        start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
        for trial in range(36):
            offset = (trial // 2) % len(HEADS)
            order = HEADS[offset:] + HEADS[:offset]
            for n in reversed(order) if trial % 2 else order:
                start.record()
                graphs[n].replay()
                end.record()
                stream.synchronize()
                if trial >= 4:
                    samples[n].append(start.elapsed_time(end) * 1000 / calls)
    return {
        n: dict(zip(("p10", "p50", "p90"), np.percentile(values, [10, 50, 90]).tolist()))
        for n, values in samples.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-heads", type=int)
    parser.add_argument("--calls", type=int, default=5)
    opts = parser.parse_args()
    torch.set_num_threads(4)
    if opts.profile_heads is not None:
        if opts.profile_heads < 1 or 400 % opts.profile_heads or opts.calls < 1:
            parser.error("--profile-heads must be a positive divisor of 400 and --calls must be positive")
        args = inputs(716, 125)
        torch.npu.synchronize()
        for _ in range(opts.calls):
            run(opts.profile_heads, *args)
        torch.npu.synchronize()
        return

    trials = check()
    timings = measure(inputs(716, 125))
    print(json.dumps(dict(card=os.getenv("ASCEND_RT_VISIBLE_DEVICES"), torch=torch.__version__,
                          torch_npu=torch_npu.__version__, cann=os.getenv("ASCEND_HOME_PATH"),
                          kv_lengths_checked=list(range(714, 719)), trials_per_layout=trials,
                          bit_mismatches=0, timed_kv_length=716, original_heads=8,
                          calls_per_graph=32, measured_replays=32, us_by_heads=timings), indent=2))


if __name__ == "__main__":
    main()
