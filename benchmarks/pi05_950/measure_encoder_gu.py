"""Check and time the 950DT encoder Gate/Up projections and BF16 tanh GeGLU."""
import argparse
import itertools
import json
import os
from pathlib import Path
import sys


def replay_us(torch, fn, inputs):
    # Each output is ~21 MiB at 666 rows. Keep the captured graph small.
    import numpy as np

    repeats = max(8, len(inputs))
    stream = torch.npu.Stream()
    torch.npu.synchronize()
    with torch.npu.stream(stream):
        for _ in range(4):
            fn(*inputs[0])
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            for i in range(repeats):
                fn(*inputs[i % len(inputs)])
        start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
        samples = []
        for _ in range(32):
            start.record()
            graph.replay()
            end.record()
            stream.synchronize()
            samples.append(start.elapsed_time(end) * 1000 / repeats)
    return dict(zip(("p10", "p50", "p90"), np.percentile(samples[2:], [10, 50, 90]).tolist()))


def compare(torch, expected, actual, gate, up, activated):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise AssertionError("mixed output shape or dtype differs from reference")
    bits = torch.int16
    diff = expected.view(bits) != actual.view(bits)
    count = int(diff.sum())
    if not count:
        return None
    # Include sign bits to distinguish signed zeros even when max_abs is zero.
    samples = []
    for row, col in diff.nonzero()[:8].tolist():
        pos = row, col
        samples.append(dict(row=row, col=col, gate=float(gate[pos]), up=float(up[pos]),
                            gelu=float(activated[pos]), expected=float(expected[pos]),
                            actual=float(actual[pos]), expected_bits=int(expected.view(bits)[pos]),
                            actual_bits=int(actual.view(bits)[pos])))
    return dict(count=count, max_abs=float((actual.float() - expected.float()).abs().max()),
                samples=samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", default=[666])
    parser.add_argument("--tile-m", type=int, nargs="+", default=[112])
    parser.add_argument("--blocks", type=int, nargs="+", default=[32])
    parser.add_argument("--reuse", type=int, choices=[0, 1], nargs="+", default=[1])
    parser.add_argument("--early", type=int, choices=[0, 1], nargs="+", default=[1])
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--layers", type=int, choices=[1, 17], default=1,
                        help="Cycle through separate copies of weights during replay")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--profile", choices=["gate", "up", "down", "gu", "baseline"])
    mode.add_argument("--check-only", action="store_true")
    parser.add_argument("--calls", type=int, default=5, help="Launches in profiling mode")
    parser.add_argument("--out", type=Path, help="Save JSON after each case")
    opts = parser.parse_args()
    if min(*opts.rows, *opts.tile_m, *opts.blocks, opts.trials, opts.calls) < 1:
        parser.error("shape, launch count and trials must be positive")
    configs = list(itertools.product(opts.tile_m, opts.blocks, opts.reuse, opts.early))
    if opts.profile and (len(opts.rows) != 1 or len(configs) != 1):
        parser.error("profile one shape and configuration at a time")

    import torch
    import torch_npu  # noqa: F401
    import torch.nn.functional as F

    torch.set_num_threads(4)
    torch.manual_seed(17)

    def rand(rows, cols, scale=1.0):
        return (torch.randn(rows, cols) * scale).bfloat16()

    # Scale to keep Gate samples inside the nonlinear part of GELU.
    gate = rand(16384, 2048, 2048 ** -0.5)
    up = rand(16384, 2048, 2048 ** -0.5)

    def baseline(x, wg, wu):
        g, u = F.linear(x, wg), F.linear(x, wu)
        return F.gelu(g, approximate="tanh") * u

    if opts.profile in (None, "gu"):
        from encoder_gu.candidate import EncoderGU950
        from flash_rt.npu.models.pi05.fast import encoder_gu_weight

        # Pack on CPU so msprof only sees the requested kernel.
        packed = encoder_gu_weight(gate, up).npu()

    if opts.profile:
        rows = opts.rows[0]
        if opts.profile == "down":
            fn, args = F.linear, (rand(rows, 16384).npu(), rand(2048, 16384).npu())
        else:
            x = rand(rows, 2048).npu()
            if opts.profile == "gu":
                fn, args = EncoderGU950(*configs[0]), (x, packed)
            elif opts.profile == "baseline":
                fn, args = baseline, (x, gate.npu(), up.npu())
            else:
                fn, args = F.linear, (x, (gate if opts.profile == "gate" else up).npu())
        torch.npu.synchronize()
        for _ in range(opts.calls):
            fn(*args)
        torch.npu.synchronize()
        return

    wg, wu = gate.npu(), up.npu()
    dense = [(wg, wu)]
    panels = [packed]
    if not opts.check_only:
        for _ in range(1, opts.layers):
            dense.append((wg.clone(), wu.clone()))
            panels.append(packed.clone())
    result = dict(layers=opts.layers, card=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"), seed=17,
                  trials=opts.trials, cases=[])
    for rows in opts.rows:
        inputs = [rand(rows, 2048).npu() for _ in range(opts.trials)]
        if not opts.check_only:
            ref_us = replay_us(torch, baseline, [(inputs[0], g, u) for g, u in dense])
        for tile_m, blocks, reuse, early in configs:
            case = dict(rows=rows, tile_m=tile_m, blocks=blocks, reuse=reuse, early=early)
            print("Checking", case, file=sys.stderr, flush=True)
            kernel = EncoderGU950(tile_m, blocks, reuse, early)
            mismatches = []
            for trial, x in enumerate(inputs):
                g, u = F.linear(x, wg), F.linear(x, wu)
                a = F.gelu(g, approximate="tanh")
                expected = a * u
                actual = kernel(x, packed)
                diff = compare(torch, expected.cpu(), actual.cpu(), g, u, a)
                if diff:
                    mismatches.append(dict(trial=trial, **diff))
            case.update(bitwise_equal=not mismatches, mismatches=mismatches)
            if not opts.check_only:
                timing = replay_us(torch, kernel, [(inputs[0], w) for w in panels])
                case.update(baseline_us=ref_us, gu_us=timing,
                            speedup=ref_us["p50"] / timing["p50"] if not mismatches else None)
            result["cases"].append(case)
            if opts.out:
                opts.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if any(not case["bitwise_equal"] for case in result["cases"]):
        raise SystemExit("Non-bitwise cases are diagnostic only")


if __name__ == "__main__":
    main()
