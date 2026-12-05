"""Compare 950DT Down templates with BF16 CANN linear at [50,4096,1024]."""
import argparse
import itertools
import json
import os
from pathlib import Path
import statistics
import sys

from action_down_candidate import Down, SPLITS, pack


def difference(expected, actual):
    """Compare CPU tensors bitwise, including signed zeros."""
    import torch
    if expected.shape != actual.shape or expected.dtype != actual.dtype:
        raise AssertionError("shape or dtype differs from reference")
    mask = expected.view(torch.int16) != actual.view(torch.int16)
    count = int(mask.sum())
    if not count:
        return None
    row, col = mask.nonzero()[0].tolist()
    return dict(count=count, max_abs=float((expected.float() - actual.float()).abs().max()),
                first=[row, col], expected=float(expected[row, col]), actual=float(actual[row, col]))


def replay(fn, x, weights):
    """Time 18 distinct weights in one graph, then inspect all replay outputs."""
    import torch
    torch.npu.synchronize()
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        for _ in range(5):
            fn(x, weights[0])
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            outputs = [fn(x, weight) for weight in weights]
        start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
        samples = []
        for _ in range(35):
            start.record()
            graph.replay()
            end.record()
            stream.synchronize()
            samples.append(start.elapsed_time(end) * 1000 / len(weights))
        host = [y.cpu() for y in outputs]
    samples = samples[5:]
    return dict(median_us=statistics.median(samples), samples_us=samples), host


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=int, choices=SPLITS, nargs="+", default=SPLITS)
    parser.add_argument("--dynamic", type=int, choices=(0, 1), nargs="+", default=(0, 1))
    parser.add_argument("--trials", type=int, default=4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--out", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--profile", action="store_true", help="Launch one configuration five times")
    mode.add_argument("--check-only", action="store_true", help="Skip graph timing and fail on any mismatch")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    configs = list(itertools.product(args.splits, args.dynamic))
    if args.profile and len(configs) != 1:
        parser.error("--profile requires one --splits and one --dynamic value")

    import torch
    import torch_npu  # noqa: F401
    from torch.nn.functional import linear

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)

    def rand(rows):
        return torch.randn(rows, 4096).bfloat16()

    if args.profile:
        splits, dynamic = configs[0]
        kernel = Down(splits, dynamic)
        # CPU packing keeps layout conversion out of msprof.
        x, w = rand(50).npu(), pack(rand(1024), splits).npu()
        torch.npu.synchronize()
        for _ in range(5):
            kernel(x, w)
        torch.npu.synchronize()
        return

    result = dict(card=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"), torch=torch.__version__,
                  torch_npu=torch_npu.__version__, seed=args.seed, trials=args.trials,
                  rows=50, k=4096, n=1024, layers=0 if args.check_only else 18, cases=[])

    def save():
        if args.out:
            args.out.write_text(json.dumps(result, indent=2) + "\n")

    inputs = [rand(50).npu() for _ in range(args.trials)]
    # Each parity trial uses its own weight. Timing rotates through 18 layers.
    host = [rand(1024) for _ in range(max(args.trials, result["layers"]))]
    dense = [w.npu() for w in host]
    expected = [linear(x, w).cpu() for x, w in zip(inputs, dense)]
    if not args.check_only:
        result["baseline_us"], reference = replay(linear, inputs[0], dense[:18])

    last_split = None
    for splits, dynamic in configs:
        if splits != last_split:
            panels = [pack(w, splits).npu() for w in host]
            last_split = splits
        kernel = Down(splits, dynamic)
        mismatches = []
        case = dict(splits=splits, dynamic=dynamic, mismatches=mismatches)
        for trial, (x, w, ref) in enumerate(zip(inputs, panels, expected)):
            diff = difference(ref, kernel(x, w).cpu())
            if diff:
                mismatches.append(dict(trial=trial, **diff))
        if not args.check_only:
            case["us"], outputs = replay(kernel, inputs[0], panels[:18])
            for layer, (ref, actual) in enumerate(zip(reference, outputs)):
                diff = difference(ref, actual)
                if diff:
                    mismatches.append(dict(replay_layer=layer, **diff))
        case["bitwise_equal"] = not mismatches
        result["cases"].append(case)
        save()
        print(f"splits={splits} dynamic={dynamic} mismatches={len(mismatches)} "
              f"median_us={case.get('us', {}).get('median_us')}", file=sys.stderr, flush=True)

    if not args.check_only:
        result["baseline_repeat_us"], repeat = replay(linear, inputs[0], dense[:18])
        if any(difference(a, b) for a, b in zip(reference, repeat)):
            raise RuntimeError("CANN reference changed between runs")
        save()
    print(json.dumps(result, indent=2))
    if args.check_only and any(not c["bitwise_equal"] for c in result["cases"]):
        raise SystemExit("Down differs from the CANN reference")


if __name__ == "__main__":
    main()
