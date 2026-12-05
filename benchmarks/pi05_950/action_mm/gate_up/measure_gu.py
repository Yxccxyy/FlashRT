"""Compare a fused action Gate/Up kernel with CANN BF16 linear and GeGLU."""
import argparse
import itertools
import json
import os
from pathlib import Path
import statistics
import sys

from ag_candidate import GateUp, pack


def baseline(x, combined):
    import torch.nn.functional as F
    import torch_npu
    gu = F.linear(x, combined)
    return torch_npu.npu_geglu(gu, dim=-1, approximate=1, activate_left=True)[0]


def difference(expected, actual, projection=None):
    """Compare BF16 bits on CPU. Fetch the original projections only on failure."""
    import torch
    if expected.shape != actual.shape or expected.dtype != actual.dtype:
        raise AssertionError("shape or dtype differs from reference")
    ref, got = expected.view(torch.int16), actual.view(torch.int16)
    mask = ref != got
    count = int(mask.sum())
    if not count:
        return None
    gu = projection() if projection is not None else None
    examples = []
    for row, col in mask.nonzero()[:5].tolist():
        example = dict(index=[row, col], expected=float(expected[row, col]),
                       actual=float(actual[row, col]), expected_bits=int(ref[row, col]) & 65535,
                       actual_bits=int(got[row, col]) & 65535)
        if gu is not None:
            example.update(gate=float(gu[row, col]), up=float(gu[row, col + expected.shape[1]]))
        examples.append(example)
    return dict(count=count, max_abs=float((expected.float() - actual.float()).abs().max()),
                examples=examples)


def replay(fn, x, weights):
    """Replay all 18 projections, retaining every output for bitwise comparison."""
    import torch
    torch.npu.synchronize()
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        for _ in range(5):
            fn(x, weights[0])
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            outputs = [fn(x, w) for w in weights]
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
    parser.add_argument("--early", type=int, choices=(0, 1), nargs="+", default=(0, 1))
    parser.add_argument("--reuse", type=int, choices=(0, 1), nargs="+", default=(0, 1))
    parser.add_argument("--trials", type=int, default=4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--out", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--profile", choices=("baseline", "gu", "serving"),
                      help="Five calls. Baseline launches two kernels per call.")
    mode.add_argument("--check-only", action="store_true", help="Skip timing and fail on mismatch")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    configs = list(itertools.product(args.early, args.reuse))
    if args.profile == "gu" and len(configs) != 1:
        parser.error("--profile gu requires one --early and one --reuse value")

    import torch
    import torch_npu
    from torch.nn.functional import linear

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)

    def weight():
        # Keep most Gate values within GELU's nonlinear region.
        return (torch.randn(8192, 1024) / 32).bfloat16()

    if args.profile:
        x = torch.randn(50, 1024).bfloat16().npu()
        if args.profile == "baseline":
            fn, w = baseline, weight().npu()
        else:
            from flash_rt.npu.core.native_kernels import ActionGU950
            fn = ActionGU950() if args.profile == "serving" else GateUp(*configs[0])
            w = pack(weight()).npu()
        torch.npu.synchronize()
        for _ in range(5):
            fn(x, w)
        torch.npu.synchronize()
        return

    scales = [(1., 4., 0.125, 32.)[i % 4] for i in range(args.trials)]
    layers = 0 if args.check_only else 18
    result = dict(card=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"), torch=torch.__version__,
                  torch_npu=torch_npu.__version__, seed=args.seed, trials=args.trials,
                  rows=50, k=1024, n=8192, layers=layers, input_scales=scales, cases=[])

    def save():
        if args.out:
            args.out.write_text(json.dumps(result, indent=2) + "\n")

    inputs = [(torch.randn(50, 1024) * scale).bfloat16().npu() for scale in scales]
    dense, panels = [], []
    for _ in range(max(layers, args.trials)):
        w = weight()
        dense.append(w.npu())
        panels.append(pack(w).npu())
    expected = [baseline(x, w).cpu() for x, w in zip(inputs, dense)]
    if layers:
        result["baseline_us"], reference = replay(baseline, inputs[0], dense[:layers])

    for early, reuse in configs:
        kernel = GateUp(early, reuse)
        errors = []
        case = dict(early=early, reuse=reuse, mismatches=errors)
        for i, (x, ref) in enumerate(zip(inputs, expected)):
            diff = difference(ref, kernel(x, panels[i]).cpu(), lambda: linear(x, dense[i]).cpu())
            if diff:
                errors.append(dict(trial=i, **diff))
        if layers:
            case["us"], outputs = replay(kernel, inputs[0], panels[:layers])
            for i, (ref, actual) in enumerate(zip(reference, outputs)):
                diff = difference(ref, actual, lambda: linear(inputs[0], dense[i]).cpu())
                if diff:
                    errors.append(dict(replay_layer=i, **diff))
        case["bitwise_equal"] = not errors
        result["cases"].append(case)
        save()
        print(f"early={early} reuse={reuse} mismatches={len(errors)} "
              f"median_us={case.get('us', {}).get('median_us')}", file=sys.stderr, flush=True)
    if layers:
        result["baseline_repeat_us"], repeat = replay(baseline, inputs[0], dense[:layers])
        if any(difference(a, b) for a, b in zip(reference, repeat)):
            raise RuntimeError("CANN reference changed between runs")
        save()
    print(json.dumps(result, indent=2))
    if args.check_only and any(not c["bitwise_equal"] for c in result["cases"]):
        raise SystemExit("Gate/Up differs from the CANN reference")


if __name__ == "__main__":
    main()
