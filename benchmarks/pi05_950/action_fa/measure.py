"""Time 50x8x256 bidirectional action attention with a different KV cache per layer."""
import argparse
import ctypes
import json
import os
from pathlib import Path

LIB = Path(__file__).resolve().parents[1] / "runtime/action_fa/bench.so"


class Candidate:
    def __init__(self, tile):
        self.m, self.n = map(int, tile.split("x"))
        self.launch = ctypes.CDLL(str(LIB)).flashrt_fa
        self.launch.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3
        self.launch.restype = ctypes.c_int

    def __call__(self, q, k, v):
        import torch

        out = torch.empty_like(q)
        rc = self.launch(torch.npu.current_stream().npu_stream,
                         *(x.data_ptr() for x in (q, k, v, out)), k.size(0), self.m, self.n)
        if rc:
            raise RuntimeError(f"flashrt_fa({k.size(0)}, {self.m}, {self.n}) returned {rc}")
        return out


def compare(stats, expected, actual, iteration):
    import torch

    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ValueError("wrong output shape or dtype")
    a, b = expected.float(), actual.float()
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError(f"non-finite output at iteration {iteration}")
    diff = expected.view(torch.int16) != actual.view(torch.int16)
    err = (a - b).abs()
    stats["elements"] += diff.numel()
    stats["differing_elements"] += int(diff.sum())
    stats["max_abs"] = max(stats["max_abs"], float(err.max()))
    stats["abs_sum"] += float(err.sum())
    stats["squared_error"] += float(err.square().sum())
    stats["squared_reference"] += float(a.square().sum())
    if diff.any() and "first_difference" not in stats:
        layer, row, col = diff.nonzero()[0].tolist()
        stats["first_difference"] = dict(iteration=iteration, layer=layer, row=row,
                                         head=col // 256, channel=col % 256,
                                         expected=float(a[layer, row, col]),
                                         actual=float(b[layer, row, col]))


def measure(args, length):
    import numpy as np
    import torch
    from flash_rt.npu.models.pi05.attention import fused_infer_attention

    def rand(*shape):
        return torch.randn(*shape).bfloat16()

    torch.manual_seed(args.seed)
    layers = 1 if args.profile else args.layers
    queries = rand(layers, 50, 2048).npu()
    keys, values = [rand(layers, length, 256).npu() for _ in range(2)]
    names = [args.profile] if args.profile else ["cann", *args.variants]
    ops = {name: Candidate(name) for name in names if name != "cann"}
    ops["cann"] = lambda q, k, v: fused_infer_attention(q, k, v, 8, 1)

    def run(name):
        return [ops[name](q, k, v) for q, k, v in zip(queries, keys, values)]

    torch.npu.synchronize()
    if args.profile:
        for _ in range(args.calls):
            run(args.profile)
        torch.npu.synchronize()
        return

    samples = {name: [] for name in names}
    errors = {name: dict(elements=0, differing_elements=0, max_abs=0., abs_sum=0.,
                         squared_error=0., squared_reference=0.) for name in args.variants}
    graphs, outputs = {}, {}
    stream = torch.npu.Stream()
    warmup = len(names)
    with torch.npu.stream(stream):
        for name in names:
            run(name)
            graphs[name] = torch.npu.NPUGraph()
            with torch.npu.graph(graphs[name], stream=stream):
                outputs[name] = run(name)
        start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
        for i in range(warmup + args.rounds):
            # Prefix stays fixed. Change every query and the 50 action KV rows.
            queries.copy_(rand(*queries.shape))
            for cache in (keys, values):
                suffix = cache[:, -50:]
                suffix.copy_(rand(*suffix.shape))
            stream.synchronize()
            offset = i % len(names)
            for name in names[offset:] + names[:offset]:
                start.record()
                graphs[name].replay()
                end.record()
                stream.synchronize()
                if i >= warmup:
                    samples[name].append(start.elapsed_time(end) * 1000 / layers)
            expected = torch.stack([t.cpu() for t in outputs["cann"]])
            for name in args.variants:
                compare(errors[name], expected, torch.stack([t.cpu() for t in outputs[name]]), i)

    for e in errors.values():
        e["bitwise_equal"] = e["differing_elements"] == 0
        e["different_fraction"] = e["differing_elements"] / e["elements"]
        e["mean_abs"] = e.pop("abs_sum") / e["elements"]
        e["relative_l2"] = (e.pop("squared_error") / e.pop("squared_reference")) ** 0.5
    return dict(length=length, warmup=warmup, errors=errors,
                bitwise_equal=all(e["bitwise_equal"] for e in errors.values()),
                p50_us={k: float(np.median(v)) for k, v in samples.items()},
                p95_us={k: float(np.percentile(v, 95)) for k, v in samples.items()},
                paired_saved_p50_us={k: float(np.median(np.subtract(samples["cann"], samples[k])))
                                     for k in args.variants}, samples_us=samples)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variants", nargs="+", default=["16x128", "32x128"])
    p.add_argument("--lengths", nargs="+", type=int, help="KV lengths, e.g. 639 640 641 767 768")
    p.add_argument("--layers", type=int, default=18)
    p.add_argument("--rounds", type=int, default=24)
    p.add_argument("--seed", type=int, default=125)
    p.add_argument("--profile", help="launch only cann or one MxN for msprof")
    p.add_argument("--calls", type=int, default=5, help="launches in profile mode")
    p.add_argument("--allow-mismatch", action="store_true", help="keep timings for nonexact variants")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    lengths = args.lengths or ([716] if args.profile else list(range(714, 719)))
    if min(lengths) < 1 or min(args.layers, args.rounds, args.calls) < 1:
        p.error("need KV length >= 1 and positive layers, rounds and calls")
    if args.profile and len(lengths) != 1:
        p.error("profile one length per invocation")
    if len(set(args.variants + ["cann"])) != len(args.variants) + 1:
        p.error("supply distinct candidate tiles")

    import torch
    import torch_npu

    torch.set_num_threads(4)
    results = []
    for length in lengths:
        row = measure(args, length)
        if args.profile:
            return
        results.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "samples_us"}), flush=True)
    exact = all(r["bitwise_equal"] for r in results)
    report = dict(card=os.getenv("ASCEND_RT_VISIBLE_DEVICES"), device=torch.npu.get_device_name(0),
                  torch=torch.__version__, torch_npu=torch_npu.__version__, seed=args.seed,
                  layers=args.layers, rounds=args.rounds, bitwise_equal=exact,
                  allow_mismatch=args.allow_mismatch, results=results)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not exact:
        msg = "BF16 mismatch against CANN. Timings for nonexact variants are diagnostic only."
        if not args.allow_mismatch:
            raise SystemExit(msg)
        print(msg)


if __name__ == "__main__":
    main()
