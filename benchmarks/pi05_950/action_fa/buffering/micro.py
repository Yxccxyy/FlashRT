"""Compare complete-query FA kernels, rotating execution order and checking BF16 bits."""
import argparse
import ctypes
import json
import os
from pathlib import Path

LIB = Path(__file__).resolve().parents[2] / "runtime/action_fa/buffering/bench.so"
DEFAULT = [f"{cores}x{slots}" for cores in (13, 25, 32) for slots in (2, 3, 4)]
CAPACITY = 768


class Buffered:
    """Benchmark-only adapter. Allocators must zero all rows beyond the live view."""

    def __init__(self, variant):
        self.cores, self.slots = map(int, variant.split("x"))
        self.launch = ctypes.CDLL(str(LIB)).flashrt_buffered
        self.launch.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3
        self.launch.restype = ctypes.c_int

    @staticmethod
    def supports(chunk, length):
        return chunk == 50 and 641 <= length <= CAPACITY

    def __call__(self, q, k, v):
        import torch

        n = len(k)
        if (not self.supports(len(q), n) or q.shape != (50, 2048) or q.device.type != "npu"
                or k.shape != (n, 256) or v.shape != k.shape
                or any(t.device != q.device or t.dtype != torch.bfloat16 or not t.is_contiguous()
                       for t in (q, k, v))
                or any(t.untyped_storage().nbytes() - t.storage_offset() * t.element_size()
                       < CAPACITY * 256 * t.element_size() for t in (k, v))):
            raise ValueError("expected BF16 Q and zero-padded KV buffers with 768 rows")
        out = torch.empty_like(q)
        rc = self.launch(torch.npu.current_stream(q.device).npu_stream,
                         *(x.data_ptr() for x in (q, k, v, out)), n, self.cores, self.slots)
        if rc:
            raise RuntimeError(f"flashrt_buffered rejected {self.cores}x{self.slots}, length {n} ({rc})")
        return out


def exact(expected, actual, label):
    import torch

    if expected.dtype != torch.bfloat16 or actual.dtype != expected.dtype or actual.shape != expected.shape:
        raise ValueError(f"{label} shape or dtype changed")
    x, y = expected.cpu(), actual.cpu()
    if not torch.isfinite(x).all():
        raise ValueError(f"{label} nonfinite reference")
    diff = x.view(torch.int16) != y.view(torch.int16)
    if diff.any():
        index = tuple(diff.nonzero()[0].tolist())
        raise AssertionError(f"{label} mismatches {int(diff.sum())}, first {index}: {x[index]} vs {y[index]}")


def measure(args, n):
    import numpy as np
    import torch
    from flash_rt.npu.core.native_kernels import ActionFA950

    torch.manual_seed(args.seed)
    layers = 1 if args.profile else args.layers
    names = [args.profile] if args.profile else ["base", *args.variants]
    ops = {s: ActionFA950() if s == "base" else Buffered(s) for s in names}
    q = torch.randn(layers, 50, 2048).bfloat16().npu()
    caches = torch.zeros(2, layers, CAPACITY, 256, dtype=torch.bfloat16)
    caches[:, :, :n] = torch.randn(2, layers, n, 256)
    k, v = caches.npu()[:, :, :n].unbind()

    def run(name):
        return [ops[name](*inputs) for inputs in zip(q, k, v)]

    torch.npu.synchronize()
    if args.profile:
        for _ in range(args.calls):
            run(args.profile)
        torch.npu.synchronize()
        return

    samples = {s: [] for s in names}
    graphs, outputs = {}, {}
    stream = torch.npu.Stream()
    warmup = len(names)
    with torch.npu.stream(stream):
        for s in names:
            run(s)
            graphs[s] = torch.npu.NPUGraph()
            with torch.npu.graph(graphs[s], stream=stream):
                outputs[s] = run(s)
        start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
        for i in range(warmup + args.rounds):
            q.copy_(torch.randn(*q.shape).bfloat16())
            for cache in (k, v):
                cache[:, -50:].copy_(torch.randn(layers, 50, 256).bfloat16())
            stream.synchronize()
            offset = i % len(names)
            for s in names[offset:] + names[:offset]:
                start.record()
                graphs[s].replay()
                end.record()
                stream.synchronize()
                if i >= warmup:
                    samples[s].append(start.elapsed_time(end) * 1000 / layers)
            host = {s: torch.stack([x.cpu() for x in outputs[s]]) for s in names}
            for s in args.variants:
                exact(host["base"], host[s], (s, n, i))
    return dict(length=n, warmup=warmup, bitwise_equal=True,
                checked_per_variant=(warmup + args.rounds) * q.numel(),
                p50_us={s: float(np.median(v)) for s, v in samples.items()},
                p95_us={s: float(np.percentile(v, 95)) for s, v in samples.items()},
                samples_us=samples)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lengths", type=int, nargs="+", default=[716])
    p.add_argument("--variants", nargs="+", default=DEFAULT)
    p.add_argument("--layers", type=int, default=18)
    p.add_argument("--rounds", type=int, default=24)
    p.add_argument("--seed", type=int, default=125)
    p.add_argument("--profile", help="launch only base or one CORESxSLOTS kernel for msprof")
    p.add_argument("--calls", type=int, default=5)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if (min(args.layers, args.rounds, args.calls) < 1 or "base" in args.variants
            or len(set(args.variants)) != len(args.variants)
            or not all(Buffered.supports(50, n) for n in args.lengths)
            or (args.profile and len(args.lengths) != 1)):
        p.error("expected unique candidates, positive counts, lengths 641..768 and one length for profiling")
    import torch
    import torch_npu

    torch.set_num_threads(4)
    results = []
    for n in args.lengths:
        row = measure(args, n)
        if args.profile:
            return
        results.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "samples_us"}, allow_nan=False), flush=True)
    if args.out:
        report = dict(card=os.getenv("ASCEND_RT_VISIBLE_DEVICES"), device=torch.npu.get_device_name(0),
                      torch=torch.__version__, torch_npu=torch_npu.__version__, seed=args.seed,
                      layers=args.layers, rounds=args.rounds, baseline="base", bitwise_equal=True, results=results)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
