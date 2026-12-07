"""Compare Split-KV variants with the deployed unsplit action attention."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from measure import compare

LIB = HERE.parents[1] / "runtime/action_fa/split/bench.so"
# -2 identifies the order-preserving two-way pipeline.
SPLITS = (2, 3, 6, -2)


class Split:
    """One workspace per serial replay stream, reused by all layers."""

    def __init__(self, splits):
        import torch
        if splits not in SPLITS:
            raise ValueError(splits)
        self.splits = splits
        self.scratch = torch.empty((abs(splits), 400, 272), device="npu", dtype=torch.float32)
        self.fn = ctypes.CDLL(str(LIB)).flashrt_split
        self.fn.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 2
        self.fn.restype = ctypes.c_int

    @staticmethod
    def supports(chunk, length):
        return chunk == 50 and 641 <= length <= 768

    def __call__(self, q, k, v):
        import torch
        n = len(k)
        if (q.shape != (50, 2048) or k.shape != (n, 256) or v.shape != k.shape
                or not self.supports(len(q), n)
                or any(t.device != self.scratch.device or t.dtype != torch.bfloat16
                       or not t.is_contiguous() for t in (q, k, v))):
            raise ValueError("unexpected action attention inputs")
        out = torch.empty_like(q)
        rc = self.fn(torch.npu.current_stream(q.device).npu_stream,
                     *(x.data_ptr() for x in (q, k, v, out, self.scratch)), n, self.splits)
        if rc:
            raise RuntimeError(f"flashrt_split({n}, {self.splits}) returned {rc}")
        return out


def metrics(a, b):
    import numpy as np
    delta = b - a
    return dict(max_abs=float(np.abs(delta).max()), mean_abs=float(np.abs(delta).mean()),
                relative_l2=float(np.linalg.norm(delta) / np.linalg.norm(a)))


def measure(args, n):
    import numpy as np
    import torch
    from flash_rt.npu.core.native_kernels import ActionFA950

    torch.manual_seed(args.seed)
    layers = 1 if args.profile else args.layers
    names = [args.profile] if args.profile else [1] + args.splits
    ops = {s: Split(s) if s != 1 else ActionFA950() for s in names}

    def rand(*shape):
        return torch.randn(*shape).bfloat16()

    q = rand(layers, 50, 2048).npu()
    k, v = (rand(layers, n, 256).npu() for _ in range(2))

    def run(s):
        return [ops[s](*t) for t in zip(q, k, v)]

    torch.npu.synchronize()
    if args.profile:
        for _ in range(args.calls):
            run(args.profile)
        torch.npu.synchronize()
        return

    samples = {s: [] for s in names}
    errors = {s: dict(elements=0, differing_elements=0, max_abs=0., abs_sum=0.,
                      squared_error=0., squared_reference=0.) for s in args.splits}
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
            q.copy_(rand(*q.shape))
            for cache in (k, v):
                suffix = cache[:, -50:]
                suffix.copy_(rand(*suffix.shape))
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
            for s in args.splits:
                compare(errors[s], host[1], host[s], i)
            if i == 0:
                # Independent CPU FP32 reference, outside timed replays.
                count = min(3, layers)
                qq, kk, vv = (x[:count].cpu().float() for x in (q, k, v))
                ref = torch.nn.functional.scaled_dot_product_attention(
                    qq.reshape(count, 400, 256), kk, vv).reshape(count, 50, 2048).numpy()
                fp32 = {s: metrics(ref, host[s][:count].float().numpy()) for s in names}

    for e in errors.values():
        e["bitwise_equal"] = e["differing_elements"] == 0
        e["different_fraction"] = e["differing_elements"] / e["elements"]
        e["mean_abs"] = e.pop("abs_sum") / e["elements"]
        e["relative_l2"] = (e.pop("squared_error") / e.pop("squared_reference")) ** 0.5
    return dict(length=n, warmup=warmup, errors_vs_unsplit=errors,
                fp32_reference_layers=count, errors_vs_fp32=fp32,
                p50_us={s: float(np.median(v)) for s, v in samples.items()},
                p95_us={s: float(np.percentile(v, 95)) for s, v in samples.items()},
                samples_us=samples)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lengths", type=int, nargs="+", default=[716])
    p.add_argument("--splits", type=int, choices=SPLITS, nargs="+", default=list(SPLITS))
    p.add_argument("--layers", type=int, default=18)
    p.add_argument("--rounds", type=int, default=24)
    p.add_argument("--seed", type=int, default=125)
    p.add_argument("--profile", type=int, choices=(1, *SPLITS), help="launch one variant only")
    p.add_argument("--calls", type=int, default=5)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if (min(args.layers, args.rounds, args.calls) < 1 or len(set(args.splits)) != len(args.splits)
            or not all(Split.supports(50, n) for n in args.lengths)
            or (args.profile and len(args.lengths) != 1)):
        p.error("expected unique splits, positive counts, lengths 641..768 and one length for profiling")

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
                      layers=args.layers, rounds=args.rounds, baseline=1, results=results)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
