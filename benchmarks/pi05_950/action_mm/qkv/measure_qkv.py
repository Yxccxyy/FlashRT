"""Compare CANN projection + rotary with fixed action QKV kernels on 18 layers."""
import argparse
import ctypes as C
import json
import os
from pathlib import Path

LIBRARY = Path(__file__).resolve().parents[2] / "runtime/action_qkv/bench.so"
VARIANTS = {f"{h}x{p}": (h, p) for h in (48, 64) for p in (128, 256, 512)}


class Candidate:
    def __init__(self, half, panel):
        if (half, panel) not in VARIANTS.values():
            raise ValueError("unsupported QKV tile")
        self.half, self.panel = half, panel
        self.library = C.CDLL(str(LIBRARY))
        self.launch = self.library.flashrt_qkv_rows
        self.launch.argtypes = [C.c_void_p] * 8 + [C.c_int] * 4
        self.launch.restype = C.c_int

    def __call__(self, x, packed, cos, sin, keys, values, prefix):
        import torch

        h = self.half
        shape = (10 * ((128 + h - 1) // h), 64, 2 * h, 16)
        if packed.shape != shape or packed.dtype != torch.bfloat16 or not packed.is_contiguous():
            raise ValueError(f"expected contiguous BF16 packed weights {shape}")
        q = x.new_empty((x.shape[0], 2048))
        rc = self.launch(torch.npu.current_stream(x.device).npu_stream,
                         *(t.data_ptr() for t in (x, packed, cos, sin, q, keys, values)),
                         prefix, h, self.panel, x.shape[0])
        if rc:
            raise RuntimeError(f"QKV launch ({h}, {self.panel}) returned {rc}")
        return q


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", choices=tuple(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--rounds", type=int, default=42)
    parser.add_argument("--seed", type=int, default=571)
    parser.add_argument("--prefix", type=int, default=666)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--profile", choices=("split", *VARIANTS), help="Launch five times for msprof")
    parser.add_argument("--chunk", type=int, choices=(10, 50), default=50)
    args = parser.parse_args()
    if args.rounds < 1 or args.prefix < 0 or len(set(args.variants)) != len(args.variants):
        parser.error("use a positive round count, nonnegative prefix and distinct variants")

    import numpy as np
    import torch
    import torch_npu
    from flash_rt.npu.core.native_kernels import DecoderRope950
    from flash_rt.npu.models.pi05.fast import pack_action_qkv_weight

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    rope = DecoderRope950()

    def split(x, w, cos, sin, keys, values, prefix):
        return rope(torch.nn.functional.linear(x, w), cos, sin, keys, values, prefix)

    names = [args.profile] if args.profile else ["split", *args.variants]
    cases = {k: split if k == "split" else Candidate(*VARIANTS[k]) for k in names}
    prefix = args.prefix
    capacity = prefix + args.chunk + 7
    # Independent halves catch implementations that assume repeated rotary factors.
    cos, sin = (torch.randn(capacity, 256).npu() for _ in range(2))
    x = torch.randn(args.chunk, 1024).bfloat16().npu()
    initial = [torch.randn(capacity, 256).bfloat16() for _ in range(2)]
    layers = 1 if args.profile else 18
    dense = [(torch.randn(2560, 1024) / 32).bfloat16() for _ in range(layers)]
    half = {k: VARIANTS[k][0] if k != "split" else 0 for k in names}
    weights = {h: [(pack_action_qkv_weight(w, h) if h else w).npu() for w in dense]
               for h in sorted(set(half.values()))}
    caches = {k: [(initial[0].npu(), initial[1].npu()) for _ in dense] for k in names}

    def run(name, layer):
        k, v = caches[name][layer]
        q = cases[name](x, weights[half[name]][layer], cos, sin, k, v, prefix)
        return q, k, v

    if args.profile:
        torch.npu.synchronize()
        for _ in range(5):
            run(args.profile, 0)
        torch.npu.synchronize()
        return

    graphs, outputs, failures = {}, {}, []
    samples = {k: [] for k in names}
    errors = {k: dict.fromkeys(("q", "k", "v"), 0) for k in args.variants}
    sources = [torch.randn(args.chunk, 1024).bfloat16().npu() for _ in range(len(names) + args.rounds)]
    torch.npu.synchronize()
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        for name in names:
            for _ in range(5):
                run(name, 0)
            graphs[name] = torch.npu.NPUGraph()
            with torch.npu.graph(graphs[name], stream=stream):
                outputs[name] = [run(name, layer) for layer in range(layers)]
        start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
        for i, src in enumerate(sources):
            x.copy_(src)
            j = i % len(names)
            for name in names[j:] + names[:j]:
                start.record()
                graphs[name].replay()
                end.record()
                stream.synchronize()
                if i >= len(names):
                    samples[name].append(start.elapsed_time(end) * 1000 / layers)
            for layer, ref in enumerate(outputs["split"]):
                expected = [t.cpu().view(torch.uint8) for t in ref]
                for cache, sentinel in zip(expected[1:], initial):
                    original = sentinel.view(torch.uint8)
                    if (not torch.equal(cache[:prefix], original[:prefix])
                            or not torch.equal(cache[prefix + args.chunk:], original[prefix + args.chunk:])):
                        raise AssertionError("reference overwrote the KV prefix or tail")
                for name in args.variants:
                    for key, a, t in zip(("q", "k", "v"), expected, outputs[name][layer]):
                        b = t.cpu().view(torch.uint8)
                        if not torch.equal(a, b):
                            errors[name][key] += 1
                            if len(failures) < 10:
                                failures.append(dict(variant=name, iteration=i, layer=layer, output=key,
                                                     differing_bytes=int((a != b).sum()),
                                                     first_row=int((a != b).nonzero()[0, 0])))

    def percentile(series, q):
        return {k: float(np.percentile(v, q)) for k, v in series.items()}

    saved = {k: np.subtract(samples["split"], samples[k]) for k in args.variants}
    result = dict(chunk=args.chunk, card=os.getenv("ASCEND_RT_VISIBLE_DEVICES"), device=torch.npu.get_device_name(0),
                  torch=torch.__version__, torch_npu=torch_npu.__version__, seed=args.seed,
                  layers=layers, prefix=prefix, capacity=capacity, warmup=len(names), rounds=args.rounds,
                  variants=args.variants, checked_triples_per_variant=layers * len(sources),
                  bitwise_equal=not failures, mismatch_counts=errors, examples=failures,
                  p50_us=percentile(samples, 50), p95_us=percentile(samples, 95),
                  paired_saved_p50_us=percentile(saved, 50), samples_us=samples)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "samples_us"}, indent=2))
    if failures:
        raise SystemExit("QKV outputs differ from the split kernels")


if __name__ == "__main__":
    main()
