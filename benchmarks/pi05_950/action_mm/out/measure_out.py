"""Compare action O projections with CANN, rotating 18 layers and checking every output."""
import argparse
import ctypes as C
import json
import os
from pathlib import Path

LIBRARY = Path(__file__).resolve().parents[2] / "runtime/action_out/bench.so"
DEFAULTS = ["1x32x256", "2x64x256", "4x128x256", "8x256x256"]


def config(name):
    split, n, panel, *inner = map(int, name.split("x"))
    if len(inner) > 1:
        raise ValueError("expected SxNxP or SxNxPxI")
    if min(split, n, panel) < 1 or 1024 % n or 2048 % split:
        raise ValueError("expected positive split x N x panel, split dividing 2048 and N dividing 1024")
    return split, n, panel, inner[0] if inner else (64 if split == 8 else 128)


def pack(w, n):
    return w.reshape(1024 // n, n, 128, 16).transpose(1, 2).contiguous()


class Candidate:
    def __init__(self, split, n, panel, inner):
        self.params = split, n, panel, inner
        self.library = C.CDLL(str(LIBRARY))
        self.launch = self.library.flashrt_out_rows
        self.launch.argtypes = [C.c_void_p] * 5 + [C.c_int] * 5
        self.launch.restype = C.c_int

    def __call__(self, x, packed):
        import torch

        split, n, _, _ = self.params
        for t, shape in ((x, (x.shape[0], 2048)), (packed, (1024 // n, 128, n, 16))):
            if (t.shape != shape or t.dtype != torch.bfloat16 or not t.is_contiguous()
                    or t.device != x.device or t.device.type != "npu"):
                raise ValueError(f"expected contiguous BF16 NPU tensor {shape}")
        tmp = x.new_empty((split, x.shape[0], 1024), dtype=torch.float32) if split > 1 else None
        out = x.new_empty((x.shape[0], 1024))
        rc = self.launch(torch.npu.current_stream(x.device).npu_stream, x.data_ptr(), packed.data_ptr(),
                         tmp.data_ptr() if tmp is not None else None, out.data_ptr(), *self.params, x.shape[0])
        if rc:
            raise RuntimeError(f"O projection {self.params} returned {rc}")
        return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", metavar="SxNxP")
    parser.add_argument("--rounds", type=int, default=42)
    parser.add_argument("--seed", type=int, default=571)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--profile", help="Launch cann or one SxNxP variant five times for msprof")
    parser.add_argument("--chunk", type=int, choices=(10, 50), default=50)
    args = parser.parse_args()
    if args.variants is None:
        args.variants = DEFAULTS if args.chunk == 50 else [
            "1x32x256x64", "1x32x256x128", "1x32x256x256", "1x32x512x128",
            "1x32x1024x128", "1x64x256x128", "1x64x512x128"]
    names = [args.profile] if args.profile else ["cann", *args.variants]
    if args.rounds < 1 or len(set(names)) != len(names):
        parser.error("use a positive round count and distinct variants")
    try:
        configs = {k: config(k) for k in names if k != "cann"}
    except ValueError as exc:
        parser.error(f"invalid split x N x panel: {exc}")

    if args.chunk == 10 and any(cfg[0] != 1 for cfg in configs.values()):
        parser.error("split-K benchmark variants require --chunk 50")

    import numpy as np
    import torch
    import torch_npu

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    cases = {"cann": torch.nn.functional.linear, **{k: Candidate(*v) for k, v in configs.items()}}
    widths = {k: configs[k][1] if k != "cann" else 0 for k in names}
    layers = 1 if args.profile else 18
    x = torch.randn(args.chunk, 2048).bfloat16().npu()
    dense = [(torch.randn(1024, 2048) / 45.25).bfloat16() for _ in range(layers)]
    weights = {n: [(pack(w, n) if n else w).npu() for w in dense] for n in set(widths.values())}

    def run(name, layer):
        return cases[name](x, weights[widths[name]][layer])

    if args.profile:
        torch.npu.synchronize()
        for _ in range(5):
            run(args.profile, 0)
        torch.npu.synchronize()
        return

    graphs, outputs = {}, {}
    samples = {k: [] for k in names}
    errors = {k: dict(mismatched_outputs=0, differing_elements=0, max_abs=0.0) for k in configs}
    warmup = len(names)
    sources = [torch.randn(args.chunk, 2048).bfloat16().npu() for _ in range(warmup + args.rounds)]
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
                if i >= warmup:
                    samples[name].append(start.elapsed_time(end) * 1000 / layers)
            # Compare BF16 bits (including signed zero) outside the measured interval.
            for layer, ref in enumerate(outputs["cann"]):
                expected = ref.cpu()
                for name, err in errors.items():
                    actual = outputs[name][layer].cpu()
                    diff = actual.view(torch.int16) != expected.view(torch.int16)
                    count = int(diff.sum())
                    if count:
                        delta = float((actual.float() - expected.float()).abs().max())
                        if not np.isfinite(delta):
                            raise ValueError(f"non-finite output in {name} iteration {i} layer {layer}")
                        err["mismatched_outputs"] += 1
                        err["differing_elements"] += count
                        err["max_abs"] = max(err["max_abs"], delta)

    def percentile(series, q):
        return {k: float(np.percentile(v, q)) for k, v in series.items()}

    saved = {k: np.subtract(samples["cann"], samples[k]) for k in configs}
    result = dict(chunk=args.chunk, card=os.getenv("ASCEND_RT_VISIBLE_DEVICES"), device=torch.npu.get_device_name(0),
                  torch=torch.__version__, torch_npu=torch_npu.__version__, seed=args.seed,
                  layers=layers, warmup=warmup, rounds=args.rounds, variants=args.variants,
                  checked_outputs_per_variant=layers * len(sources),
                  bitwise_equal={k: not err["differing_elements"] for k, err in errors.items()},
                  errors=errors, p50_us=percentile(samples, 50), p95_us=percentile(samples, 95),
                  paired_saved_p50_us=percentile(saved, 50), samples_us=samples)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "samples_us"}, indent=2))


if __name__ == "__main__":
    main()
