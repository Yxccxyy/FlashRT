"""Time 18 separate weight sets per graph and check all three outputs after each replay."""
import argparse
import ctypes as C
import json
import os
from pathlib import Path

LIBRARY = Path(__file__).resolve().parents[2] / "runtime/ada_gu/bench.so"
VARIANTS = {f"{s}x{p}": (s, p) for s, depths in ((4, range(5)), (6, range(7))) for p in depths}
OUTPUTS = ("norm", "updated", "hidden")


class Candidate:
    def __init__(self, slots, preload):
        if (slots, preload) not in VARIANTS.values():
            raise ValueError("unsupported slots/preload combination")
        self.config = slots, preload
        self.library = C.CDLL(str(LIBRARY))
        self.launch = self.library.flashrt_ada_gu
        self.launch.argtypes = [C.c_void_p] * 10 + [C.c_int] * 2
        self.launch.restype = C.c_int

    def __call__(self, residual, branch, gate, gamma, shift, packed):
        import torch

        bf, fp = torch.bfloat16, torch.float32
        inputs = residual, branch, gate, gamma, shift, packed
        shapes = ((50, 1024), (50, 1024), (1024,), (1024,), (1024,), (32, 2, 64, 128, 16))
        for x, shape, dtype in zip(inputs, shapes, (fp, bf, bf, bf, fp, bf)):
            if (x.device.type != "npu" or x.device != residual.device or x.shape != shape
                    or x.dtype != dtype or not x.is_contiguous()):
                raise ValueError(f"expected contiguous {dtype} {shape} on {residual.device}")
        outputs = torch.empty_like(branch), torch.empty_like(residual), branch.new_empty((50, 4096))
        rc = self.launch(torch.npu.current_stream(residual.device).npu_stream,
                         *(x.data_ptr() for x in inputs + outputs), *self.config)
        if rc:
            raise RuntimeError(f"joint launch {self.config} returned {rc}")
        return outputs


def split_kernel():
    from flash_rt.npu.core.native_kernels import ActionGU950, GatedAdaRms950

    ada, gu = GatedAdaRms950(), ActionGU950()

    def split(residual, branch, gate, gamma, shift, packed):
        norm, updated = ada(residual, branch, gate, gamma, shift)
        return norm, updated, gu(norm, packed)

    return split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", choices=tuple(VARIANTS), default=list(VARIANTS),
                        help="slots x number of prefetched panels")
    parser.add_argument("--rounds", type=int, default=45)
    parser.add_argument("--seed", type=int, default=187)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--profile", choices=("split", *VARIANTS), help="Launch five times for msprof")
    args = parser.parse_args()
    if args.rounds < 1 or len(set(args.variants)) != len(args.variants):
        parser.error("use a positive round count and distinct variants")

    import numpy as np
    import torch
    import torch_npu

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)

    def layer():
        branch = torch.randn(50, 1024).bfloat16().npu()
        gate, gamma = (torch.randn(1024).bfloat16().npu() for _ in range(2))
        shift = torch.randn(1024).npu()
        packed = (torch.randn(32, 2, 64, 128, 16) / 32).bfloat16().npu()
        return branch, gate, gamma, shift, packed

    residual = torch.randn(50, 1024).npu()
    if args.profile:
        fn = split_kernel() if args.profile == "split" else Candidate(*VARIANTS[args.profile])
        inputs = layer()
        torch.npu.synchronize()
        for _ in range(5):
            fn(residual, *inputs)
        torch.npu.synchronize()
        return

    cases = {"split": split_kernel(), **{k: Candidate(*VARIANTS[k]) for k in args.variants}}
    names = list(cases)
    warmup = len(names)
    layers = [layer() for _ in range(18)]
    sources = [torch.randn(50, 1024).npu() for _ in range(warmup + args.rounds)]
    graphs, outputs, failures = {}, {}, []
    samples = {k: [] for k in cases}
    errors = {k: dict.fromkeys(OUTPUTS, 0) for k in args.variants}
    torch.npu.synchronize()
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        for name, fn in cases.items():
            for _ in range(5):
                fn(residual, *layers[0])
            graphs[name] = torch.npu.NPUGraph()
            with torch.npu.graph(graphs[name], stream=stream):
                outputs[name] = [fn(residual, *inputs) for inputs in layers]
        start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
        for i, src in enumerate(sources):
            # Change the input to expose stale reads. Rotate order to balance cache effects.
            residual.copy_(src)
            j = i % len(names)
            for name in names[j:] + names[:j]:
                start.record()
                graphs[name].replay()
                end.record()
                stream.synchronize()
                if i >= warmup:
                    samples[name].append(start.elapsed_time(end) * 1000 / len(layers))
            for idx, ref in enumerate(outputs["split"]):
                expected = [x.cpu().view(torch.uint8) for x in ref]
                for name in args.variants:
                    for key, a, b in zip(OUTPUTS, expected, outputs[name][idx]):
                        actual = b.cpu().view(torch.uint8)
                        if not torch.equal(a, actual):
                            errors[name][key] += 1
                            if len(failures) < 10:
                                failures.append(dict(variant=name, iteration=i, layer=idx, output=key,
                                                     differing_bytes=int((a != actual).sum())))

    saved = {k: np.subtract(samples["split"], samples[k]) for k in args.variants}

    def percentile(series, q):
        return {k: float(np.percentile(v, q)) for k, v in series.items()}

    result = dict(card=os.getenv("ASCEND_RT_VISIBLE_DEVICES"), device=torch.npu.get_device_name(0),
                  torch=torch.__version__, torch_npu=torch_npu.__version__, seed=args.seed,
                  layers=len(layers), warmup=warmup, rounds=args.rounds, variants=args.variants,
                  checked_triples_per_variant=len(layers) * len(sources), bitwise_equal=not failures,
                  mismatch_counts=errors, examples=failures, p50_us=percentile(samples, 50),
                  p95_us=percentile(samples, 95), paired_saved_p50_us=percentile(saved, 50),
                  samples_us=samples)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "samples_us"}, indent=2))
    if failures:
        raise SystemExit("Joint outputs differ from the split kernels")


if __name__ == "__main__":
    main()
