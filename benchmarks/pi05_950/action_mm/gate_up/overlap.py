"""Alternate 18-layer Gate/Up graphs against the installed ActionGU950."""
import argparse
import ctypes as C
import json
import os
from pathlib import Path

from ag_candidate import PACKED_SHAPE, pack
from measure_gu import difference

LIBRARY = Path(__file__).resolve().parents[2] / "runtime/action_gu/overlap.so"
INTERLEAVED = (32, 4, 2, 16, 128, 16)
VARIANTS = tuple(range(14))
ORDERED = {4, 5, 7, 8, 9, 10}


def interleave(packed):
    """Store Gate and Up together for each 256-wide K panel."""
    return packed.reshape(32, 2, 4, 16, 128, 16).transpose(1, 2).contiguous()


class Overlap:
    def __init__(self, variant):
        if variant not in VARIANTS:
            raise ValueError("unknown overlap variant")
        self.variant = variant
        self.shape = INTERLEAVED if variant in ORDERED else PACKED_SHAPE
        self.library = C.CDLL(str(LIBRARY))
        self.launch = self.library.flashrt_overlap
        self.launch.argtypes = [C.c_void_p] * 4 + [C.c_int]
        self.launch.restype = C.c_int

    def __call__(self, x, w):
        import torch
        if (x.shape != (50, 1024) or x.device.type != "npu"
                or x.dtype != torch.bfloat16 or not x.is_contiguous()):
            raise ValueError("expected contiguous BF16 NPU input [50,1024]")
        if (w.shape != self.shape or w.device != x.device
                or w.dtype != x.dtype or not w.is_contiguous()):
            raise ValueError(f"expected packed weights {self.shape}")
        out = x.new_empty((50, 4096))
        rc = self.launch(torch.npu.current_stream(x.device).npu_stream, x.data_ptr(),
                         w.data_ptr(), out.data_ptr(), self.variant)
        if rc:
            raise RuntimeError(f"overlap variant {self.variant} returned {rc}")
        return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", type=int, choices=VARIANTS, nargs="+", default=VARIANTS)
    parser.add_argument("--rounds", type=int, default=49)
    parser.add_argument("--seed", type=int, default=187)
    parser.add_argument("--profile", type=int, choices=(-1,) + VARIANTS,
                        help="Launch the selected kernel five times (-1 selects ActionGU950)")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.rounds < 1 or len(set(args.variants)) != len(args.variants):
        parser.error("use a positive round count and distinct variants")

    import numpy as np
    import torch
    import torch_npu  # noqa: F401
    from flash_rt.npu.core.native_kernels import ActionGU950

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)

    def weights():
        return pack((torch.randn(8192, 1024) / 32).bfloat16())

    if args.profile is not None:
        fn = ActionGU950() if args.profile == -1 else Overlap(args.profile)
        w = weights()
        w = (interleave(w) if args.profile in ORDERED else w).npu()
        x = torch.randn(50, 1024).bfloat16().npu()
        torch.npu.synchronize()
        for _ in range(5):
            fn(x, w)
        torch.npu.synchronize()
        return

    host = [weights() for _ in range(18)]
    original = [w.npu() for w in host]
    alternate = [interleave(w).npu() for w in host] if ORDERED.intersection(args.variants) else []
    cases = {"serving": (ActionGU950(), original)}
    for v in args.variants:
        cases[str(v)] = (Overlap(v), alternate if v in ORDERED else original)
    names = list(cases)
    warmup = len(names)
    sources = [torch.randn(50, 1024).bfloat16().npu() for _ in range(args.rounds + warmup)]
    x = sources[0].clone()
    stream = torch.npu.Stream()
    graphs, outputs = {}, {}
    samples = {name: [] for name in names}
    failures = {name: 0 for name in names}
    examples = []
    torch.npu.synchronize()
    with torch.npu.stream(stream):
        for name, (fn, panels) in cases.items():
            for _ in range(5):
                fn(x, panels[0])
            graphs[name] = torch.npu.NPUGraph()
            with torch.npu.graph(graphs[name], stream=stream):
                outputs[name] = [fn(x, w) for w in panels]
        start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
        for i, src in enumerate(sources):
            x.copy_(src)
            # Each complete cycle puts every graph in each position once.
            cycle, j = divmod(i, len(names))
            order = names[j:] + names[:j]
            if cycle % 2:
                order.reverse()
            for name in order:
                start.record()
                graphs[name].replay()
                end.record()
                stream.synchronize()
                if i >= warmup:
                    samples[name].append(start.elapsed_time(end) * 1000 / len(host))
            for layer, ref in enumerate(outputs["serving"]):
                expected = ref.cpu()
                for name in names[1:]:
                    actual = outputs[name][layer].cpu()
                    if not torch.equal(expected.view(torch.int16), actual.view(torch.int16)):
                        failures[name] += 1
                        if failures[name] <= 2:
                            examples.append(dict(variant=name, iteration=i, layer=layer,
                                                 **difference(expected, actual)))

    saved = {name: [base - candidate for base, candidate in zip(samples["serving"], values)]
             for name, values in samples.items() if name != "serving"}

    def p50(series):
        return {name: float(np.median(values)) for name, values in series.items()}

    result = dict(card=os.getenv("ASCEND_RT_VISIBLE_DEVICES"), seed=args.seed,
                  variants=list(args.variants), layers=len(host), warmup=warmup,
                  rounds=args.rounds, checked_outputs_per_variant=len(host) * len(sources),
                  bitwise_equal=not any(failures.values()), mismatch_counts=failures,
                  examples=examples, samples_us=samples, p50_us=p50(samples),
                  paired_saved_us=saved, paired_saved_p50_us=p50(saved))
    text = json.dumps(result, indent=2)
    if args.out:
        args.out.write_text(text + "\n")
    print(text)
    if not result["bitwise_equal"]:
        raise SystemExit("At least one variant differs from ActionGU950")


if __name__ == "__main__":
    main()
