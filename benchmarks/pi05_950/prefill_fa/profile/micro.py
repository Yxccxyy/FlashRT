"""Compare Gemma prefix FA to CANN on 17 distinct layers, with identical BF16 inputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch_npu

from flash_rt.npu.models.pi05 import attention


def measure(length, native, cann, args):
    layers = 1 if args.profile else 17
    inputs = [tuple(torch.randn(length, d).bfloat16().npu() for d in (2048, 256, 256))
              for _ in range(layers)]
    ops = {"cann": cann, "native": native}

    def run(name):
        return [ops[name](q, k, v, 8, 1) for q, k, v in inputs]

    if args.profile:
        for _ in range(5):
            run(args.profile)
        torch.npu.synchronize()
        return

    graphs, outputs = {}, {}
    samples = {name: [] for name in ops}
    stream = torch.npu.Stream()
    torch.npu.synchronize()
    with torch.npu.stream(stream):
        for name in ops:
            run(name)
            graphs[name] = torch.npu.NPUGraph()
            with torch.npu.graph(graphs[name], stream=stream):
                outputs[name] = run(name)
        start, end = [torch.npu.Event(enable_timing=True) for _ in range(2)]
        for i in range(args.warmup + args.rounds):
            for name in (("cann", "native") if i % 2 == 0 else ("native", "cann")):
                start.record()
                graphs[name].replay()
                end.record()
                stream.synchronize()
                if i >= args.warmup:
                    samples[name].append(start.elapsed_time(end) * 1000 / layers)

    for i, (ref, actual) in enumerate(zip(outputs["cann"], outputs["native"])):
        a, b = ref.cpu(), actual.cpu()
        if (not torch.isfinite(a).all() or a.dtype != b.dtype
                or not torch.equal(a.view(torch.int16), b.view(torch.int16))):
            raise AssertionError(f"BF16 mismatch at length {length}, layer {i}")
    saved = np.array(samples["cann"]) - np.array(samples["native"])
    return dict(length=length, layers=layers, bitwise_equal=True,
                p50_us={k: float(np.median(v)) for k, v in samples.items()},
                p95_us={k: float(np.percentile(v, 95)) for k, v in samples.items()},
                paired_saved_p50_us=float(np.median(saved)), faster=int((saved > 0).sum()),
                samples_us=samples)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lengths", nargs="+", type=int, default=[666])
    p.add_argument("--rounds", type=int, default=60)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--seed", type=int, default=19)
    p.add_argument("--out", type=Path)
    p.add_argument("--profile", choices=["cann", "native"])
    args = p.parse_args()
    if (min(args.rounds, args.warmup) < 1 or any(not 513 <= n <= 768 for n in args.lengths)
            or (args.profile and len(args.lengths) != 1)):
        p.error("expected lengths 513..768, positive counts, one length for profiling")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    native, cann = attention.PrefillFA950(), attention.fused_infer_attention
    results = []
    with patch.object(attention, "fused_infer_attention", side_effect=AssertionError("unexpected fallback")):
        for n in args.lengths:
            row = measure(n, native, cann, args)
            if args.profile:
                return
            results.append(row)
            print({k: v for k, v in row.items() if k != "samples_us"}, flush=True)
    if args.out:
        report = dict(card=os.getenv("ASCEND_RT_VISIBLE_DEVICES"), device=torch.npu.get_device_name(0),
                      torch=torch.__version__, torch_npu=torch_npu.__version__, seed=args.seed,
                      library_sha256=hashlib.sha256(Path(native.library._name).read_bytes()).hexdigest(),
                      rounds=args.rounds, warmup=args.warmup, results=results)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
