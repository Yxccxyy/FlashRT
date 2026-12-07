"""Compare QKV libraries directly, including rotated queries and unused KV tails."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch_npu  # noqa: F401

from flash_rt.npu.core.native_kernels import EncoderCV950


def load(path):
    os.environ["FLASHRT_NPU_LIBRARY_950"] = str(path.resolve(strict=True))
    return EncoderCV950()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.old.samefile(args.new):
        parser.error("Pass distinct reference and QKV-only libraries")
    torch.set_num_threads(4)
    torch.manual_seed(17)
    ops = [load(args.old), load(args.new)]
    weights = [torch.randn(10, 128, 256, 16).bfloat16().npu() for _ in range(17)]
    stream = torch.npu.Stream()
    torch.npu.synchronize()
    report = {}
    with torch.npu.stream(stream):
        start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
        for n in range(513, 769):
            x = torch.randn(n, 2048).bfloat16().npu()
            cos, sin = torch.randn(2, n, 256).npu().unbind()
            initial = torch.randn(2, n + 50, 256).bfloat16().npu()
            results = []
            for op in ops:
                cache = initial.clone()
                k, v = cache.unbind()
                q = op(x, weights[0], cos, sin, k, v)
                if not torch.equal(initial[:, n:].cpu().view(torch.int16), cache[:, n:].cpu().view(torch.int16)):
                    raise AssertionError(f"KV tail changed at {n}")
                results.append([t.cpu().view(torch.int16) for t in (q, k, v)])
            if not all(torch.equal(a, b) for a, b in zip(*results)):
                raise AssertionError(f"QKV mismatch at {n}")
            if n not in (560, 561, 664, 665, 666, 667, 668, 672, 673):
                continue
            graphs = []
            for op in ops:
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=stream):
                    for w in weights:
                        op(x, w, cos, sin, k, v)
                graphs.append(graph)
            samples = [[], []]
            for i in range(55):
                for j in (i % 2, 1 - i % 2):
                    start.record()
                    graphs[j].replay()
                    end.record()
                    stream.synchronize()
                    if i >= 5:
                        samples[j].append(start.elapsed_time(end) * 1000 / len(weights))
            report[n] = {key: dict(zip(("p10", "p50", "p90"), np.percentile(s, [10, 50, 90]).tolist()))
                         for key, s in zip(("old_us", "new_us"), samples)}
            print(n, *(round(np.median(s), 3) for s in samples), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(bitwise_equal=True, lengths=[513, 768], rows=report), indent=2) + "\n")


if __name__ == "__main__":
    main()
