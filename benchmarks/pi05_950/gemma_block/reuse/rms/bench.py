"""Interleave reference and candidate RMSNorm, output projection and full Gemma blocks."""
import argparse
import json
import os
from pathlib import Path
import random

import numpy as np
import torch
import torch_npu  # noqa: F401

from flash_rt.npu.core.native_kernels import EncoderCV950, EncoderNorm950, EncoderOut950


def rand(*shape):
    return torch.randn(*shape).bfloat16().npu()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(19)
    rng = random.Random(19)
    n = 666
    x, skip = rand(2, n, 2048)
    gamma = rand(2048)
    k, v = rand(2, n + 50, 256)
    cos, sin = torch.randn(2, n, 256).npu().unbind()
    w = rand(8, 128, 256, 16)
    q = rand(10, 128, 256, 16)
    gu = rand(64, 2, 128, 256, 16)
    down = rand(8, 1024, 256, 16)
    weights = [(w.clone(), q.clone(), gu.clone(), down.clone()) for _ in range(17)]
    stream = torch.npu.Stream()
    torch.npu.synchronize()
    with torch.npu.stream(stream):
        graphs, reference = {}, {}
        for name, lib in (("old", args.old), ("new", args.new)):
            os.environ["FLASHRT_NPU_LIBRARY_950"] = str(lib.resolve(strict=True))
            norm, out, mega = EncoderNorm950(), EncoderOut950(), EncoderCV950().gemma_block
            for stage, fn in (
                ("rms", lambda w, q, gu, down: norm(x, gamma)),
                ("out", lambda w, q, gu, down: out(x, w, skip, gamma)),
                ("mega", lambda w, q, gu, down: mega(x, gamma, q, cos, sin, k, v, w, gamma, gu, down)),
            ):
                y = fn(*weights[0])
                values = y if isinstance(y, tuple) else (y,)
                bits = [z.view(torch.int16).cpu().numpy().tobytes() for z in values]
                if reference.setdefault(stage, bits) != bits:
                    raise AssertionError((stage, name))
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=stream):
                    for inputs in weights:
                        fn(*inputs)
                graphs[name, stage] = graph
        start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
        samples = {key: [] for key in graphs}
        keys = list(graphs)
        for i in range(64):
            rng.shuffle(keys)
            for key in keys:
                start.record()
                graphs[key].replay()
                end.record()
                stream.synchronize()
                if i >= 4:
                    samples[key].append(start.elapsed_time(end) * 1000 / len(weights))
    result = dict(rows=n, warmup=4, rounds=60, launches=len(weights), bitwise_equal=True, us={})
    for (name, stage), values in samples.items():
        result["us"].setdefault(stage, {})[name] = dict(
            zip(("p10", "p50", "p90"), np.percentile(values, [10, 50, 90]).tolist()))
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
