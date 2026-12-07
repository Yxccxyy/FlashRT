"""Measure the O projection with residual preparation before or after Cube."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch_npu  # noqa: F401
from flash_rt.npu.core.native_kernels import EncoderOut950


def load(path):
    os.environ["FLASHRT_NPU_LIBRARY_950"] = str(path)
    return EncoderOut950()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(19)
    ops = [load(args.old), load(args.new)]
    w = torch.randn(8, 128, 256, 16).mul_(2048 ** -0.5).bfloat16().npu()
    weights = [w.clone() for _ in range(17)]
    gamma = torch.randn(2048).bfloat16().npu()
    stream = torch.npu.Stream()
    torch.npu.synchronize()
    report = {}
    with torch.npu.stream(stream):
        start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
        for n in (513, 576, 577, 640, 641, 666, 704, 705, 768, 769, 899, 1024):
            x, r = torch.randn(2, n, 2048).bfloat16().npu().unbind()
            a, b = [op(x, w, r, gamma) for op in ops]
            for ref, actual in zip(a, b):
                if not torch.equal(ref.cpu().view(torch.int16), actual.cpu().view(torch.int16)):
                    raise AssertionError(n)
            graphs = []
            for op in ops:
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=stream):
                    for weight in weights:
                        op(x, weight, r, gamma)
                graphs.append(graph)
            samples = [[], []]
            for i in range(44):
                for j in (i % 2, 1 - i % 2):
                    start.record()
                    graphs[j].replay()
                    end.record()
                    stream.synchronize()
                    if i >= 4:
                        samples[j].append(start.elapsed_time(end) * 1000 / len(weights))
            report[n] = {key: dict(zip(('p10','p50','p90'), np.percentile(s, [10,50,90]).tolist()))
                         for key, s in zip(('old_us','new_us'), samples)}
            print(n, *(round(np.median(s), 3) for s in samples), flush=True)
    args.out.write_text(json.dumps(dict(bitwise_equal=True, rows=report), indent=2)+'\n')


if __name__ == '__main__':
    main()
