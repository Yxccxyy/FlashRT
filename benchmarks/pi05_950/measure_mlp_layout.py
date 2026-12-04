"""Probe BF16 weight layouts at the four LIBERO MLP shapes on Ascend 950DT."""
import csv
import sys

import numpy as np
import torch
import torch_npu

from flash_rt.npu.core.linear import NzBf16Weight


def measure(m, k, n):
    # Rotate through at least 256 MiB of weights to avoid a single hot L2 operand.
    count = max(4, (256 << 20) // (2 * k * n))
    x = torch.randn(m, k, device="npu", dtype=torch.bfloat16)
    weights = [torch.randn(n, k, device="npu", dtype=torch.bfloat16) for _ in range(count)]
    packed = [NzBf16Weight.bind(w) for w in weights]
    assert torch_npu.get_npu_format(packed[0].tensor) == 29
    def direct(i):
        return torch.nn.functional.linear(x, weights[i])

    def nz(i):
        return packed[i](x)

    diff = (direct(0).float() - nz(0).float()).abs().max().item()
    graphs = []
    stream = torch.npu.Stream()
    torch.npu.synchronize()
    with torch.npu.stream(stream):
        for fn in (direct, nz):
            fn(0)
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                for i in range(count):
                    fn(i)
            graphs.append(graph)
        start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
        samples = [[], []]
        for trial in range(34):
            for index in (trial % 2, 1 - trial % 2):
                start.record()
                graphs[index].replay()
                end.record()
                stream.synchronize()
                if trial >= 4:
                    samples[index].append(start.elapsed_time(end) * 1000 / count)
    return [m, k, n, count, *(round(float(np.median(s)), 3) for s in samples), diff]


if __name__ == "__main__":
    torch.manual_seed(17)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["M", "K", "N", "weights", "ND_us", "NZ_us", "first_max_abs"])
    for shape in [(666, 2048, 16384), (666, 16384, 2048),
                  (50, 1024, 8192), (50, 4096, 1024)]:
        writer.writerow(measure(*shape))
