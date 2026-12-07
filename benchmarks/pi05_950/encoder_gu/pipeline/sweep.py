"""Interleave 17-weight graph replays. Packed cases exclude conversion cost."""
import argparse
import ctypes as C
import json
import random
import numpy as np
import torch
import torch_npu  # noqa: F401

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("library")
p.add_argument("--rows", type=int, default=666)
p.add_argument("--modes", type=int, nargs="+", default=list(range(7)))
p.add_argument("--out", required=True)
args = p.parse_args()
torch.set_num_threads(4)
torch.manual_seed(19)
random.seed(19)
fn = C.CDLL(args.library).bench
fn.argtypes = [C.c_void_p] * 4 + [C.c_int] * 2
m = args.rows
x = torch.randn(m, 2048).bfloat16()
nz = torch.nn.functional.pad(x, (0, 0, 0, -m % 112)).view(-1, 112, 128, 16).transpose(1, 2).contiguous().npu()
x = x.npu()
w = torch.randn(2, 16384, 2048).mul_(2048 ** -0.5).bfloat16().npu()
weights = [w.clone() for _ in range(17)]
y = x.new_empty(m, 16384)
stream = torch.npu.Stream()
torch.npu.synchronize()


def launch(mode, weight):
    src = nz if mode in (5, 6) else x
    if fn(stream.npu_stream, src.data_ptr(), weight.data_ptr(), y.data_ptr(), m, mode):
        raise RuntimeError(mode)


with torch.npu.stream(stream):
    launch(0, w)
    ref = y.cpu().view(torch.int16)
    graphs = {}
    for mode in args.modes:
        launch(mode, w)
        if not torch.equal(ref, y.cpu().view(torch.int16)):
            raise AssertionError(mode)
        print(mode, 'bitwise equal', flush=True)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            for weight in weights:
                launch(mode, weight)
        graphs[mode] = graph
    times = {mode: [] for mode in args.modes}
    start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
    for _ in range(45):
        random.shuffle(args.modes)
        for mode in args.modes:
            start.record()
            graphs[mode].replay()
            end.record()
            stream.synchronize()
            times[mode].append(start.elapsed_time(end) * 1000 / len(weights))
    report = dict(rows=m, bitwise_equal=True, us={
        mode: dict(zip(('p10', 'p50', 'p90'), np.percentile(samples[5:], [10, 50, 90]).tolist()))
        for mode, samples in times.items()})
    print(report)
    with open(args.out, 'w') as f:
        json.dump(report, f, indent=2)
        f.write('\n')
