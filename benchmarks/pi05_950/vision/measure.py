"""Compare individual two-view SigLIP graph stages using rotating BF16 weights."""
import argparse
import ctypes
import json
from pathlib import Path

import numpy as np
import torch
import torch_npu

from flash_rt.npu.core.linear import NzBf16Weight, linear
from flash_rt.npu.models.pi05 import vision_950 as v


def make_case(op, kernel, layers):
    def rand(*shape):
        return torch.randn(*shape).bfloat16().npu()

    x = rand(512, dict(out=1280, fc2=4352).get(op, 1152))
    residual = rand(512, 1152)
    zero = torch.zeros_like(residual)
    lang = rand(154, 2048)
    refs, fused = [], []

    def norm(t, params):
        return torch_npu.npu_add_layer_norm(t, zero, *params, 1e-6)[0]

    for _ in range(layers):
        params = (rand(1152), rand(1152))
        if op == "norm":
            refs.append(lambda p=params: (norm(x, p),))
            fused.append(lambda p=params: (kernel.norm(x, p),))
            continue
        n, tile = dict(qkv=(3840, v.QKV_TILE), out=(1152, v.RESIDUAL_TILE),
                       fc1=(4352, v.FC1_TILE), fc2=(1152, v.RESIDUAL_TILE),
                       project=(2048, v.PROJECT_TILE))[op]
        w = (torch.randn(n, x.shape[1]) / x.shape[1]**0.5).bfloat16().npu()
        b = torch.randn(n).npu() if op == "project" else rand(n)
        pair = v.pack(w, b, tile)
        if op == "qkv":
            parts = [(NzBf16Weight.bind(a.contiguous()), c) for a, c in zip(w.chunk(3), b.chunk(3))]
            refs.append(lambda parts=parts: tuple(linear(x, a, c).view(2, 256, 1280) for a, c in parts))
            fused.append(lambda p=pair: kernel.qkv(x, p))
        elif op in ("out", "fc2"):
            original = (w, b.float()) if op == "out" else (NzBf16Weight.bind(w), b)

            def reference(original=original, params=params):
                updated = residual + linear(x, *original)
                return updated, norm(updated, params)

            refs.append(reference)
            fused.append(lambda p=pair, g=params: kernel.residual(x, p, residual, g))
        elif op == "fc1":
            weight = NzBf16Weight.bind(w)
            refs.append(lambda w=weight, b=b: (torch.nn.functional.gelu(linear(x, w, b), approximate="tanh"),))
            fused.append(lambda p=pair: (kernel.fc1(x, p),))
        else:
            refs.append(lambda w=w, b=b: (torch.cat((linear(x, w, b), lang)),))
            fused.append(lambda p=pair: (kernel.project(x, p, lang),))
    return x, refs, fused


def measure(op, kernel, args):
    x, refs, fused = make_case(op, kernel, args.layers)
    stream = torch.npu.Stream()
    torch.npu.synchronize()
    times = [[], []]
    differences = 0
    with torch.npu.stream(stream):
        graphs, outputs = [], []
        for calls in (refs, fused):
            for run in calls:
                run()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                outputs.append([t for run in calls for t in run()])
            graphs.append(graph)
        start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
        for i in range(args.rounds + 2):
            x.normal_()
            for k in (i % 2, 1 - i % 2):
                start.record()
                graphs[k].replay()
                end.record()
                stream.synchronize()
                if i >= 2:
                    times[k].append(start.elapsed_time(end) * 1000 / args.layers)
            for a, b in zip(*outputs, strict=True):
                differences += int(torch.count_nonzero(a.view(torch.int16) != b.view(torch.int16)))
    return dict(different_elements=differences, cann_us=float(np.median(times[0])),
                fused_us=float(np.median(times[1])), samples_us=times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, help="Optional standalone library built by build.sh")
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=16)
    parser.add_argument("--ops", nargs="+", default=["norm", "qkv", "out", "fc1", "fc2", "project"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if min(args.layers, args.rounds) < 1:
        parser.error("layers and rounds must be positive")
    torch.set_num_threads(4)
    torch.manual_seed(370)
    if args.library:
        kernel = v.Vision950.__new__(v.Vision950)
        kernel.bind(ctypes.CDLL(str(args.library.resolve())))
    else:
        kernel = v.Vision950()
    result = dict(layers=args.layers, rounds=args.rounds, device=torch.npu.get_device_name(0), stages={})
    for op in args.ops:
        row = measure(op, kernel, args)
        result["stages"][op] = row
        print(op, {k: v for k, v in row.items() if k != "samples_us"}, flush=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    if any(r["different_elements"] for r in result["stages"].values()):
        raise SystemExit("Outputs differ from CANN")


if __name__ == "__main__":
    main()
