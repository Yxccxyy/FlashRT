"""Compare ten-action MQA on 18 distinct layer caches with paired graph replays."""
import argparse
import json
import os
import random
from statistics import median

import torch
import torch_npu  # noqa: F401

from flash_rt.npu.core.native_kernels import ActionFA950
from flash_rt.npu.models.pi05.attention import fused_infer_attention


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extra", action="append", default=[], metavar="NAME=LIBRARY",
                        help="also compare a 950 library with the same ABI")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(19)
    rng = random.Random(19)
    libraries = {"native": ActionFA950(chunk=10)}
    for spec in args.extra:
        name, path = spec.split("=", 1)
        os.environ["FLASHRT_NPU_LIBRARY_950"] = path
        libraries[name] = ActionFA950(chunk=10)

    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        q = torch.randn(18, 10, 2048).bfloat16().npu()
        k, v = [torch.randn(18, 768, 256).bfloat16().npu() for _ in range(2)]
        fk, fv = k.clone(), v.clone()
        for x in (fk, fv):
            x[:, 672:682] = x[:, 666:676].clone()
            x[:, 682:] = 0
        for x in (k, v):
            x[:, 676:] = 0
        valid = torch.tensor(666, dtype=torch.int32, device=q.device)

        def cann(q, k, v):
            return fused_infer_attention(q, k[:676], v[:676], 8, 1)

        ops = {"cann": (cann, k, v)}
        for name, op in libraries.items():
            ops[name + "_exact"] = op.bind_padded(10, 676), k, v
            ops[name + "_fixed"] = op.bind_padded(10, 682, valid), fk, fv

        graphs = {}
        for name, (fn, keys, values) in ops.items():
            fn(q[0], keys[0], values[0])
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                y = [fn(*inputs) for inputs in zip(q, keys, values)]
            graph.replay()
            result = torch.stack(y).cpu().view(torch.int16)
            if name == "cann":
                reference = result
            elif not torch.equal(reference, result):
                raise AssertionError(name)
            graphs[name] = graph

        start, end = [torch.npu.Event(enable_timing=True) for _ in range(2)]
        times = {name: [] for name in ops}
        order = list(ops)
        for i in range(110):
            rng.shuffle(order)
            for name in order:
                start.record()
                graphs[name].replay()
                end.record()
                stream.synchronize()
                if i >= 10:
                    times[name].append(start.elapsed_time(end) * 1000 / 18)
        print(json.dumps({name: median(samples) for name, samples in times.items()}, indent=2))


if __name__ == "__main__":
    main()
