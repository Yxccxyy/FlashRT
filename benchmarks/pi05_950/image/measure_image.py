"""Compare the original 950DT image path to native patch preparation and projection."""
import argparse
import json
from pathlib import Path
import statistics

import numpy as np
import torch
import torch_npu

from flash_rt.npu.core.image_950 import Image950


def measure(views, rounds, profile):
    weight = (torch.randn(1152, 3, 14, 14) / 24).npu()
    bias = torch.randn(1152).npu()
    pos = torch.randn(256, 1152).bfloat16().npu()
    native = Image950({
        "vision.embeddings.patch_embedding.weight": weight,
        "vision.embeddings.patch_embedding.bias": bias,
        "vision.embeddings.position_embedding.weight": pos,
    }, "vision")
    raw = torch.randint(256, (views, 224, 224, 3), dtype=torch.uint8).npu()
    imgs = torch.empty(views, 3, 224, 224, device=raw.device, dtype=torch.bfloat16)

    def reference(raw):
        imgs.copy_((raw.permute(0, 3, 1, 2).float() / 127.5 - 1).bfloat16())
        blocks = imgs.float().view(views, 3, 16, 14, 16, 14).permute(0, 2, 4, 1, 3, 5)
        x = blocks.reshape(-1, 588) @ weight.reshape(1152, 588).t()
        return (x + bias).reshape(views, 256, 1152).bfloat16() + pos

    if profile:
        torch.npu.synchronize()
        for _ in range(5):
            native(raw)
        torch.npu.synchronize()
        return {}

    stream = torch.npu.Stream()
    torch.npu.synchronize()
    graphs, outputs = [], []
    times = [[], []]
    with torch.npu.stream(stream):
        for run in (reference, native):
            run(raw)
            graphs.append(torch.npu.NPUGraph())
            with torch.npu.graph(graphs[-1], stream=stream):
                for _ in range(20):
                    result = run(raw)
                outputs.append(result)
        start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
        for i in range(rounds + 4):
            raw.copy_(torch.randint(256, raw.shape, dtype=torch.uint8))
            for k in (i % 2, 1 - i % 2):
                start.record()
                graphs[k].replay()
                end.record()
                stream.synchronize()
                if i >= 4:
                    times[k].append(start.elapsed_time(end) * 1000 / 20)
            a, b = (x.cpu().view(torch.int16) for x in outputs)
            if not torch.equal(a, b):
                raise ValueError(f"{(a != b).sum()} differences: {a[a!=b][:8]} vs {b[a!=b][:8]}")
    return dict(views=views, checked=rounds + 4, bitwise_equal=True,
                p50_us=list(map(statistics.median, times)),
                p95_us=[np.percentile(t, 95) for t in times], samples_us=times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", nargs="+", type=int, default=[2, 3])
    parser.add_argument("--rounds", type=int, default=32)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--profile", action="store_true", help="Launch five native pairs for msprof")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(402)
    result = [measure(v, args.rounds, args.profile) for v in args.views]
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    print([{k: v for k, v in row.items() if k != "samples_us"} for row in result])
