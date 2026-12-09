"""Compare mixed-length groups with independent fixed-bucket M=10 inference."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from benchmark import load
from flash_rt.npu.models.pi05.scheduler import Pi05Request, Pi05Scheduler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    pipe, frames = load(args)
    # Force exact token counts on both paths, including all four bucket edges.
    tokens = pipe._tokenize(frames[0][0], frames[0][2])
    pipe._tokenize = lambda prompt, state: (list(tokens) * 2)[:int(prompt)]
    lengths = (1, 144, 145, 160, 161, 176, 177, 192, 154, 154)
    requests = [Pi05Request(str(n), state, obs, noise)
                for n, (_, obs, state, noise) in zip(lengths, frames)]
    refs = []
    for req in requests:
        pipe.set_prompt(req.prompt, state=req.state)
        refs.append(pipe.infer(req.obs, noise=req.noise))
    print("Serial reference ready", flush=True)
    start = perf_counter()
    before = torch.npu.memory_allocated()
    scheduler = Pi05Scheduler(pipe)
    print("setup_s", perf_counter() - start, "extra_allocated_MiB",
          (torch.npu.memory_allocated() - before) / 2**20, "costs_ms", scheduler.costs_ms, flush=True)
    saved = []
    for indices in ([0, 1, 2, 3, 4], [7, 6], [5, 4, 3], [9, 8, 7, 6], [0],
                    [7, 0, 5, 2, 1], [8, 8], [1, 2, 3, 4, 0]):
        outputs = scheduler.run([requests[i] for i in indices])
        saved.extend(zip(indices, outputs, strict=True))
    # Compare after slot reuse to catch borrowed result arrays.
    for i, output in saved:
        for key in ("raw_actions", "actions"):
            actual, ref = output[key], refs[i][key]
            if (actual.shape != ref.shape or actual.dtype != ref.dtype
                    or not np.isfinite(actual).all() or actual.tobytes() != ref.tobytes()):
                raise AssertionError((i, key, np.max(np.abs(actual - ref))))
    print(len(saved), "mixed-length outputs match bitwise")


if __name__ == "__main__":
    main()
