"""Exercise empty, partial, full and repeated language copy tiles."""
import argparse
import ctypes
import csv
from pathlib import Path
import sys

import torch
import torch_npu  # noqa: F401

from flash_rt.npu.core.linear import linear
from flash_rt.npu.models.pi05 import vision_950 as v


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path)
    args = parser.parse_args()
    torch.manual_seed(53)
    torch.set_num_threads(4)
    if args.library:
        kernel = v.Vision950.__new__(v.Vision950)
        kernel.bind(ctypes.CDLL(str(args.library.resolve())))
    else:
        kernel = v.Vision950()
    x = torch.randn(512, 1152).bfloat16().npu()
    w = (torch.randn(2048, 1152) / 34).bfloat16().npu()
    bias = torch.randn(2048).npu()
    pair = v.pack(w, bias, v.PROJECT_TILE)
    vis = linear(x, w, bias)
    text = torch.randn(1025, 2048).bfloat16().npu()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("tokens", "different_elements"))
    for n in (0, 1, 7, 8, 9, 147, 154, 511, 512, 513, 1024, 1025):
        expected = torch.cat((vis, text[:n]))
        result = kernel.project(x, pair, text[:n] if n else None)
        diff = int((expected.cpu().view(torch.int16) != result.cpu().view(torch.int16)).sum())
        writer.writerow((n, diff))
        if diff:
            raise SystemExit(f"Prefix mismatch at {n} language tokens")


if __name__ == "__main__":
    main()
