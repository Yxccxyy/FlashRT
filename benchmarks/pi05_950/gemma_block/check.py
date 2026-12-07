"""Check one 950DT Gemma block against six separate kernels in the same library."""
import argparse
import os

import torch
import torch_npu  # noqa: F401

from flash_rt.npu.core.native_kernels import (
    EncoderCV950, EncoderDown950, EncoderGU950, EncoderNorm950, EncoderOut950,
)
from flash_rt.npu.models.pi05.attention import PrefillFA950


def exact(label, ref, actual):
    a, b = ref.cpu(), actual.cpu()
    if a.shape != b.shape or a.dtype != b.dtype or not torch.isfinite(a).all():
        raise AssertionError(f"{label}: unexpected shape, dtype or nonfinite reference")
    diff = a.view(torch.int16) != b.view(torch.int16)
    if diff.any():
        i = tuple(diff.nonzero()[0].tolist())
        raise AssertionError(f"{label}: {diff.sum()} differing elements, first {i}: {a[i]} vs {b[i]}")


def rand(*shape, scale=1.0):
    # Independent normal entries are valid directly in the packed weight layout.
    return torch.randn(*shape).mul_(scale).bfloat16().npu()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-library", help="Use this separate library for the six reference kernels")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--all", action="store_true", help="test every length from 513 to 768")
    group.add_argument("--lengths", nargs="+", type=int, default=[
        666, 513, 544, 545, 560, 561, 576, 577, 640, 641, 664, 668, 672, 673, 704, 705, 768,
    ])
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(19)
    cv = EncoderCV950()
    mega = cv.gemma_block
    if mega is None:
        raise RuntimeError(f"{cv.library._name} was built without the Gemma block kernel")
    if args.reference_library:
        os.environ["FLASHRT_NPU_LIBRARY_950"] = args.reference_library
        cv = EncoderCV950()
    norm, fa, out = EncoderNorm950(), PrefillFA950(), EncoderOut950()
    gu, down = EncoderGU950(), EncoderDown950()
    ga, gf = rand(2048), rand(2048)
    scale = 2048 ** -0.5
    wq = rand(10, 128, 256, 16, scale=scale)
    wo = rand(8, 128, 256, 16, scale=scale)
    wg = rand(64, 2, 128, 256, 16, scale=scale)
    wd = rand(8, 1024, 256, 16, scale=16384 ** -0.5)

    for n in range(513, 769) if args.all else args.lengths:
        if not mega.supports_rows(n):
            raise ValueError(f"unsupported length {n}")
        print(f"L={n} running", flush=True)
        x = rand(n, 2048)
        angles = torch.randn(n, 128).repeat(1, 2)
        cos, sin = angles.cos().npu(), angles.sin().npu()
        # Keep 50 existing action rows after the prefix. Distinct initial
        # prefix contents expose missing writes even when both paths skip a row.
        cache = torch.randn(2, n + 50, 256).bfloat16()
        split = cache.npu()
        fused = cache.clone()
        fused[:, :n].fill_(float("nan"))
        fused = fused.npu()
        k, v = split.unbind()
        q = cv(norm(x, ga), wq, cos, sin, k, v)
        h, residual = out(fa(q, k[:n], v[:n], 8, 1), wo, x, gf)
        expected = down(gu(h, wg), wd, residual)
        actual = mega(x, ga, wq, cos, sin, fused[0], fused[1], wo, gf, wg, wd)
        for i, name in enumerate(("K", "V")):
            exact(f"L={n} {name}", split[i, :n], fused[i, :n])
            exact(f"L={n} split {name} tail", cache[i, n:], split[i, n:])
            exact(f"L={n} mega {name} tail", cache[i, n:], fused[i, n:])
        exact(f"L={n} output", expected, actual)
        print(f"L={n} output, K, V and cache tails match bitwise", flush=True)


if __name__ == "__main__":
    main()
