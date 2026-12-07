"""Compare both deployed prefill kernels to CANN, including tail rows and camera isolation."""
from unittest.mock import patch

import torch
import torch_npu  # noqa: F401

from flash_rt.npu.models.pi05 import attention


def exact(ref, result, label):
    if result.shape != ref.shape or result.dtype != ref.dtype:
        raise AssertionError(f"{label}: shape or dtype changed")
    a, b = ref.cpu(), result.cpu()
    if not torch.isfinite(a).all():
        raise AssertionError(f"{label}: nonfinite reference")
    diff = a.view(torch.int16) != b.view(torch.int16)
    if diff.any():
        i = tuple(diff.nonzero()[0].tolist())
        raise AssertionError(f"{label}: {diff.sum()} differences, first {i}: {a[i]} vs {b[i]}")


def main():
    torch.set_num_threads(4)
    torch.manual_seed(19)
    op = attention.PrefillFA950()
    cann = attention.fused_infer_attention

    def check(label, *args):
        expected = cann(*args)
        actual = op(*args)
        exact(expected, actual, label)
        return actual

    with patch.object(attention, "fused_infer_attention", side_effect=AssertionError("unexpected fallback")):
        for length in range(513, 769):
            q = torch.randn(length, 2048).bfloat16().npu()
            # Real K/V are prefix views into a larger cache. Poison unused
            # storage to catch reads of action rows or the end of a partial tile.
            cache = torch.full((2, 896, 256), float("nan"), dtype=torch.bfloat16)
            cache[:, :length] = torch.randn(2, length, 256)
            k, v = cache.npu()[:, :length].unbind()
            for scale in (1, 8):
                check(("prefix", length, scale), q * scale, k, v, 8, 1)
        # Uniform weights make two output channels land exactly halfway
        # between adjacent BF16 values, including the negative midpoint.
        q.zero_()
        v.fill_(1)
        v[:384] += 1 / 128
        v[:, 1].neg_()
        check("prefix signed ties", q, k, v, 8, 1)
        print("Gemma prefix lengths 513..768 and signed ties passed", flush=True)

        for padded in (False, True):
            inputs = torch.randn(3, 2, 256, 16, 80).bfloat16()
            if padded:
                inputs[..., 72:] = 0
            q, k, v = inputs.flatten(3).npu().unbind()
            for scale in (0, 1, 8):
                check(("vision", padded, scale), q * scale, k, v, 16, 16, 72 ** -0.5)
            first = op(q, k, v, 16, 16, 72 ** -0.5)[0]
            v[1].zero_()
            exact(first, op(q, k, v, 16, 16, 72 ** -0.5)[0], "second camera changed first")
        q.zero_()
        v.fill_(1)
        v[:, :128] += 1 / 128
        v[:, :, 1].neg_()
        check("vision signed ties", q, k, v, 16, 16, 72 ** -0.5)
        print("SigLIP scale, padding, camera isolation and signed ties passed")


if __name__ == "__main__":
    main()
