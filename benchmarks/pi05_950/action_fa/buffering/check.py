"""Validate all six-panel KV lengths and signed BF16 rounding ties against CANN."""
import argparse

from micro import Buffered, CAPACITY, DEFAULT, exact


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variants", nargs="+", default=DEFAULT)
    args = p.parse_args()

    import torch
    import torch_npu  # noqa: F401
    from flash_rt.npu.models.pi05.attention import fused_infer_attention

    from flash_rt.npu.core.native_kernels import ActionFA950

    serving = ActionFA950()
    torch.manual_seed(19)
    torch.set_num_threads(4)
    ops = {s: Buffered(s) for s in args.variants}

    def check(q, cache, n, case):
        k, v = cache[:, :n].unbind()
        expected = fused_infer_attention(q, k, v, 8, 1).cpu()
        exact(expected, serving.bind_padded(50, n)(q, *cache.unbind()), ("serving", case))
        for s, op in ops.items():
            exact(expected, op(q, k, v), (s, case))
        return expected

    for n in range(641, CAPACITY + 1):
        q = torch.randn(50, 2048).bfloat16().npu()
        cache = torch.zeros(2, CAPACITY, 256, dtype=torch.bfloat16)
        cache[:, :n] = torch.randn(2, n, 256)
        cache = cache.npu()
        for scale in (1, 8):
            check(q * scale, cache, n, (n, scale))
    q.zero_()
    v = cache[1]
    v.fill_(1)
    v[:384] += 1 / 128
    v[:, 1].neg_()
    expected = check(q, cache, n, "signed ties")
    if expected[0, :2].tolist() != [1 + 1 / 128, -1 - 1 / 128]:
        raise AssertionError("CANN midpoint behavior changed")
    print("128 lengths x 2 scales and signed BF16 midpoint case passed", args.variants)


if __name__ == "__main__":
    main()
