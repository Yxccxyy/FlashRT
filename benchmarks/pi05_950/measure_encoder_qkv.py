"""Check packed encoder QKV, rotary output and the untouched action suffix."""
import argparse
import json
import os

import torch
import torch_npu  # noqa: F401
from torch.nn.functional import linear

from flash_rt.npu.core.native_kernels import DecoderRope950
from flash_rt.npu.models.pi05.fast import make_rope_tables, rope_fast
from measure_gated_ada import replay_us


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["projection", "rope"])
    parser.add_argument("--calls", type=int, default=5)
    opts = parser.parse_args()
    if opts.calls < 1:
        parser.error("--calls must be positive")
    torch.set_num_threads(4)
    torch.manual_seed(17)

    def rand(rows, width):
        return torch.randn(rows, width).bfloat16().npu()

    kernel = DecoderRope950()
    w = rand(2560, 2048)
    qw, kw, vw = w.split([2048, 256, 256])
    cos, sin = (x.npu() for x in make_rope_tables(900, 256, "cpu"))

    if opts.profile:
        if opts.profile == "projection":
            fn, args = linear, (rand(666, 2048), w)
        else:
            fn = kernel
            args = (rand(666, 2560), cos, sin, rand(716, 256), rand(716, 256), 0)
        torch.npu.synchronize()
        for _ in range(opts.calls):
            fn(*args)
        torch.npu.synchronize()
        return

    def original(x, keys, values):
        q = linear(x, qw)
        k = linear(x, kw)
        v = linear(x, vw)
        q = rope_fast(q, cos, sin, 0, 256)
        keys[:len(x)].copy_(rope_fast(k, cos, sin, 0, 256))
        values[:len(x)].copy_(v)
        return q

    def packed(x, keys, values):
        return kernel(linear(x, w), cos, sin, keys, values, 0)

    lengths = [664, 665, 666, 667, 668, 899]
    result = dict(card=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"), lengths=lengths,
                  trials_per_length=4, bit_mismatches=0)
    for rows in lengths:
        for _ in range(result["trials_per_length"]):
            x = rand(rows, 2048)
            keys, values = rand(rows + 50, 256), rand(rows + 50, 256)
            ref_k, ref_v = keys.clone(), values.clone()
            expected = original(x, ref_k, ref_v)
            actual = packed(x, keys, values)
            for name, a, b in (("Q", actual, expected), ("K", keys, ref_k), ("V", values, ref_v)):
                if not torch.equal(a.cpu().view(torch.int16), b.cpu().view(torch.int16)):
                    raise AssertionError(f"{name} differs at {rows} rows")
        if rows == 666:
            args = (x, keys, values)
            result["original_us"] = replay_us(original, args)
            result["packed_us"] = replay_us(packed, args)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
