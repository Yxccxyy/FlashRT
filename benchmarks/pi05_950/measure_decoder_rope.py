"""Check Pi0.5 decoder QKV split, RoPE and KV writes, or isolate calls for msprof op."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from flash_rt.npu.core.native_kernels import DecoderRope950
from flash_rt.npu.models.pi05.fast import make_rope_tables, rope_fast
from measure_gated_ada import replay_us


def reference(qkv, cos, sin, keys, values, prefix):
    q, k, v = qkv.split([2048, 256, 256], dim=-1)
    out = rope_fast(q, cos, sin, prefix, 256)
    end = prefix + qkv.shape[0]
    keys[prefix:end].copy_(rope_fast(k, cos, sin, prefix, 256))
    values[prefix:end].copy_(v)
    return out


def rand(rows, cols):
    return torch.randn(rows, cols).bfloat16().npu()


def check_bits(name, actual, expected, context):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise AssertionError(f"{context} {name}: {actual.shape}/{actual.dtype} vs "
                             f"{expected.shape}/{expected.dtype}")
    a, b = actual.cpu(), expected.cpu()
    ab, bb = a.view(torch.int16), b.view(torch.int16)
    bad = ab != bb
    if bad.any():
        i, j = bad.nonzero()[0].tolist()
        raise AssertionError(
            f"{context} {name}: {bad.sum().item()} BF16 bit mismatches, first [{i},{j}] "
            f"actual={a[i,j].item()} (0x{ab[i,j].item() & 65535:04x}) "
            f"expected={b[i,j].item()} (0x{bb[i,j].item() & 65535:04x})")


def measure(kernel, rows, prefix, slack, trials, timing=False):
    capacity = prefix + rows + slack
    cos, sin = make_rope_tables(capacity, 256, "npu")
    for trial in range(trials):
        qkv = rand(rows, 2560)
        # Guard both ends even when the visible cache ends exactly at the suffix.
        keys, values = rand(capacity + 2, 256), rand(capacity + 2, 256)
        ref_k, ref_v = keys.clone(), values.clone()
        args = qkv, cos, sin, keys[1:-1], values[1:-1], prefix
        ref_args = qkv, cos, sin, ref_k[1:-1], ref_v[1:-1], prefix
        expected = reference(*ref_args)
        actual = kernel(*args)
        context = f"rows={rows} prefix={prefix} slack={slack} trial={trial}"
        check_bits("Q", actual, expected, context)
        check_bits("K (including guard row 0)", keys, ref_k, context)
        check_bits("V (including guard row 0)", values, ref_v, context)
    case = dict(rows=rows, prefix=prefix, slack=slack, trials=trials, bit_mismatches=0)
    if timing:
        case.update(torch_us=replay_us(reference, ref_args), fused_us=replay_us(kernel, args))
    return case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-only", action="store_true")
    parser.add_argument("--calls", type=int, default=1)
    parser.add_argument("--rows", type=int, default=50)
    parser.add_argument("--prefix", type=int, default=666)
    opts = parser.parse_args()
    if opts.rows < 1 or opts.prefix < 0 or opts.calls < 1:
        parser.error("rows and calls must be positive and prefix must be nonnegative")
    torch.set_num_threads(4)
    torch.manual_seed(125)
    kernel = DecoderRope950()
    if opts.profile_only:
        capacity = opts.prefix + opts.rows
        cos, sin = make_rope_tables(capacity, 256, "cpu")
        args = (rand(opts.rows, 2560), cos.npu(), sin.npu(),
                rand(capacity, 256), rand(capacity, 256), opts.prefix)
        torch.npu.synchronize()
        for _ in range(opts.calls):
            query = kernel(*args)
        torch.npu.synchronize()
        print(kernel.library._name, tuple(query.shape), opts.prefix, opts.calls)
        return

    library = Path(kernel.library._name)
    cases = [measure(kernel, opts.rows, opts.prefix, 0, 128, timing=True),
             measure(kernel, 10, 659, 3, 32, timing=True)]
    for rows, prefix, slack in [(1, 0, 0), (1, 1, 5), (50, 0, 7), (50, 664, 4),
                                (63, 3, 0), (64, 511, 1), (65, 512, 0), (129, 665, 3)]:
        cases.append(measure(kernel, rows, prefix, slack, 4))
    print(json.dumps(dict(card=os.getenv("ASCEND_RT_VISIBLE_DEVICES"), library=library.name,
                          sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
                          seed=125, cases=cases), indent=2))


if __name__ == "__main__":
    main()
