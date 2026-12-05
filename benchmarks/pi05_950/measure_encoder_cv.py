"""Compare 950 mixed Cube/Vector QKV against packed BF16 linear + rotary."""
import argparse
import itertools
import json
import os
import sys
from pathlib import Path


def compare(expected, actual):
    import torch

    a, b = expected.cpu(), actual.cpu()
    different = a.view(torch.int16) != b.view(torch.int16)
    count = int(different.sum())
    if not count:
        return None
    pos = tuple(different.nonzero()[0].tolist())
    return dict(count=count, first=pos, expected=float(a[pos]), actual=float(b[pos]),
                max_abs=float((a.float() - b.float()).abs().max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=int, default=[666])
    parser.add_argument("--tile-m", nargs="+", type=int, default=[112])
    parser.add_argument("--blocks", nargs="+", type=int, default=[30])
    parser.add_argument("--trials", type=int, default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--profile", choices=["cv", "packed"], help="Isolate launches for msprof")
    parser.add_argument("--calls", type=int, default=5, help="Number of launches in profile mode")
    parser.add_argument("--out", type=Path, help="Also save JSON after each configuration")
    opts = parser.parse_args()
    if min(*opts.rows, *opts.tile_m, *opts.blocks, opts.trials, opts.calls) < 1:
        parser.error("All integer arguments must be positive")
    if opts.profile and any(len(v) != 1 for v in (opts.rows, opts.tile_m, opts.blocks)):
        parser.error("Use a single configuration for profiling")
    import torch
    import torch_npu  # noqa: F401
    from torch.nn.functional import linear

    from flash_rt.npu.core.native_kernels import DecoderRope950, EncoderCV950
    from flash_rt.npu.models.pi05.fast import encoder_cv_weight, make_rope_tables
    from measure_gated_ada import replay_us

    torch.set_num_threads(4)
    torch.manual_seed(17)

    def rand(rows, width):
        return torch.randn(rows, width).bfloat16().npu()

    rope = DecoderRope950()
    w = rand(2560, 2048)
    nz = encoder_cv_weight(w)
    cos, sin = (t.npu() for t in make_rope_tables(max(opts.rows), 256, "cpu"))

    def packed(x, keys, values):
        return rope(linear(x, w), cos, sin, keys, values, 0)

    if opts.profile:
        rows = opts.rows[0]
        args = (rand(rows, 2048), rand(rows + 50, 256), rand(rows + 50, 256))
        fn = packed
        if opts.profile == "cv":
            fn = EncoderCV950(opts.tile_m[0], opts.blocks[0])
            args = (args[0], nz, cos, sin, *args[1:])
        torch.npu.synchronize()
        for _ in range(opts.calls):
            fn(*args)
        torch.npu.synchronize()
        return

    result = dict(card=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"), trials=opts.trials,
                  library=Path(rope.library._name).name, cases=[])
    for rows in opts.rows:
        # Share random inputs and the baseline timings across all tilings.
        samples = []
        for _ in range(opts.trials):
            x, k, v = rand(rows, 2048), rand(rows + 50, 256), rand(rows + 50, 256)
            rk, rv = k.clone(), v.clone()
            rq = packed(x, rk, rv)
            samples.append((x, k, v, rq.cpu(), rk[:rows].cpu(), rv[:rows].cpu()))
        if not opts.check_only:
            baseline = replay_us(packed, (x, rk, rv))
        for tile, blocks in itertools.product(opts.tile_m, opts.blocks):
            case = dict(rows=rows, tile_m=tile, blocks=blocks, mismatches=[])
            print(f"Checking rows={rows} tile_m={tile} blocks={blocks}", file=sys.stderr, flush=True)
            cv = EncoderCV950(tile, blocks)
            for trial, (x, k, v, rq, rk_cpu, rv_cpu) in enumerate(samples):
                ck, cv_buf = k.clone(), v.clone()
                args = (x, nz, cos, sin, ck, cv_buf)
                q = cv(*args)
                for name, expected, actual in (
                    ("Q", rq, q), ("K", rk_cpu, ck[:rows]), ("V", rv_cpu, cv_buf[:rows]),
                    ("K_suffix", k[rows:], ck[rows:]), ("V_suffix", v[rows:], cv_buf[rows:]),
                ):
                    diff = compare(expected, actual)
                    if diff:
                        case["mismatches"].append(dict(trial=trial, tensor=name, **diff))
            if not opts.check_only and not case["mismatches"]:
                timing = replay_us(cv, args)
                case.update(packed_us=baseline, cv_us=timing,
                            speedup=baseline["p50"] / timing["p50"])
            result["cases"].append(case)
            if opts.out:
                opts.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if any(case["mismatches"] for case in result["cases"]):
        raise SystemExit("Mixed QKV differs from packed reference or modified action cache suffix")


if __name__ == "__main__":
    main()
