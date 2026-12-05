"""Compare CANN RMSNorm, a separate Vector kernel and RMSNorm inside QKV."""
import argparse
import ctypes as C
import csv
from pathlib import Path
import statistics
import sys

import torch
import torch_npu
from flash_rt.npu.core.native_kernels import EncoderCV950


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", nargs="+", type=int, default=[513, 640, 659, 666, 672, 673, 768, 896, 1024])
    parser.add_argument("--range", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(561)
    lib = C.CDLL(str(Path(__file__).resolve().parents[1] / "runtime/encoder_norm/bench.so"))
    lib.flashrt_npu_encoder_norm.argtypes = [C.c_void_p] * 4 + [C.c_int]
    lib.flashrt_npu_encoder_norm.restype = C.c_int
    joint = lib.flashrt_npu_encoder_norm_qkv
    joint.argtypes = [C.c_void_p] * 10 + [C.c_int]
    op = EncoderCV950()
    stream = torch.npu.Stream()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["rows", "variant", "different_norm", "different_qkv", "us"])
    failed = False
    with torch.npu.stream(stream):
        def rand(*shape, dtype=torch.bfloat16):
            return torch.randn(*shape).to(dtype).npu()
        w = rand(10, 128, 256, 16)
        g = (1 + rand(2048) / 4).contiguous()
        for m in (range(513, 1025) if args.range else args.rows):
            x = rand(m, 2048)
            c, s = (rand(m, 256, dtype=torch.float32) for _ in range(2))
            def run(mode):
                k, v = torch.empty_like(c, dtype=x.dtype), torch.empty_like(c, dtype=x.dtype)
                if mode == "cann":
                    t = torch_npu.npu_rms_norm(x, g, 1e-6)[0]
                else:
                    t = torch.empty_like(x)
                    if mode == "joint":
                        q = torch.empty_like(x)
                        if joint(stream.npu_stream, *(a.data_ptr() for a in (x,g,t,w,c,s,q,k,v)), m):
                            raise RuntimeError(m)
                        return t, q, k, v
                    if lib.flashrt_npu_encoder_norm(stream.npu_stream, x.data_ptr(), g.data_ptr(), t.data_ptr(), m):
                        raise RuntimeError(m)
                return t, op(t, w, c, s, k, v), k, v

            modes = ["cann", "separate", "joint"]
            results, graphs, times = {}, {}, {k: [] for k in modes}
            for mode in modes:
                results[mode] = run(mode)
                if not args.range:
                    graphs[mode] = torch.npu.NPUGraph()
                    with torch.npu.graph(graphs[mode], stream=stream):
                        for _ in range(12):
                            results[mode] = run(mode)
            if not args.range:
                start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
                for i in range(27):
                    for mode in modes:
                        start.record()
                        graphs[mode].replay()
                        end.record()
                        stream.synchronize()
                        if i >= 3:
                            times[mode].append(start.elapsed_time(end) * 1000 / 12)
                    modes = modes[1:] + modes[:1]
            for mode in modes:
                diff = [int((a.cpu().view(torch.int16) != b.cpu().view(torch.int16)).sum())
                        for a,b in zip(results["cann"], results[mode])]
                failed |= any(diff)
                writer.writerow((m, mode, diff[0], sum(diff[1:]), statistics.median(times[mode]) if times[mode] else ""))
    if failed:
        raise SystemExit("BF16 outputs differ")


if __name__ == "__main__":
    main()
