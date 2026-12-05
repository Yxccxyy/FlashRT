"""Check normalized activations and the updated residual for every supported length."""
import argparse
import csv
import sys
import statistics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=417)
    parser.add_argument("--timing", action="store_true", help="Measure representative lengths instead of checking all lengths")
    args = parser.parse_args()
    import torch
    import torch_npu
    from flash_rt.npu.core.native_kernels import EncoderOut950
    from flash_rt.npu.models.pi05.fast import EncoderOutProjection

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    op = EncoderOut950()
    weight = (torch.randn(2048, 2048) / 45.25).bfloat16().npu()
    projection = EncoderOutProjection(op, weight)
    x, residual = (torch.randn(1025, 2048).bfloat16().npu() for _ in range(2))
    gamma = (1 + torch.randn(2048) / 4).bfloat16().npu()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if args.timing:
        stream = torch.npu.Stream()
        torch.npu.synchronize()
        writer.writerow(("rows", "cann_us", "joint_us"))
        with torch.npu.stream(stream):
            start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
            for rows in sorted({659, 666, 712, 816, 922, 968} |
                               {r + offset for r in range(576, 1025, 64) for offset in (-63, 0)}):
                def reference():
                    return torch_npu.npu_add_rms_norm(
                        residual[:rows], torch.nn.functional.linear(x[:rows], weight), gamma, 1e-6)

                def joint():
                    return projection(x[:rows], residual[:rows], gamma)

                graphs = []
                for run in (reference, joint):
                    run()
                    graphs.append(torch.npu.NPUGraph())
                    with torch.npu.graph(graphs[-1], stream=stream):
                        for _ in range(20):
                            run()
                times = [[], []]
                for i in range(14):
                    for k in (i % 2, 1 - i % 2):
                        start.record()
                        graphs[k].replay()
                        end.record()
                        stream.synchronize()
                        if i >= 2:
                            times[k].append(start.elapsed_time(end) * 1000 / 20)
                writer.writerow((rows, *map(statistics.median, times)))
        return
    writer.writerow(("rows", "path", "norm_diff", "residual_diff"))
    failed = False
    for rows in range(512, 1026):
        expected, _, updated = torch_npu.npu_add_rms_norm(
            residual[:rows], torch.nn.functional.linear(x[:rows], weight), gamma, 1e-6)
        actual = projection(x[:rows], residual[:rows], gamma)
        diff = [int((a.cpu().view(torch.int16) != b.cpu().view(torch.int16)).sum())
                for a, b in zip(actual, (expected, updated))]
        writer.writerow((rows, "joint" if op.supports_rows(rows) else "fallback", *diff))
        failed |= any(diff)
    if failed:
        raise SystemExit("Outputs differ from CANN")


if __name__ == "__main__":
    main()
