"""Exercise the serving dispatch on both sides of each row boundary."""
import argparse
import csv
import statistics
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", default=[
        512, 513, 560, 576, 577, 640, 641, 666, 704, 705, 712, 768, 769, 816,
        832, 833, 896, 897, 922, 960, 961, 968, 1024, 1025])
    args = parser.parse_args()
    import torch
    import torch_npu  # noqa: F401
    from flash_rt.npu.core.native_kernels import EncoderDown950
    from flash_rt.npu.models.pi05.fast import EncoderDownProjection

    torch.set_num_threads(4)
    torch.manual_seed(575)
    op = EncoderDown950()
    dense = [(torch.randn(2048, 16384) / 128).bfloat16().npu() for _ in range(4)]
    projections = [EncoderDownProjection(op, w) for w in dense]
    stream = torch.npu.Stream()
    torch.npu.synchronize()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("rows", "path", "checked", "different_elements", "cann_us", "serving_us"))
    failed = False
    with torch.npu.stream(stream):
        start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
        for rows in args.rows:
            x = torch.randn(rows, 16384).bfloat16().npu()
            residual = torch.randn(rows, 2048).bfloat16().npu()

            def run(fused):
                if fused:
                    return [proj(x, residual) for proj in projections]
                return [residual + torch.nn.functional.linear(x, w) for w in dense]

            graphs, outputs, times = [], [], [[], []]
            for fused in (0, 1):
                run(fused)
                graphs.append(torch.npu.NPUGraph())
                with torch.npu.graph(graphs[-1], stream=stream):
                    outputs.append(run(fused))
            mismatch = 0
            for i in range(12):
                x.normal_()
                residual.normal_()
                for which in (i % 2, 1 - i % 2):
                    start.record()
                    graphs[which].replay()
                    end.record()
                    stream.synchronize()
                    if i >= 2:
                        times[which].append(start.elapsed_time(end) * 1000 / len(dense))
                for a, b in zip(*outputs):
                    mismatch += int((a.cpu().view(torch.int16) != b.cpu().view(torch.int16)).sum())
            failed |= mismatch != 0
            writer.writerow((rows, "joint" if op.supports_rows(rows) else "fallback", 12 * len(dense), mismatch,
                             *(round(statistics.median(t), 3) for t in times)))
            sys.stdout.flush()
            del outputs, graphs
    if failed:
        raise SystemExit("One or more lengths differ from the CANN reference")


if __name__ == "__main__":
    main()
