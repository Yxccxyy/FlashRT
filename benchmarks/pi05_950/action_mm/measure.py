"""Isolate the four BF16 projections in one Pi0.5 action expert layer."""
import argparse
import json
import os
import statistics

# F.linear consumes contiguous [N,K] weights.
SHAPES = {"qkv": (1024, 2560), "out": (2048, 1024),
          "gate_up": (1024, 8192), "down": (4096, 1024)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=SHAPES)
    args = parser.parse_args()
    import torch
    import torch_npu  # noqa: F401
    from torch.nn.functional import linear

    torch.set_num_threads(4)
    torch.manual_seed(17)

    def tensor(m, n):
        return torch.randn(m, n).bfloat16().npu()

    if args.profile:
        k, n = SHAPES[args.profile]
        x, w = tensor(50, k), tensor(n, k)
        torch.npu.synchronize()
        for _ in range(5):
            linear(x, w)
        torch.npu.synchronize()
        return

    result = dict(card=os.environ["ASCEND_RT_VISIBLE_DEVICES"], torch=torch.__version__,
                  torch_npu=torch_npu.__version__, rows=50, layers=18, cases=[])
    stream = torch.npu.Stream()
    for op, (k, n) in SHAPES.items():
        x = tensor(50, k)
        weights = [tensor(n, k) for _ in range(18)]
        torch.npu.synchronize()
        for rotate in (False, True):
            with torch.npu.stream(stream):
                for _ in range(5):
                    linear(x, weights[0])
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=stream):
                    for i in range(18):
                        linear(x, weights[i if rotate else 0])
                start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
                samples = []
                for _ in range(35):
                    start.record()
                    graph.replay()
                    end.record()
                    stream.synchronize()
                    samples.append(start.elapsed_time(end) * 1000 / 18)
                del graph
            samples = samples[5:]
            result["cases"].append(dict(op=op, k=k, n=n, weights=18 if rotate else 1,
                                        median_us=statistics.median(samples), samples_us=samples))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
