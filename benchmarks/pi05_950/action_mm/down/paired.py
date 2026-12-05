"""Alternate matched graphs and check all layer outputs after changing X."""
import argparse
import json
import os
import statistics

from action_down_candidate import Down, pack
from measure_down import difference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=48)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("rounds must be positive")
    import torch
    import torch_npu  # noqa: F401
    from flash_rt.npu.core.native_kernels import ActionDown950

    torch.set_num_threads(4)
    torch.manual_seed(187)
    host = [torch.randn(1024, 4096).bfloat16() for _ in range(18)]
    dense = [w.npu() for w in host]
    packed = [pack(w, 8).npu() for w in host]
    sources = [torch.randn(50, 4096).bfloat16().npu() for _ in range(args.rounds + 6)]
    x = sources[0].clone()
    # Compare static and dynamic in the same experimental binary. Also
    # check the actual serving binary, whose launch signature differs.
    cases = dict(cann=(torch.nn.functional.linear, dense),
                 dynamic=(Down(8, 1), packed), static=(Down(8, 0), packed),
                 serving=(ActionDown950(), packed))
    graphs, outputs = {}, {}
    samples = {name: [] for name in cases}
    stream = torch.npu.Stream()
    torch.npu.synchronize()
    with torch.npu.stream(stream):
        for name, (fn, weights) in cases.items():
            for _ in range(5):
                fn(x, weights[0])
            graphs[name] = torch.npu.NPUGraph()
            with torch.npu.graph(graphs[name], stream=stream):
                outputs[name] = [fn(x, w) for w in weights]
        start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
        names = list(cases)
        for i, source in enumerate(sources):
            x.copy_(source)
            # Rotate the starting graph, then reverse every four rounds.
            j = i % len(names)
            order = names[j:] + names[:j]
            if i // len(names) % 2:
                order.reverse()
            for name in order:
                start.record()
                graphs[name].replay()
                end.record()
                stream.synchronize()
                if i >= 6:
                    samples[name].append(start.elapsed_time(end) * 1000 / len(host))
            for layer, ref in enumerate(outputs["cann"]):
                expected = ref.cpu()
                for name in names[1:]:
                    diff = difference(expected, outputs[name][layer].cpu())
                    if diff:
                        raise AssertionError((i, name, layer, diff))
    print(json.dumps(dict(card=os.environ["ASCEND_RT_VISIBLE_DEVICES"], layers=len(host),
                          checked_inputs=len(sources), bitwise_equal=True,
                          median_us={k: statistics.median(v) for k, v in samples.items()},
                          samples_us=samples), indent=2))


if __name__ == "__main__":
    main()
