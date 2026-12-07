"""Compare 950DT action projections and updates in paired graph replays."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch_npu

from flash_rt.npu.core.action_tail import ActionTail950, robot_parameters


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--rounds", type=int, default=32)
    parser.add_argument("--profile", choices=["cann", "joint"])
    parser.add_argument("--horizon", type=int, choices=(10, 50), default=10)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(19)

    def rand(*shape):
        return torch.randn(*shape).npu()

    wi, bi = rand(1024, 32).bfloat16().float(), rand(1024)
    wo, bo = rand(32, 1024).bfloat16(), rand(32)
    op = ActionTail950({"action_in_proj.weight": wi, "action_in_proj.bias": bi,
                        "action_out_proj.weight": wo, "action_out_proj.bias": bo}, chunk=args.horizon)
    x, hidden = rand(args.horizon, 32), rand(args.horizon, 1024).bfloat16()
    scale, offset = rand(7), rand(7)
    mean = robot_parameters(scale, offset, True, rand(args.horizon, 7))
    quantile = robot_parameters(scale, offset, False, rand(args.horizon, 7))
    dt = 0.1

    def run(kind, fused):
        if kind == "input":
            return (op.input(x) if fused else torch.nn.functional.linear(x, wi, bi),)
        params = {"step": None, "mean": mean, "quantile": quantile}[kind]
        if fused:
            y = op.update(hidden, x, dt, robot=params)
            return (y,) if params is None else (y, params[2])
        v = torch_npu.npu_linear(hidden, wo, bo)
        y = x - dt * v.float()
        if params is None:
            return (y,)
        action = y[:, :7]
        if kind == "quantile":
            action = (action + 1.) / 2.
        return y, action * scale + offset

    if args.profile:
        torch.npu.synchronize()
        for _ in range(5):
            for kind in ("input", "step", "mean"):
                run(kind, args.profile == "joint")
        torch.npu.synchronize()
        return

    stream = torch.npu.Stream()
    torch.npu.synchronize()
    report = {"horizon": args.horizon, "device": torch.npu.get_device_name(0), "rounds": args.rounds}
    with torch.npu.stream(stream):
        start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
        count = 32
        for kind in ("input", "step", "mean", "quantile"):
            graphs, outputs, times = [], [], [[], []]
            for fused in (0, 1):
                run(kind, fused)
                graphs.append(torch.npu.NPUGraph())
                with torch.npu.graph(graphs[-1], stream=stream):
                    for _ in range(count):
                        output = run(kind, fused)
                outputs.append(output)
            for i in range(args.rounds + 4):
                x.copy_(rand(args.horizon, 32))
                hidden.copy_(rand(args.horizon, 1024).bfloat16())
                for k in (i % 2, 1 - i % 2):
                    start.record()
                    graphs[k].replay()
                    end.record()
                    stream.synchronize()
                    if i >= 4:
                        times[k].append(start.elapsed_time(end) * 1000 / count)
                for a, b in zip(*outputs):
                    mismatch = a.cpu().view(torch.int32) != b.cpu().view(torch.int32)
                    if mismatch.any():
                        raise AssertionError((kind, i, int(mismatch.sum())))
            report[kind] = {name: {"p50_us": float(np.median(t)), "p95_us": float(np.percentile(t, 95))}
                            for name, t in zip(("cann", "joint"), times)}
            print(kind, report[kind], flush=True)
    report["bitwise_equal"] = True
    if args.out:
        args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
