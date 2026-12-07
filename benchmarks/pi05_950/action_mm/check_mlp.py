"""Compare native action MLPs against dense BF16 projections on the same device."""
import argparse
import json
from pathlib import Path
import random
import statistics

import torch
import torch_npu
from flash_rt.npu.core.native_kernels import ActionAdaGU950, ActionDown950, ActionGU950, GatedAdaRms950


def check(actual, expected):
    for a, b in zip(actual, expected):
        assert torch.isfinite(a).all()
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), (
            a.shape, (a != b).sum().item(), (a - b).abs().max().item())


@torch.inference_mode()
def measure(rows, rounds, seed):
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    rng = random.Random(seed)
    ada = GatedAdaRms950()
    joint, separate, down = ActionAdaGU950(rows), ActionGU950(rows), ActionDown950(rows)

    def rand(*shape, bf=True, scale=1.):
        t = torch.randn(*shape).mul_(scale)
        return (t.bfloat16() if bf else t).npu()

    x = rand(rows, 1024, bf=False)
    styles = rand(rows, 1024), rand(1024), rand(1024), rand(1024, bf=False)
    hidden = rand(rows, 4096)
    weights = []
    for _ in range(18):
        gu = rand(8192, 1024, scale=1 / 32)
        packed = gu.reshape(2, 32, 128, 64, 16).permute(1, 0, 3, 2, 4).contiguous()
        w = rand(1024, 4096, scale=1 / 64)
        nz = w.reshape(4, 256, 256, 16).transpose(1, 2).contiguous()
        weights.append((gu, packed, w, nz))

    def reference(gu, *_):
        norm, residual = ada(x, *styles)
        proj = torch.nn.functional.linear(norm, gu)
        return torch_npu.npu_geglu(proj, dim=-1, approximate=1, activate_left=True)[0], residual

    def split(_, packed, *rest):
        norm, residual = ada(x, *styles)
        return separate(norm, packed), residual

    paths = dict(dense_gu=reference, split_gu=split,
                 joint_gu=lambda _, packed, *rest: joint(x, *styles, packed),
                 dense_down=lambda g, p, w, nz: (torch.nn.functional.linear(hidden, w),),
                 down=lambda g, p, w, nz: (down(hidden, nz),))
    graphs, outputs = {}, {}
    times = {k: [] for k in paths}
    stream = torch.npu.Stream()
    torch.npu.synchronize()
    with torch.npu.stream(stream):
        for name, fn in paths.items():
            fn(*weights[0])
            graphs[name] = torch.npu.NPUGraph()
            with torch.npu.graph(graphs[name], stream=stream):
                outputs[name] = [fn(*layer) for layer in weights]
        start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
        order = list(paths)
        for i in range(rounds + 4):
            x.copy_(rand(rows, 1024, bf=False))
            hidden.copy_(rand(rows, 4096))
            rng.shuffle(order)
            for name in order:
                start.record()
                graphs[name].replay()
                end.record()
                stream.synchronize()
                if i >= 4:
                    times[name].append(start.elapsed_time(end) * 1000 / len(weights))
            for idx in range(len(weights)):
                for name in ("split_gu", "joint_gu"):
                    check(outputs[name][idx], outputs["dense_gu"][idx])
                check(outputs["down"][idx], outputs["dense_down"][idx])
    return dict(rows=rows, rounds=rounds, seed=seed, layers=len(weights), bitwise_equal=True,
                median_us={k: statistics.median(v) for k, v in times.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, choices=(10, 50), default=10)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = json.dumps(measure(args.rows, args.rounds, args.seed), indent=2)
    print(result)
    if args.out:
        args.out.write_text(result + "\n")
