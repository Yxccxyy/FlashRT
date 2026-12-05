"""Compare ActionGU950 (old) with an overlap candidate (new) in full graphs."""
import argparse
import csv
from pathlib import Path
import sys

import overlap

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import paired_replay


def summarize(root, target):
    path, = root.rglob("kernel_details.csv")
    with path.open() as f:
        rows = list(csv.DictReader(f))
    projection = [r for r in rows if target in r["Name"]]
    down = [r for r in rows if "action_down" in r["Name"]]
    if (len(rows), len(projection), len(down)) != (1980, 180, 180):
        raise ValueError(f"{path}: {len(rows)} kernels, {len(projection)} {target}, {len(down)} Down")

    def ms(items):
        return round(sum(float(r["Duration(us)"]) for r in items) / 1000, 6)

    return dict(kernels=len(rows), target=target, count=len(projection), target_ms=ms(projection),
                down_count=len(down), down_ms=ms(down), kernel_sum_ms=ms(rows))


def profile(out, old, new, prompt, frame):
    import numpy as np
    from torch_npu import profiler

    obs, state = frame
    noise = np.random.default_rng(19).standard_normal((50, 32), dtype=np.float32)
    reports = dict(frame=23, variant=new.wfast["action_gu_kernel"].variant)
    outputs = []
    for name, pipe, target in (("old", old, "action_gu_950"), ("new", new, "test_gu")):
        root = out / name / "trace"
        root.mkdir(parents=True)
        pipe.set_prompt(prompt, state=state)
        ref = pipe.infer(obs, noise=noise)
        with profiler.profile(activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
                              record_shapes=True,
                              on_trace_ready=profiler.tensorboard_trace_handler(str(root))) as trace:
            actual = pipe.infer(obs, noise=noise)
            trace.step()
        paired_replay.compare_outputs(actual, ref, ("profile", name))
        outputs.append(actual)
        reports[name] = summarize(root, target)
    paired_replay.compare_outputs(*outputs, "profile old/new")
    return reports


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--variant", type=int, choices=overlap.VARIANTS)
    args, remaining = parser.parse_known_args()
    description = f"{__doc__} Supply --variant N from {overlap.VARIANTS}."
    if set(remaining).intersection({"--help", "-h"}):
        paired_replay.main(description, profile=profile, argv=["--help"])
    if args.variant is None:
        parser.error("--variant N is required")

    def prepare_new(weights, fast):
        from flash_rt.npu.core.native_kernels import ActionGU950
        if not isinstance(weights["action_gu_kernel"], ActionGU950) or "action_down_kernel" not in weights:
            raise ValueError("Expected ActionGU950 and static Down on the serving path")
        kernel = overlap.Overlap(args.variant)
        weights["action_gu_kernel"] = kernel
        if kernel.shape == overlap.INTERLEAVED:
            for i in range(fast.DEC_L):
                key = f"{fast._DP}.{i}.gu.packed"
                weights[key] = overlap.interleave(weights[key])

    paired_replay.main(description, profile=profile, prepare_new=prepare_new, argv=remaining)


if __name__ == "__main__":
    main()
