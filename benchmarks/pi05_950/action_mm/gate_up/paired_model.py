"""Compare action Gate+Up/GeGLU with CANN while keeping the same static Down."""
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paired_replay import compare_outputs, main


def restore_dense(weights, fast):
    if "action_down_kernel" not in weights:
        raise ValueError("Expected the static Down kernel on both paths")
    weights.pop("action_gu_kernel")
    for i in range(fast.DEC_L):
        prefix = f"{fast._DP}.{i}.gu"
        panels = weights.pop(prefix + ".packed")
        # [column block, gate/up, K/16, column, 16] -> [gate/up, N, K]
        weights[prefix + ".weight"] = panels.permute(1, 0, 3, 2, 4).reshape(8192, 1024).contiguous()


def summarize(root, fused):
    path, = root.rglob("kernel_details.csv")
    with path.open() as f:
        rows = list(csv.DictReader(f))
    times = {key: [] for key in ("gate_up_mm", "geglu", "action_gu", "action_down")}
    for row in rows:
        name = row["Name"]
        shape = row["Input Shapes"].strip('"')
        if "action_gu" in name:
            key = "action_gu"
        elif "action_down" in name:
            key = "action_down"
        elif "MatMul" in name and shape == "50,1024;8192,1024":
            key = "gate_up_mm"
        elif "GeGlu" in name and shape == "50,8192":
            key = "geglu"
        else:
            continue
        times[key].append(float(row["Duration(us)"]))
    counts = {k: len(v) for k, v in times.items()}
    expected = dict(gate_up_mm=0 if fused else 180, geglu=0 if fused else 180,
                    action_gu=180 if fused else 0, action_down=180)
    if counts != expected or len(rows) != (1980 if fused else 2160):
        raise ValueError(f"Unexpected frame 23 trace in {path}: {len(rows)} kernels, {counts}")
    ms = {k: round(sum(v) / 1000, 6) for k, v in times.items()}
    target = sum(sum(times[k]) for k in ("gate_up_mm", "geglu", "action_gu"))
    return dict(kernels=len(rows), counts=counts, ms=ms, target_ms=round(target / 1000, 6),
                kernel_sum_ms=round(sum(float(r["Duration(us)"]) for r in rows) / 1000, 6))


def profile(out, old, new, prompt, frame):
    import numpy as np
    from torch_npu import profiler

    obs, state = frame
    noise = np.random.default_rng(19).standard_normal((50, 32), dtype=np.float32)
    reports = {"frame": 23}
    outputs = []
    for name, pipe in (("old", old), ("new", new)):
        root = out / name / "trace"
        root.mkdir(parents=True)
        pipe.set_prompt(prompt, state=state)
        ref = pipe.infer(obs, noise=noise)
        with profiler.profile(activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
                              record_shapes=True,
                              on_trace_ready=profiler.tensorboard_trace_handler(str(root))) as trace:
            actual = pipe.infer(obs, noise=noise)
            trace.step()
        compare_outputs(actual, ref, ("profile", name))
        outputs.append(actual)
        reports[name] = summarize(root, name == "new")
    compare_outputs(*outputs, "profile old/new")
    return reports


if __name__ == "__main__":
    main(__doc__, restore_dense, profile)
