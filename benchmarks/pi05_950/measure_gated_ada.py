"""Compare the 950DT gated AdaRMS kernel with the Torch graph on identical inputs."""
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch_npu  # noqa: F401

from flash_rt.npu.core.native_kernels import GatedAdaRms950
from flash_rt.npu.models.pi05.fast import gated_ada_torch


def inputs(rows, gated):
    def rand(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape).to(device="npu", dtype=dtype)

    return (rand(rows, 1024, dtype=torch.float32),
            rand(rows, 1024) if gated else None,
            rand(1024) if gated else None,
            rand(1024), rand(1024, dtype=torch.float32))


def replay_us(fn, args):
    # Amortize event and graph submission overhead across 64 calls.
    stream = torch.npu.Stream()
    torch.npu.synchronize()
    with torch.npu.stream(stream):
        for _ in range(4):
            fn(*args)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            for _ in range(64):
                fn(*args)
        start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
        samples = []
        for _ in range(32):
            start.record()
            graph.replay()
            end.record()
            stream.synchronize()
            samples.append(start.elapsed_time(end) * 1000 / 64)
    return dict(zip(("p10", "p50", "p90"), np.percentile(samples[2:], [10, 50, 90]).tolist()))


def main():
    torch.set_num_threads(4)
    torch.manual_seed(125)
    fused = GatedAdaRms950()
    result = dict(card=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
                  library=Path(fused.library._name).name, cases=[])
    for rows in (50, 1, 65, 100):
        for gated in (True, False):
            trials = 128 if rows == 50 else 4
            mismatches = 0
            max_abs = 0.0
            for _ in range(trials):
                args = inputs(rows, gated)
                expected, residual = gated_ada_torch(*args)
                actual, updated = fused(*args)
                torch.testing.assert_close(updated, residual, rtol=0, atol=0)
                diff = (actual.float() - expected.float()).cpu().numpy()
                if not np.isfinite(diff).all():
                    raise ValueError("Non-finite normalization output")
                mismatches += int(np.count_nonzero(diff))
                max_abs = max(max_abs, float(np.abs(diff).max()))
            case = dict(rows=rows, gated=gated, trials=trials,
                        norm_mismatches=mismatches, norm_max_abs=max_abs)
            if rows == 50:
                case.update(torch_us=replay_us(gated_ada_torch, args),
                            fused_us=replay_us(fused, args))
            result["cases"].append(case)
    print(json.dumps(result, indent=2))
    if any(case["norm_mismatches"] for case in result["cases"]):
        raise AssertionError("Fused normalization differs from the Torch reference")


if __name__ == "__main__":
    main()
