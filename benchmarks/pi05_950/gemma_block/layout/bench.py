"""Compare GateUp output layouts, Down reads and both launches together on 950DT."""
import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np
import torch
import torch_npu  # noqa: F401


def unpack(tensor, layout):
    if not layout:
        return tensor
    rows = tensor.shape[0]
    if layout == -16:
        tile = ((rows + 63) // 64) * 16
        return torch.cat([unpack(block, 16) for block in tensor.split(tile)])
    return tensor.view(-1, rows, layout).transpose(0, 1).reshape(rows, 16384)


def exact(label, ref, actual):
    diff = ref.view(torch.int16) != actual.view(torch.int16)
    if diff.any():
        pos = tuple(diff.nonzero()[0].tolist())
        raise AssertionError(f"{label}: {int(diff.sum())} mismatches, first {pos}: "
                             f"{ref[pos]} vs {actual[pos]}")


def stats(samples):
    return dict(zip(("p10", "p50", "p90"), np.percentile(samples, [10, 50, 90]).tolist()))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--rows", type=int, default=666)
    parser.add_argument("--layouts", type=int, nargs="+", default=[0, 128, 256, 16, -16])
    parser.add_argument("--rounds", type=int, default=40)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    rows = args.rows
    if not 513 <= rows <= 768 or args.rounds < 1:
        parser.error("expected 513..768 rows and positive rounds")
    layouts = list(dict.fromkeys([0] + args.layouts))
    lib = C.CDLL(str(args.library.resolve()))
    for fn, pointers in ((lib.layout_gu, 4), (lib.layout_down, 5)):
        fn.argtypes = [C.c_void_p] * pointers + [C.c_int, C.c_int]
        fn.restype = C.c_int

    torch.set_num_threads(4)
    torch.manual_seed(19)
    rng = random.Random(19)
    x, residual = torch.randn(2, rows, 2048).bfloat16().npu().unbind()
    gate = torch.randn(64, 2, 128, 256, 16).mul_(2048 ** -0.5).bfloat16().npu()
    down = torch.randn(8, 1024, 256, 16).mul_(16384 ** -0.5).bfloat16().npu()
    # Separate addresses model 17 layers without holding copies for each candidate.
    weights = [(gate, down)]
    if not args.check_only:
        weights.extend((gate.clone(), down.clone()) for _ in range(16))
    scratch = x.new_empty(rows, 16384)
    y = torch.empty_like(x)
    stream = torch.npu.Stream()
    torch.npu.synchronize()

    def launch(kind, layout, wg, wd):
        src = inputs[layout] if kind == "down" else scratch
        if kind != "down":
            rc = lib.layout_gu(stream.npu_stream, x.data_ptr(), wg.data_ptr(),
                               scratch.data_ptr(), rows, layout)
            if rc:
                raise RuntimeError(f"layout_gu({layout}) returned {rc}")
        if kind != "gu":
            rc = lib.layout_down(stream.npu_stream, src.data_ptr(), wd.data_ptr(),
                                 residual.data_ptr(), y.data_ptr(), rows, layout)
            if rc:
                raise RuntimeError(f"layout_down({layout}) returned {rc}")

    report = dict(rows=rows, layouts=layouts, seed=19,
                  card=os.getenv("ASCEND_RT_VISIBLE_DEVICES"),
                  library_sha256=hashlib.sha256(args.library.read_bytes()).hexdigest())
    inputs, graphs = {}, {}
    with torch.npu.stream(stream):
        for layout in layouts:
            scratch.fill_(float("nan"))
            y.fill_(float("nan"))
            launch("pair", layout, gate, down)
            h, result = unpack(scratch.cpu(), layout), y.cpu()
            if layout == 0:
                ref_h, ref_y = h, result
                if not torch.isfinite(h).all() or not torch.isfinite(result).all():
                    raise ValueError("nonfinite reference")
            exact(f"GateUp {layout}", ref_h, h)
            exact(f"pair {layout}", ref_y, result)
            # Fixed Down inputs must survive shuffled replays of other layouts.
            inputs[layout] = scratch.clone()
            y.fill_(float("nan"))
            launch("down", layout, gate, down)
            exact(f"Down {layout}", ref_y, y.cpu())
            print(f"L={rows}, layout={layout}: bitwise equal", flush=True)
            if args.check_only:
                continue
            for kind in ("gu", "down", "pair"):
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=stream):
                    for wg, wd in weights:
                        launch(kind, layout, wg, wd)
                scratch.fill_(float("nan"))
                y.fill_(float("nan"))
                graph.replay()
                if kind != "down":
                    exact(f"{kind} replay GateUp {layout}", ref_h, unpack(scratch.cpu(), layout))
                if kind != "gu":
                    exact(f"{kind} replay Down {layout}", ref_y, y.cpu())
                graphs[layout, kind] = graph
        report["bitwise_equal"] = True
        if graphs:
            keys = list(graphs)
            samples = {key: [] for key in keys}
            start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
            for i in range(5 + args.rounds):
                rng.shuffle(keys)
                for key in keys:
                    start.record()
                    graphs[key].replay()
                    end.record()
                    stream.synchronize()
                    if i >= 5:
                        samples[key].append(start.elapsed_time(end) * 1000 / len(weights))
            report.update(weight_copies=len(weights), warmup=5, rounds=args.rounds, us={})
            for layout in layouts:
                times = {kind: stats(samples[layout, kind]) for kind in ("gu", "down", "pair")}
                times["pair_saved_vs_0"] = stats(np.subtract(samples[0, "pair"], samples[layout, "pair"]))
                report["us"][layout] = times
                print(layout, {k: round(v["p50"], 3) for k, v in times.items()}, flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
