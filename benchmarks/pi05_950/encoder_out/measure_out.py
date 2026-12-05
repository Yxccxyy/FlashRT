"""Compare Gemma output projection and AddRMSNorm with CANN, rotating weights and checking BF16 bits."""
import argparse
import ctypes as C
import json
import os
from pathlib import Path

LIBRARY = Path(__file__).resolve().parents[1] / "runtime/encoder_out/bench.so"
DEFAULTS = ["176x256x0", "176x256x1"]
OUTPUTS = ("projection", "norm", "updated")


def config(name):
    m, n, fused = map(int, name.split("x"))
    if min(m, n) < 1 or 2048 % n or fused not in (0, 1):
        raise ValueError("expected MxNxFused with N dividing 2048 and Fused in {0,1}")
    return m, n, fused


def pack(w, n):
    return w.reshape(2048 // n, n, 128, 16).transpose(1, 2).contiguous()


def add_norm(projection, residual, gamma):
    import torch_npu

    norm, _, updated = torch_npu.npu_add_rms_norm(residual, projection, gamma, 1e-6)
    return projection, norm, updated.to(residual.dtype)


class Candidate:
    def __init__(self, m, n, fused):
        self.params = m, n, fused
        self.library = C.CDLL(str(LIBRARY))
        self.launch = self.library.flashrt_eo
        self.launch.argtypes = [C.c_void_p] * 8 + [C.c_int] * 4
        self.launch.restype = C.c_int

    def __call__(self, x, packed, residual, gamma):
        import torch

        _, n, fused = self.params
        rows = x.shape[0]
        inputs = x, packed, residual, gamma
        shapes = (rows, 2048), (2048 // n, 128, n, 16), (rows, 2048), (2048,)
        for t, shape in zip(inputs, shapes):
            if (t.shape != shape or t.dtype != torch.bfloat16 or not t.is_contiguous()
                    or t.device != x.device or t.device.type != "npu"):
                raise ValueError(f"expected contiguous BF16 NPU tensor {shape}")
        outputs = tuple(torch.empty_like(x) for _ in OUTPUTS)
        rc = self.launch(torch.npu.current_stream(x.device).npu_stream,
                         *(t.data_ptr() for t in inputs + outputs), rows, *self.params)
        if rc:
            raise RuntimeError(f"encoder output launch {self.params} returned {rc}")
        return outputs if fused else add_norm(outputs[0], residual, gamma)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", default=DEFAULTS, metavar="MxNxFused")
    parser.add_argument("--rows", type=int, default=666)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=24)
    parser.add_argument("--seed", type=int, default=571)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--profile", help="Launch cann or one MxNxFused variant five times for msprof")
    args = parser.parse_args()
    names = [args.profile] if args.profile else ["cann", *args.variants]
    if min(args.rows, args.layers, args.rounds) < 1 or len(set(names)) != len(names):
        parser.error("use positive rows, layers and rounds and distinct variants")
    try:
        configs = {k: config(k) for k in names if k != "cann"}
    except ValueError as exc:
        parser.error(f"invalid M x N x fused: {exc}")

    import numpy as np
    import torch
    import torch_npu

    torch.set_num_threads(4)
    torch.manual_seed(args.seed)

    def cann(x, weight, residual, gamma):
        return add_norm(torch.nn.functional.linear(x, weight), residual, gamma)

    cases = {"cann": cann, **{k: Candidate(*v) for k, v in configs.items()}}
    widths = {k: configs[k][1] if k != "cann" else 0 for k in names}
    layers = 1 if args.profile else args.layers
    x = torch.randn(args.rows, 2048).bfloat16().npu()
    residual = torch.randn(args.rows, 2048).bfloat16().npu()
    gamma = [(1 + torch.randn(2048) / 4).bfloat16().npu() for _ in range(layers)]
    weights = {n: [] for n in sorted(set(widths.values()))}
    for _ in range(layers):
        dense = (torch.randn(2048, 2048) / (2048 ** 0.5)).bfloat16()
        for n in weights:
            weights[n].append((pack(dense, n) if n else dense).npu())

    def run(name, layer):
        return cases[name](x, weights[widths[name]][layer], residual, gamma[layer])

    if args.profile:
        torch.npu.synchronize()
        for _ in range(5):
            run(args.profile, 0)
        torch.npu.synchronize()
        return

    graphs, outputs = {}, {}
    samples = {k: [] for k in names}
    errors = {k: {field: dict(mismatched_outputs=0, differing_elements=0, max_abs=0.0)
                  for field in OUTPUTS} for k in configs}
    examples = []
    warmup = len(names)
    torch.npu.synchronize()
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        for name in names:
            for _ in range(5):
                run(name, 0)
            graphs[name] = torch.npu.NPUGraph()
            with torch.npu.graph(graphs[name], stream=stream):
                outputs[name] = [run(name, layer) for layer in range(layers)]
        start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
        for i in range(warmup + args.rounds):
            x.copy_(torch.randn(args.rows, 2048).bfloat16())
            residual.copy_(torch.randn(args.rows, 2048).bfloat16())
            stream.synchronize()
            j = i % len(names)
            for name in names[j:] + names[:j]:
                start.record()
                graphs[name].replay()
                end.record()
                stream.synchronize()
                if i >= warmup:
                    samples[name].append(start.elapsed_time(end) * 1000 / layers)
            # Compare BF16 bits (including signed zero) outside the measured interval.
            for layer, ref in enumerate(outputs["cann"]):
                expected = [t.cpu() for t in ref]
                for name in configs:
                    for field, a, t in zip(OUTPUTS, expected, outputs[name][layer]):
                        actual = t.cpu()
                        diff = actual.view(torch.int16) != a.view(torch.int16)
                        count = int(diff.sum())
                        if not count:
                            continue
                        delta = float((actual.float() - a.float()).abs().max())
                        if not np.isfinite(delta):
                            raise ValueError(f"non-finite {field} in {name} iteration {i} layer {layer}")
                        err = errors[name][field]
                        if not err["mismatched_outputs"]:
                            row, col = diff.nonzero()[0].tolist()
                            examples.append(dict(variant=name, field=field, iteration=i, layer=layer,
                                                 row=row, col=col, expected=float(a[row, col]),
                                                 actual=float(actual[row, col])))
                        err["mismatched_outputs"] += 1
                        err["differing_elements"] += count
                        err["max_abs"] = max(err["max_abs"], delta)

    def percentile(series, q):
        return {k: float(np.percentile(v, q)) for k, v in series.items()}

    saved = {k: np.subtract(samples["cann"], samples[k]) for k in configs}
    result = dict(card=os.getenv("ASCEND_RT_VISIBLE_DEVICES"), device=torch.npu.get_device_name(0),
                  torch=torch.__version__, torch_npu=torch_npu.__version__, seed=args.seed,
                  rows=args.rows, layers=layers, warmup=warmup, rounds=args.rounds, variants=args.variants,
                  checked_outputs_per_variant=layers * (warmup + args.rounds),
                  bitwise_equal={k: not any(e["differing_elements"] for e in fields.values())
                                 for k, fields in errors.items()}, examples=examples,
                  errors=errors, p50_us=percentile(samples, 50), p95_us=percentile(samples, 95),
                  paired_saved_p50_us=percentile(saved, 50), samples_us=samples)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "samples_us"}, indent=2))
    if not all(result["bitwise_equal"].values()):
        raise SystemExit("Candidate outputs differ from CANN")


if __name__ == "__main__":
    main()
