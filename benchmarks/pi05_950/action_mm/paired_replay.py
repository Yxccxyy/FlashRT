"""Interleave two complete graphs per observation to control shared-card drift."""
import argparse
import copy
import csv
import json
import os
from pathlib import Path


def compare_outputs(a, b, label):
    for key in ("raw_actions", "actions"):
        if (a[key].shape != b[key].shape or a[key].dtype != b[key].dtype
                or a[key].tobytes() != b[key].tobytes()):
            raise AssertionError((label, key))


def profile_pair(out, old, new, prompt, frame, summarize):
    import numpy as np
    from torch_npu import profiler

    obs, state = frame
    noise = np.random.default_rng(19).standard_normal((old.chunk_size, 32), dtype=np.float32)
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


def restore_encoder_out(weights, fast):
    for i in range(fast.ENC_L - 1):
        prefix = f"{fast._EP}.{i}"
        projection = weights.pop(prefix + ".out.native", None)
        if projection is not None:
            weights[prefix + ".self_attn.o_proj.weight"] = projection.dense_weight()


def restore_encoder_down(weights, fast):
    # Only clone the MLP wrappers. Keep Gate/Up and all other weights shared.
    for i in range(fast.ENC_L - 1):
        key = f"{fast._EP}.{i}.mlp.native"
        if getattr(weights.get(key), "down_kernel", None) is None:
            continue
        mlp = copy.copy(weights[key])
        mlp.down = mlp.down.packed.transpose(1, 2).reshape(2048, 16384).contiguous()
        mlp.down_kernel = None
        weights[key] = mlp


def restore_action_out(weights, fast):
    if weights.pop("action_out_kernel", None) is None:
        return
    for i in range(fast.DEC_L):
        prefix = f"{fast._DP}.{i}"
        panels = weights.pop(prefix + ".out.packed")
        weights[prefix + ".self_attn.o_proj.weight"] = panels.transpose(1, 2).reshape(1024, 2048).contiguous()


def restore_action_qkv(weights, fast):
    if weights.pop("action_qkv_kernel", None) is None:
        return
    for i in range(fast.DEC_L):
        prefix = f"{fast._DP}.{i}"
        weights.pop(prefix + ".qkv.packed")
        weights[prefix + ".qkv.weight"] = fast.dense_action_qkv(weights, prefix)


def main(description, restore_dense=None, profile=None, *, prepare_new=None, standalone_gu=False,
         keep_action_qkv=False, keep_action_out=False, compare_encoder_down=False,
         compare_encoder_out=False, compare_latest=None, keep_prefill=False, argv=None, horizon=50):
    parser = argparse.ArgumentParser(description=description)
    # Only comparisons that support both action lengths opt in with horizon=None.
    if horizon is None:
        parser.add_argument("--horizon", type=int, choices=(10, 50), default=50,
                            help="Actions per prediction on both paths (default: 50)")
    else:
        parser.set_defaults(horizon=horizon)
    if profile is not None:
        parser.add_argument("--no-profile", action="store_true", help="Skip separate frame 23 traces")
    parser.add_argument("--new-first", action="store_true", help="Reverse capture and alternating replay order")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    horizon = args.horizon
    args.out.mkdir(parents=True, exist_ok=False)
    # These comparisons swap kernels after loading. Pre-captured buckets
    # would replay the original kernels on both sides of the comparison.
    os.environ["FLASHRT_PI05_STATE_PROMPT_MODE"] = "exact"
    os.environ["FLASHRT_NPU_FUSED_OPS"] = "1"
    os.environ["FLASH_RT_PALIGEMMA_TOKENIZER"] = str(args.checkpoint / "paligemma_tokenizer.model")
    os.environ.setdefault("ARROW_USER_SIMD_LEVEL", "NONE")
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    import flash_rt
    from flash_rt.datasets.libero import _decode_image
    from flash_rt.npu.models.pi05 import fast

    torch.set_num_threads(8)
    torch.manual_seed(17)
    model = flash_rt.load_model(str(args.checkpoint), config="pi05", hardware="npu",
                                precision="bf16", use_fp8=False, action_horizon=horizon,
                                num_steps=10, num_views=2)
    new = model.pipeline
    # Keep each historical comparison on its original attention and projection paths.
    if not keep_prefill:
        from flash_rt.npu.models.pi05.attention import fused_infer_attention
        new._full_attention = fused_infer_attention
    new.wfast = dict(new.wfast)
    if compare_latest is None:
        new.wfast.pop("action_fa_kernel", None)
        new.wb = dict(new.wb)
        if "vision.native" in new.wb:
            from flash_rt.npu.models.pi05.vision_950 import restore_vision_
            restore_vision_(new.wb)
        new._image_patches = None
        new.wb.pop("action_tail", None)
        new.wfe = dict(new.wfe)
        new.wfe.pop("encoder_norm", None)
    if not compare_encoder_out and compare_latest is None:
        restore_encoder_out(new.wfe, fast)
        if not compare_encoder_down:
            restore_encoder_down(new.wfe, fast)
    if not keep_action_out:
        restore_action_out(new.wfast, fast)
    if not keep_action_qkv:
        restore_action_qkv(new.wfast, fast)
    if standalone_gu:
        new.wfast.pop("action_ada_gu_kernel", None)
    # Share immutable weights and give each path its own captured graphs.
    old = copy.copy(new)
    old._runners, old._lat, old.wfast = {}, [], dict(new.wfast)
    if compare_latest is not None:
        compare_latest(old, new)
    if compare_encoder_out:
        old.wfe = dict(new.wfe)
        restore_encoder_out(old.wfe, fast)
    if compare_encoder_down:
        old.wfe = dict(new.wfe)
        restore_encoder_down(old.wfe, fast)
    if restore_dense is not None:
        restore_dense(old.wfast, fast)
    if prepare_new is not None:
        new.wfast = dict(new.wfast)
        prepare_new(new.wfast, fast)

    episode = json.loads((args.data / "episodes.jsonl").read_text().splitlines()[0])
    rows = pq.read_table(args.data / "episode_000000.parquet").to_pylist()
    assert len(rows) == episode["length"]
    stats = new.norm_stats["state"]
    mean, std = (np.asarray(stats[k], np.float32) for k in ("mean", "std"))
    frames = [({"images": [_decode_image(r[k]) for k in ("image", "wrist_image")]},
               (np.asarray(r["state"], np.float32) - mean) / (std + 1e-8)) for r in rows]
    records = []
    for phase in ("warmup", "timed"):
        rng = np.random.default_rng(19)
        for i, (obs, state) in enumerate(frames):
            noise = rng.standard_normal((horizon, 32), dtype=np.float32)
            order = [("old", old), ("new", new)]
            if bool(i % 2) != args.new_first:
                order.reverse()
            row = dict(frame=i, first=order[0][0])
            outputs = []
            for name, pipe in order:
                n = len(pipe._runners)
                pipe.set_prompt(episode["tasks"][0], state=state)
                if phase == "timed" and len(pipe._runners) != n:
                    raise RuntimeError("unexpected capture during measurement")
                outputs.append(pipe.infer(obs, noise=noise))
                row[name] = pipe._lat[-1]
            compare_outputs(*outputs, (phase, i))
            if phase == "timed":
                row["saved"] = row["old"] - row["new"]
                records.append(row)
        print(phase, len(frames), flush=True)
    with (args.out / "frames.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    summary = dict(horizon=horizon, card=os.environ["ASCEND_RT_VISIBLE_DEVICES"], frames=len(records),
                   bitwise_equal=True, new_first=args.new_first, faster=sum(r["saved"] > 0 for r in records))
    for key in ("old", "new", "saved"):
        summary[key + "_ms"] = dict(zip(("p05", "p50", "p95", "max"),
                                        np.percentile([r[key] for r in records], [5, 50, 95, 100]).tolist()))
    if profile is not None and not args.no_profile:
        summary["profiles"] = profile(args.out, old, new, episode["tasks"][0], frames[23])
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)
