"""Interleave two complete graphs per observation to control shared-card drift."""
import argparse
import copy
import csv
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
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
                                precision="bf16", use_fp8=False, action_horizon=50,
                                num_steps=10, num_views=2)
    new = model.pipeline
    # Share immutable inputs and non-Down weights. Give each path its own
    # captured graphs and reconstruct exact dense matrices only for CANN.
    old = copy.copy(new)
    old._runners, old._lat, old.wfast = {}, [], dict(new.wfast)
    old.wfast.pop("action_down_kernel")
    for i in range(fast.DEC_L):
        p = f"{fast._DP}.{i}.mlp.down_proj"
        panels = old.wfast.pop(p + ".packed")
        old.wfast[p + ".weight"] = panels.transpose(1, 2).reshape(1024, 4096).contiguous()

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
            noise = rng.standard_normal((50, 32), dtype=np.float32)
            order = [("old", old), ("new", new)]
            if i % 2:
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
            for key in ("raw_actions", "actions"):
                if outputs[0][key].tobytes() != outputs[1][key].tobytes():
                    raise AssertionError((phase, i, key))
            if phase == "timed":
                row["saved"] = row["old"] - row["new"]
                records.append(row)
        print(phase, len(frames), flush=True)
    with (args.out / "frames.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    summary = dict(card=os.environ["ASCEND_RT_VISIBLE_DEVICES"], frames=len(records),
                   bitwise_equal=True, faster=sum(r["saved"] > 0 for r in records))
    for key in ("old", "new", "saved"):
        summary[key + "_ms"] = dict(zip(("p05", "p50", "p95", "max"),
                                        np.percentile([r[key] for r in records], [5, 50, 95, 100]).tolist()))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
