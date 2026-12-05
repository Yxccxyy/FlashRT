"""Check the three-camera fallback with a synthetic third view, without timing it."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def run(args):
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    import flash_rt
    from flash_rt.datasets.libero import _decode_image

    torch.set_num_threads(8)
    torch.manual_seed(17)
    os.environ["FLASH_RT_PALIGEMMA_TOKENIZER"] = str(args.checkpoint / "paligemma_tokenizer.model")
    model = flash_rt.load_model(str(args.checkpoint), config="pi05", hardware="npu",
                                precision="bf16", use_fp8=False, action_horizon=50,
                                num_steps=10, num_views=3)
    pipe = model.pipeline
    if "vision.native" in pipe.wb:
        raise AssertionError("The two-camera SigLIP kernel cannot process three views")
    stats = pipe.norm_stats["state"]
    mean, std = (np.asarray(stats[k], np.float32) for k in ("mean", "std"))
    episode = json.loads((args.data / "episodes.jsonl").read_text().splitlines()[0])
    rows = pq.read_table(args.data / "episode_000000.parquet").to_pylist()
    rng = np.random.default_rng(19)
    results = {}
    for i in (0, 23, len(rows) - 1):
        row = rows[i]
        state = (np.asarray(row["state"], np.float32) - mean) / (std + 1e-8)
        images = [_decode_image(row[k]) for k in ("image", "wrist_image")]
        images.append(np.ascontiguousarray(np.asarray(images[1])[:, ::-1]))
        pipe.set_prompt(episode["tasks"][0], state=state)
        out = pipe.infer({"images": images}, noise=rng.standard_normal((50, 32), dtype=np.float32))
        for key in ("raw_actions", "actions"):
            results[f"{i}_{key}"] = out[key]
    np.savez(args.save, **results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--save", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.save:
        return run(args)
    import numpy as np
    with tempfile.TemporaryDirectory() as root:
        paths = [Path(root) / f"{i}.npz" for i in (0, 1)]
        for i, path in enumerate(paths):
            subprocess.run([sys.executable, *sys.argv, "--save", str(path)], check=True,
                           env={**os.environ, "FLASHRT_NPU_FUSED_OPS": str(i)})
        with np.load(paths[0]) as ref, np.load(paths[1]) as actual:
            for key in ref.files:
                a, b = ref[key], actual[key]
                if a.shape != b.shape or a.dtype != b.dtype or a.tobytes() != b.tobytes():
                    raise AssertionError(f"Three-view outputs differ at {key}")
    print("Three synthetic three-view observations matched with fusion off and on.")


if __name__ == "__main__":
    main()
