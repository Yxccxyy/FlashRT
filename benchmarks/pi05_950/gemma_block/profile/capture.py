"""Profile one warmed LIBERO graph per metric and retain CANN op_summary exports."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch_npu import profiler
import flash_rt
from flash_rt.datasets.libero import _decode_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    # These comparisons swap kernels after loading. Pre-captured buckets
    # would replay the original kernels on both sides of the comparison.
    os.environ["FLASHRT_PI05_STATE_PROMPT_MODE"] = "exact"
    os.environ["FLASHRT_NPU_FUSED_OPS"] = "1"
    os.environ["FLASH_RT_PALIGEMMA_TOKENIZER"] = str(args.checkpoint / "paligemma_tokenizer.model")
    torch.set_num_threads(8)
    torch.manual_seed(17)
    model = flash_rt.load_model(str(args.checkpoint), config="pi05", hardware="npu",
                                precision="bf16", use_fp8=False, action_horizon=50,
                                num_steps=10, num_views=2)
    mega = model.pipeline
    if getattr(mega._prefix_projection, "gemma_block", None) is None:
        raise RuntimeError("Build with FLASHRT_NPU_GEMMA_MEGA=1 and select that library")
    library = Path(mega._prefix_projection.library._name)
    print("library", library, hashlib.sha256(library.read_bytes()).hexdigest(), flush=True)
    split = copy.copy(mega)
    split._runners, split._lat = {}, []
    split._prefix_projection = copy.copy(mega._prefix_projection)
    split._prefix_projection.gemma_block = None
    episode = json.loads((args.data / "episodes.jsonl").read_text().splitlines()[0])
    row = pq.read_table(args.data / "episode_000000.parquet").slice(23, 1).to_pylist()[0]
    obs = {"images": [_decode_image(row[k]) for k in ("image", "wrist_image")]}
    mean, std = (np.asarray(mega.norm_stats["state"][k], np.float32) for k in ("mean", "std"))
    state = (np.asarray(row["state"], np.float32) - mean) / (std + 1e-8)
    noise = np.random.default_rng(19).standard_normal((50, 32), dtype=np.float32)
    ref = None
    for name, pipe in (("mega", mega), ("split", split)):
        pipe.set_prompt(episode["tasks"][0], state=state)
        for _ in range(10):
            result = pipe.infer(obs, noise=noise)
        if ref is None:
            ref = result
        for metric in ("PipeUtilization", "Memory", "ArithmeticUtilization", "L2Cache"):
            root = args.out / name / metric
            config = profiler._ExperimentalConfig(
                profiler_level=profiler.ProfilerLevel.Level1,
                aic_metrics=getattr(profiler.AiCMetrics, metric), data_simplification=False)
            torch.npu.synchronize()
            with profiler.profile(activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
                                  record_shapes=True, experimental_config=config,
                                  on_trace_ready=profiler.tensorboard_trace_handler(str(root))) as trace:
                actual = pipe.infer(obs, noise=noise)
                torch.npu.synchronize()
                trace.step()
            for key in ("raw_actions", "actions"):
                if actual[key].tobytes() != ref[key].tobytes():
                    raise AssertionError((name, metric, key))
            print(name, metric, "verified", flush=True)


if __name__ == "__main__":
    main()
