"""Compare the profiled NPU output with the independent FlashRT FP32 CPU path."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path

os.environ.setdefault("ARROW_USER_SIMD_LEVEL", "NONE")
import numpy as np
import pyarrow.parquet as pq
import torch
from flash_rt.datasets.libero import _decode_image
from flash_rt.npu.models.pi05 import pipeline
from flash_rt.npu.verify import parity_metrics

parser = argparse.ArgumentParser()
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--data", type=Path, required=True)
args = parser.parse_args()
torch.set_num_threads(8)
meta = json.loads((args.out / "summary.json").read_text())["metadata"]
tokens = json.loads((args.out / "tokens.json").read_text())
length = Counter(map(len, tokens)).most_common(1)[0][0]
index = next(i for i, ids in enumerate(tokens) if len(ids) == length)
row = pq.read_table(args.data / "episode_000000.parquet").slice(index, 1).to_pylist()[0]
images = np.stack([_decode_image(row[k]) for k in ("image", "wrist_image")])
images = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 127.5 - 1
noise = np.random.default_rng(19).standard_normal((meta["horizon"], 32), dtype=np.float32)
weights = pipeline.load_weights_fp32(str(Path(meta["checkpoint"]) / "model.safetensors"))
with torch.inference_mode():
    cpu = pipeline.sample(images, torch.tensor(tokens[index]), torch.from_numpy(noise),
                          weights, num_steps=meta["steps"]).numpy()
npu = np.load(args.out / "raw_reference.npy")
result = dict(frame=index, length=length, raw_32=parity_metrics(npu, cpu),
              raw_first_7=parity_metrics(npu[:, :7], cpu[:, :7]))
print(result)
(args.out / "parity.json").write_text(json.dumps(result, indent=2) + "\n")
