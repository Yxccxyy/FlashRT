"""Launch each production SigLIP kernel with CPU-prepared inputs for msprof."""
import argparse
import ctypes
import csv
from pathlib import Path
import statistics

import torch

from flash_rt.npu.models.pi05 import vision_950 as v


def launch(library):
    import torch_npu  # noqa: F401

    torch.set_num_threads(4)
    torch.manual_seed(187)
    if library:
        kernel = v.Vision950.__new__(v.Vision950)
        kernel.bind(ctypes.CDLL(str(library.resolve())))
    else:
        kernel = v.Vision950()

    def rand(*shape):
        return torch.randn(*shape).bfloat16().npu()

    def pair(k, n, tile):
        return tuple(a.npu() for a in v.pack((torch.randn(n, k) / k**0.5).bfloat16(),
                                             torch.randn(n), tile))

    x = rand(512, 1152)
    attention = rand(512, 1280)
    lang = rand(154, 2048)
    norm = (rand(1152), rand(1152))
    qkv = pair(1152, 3840, v.QKV_TILE)
    out = pair(1280, 1152, v.RESIDUAL_TILE)
    fc1 = pair(1152, 4352, v.FC1_TILE)
    fc2 = pair(4352, 1152, v.RESIDUAL_TILE)
    projector = pair(1152, 2048, v.PROJECT_TILE)
    for _ in range(3):
        xn = kernel.norm(x, norm)
        kernel.qkv(xn, qkv)
        skip, xn = kernel.residual(attention, out, x, norm)
        h = kernel.fc1(xn, fc1)
        _, xn = kernel.residual(h, fc2, skip, norm)
        kernel.project(xn, projector, lang)
    torch.npu.synchronize()


def summarize(root):
    rows = []

    def read(folder, prefix):
        path, = folder.glob(prefix + "_*.csv")
        with path.open() as f:
            return list(csv.DictReader(f))

    for path in sorted(root.rglob("OpBasicInfo_*.csv")):
        info, = read(path.parent, "OpBasicInfo")
        name = info["Op Name"]
        if "vision_" not in name:
            raise ValueError(name)
        pipes = read(path.parent, "PipeUtilization")

        def mean(field, scale=1):
            vals = [float(r[field]) for r in pipes if r[field] not in ("NA", "")]
            return round(statistics.mean(vals) * scale, 4) if vals else ""

        stage = name.split("vision_", 1)[1].split("_950", 1)[0]
        if stage == "residual":
            stage = "fc2" if "Li4352E" in name else "out"
        rows.append(dict(stage=stage, launch=path.parent.name, us=info["Task Duration(us)"],
                         cube_us=mean("aic_cube_time(us)"), cube_pct=mean("aic_cube_ratio", 100),
                         mte2_us=mean("aic_mte2_time(us)"), mte2_pct=mean("aic_mte2_ratio", 100),
                         vec_us=mean("aiv_vec_time(us)"), vec_pct=mean("aiv_vec_ratio", 100),
                         kernel=name))
    if len(rows) != 18 or len({r["stage"] for r in rows}) != 6:
        raise RuntimeError("Expected three launches each of six vision kernels")
    with (root / "msprof.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--summarize", type=Path)
    args = parser.parse_args()
    if args.summarize:
        summarize(args.summarize)
    else:
        launch(args.library)
