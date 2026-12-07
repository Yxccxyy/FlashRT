"""Compile a GateUp/Down layout or O residual experiment in a temporary source tree."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reuse.build_reference import stage as stage_baseline


def stage(root, residual=False):
    here = Path(__file__).resolve().parent
    kernels = root / "csrc/npu/kernels"
    stage_baseline(root)
    if not residual:
        shutil.copy2(here / "encoder_gu_nz_950.h", kernels)
    patch = "residual.patch" if residual else "layout.patch"
    subprocess.run(["patch", "--batch", "--fuzz=0", "-p1", "-i", str(here / patch)],
                   cwd=kernels, check=True)


def build(layout, output):
    repo = Path(__file__).resolve().parents[4]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        stage(root, layout == "residual")
        script = root / "scripts/npu/build_950.sh"
        script.parent.mkdir(parents=True)
        shutil.copy2(repo / "scripts/npu/build_950.sh", script)
        block = root / "csrc/npu/kernels/gemma_block_950.cpp"
        code = block.read_text()
        variants = () if layout == "residual" else (
            ("encoder_gu::run<112, true, true, 3", ", false"),
            ("encoder_down::run<M, 256, 64, 128, 4", ""),
        )
        for prefix, extra in variants:
            code, count = re.subn(re.escape(prefix) + r"[^>]*>", f"{prefix}{extra}, {layout}>", code)
            if count != 1:
                raise ValueError(f"Check layout dispatch for {prefix}")
        block.write_text(code)
        env = dict(os.environ, FLASHRT_NPU_GEMMA_MEGA="1",
                   FLASHRT_NPU_BUILD_DIR=str(output.resolve()))
        subprocess.run(["bash", str(script)], env=env, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("layout", choices=("0", "128", "256", "16", "-16", "residual"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.layout, args.output)
