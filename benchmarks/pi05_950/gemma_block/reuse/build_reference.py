"""Rebuild the pre-reuse Mega kernel or keep exactly one optimization."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
CHANGES = ("qkv", "rms", "overlap")


def stage(root, variant="base"):
    """Copy the current kernels, then undo the other independent changes."""
    if variant not in ("base", *CHANGES):
        raise ValueError(variant)
    src = root / "csrc/npu"
    shutil.copytree(REPO / "csrc/npu", src)
    for change in CHANGES:
        if change != variant:
            patch = HERE / f"revert_{change}.patch"
            subprocess.run(["patch", "--batch", "--forward", "--fuzz=0", "-p1", "-i", str(patch)],
                           cwd=src / "kernels", check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("base", *CHANGES))
    parser.add_argument("output", type=Path, help="library output directory")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        stage(root, args.variant)
        script = root / "scripts/npu/build_950.sh"
        script.parent.mkdir(parents=True)
        shutil.copy2(REPO / "scripts/npu/build_950.sh", script)
        env = dict(os.environ, FLASHRT_NPU_GEMMA_MEGA="1",
                   FLASHRT_NPU_BUILD_DIR=str(args.output.resolve()))
        subprocess.run(["bash", str(script)], env=env, check=True)


if __name__ == "__main__":
    main()
