"""Build a comparison library in a temporary source copy, without serving switches."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gemma_block"))
from reuse.build_reference import stage as stage_baseline


def replace_once(path, old, new):
    text = path.read_text()
    if text.count(old) != 1:
        raise ValueError(f"Check the comparison against the current source in {path}")
    path.write_text(text.replace(old, new))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("original", "prime"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[4]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        src = root / "csrc/npu"
        stage_baseline(root)
        build = root / "scripts/npu/build_950.sh"
        build.parent.mkdir(parents=True)
        shutil.copy2(repo / "scripts/npu/build_950.sh", build)
        mega = src / "kernels/gemma_block_950.cpp"
        call = "    SyncAll<false>();\n    encoder_gu::run<112, true, true, 3>"
        if args.variant == "prime":
            replace_once(mega, call,
                         "    if ASCEND_IS_AIC { encoder_gu::prime_weights<112, 256, 3>(gu, rows); }\n"
                         "    SyncAll<false>();\n    encoder_gu::run<112, true, true, 3, true>")
        else:
            replace_once(mega, call, "    SyncAll<false>();\n    encoder_gu::run<112, true, true>")
            replace_once(src / "kernels/encoder_gu_950.cpp", "encoder_gu_950<112, true, true, 3>",
                         "encoder_gu_950<112, true, true>")
        env = dict(os.environ, FLASHRT_NPU_GEMMA_MEGA="1",
                   FLASHRT_NPU_BUILD_DIR=str(args.output.resolve()))
        subprocess.run(["bash", str(build)], env=env, check=True)


if __name__ == "__main__":
    main()
