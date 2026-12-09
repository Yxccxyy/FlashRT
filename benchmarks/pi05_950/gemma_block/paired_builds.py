"""Compare two builds of the single-layer Gemma kernel.

Pass --old-library PATH for the reference. FLASHRT_NPU_LIBRARY_950 selects
the candidate library, which also supplies every non-Mega kernel on both sides.
The reference and candidate must use the same workspace layout and weight ABI.
"""
import argparse
import copy
import ctypes
import hashlib
from pathlib import Path

from paired import paired_replay, summarize


def compare(reference, old, new):
    from flash_rt.npu.core import abi
    from flash_rt.npu.core.native_kernels import GemmaBlock950

    projection = new._prefix_projection
    if getattr(projection, "gemma_block", None) is None:
        raise RuntimeError("The candidate library must enable FLASHRT_NPU_GEMMA_MEGA")
    candidate = Path(projection.library._name).resolve(strict=True)
    if reference.samefile(candidate):
        raise ValueError("Reference and candidate point to the same library")
    library = ctypes.CDLL(str(reference))
    abi.verify(library, "reference Gemma block", expected_soc=abi.SOC_950DT)
    block = GemmaBlock950.try_create(library)
    if block is None:
        raise RuntimeError(f"{reference} does not export flashrt_npu_gemma_block")
    if ctypes.cast(block.launch, ctypes.c_void_p).value == ctypes.cast(
            projection.gemma_block.launch, ctypes.c_void_p).value:
        raise RuntimeError("Both builds resolved to the same Gemma entry point")

    # paired_replay shares the model weights. Copy only the adapter so the
    # final KV-only projection and the rest of the model use identical kernels.
    old._prefix_projection = copy.copy(projection)
    old._prefix_projection.gemma_block = block
    return {name: hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in (("old", reference), ("new", candidate))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--old-library", type=Path, help="reference 950 shared object")
    args, replay_args = parser.parse_known_args()
    if not args.old_library and not any(opt in replay_args for opt in ("-h", "--help")):
        parser.error("--old-library PATH is required")
    hashes = {}

    def configure(old, new):
        hashes.update(compare(args.old_library.resolve(strict=True), old, new))
        print("Gemma library SHA-256", hashes, flush=True)

    def profile(out, *inputs):
        def report(root, is_new):
            # Enforce 17 complete blocks plus two final-layer launches on both sides.
            result = summarize(root, mega=True)
            result["library_sha256"] = hashes["new" if is_new else "old"]
            return result
        return paired_replay.profile_pair(out, *inputs, report)

    paired_replay.main(__doc__, profile=profile, keep_action_qkv=True, keep_action_out=True,
                       keep_prefill=True, compare_latest=configure, argv=replay_args, horizon=None)


if __name__ == "__main__":
    main()
