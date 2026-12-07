#!/usr/bin/env bash
# Alternate two independently built 950DT checkouts on the same LIBERO episode.
set -euo pipefail
if [[ $# != 1 || ! ${ASCEND_RT_VISIBLE_DEVICES:-} =~ ^[0-9]+$ ]]; then
    echo "Usage: ASCEND_RT_VISIBLE_DEVICES=<one physical card> bash $0 OLD_CHECKOUT" >&2
    exit 1
fi
old=$(realpath "$1")
new=$(cd "$(dirname "$0")/../../../.." && pwd -P)
D="$new/benchmarks/pi05_950"
checkpoint=$(realpath "${FLASH_RT_PI05_CKPT:-$new/../../.pi05_assets/lerobot_pi05_libero_v044}")
library=flash_rt/npu/lib/libflashrt_npu_950.so
if [[ "$old" == "$new" || ! -f "$old/$library" || ! -f "$new/$library" ]]; then
    echo "Expected distinct old and new checkouts with built $library" >&2
    exit 1
fi
export ARROW_USER_SIMD_LEVEL=NONE FLASHRT_NPU_FUSED_OPS=1
mkdir -p "$D/runtime/action_mm"
run=$(mktemp -d "$D/runtime/action_mm/down.XXXXXXXX")
echo "$run"

replay() {
    local out="$run/$1" repo="$2" f
    date -Iseconds >> "$run/devices.log"
    npu-smi info >> "$run/devices.log"
    (cd "$repo"
     export PYTHONPATH="$repo:${PYTHONPATH:-}" FLASHRT_NPU_LIBRARY_950="$repo/$library"
     FLASHRT_BENCH_HORIZON=50 python benchmarks/pi05_950/measure.py --checkpoint "$checkpoint" \
        --data "$D/runtime/data" --out "$out" --profile "$out/trace")
    python "$D/summarize_trace.py" --profile "$out/trace" --out "$out"
    for f in tokens.json actions.npy raw_reference.npy; do
        cmp "$out/$f" "$D/baseline/$f"
    done
}

replay before "$old"
replay candidate "$new"
replay candidate2 "$new"
replay before2 "$old"
python "$D/action_mm/model_trace.py" "$run"/{before,candidate,candidate2,before2} > "$run/model.csv"
cat "$run/model.csv"
