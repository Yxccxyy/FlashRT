#!/usr/bin/env bash
# On-device experiment. Use one physical card and separate result directories.
set -euo pipefail
cd "$(dirname "$0")/../../.."
D="$PWD/benchmarks/pi05_950"
card=${ASCEND_RT_VISIBLE_DEVICES:?Select one physical NPU}
[[ $card =~ ^[0-9]+$ ]] || { echo "Expected one physical card ID" >&2; exit 1; }
export PYTHONPATH="$PWD:${PYTHONPATH:-}" ARROW_USER_SIMD_LEVEL=NONE FLASHRT_NPU_FUSED_OPS=1
mkdir -p "$D/runtime/gu950"
R=$(mktemp -d "$D/runtime/gu950/run.XXXXXXXX")
echo "$R"
record_load() {
    date -Iseconds >> "$R/devices.log"
    npu-smi info >> "$R/devices.log"
}
profile() {
    local name=$1
    shift
    record_load
    mkdir "$R/$name"
    (cd "$R/$name"
     msprof op --output="$PWD" --launch-count=5 --warm-up=10 --replay-mode=kernel \
        --aic-metrics=PipeUtilization,Memory,ArithmeticUtilization,L2Cache \
        "$(which python)" "$D/measure_encoder_gu.py" --profile "$name" --calls 5 "$@")
}
replay() {
    local out="$R/$1" repo="$2"
    record_load
    (cd "$repo"
     PYTHONPATH="$repo:$PYTHONPATH" FLASHRT_NPU_LIBRARY_950="$repo/flash_rt/npu/lib/libflashrt_npu_950.so" \
        FLASHRT_BENCH_HORIZON=50 python benchmarks/pi05_950/measure.py --checkpoint "$D/../../../../.pi05_assets/lerobot_pi05_libero_v044" \
        --data "$D/runtime/data" --out "$out" --profile "$out/trace")
    python "$D/summarize_trace.py" --profile "$out/trace" --out "$out"
    for f in tokens.json actions.npy raw_reference.npy; do
        cmp "$out/$f" "$D/baseline/$f"
    done
}
case ${1:-} in
    baseline)
        for op in gate up down; do profile "$op"; done
        ;;
    sweep)
        record_load
        python "$D/measure_encoder_gu.py" --tile-m 96 112 128 --blocks 32 \
            --reuse 0 1 --early 0 1 --out "$R/sweep.json"
        ;;
    verify)
        [[ $# == 2 ]] || { echo "verify BASELINE_CHECKOUT" >&2; exit 1; }
        old=$(realpath "$2")
        [[ "$old" != "$PWD" && -f "$old/flash_rt/npu/lib/libflashrt_npu_950.so" ]] || exit 1
        args=(--tile-m 112 --blocks 32 --reuse 1 --early 1)
        record_load
        python "$D/measure_encoder_gu.py" "${args[@]}" --rows 1 55 56 57 111 112 113 664 665 666 667 668 899 \
            --trials 4 --check-only --out "$R/parity.json"
        profile gu "${args[@]}"
        replay before "$old"
        replay candidate "$PWD"
        replay candidate2 "$PWD"
        replay before2 "$old"
        ;;
    *) echo "Usage: $0 baseline | sweep | verify BASELINE_CHECKOUT" >&2; exit 1 ;;
esac
