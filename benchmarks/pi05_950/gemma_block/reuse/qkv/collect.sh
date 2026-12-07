#!/usr/bin/env bash
# Usage: ASCEND_RT_VISIBLE_DEVICES=4 bash collect.sh old.so new.so fresh-output-dir
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(realpath "$here/../../../../..")"
export PYTHONPATH="$repo:${PYTHONPATH:-}"
: "${ASCEND_RT_VISIBLE_DEVICES:?Select one physical NPU}"
old="$(realpath "$1")"
new="$(realpath "$2")"
mkdir -p "$(dirname "$3")"
mkdir "$3"
root="$(realpath "$3")"
metrics=PipeUtilization,Memory,ArithmeticUtilization,L2Cache,MemoryL0,ResourceConflictRatio,MemoryUB

profile() (
    export FLASHRT_NPU_LIBRARY_950="$1"
    mkdir "$root/$2"
    cd "$root/$2"
    msprof op --output="$PWD" --launch-count="$3" --warm-up=10 --replay-mode=kernel \
        --aic-metrics="$4" "$(which python)" "$here/bench.py" 2>&1 | tee log
)

profile "$old" base 5 "$metrics"
profile "$new" paired 5 "$metrics"
python "$here/summarize.py" "$root" "$root"
