#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(realpath "$here/../../../../..")"
export PYTHONPATH="$repo:${PYTHONPATH:-}"
: "${ASCEND_RT_VISIBLE_DEVICES:?Select one physical NPU}"
export FLASHRT_NPU_LIBRARY_950="$(realpath "$1")"
mkdir -p "$(dirname "$2")"
mkdir "$2"
cd "$2"
sha256sum "$FLASHRT_NPU_LIBRARY_950" > library.sha256
metrics=PipeUtilization,Memory,ArithmeticUtilization,L2Cache,MemoryL0,ResourceConflictRatio,MemoryUB
msprof op --output="$PWD" --launch-count=5 --warm-up=10 --replay-mode=kernel \
    --aic-metrics="$metrics" "$(which python)" "$here/bench.py" 2>&1 | tee log
python "$here/summarize.py" "$PWD" "$PWD"
