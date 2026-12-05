#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$here/../runtime/vision"
out=$(mktemp -d "$here/../runtime/vision/profile.XXXXXXXX")
echo "$out"
cd "$out"
msprof op --output="$PWD" --launch-count=18 --warm-up=10 --replay-mode=kernel \
    --aic-metrics=PipeUtilization,Memory,ArithmeticUtilization,L2Cache \
    "$(which python)" "$here/profile_vision.py" "$@"
python "$here/profile_vision.py" --summarize "$out"
