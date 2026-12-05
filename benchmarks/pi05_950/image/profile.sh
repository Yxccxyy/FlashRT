#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$here/../runtime/image"
root=$(mktemp -d "$here/../runtime/image/profile.XXXXXXXX")
echo "$root"
cd "$root"
msprof op --output="$PWD" --kernel-name='*image950*' --launch-count=10 --warm-up=10 \
    --replay-mode=kernel --aic-metrics=PipeUtilization,Memory,ArithmeticUtilization,L2Cache \
    "$(which python)" "$here/measure_image.py" --profile --views 2
python "$here/profile_summary.py" "$root" > "$root/msprof.csv"
