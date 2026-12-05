#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(mktemp -d "$here/../runtime/encoder_down/profile.XXXXXXXX")
echo "$root"
for name in cann "${1:-176x256x64x1x128x4}"; do
    count=5
    if [[ $name == cann ]]; then count=10; fi
    mkdir "$root/$name"
    (cd "$root/$name"
     msprof op --output="$PWD" --launch-count="$count" --warm-up=10 --replay-mode=kernel \
         --aic-metrics=PipeUtilization,Memory,ArithmeticUtilization,L2Cache \
         "$(which python)" "$here/measure_down.py" --profile "$name")
done
python "$here/profile_summary.py" "$root" > "$root/msprof.csv"
