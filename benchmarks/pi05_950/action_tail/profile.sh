#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$here/../runtime/action_tail"
root=$(mktemp -d "$here/../runtime/action_tail/profile.XXXXXXXX")
echo "$root"
cd "$root"
msprof op --output="$root" --kernel-name='*action_tail*' --launch-count=15 --warm-up=10 --replay-mode=kernel \
    --aic-metrics=PipeUtilization,Memory,ArithmeticUtilization,L2Cache \
    "$(which python)" "$here/measure.py" --horizon "${1:-10}" --profile joint
python "$here/profile_summary.py" "$root" > "$root/msprof.csv"
