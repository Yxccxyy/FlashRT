#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(mktemp -d "$here/../../runtime/action_qkv/profile.XXXXXXXX")
echo "$root"
for name in split "${1:?supply the selected half x panel variant}"; do
    count=5
    if [[ $name == split ]]; then count=10; fi
    mkdir "$root/$name"
    (cd "$root/$name"
     msprof op --output="$PWD" --launch-count="$count" --warm-up=10 --replay-mode=kernel \
         --aic-metrics=PipeUtilization,Memory,ArithmeticUtilization,L2Cache \
         "$(which python)" "$here/measure_qkv.py" --profile "$name")
done
python "$here/profile_summary.py" "$root" > "$root/msprof.csv"
