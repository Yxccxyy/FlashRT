#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
variant=${1:?supply the selected split x columns x panel variant}
root=$(mktemp -d "$here/../../runtime/action_out/profile.XXXXXXXX")
echo "$root"
for name in cann "$variant"; do
    mkdir "$root/$name"
    (cd "$root/$name"
     msprof op --output="$PWD" --launch-count=5 --warm-up=10 --replay-mode=kernel \
         --aic-metrics=PipeUtilization,Memory,ArithmeticUtilization,L2Cache \
         "$(which python)" "$here/measure_out.py" --profile "$name")
done
python "$here/profile_summary.py" "$root" > "$root/msprof.csv"
