#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
[[ ${ASCEND_RT_VISIBLE_DEVICES:-} =~ ^[0-9]+$ ]] || { echo 'Select one physical NPU' >&2; exit 1; }
root="$here/../../runtime/action_gu"
mkdir -p "$root"
run=$(mktemp -d "$root/profile.XXXXXXXX")
echo "$run"
for name in serving baseline; do
    count=5
    if [[ $name == baseline ]]; then count=10; fi
    mkdir "$run/$name"
    (cd "$run/$name"
     npu-smi info > devices.log
     msprof op --output="$PWD" --launch-count="$count" --warm-up=10 --replay-mode=kernel \
         --aic-metrics=PipeUtilization,Memory,ArithmeticUtilization,L2Cache \
         "$(which python)" "$here/measure_gu.py" --profile "$name")
done
python "$here/profile_summary.py" "$run" > "$run/msprof.csv"
