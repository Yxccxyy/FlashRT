#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
[[ ${ASCEND_RT_VISIBLE_DEVICES:-} =~ ^[0-9]+$ ]] || { echo 'Select one physical NPU' >&2; exit 1; }
root="$here/../runtime/action_mm"
mkdir -p "$root"
run=$(mktemp -d "$root/run.XXXXXXXX")
echo "$run"
cd "$run"
for op in down gate_up qkv out; do
    date -Iseconds >> devices.log
    npu-smi info >> devices.log
    mkdir "$op"
    (cd "$op"
     msprof op --output="$PWD" --launch-count=5 --warm-up=10 \
         --replay-mode=kernel --aic-metrics=PipeUtilization,Memory,ArithmeticUtilization,L2Cache \
         "$(which python)" "$here/measure.py" --profile "$op") > "$op.log" 2>&1 || {
        tail -40 "$op.log" >&2
        exit 1
    }
    echo "Collected $op"
done
python "$here/measure.py" > replay.json
python "$here/summarize.py" "$PWD" > msprof.csv
