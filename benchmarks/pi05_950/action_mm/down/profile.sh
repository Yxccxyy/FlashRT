#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
[[ ${ASCEND_RT_VISIBLE_DEVICES:-} =~ ^[0-9]+$ ]] || { echo 'Select one physical NPU' >&2; exit 1; }
root="$here/../../runtime/action_mm"
mkdir -p "$root"
run=$(mktemp -d "$root/profile.XXXXXXXX")
echo "$run"
for name in down-cann down-static; do
    args=("$here/../measure.py" --profile down)
    if [[ $name == down-static ]]; then
        args=("$here/measure_down.py" --profile --splits 8 --dynamic 0)
    fi
    mkdir "$run/$name"
    (cd "$run/$name"
     npu-smi info > devices.log
     msprof op --output="$PWD" --launch-count=5 --warm-up=10 --replay-mode=kernel \
         --aic-metrics=PipeUtilization,Memory,ArithmeticUtilization,L2Cache \
         "$(which python)" "${args[@]}")
done
python "$here/../summarize.py" --down-pair "$run" > "$run/msprof.csv"
