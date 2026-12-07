#!/usr/bin/env bash
set -euo pipefail
: "${ASCEND_RT_VISIBLE_DEVICES:?Select one NPU}"
here=$(cd "$(dirname "$0")" && pwd)
lib=$(realpath "$1")
root=$(realpath -m "$2")
mkdir -p "$root"
sha256sum "$lib" > "$root/library.sha256"
for kind in gu down; do
    for layout in 0 16; do
        mkdir "$root/${kind}_$layout"
        cd "$root/${kind}_$layout"
        msprof op --output="$PWD" --launch-count=5 --warm-up=10 --replay-mode=kernel \
            --aic-metrics=PipeUtilization,Memory,L2Cache \
            "$(which python)" "$here/one.py" "$lib" "$kind" "$layout" > log 2>&1
    done
done
python "$here/summarize.py" "$root"
