#!/usr/bin/env bash
# One kernel per sample. Variant base uses the compact kernel.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$here/../../../..${PYTHONPATH:+:$PYTHONPATH}"
variant=${1:?supply base or a cores x slots variant}
root=${2:?supply a new output directory}
mkdir "$root"
cd "$root"
msprof op --output="$PWD" --launch-count=5 --warm-up=10 --replay-mode=kernel \
    --aic-metrics=PipeUtilization,Memory,ArithmeticUtilization,L2Cache \
    "$(command -v python)" "$here/micro.py" --lengths 716 --profile "$variant" --calls 5
python "$here/../profile_summary.py" "$PWD" --expected 5
