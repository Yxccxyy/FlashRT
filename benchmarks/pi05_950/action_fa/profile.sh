#!/usr/bin/env bash
# Usage: bash profile.sh [KV length] [cann 16x128 32x128 ...]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$here/../../..${PYTHONPATH:+:$PYTHONPATH}"
length=${1:-716}
if (( $# )); then shift; fi
if (( ! $# )); then set -- cann 16x128 32x128; fi
mkdir -p "$here/../runtime/action_fa"
root=$(mktemp -d "$here/../runtime/action_fa/profile.$length.XXXXXXXX")
echo "$root"
for variant in "$@"; do
    [[ $variant =~ ^(cann|[0-9]+x[0-9]+)$ ]] || exit 2
    mkdir "$root/$variant"
    cd "$root/$variant"
    msprof op --output="$PWD" --launch-count=5 --warm-up=10 --replay-mode=kernel \
        --aic-metrics=PipeUtilization,Memory,ArithmeticUtilization,L2Cache \
        "$(command -v python)" "$here/measure.py" --lengths "$length" --profile "$variant" --calls 5
    python "$here/profile_summary.py" "$PWD" --expected 5
done
