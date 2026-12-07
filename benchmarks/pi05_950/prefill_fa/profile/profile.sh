#!/usr/bin/env bash
# Collect both kernels at the same prefix length. Each directory holds five samples.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="$here/../../../..${PYTHONPATH:+:$PYTHONPATH}"
root=${1:?supply a new output directory}
length=${2:-666}
case ${3:-both} in
    both) ops=(cann native) ;;
    cann|native) ops=("$3") ;;
    *) echo "expected both, cann or native" >&2; exit 2 ;;
esac
mkdir -p "$root"
cd "$root"
for op in "${ops[@]}"; do
    mkdir "$op"
    (
        cd "$op"
        msprof op --output="$PWD" --launch-count=5 --warm-up=10 --replay-mode=kernel \
            --aic-metrics=PipeUtilization,Memory \
            "$(command -v python)" "$here/micro.py" --lengths "$length" --profile "$op"
        python "$here/../../action_fa/profile_summary.py" "$PWD" --expected 5
    )
done
