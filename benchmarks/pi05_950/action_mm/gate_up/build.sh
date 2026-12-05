#!/usr/bin/env bash
# Keep tuning variants out of the serving library.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../../../.." && pwd)
toolkit=${ASCEND_TOOLKIT_HOME:-${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}}
panel=${1:-256}
source=dispatch
lib=gu
case $panel in
    256|512) ;;
    overlap) source=overlap; lib=overlap; panel=256 ;;
    *) echo "Usage: $0 [256|512|overlap]" >&2; exit 1 ;;
esac
out="$repo/benchmarks/pi05_950/runtime/action_gu"
mkdir -p "$out"
tmp=$(mktemp -d "$out/build.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
export TMPDIR="$tmp"
"$toolkit/bin/bisheng" -DBENCH_PANEL="$panel" -fPIC -shared -xasc -O2 -std=c++17 --npu-arch=dav-3510 \
    -I"$toolkit/asc/include" -I"$toolkit/include" -I"$repo/csrc/npu" \
    "$repo/benchmarks/pi05_950/action_mm/gate_up/$source.cpp" -o "$tmp/$lib.so"
mv "$tmp/$lib.so" "$out/$lib.so"
echo "Built $out/$lib.so"
