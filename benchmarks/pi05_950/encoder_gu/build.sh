#!/usr/bin/env bash
# Keep tuning variants out of the serving library.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../../.." && pwd)
toolkit=${ASCEND_TOOLKIT_HOME:-${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}}
out="$repo/benchmarks/pi05_950/runtime/gu950"
mkdir -p "$out"
tmp=$(mktemp -d "$out/build.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
export TMPDIR="$tmp"
"$toolkit/bin/bisheng" -fPIC -shared -xasc -O2 -std=c++17 --npu-arch=dav-3510 \
    -DFLASHRT_NPU_SOC_VERSION='"Ascend950DT"' -DFLASHRT_NPU_ABI_VERSION=1 \
    -I"$toolkit/asc/include" -I"$toolkit/include" -I"$repo/csrc/npu" \
    "$repo/benchmarks/pi05_950/encoder_gu/dispatch.cpp" -o "$tmp/gu.so"
mv "$tmp/gu.so" "$out/gu.so"
echo "Built $out/gu.so"
