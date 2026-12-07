#!/usr/bin/env bash
# Source the CANN environment for the target host before building.
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
toolkit="${ASCEND_TOOLKIT_HOME:-${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}}"
output="${FLASHRT_NPU_BUILD_DIR:-$repo/flash_rt/npu/lib}"
library=libflashrt_npu_950.so

mega="${FLASHRT_NPU_GEMMA_MEGA:-0}"
case "$mega" in
    0|1) ;;
    *) echo "FLASHRT_NPU_GEMMA_MEGA must be 0 or 1" >&2; exit 1 ;;
esac

mkdir -p "$output"
# Stage on the same filesystem so an interrupted rebuild leaves the previous
# library usable, including by processes that already mapped it.
build_dir="$(mktemp -d "$output/.build_950.XXXXXXXX")"
trap 'rm -rf -- "$build_dir"' EXIT
export TMPDIR="$(cd "$build_dir" && pwd)"

"$toolkit/bin/bisheng" -fPIC -shared -xasc -O2 -std=c++17 --npu-arch=dav-3510 \
    -DFLASHRT_NPU_SOC_VERSION='"Ascend950DT"' \
    "-DFLASHRT_NPU_GEMMA_MEGA=$mega" \
    "-DFLASHRT_NPU_ABI_VERSION=${FLASHRT_NPU_ABI_VERSION:-1}" \
    -I"$toolkit/asc/include" -I"$toolkit/include" \
    "$repo/csrc/npu/dispatch_950.cpp" -o "$build_dir/$library"
mv -f "$build_dir/$library" "$output/$library"
echo "Built $output/$library (FLASHRT_NPU_GEMMA_MEGA=$mega)"
