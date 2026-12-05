#!/usr/bin/env bash
set -eu
repo=$(cd "$(dirname "$0")/../../.." && pwd)
c=${ASCEND_TOOLKIT_HOME:-${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}}
out=$repo/benchmarks/pi05_950/runtime/vision
mkdir -p "$out"
"$c/bin/bisheng" -fPIC -shared -xasc -O2 -std=c++17 --npu-arch=dav-3510 \
    -I"$c/asc/include" -I"$c/include" -I"$repo/csrc/npu" \
    "$repo/csrc/npu/kernels/vision_950.cpp" -o "$out/bench.so"
