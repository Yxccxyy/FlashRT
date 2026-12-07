#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../../.." && pwd)
t=${ASCEND_TOOLKIT_HOME:?}
"$t/bin/bisheng" -fPIC -shared -xasc -O2 -std=c++17 --npu-arch=dav-3510 \
    -I"$t/asc/include" -I"$t/include" -I"$repo/csrc/npu" "$here/dispatch.cpp" -o "$1"
