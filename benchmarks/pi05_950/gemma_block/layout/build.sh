#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
PYTHONPATH="$here" python -c 'import sys; from pathlib import Path; from build_mega import stage; stage(Path(sys.argv[1]))' "$tmp"
t=${ASCEND_TOOLKIT_HOME:?}
"$t/bin/bisheng" -fPIC -shared -xasc -O2 -std=c++17 --npu-arch=dav-3510 \
    -I"$t/asc/include" -I"$t/include" -I"$tmp/csrc/npu" "$here/dispatch.cpp" -o "$1"
