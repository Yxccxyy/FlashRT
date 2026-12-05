#!/usr/bin/env bash
# Isolate both runtime and driver. Never fall back to the host NPU driver.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out="$here/../runtime/gu950"
t=${ASCEND_TOOLKIT_HOME:?Source CANN first}
sim="$t/tools/simulator/dav_3510/lib"
work=$(mktemp -d "$out/pv.XXXXXXXX")
echo "PV logs: $work"
cd "$work"
mkdir log_pv log_ca
ln -s "$sim/libruntime_cmodel.so" libruntime.so
ln -s "$sim/libnpu_drv_pvmodel.so" libascend_hal.so
export LD_LIBRARY_PATH="$PWD:$sim:$t/lib64" ASCEND_PROCESS_LOG_PATH="$PWD/logs"
unset LD_PRELOAD
g++ -O2 -std=c++17 -I"$t/include" "$here/simulate.cpp" "$out/gu.so" -L"$t/lib64" -lascendcl -o check
ldd ./check > libs.txt
grep -F "libruntime.so => $PWD/libruntime.so" libs.txt
test -f "$PWD/libascend_hal.so"
./check "$@"
