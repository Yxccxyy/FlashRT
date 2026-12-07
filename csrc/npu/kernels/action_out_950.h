#pragma once
#include "action_mm_950.h"

namespace action_out {
using namespace AscendC;
constexpr int depth = 2048, width = 1024;
constexpr FixpipeConfig rowMajorGm = {CO2Layout::ROW_MAJOR, false};

// A and one column tile of B fit together in L1. Issue the copies ahead
// of MMAD, then stream through two L0 slots without recycling L1 panels.
template<int N, int Panel, int Inner, int rows = 50>
__global__ __aicore__ void action_out_950(GM_ADDR input, GM_ADDR packed, GM_ADDR output) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIC {
        static_assert(N == 32 || N == 64);
        static_assert(Panel == 256 || Panel == 512 || Panel == 1024);
        constexpr int m = (rows + 15) / 16 * 16;
        const int col = GetBlockIdx() * N;
        GlobalTensor<bfloat16_t> out;
        out.SetGlobalBuffer((__gm__ bfloat16_t*)output + col);
        LocalTensor<float> acc(TPosition::CO1, 0, m * N);
        action_mm::project<rows, depth, N, Panel, Inner>(input, packed, acc);
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> f{};
        f.mSize = rows;
        f.nSize = N;
        f.srcStride = m;
        f.dstStride = width;
        f.params.ndNum = 1;
        f.quantPre = QuantMode_t::F322BF16;
        Fixpipe<bfloat16_t, float, rowMajorGm>(out, acc, f);
    }
}
}  // namespace action_out
