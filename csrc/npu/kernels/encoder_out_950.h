#pragma once
#include "encoder_projection_950.h"
#include "encoder_out_vec_950.h"

namespace encoder_out {
template<int M, int N, int Panel = 128, int Slots = 4>
__aicore__ inline void run(GM_ADDR x, GM_ADDR packed, GM_ADDR residual,
                           GM_ADDR gamma, GM_ADDR projected, GM_ADDR norm,
                           GM_ADDR updated, int rows) {
    if ASCEND_IS_AIC {
        encoder_projection::project<M, N, 64, false, Panel, Slots, 2048>(x, packed, projected, rows);
        // Each normalized row spans multiple Cube tiles. Publish the BF16
        // projection to all readers before the Vector reduction.
        AscendC::CrossCoreSetFlag<4, PIPE_FIX>(0);
        AscendC::CrossCoreSetFlag<4, PIPE_FIX>(16);
    }
    if ASCEND_IS_AIV {
        consume(projected, residual, gamma, norm, updated, rows);
    }
}

template<int M, int N, int Panel = 128, int Slots = 4>
__global__ __aicore__ void encoder_out_950(GM_ADDR x, GM_ADDR packed, GM_ADDR residual,
                                         GM_ADDR gamma, GM_ADDR projected, GM_ADDR norm,
                                         GM_ADDR updated, int rows) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    run<M, N, Panel, Slots>(x, packed, residual, gamma, projected, norm, updated, rows);
}
}  // namespace encoder_out
