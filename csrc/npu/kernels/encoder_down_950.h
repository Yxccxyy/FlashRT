#pragma once
#include "encoder_projection_950.h"
#include "encoder_down_vec_950.h"

namespace encoder_down {
template<int M, int N, int Inner, int Panel = 256, int Slots = 2>
__global__ __aicore__ void encoder_down_950(GM_ADDR x, GM_ADDR w, GM_ADDR residual,
                                          GM_ADDR out, int rows) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIC {
        encoder_projection::project<M, N, Inner, true, Panel, Slots, 16384>(x, w, out, rows);
    }
    if ASCEND_IS_AIV {
        consume<M, N>(residual, out, rows);
    }
}
}  // namespace encoder_down
