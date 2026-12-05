#pragma once
#include "encoder_gu_cube_950.h"
#include "encoder_gu_vec_950.h"

namespace encoder_gu {
template<int M, bool Reuse, bool Early>
__global__ __aicore__ void encoder_gu_950(GM_ADDR x, GM_ADDR weight, GM_ADDR output,
                                          int rows, int blocks) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIC {
        run_cube<M, Reuse>(x, weight, rows);
    }
    if ASCEND_IS_AIV {
        run_vec<M, Early>(output, rows, blocks);
    }
}

}  // namespace encoder_gu
