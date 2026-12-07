#pragma once
#include "encoder_gu_pipeline_950.h"
#include "encoder_gu_vec_950.h"

namespace encoder_gu {
template<int M, bool Reuse, bool Early, int Slots = 0, bool Primed = false>
__aicore__ inline void run(GM_ADDR x, GM_ADDR weight, GM_ADDR output,
                           int rows, int blocks) {
    if ASCEND_IS_AIC {
        if constexpr (Slots > 0) {
            static_assert(Reuse);
            pipeline<M, 256, Slots, false, Primed>(x, weight, rows);
        } else {
            run_cube<M, Reuse>(x, weight, rows);
        }
    }
    if ASCEND_IS_AIV {
        run_vec<M, Early>(output, rows, blocks);
    }
}

template<int M, bool Reuse, bool Early, int Slots = 0, bool Primed = false>
__global__ __aicore__ void encoder_gu_950(GM_ADDR x, GM_ADDR weight, GM_ADDR output,
                                          int rows, int blocks) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    run<M, Reuse, Early, Slots, Primed>(x, weight, output, rows, blocks);
}
}  // namespace encoder_gu
