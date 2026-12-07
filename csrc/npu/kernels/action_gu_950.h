#pragma once
#include "action_gu_cube_950.h"
#include "action_gu_vec_950.h"

namespace action_gu {
template<int Slots, int Rows = 50>
__global__ __aicore__ void action_gu_950(GM_ADDR x, GM_ADDR w, GM_ADDR out) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIC {
        produce<Slots, true, false, -1, Rows>(x, w);
    }
    if ASCEND_IS_AIV {
        consume<true, Rows>(out);
    }
}
}  // namespace action_gu
