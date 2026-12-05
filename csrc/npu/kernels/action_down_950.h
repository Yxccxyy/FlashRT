#pragma once
#include "action_down_cube_950.h"
#include "action_down_vec_950.h"

namespace action_down {
template<int S, bool Dynamic>
__global__ __aicore__ void down_split(GM_ADDR x, GM_ADDR w, GM_ADDR tmp, GM_ADDR out, int m, int k) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIC {
        project<S>(x, w, tmp, Dynamic ? m : 50, Dynamic ? k : 4096);
    }
    if ASCEND_IS_AIV {
        reduce<S>(tmp, out, Dynamic ? m : 50);
    }
}

}  // namespace action_down
