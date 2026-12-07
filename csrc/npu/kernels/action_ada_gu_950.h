#pragma once
#include "action_ada_vec_950.h"
#include "action_gu_cube_950.h"
#include "action_gu_vec_950.h"

namespace action_ada {
template<int Slots, int Preload, int Rows = 50>
__global__ __aicore__ void action_ada_gu_950(
    GM_ADDR residual, GM_ADDR branch, GM_ADDR gate, GM_ADDR gamma, GM_ADDR shift,
    GM_ADDR packed, GM_ADDR norm, GM_ADDR updated, GM_ADDR hidden) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIC {
        action_gu::produce<Slots, true, false, Preload, Rows>(norm, packed);
    }
    if ASCEND_IS_AIV {
        prefix<Rows>(residual, branch, gate, gamma, shift, norm, updated);
        action_gu::consume<true, Rows>(hidden);
    }
}
}  // namespace action_ada
