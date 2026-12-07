#pragma once

#include "encoder_norm_950.h"
#include "encoder_qkv_cube_950.h"
#include "encoder_qkv_vec_950.h"
#include "prefix_fa_950.h"

// The caller synchronizes all 32 groups after each stage, including groups
// with no work. Only then may the next stage reuse UB/L1 and event IDs.
namespace gemma_front {
using namespace AscendC;

__aicore__ inline void rms(GM_ADDR x, GM_ADDR gamma, GM_ADDR out, int rows) {
    if ASCEND_IS_AIV { encoder_norm::run(x, gamma, out, rows, 64); }
}

__aicore__ inline void qkv(GM_ADDR x, GM_ADDR weight, GM_ADDR cosine, GM_ADDR sine,
                          GM_ADDR q, GM_ADDR k, GM_ADDR v, int rows, int blocks) {
    // Both sides stride by the number of active QKV groups. At 666 rows
    // this gives each of 30 groups two tiles, with two resident groups idle.
    if ASCEND_IS_AIC {
        if (GetBlockIdx() < blocks) encoder_qkv::run_cube<112>(x, weight, rows, blocks);
    }
    if ASCEND_IS_AIV {
        if (GetBlockIdx() / 2 < blocks)
            encoder_qkv::run_vec<112>(cosine, sine, q, k, v, rows, blocks);
    }
}

template<int Panels>
__aicore__ inline void fa(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR out, int rows) {
    if ASCEND_IS_AIC { prefix_fa::cube_dn<Panels>(q, k, v, rows); }
    if ASCEND_IS_AIV { prefix_fa::vector_dn<Panels>(out, rows); }
}
}  // namespace gemma_front
