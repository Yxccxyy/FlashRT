#pragma once
#include "fa_dn_950.h"

namespace vision_fa {
using namespace AscendC;
using dn_fa::narrow;

__aicore__ inline void finish(__ubuf__ float* pv, __ubuf__ float* state, __ubuf__ bfloat16_t* out) {
    using namespace AscendC::Reg;
    __VEC_SCOPE__ {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        MaskReg tail = CreateMask<float, MaskPattern::VL16>();
        RegTensor<float> factor, sum, a, b;
        RegTensor<bfloat16_t> bf;
        for (uint16_t r = 0; r < 64; ++r) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(factor, state + 128 + r);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(sum, state + 64 + r);
#pragma unroll
            for (uint16_t i = 0; i < 2; ++i) {
                LoadAlign(a, pv + r * 80 + i * 64);
                LoadAlign(b, pv + 5120 + r * 80 + i * 64);
                Mul(a, a, factor, all);
                Add(a, a, b, all);
                Div(a, a, sum, all);
                Cast<bfloat16_t, float, narrow>(bf, a, all);
                if (i == 0) StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(out + r * 80, bf, all);
                else StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(out + r * 80 + 64, bf, tail);
            }
        }
    }
}
}  // namespace vision_fa
