#pragma once
#include "fa_dn_950.h"

namespace prefix_fa {
using namespace AscendC;
using dn_fa::narrow;
using dn_fa::softmax;

template<int Rows>
__aicore__ inline void mask_rows(__ubuf__ float* x, int valid) {
    using namespace AscendC::Reg;
    uint32_t count = Rows;
    uint16_t n = (valid <= 32 ? 32 : 128) - valid;
    __VEC_SCOPE__ {
        MaskReg lanes = UpdateMask<float>(count);
        RegTensor<float> floor;
        Duplicate(floor, -3.402823466e38f, lanes);
        for (uint16_t i = 0; i < n; ++i)
            StoreAlign(x + (valid + i) * Rows, floor, lanes);
    }
}

template<int Rows, bool First, bool Last>
__aicore__ inline void update(__ubuf__ float* pv, __ubuf__ float* acc,
                             __ubuf__ float* state, __ubuf__ bfloat16_t* out) {
    using namespace AscendC::Reg;
    __VEC_SCOPE__ {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> factor, sum, a, old;
        RegTensor<bfloat16_t> bf;
        for (uint16_t r = 0; r < static_cast<uint16_t>(Rows); ++r) {
            if constexpr (!First) LoadAlign<float, LoadDist::DIST_BRC_B32>(factor, state + 128 + r);
            if constexpr (Last) LoadAlign<float, LoadDist::DIST_BRC_B32>(sum, state + 64 + r);
#pragma unroll
            for (uint16_t i = 0; i < 4; ++i) {
                int pos = r * 256 + i * 64;
                LoadAlign(a, pv + pos);
                if constexpr (!First) {
                    LoadAlign(old, acc + pos);
                    Mul(old, old, factor, all);
                    Add(a, old, a, all);
                }
                if constexpr (Last) {
                    Div(a, a, sum, all);
                    Cast<bfloat16_t, float, narrow>(bf, a, all);
                    StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(out + pos, bf, all);
                } else StoreAlign(acc + pos, a, all);
            }
        }
    }
}
}  // namespace prefix_fa
