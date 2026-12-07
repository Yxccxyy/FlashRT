#pragma once
#include "kernel_operator.h"

namespace dn_fa {
using namespace AscendC;
namespace R = AscendC::Reg;
constexpr R::CastTrait narrow = {R::RegLayout::ZERO, R::SatMode::NO_SAT,
    R::MaskMergeMode::ZEROING, RoundMode::CAST_ROUND};

// Scores are [key, query]. State holds max, sum and rescaling factor
// in three 64-float vectors. SigLIP updates its state in place. Gemma
// alternates two slots so PV can consume the previous rescaling factor.
// Each lane follows one query. Keep the same four ordered 32-key
// reductions and BF16 midpoint rounding as the reference DN kernel.
template<int Rows, int HeadDim, bool First, uint16_t Groups = 4>
__aicore__ inline void softmax(__ubuf__ float* scores, __ubuf__ float* state,
                               __ubuf__ float* prev, __ubuf__ bfloat16_t* prob) {
    using namespace AscendC::Reg;
    static_assert((Rows == 48 || Rows == 64) && (HeadDim == 72 || HeadDim == 256));
    static_assert(Groups == 1 || Groups == 4);
    constexpr float scale = HeadDim == 72 ? 0.11785113019775792f : 0.0625f;
    __VEC_SCOPE__ {
        uint32_t count = Rows, count16 = Rows;
        MaskReg all = UpdateMask<float>(count);
        MaskReg half = UpdateMask<bfloat16_t>(count16);
        RegTensor<float> a[Groups], mx[Groups], sum[Groups], m, old, factor;
#pragma unroll
        for (uint16_t g = 0; g < Groups; ++g) {
            LoadAlign(mx[g], scores + g * 32 * Rows);
            Duplicate(sum[g], 0.0f, all);
        }
        for (uint16_t i = 1; i < 32; ++i) {
#pragma unroll
            for (uint16_t g = 0; g < Groups; ++g) {
                LoadAlign(a[g], scores + g * 32 * Rows + i * Rows);
                Max(mx[g], mx[g], a[g], all);
            }
        }
        if constexpr (Groups == 4) {
            Max(mx[0], mx[0], mx[2], all);
            Max(mx[1], mx[1], mx[3], all);
            Max(mx[0], mx[0], mx[1], all);
        }
        Muls(m, mx[0], scale, all);
        if constexpr (!First) {
            LoadAlign(old, prev);
            Max(m, m, old, all);
            ExpSub(factor, old, m, all);
            StoreAlign(state + 128, factor, all);
        }
        StoreAlign(state, m, all);
        // Write [Rows/16,128,16] NZ directly. Consecutive stores advance
        // 32 key rows to visit each reduction group for this index.
        for (uint16_t i = 0; i < 32; ++i) {
#pragma unroll
            for (uint16_t g = 0; g < Groups; ++g) {
                RegTensor<bfloat16_t> bf, packed;
                LoadAlign(a[g], scores + g * 32 * Rows + i * Rows);
                Muls(a[g], a[g], scale, all);
                ExpSub(a[g], a[g], m, all);
                Add(sum[g], sum[g], a[g], all);
                Cast<bfloat16_t, float, narrow>(bf, a[g], all);
                Pack((RegTensor<uint16_t>&)packed, (RegTensor<uint32_t>&)bf);
                StoreAlign<bfloat16_t, R::DataCopyMode::DATA_BLOCK_COPY, R::PostLiteral::POST_MODE_UPDATE>(
                    prob, packed, 128, 32, half);
            }
            prob -= (Groups * 32 - 1) * 16;
        }
        if constexpr (Groups == 4) {
            Add(sum[0], sum[0], sum[2], all);
            Add(sum[1], sum[1], sum[3], all);
            Add(sum[0], sum[0], sum[1], all);
        }
        if constexpr (!First) {
            LoadAlign(old, prev + 64);
            Mul(old, old, factor, all);
            Add(sum[0], old, sum[0], all);
        }
        StoreAlign(state + 64, sum[0], all);
    }
}
}  // namespace dn_fa
