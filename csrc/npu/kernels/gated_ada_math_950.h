#pragma once
// Ascend 950DT, Pi0.5 action expert.
#include "kernel_operator.h"

namespace gated_ada_math {
using namespace AscendC;
namespace V = AscendC::Reg;
constexpr int width = 1024;
constexpr int lanes = 64;  // 256-byte vector register, FP32 lanes
constexpr uint16_t vectors = width / lanes;

constexpr V::CastTrait widen = {V::RegLayout::ZERO, V::SatMode::UNKNOWN,
    V::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr V::CastTrait narrow = {V::RegLayout::ZERO, V::SatMode::NO_SAT,
    V::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

template <bool gated>
__aicore__ inline void prepare(__ubuf__ float* x, __ubuf__ bfloat16_t* branch,
                              __ubuf__ bfloat16_t* gate, __ubuf__ float* updated,
                              __ubuf__ float* partial) {
    using namespace AscendC::Reg;
    __VEC_SCOPE__ {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        MaskReg one = CreateMask<float, MaskPattern::VL1>();
        RegTensor<float> value, left, right, sum;
        RegTensor<bfloat16_t> packed;
        // Fold the two half rows before reducing each 64-lane vector.
        for (uint16_t i = 0; i < static_cast<uint16_t>(vectors / 2); ++i) {
            Duplicate(sum, 0.0f, all);
            #pragma unroll
            for (uint16_t halfRow = 0; halfRow < 2; ++halfRow) {
                uint32_t offset = i * lanes + halfRow * (width / 2);
                LoadAlign(value, x + offset);
                if constexpr (gated) {
                    LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(packed, branch + offset);
                    Cast<float, bfloat16_t, widen>(left, packed, all);
                    LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(packed, gate + offset);
                    Cast<float, bfloat16_t, widen>(right, packed, all);
                    // Round the gated branch to BF16 before adding to the FP32 residual.
                    Mul(left, left, right, all);
                    Cast<bfloat16_t, float, narrow>(packed, left, all);
                    Cast<float, bfloat16_t, widen>(left, packed, all);
                    Add(value, value, left, all);
                    StoreAlign(updated + offset, value, all);
                }
                Cast<bfloat16_t, float, narrow>(packed, value, all);
                Cast<float, bfloat16_t, widen>(value, packed, all);
                // Reuse the input row in UB for the rounded RMSNorm input.
                StoreAlign(x + offset, value, all);
                Mul(value, value, value, all);
                Add(sum, sum, value, all);
            }
            ReduceSum(sum, sum, all);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(partial + i, sum, one);
        }
    }
}

__aicore__ inline void normalize(__ubuf__ float* x, __ubuf__ float* partial,
                                __ubuf__ bfloat16_t* gamma, __ubuf__ float* shift,
                                __ubuf__ bfloat16_t* norm) {
    using namespace AscendC::Reg;
    __VEC_SCOPE__ {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        MaskReg one = CreateMask<float, MaskPattern::VL1>();
        RegTensor<float> value, sum, inverse, scale, bias;
        RegTensor<bfloat16_t> packed;
        LoadAlign(sum, partial);
        MaskReg eight = CreateMask<float, MaskPattern::VL8>();
        ReduceSum(sum, sum, eight);
        Muls(sum, sum, 1.0f / width, one);
        Adds(sum, sum, 1e-6f, one);
        // Match the compensated inverse RMS used by CANN 9.2.2 arch35.
        // A plain 1/sqrt changes BF16 rounding near ties. Refine y once,
        // then compensate using (1 - variance*r) + variance*(r - y*y).
        RegTensor<float> reciprocal, tmp, correction, halfFactor, factor;
        Duplicate(correction, 1.0f, one);
        Duplicate(halfFactor, 0.5f, one);
        Duplicate(factor, 1.5f, one);
        Div(reciprocal, correction, sum, one);
        Sqrt(inverse, reciprocal, one);
        Muls(tmp, sum, -0.5f, one);
        Mul(tmp, tmp, inverse, one);
        Mula(factor, tmp, inverse, one);
        Mul(inverse, inverse, factor, one);
        Muls(tmp, sum, -1.0f, one);
        Mula(correction, tmp, reciprocal, one);
        Muls(tmp, inverse, -1.0f, one);
        Mula(reciprocal, tmp, inverse, one);
        Mula(correction, sum, reciprocal, one);
        Mul(correction, correction, inverse, one);
        Mula(inverse, correction, halfFactor, one);
        RegTensor<float> broadcast;
        Duplicate(broadcast, inverse, all);
        for (uint16_t i = 0; i < vectors; ++i) {
            uint32_t offset = i * lanes;
            LoadAlign(value, x + offset);
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(packed, gamma + offset);
            Cast<float, bfloat16_t, widen>(scale, packed, all);
            LoadAlign(bias, shift + offset);
            Mul(value, value, broadcast, all);
            // The original RMSNorm returns BF16 before the FP32 shift.
            Mul(value, value, scale, all);
            Cast<bfloat16_t, float, narrow>(packed, value, all);
            Cast<float, bfloat16_t, widen>(value, packed, all);
            Add(value, value, bias, all);
            Cast<bfloat16_t, float, narrow>(packed, value, all);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(norm + offset, packed, all);
        }
    }
}

}  // namespace gated_ada_math
