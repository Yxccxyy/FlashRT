#pragma once
#include "kernel_operator.h"

namespace encoder_norm {
using namespace AscendC;
namespace R = AscendC::Reg;
constexpr int width = 2048, lanes = 64, batch = 4, elems = batch * width;
constexpr R::CastTrait widen = {R::RegLayout::ZERO, R::SatMode::UNKNOWN,
    R::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr R::CastTrait narrow = {R::RegLayout::ZERO, R::SatMode::NO_SAT,
    R::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

// The normalization sees the FP32 sum. Round only the separate residual output.
template<bool AddResidual>
__aicore__ inline void square(__ubuf__ bfloat16_t* proj, __ubuf__ bfloat16_t* residual,
                                  __ubuf__ bfloat16_t* updated, __ubuf__ float* x,
                                  __ubuf__ float* partial, uint16_t rows) {
    using namespace AscendC::Reg;
    __VEC_SCOPE__ {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        MaskReg one = CreateMask<float, MaskPattern::VL1>();
        RegTensor<float> a, b, sum;
        RegTensor<bfloat16_t> packed;
        for (uint16_t r = 0; r < rows; ++r) {
            for (uint16_t i = 0; i < 16; ++i) {
#pragma unroll
                for (uint16_t h = 0; h < 2; ++h) {
                    uint32_t offset = r * width + h * (width / 2) + i * lanes;
                    LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(packed, residual + offset);
                    Cast<float, bfloat16_t, widen>(a, packed, all);
                    if constexpr (AddResidual) {
                        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(packed, proj + offset);
                        Cast<float, bfloat16_t, widen>(b, packed, all);
                        Add(a, a, b, all);
                    }
                    StoreAlign(x + offset, a, all);
                    if constexpr (AddResidual) {
                        Cast<bfloat16_t, float, narrow>(packed, a, all);
                        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(updated + offset, packed, all);
                    }
                    Mul(a, a, a, all);
                    if (h == 0) sum = a;
                    else Add(sum, sum, a, all);
                }
                ReduceSum(sum, sum, all);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(partial + r * lanes + i, sum, one);
            }
        }
    }
}

__aicore__ inline void normalize(__ubuf__ float* x, __ubuf__ float* partial,
                                  __ubuf__ bfloat16_t* gamma, __ubuf__ bfloat16_t* norm,
                                  uint16_t rows) {
    using namespace AscendC::Reg;
    __VEC_SCOPE__ {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        MaskReg one = CreateMask<float, MaskPattern::VL1>();
        MaskReg groups = CreateMask<float, MaskPattern::VL16>();
        RegTensor<float> value, sum, inverse, scale, broadcast;
        RegTensor<bfloat16_t> packed;
        // Pack the row totals into unused lanes of the first row, preserving
        // the reduction tree. Refine one inverse per live lane in parallel.
        auto totals = partial + 32;
        for (uint16_t r = 0; r < rows; ++r) {
            LoadAlign(sum, partial + r * lanes);
            ReduceSum(sum, sum, groups);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(totals + r, sum, one);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        uint32_t count = rows;
        MaskReg active = UpdateMask<float>(count);
        LoadAlign(sum, totals);
        Muls(sum, sum, 1.0f / width, active);
        Adds(sum, sum, 1e-6f, active);
        // Match the compensated inverse RMS used by CANN 9.2.2 arch35.
        // A plain 1/sqrt changes BF16 rounding near ties. Refine y once,
        // then compensate using (1 - variance*r) + variance*(r - y*y).
        RegTensor<float> reciprocal, tmp, correction, halfFactor, factor;
        Duplicate(correction, 1.0f, active);
        Duplicate(halfFactor, 0.5f, active);
        Duplicate(factor, 1.5f, active);
        Div(reciprocal, correction, sum, active);
        Sqrt(inverse, reciprocal, active);
        Muls(tmp, sum, -0.5f, active);
        Mul(tmp, tmp, inverse, active);
        Mula(factor, tmp, inverse, active);
        Mul(inverse, inverse, factor, active);
        Muls(tmp, sum, -1.0f, active);
        Mula(correction, tmp, reciprocal, active);
        Muls(tmp, inverse, -1.0f, active);
        Mula(reciprocal, tmp, inverse, active);
        Mula(correction, sum, reciprocal, active);
        Mul(correction, correction, inverse, active);
        Mula(inverse, correction, halfFactor, active);
        StoreAlign(totals, inverse, active);
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        for (uint16_t r = 0; r < rows; ++r) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(broadcast, totals + r);
            for (uint16_t i = 0; i < static_cast<uint16_t>(width / lanes); ++i) {
                uint32_t offset = r * width + i * lanes;
                LoadAlign(value, x + offset);
                LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(packed, gamma + i * lanes);
                Cast<float, bfloat16_t, widen>(scale, packed, all);
                Mul(value, value, broadcast, all);
                Mul(value, value, scale, all);
                Cast<bfloat16_t, float, narrow>(packed, value, all);
                StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(norm + offset, packed, all);
            }
        }
    }
}

}  // namespace encoder_norm
