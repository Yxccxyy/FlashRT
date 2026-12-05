// Ascend 950DT observation encoder output projection, residual addition and RMSNorm.
#pragma once
#include "kernel_operator.h"

namespace encoder_out {
namespace vec {
using namespace AscendC;
namespace R = AscendC::Reg;
constexpr int width = 2048, lanes = 64, batch = 4, elems = batch * width;
constexpr R::CastTrait widen = {R::RegLayout::ZERO, R::SatMode::UNKNOWN,
    R::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr R::CastTrait narrow = {R::RegLayout::ZERO, R::SatMode::NO_SAT,
    R::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

// The normalization sees the FP32 sum. Round only the separate residual output.
__aicore__ inline void add_square(__ubuf__ bfloat16_t* proj, __ubuf__ bfloat16_t* residual,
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
                Duplicate(sum, 0.0f, all);
#pragma unroll
                for (uint16_t h = 0; h < 2; ++h) {
                    uint32_t offset = r * width + h * (width / 2) + i * lanes;
                    LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(packed, residual + offset);
                    Cast<float, bfloat16_t, widen>(a, packed, all);
                    LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(packed, proj + offset);
                    Cast<float, bfloat16_t, widen>(b, packed, all);
                    Add(a, a, b, all);
                    StoreAlign(x + offset, a, all);
                    Cast<bfloat16_t, float, narrow>(packed, a, all);
                    StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(updated + offset, packed, all);
                    Mul(a, a, a, all);
                    Add(sum, sum, a, all);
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
        for (uint16_t r = 0; r < rows; ++r) {
            LoadAlign(sum, partial + r * lanes);
            ReduceSum(sum, sum, groups);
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
            Duplicate(broadcast, inverse, all);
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

constexpr SyncAllConfig readers = {PIPE_MTE2, PIPE_MTE2};

}  // namespace vec

__aicore__ inline void consume(GM_ADDR projection, GM_ADDR residual, GM_ADDR gamma,
                               GM_ADDR norm, GM_ADDR updated, int rows) {
    using namespace AscendC;
    using namespace vec;
    const int id = GetBlockIdx();
    const int start = rows * id / 64, end = rows * (id + 1) / 64;
    GlobalTensor<bfloat16_t> p, r, g, y, u;
    p.SetGlobalBuffer((__gm__ bfloat16_t*)projection);
    r.SetGlobalBuffer((__gm__ bfloat16_t*)residual);
    g.SetGlobalBuffer((__gm__ bfloat16_t*)gamma);
    y.SetGlobalBuffer((__gm__ bfloat16_t*)norm);
    u.SetGlobalBuffer((__gm__ bfloat16_t*)updated);
    // Double-buffer the inputs and outputs. Reuse the FP32 scratch on Vector.
    constexpr int scaleOffset = 16 * elems;
    constexpr int xOffset = scaleOffset + 2 * width;
    constexpr int partialOffset = xOffset + 4 * elems;
    static_assert(partialOffset + batch * lanes * sizeof(float) <= 192 * 1024);
    LocalTensor<bfloat16_t> buf(TPosition::VECCALC, 0, 8 * elems);
    LocalTensor<bfloat16_t> scale(TPosition::VECCALC, scaleOffset, width);
    LocalTensor<float> x(TPosition::VECCALC, xOffset, elems);
    LocalTensor<float> partial(TPosition::VECCALC, partialOffset, batch * lanes);
    DataCopy(scale, g, width);
    CrossCoreWaitFlag<4, PIPE_MTE2>(0);
    SyncAll<true, readers>();
    for (int slot = 0; slot < 2; ++slot) SetFlag<HardEvent::MTE3_MTE2>(slot);
    for (int row = start; row < end; row += batch) {
        int slot = ((row - start) / batch) & 1;
        uint16_t n = end - row < batch ? end - row : batch;
        auto a = buf[slot * 4 * elems];
        auto b = a[elems];
        auto out = a[2 * elems];
        auto skip = a[3 * elems];
        WaitFlag<HardEvent::MTE3_MTE2>(slot);
        DataCopy(a, r[row * width], n * width);
        DataCopy(b, p[row * width], n * width);
        SetFlag<HardEvent::MTE2_V>(slot);
        WaitFlag<HardEvent::MTE2_V>(slot);
        add_square((__ubuf__ bfloat16_t*)b.GetPhyAddr(), (__ubuf__ bfloat16_t*)a.GetPhyAddr(),
                   (__ubuf__ bfloat16_t*)skip.GetPhyAddr(), (__ubuf__ float*)x.GetPhyAddr(),
                   (__ubuf__ float*)partial.GetPhyAddr(), n);
        SetFlag<HardEvent::V_MTE3>(slot);
        WaitFlag<HardEvent::V_MTE3>(slot);
        DataCopy(u[row * width], skip, n * width);
        normalize((__ubuf__ float*)x.GetPhyAddr(), (__ubuf__ float*)partial.GetPhyAddr(),
                  (__ubuf__ bfloat16_t*)scale.GetPhyAddr(), (__ubuf__ bfloat16_t*)out.GetPhyAddr(), n);
        SetFlag<HardEvent::V_MTE3>(slot);
        WaitFlag<HardEvent::V_MTE3>(slot);
        DataCopy(y[row * width], out, n * width);
        SetFlag<HardEvent::MTE3_MTE2>(slot);
    }
    for (int slot = 0; slot < 2; ++slot) WaitFlag<HardEvent::MTE3_MTE2>(slot);
}
}  // namespace encoder_out
