#pragma once
#include "vision_cube_950.h"

namespace vision {
namespace vec {
using namespace AscendC::Reg;
using encoder_gu::vec::widen;
using encoder_gu::vec::narrow;
constexpr int batch = 8;
constexpr int elems = batch * width;
constexpr SyncAllConfig readers = {PIPE_MTE2, PIPE_MTE2};

template<bool Variance, bool Residual>
__aicore__ inline void load_value(__ubuf__ bfloat16_t* x, __ubuf__ bfloat16_t* skip,
                                  uint32_t i, RegTensor<float>& a, RegTensor<float>& mean, MaskReg& all) {
    RegTensor<bfloat16_t> p;
    LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(p, x + i);
    Cast<float, bfloat16_t, widen>(a, p, all);
    if constexpr (!Variance && Residual) {
        RegTensor<float> b;
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(p, skip + i);
        Cast<float, bfloat16_t, widen>(b, p, all);
        Add(a, a, b, all);
        Cast<bfloat16_t, float, narrow>(p, a, all);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(x + i, p, all);
        Cast<float, bfloat16_t, widen>(a, p, all);
    }
    if constexpr (Variance) {
        Sub(a, a, mean, all);
        Mul(a, a, a, all);
    }
}

// The original graph rounds the residual addition to BF16 before LayerNorm.
// Match the 1152-wide reduction tree: fold the last 128 elements onto the
// first 128, reduce 16 groups of 64, then reduce those 16 partial sums.
template<bool Variance, bool Residual>
__aicore__ inline void statistics(__ubuf__ bfloat16_t* x, __ubuf__ bfloat16_t* skip,
                                 __ubuf__ float* partial, __ubuf__ float* stat) {
    __VEC_SCOPE__ {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        MaskReg one = CreateMask<float, MaskPattern::VL1>();
        RegTensor<float> a, mean, sum;
        for (uint16_t r = 0; r < static_cast<uint16_t>(batch); ++r) {
            if constexpr (Variance) LoadAlign<float, LoadDist::DIST_BRC_B32>(mean, stat + r);
            // Only the first two groups have a second half. Keep both
            // loops fixed-size so the compiler can pipeline the other 14.
            for (uint16_t j = 0; j < 2; ++j) {
#pragma unroll
                for (uint16_t h = 0; h < 2; ++h) {
                    uint32_t i = r * width + j * 64 + h * 1024;
                    load_value<Variance, Residual>(x, skip, i, a, mean, all);
                    if (h == 0) sum = a;
                    else Add(sum, sum, a, all);
                }
                ReduceSum(sum, sum, all);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(partial + r*64 + j, sum, one);
            }
            for (uint16_t j = 2; j < 16; ++j) {
                uint32_t i = r * width + j * 64;
                load_value<Variance, Residual>(x, skip, i, a, mean, all);
                ReduceSum(sum, a, all);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(partial + r*64 + j, sum, one);
            }
        }
    }
    __VEC_SCOPE__ {
        MaskReg groups = CreateMask<float, MaskPattern::VL16>();
        MaskReg one = CreateMask<float, MaskPattern::VL1>();
        RegTensor<float> sum;
        for (uint16_t r = 0; r < static_cast<uint16_t>(batch); ++r) {
            LoadAlign(sum, partial + r*64);
            ReduceSum(sum, sum, groups);
            Muls(sum, sum, 1.0f / width, one);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(stat + (Variance ? 64 : 0) + r, sum, one);
        }
    }
}

__aicore__ inline void normalize(__ubuf__ bfloat16_t* x, __ubuf__ bfloat16_t* gamma,
                                 __ubuf__ bfloat16_t* beta, __ubuf__ float* stat,
                                 __ubuf__ bfloat16_t* y) {
    __VEC_SCOPE__ {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        MaskReg active = CreateMask<float, MaskPattern::VL8>();
        RegTensor<float> sum, inverse;
        LoadAlign(sum, stat+64);
        Adds(sum, sum, 1e-6f, active);
        // Compensated reciprocal square root, in the same order as Gemma.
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
        StoreAlign(stat+64, inverse, active);
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        RegTensor<float> mean, a, scale, bias;
        RegTensor<bfloat16_t> p;
        for (uint16_t r = 0; r < static_cast<uint16_t>(batch); ++r) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(mean, stat+r);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(inverse, stat+64+r);
            for (uint16_t j = 0; j < 18; ++j) {
                uint32_t i = r * width + j * 64;
                LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(p, x+i);
                Cast<float, bfloat16_t, widen>(a, p, all);
                LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(p, gamma+j*64);
                Cast<float, bfloat16_t, widen>(scale, p, all);
                LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(p, beta+j*64);
                Cast<float, bfloat16_t, widen>(bias, p, all);
                Sub(a, a, mean, all);
                Mul(a, a, inverse, all);
                Mul(a, a, scale, all);
                Add(a, a, bias, all);
                Cast<bfloat16_t, float, narrow>(p, a, all);
                StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(y+i, p, all);
            }
        }
    }
}

// Combine FC2 partials in order, then round the projection before adding
// the residual. The 8-row buffer is reused by the LayerNorm reduction.
__aicore__ inline void combine(__ubuf__ float* parts, __ubuf__ bfloat16_t* output) {
    __VEC_SCOPE__ {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> a, b, c;
        RegTensor<bfloat16_t> y;
        for (uint16_t i = 0; i < 144; ++i) {
            LoadAlign(a, parts+i*64);
            LoadAlign(b, parts+elems+i*64);
            LoadAlign(c, parts+2*elems+i*64);
            Add(a, a, b, all);
            Add(a, a, c, all);
            Cast<bfloat16_t, float, narrow>(y, a, all);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(output+i*64, y, all);
        }
    }
}

template<bool Residual, bool Split = false>
__aicore__ inline void norm(GM_ADDR input, GM_ADDR skip, GM_ADDR gamma, GM_ADDR beta,
                            GM_ADDR updated, GM_ADDR norm) {
    const int offset = GetBlockIdx() * elems;
    GlobalTensor<bfloat16_t> x, s, g, b, u, y;
    x.SetGlobalBuffer((__gm__ bfloat16_t*)input + offset);
    g.SetGlobalBuffer((__gm__ bfloat16_t*)gamma);
    b.SetGlobalBuffer((__gm__ bfloat16_t*)beta);
    y.SetGlobalBuffer((__gm__ bfloat16_t*)norm + offset);
    LocalTensor<bfloat16_t> buf(TPosition::VECCALC, 0, 3*elems + 2*width);
    auto residual = buf[elems];
    auto out = buf[2*elems];
    auto scale = buf[3*elems];
    auto bias = scale[width];
    LocalTensor<float> tmp(TPosition::VECCALC, (3*elems+2*width)*2, 64*(batch+2));
    DataCopy(scale, g, width);
    DataCopy(bias, b, width);
    if constexpr (Residual) {
        s.SetGlobalBuffer((__gm__ bfloat16_t*)skip + offset);
        u.SetGlobalBuffer((__gm__ bfloat16_t*)updated + offset);
        DataCopy(residual, s, elems);
        CrossCoreWaitFlag<4, PIPE_MTE2>(0);
        SyncAll<true, readers>();
    }
    constexpr int partialOffset = (3*elems+2*width)*2 + 64*(batch+2)*4;
    static_assert(partialOffset + 3*elems*4 <= 192*1024);
    LocalTensor<float> parts(TPosition::VECCALC, partialOffset, 3*elems);
    if constexpr (Split) {
        GlobalTensor<float> gm;
        gm.SetGlobalBuffer((__gm__ float*)input + offset);
        for (int part = 0; part < 3; ++part)
            DataCopy(parts[part*elems], gm[part*rows*width], elems);
    } else {
        DataCopy(buf, x, elems);
    }
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    auto a = (__ubuf__ bfloat16_t*)buf.GetPhyAddr();
    auto r = (__ubuf__ bfloat16_t*)residual.GetPhyAddr();
    auto partial = (__ubuf__ float*)tmp.GetPhyAddr();
    auto stat = partial + 64*batch;
    if constexpr (Split) combine((__ubuf__ float*)parts.GetPhyAddr(), a);
    statistics<false, Residual>(a, r, partial, stat);
    if constexpr (Residual) {
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(u, buf, elems);
    }
    statistics<true, Residual>(a, r, partial, stat);
    normalize(a, (__ubuf__ bfloat16_t*)scale.GetPhyAddr(), (__ubuf__ bfloat16_t*)bias.GetPhyAddr(),
              stat, (__ubuf__ bfloat16_t*)out.GetPhyAddr());
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(y, out, elems);
}
}  // namespace vec
}  // namespace vision
