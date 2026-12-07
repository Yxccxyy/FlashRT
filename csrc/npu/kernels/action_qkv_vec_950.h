#pragma once
#include "kernel_operator.h"

namespace action_qkv {
namespace vec {
using namespace AscendC;
namespace R = AscendC::Reg;
constexpr R::CastTrait widen = {R::RegLayout::ZERO, R::SatMode::UNKNOWN,
    R::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr R::CastTrait narrow = {R::RegLayout::ZERO, R::SatMode::NO_SAT,
    R::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr int maxRows = 26, lanes = 64, stride = 2 * lanes;

// Each register pairs the same channels from both halves of a head. Always
// store full vectors into padded UB rows. Only valid columns are sent to GM.
template<int Half>
__aicore__ inline void rotate(__ubuf__ bfloat16_t* input, __ubuf__ float* cosine,
                             __ubuf__ float* sine, __ubuf__ bfloat16_t* output, uint16_t rows) {
    using namespace AscendC::Reg;
    __VEC_SCOPE__ {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> c0, c1, s0, s1, x0, x1, a, b;
        RegTensor<bfloat16_t> packed;
        for (uint16_t row = 0; row < rows; ++row) {
            uint32_t i = row * stride;
            uint32_t j = row * (2 * Half);
            LoadAlign(c0, cosine + i);
            LoadAlign(c1, cosine + i + lanes);
            LoadAlign(s0, sine + i);
            LoadAlign(s1, sine + i + lanes);
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(packed, input + j);
            Cast<float, bfloat16_t, widen>(x0, packed, all);
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(packed, input + j + Half);
            Cast<float, bfloat16_t, widen>(x1, packed, all);
            Mul(a, x0, c0, all);
            Mul(b, x1, s0, all);
            Sub(a, a, b, all);
            Cast<bfloat16_t, float, narrow>(packed, a, all);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(output + i, packed, all);
            Mul(a, x1, c1, all);
            Mul(b, x0, s1, all);
            Add(a, a, b, all);
            Cast<bfloat16_t, float, narrow>(packed, a, all);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(output + i + lanes, packed, all);
        }
    }
}

template<int SrcHalf>
__aicore__ inline void scatter(GlobalTensor<bfloat16_t> dst, LocalTensor<bfloat16_t> src,
                               int width, int dstStride, uint16_t rows) {
    DataCopyParams p{rows, static_cast<uint16_t>(width / 16),
                     static_cast<uint16_t>((2 * SrcHalf - width) / 16),
                     static_cast<uint16_t>((dstStride - width) / 16)};
    DataCopy(dst, src, p);
    DataCopy(dst[128], src[SrcHalf], p);
}
}  // namespace vec

template<int Rows>
constexpr int firstRows = Rows == 10 ? 8 : 24;

template<int Half, int Rows>
__aicore__ inline void consume(GM_ADDR cosine, GM_ADDR sine, GM_ADDR query,
                               GM_ADDR keys, GM_ADDR values, int prefix) {
    using namespace vec;
    static_assert(Half > 0 && Half <= lanes && Half % 16 == 0);
    constexpr int groups = (128 + Half - 1) / Half;
    constexpr int elems = maxRows * stride;
    const int id = GetBlockIdx() / 2;
    const int head = id / groups;
    const int start = id % groups * Half;
    const int width = start + Half > 128 ? 128 - start : Half;
    const int row = GetSubBlockIdx() * firstRows<Rows>;
    const uint16_t rows = row == 0 ? firstRows<Rows> : Rows - firstRows<Rows>;
    const int pos = (prefix + row) * 256 + start;

    // Fixpipe writes [rows, 2*Half] at offset zero. Reserve enough room for
    // the final full-width register load even when Half is less than 64.
    LocalTensor<bfloat16_t> x(TPosition::VECCALC, 0, elems);
    GlobalTensor<bfloat16_t> dst;
    if (head == 9) {
        dst.SetGlobalBuffer((__gm__ bfloat16_t*)values + pos);
        CrossCoreWaitFlag<4, PIPE_MTE3>(0);
        scatter<Half>(dst, x, width, 256, rows);
    } else {
        LocalTensor<bfloat16_t> out(TPosition::VECCALC, 2 * elems, elems);
        LocalTensor<float> c(TPosition::VECCALC, 4 * elems, elems);
        LocalTensor<float> s(TPosition::VECCALC, 8 * elems, elems);
        GlobalTensor<float> cg, sg;
        cg.SetGlobalBuffer((__gm__ float*)cosine + pos);
        sg.SetGlobalBuffer((__gm__ float*)sine + pos);
        // Both table halves have the same stride, including across rows.
        DataCopyParams p{static_cast<uint16_t>(2 * rows), static_cast<uint16_t>(width / 8),
                         static_cast<uint16_t>((128 - width) / 8),
                         static_cast<uint16_t>((lanes - width) / 8)};
        DataCopy(c, cg, p);
        DataCopy(s, sg, p);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        CrossCoreWaitFlag<4, PIPE_V>(0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        rotate<Half>((__ubuf__ bfloat16_t*)x.GetPhyAddr(), (__ubuf__ float*)c.GetPhyAddr(),
                     (__ubuf__ float*)s.GetPhyAddr(), (__ubuf__ bfloat16_t*)out.GetPhyAddr(), rows);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        if (head == 8) {
            dst.SetGlobalBuffer((__gm__ bfloat16_t*)keys + pos);
            scatter<lanes>(dst, out, width, 256, rows);
        } else {
            dst.SetGlobalBuffer((__gm__ bfloat16_t*)query + row * 2048 + head * 256 + start);
            scatter<lanes>(dst, out, width, 2048, rows);
        }
    }
}
}  // namespace action_qkv
