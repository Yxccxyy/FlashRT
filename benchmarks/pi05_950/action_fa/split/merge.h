#pragma once
#include "kernel_operator.h"

namespace split_fa {
using namespace AscendC;

namespace reduction {
constexpr int capacity = 8;  // 400 rows across at least 50 AIVs.
constexpr Reg::CastTrait narrow = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
    Reg::MaskMergeMode::ZEROING, RoundMode::CAST_ROUND};

// Each partition used its own running maximum. Rescale both the FP32
// numerator and its denominator to the common maximum before dividing.
template<int S>
__aicore__ inline void combine(__ubuf__ float* p, __ubuf__ float* stats,
                               __ubuf__ bfloat16_t* out, uint16_t rows) {
    using namespace AscendC::Reg;
    __VEC_SCOPE__ {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> m, local, scale, d, total, x, a0, a1, a2, a3;
        RegTensor<bfloat16_t> packed;
        for (uint16_t r = 0; r < rows; ++r) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(m, stats + r * 8);
#pragma unroll
            for (uint16_t s = 1; s < static_cast<uint16_t>(S); ++s) {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(local, stats + (s * capacity + r) * 8);
                Max(m, m, local, all);
            }
            Duplicate(total, 0.0f, all);
            Duplicate(a0, 0.0f, all);
            Duplicate(a1, 0.0f, all);
            Duplicate(a2, 0.0f, all);
            Duplicate(a3, 0.0f, all);
#pragma unroll
            for (uint16_t s = 0; s < static_cast<uint16_t>(S); ++s) {
                uint32_t row = s * capacity + r;
                LoadAlign<float, LoadDist::DIST_BRC_B32>(local, stats + row * 8);
                LoadAlign<float, LoadDist::DIST_BRC_B32>(d, stats + (S * capacity + row) * 8);
                ExpSub(scale, local, m, all);
                Mul(d, d, scale, all);
                Add(total, total, d, all);
                LoadAlign(x, p + row * 256);
                Mul(x, x, scale, all);
                Add(a0, a0, x, all);
                LoadAlign(x, p + row * 256 + 64);
                Mul(x, x, scale, all);
                Add(a1, a1, x, all);
                LoadAlign(x, p + row * 256 + 128);
                Mul(x, x, scale, all);
                Add(a2, a2, x, all);
                LoadAlign(x, p + row * 256 + 192);
                Mul(x, x, scale, all);
                Add(a3, a3, x, all);
            }
            Div(a0, a0, total, all);
            Div(a1, a1, total, all);
            Div(a2, a2, total, all);
            Div(a3, a3, total, all);
            Cast<bfloat16_t, float, narrow>(packed, a0, all);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(out + r * 256, packed, all);
            Cast<bfloat16_t, float, narrow>(packed, a1, all);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(out + r * 256 + 64, packed, all);
            Cast<bfloat16_t, float, narrow>(packed, a2, all);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(out + r * 256 + 128, packed, all);
            Cast<bfloat16_t, float, narrow>(packed, a3, all);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(out + r * 256 + 192, packed, all);
        }
    }
}
}  // namespace reduction

// Called after the cross-core MTE3 -> MTE2 barrier. The workspace is
// numerator[S,400,256], max[S,400,8], sum[S,400,8], all FP32. The
// padded stats use only lane zero. Reuse the completed FA's UB space.
template<int S>
__aicore__ inline void merge(GM_ADDR workspace, GM_ADDR out, int vectors) {
    constexpr int R = reduction::capacity;
    constexpr int values = S * R * 256, fields = 2 * S * R * 8;
    int id = GetBlockIdx();
    int first = id * 400 / vectors;
    int rows = (id + 1) * 400 / vectors - first;
    GlobalTensor<float> src;
    GlobalTensor<bfloat16_t> dst;
    src.SetGlobalBuffer((__gm__ float*)workspace);
    dst.SetGlobalBuffer((__gm__ bfloat16_t*)out + first * 256);
    LocalTensor<float> stats(TPosition::VECCALC, 0, fields);
    LocalTensor<float> p(TPosition::VECCALC, fields * 4, values);
    LocalTensor<bfloat16_t> result(TPosition::VECCALC, (fields + values) * 4, R * 256);
    DataCopy(stats, src[S * 400 * 256 + first * 8],
             DataCopyParams{2 * S, uint16_t(rows), uint16_t(400 - rows), uint16_t(R - rows)});
    DataCopy(p, src[first * 256], DataCopyParams{S, uint16_t(rows * 32),
             uint16_t((400 - rows) * 32), uint16_t((R - rows) * 32)});
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    reduction::combine<S>((__ubuf__ float*)p.GetPhyAddr(), (__ubuf__ float*)stats.GetPhyAddr(),
                          (__ubuf__ bfloat16_t*)result.GetPhyAddr(), rows);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(dst, result, rows * 256);
}
}  // namespace split_fa
