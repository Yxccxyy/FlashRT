#pragma once
#include "kernel_operator.h"

namespace action_fa {
using namespace AscendC;

namespace vec {
namespace R = AscendC::Reg;
constexpr R::CastTrait narrow = {R::RegLayout::ZERO, R::SatMode::NO_SAT,
    R::MaskMergeMode::ZEROING, RoundMode::CAST_ROUND};

constexpr R::CastTrait narrowOdd = {R::RegLayout::ONE, R::SatMode::NO_SAT,
    R::MaskMergeMode::ZEROING, RoundMode::CAST_ROUND};

// Two slots let softmax(t+1) precede update(t). Each holds the running max,
// running sum and rescale factor. Max and factor use one aligned block
// per row. Sums are contiguous so one register updates all rows.
constexpr int stride = 8;
// One extra UB block per row spreads the four Gather streams across banks.
constexpr int pitch = 128 + 8;

template<int Rows, bool First>
__aicore__ inline void probabilities(__ubuf__ float* scores, __ubuf__ float* scratch, __ubuf__ bfloat16_t* prob,
                                    __ubuf__ float* cur, __ubuf__ float* prev, uint32_t valid) {
    using namespace AscendC::Reg;
    constexpr int field = Rows * stride;
    uint32_t evenCount = (valid + 1) / 2, oddCount = valid / 2;
    __VEC_SCOPE__ {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        MaskReg one = CreateMask<float, MaskPattern::VL1>();
        MaskReg all16 = CreateMask<bfloat16_t, MaskPattern::ALL>();
        MaskReg even = UpdateMask<float>(evenCount);
        MaskReg odd = UpdateMask<float>(oddCount);
        RegTensor<float> a, b, floorVal, maxPair, rowMax, m, oldMax, factor;
        RegTensor<bfloat16_t> evenBF, oddBF, packed;
        Duplicate(floorVal, -3.402823466e38f, all);
        for (uint16_t r = 0; r < static_cast<uint16_t>(Rows); ++r) {
            const uint32_t s = r * stride;
            LoadAlign<float, LoadDist::DIST_DINTLV_B32>(a, b, scores + r * 128);
            Muls(a, a, 0.0625f, all);
            Muls(b, b, 0.0625f, all);
            Select(a, a, floorVal, even);
            Select(b, b, floorVal, odd);
            Max(maxPair, a, b, all);
            Reduce<R::ReduceType::MAX, float, float, R::MaskMergeMode::ZEROING>(rowMax, maxPair, all);
            Duplicate(m, rowMax, all);
            if constexpr (!First) {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(oldMax, prev + s);
                Max(m, m, oldMax, all);
                ExpSub(factor, oldMax, m, one);
                StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(cur + 2 * field + s, factor, one);
            }
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(cur + s, m, one);
            ExpSub(a, a, m, all);
            ExpSub(b, b, m, all);

            // Keep FP32 exponents for the denominator while Cube reads BF16 P.
            RegTensor<float> left, right;
            Interleave(left, right, a, b);
            StoreAlign(scratch + r * pitch, left, all);
            StoreAlign(scratch + r * pitch + 64, right, all);

            // Interleave adjacent keys and stride by Rows blocks to produce
            // compact NZ [8, Rows, 16] directly for the UB -> L1 transfer.
            Cast<bfloat16_t, float, narrow>(evenBF, a, all);
            Cast<bfloat16_t, float, narrowOdd>(oddBF, b, all);
            Or((RegTensor<uint16_t>&)packed, (RegTensor<uint16_t>&)evenBF,
               (RegTensor<uint16_t>&)oddBF, all16);
            StoreAlign<bfloat16_t, R::DataCopyMode::DATA_BLOCK_COPY, R::PostLiteral::POST_MODE_UPDATE>(
                prob, packed, Rows, 1, all16);
        }
    }
}

template<int Rows, bool First>
__aicore__ inline void denominator(__ubuf__ float* scratch, __ubuf__ float* cur, __ubuf__ float* prev) {
    using namespace AscendC::Reg;
    constexpr int field = Rows * stride;
    __VEC_SCOPE__ {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> factor, oldSum, sum;
        // The CANN DN kernel sums each consecutive group of 32 keys in
        // order, then combines (group0 + group2) + (group1 + group3).
        // A horizontal ReduceSum changes BF16 outputs near rounding ties.
        // Each lane follows one group, for all rows in parallel.
        uint32_t groupsCount = 4 * Rows, rowsCount = Rows;
        MaskReg groups = UpdateMask<float>(groupsCount);
        MaskReg rows = UpdateMask<float>(rowsCount);
        RegTensor<uint32_t> lane, index;
        RegTensor<float> partial, values, evenGroups, oddGroups;
        Arange((RegTensor<int32_t>&)lane, 0);
        // Lane 4*r+g starts at r*pitch + 32*g.
        RegTensor<uint32_t> padding;
        Duplicate(padding, ~3u, all);
        And(padding, lane, padding, all);
        Muls(padding, padding, uint32_t((pitch - 128) / 4), all);
        Muls(index, lane, uint32_t(32), all);
        Add(index, index, padding, all);
        Duplicate(partial, 0.0f, all);
        for (uint16_t i = 0; i < 32; ++i) {
            Gather(values, scratch + i, index, groups);
            Add(partial, partial, values, groups);
        }
        RegTensor<float> g0, g1, g2, g3;
        DeInterleave(evenGroups, oddGroups, partial, partial);
        DeInterleave(g0, g2, evenGroups, evenGroups);
        DeInterleave(g1, g3, oddGroups, oddGroups);
        Add(g0, g0, g2, rows);
        Add(g1, g1, g3, rows);
        Add(sum, g0, g1, rows);
        if constexpr (!First) {
            Muls(index, lane, (uint32_t)stride, all);
            Gather(factor, cur + 2 * field, index, rows);
            LoadAlign(oldSum, prev + field);
            Mul(oldSum, oldSum, factor, rows);
            Add(sum, oldSum, sum, rows);
        }
        StoreAlign(cur + field, sum, rows);
    }
}

template<int Rows, bool First, bool Last>
__aicore__ inline void accumulate(__ubuf__ float* pv, __ubuf__ float* acc,
                                  __ubuf__ float* cur, __ubuf__ bfloat16_t* out) {
    using namespace AscendC::Reg;
    constexpr int field = Rows * stride;
    __VEC_SCOPE__ {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> factor, sum, x, old;
        RegTensor<bfloat16_t> packed;
        for (uint16_t r = 0; r < static_cast<uint16_t>(Rows); ++r) {
            if constexpr (!First) {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(factor, cur + 2 * field + r * stride);
            }
            if constexpr (Last) {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(sum, cur + field + r);
            }
#pragma unroll
            for (uint16_t i = 0; i < 4; ++i) {
                const uint32_t pos = r * 256 + i * 64;
                LoadAlign(x, pv + pos);
                if constexpr (!First) {
                    LoadAlign(old, acc + pos);
                    Mul(old, old, factor, all);
                    Add(x, old, x, all);
                }
                if constexpr (Last) {
                    Div(x, x, sum, all);
                    Cast<bfloat16_t, float, narrow>(packed, x, all);
                    StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(out + pos, packed, all);
                } else {
                    StoreAlign(acc + pos, x, all);
                }
            }
        }
    }
}
}  // namespace vec

// valid is the number of real keys in this tile (1..128).
template<int Rows, int N>
__aicore__ inline void softmax(LocalTensor<float> scores, LocalTensor<float> scratch, LocalTensor<bfloat16_t> prob,
                               LocalTensor<float> state, int tile, int valid) {
    static_assert(N == 128 && (Rows == 8 || Rows == 16));
    constexpr int slot = 3 * Rows * vec::stride;
    auto x = (__ubuf__ float*)scores.GetPhyAddr();
    auto p = (__ubuf__ bfloat16_t*)prob.GetPhyAddr();
    auto base = (__ubuf__ float*)state.GetPhyAddr();
    auto cur = base + (tile & 1) * slot;
    auto prev = base + ((tile + 1) & 1) * slot;
    PipeBarrier<PIPE_V>();
    if (tile == 0) {
        vec::probabilities<Rows, true>(x, (__ubuf__ float*)scratch.GetPhyAddr(), p, cur, prev, valid);
    } else {
        vec::probabilities<Rows, false>(x, (__ubuf__ float*)scratch.GetPhyAddr(), p, cur, prev, valid);
    }
}

template<int Rows>
__aicore__ inline void update(LocalTensor<float> pv, LocalTensor<float> acc,
                              LocalTensor<float> state, LocalTensor<bfloat16_t> out,
                              int tile, bool last) {
    auto x = (__ubuf__ float*)pv.GetPhyAddr();
    auto a = (__ubuf__ float*)acc.GetPhyAddr();
    auto cur = (__ubuf__ float*)state.GetPhyAddr() + (tile & 1) * 3 * Rows * vec::stride;
    auto y = (__ubuf__ bfloat16_t*)out.GetPhyAddr();
    PipeBarrier<PIPE_V>();
    if (tile == 0) {
        if (last) vec::accumulate<Rows, true, true>(x, a, cur, y);
        else vec::accumulate<Rows, true, false>(x, a, cur, y);
    } else if (last) {
        vec::accumulate<Rows, false, true>(x, a, cur, y);
    } else {
        vec::accumulate<Rows, false, false>(x, a, cur, y);
    }
}
}  // namespace action_fa
