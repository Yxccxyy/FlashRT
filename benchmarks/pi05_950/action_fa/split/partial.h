#pragma once
#include "kernels/action_fa_vec_950.h"

namespace split_fa {
using namespace AscendC;
namespace local {
using namespace action_fa::vec;

template<int Rows, bool First>
__aicore__ inline void probabilities(__ubuf__ float* scores, __ubuf__ bfloat16_t* prob,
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

            // Each split has its own running maximum. Keep an unrounded
            // denominator for the final cross-split rescaling.
            RegTensor<float> sum, old;
            Add(sum, a, b, all);
            ReduceSum(sum, sum, all);
            if constexpr (!First) {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(old, prev + field + s);
                Mul(old, old, factor, one);
                Add(sum, old, sum, one);
            }
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(cur + field + s, sum, one);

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

}  // namespace local

// A split owns a contiguous subset of the six KV panels. The two AIVs
// each process half of its Q rows, using the production FIX/UB layout.
template<int M, int S>
__aicore__ inline void partial(GM_ADDR workspace, int length) {
    constexpr int R = M / 2, N = 128, D = 256, tiles = 6 / S;
    constexpr int slots = tiles == 1 ? 1 : 2;
    constexpr int scores = M * N, values = slots * R * D;
    constexpr int field = R * 8, stateSize = slots * 3 * field;
    constexpr int accOffset = scores + values + stateSize;
    constexpr int probOffset = accOffset + (tiles == 1 ? 0 : R * D);
    static_assert(probOffset * 4 + slots * R * N * 2 <= 192 * 1024);
    LocalTensor<float> qk(TPosition::VECCALC, 0, scores);
    LocalTensor<float> pv(TPosition::VECCALC, scores * 4, values);
    LocalTensor<float> state(TPosition::VECCALC, (scores + values) * 4, stateSize);
    LocalTensor<float> acc(TPosition::VECCALC, accOffset * 4, R * D);
    LocalTensor<bfloat16_t> prob(TPosition::VECCALC, probOffset * 4, slots * R * N);
    LocalTensor<bfloat16_t> l1(TPosition::A1, 0, slots * M * N);
    const int block = GetBlockIdx() / 2, split = block % S;
    const int half = GetSubBlockIdx() * R;
    const int row = (block / S) * M + half;
    auto base = (__ubuf__ float*)state.GetPhyAddr();
    for (int t = 0; t <= tiles; ++t) {
        if (t < tiles) {
            int slot = t & 1;
            int valid = split * tiles + t == 5 ? length - 640 : N;
            auto p = prob[slot * R * N];
            auto x = (__ubuf__ float*)qk[slot * R * N].GetPhyAddr();
            auto y = (__ubuf__ bfloat16_t*)p.GetPhyAddr();
            auto cur = base + slot * 3 * field;
            CrossCoreWaitFlag<4, PIPE_V>(slot);
            PipeBarrier<PIPE_V>();
            if (t == 0) local::probabilities<R, true>(x, y, cur, cur, valid);
            else local::probabilities<R, false>(x, y, cur, base + (1 - slot) * 3 * field, valid);
            SetFlag<HardEvent::V_MTE3>(slot);
            WaitFlag<HardEvent::V_MTE3>(slot);
            DataCopy(l1[slot * M * N + half * 16], p, DataCopyParams{N / 16, R, 0, R});
            CrossCoreSetFlag<4, PIPE_MTE3>(2 + slot);
        }
        if (t > 0) {
            int slot = (t - 1) & 1;
            CrossCoreWaitFlag<4, PIPE_V>(4 + slot);
            if constexpr (tiles > 1) {
                // Keep the numerator in FP32 until all partitions are merged.
                auto x = (__ubuf__ float*)pv[slot * R * D].GetPhyAddr();
                auto a = (__ubuf__ float*)acc.GetPhyAddr();
                auto cur = base + slot * 3 * field;
                PipeBarrier<PIPE_V>();
                if (t == 1) action_fa::vec::accumulate<R, true, false>(x, a, cur, nullptr);
                else action_fa::vec::accumulate<R, false, false>(x, a, cur, nullptr);
                if (t + 1 < tiles) CrossCoreSetFlag<4, PIPE_V>(6 + slot);
            }
        }
    }
    // Even a padded half participates in the merge, which recycles this
    // UB. Drain its Vector work before the MTE3 -> MTE2 global barrier.
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    if (row < 400) {
        int live = 400 - row < R ? 400 - row : R;
        int offset = split * 400 + row;
        constexpr int last = ((tiles - 1) & 1) * 3 * field;
        GlobalTensor<float> dst;
        dst.SetGlobalBuffer((__gm__ float*)workspace);
        if constexpr (tiles == 1) DataCopy(dst[offset * D], pv, live * D);
        else DataCopy(dst[offset * D], acc, live * D);
        DataCopy(dst[S * 400 * D + offset * 8], state[last], live * 8);
        DataCopy(dst[S * 400 * (D + 8) + offset * 8], state[last + field], live * 8);
    }
}
}  // namespace split_fa
