#pragma once
#include "action_fa_cube_950.h"
#include "action_fa_vec_950.h"

namespace action_fa {
using namespace AscendC;

// Each pair of vectors shares a Cube. FIX splits rows into the paired
// UBs. Each vector sends its half of the probability tile straight to L1.
template<int M, int N, bool uneven = false>
__aicore__ inline void run_vec(GM_ADDR out, int length, int first = 0, int live = M) {
    constexpr int R = M / 2, D = 256;
    constexpr int scores = 2 * R * N, values = 2 * R * D;
    constexpr int stateSize = 6 * R * vec::stride;
    constexpr int accOffset = scores + values + stateSize;
    constexpr int outBytes = (accOffset + R * D) * sizeof(float);
    LocalTensor<float> qk(TPosition::VECCALC, 0, scores);
    LocalTensor<float> pv(TPosition::VECCALC, scores * 4, values);
    LocalTensor<float> state(TPosition::VECCALC, (scores + values) * 4, stateSize);
    LocalTensor<float> acc(TPosition::VECCALC, accOffset * 4, R * D);
    LocalTensor<bfloat16_t> result(TPosition::VECCALC, outBytes, R * D);
    LocalTensor<bfloat16_t> prob(TPosition::VECCALC, outBytes + R * D * 2, scores);
    LocalTensor<bfloat16_t> l1(TPosition::A1, 0, 2 * M * N);
    LocalTensor<float> scratch(TPosition::VECCALC, outBytes + R * D * 2 + scores * 2, R * vec::pitch);
    const int tiles = (length + N - 1) / N;
    const int half = GetSubBlockIdx() * R * 16;
    for (int t = 0; t <= tiles; ++t) {
        if (t < tiles) {
            int slot = t & 1;
            auto p = prob[slot * R * N];
            CrossCoreWaitFlag<4, PIPE_V>(slot);
            softmax<R, N>(qk[slot * R * N], scratch, p, state, t, t + 1 == tiles ? length - t * N : N);
            SetFlag<HardEvent::V_MTE3>(slot);
            WaitFlag<HardEvent::V_MTE3>(slot);
            DataCopy(l1[slot * M * N + half], p, DataCopyParams{N / 16, R, 0, R});
            CrossCoreSetFlag<4, PIPE_MTE3>(2 + slot);
            // Release P first so PV can overlap the FP32 denominator.
            auto ptr = (__ubuf__ float*)scratch.GetPhyAddr();
            auto base = (__ubuf__ float*)state.GetPhyAddr();
            auto cur = base + slot * stateSize / 2;
            auto prev = base + (1 - slot) * stateSize / 2;
            PipeBarrier<PIPE_V>();
            if (t == 0) vec::denominator<R, true>(ptr, cur, prev);
            else vec::denominator<R, false>(ptr, cur, prev);
        }
        if (t > 0) {
            int slot = (t - 1) & 1;
            CrossCoreWaitFlag<4, PIPE_V>(4 + slot);
            update<R>(pv[slot * R * D], acc, state, result, t - 1, t == tiles);
            if (t + 1 < tiles) CrossCoreSetFlag<4, PIPE_V>(6 + slot);
        }
    }
    // Padded halves still participate in every handshake.
    const int offset = GetSubBlockIdx() * R;
    const int row = uneven ? first + offset : GetBlockIdx() * R;
    const int count = uneven && live - offset < R ? live - offset : R;
    if (row < 400 && count > 0) {
        GlobalTensor<bfloat16_t> dst;
        dst.SetGlobalBuffer((__gm__ bfloat16_t*)out + row * D);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(dst, result, count * D);
    }
}

template<int M, int N>
__global__ __aicore__ void action_fa_950(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR out, int length) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIC { cube<M, N>(q, k, v, length); }
    if ASCEND_IS_AIV { run_vec<M, N>(out, length); }
}
}  // namespace action_fa
