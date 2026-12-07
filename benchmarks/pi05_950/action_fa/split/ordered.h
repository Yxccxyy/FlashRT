#pragma once
#include "kernels/action_fa_vec_950.h"

namespace split_fa {
using namespace AscendC;

// The second Cube can prefetch and issue two QK products immediately.
// Its vectors wait for the running max, denominator and FP32 numerator
// before rounding any probabilities, preserving the six-panel recurrence.
template<bool Second>
__aicore__ inline void ordered_half(GM_ADDR workspace, GM_ADDR out, int length) {
    constexpr int R = 16, M = 32, N = 128, D = 256;
    constexpr int scores = 2 * R * N, values = 2 * R * D;
    constexpr int field = R * action_fa::vec::stride, slotSize = 3 * field;
    constexpr int accOffset = scores + values + 2 * slotSize;
    constexpr int end = (accOffset + R * D) * 4;
    LocalTensor<float> qk(TPosition::VECCALC, 0, scores);
    LocalTensor<float> pv(TPosition::VECCALC, scores * 4, values);
    LocalTensor<float> state(TPosition::VECCALC, (scores + values) * 4, 2 * slotSize);
    LocalTensor<float> acc(TPosition::VECCALC, accOffset * 4, R * D);
    LocalTensor<bfloat16_t> result(TPosition::VECCALC, end, R * D);
    LocalTensor<bfloat16_t> prob(TPosition::VECCALC, end + R * D * 2, scores);
    LocalTensor<float> scratch(TPosition::VECCALC, end + (R * D + scores) * 2,
                               R * action_fa::vec::pitch);
    LocalTensor<bfloat16_t> l1(TPosition::A1, 0, scores * 2);
    const int sub = GetSubBlockIdx();
    const int group = GetBlockIdx() / 4 * 2 + sub;
    GlobalTensor<float> transfer;
    transfer.SetGlobalBuffer((__gm__ float*)workspace + group * (R * D + 2 * field));
    if constexpr (Second) {
        DataCopy(state[slotSize], transfer, 2 * field);
        DataCopy(acc, transfer[2 * field], R * D);
        SetFlag<HardEvent::MTE2_V>(0);
        WaitFlag<HardEvent::MTE2_V>(0);
    }
    auto base = (__ubuf__ float*)state.GetPhyAddr();
    // The production helpers use the panel index only for parity and
    // the first-panel predicate. Restart at even slot zero on both sides.
    constexpr int start = Second ? 4 : 0;
    for (int t = 0; t <= 3; ++t) {
        if (t < 3) {
            int slot = t & 1;
            auto p = prob[slot * R * N];
            CrossCoreWaitFlag<4, PIPE_V>(slot);
            action_fa::softmax<R, N>(qk[slot * R * N], scratch, p, state, start + t,
                                      Second && t == 2 ? length - 640 : N);
            SetFlag<HardEvent::V_MTE3>(slot);
            WaitFlag<HardEvent::V_MTE3>(slot);
            DataCopy(l1[slot * M * N + sub * R * 16], p, DataCopyParams{N / 16, R, 0, R});
            CrossCoreSetFlag<4, PIPE_MTE3>(2 + slot);
            auto x = (__ubuf__ float*)scratch.GetPhyAddr();
            auto cur = base + slot * slotSize;
            auto prev = base + (1 - slot) * slotSize;
            PipeBarrier<PIPE_V>();
            if (start + t == 0) action_fa::vec::denominator<R, true>(x, cur, prev);
            else action_fa::vec::denominator<R, false>(x, cur, prev);
        }
        if (t > 0) {
            int slot = (t - 1) & 1;
            CrossCoreWaitFlag<4, PIPE_V>(4 + slot);
            action_fa::update<R>(pv[slot * R * D], acc, state, result, start + t - 1, Second && t == 3);
            if (t == 1) CrossCoreSetFlag<4, PIPE_V>(6);
        }
    }
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    if constexpr (Second) {
        if (group * R < 400) {
            GlobalTensor<bfloat16_t> dst;
            dst.SetGlobalBuffer((__gm__ bfloat16_t*)out + group * R * D);
            DataCopy(dst, result, R * D);
        }
    } else {
        DataCopy(transfer, state, 2 * field);
        DataCopy(transfer[2 * field], acc, R * D);
    }
}

constexpr SyncAllConfig ready = {PIPE_MTE3, PIPE_MTE2};
__global__ __aicore__ void split_attention_950_ordered(GM_ADDR q, GM_ADDR k, GM_ADDR v,
                                                       GM_ADDR out, GM_ADDR workspace, int length) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIC { cube<32, 2>(q, k, v, length); }
    if ASCEND_IS_AIV {
        bool second = (GetBlockIdx() / 2) & 1;
        if (!second) ordered_half<false>(workspace, out, length);
        SyncAll<true, ready>();
        if (second) ordered_half<true>(workspace, out, length);
    }
}
}  // namespace split_fa
