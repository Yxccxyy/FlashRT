#pragma once
#include "kernels/action_fa_cube_950.h"

namespace split_fa {

// Each block owns an M-row query group and a contiguous range of the
// six 128-key panels. All pipeline events are local to this range.
template<int M, int S>
__aicore__ inline void cube(GM_ADDR q, GM_ADDR k, GM_ADDR v, int length) {
    using namespace action_fa::fa_cube;
    static_assert(S > 0 && 6 % S == 0 && M % 16 == 0);
    constexpr int N = 128, tiles = 6 / S, slots = tiles == 1 ? 1 : 2;
    const int row = (GetBlockIdx() / S) * M;
    const int start = (GetBlockIdx() % S) * tiles * N;
    const int remaining = length - start;
    GlobalTensor<bfloat16_t> query, keys, values;
    query.SetGlobalBuffer((__gm__ bfloat16_t*)q + row * D);
    keys.SetGlobalBuffer((__gm__ bfloat16_t*)k + start * D);
    values.SetGlobalBuffer((__gm__ bfloat16_t*)v + start * D);

    // For S=6 a single P slot leaves room for all 80 query rows in L0A.
    // product() keeps the usual two-slot UB offsets even in that case.
    constexpr int pSize = slots * M * N, kvSize = slots * N * D;
    static_assert((M * D + pSize) * sizeof(bfloat16_t) <= 64 * 1024);
    static_assert(slots * M * (N + D) * sizeof(float) <= 256 * 1024);
    LocalTensor<bfloat16_t> p1(TPosition::A1, 0, pSize);
    LocalTensor<bfloat16_t> q1(TPosition::A1, pSize * 2, M * D);
    LocalTensor<bfloat16_t> k1(TPosition::B1, (pSize + M * D) * 2, kvSize);
    LocalTensor<bfloat16_t> v1(TPosition::B1, (pSize + M * D + kvSize) * 2, kvSize);
    LocalTensor<bfloat16_t> q0(TPosition::A2, 0, M * D);
    LocalTensor<bfloat16_t> p0(TPosition::A2, M * D * 2, pSize);
    LocalTensor<bfloat16_t> b0(TPosition::B2, 0, N * D);
    LocalTensor<float> scores(TPosition::CO1, 0, pSize);
    LocalTensor<float> partial(TPosition::CO1, pSize * sizeof(float), slots * M * D);

    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_MTE1>(1);
    fetch<M>(q1, query, 400 - row < M ? 400 - row : M, 4);
    prefetch<N>(k1, keys, remaining, 0, 0);
    if constexpr (tiles > 1) prefetch<N>(k1, keys, remaining, 1, 0);
    prefetch<N>(v1, values, remaining, 0, 2);
    WaitFlag<HardEvent::MTE2_MTE1>(4);
    load<M, D>(q0, q1);

    for (int t = 0; t <= tiles; ++t) {
        if (t < tiles) {
            const int slot = t & 1;
            product<M, N, false>(scores[slot * M * N], q0, k1[slot * N * D], b0, t, tiles);
            if (t + 2 < tiles) prefetch<N>(k1, keys, remaining, t + 2, 0);
        }
        if (t > 0) {
            const int slot = (t - 1) & 1;
            CrossCoreWaitFlag<4, PIPE_MTE1>(2 + slot);
            CrossCoreWaitFlag<4, PIPE_MTE1>(18 + slot);
            auto prob = p0[slot * M * N];
            load<M, N>(prob, p1[slot * M * N]);
            product<M, N, true>(partial[slot * M * D], prob, v1[slot * N * D], b0, t - 1, tiles);
        }
        if (t + 1 < tiles) prefetch<N>(v1, values, remaining, t + 1, 2);
    }
    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1);
}
}  // namespace split_fa
