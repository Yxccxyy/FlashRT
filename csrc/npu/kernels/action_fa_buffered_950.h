#pragma once
#include "action_fa_cube_950.h"

namespace action_fa::buffered {
namespace staging {
using namespace AscendC;
using namespace action_fa::fa_cube;

constexpr int N = 128, panel = N * D;

// Fixed buckets keep the action rows at a static GM address. Skip the
// language gap during ND -> NZ so Softmax and PV see the same 128-key
// panels and reduction order as an exact-length replay.
struct Layout {
    int prefix;
    int action;
    int chunk = 50;
};

template<int Slots, int Base, bool Compact>
__aicore__ inline void stage(LocalTensor<bfloat16_t> dst, GlobalTensor<bfloat16_t> src,
                            int t, Layout layout) {
    const int slot = t % Slots;
    if (t >= Slots) WaitFlag<HardEvent::MTE1_MTE2>(Base + slot);
    auto block = dst[slot * panel];
    if constexpr (Compact) {
        const int begin = t * N;
        const int left = layout.prefix + layout.chunk - begin;
        const int count = left < N ? left : N;
        const int before = layout.prefix - begin;
        const int prefix = before < 0 ? 0 : (before < N ? before : N);
        zero_tail<N>(block, count);
        if (prefix) copy_rows<N>(block, src[begin * D], prefix);
        if (prefix < count) {
            // Each NZ row starts on a 32-byte boundary. Keep the original
            // panel stride for both copies, including odd prefix lengths.
            if (prefix) PipeBarrier<PIPE_MTE2>();
            const int row = layout.action + prefix - before;
            copy_rows<N>(block[prefix * 16], src[row * D], count - prefix);
        }
        SetFlag<HardEvent::MTE2_MTE1>(Base + slot);
    } else {
        fetch<N>(block, src[t * panel], N, Base + slot);
    }
}

}  // namespace staging

// Exact graphs provide entire readable panels. Fixed buckets compact the
// live prefix and action rows into the minimum number of panels.
template<int M, int Slots, bool Compact = false>
__aicore__ inline void cube(GM_ADDR q, GM_ADDR k, GM_ADDR v, int first, int live,
                            staging::Layout layout = {}, int paddedTiles = 6) {
    using namespace staging;
    static_assert((M == 16 || M == 32) && Slots >= 2 && Slots <= 4);
    const int tiles = Compact ? (layout.prefix + layout.chunk + N - 1) / N : paddedTiles;
    constexpr int K = Slots, V = Slots == 4 ? 3 : Slots;
    constexpr int pSize = 2 * M * N, qSize = M * D;
    static_assert((pSize + qSize + (K + V) * panel) * 2 <= 512 * 1024);
    GlobalTensor<bfloat16_t> query, keys, values;
    query.SetGlobalBuffer((__gm__ bfloat16_t*)q + first * D);
    keys.SetGlobalBuffer((__gm__ bfloat16_t*)k);
    values.SetGlobalBuffer((__gm__ bfloat16_t*)v);
    LocalTensor<bfloat16_t> p1(TPosition::A1, 0, pSize);
    LocalTensor<bfloat16_t> q1(TPosition::A1, pSize * 2, qSize);
    LocalTensor<bfloat16_t> k1(TPosition::B1, (pSize + qSize) * 2, K * panel);
    LocalTensor<bfloat16_t> v1(TPosition::B1, (pSize + qSize + K * panel) * 2, V * panel);
    LocalTensor<bfloat16_t> q0(TPosition::A2, 0, qSize);
    LocalTensor<bfloat16_t> p0(TPosition::A2, qSize * 2, pSize);
    LocalTensor<bfloat16_t> b0(TPosition::B2, 0, panel);
    LocalTensor<float> scores(TPosition::CO1, 0, pSize);
    LocalTensor<float> partial(TPosition::CO1, pSize * 4, 2 * M * D);

    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_MTE1>(1);
    fetch<M>(q1, query, live, 7);
    stage<K, 0, Compact>(k1, keys, 0, layout);
    stage<K, 0, Compact>(k1, keys, 1, layout);
    stage<V, K, Compact>(v1, values, 0, layout);
    if constexpr (K >= 3) {
        stage<K, 0, Compact>(k1, keys, 2, layout);
        stage<V, K, Compact>(v1, values, 1, layout);
    }
    if constexpr (K == 4) {
        stage<K, 0, Compact>(k1, keys, 3, layout);
        stage<V, K, Compact>(v1, values, 2, layout);
    }
    WaitFlag<HardEvent::MTE2_MTE1>(7);
    load<M, D>(q0, q1);

    // Queue MTE2 in consumption order K0 K1 V0 K2 V1 K3 V2 K4
    // V3 K5 V4 V5. Each refill follows the product that frees its slot.
    for (int t = 0; t <= tiles; ++t) {
        if (t < tiles) {
            const int slot = t & 1;
            product<M, N, false, K, 0>(scores[slot * M * N], q0, k1[(t % K) * panel], b0, t, tiles);
            if (t + K < tiles && !(K == 4 && t == 1)) stage<K, 0, Compact>(k1, keys, t + K, layout);
            if constexpr (K < 4) {
                if (t == 0) stage<V, K, Compact>(v1, values, V - 1, layout);
            }
        }
        if (t > 0) {
            const int slot = (t - 1) & 1;
            CrossCoreWaitFlag<4, PIPE_MTE1>(2 + slot);
            CrossCoreWaitFlag<4, PIPE_MTE1>(18 + slot);
            auto prob = p0[slot * M * N];
            load<M, N>(prob, p1[slot * M * N]);
            product<M, N, true, V, K>(partial[slot * M * D], prob,
                                     v1[((t - 1) % V) * panel], b0, t - 1, tiles);
            if (t - 1 + V < tiles) stage<V, K, Compact>(v1, values, t - 1 + V, layout);
            if constexpr (K == 4) {
                if (t == 1 && tiles == 6) stage<K, 0, Compact>(k1, keys, 5, layout);
            }
        }
    }
    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1);
}
}  // namespace action_fa::buffered
