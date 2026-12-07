#pragma once
#include "encoder_gu_cube_950.h"

namespace encoder_gu {
// After O has released L1, its paired Vector cores are still computing
// residual + RMSNorm. Fetch the first weight panels before the block barrier.
// SyncAll drains MTE2 before pipeline<..., Primed=true> consumes these slots.
template<int M, int K, int Slots>
__aicore__ inline void prime_weights(GM_ADDR w, int rows) {
    using namespace cube;
    using encoder_qkv::cube::width;
    constexpr int aSize = ((Slots + 1) / 2) * M * K;
    const int tiles = ((rows + M - 1) / M) * 64;
    const int col = tile_id(GetBlockIdx(), tiles) % 64;
    GlobalTensor<bfloat16_t> b;
    b.SetGlobalBuffer((__gm__ bfloat16_t*)w);
    LocalTensor<bfloat16_t> b1(TPosition::B1, aSize * 2, Slots * n * K);
    for (int s = 0; s < Slots; ++s) {
        DataCopy(b1[s * n * K], b[((2 * col + (s & 1)) * width + s / 2 * K) * n], n * K);
    }
}


template<int M, int K, int Slots, bool Packed = false, bool Primed = false>
__aicore__ inline void pipeline(GM_ADDR x, GM_ADDR w, int rows) {
    using namespace cube;
    using encoder_qkv::cube::width;
    constexpr int stages = 2 * width / K;
    // B rotates every panel. A rotates every pair and survives in L0A
    // through Up. Reusing an A slot is safe once the ordered MTE1 stream
    // has released B from Slots panels ago (2*aSlots >= Slots).
    constexpr int aSlots = (Slots + 1) / 2;
    constexpr int aSize = aSlots * M * K;
    static_assert((aSize + Slots * n * K) * 2 <= 512 * 1024);
    static_assert(K == 256 || K == 128);
    static_assert(Slots >= 2 && Slots <= 6 && M <= 128 && M % 16 == 0);
    GlobalTensor<bfloat16_t> a, b;
    a.SetGlobalBuffer((__gm__ bfloat16_t*)x);
    b.SetGlobalBuffer((__gm__ bfloat16_t*)w);
    LocalTensor<bfloat16_t> a1(TPosition::A1, 0, aSize);
    LocalTensor<bfloat16_t> b1(TPosition::B1, aSize * 2, Slots * n * K);
    LocalTensor<bfloat16_t> a2(TPosition::A2, 0, M * K);
    LocalTensor<bfloat16_t> b2(TPosition::B2, 0, 2 * n * l0K);
    LocalTensor<float> c(TPosition::CO1, 0, 2 * M * n);
    const int tiles = ((rows + M - 1) / M) * 64;
    const int core = GetBlockIdx(), blocks = GetBlockNum();
    const int count = (tiles + blocks - 1 - core) / blocks;
    if (count == 0) return;
    for (int s = 0; s < 2; ++s) {
        SetFlag<HardEvent::M_MTE1>(s);
        SetFlag<HardEvent::FIX_M>(s);
    }
    // Prime the ring. A is loaded only for Gate and held in L0A through Up.
    for (int s = 0; s < Slots; ++s) SetFlag<HardEvent::MTE1_MTE2>(s);
    int row = 0, col = 0;
    for (int next = 0; next < count * stages + Slots - 1; ++next) {
        if (next < count * stages) {
            if (next % stages == 0) {
                int id = tile_id(core + next / stages * blocks, tiles);
                row = id / 64 * M;
                col = id % 64;
            }
            const int s = next % Slots, k = next % stages / 2 * K;
            WaitFlag<HardEvent::MTE1_MTE2>(s);
            if (!(next & 1)) {
                auto ap = a1[(next / 2 % aSlots) * M * K];
                if constexpr (Packed) {
                    DataCopy(ap, a[row * width + k * M], M * K);
                } else {
                    Nd2NzParams p{};
                    p.ndNum = 1;
                    p.nValue = rows - row < M ? rows - row : M;
                    p.dValue = K;
                    p.srcDValue = width;
                    p.dstNzC0Stride = M;
                    p.dstNzNStride = 1;
                    DataCopy(ap, a[row * width + k], p);
                }
            }
            if (!Primed || next >= Slots) {
                DataCopy(b1[s * n * K], b[((2 * col + (next & 1)) * width + k) * n], n * K);
            }
            SetFlag<HardEvent::MTE2_MTE1>(s);
        }
        const int i = next - (Slots - 1);
        if (i < 0) continue;
        const int step = i / stages, part = i & 1, k = i % stages / 2 * K, s = i % Slots;
        auto ap = a1[(i / 2 % aSlots) * M * K];
        auto bp = b1[s * n * K];
        auto acc = c[part * M * n];
        WaitFlag<HardEvent::MTE2_MTE1>(s);
        if (k == 0) WaitFlag<HardEvent::FIX_M>(part);
#pragma unroll
        for (int j = 0; j < K; j += l0K) {
            const int t = (j / l0K) & 1;
            auto al = a2[M * j];
            auto bl = b2[t * n * l0K];
            WaitFlag<HardEvent::M_MTE1>(t);
            if (!part) load<M>(al, ap, j);
            load<n>(bl, bp, j);
            SetFlag<HardEvent::MTE1_M>(t);
            WaitFlag<HardEvent::MTE1_M>(t);
            MmadParams p{};
            p.m = M;
            p.n = n;
            p.k = l0K;
            p.cmatrixInitVal = k == 0 && j == 0;
            Mmad(acc, al, bl, p);
            SetFlag<HardEvent::M_MTE1>(t);
        }
        SetFlag<HardEvent::MTE1_MTE2>(s);
        if (k + K == width) {
            SetFlag<HardEvent::M_FIX>(part);
            WaitFlag<HardEvent::M_FIX>(part);
            if (!part && step >= 2) release_pair(step & 1);
            publish<M>(acc, 2 * (step & 1) + part);
            SetFlag<HardEvent::FIX_M>(part);
        }
    }
    for (int s = 0; s < Slots; ++s) WaitFlag<HardEvent::MTE1_MTE2>(s);
    for (int s = 0; s < 2; ++s) {
        if (s < count) release_pair(s);
        WaitFlag<HardEvent::M_MTE1>(s);
        WaitFlag<HardEvent::FIX_M>(s);
    }
}
}
