// Ascend 950DT Gate/Up producer. The QKV projection uses the same input
// width, NZ panel layout and two single-destination BF16 Fixpipe transfers.
#pragma once
#include "encoder_gu_layout_950.h"

#include "encoder_qkv_cube_950.h"

namespace encoder_gu {
namespace cube {
using namespace AscendC;
using namespace encoder_qkv::cube;

__aicore__ inline void release_pair(int pair) {
    // Both AIVs must have drained the previous output before either UB
    // destination in this pair can be reused.
    CrossCoreWaitFlag<4, PIPE_FIX>(4 + pair);
    CrossCoreWaitFlag<4, PIPE_FIX>(20 + pair);
}
}  // namespace cube

template<int M, bool Reuse>
__aicore__ inline void run_cube(GM_ADDR x, GM_ADDR weight, int rows) {
    using namespace cube;
    using encoder_qkv::cube::width;
    static_assert(M > 0 && M <= 128 && M % 16 == 0);
    constexpr int columns = 16384 / n;
    constexpr int panels = width / l1K;
    GlobalTensor<bfloat16_t> a, b;
    a.SetGlobalBuffer((__gm__ bfloat16_t*)x);
    b.SetGlobalBuffer((__gm__ bfloat16_t*)weight);

    // At M=128: 384 KiB L1, up to 64 KiB L0A, 64 KiB L0B, 256 KiB L0C.
    // The reuse schedule holds one full K panel in L0A for both projections.
    LocalTensor<bfloat16_t> a1(TPosition::A1, 0, 2 * M * l1K);
    LocalTensor<bfloat16_t> b1(TPosition::B1, 2 * M * l1K * sizeof(bfloat16_t), 2 * n * l1K);
    LocalTensor<bfloat16_t> a2(TPosition::A2, 0, M * (Reuse ? l1K : 2 * l0K));
    LocalTensor<bfloat16_t> b2(TPosition::B2, 0, 2 * n * l0K);
    LocalTensor<float> c(TPosition::CO1, 0, 2 * M * n);
    for (int s = 0; s < 2; ++s) {
        SetFlag<HardEvent::MTE1_MTE2>(s);
        SetFlag<HardEvent::M_MTE1>(s);
        SetFlag<HardEvent::FIX_M>(s);
    }

    const int tiles = ((rows + M - 1) / M) * columns;
    int step = 0;
    for (int task = GetBlockIdx(); task < tiles; task += GetBlockNum(), ++step) {
        const int id = tile_id(task, tiles);
        const int row = id / columns * M;
        const int col = id % columns;
        const int valid = rows - row < M ? rows - row : M;
        const int pair = step & 1;
        for (int i = 0; i < 2 * panels; ++i) {
            // Sequential: all Gate panels, then all Up panels. Reuse:
            // alternate Gate and Up at each K, accumulating in separate L0C.
            const int part = Reuse ? i % 2 : i / panels;
            const int k = (Reuse ? i / 2 : i % panels) * l1K;
            const int s = i & 1;
            auto ap = a1[s * M * l1K];
            auto bp = b1[s * n * l1K];
            auto acc = c[part * M * n];
            WaitFlag<HardEvent::MTE1_MTE2>(s);
            if (!Reuse || part == 0) {
                encoder_qkv::cube::panel<M>(ap, a[row * width + k], valid);
            }
            DataCopy(bp, b[((2 * col + part) * width + k) * n], n * l1K);
            SetFlag<HardEvent::MTE2_MTE1>(s);
            WaitFlag<HardEvent::MTE2_MTE1>(s);
            if (k == 0) WaitFlag<HardEvent::FIX_M>(part);
#pragma unroll
            for (int j = 0; j < l1K; j += l0K) {
                const int t = (j / l0K) & 1;
                auto al = a2[M * (Reuse ? j : t * l0K)];
                auto bl = b2[t * n * l0K];
                // Waiting for the preceding use of B[t] also protects A:
                // its previous MMAD was at least two instructions earlier.
                WaitFlag<HardEvent::M_MTE1>(t);
                if (!Reuse || part == 0) load<M>(al, ap, j);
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
            if (k + l1K == width) {
                SetFlag<HardEvent::M_FIX>(part);
                WaitFlag<HardEvent::M_FIX>(part);
                if (part == 0 && step >= 2) release_pair(pair);
                publish<M>(acc, 2 * pair + part);
                SetFlag<HardEvent::FIX_M>(part);
            }
        }
    }
    for (int s = 0; s < 2; ++s) {
        if (s < step) release_pair(s);
        WaitFlag<HardEvent::MTE1_MTE2>(s);
        WaitFlag<HardEvent::M_MTE1>(s);
        WaitFlag<HardEvent::FIX_M>(s);
    }
}
}  // namespace encoder_gu
