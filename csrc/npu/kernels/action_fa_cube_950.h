// Pi0.5 action MQA on 950DT. All 400 query rows share one K/V head.
#pragma once
#include "kernel_operator.h"

namespace action_fa {
namespace fa_cube {
using namespace AscendC;
constexpr int D = 256;
constexpr FixpipeConfig toUb = {CO2Layout::ROW_MAJOR, true};

template<int Rows>
__aicore__ inline void zero_tail(LocalTensor<bfloat16_t> dst, int valid) {
    // Fill only the unused NZ rows. A zero probability alone would not
    // suppress NaNs left in the last V panel by an earlier kernel.
    if (valid < Rows) {
        InitConstValueParams<bfloat16_t> pad{D / 16, static_cast<uint16_t>(Rows - valid),
                                             static_cast<uint16_t>(valid), static_cast<bfloat16_t>(0)};
        InitConstValue(dst[valid * 16], pad);
        PipeBarrier<PIPE_MTE2>();
    }
}

template<int Rows>
__aicore__ inline void copy_rows(LocalTensor<bfloat16_t> dst, GlobalTensor<bfloat16_t> src, int valid) {
    Nd2NzParams p{};
    p.ndNum = 1;
    p.nValue = valid;
    p.dValue = D;
    p.srcDValue = D;
    p.dstNzC0Stride = Rows;
    p.dstNzNStride = 1;
    DataCopy(dst, src, p);
}

template<int Rows>
__aicore__ inline void fetch(LocalTensor<bfloat16_t> dst, GlobalTensor<bfloat16_t> src,
                            int valid, int event) {
    zero_tail<Rows>(dst, valid);
    copy_rows<Rows>(dst, src, valid);
    SetFlag<HardEvent::MTE2_MTE1>(event);
}

template<int N>
__aicore__ inline void prefetch(LocalTensor<bfloat16_t> dst, GlobalTensor<bfloat16_t> src,
                               int length, int tile, int base) {
    int slot = tile & 1;
    if (tile >= 2) WaitFlag<HardEvent::MTE1_MTE2>(base + slot);
    int left = length - tile * N;
    fetch<N>(dst[slot * N * D], src[tile * N * D], left < N ? left : N, base + slot);
}

template<int Rows, int Cols, bool Transpose = false>
__aicore__ inline void load(LocalTensor<bfloat16_t> dst, LocalTensor<bfloat16_t> src) {
    LoadData2DParamsV2 p{};
    p.mStep = Rows / 16;
    p.kStep = Cols / 16;
    p.srcStride = Rows / 16;
    p.dstStride = Transpose ? Cols / 16 : Rows / 16;
    p.ifTranspose = Transpose;
    LoadData(dst, src, p);
}

// The CANN arch35 FA path uses dual destination mode 1 to split FP32
// rows between the paired AIVs in one Fixpipe instruction.
template<int M, int Width>
__aicore__ inline void publish(LocalTensor<float> acc, int offset, int ready) {
    LocalTensor<float> ub(TPosition::VECCALC, offset * sizeof(float), M / 2 * Width);
    FixpipeParamsC310<CO2Layout::ROW_MAJOR> p{};
    p.nSize = Width;
    p.mSize = M;
    p.srcStride = M;
    p.dstStride = Width;
    p.dualDstCtl = 1;
    p.params.ndNum = 1;
    Fixpipe<float, float, toUb>(ub, acc, p);
    CrossCoreSetFlag<4, PIPE_FIX>(ready);
    CrossCoreSetFlag<4, PIPE_FIX>(16 + ready);
}

// Split the reduction for QK and the output columns for PV. In both
// products a half-panel fits in 32 KiB, leaving the other L0B bank free
// for MTE1 while Cube consumes this one. Q stays in L0A for all tiles.
template<int M, int N, bool PV, int Depth = 2, int Base = PV ? 2 : 0>
__aicore__ inline void product(LocalTensor<float> acc, LocalTensor<bfloat16_t> a,
                              LocalTensor<bfloat16_t> b, LocalTensor<bfloat16_t> b0,
                              int tile, int tiles) {
    const int slot = tile & 1;
    const int event = (PV ? 2 : 0) + slot;
    // L1 can run ahead of the two alternating L0C and FIX slots.
    const int ready = Base + tile % Depth;
    WaitFlag<HardEvent::MTE2_MTE1>(ready);
    if (tile >= 2) WaitFlag<HardEvent::FIX_M>(event);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        auto rhs = b0[i * N * (D / 2)];
        WaitFlag<HardEvent::M_MTE1>(i);
        load<N, D / 2, PV>(rhs, b[i * N * (D / 2)]);
        if (i == 1 && tile + Depth < tiles) SetFlag<HardEvent::MTE1_MTE2>(ready);
        SetFlag<HardEvent::MTE1_M>(i);
        WaitFlag<HardEvent::MTE1_M>(i);
        MmadParams p{};
        p.m = M;
        p.n = PV ? D / 2 : N;
        p.k = PV ? N : D / 2;
        p.cmatrixInitVal = PV || i == 0;
        Mmad(acc[PV ? i * M * (D / 2) : 0], a[PV ? 0 : i * M * (D / 2)], rhs, p);
        SetFlag<HardEvent::M_MTE1>(i);
    }
    SetFlag<HardEvent::M_FIX>(event);
    WaitFlag<HardEvent::M_FIX>(event);
    if constexpr (PV) {
        if (tile >= 2) {
            CrossCoreWaitFlag<4, PIPE_FIX>(6 + slot);
            CrossCoreWaitFlag<4, PIPE_FIX>(22 + slot);
        }
        publish<M, D>(acc, M * N + slot * M / 2 * D, 4 + slot);
    } else {
        publish<M, N>(acc, slot * M / 2 * N, slot);
    }
    if (tile + 2 < tiles) SetFlag<HardEvent::FIX_M>(event);
}
}  // namespace fa_cube

template<int M, int N>
__aicore__ inline void cube(GM_ADDR q, GM_ADDR k, GM_ADDR v, int length) {
    using namespace fa_cube;
    static_assert((M == 16 || M == 32) && N > 0 && N <= 128 && N % 16 == 0);
    const int row = GetBlockIdx() * M;
    const int tiles = (length + N - 1) / N;
    GlobalTensor<bfloat16_t> query, keys, values;
    query.SetGlobalBuffer((__gm__ bfloat16_t*)q + row * D);
    keys.SetGlobalBuffer((__gm__ bfloat16_t*)k);
    values.SetGlobalBuffer((__gm__ bfloat16_t*)v);

    // The paired vectors write the top and bottom halves of each NZ P
    // tile directly into the first two L1 slots.
    constexpr int pSize = 2 * M * N;
    constexpr int kvSize = 2 * N * D;
    LocalTensor<bfloat16_t> p1(TPosition::A1, 0, pSize);
    LocalTensor<bfloat16_t> q1(TPosition::A1, pSize * 2, M * D);
    LocalTensor<bfloat16_t> k1(TPosition::B1, (pSize + M * D) * 2, kvSize);
    LocalTensor<bfloat16_t> v1(TPosition::B1, (pSize + M * D + kvSize) * 2, kvSize);
    LocalTensor<bfloat16_t> q0(TPosition::A2, 0, M * D);
    LocalTensor<bfloat16_t> p0(TPosition::A2, M * D * 2, pSize);
    LocalTensor<bfloat16_t> b0(TPosition::B2, 0, N * D);
    LocalTensor<float> scores(TPosition::CO1, 0, 2 * M * N);
    LocalTensor<float> partial(TPosition::CO1, 2 * M * N * sizeof(float), 2 * M * D);

    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_MTE1>(1);
    fetch<M>(q1, query, 400 - row < M ? 400 - row : M, 4);
    prefetch<N>(k1, keys, length, 0, 0);
    if (tiles > 1) prefetch<N>(k1, keys, length, 1, 0);
    prefetch<N>(v1, values, length, 0, 2);
    WaitFlag<HardEvent::MTE2_MTE1>(4);
    load<M, D>(q0, q1);

    // QK0, QK1, PV0, QK2, PV1, ... . FIX publishes QK(t+2) only
    // after PV(t), so both vectors have consumed QK(t) and Cube has
    // read P(t) before either shared slot can be reused.
    for (int t = 0; t <= tiles; ++t) {
        if (t < tiles) {
            int slot = t & 1;
            product<M, N, false>(scores[slot * M * N], q0, k1[slot * N * D], b0, t, tiles);
            // Refill the released K slot while the AIVs prepare P.
            if (t + 2 < tiles) prefetch<N>(k1, keys, length, t + 2, 0);
        }
        if (t > 0) {
            int slot = (t - 1) & 1;
            CrossCoreWaitFlag<4, PIPE_MTE1>(2 + slot);
            CrossCoreWaitFlag<4, PIPE_MTE1>(18 + slot);
            auto prob = p0[slot * M * N];
            load<M, N>(prob, p1[slot * M * N]);
            product<M, N, true>(partial[slot * M * D], prob, v1[slot * N * D], b0, t - 1, tiles);
        }
        if (t + 1 < tiles) prefetch<N>(v1, values, length, t + 1, 2);
    }
    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1);
}
}  // namespace action_fa
