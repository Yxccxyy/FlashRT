// One Cube computes the same 128 output columns of Gate and Up for all
// actions. Keep the complete input in L1 and stream paired NZ weights.
#pragma once
#include "action_mm_950.h"

namespace action_gu {
namespace cube {
using namespace AscendC;
constexpr int n = 128, depth = 1024;
constexpr int inner = 128;
constexpr FixpipeConfig ubConfig = {CO2Layout::ROW_MAJOR, true};

template<int rows = 50>
__aicore__ inline void publish(LocalTensor<float> acc, int part) {
    constexpr int m = (rows + 15) / 16 * 16;
    // Two single-destination writes allow Fixpipe to round FP32 to BF16
    // before GeGLU. Split columns to keep both L0C offsets aligned.
    constexpr int halfCols = n / 2;
    constexpr int elements = rows * halfCols;
    LocalTensor<bfloat16_t> ub(TPosition::VECCALC, part * elements * sizeof(bfloat16_t), elements);
    FixpipeParamsC310<CO2Layout::ROW_MAJOR> p{};
    p.mSize = rows;
    p.nSize = halfCols;
    p.srcStride = m;
    p.dstStride = halfCols;
    p.params.ndNum = 1;
    p.quantPre = QuantMode_t::F322BF16;
    Fixpipe<bfloat16_t, float, ubConfig>(ub, acc, p);
    CrossCoreSetFlag<4, PIPE_FIX>(part);
    p.subBlockId = true;
    Fixpipe<bfloat16_t, float, ubConfig>(ub, acc[m * halfCols], p);
    CrossCoreSetFlag<4, PIPE_FIX>(16 + part);
}

constexpr int panel = 256;
constexpr int tasks = 2 * depth / panel;

template<bool Ordered>
__aicore__ inline void load_weight(LocalTensor<bfloat16_t> dst, GlobalTensor<bfloat16_t> w, int i) {
    const int id = Ordered ? i : (i % 2) * (depth / panel) + i / 2;
    DataCopy(dst, w[id * n * panel], n * panel);
}

template<int Slots, bool StreamA, bool Ordered, int Preload, int rows>
__aicore__ inline void issue(LocalTensor<bfloat16_t> a1, LocalTensor<bfloat16_t> b1,
                             GlobalTensor<bfloat16_t> x, GlobalTensor<bfloat16_t> w, int i) {
    constexpr int m = (rows + 15) / 16 * 16;
    const int slot = i % Slots;
    if (i >= Slots) WaitFlag<HardEvent::MTE1_MTE2>(slot);
    if (StreamA ? i % 2 == 0 : i == 0) {
        const int k = StreamA ? i / 2 * panel : 0;
        Nd2NzParams p{};
        p.ndNum = 1;
        p.nValue = rows;
        p.dValue = StreamA ? panel : depth;
        p.srcDValue = depth;
        p.dstNzC0Stride = m;
        p.dstNzNStride = 1;
        DataCopy(a1[k * m], x[k], p);
    }
    if (i >= Preload) load_weight<Ordered>(b1[slot * n * panel], w, i);
    SetFlag<HardEvent::MTE2_MTE1>(slot);
}

}  // namespace cube

// Negative Preload selects standalone GU, whose input is already available.
template<int Slots, bool StreamA, bool Ordered, int Preload = -1, int rows = 50>
__aicore__ inline void produce(GM_ADDR input, GM_ADDR packed) {
    using namespace cube;
    static_assert(rows == 10 || rows == 50);
    constexpr int m = (rows + 15) / 16 * 16;
    static_assert(Slots >= 2 && Slots <= 7);
    static_assert((m * depth + Slots * n * panel) * sizeof(bfloat16_t) <= 512 * 1024);
    GlobalTensor<bfloat16_t> x, w;
    x.SetGlobalBuffer((__gm__ bfloat16_t*)input);
    w.SetGlobalBuffer((__gm__ bfloat16_t*)packed + GetBlockIdx() * 2 * depth * n);
    // Each slot holds 64 KiB. A occupies 32 KiB for M=10 and 128 KiB for M=50.
    LocalTensor<bfloat16_t> a1(TPosition::A1, 0, m * depth);
    LocalTensor<bfloat16_t> b1(TPosition::B1, m * depth * sizeof(bfloat16_t), Slots * n * panel);
    LocalTensor<bfloat16_t> a2(TPosition::A2, 0, m * panel);
    LocalTensor<bfloat16_t> b2(TPosition::B2, 0, 2 * n * inner);
    LocalTensor<float> c(TPosition::CO1, 0, 2 * m * n);
    static_assert(Preload >= -1 && Preload <= Slots);
    if constexpr (Preload >= 0) {
        // B is independent of the residual. Queue its first panels before
        // waiting on MTE2 for both Vector lanes to publish the shared A.
#pragma unroll
        for (int i = 0; i < Preload; ++i)
            load_weight<Ordered>(b1[i * n * panel], w, i);
        CrossCoreWaitFlag<4, PIPE_MTE2>(2);
        CrossCoreWaitFlag<4, PIPE_MTE2>(18);
    }
#pragma unroll
    for (int i = 0; i < Slots - 1; ++i) issue<Slots, StreamA, Ordered, Preload, rows>(a1, b1, x, w, i);
#pragma unroll
    for (int i = 0; i < tasks; ++i) {
        const int future = i + Slots - 1;
        if (future < tasks) issue<Slots, StreamA, Ordered, Preload, rows>(a1, b1, x, w, future);
        const int slot = i % Slots;
        const int part = i % 2;
        const int k = i / 2 * panel;
        WaitFlag<HardEvent::MTE2_MTE1>(slot);
        auto acc = c[part * m * n];
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            auto a = a2[t * m * inner];
            auto b = b2[t * n * inner];
            if (i) WaitFlag<HardEvent::M_MTE1>(t);
            if (!part) action_mm::load<m, inner>(a, a1, k + t * inner);
            action_mm::load<n, inner>(b, b1[slot * n * panel], t * inner);
            SetFlag<HardEvent::MTE1_M>(t);
            WaitFlag<HardEvent::MTE1_M>(t);
            MmadParams mm{};
            mm.m = m;
            mm.n = n;
            mm.k = inner;
            mm.cmatrixInitVal = k == 0 && t == 0;
            Mmad(acc, a, b, mm);
            if (i + 1 < tasks) SetFlag<HardEvent::M_MTE1>(t);
        }
        if (i + Slots < tasks) SetFlag<HardEvent::MTE1_MTE2>(slot);
        if (k + panel == depth) {
            SetFlag<HardEvent::M_FIX>(part);
            WaitFlag<HardEvent::M_FIX>(part);
            publish<rows>(acc, part);
        }
    }
}

}  // namespace action_gu
