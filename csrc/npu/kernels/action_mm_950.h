// Shared L1 to L0 panel load for the 950DT action expert.
#pragma once
#include "kernel_operator.h"

namespace action_mm {
using namespace AscendC;

template<int Rows, int K>
__aicore__ inline void load(LocalTensor<bfloat16_t> dst, LocalTensor<bfloat16_t> src, int offset) {
    LoadData2DParamsV2 p{};
    p.kStartPosition = offset / 16;
    p.mStep = Rows / 16;
    p.kStep = K / 16;
    p.srcStride = Rows / 16;
    p.dstStride = Rows / 16;
    LoadData(dst, src, p);
}

// QKV and O share a full L1 tile and two L0 slots. The caller selects
// Fixpipe's destination after the final FP32 accumulation.
template<int rows, int depth, int N, int Panel, int inner>
__aicore__ inline void project(GM_ADDR input, GM_ADDR packed, LocalTensor<float> acc) {
    static_assert(rows == 10 || rows == 50);
    constexpr int m = (rows + 15) / 16 * 16;
    static_assert(depth % Panel == 0 && Panel % inner == 0 && depth / Panel <= 8);
    static_assert((m + N) * depth * sizeof(bfloat16_t) <= 512 * 1024);
    static_assert(2 * (N > m ? N : m) * inner * sizeof(bfloat16_t) <= 64 * 1024);
    GlobalTensor<bfloat16_t> x, w;
    x.SetGlobalBuffer((__gm__ bfloat16_t*)input);
    w.SetGlobalBuffer((__gm__ bfloat16_t*)packed + GetBlockIdx() * N * depth);
    // One complete output tile fits in L1. Queue independent panel loads
    // and let MTE1 start on the first panel before the last one arrives.
    LocalTensor<bfloat16_t> a1(TPosition::A1, 0, m * depth);
    LocalTensor<bfloat16_t> b1(TPosition::B1, m * depth * sizeof(bfloat16_t), N * depth);
    LocalTensor<bfloat16_t> a2(TPosition::A2, 0, 2 * m * inner);
    LocalTensor<bfloat16_t> b2(TPosition::B2, 0, 2 * N * inner);
    Nd2NzParams p{};
    p.ndNum = 1;
    p.nValue = rows;
    p.dValue = Panel;
    p.srcDValue = depth;
    p.dstNzC0Stride = m;
    p.dstNzNStride = 1;
#pragma unroll
    for (int k = 0; k < depth; k += Panel) {
        DataCopy(a1[k * m], x[k], p);
        DataCopy(b1[k * N], w[k * N], Panel * N);
        SetFlag<HardEvent::MTE2_MTE1>(k / Panel);
    }
#pragma unroll
    for (int k = 0; k < depth; k += inner) {
        const int slot = (k / inner) & 1;
        if (k % Panel == 0) WaitFlag<HardEvent::MTE2_MTE1>(k / Panel);
        if (k >= 2 * inner) WaitFlag<HardEvent::M_MTE1>(slot);
        auto a = a2[slot * m * inner];
        auto b = b2[slot * N * inner];
        action_mm::load<m, inner>(a, a1, k);
        action_mm::load<N, inner>(b, b1, k);
        SetFlag<HardEvent::MTE1_M>(slot);
        WaitFlag<HardEvent::MTE1_M>(slot);
        MmadParams mm{};
        mm.m = m;
        mm.n = N;
        mm.k = inner;
        mm.cmatrixInitVal = k == 0;
        Mmad(acc, a, b, mm);
        if (k + 2 * inner < depth) SetFlag<HardEvent::M_MTE1>(slot);
    }
    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);
}
}  // namespace action_mm
