// Pi0.5 action expert Down. Each Cube owns one (output columns, K slice).
#pragma once
#include "kernel_operator.h"

namespace action_down {
namespace cube {
using namespace AscendC;
constexpr int paddedM = 64;
constexpr int width = 1024;
constexpr int panelK = 256;
constexpr FixpipeConfig rowMajorGm = {CO2Layout::ROW_MAJOR, false};

template<int N>
__aicore__ inline void fetch(LocalTensor<bfloat16_t> a1, LocalTensor<bfloat16_t> b1,
                             GlobalTensor<bfloat16_t> x, GlobalTensor<bfloat16_t> w,
                             int rows, int depth, int i) {
    const int slot = i & 1;
    if (i >= 2) WaitFlag<HardEvent::MTE1_MTE2>(slot);
    Nd2NzParams p{};
    p.ndNum = 1;
    p.nValue = rows;
    p.dValue = panelK;
    p.srcDValue = depth;
    p.dstNzC0Stride = paddedM;
    p.dstNzNStride = 1;
    DataCopy(a1[slot * paddedM * panelK], x[i * panelK], p);
    DataCopy(b1[slot * N * panelK], w[i * N * panelK], N * panelK);
    SetFlag<HardEvent::MTE2_MTE1>(slot);
}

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
}  // namespace cube

template<int S>
__aicore__ inline void project(GM_ADDR input, GM_ADDR packed, GM_ADDR dest, int rows, int depth) {
    using namespace cube;
    static_assert(S == 1 || S == 2 || S == 4 || S == 8);
    constexpr int n = 32 * S;
    constexpr int k0 = S == 8 ? 64 : 128;
    const int col = GetBlockIdx() / S;
    const int split = GetBlockIdx() % S;
    const int start = split * (depth / S);
    const int panels = depth / (S * panelK);
    GlobalTensor<bfloat16_t> x, w;
    x.SetGlobalBuffer((__gm__ bfloat16_t*)input + start);
    w.SetGlobalBuffer((__gm__ bfloat16_t*)packed + (col * depth + start) * n);
    LocalTensor<bfloat16_t> a1(TPosition::A1, 0, 2 * paddedM * panelK);
    LocalTensor<bfloat16_t> b1(TPosition::B1, 2 * paddedM * panelK * sizeof(bfloat16_t), 2 * n * panelK);
    LocalTensor<bfloat16_t> a2(TPosition::A2, 0, 2 * paddedM * k0);
    LocalTensor<bfloat16_t> b2(TPosition::B2, 0, 2 * n * k0);
    LocalTensor<float> acc(TPosition::CO1, 0, paddedM * n);

    // Even the shortest slice (512) has two panels. Overlap the next
    // GM read with the current panel's L0 loads and matrix products.
    fetch<n>(a1, b1, x, w, rows, depth, 0);
    for (int i = 0; i < panels; ++i) {
        if (i + 1 < panels) fetch<n>(a1, b1, x, w, rows, depth, i + 1);
        const int slot = i & 1;
        WaitFlag<HardEvent::MTE2_MTE1>(slot);
#pragma unroll
        for (int j = 0; j < panelK; j += k0) {
            const int t = (j / k0) & 1;
            auto a = a2[t * paddedM * k0];
            auto b = b2[t * n * k0];
            if (i || j >= 2 * k0) WaitFlag<HardEvent::M_MTE1>(t);
            load<paddedM, k0>(a, a1[slot * paddedM * panelK], j);
            load<n, k0>(b, b1[slot * n * panelK], j);
            SetFlag<HardEvent::MTE1_M>(t);
            WaitFlag<HardEvent::MTE1_M>(t);
            MmadParams mm{};
            mm.m = paddedM;
            mm.n = n;
            mm.k = k0;
            mm.cmatrixInitVal = i == 0 && j == 0;
            Mmad(acc, a, b, mm);
            if (i + 1 < panels || j + 2 * k0 < panelK) SetFlag<HardEvent::M_MTE1>(t);
        }
        if (i + 2 < panels) SetFlag<HardEvent::MTE1_MTE2>(slot);
    }
    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);
    FixpipeParamsC310<CO2Layout::ROW_MAJOR> p{};
    p.mSize = rows;
    p.nSize = n;
    p.srcStride = paddedM;
    p.dstStride = width;
    p.params.ndNum = 1;
    if constexpr (S == 1) {
        GlobalTensor<bfloat16_t> out;
        out.SetGlobalBuffer((__gm__ bfloat16_t*)dest + col * n);
        p.quantPre = QuantMode_t::F322BF16;
        Fixpipe<bfloat16_t, float, rowMajorGm>(out, acc, p);
    } else {
        GlobalTensor<float> out;
        out.SetGlobalBuffer((__gm__ float*)dest + split * rows * width + col * n);
        Fixpipe<float, float, rowMajorGm>(out, acc, p);
        CrossCoreSetFlag<4, PIPE_FIX>(0);
        CrossCoreSetFlag<4, PIPE_FIX>(16);
    }
}
}  // namespace action_down
