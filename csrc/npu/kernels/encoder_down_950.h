#pragma once
#include "action_mm_950.h"
#include "encoder_down_vec_950.h"

namespace encoder_down {
namespace cube {
using namespace AscendC;
constexpr int depth = 16384, width = 2048;
constexpr FixpipeConfig toUb = {CO2Layout::ROW_MAJOR, true};
constexpr FixpipeConfig toGm = {CO2Layout::ROW_MAJOR, false};

template<int M, int N, int panel, int Slots>
__aicore__ inline void fetch(LocalTensor<bfloat16_t> a, LocalTensor<bfloat16_t> b,
                              GlobalTensor<bfloat16_t> x, GlobalTensor<bfloat16_t> w,
                              int valid, int i) {
    const int s = i % Slots;
    WaitFlag<HardEvent::MTE1_MTE2>(s);
    Nd2NzParams p{};
    p.ndNum = 1;
    p.nValue = valid;
    p.dValue = panel;
    p.srcDValue = depth;
    p.dstNzC0Stride = M;
    p.dstNzNStride = 1;
    DataCopy(a[s * M * panel], x[i * panel], p);
    DataCopy(b[s * N * panel], w[i * N * panel], N * panel);
    SetFlag<HardEvent::MTE2_MTE1>(s);
}

__aicore__ inline void wait_readers() {
    CrossCoreWaitFlag<4, PIPE_FIX>(4);
    CrossCoreWaitFlag<4, PIPE_FIX>(20);
}

template<int M, int N, int Inner, bool Fused, int panel = 256, int Slots = 2>
__aicore__ inline void project(GM_ADDR input, GM_ADDR packed, GM_ADDR output, int rows) {
    static_assert(M % 16 == 0 && width % N == 0 && panel % Inner == 0);
    static_assert(Slots >= 2 && Slots <= 4);
    static_assert(Slots * (M + N) * panel * 2 <= 512 * 1024);
    static_assert(2 * (M > N ? M : N) * Inner * 2 <= 64 * 1024);
    static_assert(M * N * 4 <= 256 * 1024);
    constexpr int columns = width / N;
    GlobalTensor<bfloat16_t> x, w, out;
    x.SetGlobalBuffer((__gm__ bfloat16_t*)input);
    w.SetGlobalBuffer((__gm__ bfloat16_t*)packed);
    if constexpr (!Fused) out.SetGlobalBuffer((__gm__ bfloat16_t*)output);
    LocalTensor<bfloat16_t> a1(TPosition::A1, 0, Slots * M * panel);
    LocalTensor<bfloat16_t> b1(TPosition::B1, Slots * M * panel * sizeof(bfloat16_t), Slots * N * panel);
    LocalTensor<bfloat16_t> a2(TPosition::A2, 0, 2 * M * Inner);
    LocalTensor<bfloat16_t> b2(TPosition::B2, 0, 2 * N * Inner);
    LocalTensor<float> acc(TPosition::CO1, 0, M * N);
    for (int s = 0; s < Slots; ++s) SetFlag<HardEvent::MTE1_MTE2>(s);
    for (int s = 0; s < 2; ++s) {
        SetFlag<HardEvent::M_MTE1>(s);
    }
    SetFlag<HardEvent::FIX_M>(0);
    const int tiles = ((rows + M - 1) / M) * columns;
    int step = 0;
    for (int id = GetBlockIdx(); id < tiles; id += 32, ++step) {
        const int row = id / columns * M, col = id % columns * N;
        const int valid = rows - row < M ? rows - row : M;
        auto a = x[row * depth];
        auto b = w[col * depth];
#pragma unroll
        for (int i = 0; i < Slots - 1; ++i)
            fetch<M, N, panel, Slots>(a1, b1, a, b, valid, i);
        WaitFlag<HardEvent::FIX_M>(0);
        for (int i = 0; i < depth / panel; ++i) {
            const int next = i + Slots - 1;
            if (next < depth / panel) fetch<M, N, panel, Slots>(a1, b1, a, b, valid, next);
            const int s = i % Slots;
            WaitFlag<HardEvent::MTE2_MTE1>(s);
#pragma unroll
            for (int j = 0; j < panel; j += Inner) {
                const int t = (j / Inner) & 1;
                auto al = a2[t * M * Inner];
                auto bl = b2[t * N * Inner];
                WaitFlag<HardEvent::M_MTE1>(t);
                action_mm::load<M, Inner>(al, a1[s * M * panel], j);
                action_mm::load<N, Inner>(bl, b1[s * N * panel], j);
                SetFlag<HardEvent::MTE1_M>(t);
                WaitFlag<HardEvent::MTE1_M>(t);
                MmadParams mm{};
                mm.m = M;
                mm.n = N;
                mm.k = Inner;
                mm.cmatrixInitVal = i == 0 && j == 0;
                Mmad(acc, al, bl, mm);
                SetFlag<HardEvent::M_MTE1>(t);
            }
            SetFlag<HardEvent::MTE1_MTE2>(s);
        }
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> f{};
        f.nSize = N;
        f.srcStride = M;
        f.params.ndNum = 1;
        f.quantPre = QuantMode_t::F322BF16;
        if constexpr (Fused) {
            // Match the separate BF16 projection's rounding before residual addition.
            if (step) wait_readers();
            LocalTensor<bfloat16_t> ub(TPosition::VECCALC, 0, M / 2 * N);
            f.mSize = M / 2;
            f.dstStride = N;
            Fixpipe<bfloat16_t, float, toUb>(ub, acc, f);
            CrossCoreSetFlag<4, PIPE_FIX>(0);
            f.subBlockId = true;
            Fixpipe<bfloat16_t, float, toUb>(ub, acc[M / 2 * 16], f);
            CrossCoreSetFlag<4, PIPE_FIX>(16);
        } else {
            f.mSize = valid;
            f.dstStride = width;
            Fixpipe<bfloat16_t, float, toGm>(out[row * width + col], acc, f);
        }
        SetFlag<HardEvent::FIX_M>(0);
    }
    if constexpr (Fused) {
        if (step) wait_readers();
    }
    WaitFlag<HardEvent::FIX_M>(0);
    for (int s = 0; s < Slots; ++s) WaitFlag<HardEvent::MTE1_MTE2>(s);
    for (int s = 0; s < 2; ++s) {
        WaitFlag<HardEvent::M_MTE1>(s);
    }
}
}  // namespace cube

template<int M, int N, int Inner, int Panel = 256, int Slots = 2>
__global__ __aicore__ void encoder_down_950(GM_ADDR x, GM_ADDR w, GM_ADDR residual,
                                          GM_ADDR out, int rows) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIC {
        cube::project<M, N, Inner, true, Panel, Slots>(x, w, out, rows);
    }
    if ASCEND_IS_AIV {
        consume<M, N>(residual, out, rows);
    }
}
}  // namespace encoder_down
