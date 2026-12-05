#pragma once
#include "encoder_projection_950.h"
#include "encoder_gu_vec_950.h"

namespace vision {
using namespace AscendC;
constexpr int rows = 512, width = 1152, attn = 1280, hidden = 4352;
enum Op { QKV, O, FC1, FC2, PROJECT };

// CANN 9.2.2 splits the 4352-wide FC2 dot product into three FP32
// accumulations. Preserve those boundaries even when one falls inside
// a 64-wide L0 load. Only the first accumulation includes the bias.
constexpr int splitK = 1456;

template<int M, int N, int inner>
__aicore__ inline void fc2_step(LocalTensor<float> acc, LocalTensor<bfloat16_t> a,
                                LocalTensor<bfloat16_t> b, LocalTensor<float> bt,
                                int k, GM_ADDR output, int row, int col) {
    static_assert(3 * M * N * sizeof(float) <= 256 * 1024);
    const int part = k / splitK;
    const int end = part == 2 ? hidden : (part + 1) * splitK;
    auto tile = acc[part * M * N];
    MmadParams mm{};
    mm.m = M;
    mm.n = N;
    mm.k = end - k < inner ? end - k : inner;
    mm.cmatrixInitVal = k != 0 && k == part * splitK;
    if (!k) Mmad(tile, a, b, bt, mm);
    else Mmad(tile, a, b, mm);
    if (k + inner >= end) {
        SetFlag<HardEvent::M_FIX>(1);
        WaitFlag<HardEvent::M_FIX>(1);
        GlobalTensor<float> partial;
        partial.SetGlobalBuffer((__gm__ float*)output + (part * rows + row) * width + col);
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> f{};
        f.mSize = M;
        f.nSize = N;
        f.srcStride = M;
        f.dstStride = width;
        f.params.ndNum = 1;
        f.quantPre = QuantMode_t::NoQuant;
        Fixpipe<float, float, encoder_projection::toGm>(partial, tile, f);
        if (k + inner > end) {
            mm.k = k + inner - end;
            mm.cmatrixInitVal = true;
            Mmad(acc[(part + 1) * M * N], a[(end-k)*M], b[(end-k)*N], mm);
        }
    }
}

// K panels use the same NZ packing and four-stage L1 pipeline as Gemma.
// The bias table seeds the first MMAD, matching npu_linear and NZ addmm.
template<Op op, int K, int W, int M, int N, int inner = 64, int panel = 128, int slots = 4>
__aicore__ inline void project(GM_ADDR input, GM_ADDR packed, GM_ADDR bias, GM_ADDR output) {
    constexpr int columns = W / N, tiles = rows / M * columns;
    constexpr int bytes = slots * (M + N) * panel * 2;
    static_assert(K % panel == 0 && panel % inner == 0 && K / panel >= slots);
    static_assert(rows % M == 0 && W % N == 0 && (op != QKV || attn % N == 0));
    static_assert(bytes + N * 4 <= 512 * 1024 && M * N * 4 <= 256 * 1024);
    static_assert(4 * (M > N ? M : N) * inner <= 64 * 1024);
    GlobalTensor<bfloat16_t> x, w, y;
    GlobalTensor<float> b;
    x.SetGlobalBuffer((__gm__ bfloat16_t*)input);
    w.SetGlobalBuffer((__gm__ bfloat16_t*)packed);
    y.SetGlobalBuffer((__gm__ bfloat16_t*)output);
    b.SetGlobalBuffer((__gm__ float*)bias);
    LocalTensor<bfloat16_t> a1(TPosition::A1, 0, slots * M * panel);
    LocalTensor<bfloat16_t> b1(TPosition::B1, slots * M * panel * 2, slots * N * panel);
    LocalTensor<float> bias1(TPosition::C1, bytes, N);
    LocalTensor<float> bt(TPosition::C2, 0, N);
    LocalTensor<bfloat16_t> a2(TPosition::A2, 0, 2 * M * inner);
    LocalTensor<bfloat16_t> b2(TPosition::B2, 0, 2 * N * inner);
    LocalTensor<float> acc(TPosition::CO1, 0, (op == FC2 ? 3 : 1) * M * N);
    for (int s = 0; s < slots; ++s) SetFlag<HardEvent::MTE1_MTE2>(s);
    for (int s = 0; s < 2; ++s) SetFlag<HardEvent::M_MTE1>(s);
    SetFlag<HardEvent::FIX_M>(0);
    int step = 0;
    for (int id = GetBlockIdx(); id < tiles; id += 32, ++step) {
        const int row = id / columns * M, col = id % columns * N;
        auto left = x[row * K];
        auto right = w[col * K];
        // The previous panel pipeline already consumed its first bias.
        if (step) WaitFlag<HardEvent::MTE1_MTE2>(5);
        DataCopy(bias1, b[col], N);
        SetFlag<HardEvent::MTE2_MTE1>(5);
#pragma unroll
        for (int i = 0; i < slots - 1; ++i)
            encoder_projection::fetch<M, N, panel, slots, K>(a1, b1, left, right, M, i);
        WaitFlag<HardEvent::MTE2_MTE1>(5);
        if (step) WaitFlag<HardEvent::M_MTE1>(5);
        DataCopy(bt, bias1, DataCopyParams{1, N / 8, 0, 0});
        SetFlag<HardEvent::MTE1_MTE2>(5);
        WaitFlag<HardEvent::FIX_M>(0);
        for (int i = 0; i < K / panel; ++i) {
            const int next = i + slots - 1;
            if (next < K / panel) encoder_projection::fetch<M, N, panel, slots, K>(a1, b1, left, right, M, next);
            const int s = i % slots;
            WaitFlag<HardEvent::MTE2_MTE1>(s);
#pragma unroll
            for (int j = 0; j < panel; j += inner) {
                const int t = (j / inner) & 1;
                auto al = a2[t * M * inner];
                auto bl = b2[t * N * inner];
                WaitFlag<HardEvent::M_MTE1>(t);
                action_mm::load<M, inner>(al, a1[s*M*panel], j);
                action_mm::load<N, inner>(bl, b1[s*N*panel], j);
                SetFlag<HardEvent::MTE1_M>(t);
                WaitFlag<HardEvent::MTE1_M>(t);
                MmadParams mm{};
                mm.m = M;
                mm.n = N;
                mm.k = inner;
                mm.cmatrixInitVal = false;
                if constexpr (op == FC2) {
                    fc2_step<M, N, inner>(acc, al, bl, bt, i*panel+j, output, row, col);
                    if (!i && !j) SetFlag<HardEvent::M_MTE1>(5);
                } else if (!i && !j) {
                    Mmad(acc, al, bl, bt, mm);
                    SetFlag<HardEvent::M_MTE1>(5);
                } else {
                    Mmad(acc, al, bl, mm);
                }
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
        if constexpr (op == FC1) {
            constexpr int elems = M / 2 * N;
            const int slot = step & 1;
            if (step >= 2) {
                CrossCoreWaitFlag<4, PIPE_FIX>(4 + slot);
                CrossCoreWaitFlag<4, PIPE_FIX>(20 + slot);
            }
            LocalTensor<bfloat16_t> ub(TPosition::VECCALC, slot * elems * 2, elems);
            f.mSize = M / 2;
            f.dstStride = N;
            Fixpipe<bfloat16_t, float, encoder_projection::toUb>(ub, acc, f);
            CrossCoreSetFlag<4, PIPE_FIX>(slot);
            f.subBlockId = true;
            Fixpipe<bfloat16_t, float, encoder_projection::toUb>(ub, acc[M / 2 * 16], f);
            CrossCoreSetFlag<4, PIPE_FIX>(16 + slot);
        } else if constexpr (op != FC2) {
            f.mSize = M;
            f.dstStride = op == QKV ? attn : W;
            const int offset = op == QKV ? (col / attn * rows + row) * attn + col % attn : row * W + col;
            Fixpipe<bfloat16_t, float, encoder_projection::toGm>(y[offset], acc, f);
        }
        SetFlag<HardEvent::FIX_M>(0);
    }
    if constexpr (op == FC1) {
        for (int slot = 0; slot < 2 && slot < step; ++slot) {
            CrossCoreWaitFlag<4, PIPE_FIX>(4 + slot);
            CrossCoreWaitFlag<4, PIPE_FIX>(20 + slot);
        }
    }
    if (step) {
        WaitFlag<HardEvent::MTE1_MTE2>(5);
        WaitFlag<HardEvent::M_MTE1>(5);
    }
    WaitFlag<HardEvent::FIX_M>(0);
    for (int s = 0; s < slots; ++s) WaitFlag<HardEvent::MTE1_MTE2>(s);
    for (int s = 0; s < 2; ++s) WaitFlag<HardEvent::M_MTE1>(s);
}

template<int M, int N>
__aicore__ inline void gelu(GM_ADDR output) {
    constexpr int columns = hidden / N, elems = M / 2 * N;
    static_assert(elems % 64 == 0);
    GlobalTensor<bfloat16_t> y;
    y.SetGlobalBuffer((__gm__ bfloat16_t*)output);
    int slot = 0;
    for (int id = GetBlockIdx() / 2; id < rows / M * columns; id += 32, slot ^= 1) {
        const int row = id / columns * M + GetSubBlockIdx() * (M / 2);
        LocalTensor<bfloat16_t> ub(TPosition::VECCALC, slot * elems * 2, elems);
        CrossCoreWaitFlag<4, PIPE_V>(slot);
        auto ptr = (__ubuf__ bfloat16_t*)ub.GetPhyAddr();
        encoder_gu::vec::transform<true, false>(ptr, ptr, elems / 64);
        SetFlag<HardEvent::V_MTE3>(slot);
        WaitFlag<HardEvent::V_MTE3>(slot);
        DataCopy(y[row * hidden + id % columns * N], ub,
                 DataCopyParams{M / 2, N / 16, 0, (hidden - N) / 16});
        CrossCoreSetFlag<4, PIPE_MTE3>(4 + slot);
    }
}
}  // namespace vision
