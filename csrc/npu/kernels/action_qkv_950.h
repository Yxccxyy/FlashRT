#pragma once
#include "action_mm_950.h"
#include "action_qkv_vec_950.h"

namespace action_qkv {
namespace cube {
using namespace AscendC;
constexpr int rows = 50, m = 64, depth = 1024, inner = 128;
constexpr FixpipeConfig rowMajorUb = {CO2Layout::ROW_MAJOR, true};

template<int N>
__aicore__ inline void publish(LocalTensor<float> acc) {
    // Split on a 512-byte L0C boundary. Round to BF16 before FP32 RoPE.
    constexpr int first = 24;
    LocalTensor<bfloat16_t> ub(TPosition::VECCALC, 0, (rows - first) * N);
    FixpipeParamsC310<CO2Layout::ROW_MAJOR> p{};
    p.mSize = first;
    p.nSize = N;
    p.srcStride = m;
    p.dstStride = N;
    p.params.ndNum = 1;
    p.quantPre = QuantMode_t::F322BF16;
    Fixpipe<bfloat16_t, float, rowMajorUb>(ub, acc, p);
    CrossCoreSetFlag<4, PIPE_FIX>(0);
    p.mSize = rows - first;
    p.subBlockId = true;
    Fixpipe<bfloat16_t, float, rowMajorUb>(ub, acc[first * 16], p);
    CrossCoreSetFlag<4, PIPE_FIX>(16);
}

template<int N, int Panel>
__aicore__ inline void project(GM_ADDR input, GM_ADDR packed) {
    static_assert(Panel == 128 || Panel == 256 || Panel == 512);
    GlobalTensor<bfloat16_t> x, w;
    x.SetGlobalBuffer((__gm__ bfloat16_t*)input);
    w.SetGlobalBuffer((__gm__ bfloat16_t*)packed + GetBlockIdx() * N * depth);
    // One complete output tile fits in L1. Queue independent panel loads
    // and let MTE1 start on the first panel before the last one arrives.
    LocalTensor<bfloat16_t> a1(TPosition::A1, 0, m * depth);
    LocalTensor<bfloat16_t> b1(TPosition::B1, m * depth * sizeof(bfloat16_t), N * depth);
    LocalTensor<bfloat16_t> a2(TPosition::A2, 0, 2 * m * inner);
    LocalTensor<bfloat16_t> b2(TPosition::B2, 0, 2 * N * inner);
    LocalTensor<float> acc(TPosition::CO1, 0, m * N);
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
    publish<N>(acc);
}
}  // namespace cube

template<int Half, int Panel>
__global__ __aicore__ void action_qkv_950(GM_ADDR x, GM_ADDR w, GM_ADDR cosine, GM_ADDR sine,
                                         GM_ADDR q, GM_ADDR keys, GM_ADDR values, int prefix) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIC {
        cube::project<2 * Half, Panel>(x, w);
    }
    if ASCEND_IS_AIV {
        consume<Half>(cosine, sine, q, keys, values, prefix);
    }
}
}  // namespace action_qkv
