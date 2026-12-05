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
    LocalTensor<float> acc(TPosition::CO1, 0, m * N);
    action_mm::project50<depth, N, Panel, inner>(input, packed, acc);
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
