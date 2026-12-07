// Two independent views, 16 heads each. One Cube and its two vectors
// keep a complete head on chip across both 128-query blocks.
#include "action_fa_cube_950.h"
#include "vision_fa_vec_950.h"

namespace vision_fa {
using namespace AscendC;
using action_fa::fa_cube::load;
constexpr int H = 16, S = 256, D = 80, W = H * D;
constexpr int T = 128, Q = T * D, P = T * T;
__aicore__ inline int offset(int head) { return (head / H) * S * W + (head % H) * D; }

__aicore__ inline void fetch(LocalTensor<bfloat16_t> dst, GM_ADDR src, int tile, int event) {
    GlobalTensor<bfloat16_t> gm;
    gm.SetGlobalBuffer((__gm__ bfloat16_t*)src + offset(GetBlockIdx()) + tile * T * W);
    Nd2NzParams p{};
    p.ndNum = 1;
    p.nValue = T;
    p.dValue = D;
    p.srcDValue = W;
    p.dstNzC0Stride = T;
    p.dstNzNStride = 1;
    DataCopy(dst, gm, p);
    SetFlag<HardEvent::MTE2_MTE1>(event);
}

template<bool PV>
__aicore__ inline void product(LocalTensor<bfloat16_t> lhs, LocalTensor<bfloat16_t> rhs,
                               int step, int tile) {
    const int slot = step & 1;
    LocalTensor<bfloat16_t> a(TPosition::A2, slot * P * 2, P);
    LocalTensor<bfloat16_t> b(TPosition::B2, slot * P * 2, P);
    LocalTensor<float> c(TPosition::CO1, slot * P * 4, P);
    if (step >= 2) WaitFlag<HardEvent::M_MTE1>(slot);
    if constexpr (PV) {
        CrossCoreWaitFlag<4, PIPE_MTE1>(2 + tile);
        CrossCoreWaitFlag<4, PIPE_MTE1>(18 + tile);
        load<T, T, true>(a, lhs);
        load<T, D, true>(b, rhs);
    } else {
        load<T, D>(a, lhs);
        load<T, D>(b, rhs);
    }
    SetFlag<HardEvent::MTE1_M>(slot);
    WaitFlag<HardEvent::MTE1_M>(slot);
    if (step >= 2) WaitFlag<HardEvent::FIX_M>(slot);
    MmadParams m{};
    m.m = T;
    m.n = PV ? D : T;
    m.k = PV ? T : D;
    m.cmatrixInitVal = true;
    Mmad(c, a, b, m);
    SetFlag<HardEvent::M_MTE1>(slot);
    SetFlag<HardEvent::M_FIX>(slot);
    WaitFlag<HardEvent::M_FIX>(slot);
    if constexpr (PV) {
        // Keep both partial products until the vectors finish normalizing
        // the first query block. The second block reuses their UB slots.
        if (step >= 6) {
            CrossCoreWaitFlag<4, PIPE_FIX>(6 + tile);
            CrossCoreWaitFlag<4, PIPE_FIX>(22 + tile);
        }
        action_fa::fa_cube::publish<T, D>(c, P + tile * Q / 2, 4 + tile);
    } else {
        // K Q^T scores are split by columns. Each vector receives 64
        // independent queries and all keys, with the queries contiguous.
        LocalTensor<float> ub(TPosition::VECCALC, tile * P * 2, P / 2);
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> f{};
        f.nSize = f.mSize = f.srcStride = T;
        f.dstStride = T / 2;
        f.dualDstCtl = 2;
        f.params.ndNum = 1;
        Fixpipe<float, float, action_fa::fa_cube::toUb>(ub, c, f);
        CrossCoreSetFlag<4, PIPE_FIX>(tile);
        CrossCoreSetFlag<4, PIPE_FIX>(16 + tile);
    }
    if (step < 6) SetFlag<HardEvent::FIX_M>(slot);
}

__aicore__ inline void cube(GM_ADDR q, GM_ADDR k, GM_ADDR v) {
    LocalTensor<bfloat16_t> p1(TPosition::A1, 0, 2 * P);
    LocalTensor<bfloat16_t> k1(TPosition::A1, 4 * P, 2 * Q);
    LocalTensor<bfloat16_t> q1(TPosition::B1, 4 * P + 4 * Q, 2 * Q);
    LocalTensor<bfloat16_t> v1(TPosition::B1, 4 * P + 8 * Q, 2 * Q);
    fetch(k1, k, 0, 0);
    fetch(q1, q, 0, 1);
    fetch(k1[Q], k, 1, 2);
    fetch(v1, v, 0, 3);
    fetch(q1[Q], q, 1, 4);
    fetch(v1[Q], v, 1, 5);
    // Alternate KQ and PV so the vectors can form the next probability
    // tile while Cube consumes the previous one. KQ for the next query
    // block may reuse a UB slot only after PV read that slot's probabilities.
    WaitFlag<HardEvent::MTE2_MTE1>(0);
    WaitFlag<HardEvent::MTE2_MTE1>(1);
    product<false>(k1, q1, 0, 0);
    WaitFlag<HardEvent::MTE2_MTE1>(2);
    product<false>(k1[Q], q1, 1, 1);
    WaitFlag<HardEvent::MTE2_MTE1>(3);
    product<true>(p1, v1, 2, 0);
    WaitFlag<HardEvent::MTE2_MTE1>(4);
    product<false>(k1, q1[Q], 3, 0);
    WaitFlag<HardEvent::MTE2_MTE1>(5);
    product<true>(p1[P], v1[Q], 4, 1);
    product<false>(k1[Q], q1[Q], 5, 1);
    product<true>(p1, v1, 6, 0);
    product<true>(p1[P], v1[Q], 7, 1);
    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1);
}

__aicore__ inline void vector(GM_ADDR out) {
    LocalTensor<float> scores(TPosition::VECCALC, 0, P);
    // finish reads 80 columns in two 64-lane loads and only stores the
    // live lanes. Reserve the trailing load space before the softmax state.
    constexpr int stateOffset = P + Q + 64;
    LocalTensor<float> pv(TPosition::VECCALC, 4 * P, Q + 64);
    LocalTensor<float> state(TPosition::VECCALC, 4 * stateOffset, 192);
    LocalTensor<bfloat16_t> prob(TPosition::VECCALC, 4 * (stateOffset + 192), P);
    LocalTensor<bfloat16_t> result(TPosition::VECCALC, 4 * (stateOffset + 192) + 2 * P, Q);
    LocalTensor<bfloat16_t> l1(TPosition::A1, 0, 2 * P);
    GlobalTensor<bfloat16_t> dst;
    dst.SetGlobalBuffer((__gm__ bfloat16_t*)out + offset(GetBlockIdx() / 2) + GetSubBlockIdx() * (T / 2) * W);
    for (int block = 0; block < 2; ++block) {
        for (int tile = 0; tile < 2; ++tile) {
            CrossCoreWaitFlag<4, PIPE_V>(tile);
            auto p = prob[tile * P / 2];
            auto s = (__ubuf__ float*)scores.GetPhyAddr() + tile * P / 2;
            auto st = (__ubuf__ float*)state.GetPhyAddr();
            auto b = (__ubuf__ bfloat16_t*)p.GetPhyAddr();
            PipeBarrier<PIPE_V>();
            if (tile == 0) dn_fa::softmax<64, 72, true>(s, st, st, b);
            else dn_fa::softmax<64, 72, false>(s, st, st, b);
            SetFlag<HardEvent::V_MTE3>(tile);
            WaitFlag<HardEvent::V_MTE3>(tile);
            DataCopy(l1[tile * P + GetSubBlockIdx() * P / 2], p, P / 2);
            CrossCoreSetFlag<4, PIPE_MTE3>(2 + tile);
        }
        CrossCoreWaitFlag<4, PIPE_V>(4);
        CrossCoreWaitFlag<4, PIPE_V>(5);
        PipeBarrier<PIPE_V>();
        finish((__ubuf__ float*)pv.GetPhyAddr(), (__ubuf__ float*)state.GetPhyAddr(),
               (__ubuf__ bfloat16_t*)result.GetPhyAddr() + block * Q / 2);
        if (block == 0) {
            CrossCoreSetFlag<4, PIPE_V>(6);
            CrossCoreSetFlag<4, PIPE_V>(7);
        }
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(dst[block * T * W], result[block * Q / 2], DataCopyParams{T / 2, D / 16, 0, (W - D) / 16});
    }
}

__global__ __aicore__ void vision_fa_950(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR out) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIC { cube(q, k, v); }
    if ASCEND_IS_AIV { vector(out); }
}
}  // namespace vision_fa

extern "C" int flashrt_npu_vision_fa(void* stream, uint8_t* q, uint8_t* k, uint8_t* v, uint8_t* out) {
    if (!q || !k || !v || !out) return 1;
    vision_fa::vision_fa_950<<<32, nullptr, stream>>>(q, k, v, out);
    return 0;
}
