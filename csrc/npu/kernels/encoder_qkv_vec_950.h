#pragma once

#include "kernel_operator.h"

namespace encoder_qkv {
using namespace AscendC;

namespace vec {
namespace R = AscendC::Reg;
constexpr R::CastTrait widen = {R::RegLayout::ZERO, R::SatMode::UNKNOWN,
    R::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr R::CastTrait narrow = {R::RegLayout::ZERO, R::SatMode::NO_SAT,
    R::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

// Match decoder_rope_950's FP32 multiply/add order and BF16 rounding. One
// SPLIT_M destination owns full heads, so both halves can be rotated in place.
__aicore__ inline void rotate(__ubuf__ bfloat16_t* x, __ubuf__ float* cosine,
                              __ubuf__ float* sine, uint16_t count) {
    using namespace AscendC::Reg;
    __VEC_SCOPE__ {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> c0, c1, s0, s1, x0, x1, a, b;
        RegTensor<bfloat16_t> packed;
        for (uint16_t row = 0; row < count; ++row) {
            for (uint16_t lane = 0; lane < 2; ++lane) {
                uint32_t i = row * 256 + lane * 64;
                LoadAlign(c0, cosine + i);
                LoadAlign(c1, cosine + i + 128);
                LoadAlign(s0, sine + i);
                LoadAlign(s1, sine + i + 128);
                LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(packed, x + i);
                Cast<float, bfloat16_t, widen>(x0, packed, all);
                LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(packed, x + i + 128);
                Cast<float, bfloat16_t, widen>(x1, packed, all);
                Mul(a, x0, c0, all);
                Mul(b, x1, s0, all);
                Sub(a, a, b, all);
                Cast<bfloat16_t, float, narrow>(packed, a, all);
                StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(x + i, packed, all);
                Mul(a, x1, c1, all);
                Mul(b, x0, s1, all);
                Add(a, a, b, all);
                Cast<bfloat16_t, float, narrow>(packed, a, all);
                StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(x + i + 128, packed, all);
            }
        }
    }
}
}  // namespace vec

template<int M>
__aicore__ inline void run_vec(GM_ADDR cosine, GM_ADDR sine, GM_ADDR query,
                               GM_ADDR keys, GM_ADDR values, int rows, int blocks) {
    static_assert(M % 16 == 0 && M > 0 && M <= 128);
    constexpr int halfRows = M / 2;
    constexpr int elems = halfRows * 256;
    constexpr int slotBytes = elems * sizeof(bfloat16_t);

    // Match the Cube Fixpipe destination offsets exactly. Both BF16 slots
    // and a shared pair of FP32 tables occupy at most 192 KiB per AIV.
    LocalTensor<float> c(TPosition::VECCALC, 2 * slotBytes, elems);
    LocalTensor<float> s(TPosition::VECCALC, 2 * slotBytes + elems * sizeof(float), elems);
    GlobalTensor<float> cosGm, sinGm;
    GlobalTensor<bfloat16_t> q, k, v;
    cosGm.SetGlobalBuffer((__gm__ float*)cosine);
    sinGm.SetGlobalBuffer((__gm__ float*)sine);
    q.SetGlobalBuffer((__gm__ bfloat16_t*)query);
    k.SetGlobalBuffer((__gm__ bfloat16_t*)keys);
    v.SetGlobalBuffer((__gm__ bfloat16_t*)values);

    const int tiles = ((rows + M - 1) / M) * 10;
    const int subRow = GetSubBlockIdx() * halfRows;
    SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
    int slot = 0;
    for (int id = GetBlockIdx() / 2; id < tiles; id += blocks, slot ^= 1) {
        const int head = id % 10;
        const int row = id / 10 * M + subRow;
        const int count = rows - row < halfRows ? rows - row : halfRows;
        LocalTensor<bfloat16_t> data(TPosition::VECCALC, slot * slotBytes, elems);
        if (count > 0 && head < 9) {
            // Fetch tables while Cube is still producing this slot.
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            DataCopy(c, cosGm[row * 256], count * 256);
            DataCopy(s, sinGm[row * 256], count * 256);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
        // Always consume ready on the same pipe, including V and empty
        // tiles. Otherwise a later wait on another pipe could overtake it
        // when the slot is reused.
        CrossCoreWaitFlag<4, PIPE_V>(slot);
        if (count > 0 && head < 9) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            vec::rotate((__ubuf__ bfloat16_t*)data.GetPhyAddr(),
                        (__ubuf__ float*)c.GetPhyAddr(), (__ubuf__ float*)s.GetPhyAddr(), count);
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }
        SetFlag<HardEvent::V_MTE3>(slot);
        WaitFlag<HardEvent::V_MTE3>(slot);
        if (count > 0) {
            if (head < 8) {
                // Scatter one 256-channel head into [rows, 2048]. Strides
                // are in 32-byte blocks and exclude the copied head.
                DataCopyParams copy{static_cast<uint16_t>(count), 16, 0, 7 * 16};
                DataCopy(q[row * 2048 + head * 256], data, copy);
            } else if (head == 8) {
                DataCopy(k[row * 256], data, count * 256);
            } else {
                DataCopy(v[row * 256], data, count * 256);
            }
        }
        // Both AIVs return ownership even if the second half is empty.
        CrossCoreSetFlag<4, PIPE_MTE3>(2 + slot);
    }
    WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
}
}  // namespace encoder_qkv
