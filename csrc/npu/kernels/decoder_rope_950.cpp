// Pi0.5 action expert on Ascend 950DT. Each AIV reuses one position's
// FP32 rotation factors across eight query heads and one key head.
#include "kernel_operator.h"

namespace decoder_rope {
using namespace AscendC;
namespace R = AscendC::Reg;
constexpr int headDim = 256;
constexpr int queryWidth = 8 * headDim;
constexpr int rotatedWidth = queryWidth + headDim;
constexpr int rowWidth = rotatedWidth + headDim;
constexpr int maxBlocks = 64;
constexpr int fp32Lanes = 64;

constexpr R::CastTrait widen = {R::RegLayout::ZERO, R::SatMode::UNKNOWN,
    R::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr R::CastTrait narrow = {R::RegLayout::ZERO, R::SatMode::NO_SAT,
    R::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

__aicore__ inline void rotate(__ubuf__ bfloat16_t* input, __ubuf__ float* cosine,
                             __ubuf__ float* sine, __ubuf__ bfloat16_t* output) {
    using namespace AscendC::Reg;
    __VEC_SCOPE__ {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> c0, c1, s0, s1, x0, x1, a, b;
        RegTensor<bfloat16_t> packed;
        // Half-split RoPE pairs channel j with j + 128. Read both halves
        // of the tables to match rotary_mul even for non-repeated factors.
        for (uint16_t tile = 0; tile < 2; ++tile) {
            uint32_t col = tile * fp32Lanes;
            LoadAlign(c0, cosine + col);
            LoadAlign(c1, cosine + col + headDim / 2);
            LoadAlign(s0, sine + col);
            LoadAlign(s1, sine + col + headDim / 2);
            for (uint16_t head = 0; head < 9; ++head) {
                uint32_t i = head * headDim + col;
                LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(packed, input + i);
                Cast<float, bfloat16_t, widen>(x0, packed, all);
                LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(packed, input + i + headDim / 2);
                Cast<float, bfloat16_t, widen>(x1, packed, all);
                Mul(a, x0, c0, all);
                Mul(b, x1, s0, all);
                Sub(a, a, b, all);
                Cast<bfloat16_t, float, narrow>(packed, a, all);
                StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(output + i, packed, all);
                Mul(a, x1, c1, all);
                Mul(b, x0, s1, all);
                Add(a, a, b, all);
                Cast<bfloat16_t, float, narrow>(packed, a, all);
                StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(output + i + headDim / 2, packed, all);
            }
        }
    }
}

__global__ __aicore__ void decoder_rope_950(GM_ADDR qkv, GM_ADDR cosine, GM_ADDR sine,
                                          GM_ADDR query, GM_ADDR keys, GM_ADDR values,
                                          int prefix, int rows) {
    TPipe pipe;
    TBuf<QuePosition::VECCALC> data, tables;
    pipe.InitBuffer(data, (rowWidth + rotatedWidth) * sizeof(bfloat16_t));
    pipe.InitBuffer(tables, 2 * headDim * sizeof(float));
    auto input = data.Get<bfloat16_t>();
    auto output = input[rowWidth];
    auto c = tables.Get<float>();
    auto s = c[headDim];
    GlobalTensor<bfloat16_t> src, q, k, v;
    GlobalTensor<float> cosGm, sinGm;
    src.SetGlobalBuffer((__gm__ bfloat16_t*)qkv);
    q.SetGlobalBuffer((__gm__ bfloat16_t*)query);
    k.SetGlobalBuffer((__gm__ bfloat16_t*)keys);
    v.SetGlobalBuffer((__gm__ bfloat16_t*)values);
    cosGm.SetGlobalBuffer((__gm__ float*)cosine);
    sinGm.SetGlobalBuffer((__gm__ float*)sine);
    for (int row = GetBlockIdx(); row < rows; row += GetBlockNum()) {
        int pos = (prefix + row) * headDim;
        DataCopy(input, src[row * rowWidth], rowWidth);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        DataCopy(c, cosGm[pos], headDim);
        DataCopy(s, sinGm[pos], headDim);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        // V passes through unchanged. Its copy can run alongside rotation.
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        DataCopy(v[pos], input[rotatedWidth], headDim);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        rotate((__ubuf__ bfloat16_t*)input.GetPhyAddr(), (__ubuf__ float*)c.GetPhyAddr(),
               (__ubuf__ float*)s.GetPhyAddr(), (__ubuf__ bfloat16_t*)output.GetPhyAddr());
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(q[row * queryWidth], output, queryWidth);
        DataCopy(k[pos], output[queryWidth], headDim);
        if (row + GetBlockNum() < rows) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
}
}  // namespace decoder_rope

extern "C" int flashrt_npu_decoder_rope(void* stream, void* qkv, void* cosine, void* sine,
                                        void* query, void* keys, void* values, int prefix, int rows) {
    if (!qkv || !cosine || !sine || !query || !keys || !values || prefix < 0 || rows <= 0 ||
        rows > 2147483647 / decoder_rope::rowWidth ||
        prefix > 2147483647 / decoder_rope::headDim - rows) {
        return 1;
    }
    const int blocks = rows < decoder_rope::maxBlocks ? rows : decoder_rope::maxBlocks;
    decoder_rope::decoder_rope_950<<<blocks, nullptr, stream>>>(
        (uint8_t*)qkv, (uint8_t*)cosine, (uint8_t*)sine, (uint8_t*)query,
        (uint8_t*)keys, (uint8_t*)values, prefix, rows);
    return 0;
}
