// Ascend 950DT action Down projection. Reduce FP32 K slices in increasing
// order, rounding to BF16 only after the final addition.
#pragma once
#include "kernel_operator.h"

namespace action_down {
namespace vec {
using namespace AscendC;
namespace R = AscendC::Reg;
constexpr R::CastTrait narrow = {R::RegLayout::ZERO, R::SatMode::NO_SAT,
    R::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr SyncAllConfig readers = {PIPE_MTE2, PIPE_MTE2};

template<int S>
__aicore__ inline void sum_slices(__ubuf__ float* src, __ubuf__ bfloat16_t* dst,
                                  uint16_t vectors) {
    using namespace AscendC::Reg;
    __VEC_SCOPE__ {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> acc, next;
        RegTensor<bfloat16_t> packed;
        const uint32_t stride = vectors * 64;
        for (uint16_t i = 0; i < vectors; ++i) {
            const uint32_t pos = i * 64;
            LoadAlign(acc, src + pos);
#pragma unroll
            for (uint16_t part = 1; part < static_cast<uint16_t>(S); ++part) {
                LoadAlign(next, src + pos + part * stride);
                Add(acc, acc, next, all);
            }
            Cast<bfloat16_t, float, narrow>(packed, acc, all);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dst + pos, packed, all);
        }
    }
}
}  // namespace vec

// The launcher supplies 32 Cube + 64 Vector cores. The
// workspace is [S, rows, 1024]. Distribute whole FP32 registers over AIVs
// so each writes one contiguous, aligned span.
template<int S, int MaxRows = 50>
__aicore__ inline void reduce(GM_ADDR partial, GM_ADDR output, int rows) {
    using namespace AscendC;
    static_assert(S == 2 || S == 4 || S == 8);
    const int core = GetBlockIdx();
    const int first = core * rows / 4;
    const int vectors = (core + 1) * rows / 4 - first;
    const int count = vectors * 64;
    constexpr int capacity = ((MaxRows + 3) / 4) * 64;
    GlobalTensor<float> src;
    GlobalTensor<bfloat16_t> dst;
    src.SetGlobalBuffer((__gm__ float*)partial);
    dst.SetGlobalBuffer((__gm__ bfloat16_t*)output);
    LocalTensor<float> data(TPosition::VECCALC, 0, S * capacity);
    LocalTensor<bfloat16_t> result(TPosition::VECCALC, S * capacity * sizeof(float), capacity);

    // Each Cube signals both of its AIVs after Fixpipe writes. An AIV
    // reads other Cubes' results too, so order every reader after all
    // producers. Only MTE2 accesses the shared workspace on this side.
    CrossCoreWaitFlag<4, PIPE_MTE2>(0);
    SyncAll<true, vec::readers>();
    DataCopyParams copy{S, static_cast<uint16_t>(count / 8),
                        static_cast<uint16_t>((rows * 1024 - count) / 8), 0};
    DataCopy(data, src[first * 64], copy);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    vec::sum_slices<S>((__ubuf__ float*)data.GetPhyAddr(),
                       (__ubuf__ bfloat16_t*)result.GetPhyAddr(), vectors);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(dst[first * 64], result, count);
}
}  // namespace action_down
