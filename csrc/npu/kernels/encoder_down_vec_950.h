// Ascend 950DT observation encoder Down projection and residual addition.
#pragma once
#include "kernel_operator.h"

namespace encoder_down {
namespace vec {
using namespace AscendC;
namespace R = AscendC::Reg;
constexpr R::CastTrait widen = {R::RegLayout::ZERO, R::SatMode::UNKNOWN,
    R::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr R::CastTrait narrow = {R::RegLayout::ZERO, R::SatMode::NO_SAT,
    R::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

// Fixpipe already rounded the projection to BF16. Preserve that rounding
// boundary before adding the residual and rounding the sum back to BF16.
__aicore__ inline void add(__ubuf__ bfloat16_t* down, __ubuf__ bfloat16_t* residual,
                           __ubuf__ bfloat16_t* output, uint16_t vectors) {
    using namespace AscendC::Reg;
    __VEC_SCOPE__ {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        RegTensor<bfloat16_t> a, b;
        RegTensor<float> x, y;
        for (uint16_t i = 0; i < vectors; ++i) {
            uint32_t offset = i * 64;
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(a, down + offset);
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(b, residual + offset);
            Cast<float, bfloat16_t, widen>(x, a, all);
            Cast<float, bfloat16_t, widen>(y, b, all);
            Add(x, y, x, all);
            Cast<bfloat16_t, float, narrow>(a, x, all);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(output + offset, a, all);
        }
    }
}
}  // namespace vec

template<int M, int N>
__aicore__ inline void consume(GM_ADDR residual, GM_ADDR output, int rows) {
    using namespace AscendC;
    constexpr int blocks = 32, width = 2048, columns = width / N, halfRows = M / 2;
    constexpr int elems = halfRows * N, bytes = elems * sizeof(bfloat16_t);
    static_assert(M > 0 && M % 16 == 0 && N % 64 == 0 && width % N == 0);
    static_assert(3 * bytes <= 192 * 1024);
    LocalTensor<bfloat16_t> down(TPosition::VECCALC, 0, elems);
    LocalTensor<bfloat16_t> skip(TPosition::VECCALC, bytes, elems);
    LocalTensor<bfloat16_t> sum(TPosition::VECCALC, 2 * bytes, elems);
    GlobalTensor<bfloat16_t> src, dst;
    src.SetGlobalBuffer((__gm__ bfloat16_t*)residual);
    dst.SetGlobalBuffer((__gm__ bfloat16_t*)output);

    const int tiles = ((rows + M - 1) / M) * columns;
    const int subRow = GetSubBlockIdx() * halfRows;
    for (int id = GetBlockIdx() / 2; id < tiles; id += blocks) {
        const int row = id / columns * M + subRow;
        const int valid = rows - row < halfRows ? rows - row : halfRows;
        if (valid <= 0) {
            // Both lanes return the Cube handshake, even for an empty tail.
            CrossCoreWaitFlag<4, PIPE_V>(0);
            CrossCoreSetFlag<4, PIPE_V>(4);
            continue;
        }
        const int offset = row * width + id % columns * N;
        constexpr uint16_t gap = (width - N) / 16;
        const uint16_t count = static_cast<uint16_t>(valid);
        DataCopy(skip, src[offset], DataCopyParams{count, N / 16, gap, 0});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        CrossCoreWaitFlag<4, PIPE_V>(0);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        vec::add((__ubuf__ bfloat16_t*)down.GetPhyAddr(), (__ubuf__ bfloat16_t*)skip.GetPhyAddr(),
                 (__ubuf__ bfloat16_t*)sum.GetPhyAddr(), count * (N / 64));
        // The next Fixpipe transfer may reuse down while MTE3 drains sum.
        CrossCoreSetFlag<4, PIPE_V>(4);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(dst[offset], sum, DataCopyParams{count, N / 16, 0, gap});
        if (id + blocks < tiles) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
}
}  // namespace encoder_down
