#pragma once
#include "kernel_operator.h"

namespace encoder_gu {
namespace nz {
constexpr int halfRows = 56;
constexpr int cols = 256;
constexpr int lanes = 16;
// An odd stride distributes the eight 32-byte stores across UB banks.
constexpr int pitch = halfRows + 1;

__aicore__ inline void pack(__ubuf__ bfloat16_t* src, __ubuf__ bfloat16_t* dst,
                            uint16_t count) {
    using namespace AscendC::Reg;
    __VEC_SCOPE__ {
        MaskReg all = CreateMask<bfloat16_t, MaskPattern::ALL>();
        RegTensor<bfloat16_t> lo, hi;
        for (uint16_t r = 0; r < count; ++r) {
            LoadAlign(lo, src + r * cols);
            LoadAlign(hi, src + r * cols + 128);
            StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
                dst + r * lanes, lo, pitch, all);
            StoreAlign<bfloat16_t, DataCopyMode::DATA_BLOCK_COPY>(
                dst + (8 * pitch + r) * lanes, hi, pitch, all);
        }
    }
}
}  // namespace nz

// M=112. Each Vector owns up to 56 rows. The caller releases the same
// pair to Cube only after MTE3 completes, protecting both scratch slots.
template<bool Tiled>
__aicore__ inline void store_nz(AscendC::GlobalTensor<bfloat16_t> out,
                                 AscendC::LocalTensor<bfloat16_t> gate,
                                 int row, int count, int col, int rows, int pair) {
    using namespace AscendC;
    constexpr int base = 112 * 1024;  // Four Gate/Up slots of 28 KiB.
    constexpr int elems = nz::pitch * nz::cols;
    LocalTensor<bfloat16_t> scratch(TPosition::VECCALC,
        base + pair * elems * sizeof(bfloat16_t), elems);
    nz::pack((__ubuf__ bfloat16_t*)gate.GetPhyAddr(),
             (__ubuf__ bfloat16_t*)scratch.GetPhyAddr(), count);
    SetFlag<HardEvent::V_MTE3>(pair);
    WaitFlag<HardEvent::V_MTE3>(pair);
    if constexpr (!Tiled) {
        DataCopyParams copy{nz::cols / nz::lanes, static_cast<uint16_t>(count),
                            static_cast<uint16_t>(nz::pitch - count),
                            static_cast<uint16_t>(rows - count)};
        DataCopy(out[col * rows + row * nz::lanes], scratch, copy);
        return;
    }
    // A producer can straddle two Down row blocks. Split its store at
    // that boundary and keep the last block compact, without GM padding.
    const int tile = ((rows + 63) / 64) * 16;
    for (int done = 0; done < count;) {
        const int first = (row + done) / tile * tile;
        const int height = rows - first < tile ? rows - first : tile;
        const int offset = row + done - first;
        const int n = count - done < height - offset ? count - done : height - offset;
        DataCopyParams copy{nz::cols / nz::lanes, static_cast<uint16_t>(n),
                            static_cast<uint16_t>(nz::pitch - n),
                            static_cast<uint16_t>(height - n)};
        DataCopy(out[first * 16384 + col * height + offset * nz::lanes],
                 scratch[done * nz::lanes], copy);
        done += n;
    }
}
}  // namespace encoder_gu
