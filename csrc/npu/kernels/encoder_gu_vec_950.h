// Ascend 950DT Vector consumer for the observation encoder's gated MLP.
#pragma once
#include "encoder_gu_layout_950.h"

#include "kernel_operator.h"

namespace encoder_gu {
namespace vec {
using namespace AscendC;
namespace R = AscendC::Reg;
constexpr R::CastTrait widen = {R::RegLayout::ZERO, R::SatMode::UNKNOWN,
    R::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr R::CastTrait narrow = {R::RegLayout::ZERO, R::SatMode::NO_SAT,
    R::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

// Match CANN 9.2.2 arch35 GeluV2Tanh's operation order, including the
// fused Axpy and the FP32 constants rounded only after their evaluation.
constexpr float linearFactor = static_cast<float>(1.0 / 0.044715);
constexpr float exponentFactor = static_cast<float>(-1.595769121 * 0.044715);

// Early scheduling calls two VFs with an intervening wait for Up. The
// combined VF keeps the BF16-rounded activation in registers across Mul.
template<bool Gelu, bool Multiply>
__aicore__ inline void transform(__ubuf__ bfloat16_t* gate, __ubuf__ bfloat16_t* up,
                                 uint16_t vectors) {
    using namespace AscendC::Reg;
    __VEC_SCOPE__ {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> x, z, y;
        RegTensor<bfloat16_t> g, u;
        for (uint16_t i = 0; i < vectors; ++i) {
            const uint32_t offset = i * 64;
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(g, gate + offset);
            if constexpr (Multiply) {
                LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(u, up + offset);
                Cast<float, bfloat16_t, widen>(y, u, all);
            }
            if constexpr (Gelu) {
                Cast<float, bfloat16_t, widen>(x, g, all);
                Mul(z, x, x, all);
                Mul(z, z, x, all);
                Axpy(z, x, linearFactor, all);
                Muls(z, z, exponentFactor, all);
                Exp(z, z, all);
                Adds(z, z, 1.0f, all);
                Div(z, x, z, all);
                Cast<bfloat16_t, float, narrow>(g, z, all);
            }
            if constexpr (Multiply) {
                Cast<float, bfloat16_t, widen>(x, g, all);
                Mul(z, x, y, all);
                Cast<bfloat16_t, float, narrow>(g, z, all);
            }
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(gate + offset, g, all);
        }
    }
}
}  // namespace vec

template<int M, bool Early>
__aicore__ inline void run_vec(GM_ADDR output, int rows, int blocks) {
    using namespace AscendC;
    static_assert(M > 0 && M <= 128 && M % 16 == 0);
    constexpr int halfRows = M / 2;
    constexpr int cols = 256;
    constexpr int width = 16384;
    constexpr int tilesN = width / cols;
    constexpr int elems = halfRows * cols;
    constexpr int slotBytes = elems * sizeof(bfloat16_t);
    const int tiles = ((rows + M - 1) / M) * tilesN;
    const int subRow = GetSubBlockIdx() * halfRows;
    GlobalTensor<bfloat16_t> out;
    out.SetGlobalBuffer((__gm__ bfloat16_t*)output);

    int pair = 0;
    for (int task = GetBlockIdx() / 2; task < tiles; task += blocks, pair ^= 1) {
        const int id = tile_id(task, tiles);
        const int row = id / tilesN * M + subRow;
        const int count = rows - row < halfRows ? rows - row : halfRows;
        const int slot = 2 * pair;
        LocalTensor<bfloat16_t> gate(TPosition::VECCALC, slot * slotBytes, elems);
        LocalTensor<bfloat16_t> up(TPosition::VECCALC, (slot + 1) * slotBytes, elems);
        auto g = (__ubuf__ bfloat16_t*)gate.GetPhyAddr();
        auto u = (__ubuf__ bfloat16_t*)up.GetPhyAddr();
        CrossCoreWaitFlag<4, PIPE_V>(slot);
        if constexpr (Early) {
            if (count > 0) vec::transform<true, false>(g, u, count * (cols / 64));
        }
        CrossCoreWaitFlag<4, PIPE_V>(slot + 1);
        if (count > 0) vec::transform<!Early, true>(g, u, count * (cols / 64));

        // Empty tail halves still consume both flags and return their slot.
        SetFlag<HardEvent::V_MTE3>(pair);
        WaitFlag<HardEvent::V_MTE3>(pair);
        if (count > 0) {
            // Copy 256 BF16 channels per row, skipping the other 63 tiles.
            DataCopyParams copy{static_cast<uint16_t>(count), cols / 16, 0, (width - cols) / 16};
            DataCopy(out[row * width + id % tilesN * cols], gate, copy);
        }
        CrossCoreSetFlag<4, PIPE_MTE3>(4 + pair);
    }
}
}  // namespace encoder_gu
