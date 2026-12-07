// Ascend 950DT action Gate/Up consumer. Keep the activated gate in FP32
// through the product, matching CANN 9.2.2 GeGluV2's BF16 tanh path.
#pragma once
#include "kernel_operator.h"

namespace action_gu {
namespace vec {
using namespace AscendC;
namespace R = AscendC::Reg;
constexpr R::CastTrait widen = {R::RegLayout::ZERO, R::SatMode::UNKNOWN,
    R::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr R::CastTrait narrow = {R::RegLayout::ZERO, R::SatMode::NO_SAT,
    R::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr int cols = 64;

// The early path saves FP32 activations until Up arrives. The combined
// path performs the same operations in registers without that UB round trip.
template<bool Activate, bool Multiply, int Rows>
__aicore__ inline void transform(__ubuf__ bfloat16_t* gate, __ubuf__ bfloat16_t* up,
                                 __ubuf__ float* activated) {
    using namespace AscendC::Reg;
    constexpr uint16_t vectors = Rows * cols / 64;
    __VEC_SCOPE__ {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> x, z, y;
        RegTensor<bfloat16_t> g, u;
        for (uint16_t i = 0; i < vectors; ++i) {
            const uint32_t offset = i * 64;
            if constexpr (Multiply) {
                LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(u, up + offset);
                Cast<float, bfloat16_t, widen>(y, u, all);
            }
            if constexpr (Activate) {
                LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(g, gate + offset);
                Cast<float, bfloat16_t, widen>(x, g, all);
                // Preserve the order of the FP32 polynomial, including
                // separate rounding of the cubic coefficient and addition.
                Mul(z, x, x, all);
                Mul(z, x, z, all);
                Muls(z, z, 0.044715f, all);
                Add(z, x, z, all);
                Muls(z, z, -1.5957691f, all);
                Exp(z, z, all);
                Adds(z, z, 1.0f, all);
                Div(z, x, z, all);
            } else {
                LoadAlign(z, activated + offset);
            }
            if constexpr (Multiply) {
                Mul(z, y, z, all);
                Cast<bfloat16_t, float, narrow>(g, z, all);
                StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(gate + offset, g, all);
            } else {
                StoreAlign(activated + offset, z, all);
            }
        }
    }
}
}  // namespace vec

template<bool Early, int rows = 50>
__aicore__ inline void consume(GM_ADDR output) {
    using namespace vec;
    constexpr int width = 4096;
    constexpr int elems = rows * cols;
    constexpr int bytes = elems * sizeof(bfloat16_t);
    LocalTensor<bfloat16_t> gate(TPosition::VECCALC, 0, elems);
    LocalTensor<bfloat16_t> up(TPosition::VECCALC, bytes, elems);
    LocalTensor<float> activated(TPosition::VECCALC, 2 * bytes, elems);
    auto g = (__ubuf__ bfloat16_t*)gate.GetPhyAddr();
    auto u = (__ubuf__ bfloat16_t*)up.GetPhyAddr();
    auto a = (__ubuf__ float*)activated.GetPhyAddr();
    CrossCoreWaitFlag<4, PIPE_V>(0);
    if constexpr (Early) transform<true, false, rows>(g, u, a);
    CrossCoreWaitFlag<4, PIPE_V>(1);
    transform<!Early, true, rows>(g, u, a);

    GlobalTensor<bfloat16_t> out;
    out.SetGlobalBuffer((__gm__ bfloat16_t*)output);
    const int col = GetBlockIdx() * cols;
    DataCopyParams copy{rows, cols / 16, 0, (width - cols) / 16};
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(out[col], gate, copy);
}
}  // namespace action_gu
