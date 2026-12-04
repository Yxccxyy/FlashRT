// Ascend 950DT, Pi0.5 action expert.
#include "kernel_operator.h"

namespace {
using namespace AscendC;
namespace V = AscendC::Reg;
constexpr int width = 1024;
constexpr int lanes = 64;  // 256-byte vector register, FP32 lanes
constexpr uint16_t vectors = width / lanes;
constexpr int vectorCores = 64;  // Ascend950DT_9582

constexpr V::CastTrait widen = {V::RegLayout::ZERO, V::SatMode::UNKNOWN,
    V::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr V::CastTrait narrow = {V::RegLayout::ZERO, V::SatMode::NO_SAT,
    V::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

template <bool gated>
__aicore__ inline void prepare(__ubuf__ float* x, __ubuf__ bfloat16_t* branch,
                              __ubuf__ bfloat16_t* gate, __ubuf__ float* updated,
                              __ubuf__ float* partial) {
    using namespace AscendC::Reg;
    __VEC_SCOPE__ {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        MaskReg one = CreateMask<float, MaskPattern::VL1>();
        RegTensor<float> value, left, right, sum;
        RegTensor<bfloat16_t> packed;
        // Fold the two half rows before reducing each 64-lane vector.
        for (uint16_t i = 0; i < static_cast<uint16_t>(vectors / 2); ++i) {
            Duplicate(sum, 0.0f, all);
            #pragma unroll
            for (uint16_t halfRow = 0; halfRow < 2; ++halfRow) {
                uint32_t offset = i * lanes + halfRow * (width / 2);
                LoadAlign(value, x + offset);
                if constexpr (gated) {
                    LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(packed, branch + offset);
                    Cast<float, bfloat16_t, widen>(left, packed, all);
                    LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(packed, gate + offset);
                    Cast<float, bfloat16_t, widen>(right, packed, all);
                    // Round the gated branch to BF16 before adding to the FP32 residual.
                    Mul(left, left, right, all);
                    Cast<bfloat16_t, float, narrow>(packed, left, all);
                    Cast<float, bfloat16_t, widen>(left, packed, all);
                    Add(value, value, left, all);
                    StoreAlign(updated + offset, value, all);
                }
                Cast<bfloat16_t, float, narrow>(packed, value, all);
                Cast<float, bfloat16_t, widen>(value, packed, all);
                // Reuse the input row in UB for the rounded RMSNorm input.
                StoreAlign(x + offset, value, all);
                Mul(value, value, value, all);
                Add(sum, sum, value, all);
            }
            ReduceSum(sum, sum, all);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(partial + i, sum, one);
        }
    }
}

__aicore__ inline void normalize(__ubuf__ float* x, __ubuf__ float* partial,
                                __ubuf__ bfloat16_t* gamma, __ubuf__ float* shift,
                                __ubuf__ bfloat16_t* norm, uint32_t first, uint16_t affineVectors) {
    using namespace AscendC::Reg;
    __VEC_SCOPE__ {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        MaskReg one = CreateMask<float, MaskPattern::VL1>();
        RegTensor<float> value, sum, inverse, scale, bias;
        RegTensor<bfloat16_t> packed;
        LoadAlign(sum, partial);
        MaskReg eight = CreateMask<float, MaskPattern::VL8>();
        ReduceSum(sum, sum, eight);
        Muls(sum, sum, 1.0f / width, one);
        Adds(sum, sum, 1e-6f, one);
        // Match the compensated inverse RMS used by CANN 9.2.2 arch35.
        // A plain 1/sqrt changes BF16 rounding near ties. Refine y once,
        // then compensate using (1 - variance*r) + variance*(r - y*y).
        RegTensor<float> reciprocal, tmp, correction, halfFactor, factor;
        Duplicate(correction, 1.0f, one);
        Duplicate(halfFactor, 0.5f, one);
        Duplicate(factor, 1.5f, one);
        Div(reciprocal, correction, sum, one);
        Sqrt(inverse, reciprocal, one);
        Muls(tmp, sum, -0.5f, one);
        Mul(tmp, tmp, inverse, one);
        Mula(factor, tmp, inverse, one);
        Mul(inverse, inverse, factor, one);
        Muls(tmp, sum, -1.0f, one);
        Mula(correction, tmp, reciprocal, one);
        Muls(tmp, inverse, -1.0f, one);
        Mula(reciprocal, tmp, inverse, one);
        Mula(correction, sum, reciprocal, one);
        Mul(correction, correction, inverse, one);
        Mula(inverse, correction, halfFactor, one);
        RegTensor<float> broadcast;
        Duplicate(broadcast, inverse, all);
        for (uint16_t i = 0; i < affineVectors; ++i) {
            uint32_t offset = first + i * lanes;
            LoadAlign(value, x + offset);
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(packed, gamma + offset);
            Cast<float, bfloat16_t, widen>(scale, packed, all);
            LoadAlign(bias, shift + offset);
            Mul(value, value, broadcast, all);
            // The original RMSNorm returns BF16 before the FP32 shift.
            Mul(value, value, scale, all);
            Cast<bfloat16_t, float, narrow>(packed, value, all);
            Cast<float, bfloat16_t, widen>(value, packed, all);
            Add(value, value, bias, all);
            Cast<bfloat16_t, float, narrow>(packed, value, all);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(norm + offset, packed, all);
        }
    }
}

template <bool gated, bool split = false>
__global__ __aicore__ void gated_ada_950(GM_ADDR residual, GM_ADDR branch, GM_ADDR gate,
                                        GM_ADDR gamma, GM_ADDR shift, GM_ADDR norm,
                                        GM_ADDR updated, int rows) {
    TPipe pipe;
    TBuf<QuePosition::VECCALC> fpBuffer, bfBuffer, partialBuffer;
    pipe.InitBuffer(fpBuffer, 3 * width * sizeof(float));
    pipe.InitBuffer(bfBuffer, 4 * width * sizeof(bfloat16_t));
    pipe.InitBuffer(partialBuffer, lanes * sizeof(float));
    auto x = fpBuffer.Get<float>();
    auto bias = x[width];
    auto out = x[2 * width];
    auto partial = partialBuffer.Get<float>();
    auto b = bfBuffer.Get<bfloat16_t>();
    auto g = b[width];
    auto scale = b[2 * width];
    auto y = b[3 * width];

    GlobalTensor<float> rGm, shiftGm, outGm;
    GlobalTensor<bfloat16_t> bGm, gateGm, gammaGm, yGm;
    rGm.SetGlobalBuffer((__gm__ float*)residual);
    shiftGm.SetGlobalBuffer((__gm__ float*)shift);
    gammaGm.SetGlobalBuffer((__gm__ bfloat16_t*)gamma);
    yGm.SetGlobalBuffer((__gm__ bfloat16_t*)norm);
    int row = GetBlockIdx();
    int first = 0;
    int count = width;
    if constexpr (split) {
        // 36 full rows and 14 pairs. Both peers reduce the same complete
        // row in the original order, then transform and write disjoint halves.
        constexpr int singles = 2 * 50 - vectorCores;
        if (row >= singles) {
            const int peer = row - singles;
            count = width / 2;
            first = (peer % 2) * count;
            row = singles + peer / 2;
        }
    }
    if constexpr (gated) {
        bGm.SetGlobalBuffer((__gm__ bfloat16_t*)branch);
        gateGm.SetGlobalBuffer((__gm__ bfloat16_t*)gate);
        outGm.SetGlobalBuffer((__gm__ float*)updated);
        DataCopy(g, gateGm, width);
    }
    const int firstRow = row;
    for (; row < rows; row += GetBlockNum()) {
        int offset = row * width;
        DataCopy(x, rGm[offset], width);
        if constexpr (gated) {
            DataCopy(b, bGm[offset], width);
        }
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        if (row == firstRow) {
            // Only normalize needs the shared affine parameters. Let prepare
            // start when its row inputs arrive, while MTE2 fetches these once.
            DataCopy(scale[first], gammaGm[first], count);
            DataCopy(bias[first], shiftGm[first], count);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        prepare<gated>((__ubuf__ float*)x.GetPhyAddr(), (__ubuf__ bfloat16_t*)b.GetPhyAddr(),
                       (__ubuf__ bfloat16_t*)g.GetPhyAddr(), (__ubuf__ float*)out.GetPhyAddr(),
                       (__ubuf__ float*)partial.GetPhyAddr());
        if constexpr (gated) {
            // MTE3 can drain the FP32 residual while V finishes the RMS and affine.
            SetFlag<HardEvent::V_MTE3>(EVENT_ID1);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID1);
            DataCopy(outGm[offset + first], out[first], count);
        }
        if (row == firstRow) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        }
        // On arch35 the next vector function sees the UB stores from prepare.
        normalize((__ubuf__ float*)x.GetPhyAddr(), (__ubuf__ float*)partial.GetPhyAddr(),
                  (__ubuf__ bfloat16_t*)scale.GetPhyAddr(), (__ubuf__ float*)bias.GetPhyAddr(),
                  (__ubuf__ bfloat16_t*)y.GetPhyAddr(), first, count / lanes);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(yGm[offset + first], y[first], count);
        if (row + GetBlockNum() < rows) {
            // Finish both output transfers before reusing the local row buffers.
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
    }
}
}  // namespace

extern "C" int flashrt_npu_gated_ada(void* stream, void* residual, void* branch, void* gate,
                                     void* gamma, void* shift, void* norm, void* updated,
                                     int rows, int has_branch) {
    if (!residual || !gamma || !shift || !norm || !updated || rows <= 0 ||
        rows > 2147483647 / width || (has_branch && (!branch || !gate))) {
        return 1;
    }
#if FLASHRT_NPU_GATED_ADA_SPLIT_ROWS
    if (rows == 50) {
        if (has_branch) {
            gated_ada_950<true, true><<<vectorCores, nullptr, stream>>>(
                (uint8_t*)residual, (uint8_t*)branch, (uint8_t*)gate, (uint8_t*)gamma,
                (uint8_t*)shift, (uint8_t*)norm, (uint8_t*)updated, rows);
        } else {
            gated_ada_950<false, true><<<vectorCores, nullptr, stream>>>(
                (uint8_t*)residual, nullptr, nullptr, (uint8_t*)gamma,
                (uint8_t*)shift, (uint8_t*)norm, (uint8_t*)updated, rows);
        }
        return 0;
    }
#endif
    const int blocks = rows < vectorCores ? rows : vectorCores;
    if (has_branch) {
        gated_ada_950<true><<<blocks, nullptr, stream>>>(
            (uint8_t*)residual, (uint8_t*)branch, (uint8_t*)gate, (uint8_t*)gamma,
            (uint8_t*)shift, (uint8_t*)norm, (uint8_t*)updated, rows);
    } else {
        gated_ada_950<false><<<blocks, nullptr, stream>>>(
            (uint8_t*)residual, nullptr, nullptr, (uint8_t*)gamma,
            (uint8_t*)shift, (uint8_t*)norm, (uint8_t*)updated, rows);
    }
    return 0;
}
