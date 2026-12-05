// Ascend 950DT, Pi0.5 action expert.
#include "gated_ada_math_950.h"

namespace {
using namespace gated_ada_math;
constexpr int vectorCores = 64;  // Ascend950DT_9582

template <bool gated>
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
            DataCopy(scale, gammaGm, width);
            DataCopy(bias, shiftGm, width);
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
            DataCopy(outGm[offset], out, width);
        }
        if (row == firstRow) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        }
        // On arch35 the next vector function sees the UB stores from prepare.
        normalize((__ubuf__ float*)x.GetPhyAddr(), (__ubuf__ float*)partial.GetPhyAddr(),
                  (__ubuf__ bfloat16_t*)scale.GetPhyAddr(), (__ubuf__ float*)bias.GetPhyAddr(),
                  (__ubuf__ bfloat16_t*)y.GetPhyAddr());
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(yGm[offset], y, width);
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
