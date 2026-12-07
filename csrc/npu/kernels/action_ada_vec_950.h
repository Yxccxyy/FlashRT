// The normalized rows feed every Cube. Keep the FP32 residual for the next layer.
#pragma once
#include "gated_ada_math_950.h"

namespace action_ada {
constexpr AscendC::SyncAllConfig writers = {PIPE_MTE3, PIPE_MTE3};

template<int Rows = 50>
__aicore__ inline void prefix(GM_ADDR residual, GM_ADDR branch, GM_ADDR gate, GM_ADDR gamma,
                              GM_ADDR shift, GM_ADDR norm, GM_ADDR updated) {
    using namespace AscendC;
    using gated_ada_math::width;
    using gated_ada_math::lanes;
    using gated_ada_math::prepare;
    using gated_ada_math::normalize;
    const int row = GetBlockIdx();
    // Reserve low UB for the Gate/Up Fixpipe destinations and GeGLU.
    constexpr int base = 32 * 1024;
    constexpr int bfBase = base + 3 * width * sizeof(float);
    constexpr int sumBase = bfBase + 4 * width * sizeof(bfloat16_t);
    LocalTensor<float> x(TPosition::VECCALC, base, 3 * width);
    LocalTensor<bfloat16_t> b(TPosition::VECCALC, bfBase, 4 * width);
    LocalTensor<float> partial(TPosition::VECCALC, sumBase, lanes);
    if (row < Rows) {
        auto bias = x[width];
        auto out = x[2 * width];
        auto g = b[width];
        auto scale = b[2 * width];
        auto y = b[3 * width];

        const int offset = row * width;
        GlobalTensor<float> rGm, shiftGm;
        GlobalTensor<bfloat16_t> bGm, gateGm, gammaGm, yGm;
        rGm.SetGlobalBuffer((__gm__ float*)residual + offset);
        bGm.SetGlobalBuffer((__gm__ bfloat16_t*)branch + offset);
        gateGm.SetGlobalBuffer((__gm__ bfloat16_t*)gate);
        gammaGm.SetGlobalBuffer((__gm__ bfloat16_t*)gamma);
        shiftGm.SetGlobalBuffer((__gm__ float*)shift);
        yGm.SetGlobalBuffer((__gm__ bfloat16_t*)norm + offset);

        DataCopy(g, gateGm, width);
        DataCopy(x, rGm, width);
        DataCopy(b, bGm, width);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        DataCopy(scale, gammaGm, width);
        DataCopy(bias, shiftGm, width);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        prepare<true>((__ubuf__ float*)x.GetPhyAddr(), (__ubuf__ bfloat16_t*)b.GetPhyAddr(),
                      (__ubuf__ bfloat16_t*)g.GetPhyAddr(), (__ubuf__ float*)out.GetPhyAddr(),
                      (__ubuf__ float*)partial.GetPhyAddr());

        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        normalize((__ubuf__ float*)x.GetPhyAddr(), (__ubuf__ float*)partial.GetPhyAddr(),
                  (__ubuf__ bfloat16_t*)scale.GetPhyAddr(), (__ubuf__ float*)bias.GetPhyAddr(),
                  (__ubuf__ bfloat16_t*)y.GetPhyAddr());
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        DataCopy(yGm, y, width);
    }
    // Include idle AIVs. Every Cube reads all live rows, so its two
    // local notifications (mode 4 maps them to 2 and 18) must follow all writes.
    SyncAll<true, writers>();
    CrossCoreSetFlag<4, PIPE_MTE3>(2);
    // Only the next layer consumes the residual. Write it while Cube reads A.
    if (row < Rows) {
        GlobalTensor<float> outGm;
        outGm.SetGlobalBuffer((__gm__ float*)updated + row * width);
        DataCopy(outGm, x[2 * width], width);
    }
}
}  // namespace action_ada
