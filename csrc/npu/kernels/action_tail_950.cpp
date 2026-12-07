#include "action_mm_950.h"

namespace action_tail {
using namespace AscendC;
constexpr FixpipeConfig toGm = {CO2Layout::ROW_MAJOR, false};
constexpr FixpipeConfig toUb = {CO2Layout::ROW_MAJOR, true};

template<typename T, int M, int K>
__aicore__ inline void loadNz(LocalTensor<T> dst, GlobalTensor<T> src, int rows) {
    Nd2NzParams p{};
    p.ndNum = 1;
    p.nValue = rows;
    p.dValue = K;
    p.srcDValue = K;
    p.dstNzC0Stride = M;
    p.dstNzNStride = 1;
    DataCopy(dst, src, p);
}

template<int N>
__aicore__ inline void biasToBt(LocalTensor<float> bt, LocalTensor<float> src) {
    DataCopy(bt, src, DataCopyParams{1, N / 8, 0, 0});
}

// Each Cube produces 32 of the 1024 columns. Keep the input projection
// in FP32, including the initial bias in the Cube accumulator.
template<int Rows>
__global__ __aicore__ void action_input_950(GM_ADDR input, GM_ADDR packed, GM_ADDR bias, GM_ADDR out) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIC {
        constexpr int m = (Rows + 15) / 16 * 16, n = 32, k = 32;
        const int col = GetBlockIdx() * n;
        GlobalTensor<float> x, w, b, y;
        x.SetGlobalBuffer((__gm__ float*)input);
        w.SetGlobalBuffer((__gm__ float*)packed + col * k);
        b.SetGlobalBuffer((__gm__ float*)bias + col);
        y.SetGlobalBuffer((__gm__ float*)out + col);
        LocalTensor<float> a1(TPosition::A1, 0, m * k);
        LocalTensor<float> b1(TPosition::B1, m * k * 4, n * k);
        LocalTensor<float> c1(TPosition::C1, (m + n) * k * 4, n);
        LocalTensor<float> a2(TPosition::A2, 0, m * k);
        LocalTensor<float> b2(TPosition::B2, 0, n * k);
        LocalTensor<float> bt(TPosition::C2, 0, n);
        LocalTensor<float> acc(TPosition::CO1, 0, m * n);
        loadNz<float, m, k>(a1, x, Rows);
        DataCopy(b1, w, n * k);
        DataCopy(c1, b, n);
        SetFlag<HardEvent::MTE2_MTE1>(0);
        WaitFlag<HardEvent::MTE2_MTE1>(0);
        LoadData2DParamsV2 p{};
        p.kStep = k / 8;
        p.mStep = p.srcStride = p.dstStride = m / 16;
        LoadData(a2, a1, p);
        p.mStep = p.srcStride = p.dstStride = n / 16;
        LoadData(b2, b1, p);
        biasToBt<n>(bt, c1);
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        MmadParams mm{};
        mm.m = m;
        mm.n = n;
        mm.k = k;
        mm.cmatrixInitVal = false;
        Mmad(acc, a2, b2, bt, mm);
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        FixpipeParamsC310<CO2Layout::ROW_MAJOR> f{};
        f.mSize = Rows;
        f.nSize = n;
        f.srcStride = m;
        f.dstStride = 1024;
        f.params.ndNum = 1;
        Fixpipe<float, float, toGm>(y, acc, f);
    }
}

constexpr int m = 16, n = 32, depth = 1024, panel = 256;
__aicore__ inline void velocity(GM_ADDR input, GM_ADDR packed, GM_ADDR bias, int row, int rows) {
    GlobalTensor<bfloat16_t> x, w;
    GlobalTensor<float> b;
    x.SetGlobalBuffer((__gm__ bfloat16_t*)input + row * depth);
    w.SetGlobalBuffer((__gm__ bfloat16_t*)packed);
    b.SetGlobalBuffer((__gm__ float*)bias);
    LocalTensor<bfloat16_t> a1(TPosition::A1, 0, m * depth);
    LocalTensor<bfloat16_t> b1(TPosition::B1, m * depth * 2, n * depth);
    LocalTensor<float> c1(TPosition::C1, (m + n) * depth * 2, n);
    LocalTensor<float> bt(TPosition::C2, 0, n);
    LocalTensor<float> acc(TPosition::CO1, 0, m * n);
    LocalTensor<bfloat16_t> a2(TPosition::A2, 0, m * depth);
    LocalTensor<bfloat16_t> b2(TPosition::B2, 0, n * depth);
    // Each K panel has distinct L1 and L0 storage. MTE2 can load panel k+1
    // while MTE1 and Cube consume panel k, without waiting for slot reuse.
    DataCopy(c1, b, n);
#pragma unroll
    for (int k = 0; k < depth; k += panel) {
        Nd2NzParams p{};
        p.ndNum = 1;
        p.nValue = rows;
        p.dValue = panel;
        p.srcDValue = depth;
        p.dstNzC0Stride = m;
        p.dstNzNStride = 1;
        DataCopy(a1[k * m], x[k], p);
        DataCopy(b1[k * n], w[k * n], n * panel);
        SetFlag<HardEvent::MTE2_MTE1>(k / panel);
    }
#pragma unroll
    for (int k = 0; k < depth; k += panel) {
        WaitFlag<HardEvent::MTE2_MTE1>(k / panel);
        if (k == 0) biasToBt<n>(bt, c1);
        action_mm::load<m, panel>(a2[k * m], a1, k);
        action_mm::load<n, panel>(b2[k * n], b1, k);
        SetFlag<HardEvent::MTE1_M>(0);
        WaitFlag<HardEvent::MTE1_M>(0);
        MmadParams mm{};
        mm.m = m;
        mm.n = n;
        mm.k = panel;
        mm.cmatrixInitVal = false;
        if (k == 0) Mmad(acc, a2, b2, bt, mm);
        else Mmad(acc, a2[k * m], b2[k * n], mm);
    }
    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);
    LocalTensor<bfloat16_t> ub(TPosition::VECCALC, 0, m * n);
    FixpipeParamsC310<CO2Layout::ROW_MAJOR> f{};
    // Keep the BF16 rounding of npu_linear. Send the first eight rows
    // to the first Vector core and the rest to its sibling via Fixpipe.
    f.mSize = 8;
    f.nSize = n;
    f.srcStride = m;
    f.dstStride = n;
    f.params.ndNum = 1;
    f.quantPre = QuantMode_t::F322BF16;
    Fixpipe<bfloat16_t, float, toUb>(ub, acc, f);
    CrossCoreSetFlag<4, PIPE_FIX>(0);
    f.subBlockId = true;
    f.mSize = rows - 8;
    Fixpipe<bfloat16_t, float, toUb>(ub, acc[8 * 16], f);
    CrossCoreSetFlag<4, PIPE_FIX>(16);
}

template<bool Final, bool Quantile>
__aicore__ inline void update(GM_ADDR state, GM_ADDR output, GM_ADDR scale, GM_ADDR offset,
                              GM_ADDR robot, float dt, int row, int rows) {
    constexpr int size = m * n;
    const int count = rows * n;
    LocalTensor<bfloat16_t> vel(TPosition::VECCALC, 0, size);
    LocalTensor<float> x(TPosition::VECCALC, 2 * size, size);
    LocalTensor<float> y(TPosition::VECCALC, 6 * size, size);
    LocalTensor<float> v(TPosition::VECCALC, 10 * size, size);
    LocalTensor<float> s(TPosition::VECCALC, 14 * size, size);
    LocalTensor<float> o(TPosition::VECCALC, 18 * size, size);
    GlobalTensor<float> src, dst, sg, og, rg;
    src.SetGlobalBuffer((__gm__ float*)state + row * n);
    dst.SetGlobalBuffer((__gm__ float*)output + row * n);
    DataCopy(x, src, count);
    if constexpr (Final) {
        sg.SetGlobalBuffer((__gm__ float*)scale);
        og.SetGlobalBuffer((__gm__ float*)offset);
        rg.SetGlobalBuffer((__gm__ float*)robot + row * 7);
        DataCopy(s, sg, count);
        DataCopy(o, og, count);
    }
    SetFlag<HardEvent::MTE2_V>(0);
    CrossCoreWaitFlag<4, PIPE_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    Cast(v, vel, RoundMode::CAST_NONE, count);
    Muls(v, v, dt, count);
    Sub(y, x, v, count);
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(dst, y, count);
    if constexpr (Final) {
        if constexpr (Quantile) {
            Adds(x, y, 1.0f, count);
            Muls(x, x, 0.5f, count);
            Mul(v, x, s, count);
        } else {
            Mul(v, y, s, count);
        }
        Add(v, v, o, count);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        // Each 32-float row occupies four blocks. Write seven values
        // and skip the three blocks after the first (rounded-up) block.
        DataCopyExtParams p{static_cast<uint16_t>(rows), 7 * sizeof(float), 3, 0, 0};
        DataCopyPad(rg, v, p);
    }
}

template<int Rows, bool Final, bool Quantile = false>
__global__ __aicore__ void action_update_950(GM_ADDR input, GM_ADDR packed, GM_ADDR bias,
        GM_ADDR state, GM_ADDR output, GM_ADDR scale, GM_ADDR offset, GM_ADDR robot, float dt) {
    // A single tile covers ten actions. The longer horizon uses 12/12/12/14.
    static_assert(Rows == 10 || Rows == 50);
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIC {
        const int block = GetBlockIdx();
        velocity(input, packed, bias, block * 12, Rows == 10 ? 10 : (block == 3 ? 14 : 12));
    }
    if ASCEND_IS_AIV {
        const int block = GetBlockIdx() / 2;
        const int row = block * 12 + GetSubBlockIdx() * 8;
        const int rows = GetSubBlockIdx() == 0 ? 8 : (Rows == 10 ? 2 : (block == 3 ? 6 : 4));
        update<Final, Quantile>(state, output, scale, offset, robot, dt, row, rows);
    }
}
}  // namespace action_tail

extern "C" int flashrt_npu_action_input(void* stream, uint8_t* x, uint8_t* w, uint8_t* b, uint8_t* out) {
    if (!x || !w || !b || !out) return 1;
    action_tail::action_input_950<50><<<32, nullptr, stream>>>(x, w, b, out);
    return 0;
}
extern "C" int flashrt_npu_action_input_10(void* stream, uint8_t* x, uint8_t* w, uint8_t* b, uint8_t* out) {
    if (!x || !w || !b || !out) return 1;
    action_tail::action_input_950<10><<<32, nullptr, stream>>>(x, w, b, out);
    return 0;
}

template<int Rows>
static int launch_action_update(void* stream, uint8_t* x, uint8_t* w, uint8_t* b,
        uint8_t* state, uint8_t* out, uint8_t* scale, uint8_t* offset, uint8_t* robot, float dt, int mode) {
    if (!x || !w || !b || !state || !out || !(dt > 0 && dt <= 1) || mode < 0 || mode > 2 ||
        (mode && (!scale || !offset || !robot))) return 1;
    constexpr int blocks = Rows == 10 ? 1 : 4;
    if (!mode)
        action_tail::action_update_950<Rows, false><<<blocks, nullptr, stream>>>(x, w, b, state, out, scale, offset, robot, dt);
    else if (mode == 1)
        action_tail::action_update_950<Rows, true><<<blocks, nullptr, stream>>>(x, w, b, state, out, scale, offset, robot, dt);
    else
        action_tail::action_update_950<Rows, true, true><<<blocks, nullptr, stream>>>(x, w, b, state, out, scale, offset, robot, dt);
    return 0;
}

extern "C" int flashrt_npu_action_update(void* stream, uint8_t* x, uint8_t* w, uint8_t* b,
        uint8_t* state, uint8_t* out, uint8_t* scale, uint8_t* offset, uint8_t* robot, float dt, int mode) {
    return launch_action_update<50>(stream, x, w, b, state, out, scale, offset, robot, dt, mode);
}
extern "C" int flashrt_npu_action_update_10(void* stream, uint8_t* x, uint8_t* w, uint8_t* b,
        uint8_t* state, uint8_t* out, uint8_t* scale, uint8_t* offset, uint8_t* robot, float dt, int mode) {
    return launch_action_update<10>(stream, x, w, b, state, out, scale, offset, robot, dt, mode);
}
