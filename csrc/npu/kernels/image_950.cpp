// Pi0.5 RGB patch embedding for Ascend 950DT.
#include "kernel_operator.h"

namespace image950 {
using namespace AscendC;
constexpr int width = 1152, depth = 640, n = 144;

// Eight adjacent patches per Vector core. A row occupies 336 bytes in
// the input and 352 bytes after the local alignment padding.
__global__ __aicore__ void image_pack_950(GM_ADDR raw, GM_ADDR indices, GM_ADDR lut, GM_ADDR tokens) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if ASCEND_IS_AIV {
        constexpr int pixels = 14 * 352, out = 8 * depth;
        const int id = GetBlockIdx();
        GlobalTensor<uint8_t> src;
        GlobalTensor<uint32_t> idx;
        GlobalTensor<float> table, dst;
        src.SetGlobalBuffer((__gm__ uint8_t*)raw);
        idx.SetGlobalBuffer((__gm__ uint32_t*)indices);
        table.SetGlobalBuffer((__gm__ float*)lut);
        dst.SetGlobalBuffer((__gm__ float*)tokens);
        LocalTensor<uint8_t> bytes(TPosition::VECCALC, 0, pixels);
        LocalTensor<half> h(TPosition::VECCALC, 8192, pixels);
        LocalTensor<int32_t> ints(TPosition::VECCALC, 20480, pixels);
        LocalTensor<uint32_t> ix(TPosition::VECCALC, 40960, out);
        LocalTensor<uint32_t> addresses(TPosition::VECCALC, 61440, out);
        LocalTensor<float> values(TPosition::VECCALC, 81920, 256);
        LocalTensor<float> output(TPosition::VECCALC, 82944, out);
        DataCopyPad(bytes, src[(id / 2) * 14 * 672 + (id % 2) * 336],
                    DataCopyExtParams{14, 336, 336, 0, 0}, DataCopyPadExtParams<uint8_t>{true, 0, 16, 0});
        SetFlag<HardEvent::MTE2_V>(0);
        DataCopy(ix, idx, out);
        DataCopy(values, table, 256);
        SetFlag<HardEvent::MTE2_V>(1);
        WaitFlag<HardEvent::MTE2_V>(0);
        Cast(h, bytes, RoundMode::CAST_NONE, pixels);
        Cast(ints, h, RoundMode::CAST_RINT, pixels);
        auto offsets = ints.ReinterpretCast<uint32_t>();
        ShiftLeft(offsets, offsets, uint32_t(2), pixels);
        WaitFlag<HardEvent::MTE2_V>(1);
        Gather(addresses, offsets, ix, 0, out);
        Gather(output, values, addresses, 0, out);
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0);
        DataCopy(dst[id * out], output, out);
    }
}

constexpr FixpipeConfig ub{CO2Layout::ROW_MAJOR, true};
constexpr int panel = 64, inner = 32, slots = 4;
template<int Rows>
__aicore__ inline void load(LocalTensor<float> dst, LocalTensor<float> src, int k) {
    LoadData2DParamsV2 p{};
    p.kStartPosition = k / 8;
    p.mStep = Rows / 16;
    p.kStep = inner / 8;
    p.srcStride = Rows / 16;
    p.dstStride = Rows / 16;
    LoadData(dst, src, p);
}

template<int m>
__aicore__ inline void cube(GM_ADDR tokens, GM_ADDR packed) {
    static_assert(slots * (m + n) * panel * sizeof(float) <= 512 * 1024);
    static_assert(2 * m * inner * sizeof(float) <= 64 * 1024);
    static_assert(2 * n * inner * sizeof(float) <= 64 * 1024);
    const int id = GetBlockIdx();
    GlobalTensor<float> x, w;
    x.SetGlobalBuffer((__gm__ float*)tokens + (id / 8) * m * depth);
    w.SetGlobalBuffer((__gm__ float*)packed + (id % 8) * n * depth);
    LocalTensor<float> a1(TPosition::A1, 0, slots * m * panel);
    LocalTensor<float> b1(TPosition::B1, slots * m * panel * 4, slots * n * panel);
    LocalTensor<float> a2(TPosition::A2, 0, 2 * m * inner);
    LocalTensor<float> b2(TPosition::B2, 0, 2 * n * inner);
    LocalTensor<float> acc(TPosition::CO1, 0, m * n);
    Nd2NzParams p{};
    p.ndNum = 1;
    p.nValue = m;
    p.dValue = panel;
    p.srcDValue = depth;
    p.dstNzC0Stride = m;
    p.dstNzNStride = 1;
    for (int i = 0; i < slots; ++i) SetFlag<HardEvent::MTE1_MTE2>(i);
    for (int i = 0; i < 2; ++i) SetFlag<HardEvent::M_MTE1>(i);
    // Queue three panels before the first MMAD, then rotate through four
    // L1 slots and two L0 slots. The final panel has only 12 real columns.
    for (int i = 1 - slots; i < depth / panel; ++i) {
        const int next = i + slots - 1;
        if (next < depth / panel) {
            int t = next % slots;
            WaitFlag<HardEvent::MTE1_MTE2>(t);
            DataCopy(a1[t * m * panel], x[next * panel], p);
            DataCopy(b1[t * n * panel], w[next * n * panel], n * panel);
            SetFlag<HardEvent::MTE2_MTE1>(t);
        }
        if (i < 0) continue;
        int s = i % slots;
        WaitFlag<HardEvent::MTE2_MTE1>(s);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            if (i == depth / panel - 1 && j == 1) break;
            auto a = a2[j * m * inner];
            auto b = b2[j * n * inner];
            WaitFlag<HardEvent::M_MTE1>(j);
            load<m>(a, a1[s * m * panel], j * inner);
            load<n>(b, b1[s * n * panel], j * inner);
            SetFlag<HardEvent::MTE1_M>(j);
            WaitFlag<HardEvent::MTE1_M>(j);
            MmadParams mm{};
            mm.m = m;
            mm.n = n;
            mm.k = i == depth / panel - 1 ? 16 : inner;
            mm.cmatrixInitVal = i == 0 && j == 0;
            Mmad(acc, a, b, mm);
            SetFlag<HardEvent::M_MTE1>(j);
        }
        SetFlag<HardEvent::MTE1_MTE2>(s);
    }
    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);
    FixpipeParamsC310<CO2Layout::ROW_MAJOR> f{};
    f.nSize = n;
    f.mSize = m / 2;
    f.srcStride = m;
    f.dstStride = n;
    f.params.ndNum = 1;
    LocalTensor<float> result(TPosition::VECCALC, 0, m / 2 * n);
    Fixpipe<float, float, ub>(result, acc, f);
    CrossCoreSetFlag<4, PIPE_FIX>(0);
    f.subBlockId = true;
    Fixpipe<float, float, ub>(result, acc[m / 2 * 16], f);
    CrossCoreSetFlag<4, PIPE_FIX>(16);
    for (int i = 0; i < slots; ++i) WaitFlag<HardEvent::MTE1_MTE2>(i);
    for (int i = 0; i < 2; ++i) WaitFlag<HardEvent::M_MTE1>(i);
}

namespace R = AscendC::Reg;
constexpr R::CastTrait widen = {R::RegLayout::ZERO, R::SatMode::UNKNOWN,
    R::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr R::CastTrait narrow = {R::RegLayout::ZERO, R::SatMode::NO_SAT,
    R::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

template<int m>
__aicore__ inline void add(__ubuf__ float* projected, __ubuf__ float* bias,
                           __ubuf__ bfloat16_t* pos, __ubuf__ bfloat16_t* out) {
    // Four 144-column rows cover nine complete vector registers per pass.
    // Preserve the intermediate BF16 rounding before adding position.
    using namespace AscendC::Reg;
    __VEC_SCOPE__ {
        MaskReg all = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> x, y, b;
        RegTensor<bfloat16_t> z;
        for (uint16_t i = 0; i < 9; ++i) {
            LoadAlign(b, bias + i * 64);
            for (uint16_t group = 0; group < uint16_t(m / 8); ++group) {
                uint32_t k = group * 576 + i * 64;
                LoadAlign(x, projected + k);
                Add(x, x, b, all);
                Cast<bfloat16_t, float, narrow>(z, x, all);
                Cast<float, bfloat16_t, widen>(x, z, all);
                LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(z, pos + k);
                Cast<float, bfloat16_t, widen>(y, z, all);
                Add(x, x, y, all);
                Cast<bfloat16_t, float, narrow>(z, x, all);
                StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(out + k, z, all);
            }
        }
    }
}

template<int m>
__aicore__ inline void vec(GM_ADDR bias, GM_ADDR pos, GM_ADDR output) {
    const int id = GetBlockIdx() / 2, col = id % 8;
    const int row = id / 8 * m + GetSubBlockIdx() * (m / 2);
    constexpr int count = m / 2 * n;
    static_assert(8 * count + 16 * n <= 192 * 1024);
    GlobalTensor<float> b;
    GlobalTensor<bfloat16_t> p, y;
    b.SetGlobalBuffer((__gm__ float*)bias);
    p.SetGlobalBuffer((__gm__ bfloat16_t*)pos);
    y.SetGlobalBuffer((__gm__ bfloat16_t*)output);
    LocalTensor<float> x(TPosition::VECCALC, 0, count);
    LocalTensor<float> offset(TPosition::VECCALC, 4 * count, 4 * n);
    LocalTensor<bfloat16_t> position(TPosition::VECCALC, 4 * count + 16 * n, count);
    LocalTensor<bfloat16_t> result(TPosition::VECCALC, 6 * count + 16 * n, count);
    DataCopy(offset, b[col * n * 4], n * 4);
    // A 192-row tile may cross a camera boundary. Restart positions at zero.
    const int posRow = row % 256;
    const uint16_t first = (posRow + m / 2 <= 256) ? m / 2 : 256 - posRow;
    DataCopy(position, p[posRow * width + col * n], DataCopyParams{first, n / 16, (width - n) / 16, 0});
    if constexpr (m == 192) {
        if (first < m / 2) {
            const uint16_t tail = m / 2 - first;
            DataCopy(position[first * n], p[col * n], DataCopyParams{tail, n / 16, (width - n) / 16, 0});
        }
    }
    SetFlag<HardEvent::MTE2_V>(0);
    CrossCoreWaitFlag<4, PIPE_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    add<m>((__ubuf__ float*)x.GetPhyAddr(), (__ubuf__ float*)offset.GetPhyAddr(),
        (__ubuf__ bfloat16_t*)position.GetPhyAddr(), (__ubuf__ bfloat16_t*)result.GetPhyAddr());
    SetFlag<HardEvent::V_MTE3>(0);
    WaitFlag<HardEvent::V_MTE3>(0);
    DataCopy(y[row * width + col * n], result, DataCopyParams{m / 2, n / 16, 0, (width - n) / 16});
}

template<int m>
__global__ __aicore__ void image_embed_950(GM_ADDR x, GM_ADDR packed, GM_ADDR bias, GM_ADDR pos, GM_ADDR out) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIC { cube<m>(x, packed); }
    if ASCEND_IS_AIV { vec<m>(bias, pos, out); }
}
}  // namespace image950

extern "C" int flashrt_npu_image_950(void* stream, uint8_t* raw, uint8_t* indices, uint8_t* lut,
                                     uint8_t* tokens, uint8_t* packed, uint8_t* bias, uint8_t* pos,
                                     uint8_t* output, int views) {
    if (!raw || !indices || !lut || !tokens || !packed || !bias || !pos || !output || views < 1 || views > 3)
        return 1;
    image950::image_pack_950<<<32 * views, nullptr, stream>>>(raw, indices, lut, tokens);
    if (views == 3)
        image950::image_embed_950<192><<<32, nullptr, stream>>>(tokens, packed, bias, pos, output);
    else
        image950::image_embed_950<128><<<16 * views, nullptr, stream>>>(tokens, packed, bias, pos, output);
    return 0;
}
