#include "gemma_front_950.h"
#include "encoder_out_950.h"
#include "encoder_gu_950.h"
#include "encoder_down_950.h"

namespace gemma_block {
using namespace AscendC;

// For 641..672 tokens the first 24 groups have up to two FA
// blocks. Give the remaining groups more O work to offset their head start.
template<int Panels>
__aicore__ inline void overlap_fa_o(GM_ADDR query, GM_ADDR keys, GM_ADDR values,
    GM_ADDR attention, GM_ADDR o, GM_ADDR x, GM_ADDR gamma, GM_ADDR projected,
    GM_ADDR norm, GM_ADDR residual, int rows, GM_ADDR valid) {
    constexpr int early = 224, late = 160;
    constexpr int offset = early * 2048 * sizeof(bfloat16_t);
    prefix_fa::attention<Panels, true>(query, keys, values, attention, rows, valid);
    if ASCEND_IS_AIC {
        PipeBarrier<PIPE_ALL>();
        CrossCoreWaitFlag<4, PIPE_MTE2>(8);
        CrossCoreWaitFlag<4, PIPE_MTE2>(24);
        const int id = GetBlockIdx();
        if (id >= 24) {
            encoder_projection::project<early, 256, 64, false, 128, 4, 2048>(
                attention, o, projected, early, id - 24);
        } else {
            encoder_projection::project<late, 256, 64, false, 128, 4, 2048>(
                attention + offset, o, projected + offset, rows - early, id);
        }
        CrossCoreSetFlag<4, PIPE_FIX>(0);
        CrossCoreSetFlag<4, PIPE_FIX>(16);
    }
    if ASCEND_IS_AIV {
        // Complete the second wave and release the remaining 24 groups.
        SyncAll<true, prefix_fa::writers>();
        if (GetBlockIdx() / 2 < 24) CrossCoreSetFlag<4, PIPE_MTE3>(8);
        PipeBarrier<PIPE_ALL>();
        encoder_out::consume(projected, x, gamma, norm, residual, rows);
    }
}

// Full barriers protect reuse of scratch, buffers and events between stages.
// For 641..672 tokens FA publishes rows in two waves instead, so eight
// Cube groups can start O while the other groups finish attention.
template<int M, bool Fixed>
__global__ __aicore__ void gemma_block_950(
    GM_ADDR x, GM_ADDR gamma_a, GM_ADDR qkv, GM_ADDR cosine, GM_ADDR sine,
    GM_ADDR keys, GM_ADDR values, GM_ADDR o, GM_ADDR gamma_f, GM_ADDR gu,
    GM_ADDR down, GM_ADDR output, GM_ADDR workspace, int rows, GM_ADDR valid) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    constexpr int panels = Fixed ? 0 : (M <= 160 ? 5 : 6);
    const int bytes = rows * 2048 * sizeof(bfloat16_t);
    auto norm = workspace;
    auto residual = norm + bytes;
    // The 16384-wide MLP intermediate can overwrite Q, FA and O scratch.
    auto hidden = residual + bytes;
    auto query = hidden;
    auto attention = query + bytes;
    auto projected = attention + bytes;

    gemma_front::rms(x, gamma_a, norm, rows);
    SyncAll<false>();
    gemma_front::qkv(norm, qkv, cosine, sine, query, keys, values, rows, 30);
    SyncAll<false>();
    if (M == 176 && rows <= 672) {
        overlap_fa_o<panels>(query, keys, values, attention, o, x, gamma_f, projected,
                             norm, residual, rows, valid);
    } else {
        prefix_fa::attention<panels>(query, keys, values, attention, rows, valid);
        SyncAll<false>();
        encoder_out::run<M, 256>(attention, o, x, gamma_f, projected, norm, residual, rows);
    }
    SyncAll<false>();
    encoder_gu::run<112, true, true, 3>(norm, gu, hidden, rows, 32);
    SyncAll<false>();
    encoder_down::run<M, 256, 64, 128, 4>(hidden, down, residual, output, rows);
}
template<bool Fixed>
int launch(
    void* stream, uint8_t* x, uint8_t* gamma_a, uint8_t* qkv, uint8_t* cosine,
    uint8_t* sine, uint8_t* keys, uint8_t* values, uint8_t* o, uint8_t* gamma_f,
    uint8_t* gu, uint8_t* down, uint8_t* output, uint8_t* workspace, int rows, uint8_t* valid) {
    if (rows < 513 || rows > 768 || !x || !gamma_a || !qkv || !cosine || !sine ||
        !keys || !values || !o || !gamma_f || !gu || !down || !output || !workspace)
        return 1;
#define LAUNCH(M) gemma_block_950<M, Fixed><<<32, nullptr, stream>>>( \
    x, gamma_a, qkv, cosine, sine, keys, values, o, gamma_f, gu, down, output, workspace, rows, valid)
    if (rows <= 576) LAUNCH(144);
    else if (rows <= 640) LAUNCH(160);
    else if (rows <= 704) LAUNCH(176);
    else LAUNCH(192);
#undef LAUNCH
    return 0;
}
}  // namespace gemma_block

extern "C" int flashrt_npu_gemma_block(
    void* stream, uint8_t* x, uint8_t* gamma_a, uint8_t* qkv, uint8_t* cosine,
    uint8_t* sine, uint8_t* keys, uint8_t* values, uint8_t* o, uint8_t* gamma_f,
    uint8_t* gu, uint8_t* down, uint8_t* output, uint8_t* workspace, int rows) {
    return gemma_block::launch<false>(stream, x, gamma_a, qkv, cosine, sine, keys, values, o,
                                      gamma_f, gu, down, output, workspace, rows, nullptr);
}

extern "C" int flashrt_npu_gemma_block_valid(
    void* stream, uint8_t* x, uint8_t* gamma_a, uint8_t* qkv, uint8_t* cosine,
    uint8_t* sine, uint8_t* keys, uint8_t* values, uint8_t* o, uint8_t* gamma_f,
    uint8_t* gu, uint8_t* down, uint8_t* output, uint8_t* workspace, int rows, uint8_t* valid) {
    if (!valid) return 1;
    return gemma_block::launch<true>(stream, x, gamma_a, qkv, cosine, sine, keys, values, o,
                                     gamma_f, gu, down, output, workspace, rows, valid);
}
