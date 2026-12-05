#include "encoder_qkv_cube_950.h"
#include "encoder_qkv_vec_950.h"

namespace encoder_qkv {
// One full 256-channel head per tile keeps both halves of each RoPE pair
// together. Each Cube feeds its two vectors through alternating UB slots.
template<int M>
__global__ __aicore__ void encoder_cv_950(GM_ADDR x, GM_ADDR weight, GM_ADDR cosine,
    GM_ADDR sine, GM_ADDR query, GM_ADDR keys, GM_ADDR values, int rows, int blocks) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIC {
        run_cube<M>(x, weight, rows);
    }
    if ASCEND_IS_AIV {
        run_vec<M>(cosine, sine, query, keys, values, rows, blocks);
    }
}
}  // namespace encoder_qkv

extern "C" int flashrt_npu_encoder_cv(void* stream, void* x, void* weight, void* cosine,
    void* sine, void* query, void* keys, void* values, int rows, int tile_m, int blocks) {
    if (!x || !weight || !cosine || !sine || !query || !keys || !values ||
        rows <= 0 || rows > 2147483647 / 2048 || blocks < 1 || blocks > 32) {
        return 1;
    }
#define LAUNCH(M) case M: encoder_qkv::encoder_cv_950<M><<<blocks, nullptr, stream>>>( \
    (uint8_t*)x, (uint8_t*)weight, (uint8_t*)cosine, (uint8_t*)sine, \
    (uint8_t*)query, (uint8_t*)keys, (uint8_t*)values, rows, blocks); break
    switch (tile_m) {
        LAUNCH(32);
        LAUNCH(64);
        LAUNCH(96);
        LAUNCH(112);
        LAUNCH(128);
        default: return 1;
    }
#undef LAUNCH
    return 0;
}
