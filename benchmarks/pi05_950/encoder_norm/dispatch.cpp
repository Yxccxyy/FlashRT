#include "kernels/encoder_norm_950.cpp"
#include "kernels/encoder_qkv_cube_950.h"
#include "kernels/encoder_qkv_vec_950.h"

namespace encoder_norm {
constexpr SyncAllConfig ready = {PIPE_MTE2, PIPE_MTE2};

template<int M>
__global__ __aicore__ void encoder_norm_qkv_950(GM_ADDR x, GM_ADDR gamma, GM_ADDR tmp,
    GM_ADDR w, GM_ADDR c, GM_ADDR s, GM_ADDR q, GM_ADDR k, GM_ADDR v, int rows, int blocks) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIV {
        run(x, gamma, tmp, rows, 2 * blocks);
        // Every Cube reads rows from several Vector cores. Finish all writes
        // before releasing the paired Cubes and reusing UB for rotary output.
        SyncAll<true, ready>();
        CrossCoreSetFlag<4, PIPE_MTE2>(6);
        encoder_qkv::run_vec<M>(c, s, q, k, v, rows, blocks);
    }
    if ASCEND_IS_AIC {
        CrossCoreWaitFlag<4, PIPE_MTE2>(6);
        CrossCoreWaitFlag<4, PIPE_MTE2>(22);
        encoder_qkv::run_cube<M>(tmp, w, rows);
    }
}
}  // namespace encoder_norm


extern "C" int flashrt_npu_encoder_norm_qkv(void* stream, uint8_t* x, uint8_t* gamma, uint8_t* tmp,
    uint8_t* w, uint8_t* c, uint8_t* s, uint8_t* q, uint8_t* k, uint8_t* v, int rows) {
    if (!x || !gamma || !tmp || !w || !c || !s || !q || !k || !v || rows < 513 || rows > 1024) return 1;
    encoder_norm::encoder_norm_qkv_950<112><<<30, nullptr, stream>>>(
        x, gamma, tmp, w, c, s, q, k, v, rows, 30);
    return 0;
}
