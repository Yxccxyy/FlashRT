#include "encoder_norm_950.h"

__global__ __aicore__ void encoder_rms_950(GM_ADDR x, GM_ADDR gamma, GM_ADDR out, int rows) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if ASCEND_IS_AIV {
        encoder_norm::run(x, gamma, out, rows, 64);
    }
}

extern "C" int flashrt_npu_encoder_norm(void* stream, uint8_t* x, uint8_t* g, uint8_t* out, int rows) {
    if (!x || !g || !out || rows < 513 || rows > 1024) return 1;
    encoder_rms_950<<<64, nullptr, stream>>>(x, g, out, rows);
    return 0;
}
