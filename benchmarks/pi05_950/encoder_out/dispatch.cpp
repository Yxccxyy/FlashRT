#include "kernels/encoder_projection_950.h"
#include "kernels/encoder_out_950.h"

template<int M, int N>
__global__ __aicore__ void out_only(GM_ADDR x, GM_ADDR w, GM_ADDR out, int rows) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIC {
        encoder_projection::project<M, N, 64, false, 128, 4, 2048>(x, w, out, rows);
    }
}

extern "C" int flashrt_eo(void* stream, uint8_t* x, uint8_t* w, uint8_t* residual,
                           uint8_t* gamma, uint8_t* tmp, uint8_t* norm, uint8_t* updated,
                           int rows, int m, int n, int fused) {
#define JOINT(M,N) encoder_out::encoder_out_950<M,N><<<32,nullptr,stream>>>(x,w,residual,gamma,tmp,norm,updated,rows)
#define RUN(M,N) if (m == M && n == N) { \
    if (fused) { JOINT(M,N); } \
    else out_only<M,N><<<32,nullptr,stream>>>(x,w,tmp,rows); \
    return 0; }
    RUN(112,128)
    RUN(176,128)
    RUN(176,256)
    RUN(192,256)
#undef RUN
#undef JOINT
    return 1;
}
