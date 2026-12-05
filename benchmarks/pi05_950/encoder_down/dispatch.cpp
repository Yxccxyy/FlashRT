#include "kernels/encoder_down_950.h"

template<int M, int N, int Inner, int Panel, int Slots>
__global__ __aicore__ void down_only(GM_ADDR x, GM_ADDR w, GM_ADDR out, int rows) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIC {
        encoder_projection::project<M, N, Inner, false, Panel, Slots, 16384>(x, w, out, rows);
    }
}

extern "C" int flashrt_ed(void* stream, uint8_t* x, uint8_t* w, uint8_t* residual, uint8_t* out,
                         int rows, int m, int n, int inner, int fused, int panel, int slots) {
#define RUN(M,N,I,P,S) if (m == M && n == N && inner == I && panel == P && slots == S) { \
    if (fused) encoder_down::encoder_down_950<M,N,I,P,S><<<32,nullptr,stream>>>(x,w,residual,out,rows); \
    else down_only<M,N,I,P,S><<<32,nullptr,stream>>>(x,w,out,rows); \
    return 0; }
    RUN(112,128,128,256,2)
    RUN(112,128,64,256,2)
    RUN(176,128,64,256,2)
    RUN(176,256,64,256,2)
    RUN(112,256,64,256,2)
    RUN(224,64,64,256,2)
    RUN(144,256,64,256,2)
    RUN(192,256,64,256,2)
    RUN(176,256,64,128,2)
    RUN(176,256,64,128,4)
#undef RUN
    return 1;
}
