#include "kernels/encoder_gu_950.h"
#include "kernels/encoder_down_950.h"

template<int Layout>
__global__ __aicore__ void layout_gu_950(GM_ADDR x, GM_ADDR w, GM_ADDR y, int rows) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    encoder_gu::run<112, true, true, 3, false, Layout>(x, w, y, rows, 32);
}

template<int M, int Layout>
__global__ __aicore__ void layout_down_950(GM_ADDR x, GM_ADDR w, GM_ADDR skip, GM_ADDR y, int rows) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    encoder_down::run<M, 256, 64, 128, 4, Layout>(x, w, skip, y, rows);
}

extern "C" int layout_gu(void* stream, uint8_t* x, uint8_t* w, uint8_t* y, int rows, int layout) {
    if (rows < 513 || rows > 768) return 1;
#define GU(L) case L: layout_gu_950<L><<<32, nullptr, stream>>>(x,w,y,rows); return 0
    switch (layout) { GU(0); GU(128); GU(256); GU(16); GU(-16); default: return 1; }
#undef GU
}

template<int M>
int down(void* stream, uint8_t* x, uint8_t* w, uint8_t* skip, uint8_t* y, int rows, int layout) {
#define DOWN(L) case L: layout_down_950<M,L><<<32, nullptr, stream>>>(x,w,skip,y,rows); return 0
    switch (layout) { DOWN(0); DOWN(128); DOWN(256); DOWN(16); DOWN(-16); default: return 1; }
#undef DOWN
}

extern "C" int layout_down(void* stream, uint8_t* x, uint8_t* w, uint8_t* skip, uint8_t* y,
                           int rows, int layout) {
    if (rows < 513 || rows > 768) return 1;
#define RUN(M) down<M>(stream,x,w,skip,y,rows,layout)
    if (rows <= 576) return RUN(144);
    if (rows <= 640) return RUN(160);
    if (rows <= 704) return RUN(176);
    return RUN(192);
#undef RUN
}
