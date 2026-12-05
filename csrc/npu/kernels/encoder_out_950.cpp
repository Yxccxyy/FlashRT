#include "encoder_out_950.h"

extern "C" int flashrt_npu_encoder_out(void* stream, uint8_t* x, uint8_t* w, uint8_t* residual,
                                       uint8_t* gamma, uint8_t* tmp, uint8_t* norm,
                                       uint8_t* updated, int rows) {
    if (!x || !w || !residual || !gamma || !tmp || !norm || !updated || rows < 513 || rows > 1024)
        return 1;
    // Eight column blocks and four row blocks give every Cube one tile.
#define RUN(M) case M: encoder_out::encoder_out_950<M, 256><<<32, nullptr, stream>>>( \
        x, w, residual, gamma, tmp, norm, updated, rows); break
    switch (((rows + 63) / 64) * 16) {
        RUN(144);
        RUN(160);
        RUN(176);
        RUN(192);
        RUN(208);
        RUN(224);
        RUN(240);
        RUN(256);
        default: return 1;
    }
#undef RUN
    return 0;
}
