#include "encoder_gu_950.h"

// Six M tiles for the common 664..668 prefix. All 32 Cube cores get
// twelve Gate/Up pairs. Reuse X across projections and start GELU early.
extern "C" int flashrt_npu_encoder_mlp(void* stream, uint8_t* x, uint8_t* weight,
                                       uint8_t* output, int rows) {
    if (!x || !weight || !output || rows <= 0 || rows > 2147483647 / 16384) {
        return 1;
    }
    constexpr int blocks = 32;
    encoder_gu::encoder_gu_950<112, true, true, 3><<<blocks, nullptr, stream>>>(
        x, weight, output, rows, blocks);
    return 0;
}
