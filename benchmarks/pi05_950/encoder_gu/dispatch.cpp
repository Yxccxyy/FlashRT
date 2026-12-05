#include "abi.h"
#include "kernels/encoder_gu_950.h"

namespace encoder_gu {
template<int M>
int launch(void* stream, uint8_t* x, uint8_t* weight, uint8_t* output,
           int rows, int blocks, int reuse, int early) {
#define LAUNCH(R, E) encoder_gu_950<M, R, E><<<blocks, nullptr, stream>>>(x, weight, output, rows, blocks)
    if (reuse) {
        if (early) { LAUNCH(true, true); }
        else       { LAUNCH(true, false); }
    } else {
        if (early) { LAUNCH(false, true); }
        else       { LAUNCH(false, false); }
    }
#undef LAUNCH
    return 0;
}
}  // namespace encoder_gu

extern "C" int flashrt_npu_encoder_gu(void* stream, uint8_t* x, uint8_t* weight, uint8_t* output,
                                     int rows, int tile_m, int blocks, int reuse, int early) {
    if (!x || !weight || !output || rows <= 0 || rows > 2147483647 / 16384 ||
        blocks < 1 || blocks > 32 || (reuse != 0 && reuse != 1) || (early != 0 && early != 1)) {
        return 1;
    }
    switch (tile_m) {
        case 96: return encoder_gu::launch<96>(stream, x, weight, output, rows, blocks, reuse, early);
        case 112: return encoder_gu::launch<112>(stream, x, weight, output, rows, blocks, reuse, early);
        case 128: return encoder_gu::launch<128>(stream, x, weight, output, rows, blocks, reuse, early);
        default: return 1;
    }
}
