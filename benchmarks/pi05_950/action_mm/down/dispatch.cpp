#include "kernels/action_down_950.h"

namespace action_down {
// Keep identical layouts and tile sizes. Only the control version reads M
// and K at runtime. The host validates the same problem for both versions.
template<bool Dynamic>
__global__ __aicore__ void down_cube(GM_ADDR x, GM_ADDR w, GM_ADDR out, int m, int k) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
    if ASCEND_IS_AIC {
        project<1>(x, w, out, Dynamic ? m : 50, Dynamic ? k : 4096);
    }
}

template<bool D>
int launch(void* stream, uint8_t* x, uint8_t* w, uint8_t* tmp, uint8_t* out, int s, int m) {
    switch (s) {
        case 1: down_cube<D><<<32, nullptr, stream>>>(x, w, out, m, 4096); break;
        case 2: down_split<2,D><<<32, nullptr, stream>>>(x, w, tmp, out, m, 4096); break;
        case 4: down_split<4,D><<<32, nullptr, stream>>>(x, w, tmp, out, m, 4096); break;
        case 8: down_split<8,D><<<32, nullptr, stream>>>(x, w, tmp, out, m, 4096); break;
        default: return 1;
    }
    return 0;
}
}  // namespace action_down

extern "C" int flashrt_action_down(void* stream, uint8_t* x, uint8_t* w, uint8_t* tmp,
                                   uint8_t* out, int s, int dynamic, int rows) {
    if (!x || !w || !out || (s != 1 && !tmp) || rows != 50 || (dynamic != 0 && dynamic != 1)) return 1;
    return dynamic ? action_down::launch<true>(stream, x, w, tmp, out, s, rows)
                   : action_down::launch<false>(stream, x, w, tmp, out, s, rows);
}
