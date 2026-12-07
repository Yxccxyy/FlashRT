#include "action_down_950.h"

// The 50-row path retains CANN's eight FP32 partial sums and addition order.
extern "C" int flashrt_npu_action_down(void* stream, uint8_t* x, uint8_t* packed,
                                      uint8_t* partial, uint8_t* output) {
    if (!x || !packed || !partial || !output) return 1;
    action_down::down_split<8, false><<<32, nullptr, stream>>>(x, packed, partial, output, 50, 4096);
    return 0;
}

extern "C" int flashrt_npu_action_down_10(void* stream, uint8_t* x, uint8_t* packed,
                                      uint8_t* partial, uint8_t* output) {
    if (!x || !packed || !partial || !output) return 1;
    action_down::down_split<8, false, 10><<<32, nullptr, stream>>>(x, packed, partial, output, 10, 4096);
    return 0;
}
