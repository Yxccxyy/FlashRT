#include "kernels/action_ada_gu_950.h"

extern "C" int flashrt_ada_gu(void* stream, uint8_t* residual, uint8_t* branch, uint8_t* gate,
                              uint8_t* gamma, uint8_t* shift, uint8_t* packed, uint8_t* norm,
                              uint8_t* updated, uint8_t* hidden, int slots, int preload) {
#define RUN(S, P) if (slots == S && preload == P) { \
    action_ada::action_ada_gu_950<S, P><<<32, nullptr, stream>>>( \
        residual, branch, gate, gamma, shift, packed, norm, updated, hidden); \
    return 0; \
}
    RUN(4, 0)
    RUN(4, 1)
    RUN(4, 2)
    RUN(4, 3)
    RUN(4, 4)
    RUN(6, 0)
    RUN(6, 1)
    RUN(6, 2)
    RUN(6, 3)
    RUN(6, 4)
    RUN(6, 5)
    RUN(6, 6)
#undef RUN
    return 1;
}
