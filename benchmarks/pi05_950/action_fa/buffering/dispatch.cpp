#include "kernels/action_fa_950.h"
#include "kernels/action_fa_buffered_950.h"

namespace buffered {
using namespace AscendC;

// A query row never crosses cores. All six KV panels retain the same
// reduction order. With 32 cores, each 16-row Cube tile has 12 or 13 live rows.
template<int Cores, int Slots>
__global__ __aicore__ void buffered_fa_950(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR out, int length) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    constexpr int M = Cores == 13 ? 32 : 16;
    int id = GetBlockIdx();
    if ASCEND_IS_AIV { id /= 2; }
    int first = Cores == 32 ? id * 400 / Cores : id * M;
    int live = Cores == 32 ? (id + 1) * 400 / Cores - first : (400 - first < M ? 400 - first : M);
    if ASCEND_IS_AIC { action_fa::buffered::cube<M, Slots>(q, k, v, first, live); }
    if ASCEND_IS_AIV { action_fa::run_vec<M, 128, Cores == 32>(out, length, first, live); }
}

template<int Cores>
int launch(void* stream, uint8_t* q, uint8_t* k, uint8_t* v, uint8_t* out, int length, int slots) {
    if (slots == 2) buffered_fa_950<Cores, 2><<<Cores, nullptr, stream>>>(q, k, v, out, length);
    else if (slots == 3) buffered_fa_950<Cores, 3><<<Cores, nullptr, stream>>>(q, k, v, out, length);
    else if (slots == 4) buffered_fa_950<Cores, 4><<<Cores, nullptr, stream>>>(q, k, v, out, length);
    else return 1;
    return 0;
}
}  // namespace buffered

// Benchmark only. Both KV allocations contain 768 rows with zero-filled tails.
extern "C" int flashrt_buffered(void* stream, uint8_t* q, uint8_t* k, uint8_t* v, uint8_t* out,
                                int length, int cores, int slots) {
    if (!q || !k || !v || !out || length < 641 || length > 768) return 1;
    if (cores == 13) return buffered::launch<13>(stream, q, k, v, out, length, slots);
    if (cores == 25) return buffered::launch<25>(stream, q, k, v, out, length, slots);
    if (cores == 32) return buffered::launch<32>(stream, q, k, v, out, length, slots);
    return 1;
}
