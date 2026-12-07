#include "cube.h"
#include "partial.h"
#include "merge.h"
#include "ordered.h"

namespace split_fa {
using namespace AscendC;
constexpr SyncAllConfig published = {PIPE_MTE3, PIPE_MTE2};

template<int M, int S>
__global__ __aicore__ void split_attention_950(GM_ADDR q, GM_ADDR k, GM_ADDR v,
                                               GM_ADDR out, GM_ADDR workspace, int length) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIC { cube<M, S>(q, k, v, length); }
    if ASCEND_IS_AIV {
        partial<M, S>(workspace, length);
        SyncAll<true, published>();
        merge<S>(workspace, out, 2 * ((400 + M - 1) / M) * S);
    }
}
}  // namespace split_fa

extern "C" int flashrt_split(void* stream, uint8_t* q, uint8_t* k, uint8_t* v, uint8_t* out,
                             uint8_t* workspace, int length, int splits) {
    if (!q || !k || !v || !out || !workspace || length < 641 || length > 768) return 1;
    using namespace split_fa;
    if (splits == 2) split_attention_950<32, 2><<<26, nullptr, stream>>>(q, k, v, out, workspace, length);
    else if (splits == -2) split_attention_950_ordered<<<26, nullptr, stream>>>(q, k, v, out, workspace, length);
    else if (splits == 3) split_attention_950<48, 3><<<27, nullptr, stream>>>(q, k, v, out, workspace, length);
    else if (splits == 6) split_attention_950<80, 6><<<30, nullptr, stream>>>(q, k, v, out, workspace, length);
    else return 1;
    return 0;
}
