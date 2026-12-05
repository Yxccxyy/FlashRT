#include "encoder_down_950.h"

namespace encoder_down {
template<int M>
inline void launch(void* stream, uint8_t* x, uint8_t* w, uint8_t* residual, uint8_t* out, int rows) {
    encoder_down_950<M, 256, 64, 128, 4><<<32, nullptr, stream>>>(x, w, residual, out, rows);
}
}  // namespace encoder_down

extern "C" int flashrt_npu_encoder_down(void* stream, uint8_t* x, uint8_t* w,
                                       uint8_t* residual, uint8_t* out, int rows) {
    if (!x || !w || !residual || !out || rows < 513 || rows > 1024) return 1;
    // Eight column tiles times four row tiles fill all 32 Cube cores.
    // Round the row tile up to a multiple of 16 for two or three views.
    using encoder_down::launch;
    if (rows <= 576) launch<144>(stream, x, w, residual, out, rows);
    else if (rows <= 640) launch<160>(stream, x, w, residual, out, rows);
    else if (rows <= 704) launch<176>(stream, x, w, residual, out, rows);
    else if (rows <= 768) launch<192>(stream, x, w, residual, out, rows);
    else if (rows <= 832) launch<208>(stream, x, w, residual, out, rows);
    else if (rows <= 896) launch<224>(stream, x, w, residual, out, rows);
    else if (rows <= 960) launch<240>(stream, x, w, residual, out, rows);
    else launch<256>(stream, x, w, residual, out, rows);
    return 0;
}
