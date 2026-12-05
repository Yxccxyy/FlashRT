// Offline 3510 functional check. Run via simulate.sh with CANN's PV driver.
#include <acl/acl.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" int flashrt_npu_encoder_gu(void*, void*, void*, void*, int, int, int, int, int);
#define CHECK(expr) do { int rc = (expr); if (rc) { \
    std::fprintf(stderr, "%s failed (%d)\n", #expr, rc); return 1; } } while (0)

uint16_t bf(float x) {
    uint32_t b;
    std::memcpy(&b, &x, sizeof(b));
    return (b + 0x7fff + ((b >> 16) & 1)) >> 16;
}
float rounded(float x) {
    uint32_t b = uint32_t(bf(x)) << 16;
    std::memcpy(&x, &b, sizeof(b));
    return x;
}

// Exactly representable products isolate layout, accumulation and rounding.
// Every K panel contributes one term, with a different offset in each row.
int index_k(int r, int p) { return 256 * p + (r * 37 + p * 71) % 256; }
float weight(int j, int k, int part) {
    uint32_t v = (j + 1u) * 2654435761u ^ (k + 3u) * 2246822519u ^ part * 3266489917u;
    return (int((v ^ (v >> 16)) % 31) - 15) / 16.f;
}
int main(int argc, char** argv) {
    if (argc != 5) return 2;
    const int rows = std::atoi(argv[1]), tile = std::atoi(argv[2]);
    const int reuse = std::atoi(argv[3]), early = std::atoi(argv[4]);
    constexpr int N = 16384, K = 2048;
    if (rows < 1 || rows > 899) return 2;
    std::vector<uint16_t> x(rows * K), w(2 * N * K), out((rows + tile) * N, 0x7fc1);
    for (int r = 0; r < rows; ++r)
        for (int p = 0; p < 8; ++p) x[r * K + index_k(r,p)] = bf(1);
    for (int j = 0; j < N; ++j)
        for (int part = 0; part < 2; ++part)
            for (int k = 0; k < K; ++k) {
                int off = ((((j / 256 * 2 + part) * 128 + k / 16) * 256 + j % 256) * 16 + k % 16);
                w[off] = bf(weight(j,k,part));
            }
    CHECK(aclInit(nullptr));
    CHECK(aclrtSetDevice(0));
    aclrtStream stream;
    CHECK(aclrtCreateStream(&stream));
    void* ptr[3];
    std::vector<uint16_t>* host[] = {&x, &w, &out};
    for (int i = 0; i < 3; ++i) {
        size_t bytes = host[i]->size() * sizeof(uint16_t);
        CHECK(aclrtMalloc(&ptr[i], bytes, ACL_MEM_MALLOC_NORMAL_ONLY));
        CHECK(aclrtMemcpy(ptr[i], bytes, host[i]->data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    }
    // Four pairs per core even for one row tile, exercising slot reuse.
    CHECK(flashrt_npu_encoder_gu(stream, ptr[0], ptr[1], ptr[2], rows, tile, 16, reuse, early));
    CHECK(aclrtSynchronizeStream(stream));
    size_t bytes = out.size() * sizeof(uint16_t);
    CHECK(aclrtMemcpy(out.data(), bytes, ptr[2], bytes, ACL_MEMCPY_DEVICE_TO_HOST));
    for (void* p : ptr) CHECK(aclrtFree(p));
    CHECK(aclrtDestroyStream(stream));
    CHECK(aclrtResetDevice(0));
    CHECK(aclFinalize());
    int errors = 0, guard = 0;
    for (int r = 0; r < rows; ++r)
        for (int j = 0; j < N; ++j) {
            float g = 0, u = 0;
            for (int p = 0; p < 8; ++p) {
                g += weight(j,index_k(r,p),0);
                u += weight(j,index_k(r,p),1);
            }
            float z = std::fma(g, float(1.0 / 0.044715), g*g*g) * float(-1.595769121 * 0.044715);
            auto ref = bf(rounded(g / (1.f + std::exp(z))) * u);
            auto got = out[r * N + j];
            if (got != ref && errors++ < 4)
                std::fprintf(stderr, "row=%d col=%d g=%g u=%g expected=%04x got=%04x\n", r,j,g,u,ref,got);
        }
    for (size_t i = rows * N; i < out.size(); ++i) guard += out[i] != 0x7fc1;
    std::printf("rows=%d tile=%d reuse=%d early=%d elements=%d mismatches=%d guard_writes=%d\n",
                rows,tile,reuse,early,rows*N,errors,guard);
    return errors || guard;
}
