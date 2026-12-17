#include "ggml.h"
#include "../src/models/ple-prefetch.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(_WIN32)
#define PLE_SET_ENV(name, value) _putenv_s(name, value)
#else
#define PLE_SET_ENV(name, value) setenv(name, value, 1)
#endif

static bool same(const llama_ple::out_t & a, const llama_ple::out_t & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) {
            return false;
        }
    }
    return true;
}

int main() {
    constexpr int64_t hd = 8;
    constexpr int64_t n_rows = 6;

    ggml_init_params params { 1u << 20, nullptr, false };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, hd, n_rows);

    std::vector<ggml_fp16_t> raw(n_rows*hd);
    for (size_t i = 0; i < raw.size(); ++i) {
        raw[i] = ggml_fp32_to_fp16(0.25f*(float) (i + 1));
    }
    memcpy(w->data, raw.data(), raw.size()*sizeof(raw[0]));

    const llama_ple::rows_t idx = {1, 1, 4, 0, 4, 1, 5, 2, 5, 3};
    llama_ple::out_t expected;
    for (const int32_t row : idx) {
        for (int64_t j = 0; j < hd; ++j) {
            expected.push_back(ggml_fp16_to_fp32(raw[row*hd + j]));
        }
    }

    bool ok = true;

    llama_ple::drop(nullptr);
    PLE_SET_ENV("LLAMA_PLE_ROW_CACHE", "0");
    llama_ple::out_t off1, off2;
    llama_ple::gather(w, hd, idx, off1);
    llama_ple::gather(w, hd, idx, off2);
    ok = ok && same(off1, expected) && same(off2, expected);

    PLE_SET_ENV("LLAMA_PLE_ROW_CACHE", "1");
    llama_ple::drop(nullptr);
    llama_ple::out_t on1, on2;
    llama_ple::gather(w, hd, idx, on1);
    // the table is immutable in a model; changing it here shows that the second gather read the cache
    for (auto & v : raw) {
        v = ggml_fp32_to_fp16(99.0f);
    }
    memcpy(w->data, raw.data(), raw.size()*sizeof(raw[0]));
    llama_ple::gather(w, hd, idx, on2);
    ok = ok && same(on1, expected) && same(on2, expected);
    llama_ple::drop(nullptr);

    ggml_free(ctx);

    if (!ok) {
        fprintf(stderr, "ple gather produced different rows with duplicates and cache enabled\n");
        return 1;
    }
    return 0;
}
