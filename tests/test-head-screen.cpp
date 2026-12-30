#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

static void fail(const char * msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
}

#define CHECK(cond, msg) do { if (!(cond)) { fail(msg); } } while (0)

static void test_sampler_screen_margin() {
    auto make_chain = [](std::initializer_list<llama_sampler *> items) {
        llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
        for (auto * s : items) {
            llama_sampler_chain_add(chain, s);
        }
        return chain;
    };

    float m = 0.0f;

    // 1. Greedy
    {
        llama_sampler * c = make_chain({ llama_sampler_init_greedy() });
        CHECK(llama_sampler_chain_screen_margin(c, &m), "greedy should be screenable");
        CHECK(m <= 0.0f && m >= -1e-3f, "greedy margin should be ~0");
        llama_sampler_free(c);
    }

    // 2. Prod NemoChonk chain: top_k(0), top_p(1.0), min_p(0.005, 1), temp_ext(1.0, 0, 1), dist
    {
        llama_sampler * c = make_chain({
            llama_sampler_init_penalties(1000, 64, 1.0f, 0.0f, 0.0f),
            llama_sampler_init_top_k(0),
            llama_sampler_init_top_p(1.0f, 1),
            llama_sampler_init_typical(1.0f, 1),
            llama_sampler_init_min_p(0.005f, 1),
            llama_sampler_init_temp_ext(1.0f, 0.0f, 1.0f),
            llama_sampler_init_dist(42),
        });
        CHECK(llama_sampler_chain_screen_margin(c, &m), "prod min_p=0.005 chain should be screenable");
        const float expected = std::log(0.005f) - 1e-3f;
        CHECK(std::fabs(m - expected) < 1e-4f, "prod min_p margin mismatch");
        llama_sampler_free(c);
    }

    // 3. Temp before min_p vs min_p before temp
    {
        llama_sampler * c1 = make_chain({
            llama_sampler_init_temp(0.7f),
            llama_sampler_init_min_p(0.05f, 1),
            llama_sampler_init_dist(42),
        });
        CHECK(llama_sampler_chain_screen_margin(c1, &m), "temp->min_p should be screenable");
        CHECK(std::fabs(m - (0.7f * std::log(0.05f) - 1e-3f)) < 1e-4f, "temp->min_p margin mismatch");
        llama_sampler_free(c1);

        llama_sampler * c2 = make_chain({
            llama_sampler_init_min_p(0.05f, 1),
            llama_sampler_init_temp(0.7f),
            llama_sampler_init_dist(42),
        });
        CHECK(llama_sampler_chain_screen_margin(c2, &m), "min_p->temp should be screenable");
        CHECK(std::fabs(m - (std::log(0.05f) - 1e-3f)) < 1e-4f, "min_p->temp margin mismatch");
        llama_sampler_free(c2);
    }

    // 4. Temp == 0 -> greedy
    {
        llama_sampler * c = make_chain({
            llama_sampler_init_temp_ext(0.0f, 0.0f, 1.0f),
            llama_sampler_init_dist(42),
        });
        CHECK(llama_sampler_chain_screen_margin(c, &m), "temp=0 should be screenable");
        CHECK(m <= 0.0f && m >= -1e-3f, "temp=0 margin should be ~0");
        llama_sampler_free(c);
    }

    // 5. Unsafe chains must return false
    {
        llama_sampler * c_top_p = make_chain({ llama_sampler_init_top_p(0.95f, 1), llama_sampler_init_min_p(0.05f, 1), llama_sampler_init_dist(1) });
        CHECK(!llama_sampler_chain_screen_margin(c_top_p, &m), "top_p<1 must not be screenable");
        llama_sampler_free(c_top_p);

        llama_sampler * c_top_k = make_chain({ llama_sampler_init_top_k(40), llama_sampler_init_min_p(0.05f, 1), llama_sampler_init_dist(1) });
        CHECK(!llama_sampler_chain_screen_margin(c_top_k, &m), "top_k>1 must not be screenable");
        llama_sampler_free(c_top_k);

        llama_sampler * c_minkeep = make_chain({ llama_sampler_init_min_p(0.05f, 2), llama_sampler_init_dist(1) });
        CHECK(!llama_sampler_chain_screen_margin(c_minkeep, &m), "min_keep>1 must not be screenable");
        llama_sampler_free(c_minkeep);

        llama_sampler * c_pen = make_chain({ llama_sampler_init_penalties(1000, 64, 1.1f, 0.0f, 0.0f), llama_sampler_init_min_p(0.05f, 1), llama_sampler_init_dist(1) });
        CHECK(!llama_sampler_chain_screen_margin(c_pen, &m), "active repeat penalty must not be screenable");
        llama_sampler_free(c_pen);

        llama_sampler * c_dyn = make_chain({ llama_sampler_init_temp_ext(0.8f, 0.2f, 1.0f), llama_sampler_init_min_p(0.05f, 1), llama_sampler_init_dist(1) });
        CHECK(!llama_sampler_chain_screen_margin(c_dyn, &m), "dynatemp must not be screenable");
        llama_sampler_free(c_dyn);

        llama_sampler * c_unbounded = make_chain({ llama_sampler_init_temp(1.0f), llama_sampler_init_dist(1) });
        CHECK(!llama_sampler_chain_screen_margin(c_unbounded, &m), "unbounded dist must not be screenable");
        llama_sampler_free(c_unbounded);
    }

    std::printf("PASS: test_sampler_screen_margin\n");
}

static void run_head_screen_case(
        ggml_backend_t backend,
        ggml_type      wtype,
        int            n,
        int            k,
        int            rows,
        float          margin,
        uint32_t       seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.05f);

    std::vector<float> h_w_f32((size_t) n * k);
    for (float & v : h_w_f32) {
        v = nd(rng);
    }
    // Add a shared mean direction + massive activation column 2953 to stress rotation/preconditioning
    for (int r = 0; r < n; ++r) {
        h_w_f32[(size_t) r * k + 0] += 0.15f;
        h_w_f32[(size_t) r * k + 2953] *= 6.0f;
    }

    std::vector<float> h_x((size_t) rows * k);
    for (float & v : h_x) {
        v = nd(rng) * 4.0f;
    }
    for (int t = 0; t < rows; ++t) {
        h_x[(size_t) t * k + 2953] = 3.5f * (t % 2 == 0 ? 1.0f : -1.0f);
        // Plant distinct sharp high-logit rows per token so l_max is well separated from bulk
        const int peak_row = (t * 373 + 17) % n;
        for (int c = 0; c < k; ++c) {
            h_w_f32[(size_t) peak_row * k + c] += 0.025f * h_x[(size_t) t * k + c];
        }
        const int near_row = (peak_row + 1024) % n;
        for (int c = 0; c < k; ++c) {
            h_w_f32[(size_t) near_row * k + c] += 0.018f * h_x[(size_t) t * k + c];
        }
    }

    const size_t w_bytes = ggml_row_size(wtype, k) * (size_t) n;
    std::vector<uint8_t> h_w_q(w_bytes);
    ggml_quantize_chunk(wtype, h_w_f32.data(), h_w_q.data(), 0, n, k, nullptr);

    // Build exact F32 reference logits by dequantizing the quantized weights directly (no Q8_K input quant noise)
    std::vector<float> h_ref((size_t) rows * n);
    {
        const auto * traits = ggml_get_type_traits(wtype);
        const size_t row_bytes = ggml_row_size(wtype, k);
        std::vector<float> w_row(k);
        for (int r = 0; r < n; ++r) {
            traits->to_float(h_w_q.data() + (size_t) r * row_bytes, w_row.data(), k);
            for (int t = 0; t < rows; ++t) {
                const float * xp = h_x.data() + (size_t) t * k;
                double acc = 0.0;
                for (int c = 0; c < k; ++c) {
                    acc += (double) w_row[c] * (double) xp[c];
                }
                h_ref[(size_t) t * n + r] = (float) acc;
            }
        }
    }

    // Run GPU screened MUL_MAT (op_params[1] = 2, op_params[2] = margin)
    // Note: keep a fresh backend per distinct weight matrix since head_screen caches by (src0->data, src0->buffer).
    std::vector<float> h_gpu((size_t) rows * n);
    {
        ggml_init_params ip = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * tw = ggml_new_tensor_2d(ctx, wtype, k, n);
        ggml_tensor * tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, rows);
        ggml_tensor * ty = ggml_mul_mat(ctx, tw, tx);
        ty->op_params[1] = 2;
        std::memcpy(&ty->op_params[2], &margin, sizeof(float));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, ty);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(tw, h_w_q.data(), 0, w_bytes);
        ggml_backend_tensor_set(tx, h_x.data(), 0, h_x.size() * sizeof(float));
        ggml_backend_graph_compute(backend, gf);
        ggml_backend_tensor_get(ty, h_gpu.data(), 0, h_gpu.size() * sizeof(float));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    double max_err = 0.0;
    size_t total_kept = 0;
    for (int t = 0; t < rows; ++t) {
        const float * ref = h_ref.data() + (size_t) t * n;
        const float * gpu = h_gpu.data() + (size_t) t * n;

        float ref_max = -INFINITY;
        int   ref_arg = -1;
        for (int r = 0; r < n; ++r) {
            if (ref[r] > ref_max) {
                ref_max = ref[r];
                ref_arg = r;
            }
        }

        float gpu_max = -INFINITY;
        int   gpu_arg = -1;
        size_t kept = 0;
        for (int r = 0; r < n; ++r) {
            if (gpu[r] > -INFINITY) {
                kept++;
                const double err = std::fabs((double) gpu[r] - (double) ref[r]);
                if (err > max_err) {
                    max_err = err;
                }
                if (err > 1e-4) {
                    std::fprintf(stderr, "FAIL: [%s n=%d rows=%d m=%.2f t=%d r=%d] gpu=%.6f ref=%.6f err=%.6f\n",
                        ggml_type_name(wtype), n, rows, margin, t, r, gpu[r], ref[r], err);
                    std::exit(1);
                }
                if (gpu[r] > gpu_max) {
                    gpu_max = gpu[r];
                    gpu_arg = r;
                }
            } else {
                // Pruned row MUST be strictly below ref_max + margin (allow tiny 1e-3 float slack)
                if (ref[r] > ref_max + margin + 1e-3f) {
                    std::fprintf(stderr, "FAIL: missed surviving row! [%s n=%d rows=%d m=%.2f t=%d r=%d] ref=%.6f ref_max=%.6f thresh=%.6f\n",
                        ggml_type_name(wtype), n, rows, margin, t, r, ref[r], ref_max, ref_max + margin);
                    std::exit(1);
                }
            }
        }
        if (gpu_arg != ref_arg) {
            std::fprintf(stderr, "FAIL: argmax mismatch [%s n=%d rows=%d m=%.2f t=%d] gpu_arg=%d (%.6f) ref_arg=%d (%.6f)\n",
                ggml_type_name(wtype), n, rows, margin, t, gpu_arg, gpu_max, ref_arg, ref_max);
            std::exit(1);
        }
        total_kept += kept;
    }

    const double kept_pct = 100.0 * (double) total_kept / ((double) rows * n);
    std::printf("  [%s n=%d rows=%2d margin=%6.2f] OK  max_err=%.2e  kept=%.2f%%\n",
        ggml_type_name(wtype), n, rows, margin, max_err, kept_pct);
    CHECK(total_kept < (size_t) rows * (size_t) n, "expected screening to prune rows");
}

static void run_wide_argsort_case(ggml_backend_t backend, int ncols, int nrows) {
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> ud(-100.0f, 100.0f);
    std::vector<float> h_x((size_t) nrows * ncols);
    for (float & v : h_x) {
        v = ud(rng);
    }

    ggml_init_params ip = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ncols, nrows);
    ggml_tensor * ty = ggml_argsort(ctx, tx, GGML_SORT_ORDER_DESC);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, ty);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(tx, h_x.data(), 0, h_x.size() * sizeof(float));
    ggml_backend_graph_compute(backend, gf);

    std::vector<int32_t> h_idx((size_t) nrows * ncols);
    ggml_backend_tensor_get(ty, h_idx.data(), 0, h_idx.size() * sizeof(int32_t));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);

    for (int r = 0; r < nrows; ++r) {
        const float * x = h_x.data() + (size_t) r * ncols;
        const int32_t * idx = h_idx.data() + (size_t) r * ncols;
        std::vector<uint8_t> seen(ncols, 0);
        for (int c = 0; c < ncols; ++c) {
            CHECK(idx[c] >= 0 && idx[c] < ncols, "argsort index out of bounds");
            CHECK(!seen[idx[c]], "argsort duplicate index");
            seen[idx[c]] = 1;
            if (c > 0) {
                CHECK(x[idx[c - 1]] >= x[idx[c]], "argsort order violation");
            }
        }
    }
    std::printf("  [ARGSORT DESC ncols=%d nrows=%d] OK\n", ncols, nrows);
}

static void run_draft_head_case(
        ggml_backend_t backend,
        ggml_type      wtype,
        int            n,
        int            k,
        int            rows,
        uint32_t       seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.05f);

    std::vector<float> h_w_f32((size_t) n * k);
    for (float & v : h_w_f32) {
        v = nd(rng);
    }
    std::vector<float> h_x((size_t) rows * k);
    for (float & v : h_x) {
        v = nd(rng) * 4.0f;
    }
    // Plant strong peaks in low-ID BPE range [0..511] (worst case without SignRow interleaving)
    for (int t = 0; t < rows; ++t) {
        const int peak_row = t * 17 + 5;
        for (int c = 0; c < k; ++c) {
            h_w_f32[(size_t) peak_row * k + c] += 0.03f * h_x[(size_t) t * k + c];
        }
    }

    const size_t w_bytes = ggml_row_size(wtype, k) * (size_t) n;
    std::vector<uint8_t> h_w_q(w_bytes);
    ggml_quantize_chunk(wtype, h_w_f32.data(), h_w_q.data(), 0, n, k, nullptr);

    std::vector<float> h_gpu((size_t) rows * n);
    {
        ggml_init_params ip = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * tw = ggml_new_tensor_2d(ctx, wtype, k, n);
        ggml_tensor * tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, rows);
        ggml_tensor * ty = ggml_mul_mat(ctx, tw, tx);
        ty->op_params[1] = 1; // draft-head SignRow shortlist
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, ty);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(tw, h_w_q.data(), 0, w_bytes);
        ggml_backend_tensor_set(tx, h_x.data(), 0, h_x.size() * sizeof(float));
        ggml_backend_graph_compute(backend, gf);
        ggml_backend_tensor_get(ty, h_gpu.data(), 0, h_gpu.size() * sizeof(float));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    const auto * traits = ggml_get_type_traits(wtype);
    const size_t row_bytes = ggml_row_size(wtype, k);
    std::vector<float> w_row(k);
    double max_err = 0.0;
    for (int t = 0; t < rows; ++t) {
        const float * gpu = h_gpu.data() + (size_t) t * n;
        const int peak_row = t * 17 + 5;
        int gpu_arg = -1;
        float gpu_max = -INFINITY;
        int kept = 0;
        for (int r = 0; r < n; ++r) {
            if (gpu[r] > -INFINITY) {
                kept++;
                if (gpu[r] > gpu_max) {
                    gpu_max = gpu[r];
                    gpu_arg = r;
                }
            }
        }
        CHECK(gpu_arg == peak_row, "draft-head SignRow missed planted low-ID peak");
        CHECK(kept == (n / 2048) * 16, "draft-head kept count mismatch");
        traits->to_float(h_w_q.data() + (size_t) peak_row * row_bytes, w_row.data(), k);
        double ref = 0.0;
        const float * xp = h_x.data() + (size_t) t * k;
        for (int c = 0; c < k; ++c) {
            ref += (double) w_row[c] * (double) xp[c];
        }
        const double err = std::fabs((double) gpu_max - ref);
        max_err = std::max(max_err, err);
        CHECK(err < 1e-4, "draft-head exact logit error too high");
    }
    std::printf("  [draft-head %s n=%d rows=%d] OK  max_err=%.2e\n", ggml_type_name(wtype), n, rows, max_err);
}

int main() {
    test_sampler_screen_margin();

    const size_t n_dev = ggml_backend_dev_count();
    int tested_gpus = 0;
    for (size_t i = 0; i < n_dev; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto dtype = ggml_backend_dev_type(dev);
        if (dtype != GGML_BACKEND_DEVICE_TYPE_GPU && dtype != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            continue;
        }
        const char * name = ggml_backend_dev_name(dev);
        std::printf("Testing GPU device %zu: %s (%s)\n", i, name, ggml_backend_dev_description(dev));
        for (ggml_type wt : { GGML_TYPE_Q6_K, GGML_TYPE_Q8_0 }) {
            for (int rows : { 1, 2, 4, 8, 16 }) {
                for (float margin : { 0.0f, -4.61f, -5.30f }) {
                    ggml_backend_t gpu_case = ggml_backend_dev_init(dev, nullptr);
                    CHECK(gpu_case != nullptr, "gpu backend init failed");
                    run_head_screen_case(gpu_case, wt, 8192, 3072, rows, margin, 100 + rows * 7 + (int) wt);
                    ggml_backend_free(gpu_case);
                }
            }
            ggml_backend_t gpu_dh = ggml_backend_dev_init(dev, nullptr);
            CHECK(gpu_dh != nullptr, "gpu backend init failed");
            run_draft_head_case(gpu_dh, wt, 65536, 3072, 2, 999 + (int) wt);
            ggml_backend_free(gpu_dh);
        }

        // Wide-row global memory argsort (> shared memory size)
        ggml_backend_t gpu = ggml_backend_dev_init(dev, nullptr);
        CHECK(gpu != nullptr, "gpu backend init failed");
        run_wide_argsort_case(gpu, 32768, 2);

        ggml_backend_free(gpu);
        tested_gpus++;
    }

    if (tested_gpus == 0) {
        std::printf("SKIP: no GPU devices found\n");
        return 77;
    }
    std::printf("ALL PASSED (%d GPU device(s))\n", tested_gpus);
    return 0;
}
