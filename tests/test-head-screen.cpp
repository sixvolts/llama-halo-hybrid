#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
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
        ty->op_params[1] = GGML_HINT_HEAD_SCREEN;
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
    // Plant strong peaks in low-ID BPE range [0..511] (worst case without wave-interleaving)
    for (int t = 0; t < rows; ++t) {
        const int peak_row = t * 17 + 5;
        for (int c = 0; c < k; ++c) {
            h_w_f32[(size_t) peak_row * k + c] += 0.05f * h_x[(size_t) t * k + c];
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
        ty->op_params[1] = GGML_HINT_DRAFT_HEAD;
        if (k >= 5120 && rows > 16) {
            ty->op_params[2] = 128; // exercises kR=16 wide kernel with 4096-dim cap
        }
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
        if (gpu_arg != peak_row) {
            traits->to_float(h_w_q.data() + (size_t) peak_row * row_bytes, w_row.data(), k);
            double ref_peak = 0.0, ref_gpu = 0.0;
            const float * xp = h_x.data() + (size_t) t * k;
            for (int c = 0; c < k; ++c) ref_peak += (double) w_row[c] * (double) xp[c];
            if (gpu_arg >= 0) {
                traits->to_float(h_w_q.data() + (size_t) gpu_arg * row_bytes, w_row.data(), k);
                for (int c = 0; c < k; ++c) ref_gpu += (double) w_row[c] * (double) xp[c];
            }
            std::fprintf(stderr, "FAIL: draft-head [%s n=%d k=%d rows=%d t=%d] peak_row=%d (gpu=%.4f ref=%.4f) vs gpu_arg=%d (gpu=%.4f ref=%.4f)\n",
                ggml_type_name(wtype), n, k, rows, t, peak_row, gpu[peak_row], ref_peak, gpu_arg, gpu_max, ref_gpu);
            std::exit(1);
        }
        const int expected_kept = ((n + 255) / 256) * 2;
        CHECK(kept == expected_kept, "draft-head kept count mismatch");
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
    std::printf("  [draft-head %s n=%d k=%d rows=%d] OK  max_err=%.2e\n", ggml_type_name(wtype), n, k, rows, max_err);
}

// Regression test: CPU backend must NOT misdispatch GGML_HINT_DRAFT_HEAD / GGML_HINT_HEAD_SCREEN as FWHT.
static void test_cpu_hint_safety() {
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    CHECK(cpu_dev != nullptr, "cpu device not found");
    ggml_backend_t cpu = ggml_backend_dev_init(cpu_dev, nullptr);
    CHECK(cpu != nullptr, "cpu backend init failed");
    for (int k : { 3072, 4096 }) {
        for (int hint : { (int) GGML_HINT_DRAFT_HEAD, (int) GGML_HINT_HEAD_SCREEN }) {
            const int n = 64;
            std::mt19937 rng(700 + k + hint);
            std::normal_distribution<float> nd(0.0f, 0.05f);
            std::vector<float> h_wf((size_t) n * k);
            for (float & v : h_wf) v = nd(rng);
            std::vector<float> h_x(k);
            for (float & v : h_x) v = nd(rng);
            std::vector<uint8_t> h_wq(ggml_row_size(GGML_TYPE_Q6_K, k) * n);
            ggml_quantize_chunk(GGML_TYPE_Q6_K, h_wf.data(), h_wq.data(), 0, n, k, nullptr);

            auto run_cpu = [&](int h) {
                ggml_init_params ip = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true };
                ggml_context * ctx = ggml_init(ip);
                ggml_tensor * tw = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, k, n);
                ggml_tensor * tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, 1);
                ggml_tensor * ty = ggml_mul_mat(ctx, tw, tx);
                ty->op_params[1] = h;
                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, ty);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
                ggml_backend_tensor_set(tw, h_wq.data(), 0, h_wq.size());
                ggml_backend_tensor_set(tx, h_x.data(), 0, h_x.size() * sizeof(float));
                ggml_backend_graph_compute(cpu, gf);
                std::vector<float> out(n);
                ggml_backend_tensor_get(ty, out.data(), 0, out.size() * sizeof(float));
                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return out;
            };
            auto ref = run_cpu(GGML_HINT_NONE);
            auto got = run_cpu(hint);
            for (int r = 0; r < n; ++r) {
                CHECK(std::fabs(ref[r] - got[r]) < 1e-4f, "CPU hint fallback mismatch");
            }
        }
    }
    ggml_backend_free(cpu);
    std::printf("  [cpu hint safety (k=3072,4096)] OK\n");
}

// Regression test: fused DFlash2 compact draft-head + register top-K ({MUL_MAT, RESHAPE, TOP_K, GET_ROWS})
// + sibling MUL_MAT sharing src1 (gemv-group / gemv-hoist exclusion).
static void run_draft_head_fused_topk_case(
        ggml_backend_t backend,
        ggml_type      wtype,
        int            n,
        int            k,
        int            rows,
        int            top_k,
        int            op_max_words,
        uint32_t       seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.04f);

    std::vector<float> h_wf((size_t) n * k);
    for (float & v : h_wf) v = nd(rng);
    std::vector<float> h_x((size_t) rows * k);
    for (float & v : h_x) v = nd(rng) * 4.0f;

    // Plant top_k strong distinct peaks per query row
    for (int t = 0; t < rows; ++t) {
        for (int j = 0; j < top_k; ++j) {
            const int row = (t * 257 + j * 13 + 7) % n;
            const float s = 0.08f - j * 0.002f;
            for (int c = 0; c < k; ++c) {
                h_wf[(size_t) row * k + c] += s * h_x[(size_t) t * k + c];
            }
        }
    }
    std::vector<uint8_t> h_wq(ggml_row_size(wtype, k) * (size_t) n);
    ggml_quantize_chunk(wtype, h_wf.data(), h_wq.data(), 0, n, k, nullptr);

    // Sibling projection weight (like DFlash2 selector_hidden) sharing tx
    const int n_sib = 256;
    std::vector<float> h_sib_f((size_t) n_sib * k);
    for (float & v : h_sib_f) v = nd(rng);
    std::vector<uint8_t> h_sib_q(ggml_row_size(GGML_TYPE_Q4_K, k) * (size_t) n_sib);
    ggml_quantize_chunk(GGML_TYPE_Q4_K, h_sib_f.data(), h_sib_q.data(), 0, n_sib, k, nullptr);

    auto run_graph = [&](int hint, std::vector<int32_t> & out_ids, std::vector<float> & out_vals, std::vector<float> & out_sib) {
        ggml_init_params ip = { ggml_tensor_overhead() * 24 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * tw   = ggml_new_tensor_2d(ctx, wtype, k, n);
        ggml_tensor * tsib = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, k, n_sib);
        ggml_tensor * tx   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, rows);
        ggml_tensor * lg   = ggml_mul_mat(ctx, tw, tx);
        lg->op_params[1] = hint;
        lg->op_params[2] = op_max_words;
        ggml_tensor * cand = ggml_top_k(ctx, lg, top_k);
        ggml_tensor * rsh  = ggml_reshape_3d(ctx, lg, 1, n, rows);
        ggml_tensor * gr   = ggml_get_rows(ctx, rsh, cand);
        ggml_tensor * sib  = ggml_mul_mat(ctx, tsib, tx);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, gr);
        ggml_build_forward_expand(gf, sib);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(tw, h_wq.data(), 0, h_wq.size());
        ggml_backend_tensor_set(tsib, h_sib_q.data(), 0, h_sib_q.size());
        ggml_backend_tensor_set(tx, h_x.data(), 0, h_x.size() * sizeof(float));
        ggml_backend_graph_compute(backend, gf);
        out_ids.resize((size_t) rows * top_k);
        out_vals.resize((size_t) rows * top_k);
        out_sib.resize((size_t) rows * n_sib);
        ggml_backend_tensor_get(cand, out_ids.data(), 0, out_ids.size() * sizeof(int32_t));
        ggml_backend_tensor_get(gr, out_vals.data(), 0, out_vals.size() * sizeof(float));
        ggml_backend_tensor_get(sib, out_sib.data(), 0, out_sib.size() * sizeof(float));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    };

    std::vector<int32_t> ref_ids, got_ids;
    std::vector<float> ref_vals, got_vals, ref_sib, got_sib;
    run_graph(GGML_HINT_NONE, ref_ids, ref_vals, ref_sib);
    run_graph(GGML_HINT_DRAFT_HEAD, got_ids, got_vals, got_sib);

    const auto * traits = ggml_get_type_traits(wtype);
    const size_t row_bytes = ggml_row_size(wtype, k);
    std::vector<float> w_row(k);
    double max_val_err = 0.0;
    for (int t = 0; t < rows; ++t) {
        CHECK(got_ids[t * top_k] == ref_ids[t * top_k], "fused topk top-1 id mismatch");
        std::vector<int32_t> s_got(got_ids.begin() + t * top_k, got_ids.begin() + (t + 1) * top_k);
        std::vector<int32_t> s_ref(ref_ids.begin() + t * top_k, ref_ids.begin() + (t + 1) * top_k);
        std::sort(s_got.begin(), s_got.end());
        std::sort(s_ref.begin(), s_ref.end());
        CHECK(s_got == s_ref, "fused topk candidate set mismatch");
        const float * xp = h_x.data() + (size_t) t * k;
        for (int j = 0; j < top_k; ++j) {
            if (j > 0) {
                CHECK(got_vals[t * top_k + j - 1] > got_vals[t * top_k + j] ||
                      (got_vals[t * top_k + j - 1] == got_vals[t * top_k + j] &&
                       got_ids[t * top_k + j - 1] < got_ids[t * top_k + j]),
                      "fused topk not strictly sorted");
            }
            const int row = got_ids[t * top_k + j];
            traits->to_float(h_wq.data() + (size_t) row * row_bytes, w_row.data(), k);
            double exact = 0.0;
            for (int c = 0; c < k; ++c) {
                exact += (double) w_row[c] * (double) xp[c];
            }
            max_val_err = std::max(max_val_err, std::fabs((double) got_vals[t * top_k + j] - exact));
        }
    }
    CHECK(max_val_err < 1e-4, "fused topk exact logit error too high");
    for (size_t i = 0; i < ref_sib.size(); ++i) {
        CHECK(std::fabs(ref_sib[i] - got_sib[i]) < 1e-3f, "sibling MUL_MAT mismatch");
    }
    std::printf("  [draft-head fused-topk %s n=%d k=%d rows=%2d topk=%d maxw=%d] OK  max_err=%.2e\n",
        ggml_type_name(wtype), n, k, rows, top_k, op_max_words, max_val_err);
}

// Regression test: NaN / zero / extreme-scale input rows must not produce NaN or crash.
static void run_draft_head_edge_x_case(ggml_backend_t backend) {
    const int n = 65537, k = 3072, rows = 4;
    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.0f, 0.05f);
    std::vector<float> h_wf((size_t) n * k);
    for (float & v : h_wf) v = nd(rng);
    std::vector<uint8_t> h_wq(ggml_row_size(GGML_TYPE_Q6_K, k) * (size_t) n);
    ggml_quantize_chunk(GGML_TYPE_Q6_K, h_wf.data(), h_wq.data(), 0, n, k, nullptr);

    std::vector<float> h_x((size_t) rows * k, 0.0f);
    for (int c = 0; c < k; ++c) {
        h_x[0 * k + c] = 0.0f;                                        // all zero
        h_x[1 * k + c] = (c % 17 == 0) ? NAN : nd(rng);               // NaN elements
        h_x[2 * k + c] = nd(rng) * 1e20f;                             // overflow-scale
        h_x[3 * k + c] = nd(rng) * 1e-20f;                            // underflow-scale
    }
    ggml_init_params ip = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * tw = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, k, n);
    ggml_tensor * tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, rows);
    ggml_tensor * ty = ggml_mul_mat(ctx, tw, tx);
    ty->op_params[1] = GGML_HINT_DRAFT_HEAD;
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, ty);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(tw, h_wq.data(), 0, h_wq.size());
    ggml_backend_tensor_set(tx, h_x.data(), 0, h_x.size() * sizeof(float));
    ggml_backend_graph_compute(backend, gf);
    std::vector<float> out((size_t) rows * n);
    ggml_backend_tensor_get(ty, out.data(), 0, out.size() * sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);

    const int expected_kept = ((n + 255) / 256) * 2;
    for (int r = 0; r < rows; ++r) {
        int kept = 0;
        for (int i = 0; i < n; ++i) {
            const float v = out[(size_t) r * n + i];
            if (r != 1) CHECK(!std::isnan(v), "unexpected NaN in draft-head edge-x output");
            if (v > -INFINITY || std::isnan(v)) kept++;
        }
        CHECK(kept == expected_kept, "draft-head edge-x kept count mismatch");
    }
    std::printf("  [draft-head edge-x (zero/NaN/1e20/1e-20, V=65537)] OK\n");
}

static void run_dspark_joint_shortlist_case(
        ggml_backend_t     backend,
        ggml_backend_dev_t dev,
        ggml_type          lm_type,
        ggml_type          m2_type,
        int                v_lm,
        int                v_m2,
        int                k,
        int                r_dim,
        int                rows,
        int                k_top,
        int                k_per_wave,
        float              softcap,
        bool               with_bias,
        uint32_t           seed) {
    // Also verify CPU backend rejects our GPU-only internal ops
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    CHECK(cpu_dev != nullptr, "cpu device not found");

    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.03f);

    std::vector<float> h_lm_f((size_t) v_lm * k);
    for (float & v : h_lm_f) v = nd(rng);
    std::vector<float> h_m2_f((size_t) v_m2 * r_dim);
    for (float & v : h_m2_f) v = nd(rng);
    std::vector<float> h_b2(v_m2, 0.0f);
    if (with_bias) {
        for (float & v : h_b2) v = nd(rng) * 2.0f;
    }

    std::vector<float> h_h((size_t) rows * k);
    for (float & v : h_h) v = nd(rng) * 4.0f;
    std::vector<float> h_m((size_t) rows * r_dim);
    for (float & v : h_m) v = nd(rng) * 4.0f;

    // Plant strong joint peaks driven by markov_w2 (not just lm_w) in distinct waves per query,
    // plus a decoy row in [v_m2, v_lm) that must NEVER be selected.
    const int n_waves = (v_lm + 255) / 256;
    std::vector<std::vector<int>> planted(rows);
    const int n_plant = std::min(k_top, 8);
    for (int t = 0; t < rows; ++t) {
        for (int p = 0; p < n_plant; ++p) {
            const int wave  = (t * 11 + p * 29 + 3) % n_waves;
            const int local = (t * 5 + p * 7 + 1) % 250;
            const int row   = local * n_waves + wave;
            CHECK(row < v_m2, "planted row out of range");
            planted[t].push_back(row);
            const float s_lm = 0.04f;
            const float s_m2 = (p == 0) ? 1.40f : (0.85f - p * 0.04f);
            for (int c = 0; c < k; ++c) {
                h_lm_f[(size_t) row * k + c] += s_lm * h_h[(size_t) t * k + c];
            }
            for (int c = 0; c < r_dim; ++c) {
                h_m2_f[(size_t) row * r_dim + c] += s_m2 * h_m[(size_t) t * r_dim + c];
            }
        }
        // Decoy in padded region [v_m2, v_lm) with huge lm_w dot product
        if (v_lm > v_m2) {
            const int decoy = v_m2 + (t % (v_lm - v_m2));
            for (int c = 0; c < k; ++c) {
                h_lm_f[(size_t) decoy * k + c] += 1.0f * h_h[(size_t) t * k + c];
            }
        }
    }

    const size_t lm_bytes = ggml_row_size(lm_type, k) * (size_t) v_lm;
    std::vector<uint8_t> h_lm_q(lm_bytes);
    ggml_quantize_chunk(lm_type, h_lm_f.data(), h_lm_q.data(), 0, v_lm, k, nullptr);

    const size_t m2_bytes = ggml_row_size(m2_type, r_dim) * (size_t) v_m2;
    std::vector<uint8_t> h_m2_q(m2_bytes);
    if (m2_type == GGML_TYPE_BF16 || m2_type == GGML_TYPE_F16) {
        const auto * m2_traits = ggml_get_type_traits(m2_type);
        m2_traits->from_float_ref(h_m2_f.data(), h_m2_q.data(), (int64_t) v_m2 * r_dim);
    } else {
        ggml_quantize_chunk(m2_type, h_m2_f.data(), h_m2_q.data(), 0, v_m2, r_dim, nullptr);
    }

    const int v_pad = ((v_lm + 255) / 256) * 256;
    std::vector<float>   h_packed((size_t) rows * 2 * k_top);
    std::vector<int32_t> h_ids((size_t) rows * k_top);

    {
        ggml_init_params ip = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * t_lm = ggml_new_tensor_2d(ctx, lm_type, k, v_lm);
        ggml_tensor * t_h  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, rows);
        ggml_tensor * t_w2 = ggml_new_tensor_2d(ctx, m2_type, r_dim, v_m2);
        ggml_tensor * t_m  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, r_dim, rows);
        ggml_tensor * t_b2 = with_bias ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, v_m2) : nullptr;

        ggml_tensor * b_args[2] = { t_lm, t_h };
        ggml_tensor * t_approx = ggml_custom_4d(
            ctx, GGML_TYPE_F16, v_pad, rows, 1, 1,
            b_args, 2, nullptr, 1, const_cast<char *>("ggml_internal_dspark_base_scores"));

        ggml_tensor * j_args[6] = { t_lm, t_h, t_w2, t_m, t_approx, t_b2 };
        ggml_tensor * t_packed = ggml_custom_4d(
            ctx, GGML_TYPE_F32, 2 * k_top, rows, 1, 1,
            j_args, with_bias ? 6 : 5, nullptr, 1, const_cast<char *>("ggml_internal_dspark_joint_topk"));
        t_packed->op_params[GGML_INTERNAL_OP_PARAMS + 0] = v_m2;
        t_packed->op_params[GGML_INTERNAL_OP_PARAMS + 1] = k_per_wave;
        t_packed->op_params[GGML_INTERNAL_OP_PARAMS + 2] = k_top;
        std::memcpy(&t_packed->op_params[GGML_INTERNAL_OP_PARAMS + 3], &softcap, sizeof(float));

        ggml_tensor * u_args[1] = { t_packed };
        ggml_tensor * t_ids = ggml_custom_4d(
            ctx, GGML_TYPE_I32, k_top, rows, 1, 1,
            u_args, 1, nullptr, 1, const_cast<char *>("ggml_internal_dspark_unpack_ids"));

        CHECK(!ggml_backend_dev_supports_op(cpu_dev, t_approx), "CPU must reject dspark_base_scores");
        CHECK(!ggml_backend_dev_supports_op(cpu_dev, t_packed), "CPU must reject dspark_joint_topk");
        CHECK(!ggml_backend_dev_supports_op(cpu_dev, t_ids),    "CPU must reject dspark_unpack_ids");
        CHECK(ggml_backend_dev_supports_op(dev, t_approx),      "GPU must support dspark_base_scores");
        CHECK(ggml_backend_dev_supports_op(dev, t_packed),      "GPU must support dspark_joint_topk");
        CHECK(ggml_backend_dev_supports_op(dev, t_ids),         "GPU must support dspark_unpack_ids");

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, t_packed);
        ggml_build_forward_expand(gf, t_ids);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(t_lm, h_lm_q.data(), 0, lm_bytes);
        ggml_backend_tensor_set(t_h,  h_h.data(),    0, h_h.size() * sizeof(float));
        ggml_backend_tensor_set(t_w2, h_m2_q.data(), 0, m2_bytes);
        ggml_backend_tensor_set(t_m,  h_m.data(),    0, h_m.size() * sizeof(float));
        if (with_bias) {
            ggml_backend_tensor_set(t_b2, h_b2.data(), 0, h_b2.size() * sizeof(float));
        }

        // Run 3 times: call 1 builds caches, call 2 warms HIP graph, call 3 replays captured HIP graph
        ggml_backend_graph_compute(backend, gf);
        ggml_backend_graph_compute(backend, gf);
        ggml_backend_graph_compute(backend, gf);

        ggml_backend_tensor_get(t_packed, h_packed.data(), 0, h_packed.size() * sizeof(float));
        ggml_backend_tensor_get(t_ids,    h_ids.data(),    0, h_ids.size() * sizeof(int32_t));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    const auto * lm_traits = ggml_get_type_traits(lm_type);
    const auto * m2_traits = ggml_get_type_traits(m2_type);
    const size_t lm_row_b  = ggml_row_size(lm_type, k);
    const size_t m2_row_b  = ggml_row_size(m2_type, r_dim);
    std::vector<float> lm_row(k), m2_row(r_dim);
    double max_err = 0.0;

    for (int t = 0; t < rows; ++t) {
        const float   * pk = h_packed.data() + (size_t) t * 2 * k_top;
        const int32_t * id = h_ids.data()    + (size_t) t * k_top;
        const float   * hp = h_h.data()      + (size_t) t * k;
        const float   * mp = h_m.data()      + (size_t) t * r_dim;

        for (int j = 0; j < k_top; ++j) {
            int32_t bit_id = 0;
            std::memcpy(&bit_id, &pk[k_top + j], sizeof(int32_t));
            CHECK(id[j] == bit_id, "dspark unpack_ids mismatch");
            CHECK(id[j] >= 0 && id[j] < v_m2, "dspark id out of V_limit bounds (padded decoy leaked!)");
            if (j > 0) {
                CHECK(pk[j - 1] > pk[j] || (pk[j - 1] == pk[j] && id[j - 1] < id[j]),
                      "dspark packed_topk not sorted descending");
            }
            lm_traits->to_float(h_lm_q.data() + (size_t) id[j] * lm_row_b, lm_row.data(), k);
            m2_traits->to_float(h_m2_q.data() + (size_t) id[j] * m2_row_b, m2_row.data(), r_dim);
            double acc = with_bias ? (double) h_b2[id[j]] : 0.0;
            for (int c = 0; c < k; ++c) acc += (double) lm_row[c] * (double) hp[c];
            for (int c = 0; c < r_dim; ++c) acc += (double) m2_row[c] * (double) mp[c];
            if (softcap > 0.0f) {
                acc = (double) softcap * std::tanh(acc / (double) softcap);
            }
            const double err = std::fabs((double) pk[j] - acc);
            max_err = std::max(max_err, err);
            CHECK(err < 1e-4, "dspark joint exact logit mismatch");
        }
        // Verify planted top-1 is at index 0 and all planted rows are recalled inside top-k
        CHECK(id[0] == planted[t][0], "dspark joint top-1 missed planted Markov peak");
        for (int prow : planted[t]) {
            bool found = false;
            for (int j = 0; j < k_top; ++j) {
                if (id[j] == prow) { found = true; break; }
            }
            CHECK(found, "dspark joint top-k missed planted Markov peak");
        }
    }
    std::printf("  [dspark-joint %s+%s V=%d/%d K=%d R=%d rows=%d topk=%d kpw=%d sc=%.0f b=%d] OK  max_err=%.2e\n",
            ggml_type_name(lm_type), ggml_type_name(m2_type), v_m2, v_lm, k, r_dim, rows, k_top, k_per_wave,
            softcap, with_bias ? 1 : 0, max_err);
}

// Targeted PopSieve v2 coverage: forced two-stage (including edge-x & kR=3), K % 128 != 0 padding,
// unrotated fallback, and DSpark full vs split bit-equivalence + empirical score_gain slope check.
static void run_popsieve_v2_coverage_cases(ggml_backend_dev_t dev) {
    struct ScopedEnv {
        std::string key;
        std::string old_val;
        bool had_old = false;
        ScopedEnv(const char * k, const char * v) : key(k) {
            if (const char * cur = std::getenv(k)) {
                had_old = true;
                old_val = cur;
            }
            if (v) {
                setenv(k, v, 1);
            } else {
                unsetenv(k);
            }
        }
        ~ScopedEnv() {
            if (had_old) {
                setenv(key.c_str(), old_val.c_str(), 1);
            } else {
                unsetenv(key.c_str());
            }
        }
    };

    // 1. Forced two-stage MALL mode (kR=3, non-256-aligned V=32769) + two-stage edge-x
    {
        ScopedEnv e_ts("LLAMA_MTP_SHORTLIST_TWO_STAGE", "1");
        ggml_backend_t gpu = ggml_backend_dev_init(dev, nullptr);
        CHECK(gpu != nullptr, "gpu init failed (two-stage)");
        run_draft_head_case(gpu, GGML_TYPE_Q6_K, 32769, 2048, 3, 5101);
        ggml_backend_free(gpu);

        ggml_backend_t gpu_ex = ggml_backend_dev_init(dev, nullptr);
        CHECK(gpu_ex != nullptr, "gpu init failed (two-stage edge-x)");
        run_draft_head_edge_x_case(gpu_ex);
        ggml_backend_free(gpu_ex);
    }

    // 2. Non-128-multiple K trailing zero-padding (Q8_0, K=1184 = 37 words, n_steps=10, had_blk=32)
    {
        ggml_backend_t gpu = ggml_backend_dev_init(dev, nullptr);
        CHECK(gpu != nullptr, "gpu init failed (K=1184)");
        run_draft_head_case(gpu, GGML_TYPE_Q8_0, 32768, 1184, 3, 5102);
        ggml_backend_free(gpu);
    }

    // 3. Unrotated fallback (LLAMA_MTP_SHORTLIST_HADAMARD=0)
    {
        ScopedEnv e_h("LLAMA_MTP_SHORTLIST_HADAMARD", "0");
        ggml_backend_t gpu = ggml_backend_dev_init(dev, nullptr);
        CHECK(gpu != nullptr, "gpu init failed (unrotated)");
        run_draft_head_case(gpu, GGML_TYPE_Q8_0, 32768, 2048, 2, 5103);
        ggml_backend_free(gpu);
    }

    // 4. DSpark base_scores: full (TWO_STAGE=0) vs split (TWO_STAGE=1) bit-exactness + score_gain calibration
    {
        const int v_lm = 32768, k = 2304, rows = 2;
        const int n_waves = (v_lm + 255) / 256;
        const int v_pad   = n_waves * 256;
        std::mt19937 rng(5104);
        std::normal_distribution<float> nd(0.0f, 0.04f);
        std::vector<float> h_wf((size_t) v_lm * k);
        for (float & v : h_wf) v = nd(rng);
        std::vector<float> h_x((size_t) rows * k);
        for (float & v : h_x) v = nd(rng) * 3.0f;
        std::vector<uint8_t> h_wq(ggml_row_size(GGML_TYPE_Q8_0, k) * (size_t) v_lm);
        ggml_quantize_chunk(GGML_TYPE_Q8_0, h_wf.data(), h_wq.data(), 0, v_lm, k, nullptr);

        auto run_base = [&](const char * ts_val) {
            ScopedEnv e_ts("LLAMA_MTP_SHORTLIST_TWO_STAGE", ts_val);
            ggml_backend_t gpu = ggml_backend_dev_init(dev, nullptr);
            CHECK(gpu != nullptr, "gpu init failed (dspark base_scores)");
            ggml_init_params ip = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true };
            ggml_context * ctx = ggml_init(ip);
            ggml_tensor * t_lm = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, k, v_lm);
            ggml_tensor * t_h  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, rows);
            ggml_tensor * b_args[2] = { t_lm, t_h };
            ggml_tensor * t_approx = ggml_custom_4d(
                ctx, GGML_TYPE_F16, v_pad, rows, 1, 1,
                b_args, 2, nullptr, 1, const_cast<char *>("ggml_internal_dspark_base_scores"));
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, t_approx);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
            ggml_backend_tensor_set(t_lm, h_wq.data(), 0, h_wq.size());
            ggml_backend_tensor_set(t_h,  h_x.data(),  0, h_x.size() * sizeof(float));
            ggml_backend_graph_compute(gpu, gf);
            std::vector<ggml_fp16_t> out((size_t) rows * v_pad);
            ggml_backend_tensor_get(t_approx, out.data(), 0, out.size() * sizeof(ggml_fp16_t));
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            ggml_backend_free(gpu);
            return out;
        };

        auto out_full  = run_base("0");
        auto out_split = run_base("1");
        CHECK(out_full == out_split, "dspark base_scores full vs split FP16 mismatch");

        // Verify empirical score_gain + inv_had calibration: slope E[approx * exact] / E[exact^2] ~= 1.0
        const auto * traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
        const size_t row_b  = ggml_row_size(GGML_TYPE_Q8_0, k);
        std::vector<float> w_row(k);
        double sum_ae = 0.0, sum_ee = 0.0;
        for (int slot = 0; slot < 2048; ++slot) {
            const int orig = (slot & 255) * n_waves + (slot >> 8);
            traits->to_float(h_wq.data() + (size_t) orig * row_b, w_row.data(), k);
            for (int r = 0; r < rows; ++r) {
                const float * xp = h_x.data() + (size_t) r * k;
                double exact = 0.0;
                for (int c = 0; c < k; ++c) exact += (double) w_row[c] * (double) xp[c];
                const double approx = (double) ggml_fp16_to_fp32(out_full[(size_t) r * v_pad + slot]);
                sum_ae += approx * exact;
                sum_ee += exact * exact;
            }
        }
        const double slope = sum_ae / sum_ee;
        CHECK(slope > 0.85 && slope < 1.15, "dspark base_scores score_gain calibration slope out of range");
        std::printf("  [popsieve-v2 dspark full==split bit-exact & gain slope=%.3f] OK\n", slope);
    }
}

int main() {
    test_sampler_screen_margin();
    test_cpu_hint_safety();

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
        // Test 3-bit bitwise draft-head across Q4_K/Q6_K/Q8_0, narrow + wide batching (kR=1,4,8,16),
        // non-256-aligned vocab (65537), non-2048-aligned vocab (65792), 1-round Hadamard (K=2048),
        // and 2-round Hadamard (K=2304, 3072, 5120).
        for (ggml_type wt : { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0 }) {
            for (int rows : { 1, 4, 8, 12, 28 }) {
                ggml_backend_t gpu_dh = ggml_backend_dev_init(dev, nullptr);
                CHECK(gpu_dh != nullptr, "gpu backend init failed");
                const int n_test = (rows == 12) ? 65537 : 65792;
                const int k_test = (rows == 4 || rows == 28) ? 5120 : 3072;
                run_draft_head_case(gpu_dh, wt, n_test, k_test, rows, 2000 + rows * 13 + (int) wt);
                ggml_backend_free(gpu_dh);
            }
        }
        // Dedicated 1-round Hadamard (power-of-2 K=2048) and Inkling-2 shape (2-round K=2304, Q8_0)
        {
            ggml_backend_t gpu_h1 = ggml_backend_dev_init(dev, nullptr);
            CHECK(gpu_h1 != nullptr, "gpu backend init failed");
            run_draft_head_case(gpu_h1, GGML_TYPE_Q8_0, 65537, 2048, 7, 2501);
            ggml_backend_free(gpu_h1);

            ggml_backend_t gpu_h2 = ggml_backend_dev_init(dev, nullptr);
            CHECK(gpu_h2 != nullptr, "gpu backend init failed");
            run_draft_head_case(gpu_h2, GGML_TYPE_Q8_0, 65537, 2304, 7, 2502);
            ggml_backend_free(gpu_h2);
        }
        // Fused compact DFlash2 top-K + sibling MUL_MAT (gemv-group/hoist exclusion)
        for (int rows : { 7, 16, 28 }) {
            ggml_backend_t gpu_ft = ggml_backend_dev_init(dev, nullptr);
            CHECK(gpu_ft != nullptr, "gpu backend init failed");
            run_draft_head_fused_topk_case(gpu_ft, GGML_TYPE_Q6_K, 65537, 5120, rows, 16, rows == 16 ? 0 : 128, 3000 + rows);
            ggml_backend_free(gpu_ft);
        }
        {
            ggml_backend_t gpu_ex = ggml_backend_dev_init(dev, nullptr);
            CHECK(gpu_ex != nullptr, "gpu backend init failed");
            run_draft_head_edge_x_case(gpu_ex);
            ggml_backend_free(gpu_ex);
        }

        // Wide-row global memory argsort (> shared memory size)
        ggml_backend_t gpu = ggml_backend_dev_init(dev, nullptr);
        CHECK(gpu != nullptr, "gpu backend init failed");
        run_wide_argsort_case(gpu, 32768, 2);

        // Joint 1b-Had + 2b DSpark shortlist custom ops:
        //   - padded V_lm > V_m2, BF16/F16/Q8_0 markov_w2, Q8_0/Q6_K/Q4_K lm_w,
        //   - 1-round (K=2048) & 2-round (K=2304) Hadamard, R=256 & R=128 (kFixedWords=0),
        //   - rows=1,2,3 (non-pow2),4,36 (>kMaxBatch chunking), kpw=1 & 2, bias on/off, softcap on/off.
        run_dspark_joint_shortlist_case(gpu, dev, GGML_TYPE_Q8_0, GGML_TYPE_BF16, 65792, 65537, 2304, 256,  4, 10, 2, 30.0f, true,  4101);
        run_dspark_joint_shortlist_case(gpu, dev, GGML_TYPE_Q8_0, GGML_TYPE_F16,  65792, 65537, 2304, 256,  3, 16, 2, 30.0f, true,  4102);
        run_dspark_joint_shortlist_case(gpu, dev, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 65792, 65537, 2304, 256,  1, 64, 2,  0.0f, false, 4103);
        run_dspark_joint_shortlist_case(gpu, dev, GGML_TYPE_Q6_K, GGML_TYPE_BF16, 65792, 65537, 2048, 128,  2, 10, 1, 30.0f, true,  4104);
        run_dspark_joint_shortlist_case(gpu, dev, GGML_TYPE_Q4_K, GGML_TYPE_BF16, 65792, 65537, 2048, 256, 36, 10, 2, 30.0f, true,  4105);

        ggml_backend_free(gpu);

        // PopSieve v2 dedicated coverage: two-stage + edge-x, K%128!=0, unrotated, full==split & gain slope
        run_popsieve_v2_coverage_cases(dev);

        tested_gpus++;
    }

    if (tested_gpus == 0) {
        std::printf("SKIP: no GPU devices found\n");
        return 77;
    }
    std::printf("ALL PASSED (%d GPU device(s))\n", tested_gpus);
    return 0;
}
