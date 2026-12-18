#include "hc.cuh"
#include "mmq.cuh"
#include "norm.cuh"
#include "mmvf.cuh"

#include <cstdlib>

#define HC_BLOCK 256

// The separate kernels these replace round every intermediate to f32; ggml_cuda_add_mul_rn keeps the compiler from
// contracting a product and the sum it feeds into one fma (HIP's __fmul_rn/__fadd_rn do not), so the fused results are
// bit-identical.

static __device__ __forceinline__ float hc_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}


// halo-hybrid: GGML_CUDA_NO_HC_BOUNDARY=1 turns off both halves of the qwen4exp hc boundary (the reshape match of
// the q8_1 side copy and the fused combine+rms_norm*w kernel); =2 turns off only the fused kernel
bool ggml_cuda_hc_boundary_disabled(int level) {
    static const int v = (int) ggml_env_int("GGML_CUDA_NO_HC_BOUNDARY", 0);
    return v != 0 && v <= level;
}

// ---- q8_1 side copies -------------------------------------------------------------------------
static bool q8_side_disabled() {
    static const bool v = ggml_env_flag("GGML_CUDA_NO_Q8_SIDE", false);
    return v;
}

// producer-side MMQ copies (see ggml_backend_cuda_context::mmq_side_*). GGML_CUDA_NO_MMQ_SIDE=1 disables.
static bool mmq_side_disabled() {
    static const bool d = ggml_env_flag("GGML_CUDA_NO_MMQ_SIDE", false);
    return d;
}

void ggml_cuda_q8_side_reset(ggml_backend_cuda_context & ctx) {
    ctx.q8_side.clear();
    ctx.mmq_side_prod = nullptr;
    ctx.f16_side_prod = nullptr;
    ctx.mla_q16_src   = nullptr;
    ctx.mla_q16_nelem = 0;
    ctx.mla_v_q8_ptr  = nullptr;
    ctx.mla_v_q8_src  = nullptr;
    ctx.mla_v_q8_ne1  = 0;
    ctx.mla_v_q8_ne2  = 0;
    ctx.bf16_side_src = nullptr;
    ctx.eval_graph    = nullptr;
    ctx.hc_xn_lazy.xn = nullptr;
    ctx.f32_pair_done = nullptr;
    ctx.mmvq_grp_ids  = nullptr;
    ctx.q8_arena_used = 0;
    if (ctx.q8_arena == nullptr && !q8_side_disabled()) {
        ctx.q8_arena_size = 32u << 20;  // a 3-token verify step registers ~10 activations per layer at ~35 KB each
        ggml_cuda_set_device(ctx.device);
        if (cudaMalloc(&ctx.q8_arena, ctx.q8_arena_size) != cudaSuccess) {
            ctx.q8_arena = nullptr; ctx.q8_arena_size = 0;
        }
    }
    if (ctx.mmq_side_buf == nullptr && !mmq_side_disabled() &&
            GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc)) {
        // Pre-allocate decode-sized scratch before graph capture so verify steps (n=5..8) reuse it without cudaMalloc.
        constexpr size_t init_cap = 256u << 10;
        ggml_cuda_set_device(ctx.device);
        void * p = nullptr;
        if (cudaMalloc(&p, init_cap) == cudaSuccess) {
            ctx.mmq_side_buf = (char *) p;
            ctx.mmq_side_cap = init_cap;
        } else {
            (void) cudaGetLastError();
        }
    }
}

// reserve a q8_1 side buffer for `dst` if it is a single row of n elements; nullptr if not applicable
block_q8_1 * ggml_cuda_q8_side_reserve(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, int64_t n) {
    // (a consumer GEMV reads at most 8 columns: anything larger is a prefill-width activation nobody reads as q8_1, and
    // writing it would only spend bandwidth and arena - 8 columns of a 32K-wide row is the most any model here needs)
    if (q8_side_disabled() || ctx.q8_arena == nullptr || n % QK8_1 != 0 || n > (int64_t) 65535 * HC_BLOCK || n > (int64_t) 8 * 32768) {
        return nullptr;
    }
    const size_t bytes = (size_t) (n / QK8_1) * sizeof(block_q8_1);
    const size_t off   = (ctx.q8_arena_used + 255) & ~(size_t) 255;
    if (off + bytes > ctx.q8_arena_size) {
        return nullptr;
    }
    ctx.q8_arena_used = off + bytes;
    char * q8 = ctx.q8_arena + off;
    ctx.q8_side[dst->data] = { dst, q8, n, 1 };
    return (block_q8_1 *) q8;
}

block_q8_1 * ggml_cuda_q8_side_reserve_rows(ggml_backend_cuda_context & ctx, const ggml_tensor * t, int64_t ne0, int64_t ne1, int64_t ne0_padded) {
    if (q8_side_disabled() || ctx.q8_arena == nullptr || ne0_padded % QK8_1 != 0 || ne1 < 1 || ne1 > 8) {
        return nullptr;
    }
    const size_t bytes = (size_t) (ne0_padded / QK8_1) * ne1 * sizeof(block_q8_1);
    const size_t off   = (ctx.q8_arena_used + 255) & ~(size_t) 255;
    if (off + bytes > ctx.q8_arena_size) {
        return nullptr;
    }
    ctx.q8_arena_used = off + bytes;
    char * q8 = ctx.q8_arena + off;
    ctx.q8_side[t->data] = { t, q8, ne0, ne1 };
    return (block_q8_1 *) q8;
}

const char * ggml_cuda_q8_side_find(ggml_backend_cuda_context & ctx, const ggml_tensor * src1) {
    if (q8_side_disabled() || src1->type != GGML_TYPE_F32 || src1->ne[1] > 8 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return nullptr;
    }
    const auto it = ctx.q8_side.find(src1->data);
    if (it == ctx.q8_side.end()) {
        return nullptr;
    }
    const auto & e = it->second;
    // the same tensor object, or views of the same producer at the same offset: a later tensor that ggml-alloc
    // places at the same address is a different object and does not match
    const ggml_tensor * r0 = src1->view_src   ? src1->view_src   : src1;
    const ggml_tensor * r1 = e.prod->view_src ? e.prod->view_src : e.prod;
    const bool same = (src1 == e.prod) || (r0 == r1 && src1->view_offs == e.prod->view_offs);
    if (!same || !ggml_is_contiguous(src1)) {
        return nullptr;
    }
    if (src1->ne[0] == e.ne0 && src1->ne[1] == e.ne1) {
        return e.q8;
    }
    // halo-hybrid: a reshape of the producer (qwen4exp's hc_down reads the [n_embd*hc, nt] view of an rms_norm that
    // registered [n_embd, hc*nt] rows). With no row padding on either side both q8_1 layouts are the flat sequence of
    // 32-element blocks of the same contiguous data, so the copy is byte-identical to what the consumer would quantize.
    // GGML_CUDA_NO_HC_BOUNDARY=1 disables (with the fused combine+norm kernel).
    if (!ggml_cuda_hc_boundary_disabled(1) &&
            src1->ne[0]*src1->ne[1] == e.ne0*e.ne1 && src1->ne[0] % MATRIX_ROW_PADDING == 0 &&
            (e.ne1 == 1 || e.ne0 % MATRIX_ROW_PADDING == 0) && ggml_is_contiguous(e.prod)) {
        return e.q8;
    }
    return nullptr;
}



// bytes of a [ne0 x ne1] block_q8_1_mmq copy, plus the tail the MMQ kernel may read past the last token (the same
// J_max padding ggml_cuda_mul_mat_q adds to its own buffer; 128 tokens of blocks covers every config)
static size_t mmq_side_bytes(int64_t ne0, int64_t ne1) {
    return (size_t) (ne0 / QK8_1_MMQ) * ne1 * sizeof(block_q8_1_mmq) + 128 * sizeof(block_q8_1_mmq);
}

block_q8_1_mmq * ggml_cuda_mmq_side_reserve(ggml_backend_cuda_context & ctx, const ggml_tensor * prod, int64_t ne0, int64_t ne1) {
    if (mmq_side_disabled() || ne0 % QK8_1_MMQ != 0 || ne0 % MATRIX_ROW_PADDING != 0) {
        return nullptr;
    }
    const size_t need = mmq_side_bytes(ne0, ne1);
    if (need > ctx.mmq_side_cap) {
#if defined(GGML_USE_HIP)
        hipStreamCaptureStatus cs = hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(ctx.stream(), &cs) != hipSuccess || cs != hipStreamCaptureStatusNone) {
#else
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(ctx.stream(), &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) {
#endif
            (void) cudaGetLastError();
            return nullptr;   // never allocate inside a capture
        }
        ggml_cuda_set_device(ctx.device);
        if (ctx.mmq_side_buf != nullptr) {
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));   // the previous copy may still be read
            CUDA_CHECK(cudaFree(ctx.mmq_side_buf));
            ctx.mmq_side_buf = nullptr; ctx.mmq_side_cap = 0;
        }
        void * p = nullptr;
        if (cudaMalloc(&p, need) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        ctx.mmq_side_buf = (char *) p; ctx.mmq_side_cap = need;
    }
    ctx.mmq_side_prod = prod; ctx.mmq_side_ne0 = ne0; ctx.mmq_side_ne1 = ne1;
    return (block_q8_1_mmq *) ctx.mmq_side_buf;
}

const char * ggml_cuda_mmq_side_find(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, ggml_type type_src0) {
    const ggml_tensor * e = ctx.mmq_side_prod;
    if (e == nullptr || mmq_side_disabled() || mmq_get_q8_1_ds_layout(type_src0) != MMQ_Q8_1_DS_LAYOUT_D4 ||
            src1->type != GGML_TYPE_F32 || !ggml_is_contiguous(src1) || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            src1->ne[0] != ctx.mmq_side_ne0 || src1->ne[1] != ctx.mmq_side_ne1) {
        return nullptr;
    }
    // the same producer data: the tensor itself or a reshape/view of it at offset 0
    const ggml_tensor * r0 = src1->view_src ? src1->view_src : src1;
    const ggml_tensor * r1 = e->view_src    ? e->view_src    : e;
    const bool same = src1 == e || (src1->data == e->data && (r0 == r1 || r0 == e) && ggml_is_contiguous(e) &&
            ggml_nelements(src1) == ggml_nelements(e));
    return same ? ctx.mmq_side_buf : nullptr;
}

// halo-hybrid: producer-side f16 copies for the WMMA GEMM pre-pass (ggml_backend_cuda_context::f16_side_*), the same
// contract as the MMQ copy above. Unset / 1 disables the copies; GGML_CUDA_NO_F16_SIDE=0 restores them.
static bool f16_side_disabled() {
    static const bool d = ggml_env_flag("GGML_CUDA_NO_F16_SIDE", true);
    return d;
}

half * ggml_cuda_f16_side_reserve(ggml_backend_cuda_context & ctx, const ggml_tensor * prod) {
    if (f16_side_disabled()) {
        return nullptr;
    }
#if defined(GGML_USE_HIP)
    hipStreamCaptureStatus cs = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(ctx.stream(), &cs) != hipSuccess || cs != hipStreamCaptureStatusNone) {
#else
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(ctx.stream(), &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) {
#endif
        (void) cudaGetLastError();
        return nullptr;
    }
    const size_t need = (size_t) ggml_nelements(prod);
    if (need > ctx.f16_side_cap) {
        ggml_cuda_set_device(ctx.device);
        if (ctx.f16_side_buf != nullptr) {
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));   // the previous copy may still be read
            CUDA_CHECK(cudaFree(ctx.f16_side_buf));
            ctx.f16_side_buf = nullptr; ctx.f16_side_cap = 0;
        }
        void * p = nullptr;
        if (cudaMalloc(&p, need * sizeof(half)) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        ctx.f16_side_buf = (half *) p; ctx.f16_side_cap = need;
    }
    ctx.f16_side_prod = prod;
    return ctx.f16_side_buf;
}

half * ggml_cuda_tail16_reserve(ggml_backend_cuda_context & ctx, const ggml_tensor * prod) {
    const size_t need = (size_t) ggml_nelements(prod);
    if (need > ctx.tail16_cap) {
#if defined(GGML_USE_HIP)
        hipStreamCaptureStatus cs = hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(ctx.stream(), &cs) != hipSuccess || cs != hipStreamCaptureStatusNone) {
#else
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(ctx.stream(), &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) {
#endif
            (void) cudaGetLastError();
            return nullptr;
        }
        ggml_cuda_set_device(ctx.device);
        if (ctx.tail16_buf != nullptr) {
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
            CUDA_CHECK(cudaFree(ctx.tail16_buf));
            ctx.tail16_buf = nullptr; ctx.tail16_cap = 0;
        }
        void * p = nullptr;
        if (cudaMalloc(&p, need * sizeof(half)) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        ctx.tail16_buf = (half *) p; ctx.tail16_cap = need;
    }
    ctx.tail16_prod = prod;
    return ctx.tail16_buf;
}

half * ggml_cuda_attn16_reserve(ggml_backend_cuda_context & ctx, const ggml_tensor * prod) {
    const size_t need = (size_t) ggml_nelements(prod);
    if (need > ctx.attn16_cap) {
#if defined(GGML_USE_HIP)
        hipStreamCaptureStatus cs = hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(ctx.stream(), &cs) != hipSuccess || cs != hipStreamCaptureStatusNone) {
#else
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(ctx.stream(), &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) {
#endif
            (void) cudaGetLastError();
            return nullptr;
        }
        ggml_cuda_set_device(ctx.device);
        if (ctx.attn16_buf != nullptr) {
            CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
            CUDA_CHECK(cudaFree(ctx.attn16_buf));
            ctx.attn16_buf = nullptr; ctx.attn16_cap = 0;
        }
        void * p = nullptr;
        if (cudaMalloc(&p, need * sizeof(half)) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        ctx.attn16_buf = (half *) p; ctx.attn16_cap = need;
    }
    return ctx.attn16_buf;
}

void ggml_cuda_attn16_bind(ggml_backend_cuda_context & ctx, const ggml_tensor * prod) {
    ctx.attn16_src   = prod->data;
    ctx.attn16_nelem = ggml_nelements(prod);
}

const half * ggml_cuda_tail16_find(ggml_backend_cuda_context & ctx, const ggml_tensor * src1) {
    const ggml_tensor * e = ctx.tail16_prod;
    if (e == nullptr || src1->type != GGML_TYPE_F32 || !ggml_is_contiguous(src1) || !ggml_is_contiguous(e) ||
            ggml_nelements(src1) != ggml_nelements(e)) {
        return nullptr;
    }
    const ggml_tensor * r0 = src1->view_src ? src1->view_src : src1;
    const ggml_tensor * r1 = e->view_src    ? e->view_src    : e;
    const bool same = src1 == e || (src1->data == e->data && (r0 == r1 || r0 == e));
    return same ? ctx.tail16_buf : nullptr;
}

const half * ggml_cuda_f16_side_find(ggml_backend_cuda_context & ctx, const ggml_tensor * src1) {
    const ggml_tensor * e = ctx.f16_side_prod;
    if (e == nullptr || f16_side_disabled() || src1->type != GGML_TYPE_F32 || !ggml_is_contiguous(src1) || !ggml_is_contiguous(e) ||
            ggml_nelements(src1) != ggml_nelements(e)) {
        return nullptr;
    }
    // the same producer data: the tensor itself or a reshape/view of it at offset 0
    const ggml_tensor * r0 = src1->view_src ? src1->view_src : src1;
    const ggml_tensor * r1 = e->view_src    ? e->view_src    : e;
    const bool same = src1 == e || (src1->data == e->data && (r0 == r1 || r0 == e));
    return same ? ctx.f16_side_buf : nullptr;
}

// q8: the consumer GEMV's q8_1 copy, ne0 elements a column at a column pitch of ne0_pad (ne0 % QK8_1 == 0, so a warp's
// 32 consecutive elements are one block of one column)
static __global__ void k_scale_silu(const float * x, float * dst, block_q8_1 * q8, const float scale, const float bias, const int64_t n,
        const int64_t ne0, const int64_t ne0_pad) {
    const int64_t stride = (int64_t) blockDim.x * gridDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float v = scale * x[i] + bias;
        const float r = v / (1.0f + expf(-v));
        dst[i] = r;
        if (q8) { q8_side_store(q8, ne0 == ne0_pad ? i : (i / ne0) * ne0_pad + i % ne0, r); }
    }
}

static __global__ void k_hc_mix(const float * xn, const float * g, float * dst, block_q8_1 * q8, block_q8_1_mmq * mmq,
        const int64_t n_embd, const int64_t hc, const int64_t nt, const float scale, const float bias,
        const float * res, const float * rstd, const float * gamma, const int gamma_rows) {
    const int64_t n      = n_embd * nt;
    const int64_t stride = (int64_t) blockDim.x * gridDim.x;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride) {
        const int64_t t = idx / n_embd;
        const int64_t i = idx - t * n_embd;
        const float * xr = (res ? res : xn) + t * hc * n_embd + i;
        const float * gr = g  + t * hc * n_embd + i;
        auto load_x = [&](int64_t c) -> float {
            const float v = xr[c * n_embd];
            return res ? (rstd[t * hc + c] * v * gamma[(c % gamma_rows) * n_embd + i]) : v;
        };
        float acc = __fmul_rn(load_x(0), hc_sigmoid(gr[0]));
        for (int64_t c = 1; c < hc; ++c) {
            acc = ggml_cuda_add_mul_rn(acc, load_x(c), hc_sigmoid(gr[c * n_embd]));
        }
        const float r = scale * acc + bias;
        dst[idx] = r;
        if (q8) { q8_side_store(q8, idx, r); }
        if (mmq) {   // MMQ q8_1 copy of [n_embd, nt], exactly as quantize_mmq_q8_1<D4> (see k_hc_combine_norm)
            const float amax  = warp_reduce_max<32>(fabsf(r));
            const float d_inv = 127.0f / amax;
            block_q8_1_mmq * y = mmq + (i / QK8_1_MMQ)*nt + t;
            const int iq = (int) (i % QK8_1_MMQ);
            y->qs[iq] = (int8_t) roundf(r*d_inv);
            if (iq % 32 == 0) {
                y->d4[iq/32] = 1.0f / d_inv;
            }
        }
    }
}

static __global__ void k_hc_combine(const float * x, const float * b, const float * inj, float * dst,
        const int64_t n_embd, const int64_t hc, const int64_t nt,
        const float s1, const float b1, const float s2, const float b2) {
    const int64_t n      = n_embd * hc * nt;
    const int64_t stride = (int64_t) blockDim.x * gridDim.x;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride) {
        const int64_t t  = idx / (n_embd * hc);
        const int64_t r  = idx - t * n_embd * hc;
        const int64_t c  = r / n_embd;
        const int64_t i  = r - c * n_embd;
        const float w    = s2 * hc_sigmoid(s1 * inj[t * hc + c] + b1) + b2;
        dst[idx] = ggml_cuda_add_mul_rn(x[idx], b[t * n_embd + i], w);
    }
}

static int64_t hc_grid(int64_t n) {
    const int64_t blocks = (n + HC_BLOCK - 1) / HC_BLOCK;
    return blocks < 65535 ? blocks : 65535;
}

void ggml_cuda_op_scale_silu(ggml_backend_cuda_context & ctx, const ggml_tensor * scale_node, ggml_tensor * dst) {
    const ggml_tensor * src0 = scale_node->src[0];
    GGML_ASSERT(src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(src0) && ggml_is_contiguous(dst));
    float scale, bias;
    memcpy(&scale, (const float *) scale_node->op_params + 0, sizeof(float));
    memcpy(&bias,  (const float *) scale_node->op_params + 1, sizeof(float));
    const int64_t n = ggml_nelements(dst);
    // a verify step's [K, nt] activation (qwen4exp's hc low rank, K = 320) in the consumer's padded column layout;
    // one column is the flat sequence of its blocks
    const int64_t ne0 = dst->ne[0], ne1 = ggml_nrows(dst);
    const int64_t ne0_pad = ne1 > 1 ? GGML_PAD(ne0, MATRIX_ROW_PADDING) : ne0;
    block_q8_1 * q8 = ne1 == 1 ? ggml_cuda_q8_side_reserve(ctx, dst, n)
                    : ne0 % QK8_1 == 0 && dst->ne[2] == 1 && dst->ne[3] == 1 ? ggml_cuda_q8_side_reserve_rows(ctx, dst, ne0, ne1, ne0_pad)
                    : nullptr;
    k_scale_silu<<<hc_grid(n), HC_BLOCK, 0, ctx.stream()>>>((const float *) src0->data, (float *) dst->data, q8, scale, bias, n,
            ne0, ne0_pad);
}

void ggml_cuda_op_hc_mix(ggml_backend_cuda_context & ctx, const ggml_tensor * xn, const ggml_tensor * g,
        int64_t n_embd, int64_t hc, int64_t nt, float scale, float bias, ggml_tensor * dst,
        const float * res, const float * rstd, const float * gamma, int gamma_rows) {
    GGML_ASSERT((res != nullptr || xn->type == GGML_TYPE_F32) && g->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT((res != nullptr || ggml_is_contiguous(xn)) && ggml_is_contiguous(g) && ggml_is_contiguous(dst));
    const int64_t n = n_embd * nt;
    // verify widths: n_embd % MATRIX_ROW_PADDING == 0 makes the consumer's column layout the flat one
    block_q8_1 * q8 = nt == 1 ? ggml_cuda_q8_side_reserve(ctx, dst, n)
                    : n_embd % MATRIX_ROW_PADDING == 0 && dst->ne[0] == n_embd && ggml_nrows(dst) == nt
                        ? ggml_cuda_q8_side_reserve_rows(ctx, dst, n_embd, nt, n_embd) : nullptr;
    // prefill widths on an MMQ device: the q8_1 copy the next q8_0 GEMM (attn_qkv / ssm in-projections) would quantize
    block_q8_1_mmq * mmq = nullptr;
    if (nt > 8 && n_embd % QK8_1_MMQ == 0 && n_embd % MATRIX_ROW_PADDING == 0 && GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc)) {
        mmq = ggml_cuda_mmq_side_reserve(ctx, dst, n_embd, nt);
    }
    k_hc_mix<<<hc_grid(n), HC_BLOCK, 0, ctx.stream()>>>((const float *) (xn ? xn->data : nullptr), (const float *) g->data,
            (float *) dst->data, q8, mmq, n_embd, hc, nt, scale, bias, res, rstd, gamma, gamma_rows);
}

void ggml_cuda_op_hc_combine(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * b,
        const ggml_tensor * inj, int64_t n_embd, int64_t hc, int64_t nt,
        float s1, float b1, float s2, float b2, ggml_tensor * dst) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 && inj->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(x) && ggml_is_contiguous(b) && ggml_is_contiguous(inj) && ggml_is_contiguous(dst));
    const int64_t n = n_embd * hc * nt;
    k_hc_combine<<<hc_grid(n), HC_BLOCK, 0, ctx.stream()>>>((const float *) x->data, (const float *) b->data, (const float *) inj->data,
            (float *) dst->data, n_embd, hc, nt, s1, b1, s2, b2);
}

// halo-hybrid: the qwen4exp hc boundary. One block per stream row (c, t) builds res = x + b * w(c, t) exactly as
// k_hc_combine does, then normalises the row exactly as rms_norm_f32 does (its summation order, norm.cuh, the same
// block_reduce and expressions), so every output is bit-identical to the three launches it replaces. The block reads only its own row of x and writes only its own rows of res and xn: res and xn may
// alias x at the same base; b and inj must be disjoint from both (checked by the matcher).
template <int block_size>
static __global__ void k_hc_combine_norm(const float * x, const float * b, const float * inj, const float * gamma,
        float * res, float * xn, block_q8_1 * q8, block_q8_1_mmq * mmq, const int nt, const int n_embd, const int hc, const int gamma_rows,
        const float s1, const float b1, const float s2, const float b2, const float eps) {
    const int c   = blockIdx.x;
    const int t   = blockIdx.y;
    const int tid = threadIdx.x;
    const int64_t row = (int64_t) t*hc + c;

    x     += row*n_embd;
    res   += row*n_embd;
    xn    += row*n_embd;
    b     += (int64_t) t*n_embd;
    gamma += (int64_t) (c % gamma_rows)*n_embd;

    const float w = s2 * hc_sigmoid(s1 * inj[(int64_t) t*hc + c] + b1) + b2;

    // the sum of squares in rms_norm_f32's order (norm.cuh): the float4 order reads the finished row back
    const bool vec = rms_norm_vec_order(n_embd);
    float tmp = 0.0f;
    for (int col = tid; col < n_embd; col += block_size) {
        const float xi = ggml_cuda_add_mul_rn(x[col], b[col], w);
        res[col] = xi;
        if (!vec) {
            tmp += xi * xi;
        }
    }
    if (vec) {
        __syncthreads();
        tmp = rms_norm_vec_partial(res, n_embd, tid);
    }

    __shared__ float s_sum[32];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean  = tmp / n_embd;
    const float scale = rsqrtf(mean + eps);

    for (int col = tid; col < n_embd; col += block_size) {
        const float v = scale * res[col] * gamma[col];
        xn[col] = v;
        if (q8) {
            q8_side_store(q8, row*n_embd + col, v);
        }
        if (mmq) {
            // the MMQ q8_1 copy of the consumer's [hc*n_embd, nt] view, exactly as quantize_mmq_q8_1<D4> writes it:
            // per 32 values amax, d_inv = 127/amax, q = roundf(v*d_inv), d = 1/d_inv; block (k/128, token) at
            // k_block*nt + t. A warp holds 32 consecutive columns here (n_embd and block_size are multiples of 32).
            const float amax  = warp_reduce_max<32>(fabsf(v));
            const float d_inv = 127.0f / amax;
            const int64_t k   = (int64_t) c*n_embd + col;
            block_q8_1_mmq * y = mmq + (k / QK8_1_MMQ)*nt + t;
            const int iq = (int) (k % QK8_1_MMQ);
            y->qs[iq] = (int8_t) roundf(v*d_inv);
            if (iq % 32 == 0) {
                y->d4[iq/32] = 1.0f / d_inv;
            }
        }
    }
}

void ggml_cuda_op_hc_combine_norm(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * b,
        const ggml_tensor * inj, const ggml_tensor * gamma, int64_t n_embd, int64_t hc, int64_t nt,
        float s1, float b1, float s2, float b2, float eps, ggml_tensor * res, ggml_tensor * xn) {
    GGML_ASSERT(n_embd % QK8_1 == 0 && hc <= 65535 && nt <= 65535);
    GGML_ASSERT(ggml_is_contiguous(xn) && ggml_is_contiguous(res) && ggml_is_contiguous(gamma));
    // the same q8_1 registration as ggml_cuda_op_rms_norm_fused: rows for 2..8 unpadded rows, else one flat row
    const int64_t nrows = hc*nt;
    // (only at decode / verify widths: a GEMV consumer takes <= 8 columns; at prefill widths the flat copy fit the arena
    // up to ~2.6K tokens and was written for nothing)
    block_q8_1 * q8 = (nrows >= 2 && nrows <= 8 && n_embd == GGML_PAD(n_embd, MATRIX_ROW_PADDING))
            ? ggml_cuda_q8_side_reserve_rows(ctx, xn, n_embd, nrows, n_embd)
            : (nt <= 8 ? ggml_cuda_q8_side_reserve(ctx, xn, ggml_nelements(xn)) : nullptr);
    // prefill widths on a device whose q8_0 GEMMs run MMQ (RDNA4 here: gfx1151 uses the q8_0 WMMA path): also write the
    // MMQ q8_1 copy the hc down-projection would otherwise quantize from xn (bit-identical, see the kernel)
    block_q8_1_mmq * mmq = nullptr;
    if (!q8 && nrows > 8 && n_embd % QK8_1_MMQ == 0 && GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ctx.device].cc)) {
        mmq = ggml_cuda_mmq_side_reserve(ctx, xn, hc*n_embd, nt);
    }
    const dim3 grid(hc, nt, 1);
    const int gamma_rows = (int) gamma->ne[1];
    if (n_embd < 1024) {
        k_hc_combine_norm<256><<<grid, 256, 0, ctx.stream()>>>((const float *) x->data, (const float *) b->data,
                (const float *) inj->data, (const float *) gamma->data, (float *) res->data, (float *) xn->data, q8,
                mmq, (int) nt, (int) n_embd, (int) hc, gamma_rows, s1, b1, s2, b2, eps);
    } else {
        k_hc_combine_norm<1024><<<grid, 1024, 0, ctx.stream()>>>((const float *) x->data, (const float *) b->data,
                (const float *) inj->data, (const float *) gamma->data, (float *) res->data, (float *) xn->data, q8,
                mmq, (int) nt, (int) n_embd, (int) hc, gamma_rows, s1, b1, s2, b2, eps);
    }
}

// halo-hybrid: the hc boundary at prefill widths with the next mix's inject projection folded in (w_inj [hc*n_embd, hc]
// f32: hc dot products of a token's whole normalised row). One block per token keeps the token's hc rows in LDS, so the
// inject GEMV no longer re-reads xn from memory (Qwen3.8: 168 MB per boundary at 4096 tokens, plus the transpose copy
// behind the swapped GEMV). res / xn: k_hc_combine_norm<1024>'s arithmetic per stream row (the element-wise combine,
// rms_norm's vec-order partials, block_reduce). inject: mul_mat_vec_f<float, float, HC, 256> as the swapped MMVF path in
// ggml_cuda_mul_mat runs it (the token row is its "weight" row): 256 threads, float2 trips four at a time then one,
// ggml_cuda_mad per element, warp_reduce_sum, the zeroed 32-entry buffer and a second warp_reduce_sum. Bit-identical
// to the launches it replaces; res and xn may alias x at the same base (each element is read before it is written by
// the same thread), the rest must be disjoint (checked by the matcher).
// MOE: b is not read but built per column from the routed experts and the gated shared expert (hc_moe_args): the MoE
// layer's moe_weighted_reduction_f32_rows sum, in expert order with its arithmetic, then k_mul_sigmoid's ADD(moe, shexp *
// sigmoid(g)), so the block output never goes to memory (Qwen3.8: its write and re-read and those of the routed sum,
// 168 MB per MoE layer at 4096 tokens, and two launches). float4 columns; the per-element arithmetic is unchanged.
struct hc_moe_args {
    const float * experts;   // [n_embd, n_used, nt]
    const float * scale;     // [n_used, nt] or nullptr
    const float * weights;   // [n_used, nt]
    const float * shexp;     // [n_embd, nt]
    const float * sgate;     // [nt], the shared expert's gate logit
    int           n_used;
};

template <int HC, bool MOE>
static __global__ void __launch_bounds__(1024) k_hc_combine_norm_inject(const float * x, const float * b, const float * inj,
        const float * gamma, const float * w_inj, float * res, float * xn, half * xn16, float * rstd, block_q8_1_mmq * mmq,
        float * inj_out, const int nt, const int n_embd, const int gamma_rows, const float s1, const float b1, const float s2,
        const float b2, const float eps, const hc_moe_args moe) {
    constexpr int BS = 1024;
    constexpr int IB = 256;
    constexpr int WS = 32;
    extern __shared__ float s_row[];   // [HC*n_embd]: the token's res rows, then its xn rows
    __shared__ float s_sum[HC][32];
    __shared__ float s_buf[HC][WS];   // mul_mat_vec_f's zeroed 32-entry buffer, one per output

    const int t   = blockIdx.x;
    const int tid = threadIdx.x;
    const int ne  = HC*n_embd;

    x   += (int64_t) t*ne;
    res += (int64_t) t*ne;

    if constexpr (MOE) {
        float w[HC];
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            w[c] = s2 * hc_sigmoid(s1 * inj[(int64_t) t*HC + c] + b1) + b2;
        }
        const float     sg  = hc_sigmoid(moe.sgate[t]);
        const int       n4  = n_embd / 4;
        const int64_t   r0  = (int64_t) t*moe.n_used;
        const float4 *  e4  = (const float4 *) (moe.experts + r0*n_embd);
        const float4 *  sh4 = (const float4 *) (moe.shexp + (int64_t) t*n_embd);
        const float4 *  x4  = (const float4 *) x;
        float4 *        r4  = (float4 *) res;
        float4 *        l4  = (float4 *) s_row;
        for (int c4 = tid; c4 < n4; c4 += BS) {
            // moe_weighted_reduction_f32_rows
            const float  sc0 = moe.scale != nullptr ? moe.scale[r0] : 1.0f;
            const float  w0  = moe.weights[r0];
            const float4 v0  = e4[c4];
            float4 sum = make_float4((v0.x * sc0) * w0, (v0.y * sc0) * w0, (v0.z * sc0) * w0, (v0.w * sc0) * w0);
            for (int e = 1; e < moe.n_used; ++e) {
                const float  sc = moe.scale != nullptr ? moe.scale[r0 + e] : 1.0f;
                const float  we = moe.weights[r0 + e];
                const float4 v  = e4[(int64_t) e*n4 + c4];
                sum.x = ggml_cuda_add_mul_rn(sum.x, v.x * sc, we);
                sum.y = ggml_cuda_add_mul_rn(sum.y, v.y * sc, we);
                sum.z = ggml_cuda_add_mul_rn(sum.z, v.z * sc, we);
                sum.w = ggml_cuda_add_mul_rn(sum.w, v.w * sc, we);
            }
            // k_mul_sigmoid with the trailing ADD(moe, shexp * sigmoid(g))
            const float4 sh = sh4[c4];
            const float4 bv = make_float4(ggml_cuda_add_mul_rn(sum.x, sh.x, sg), ggml_cuda_add_mul_rn(sum.y, sh.y, sg),
                                          ggml_cuda_add_mul_rn(sum.z, sh.z, sg), ggml_cuda_add_mul_rn(sum.w, sh.w, sg));
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                const float4 xv = x4[c*n4 + c4];
                const float4 xi = make_float4(ggml_cuda_add_mul_rn(xv.x, bv.x, w[c]), ggml_cuda_add_mul_rn(xv.y, bv.y, w[c]),
                                              ggml_cuda_add_mul_rn(xv.z, bv.z, w[c]), ggml_cuda_add_mul_rn(xv.w, bv.w, w[c]));
                r4[c*n4 + c4] = xi;
                l4[c*n4 + c4] = xi;
            }
        }
    } else {
        b += (int64_t) t*n_embd;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            const float w = s2 * hc_sigmoid(s1 * inj[(int64_t) t*HC + c] + b1) + b2;
            for (int col = tid; col < n_embd; col += BS) {
                const float xi = ggml_cuda_add_mul_rn(x[c*n_embd + col], b[col], w);
                res[c*n_embd + col]   = xi;
                s_row[c*n_embd + col] = xi;
            }
        }
    }
    __syncthreads();

    float scale[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        float tmp = rms_norm_vec_partial(s_row + c*n_embd, n_embd, tid);
        tmp = block_reduce<block_reduce_method::SUM, BS>(tmp, s_sum[c]);
        const float mean = tmp / n_embd;
        scale[c] = rsqrtf(mean + eps);
        if (rstd != nullptr && tid == 0) {
            rstd[(int64_t) t*HC + c] = scale[c];
        }
    }

#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const float * g = gamma + (int64_t) (c % gamma_rows)*n_embd;
        for (int col = tid; col < n_embd; col += BS) {
            const float v = scale[c] * s_row[c*n_embd + col] * g[col];
            if (xn != nullptr) {   // nullptr: the consumers rebuild it from res and rstd (ggml_cuda_hc_xn_lazy)
                xn[(int64_t) t*ne + c*n_embd + col] = v;
            }
            s_row[c*n_embd + col] = v;
            if (xn16 != nullptr) {   // mmqw_f32_to_f16_sat's conversion, for the hc down GEMM
                xn16[(int64_t) t*ne + c*n_embd + col] = __float2half(v != v ? v : fminf(fmaxf(v, -65504.0f), 65504.0f));
            }
            if (mmq != nullptr) {   // MMQ q8_1 copy of [hc*n_embd, nt], bit-identical to quantize_mmq_q8_1<D4>
                const float amax  = warp_reduce_max<32>(fabsf(v));
                const float d_inv = 127.0f / amax;
                const int64_t k   = (int64_t) c*n_embd + col;
                block_q8_1_mmq * y = mmq + (k / QK8_1_MMQ)*nt + t;
                const int iq = (int) (k % QK8_1_MMQ);
                y->qs[iq] = (int8_t) roundf(v*d_inv);
                if (iq % 32 == 0) {
                    y->d4[iq/32] = 1.0f / d_inv;
                }
            }
        }
    }
    // the HC dot products run side by side, one per 256-thread group: group j is mul_mat_vec_f's block for output j
    static_assert(HC*IB == BS, "one 256-thread group per inject output");
    const int j = tid / IB;
    const int v = tid % IB;
    s_buf[j][v % WS] = 0.0f;
    __syncthreads();

    float sumf = 0.0f;
    {
        const float2 * x2 = (const float2 *) s_row;
        const float2 * yj = (const float2 *) (w_inj + (int64_t) j*ne);
        const int ncols2 = ne / 2;
        int col2 = v;
        for (; col2 + 3*IB < ncols2; col2 += 4*IB) {
            const float2 tx0 = x2[col2];
            const float2 tx1 = x2[col2 +   IB];
            const float2 tx2 = x2[col2 + 2*IB];
            const float2 tx3 = x2[col2 + 3*IB];
            const float2 ty0 = yj[col2];
            const float2 ty1 = yj[col2 +   IB];
            const float2 ty2 = yj[col2 + 2*IB];
            const float2 ty3 = yj[col2 + 3*IB];
            ggml_cuda_mad(sumf, tx0.x, ty0.x); ggml_cuda_mad(sumf, tx0.y, ty0.y);
            ggml_cuda_mad(sumf, tx1.x, ty1.x); ggml_cuda_mad(sumf, tx1.y, ty1.y);
            ggml_cuda_mad(sumf, tx2.x, ty2.x); ggml_cuda_mad(sumf, tx2.y, ty2.y);
            ggml_cuda_mad(sumf, tx3.x, ty3.x); ggml_cuda_mad(sumf, tx3.y, ty3.y);
        }
        for (; col2 < ncols2; col2 += IB) {
            const float2 tmpx = x2[col2];
            const float2 tmpy = yj[col2];
            ggml_cuda_mad(sumf, tmpx.x, tmpy.x);
            ggml_cuda_mad(sumf, tmpx.y, tmpy.y);
        }
    }
    sumf = warp_reduce_sum<WS>(sumf);
    if (v % WS == 0) {
        s_buf[j][v / WS] = sumf;
    }
    __syncthreads();
    if (v < WS) {
        sumf = s_buf[j][v];
        sumf = warp_reduce_sum<WS>(sumf);
        if (v == 0) {
            inj_out[(int64_t) t*HC + j] = sumf;
        }
    }
}

static bool hc_inject_fuse_ok(ggml_backend_cuda_context & ctx, int64_t n_embd, int64_t hc, int64_t nt) {
    // GGML_CUDA_NO_HC_INJECT_FUSE=1: the separate inject GEMV (graph_optimize's reordering stays)
    static const bool off = ggml_env_flag("GGML_CUDA_NO_HC_INJECT_FUSE", false);
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const bool is_r4 = GGML_CUDA_CC_IS_RDNA4(cc);
    // On RDNA4, mmvf's wave-cliff guard steps block_size from 256 -> 224 at nt=4096 (exact multiple of 2048 wave slots);
    // k_hc_combine_norm_inject uses IB=256 (exact match to mmvf without the cliff guard, and 100% CU wave occupancy).
    const bool bs_ok = is_r4 ? (hc*n_embd >= 512) : (ggml_cuda_mmvf_block_size(ctx.device, hc*n_embd, nt) == 256);
    return !(off || hc != 4 || nt <= 8 || nt > INT_MAX || n_embd < 1024 || n_embd % 2 != 0 ||
            (is_r4 && n_embd % QK8_1_MMQ != 0) ||
            !rms_norm_vec_order((int) n_embd) || hc*n_embd*sizeof(float) > 64*1024 ||
            ggml_cuda_info().devices[ctx.device].warp_size != 32 || !bs_ok);
}

bool ggml_cuda_op_hc_combine_norm_inject(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * b,
        const ggml_tensor * inj, const ggml_tensor * gamma, const ggml_tensor * w_inj, int64_t n_embd, int64_t hc, int64_t nt,
        float s1, float b1, float s2, float b2, float eps, ggml_tensor * res, ggml_tensor * xn, ggml_tensor * inj_out, half * xn16,
        float * rstd, block_q8_1_mmq * mmq) {
    if (!hc_inject_fuse_ok(ctx, n_embd, hc, nt) || (mmq != nullptr && n_embd % QK8_1_MMQ != 0)) {
        return false;
    }
    GGML_ASSERT(ggml_is_contiguous(xn) && ggml_is_contiguous(res) && ggml_is_contiguous(gamma) && ggml_is_contiguous(w_inj) &&
            ggml_is_contiguous(inj_out));
    const size_t smem = hc*n_embd*sizeof(float);
    k_hc_combine_norm_inject<4, false><<<(unsigned) nt, 1024, smem, ctx.stream()>>>((const float *) x->data, (const float *) b->data,
            (const float *) inj->data, (const float *) gamma->data, (const float *) w_inj->data, (float *) res->data,
            rstd ? nullptr : (float *) xn->data, xn16, rstd, mmq, (float *) inj_out->data, (int) nt, (int) n_embd,
            (int) gamma->ne[1], s1, b1, s2, b2, eps, hc_moe_args {});
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_hc_moe_fuse_disabled(int level) {
    static const int v = (int) ggml_env_int("GGML_CUDA_NO_HC_MOE_FUSE", 0);
    return v != 0 && v <= level;
}

bool ggml_cuda_op_hc_moe_combine_norm_inject(ggml_backend_cuda_context & ctx, const ggml_tensor * experts,
        const ggml_tensor * expert_scale, const ggml_tensor * weights, const ggml_tensor * shexp, const ggml_tensor * sgate,
        const ggml_tensor * x, const ggml_tensor * inj, const ggml_tensor * gamma, const ggml_tensor * w_inj, int64_t n_embd,
        int64_t hc, int64_t nt, float s1, float b1, float s2, float b2, float eps, ggml_tensor * res, ggml_tensor * xn,
        ggml_tensor * inj_out, half * xn16, float * rstd, block_q8_1_mmq * mmq) {
    auto al16 = [](const void * p) { return ((uintptr_t) p) % 16 == 0; };
    if (ggml_cuda_hc_moe_fuse_disabled(2) || !hc_inject_fuse_ok(ctx, n_embd, hc, nt) || n_embd % 4 != 0 ||
            (mmq != nullptr && n_embd % QK8_1_MMQ != 0) ||
            !al16(experts->data) || !al16(shexp->data) || !al16(x->data) || !al16(res->data)) {
        return false;
    }
    GGML_ASSERT(ggml_is_contiguous(xn) && ggml_is_contiguous(res) && ggml_is_contiguous(gamma) && ggml_is_contiguous(w_inj) &&
            ggml_is_contiguous(inj_out) && ggml_is_contiguous(experts) && ggml_is_contiguous(weights) &&
            ggml_is_contiguous(shexp) && ggml_is_contiguous(sgate) && (!expert_scale || ggml_is_contiguous(expert_scale)));
    const hc_moe_args moe = { (const float *) experts->data, expert_scale ? (const float *) expert_scale->data : nullptr,
            (const float *) weights->data, (const float *) shexp->data, (const float *) sgate->data, (int) experts->ne[1] };
    const size_t smem = hc*n_embd*sizeof(float);
    k_hc_combine_norm_inject<4, true><<<(unsigned) nt, 1024, smem, ctx.stream()>>>((const float *) x->data, nullptr,
            (const float *) inj->data, (const float *) gamma->data, (const float *) w_inj->data, (float *) res->data,
            rstd ? nullptr : (float *) xn->data, xn16, rstd, mmq, (float *) inj_out->data, (int) nt, (int) n_embd,
            (int) gamma->ne[1], s1, b1, s2, b2, eps, moe);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// halo-hybrid: xn of a boundary that left it unwritten (rstd != nullptr above), for a reader other than the fused hc down
// GEMM and mix epilogue: the boundary kernel's (scale * res) * gamma per element from the stored per-stream scales
template <int HC>
static __global__ void k_hc_xn_materialize(const float * res, const float * rstd, const float * gamma, float * xn,
        const int n_embd, const int gamma_rows) {
    const int t = blockIdx.x;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const float   sc = rstd[(int64_t) t*HC + c];
        const float * g  = gamma + (int64_t) (c % gamma_rows)*n_embd;
        const int64_t o  = ((int64_t) t*HC + c)*n_embd;
        for (int col = threadIdx.x; col < n_embd; col += blockDim.x) {
            xn[o + col] = sc * res[o + col] * g[col];
        }
    }
}

void ggml_cuda_op_hc_xn_materialize(ggml_backend_cuda_context & ctx, const float * res, const float * rstd, const float * gamma,
        int gamma_rows, int64_t n_embd, int64_t hc, int64_t nt, float * xn) {
    GGML_ASSERT(hc == 4);
    k_hc_xn_materialize<4><<<(unsigned) nt, 256, 0, ctx.stream()>>>(res, rstd, gamma, xn, (int) n_embd, gamma_rows);
    CUDA_CHECK(cudaGetLastError());
}

// halo-hybrid: the GDN output gate at prefill (qwen4exp build_norm_gated): RMS_NORM over 128-wide head rows -> MUL(w)
// -> MUL(., sigmoid(z)) as one launch, one warp per row, plus the f16 copy the next q8_0 / k-quant WMMA GEMM (ssm_out)
// would convert it to. Arithmetic: rms_norm_f32<32, true, false, false, 1, true> (float4 order, block_reduce, rsqrtf(sum /
// ncols + eps), (scale * x) * w), then k_mul_sigmoid's x * hc_sigmoid(z), then mmqw_f32_to_f16_sat's saturating
// conversion: bit-identical to the three launches and the pre-pass it replaces. Saves the normed rows' write and re-read
// and the pre-pass read and write (Qwen3.8: ~400 MB per DeltaNet layer at 4096 tokens).
// halo-hybrid: 4 warps (4 head rows) per 128-thread block lifts the 50% WG-count occupancy cap on RDNA3/4.
// Each warp processes one 128-wide head row (32 lanes x float4 = 128 elements = exact 1 block_q8_1_mmq).
static __global__ void __launch_bounds__(128) k_gdn_out_norm_gate(const float * x, const float * w, const float * z, float * dst,
        half * d16, block_q8_1 * q8, block_q8_1_mmq * mmq, const int nr1, const int nr2, const int64_t sx1, const int64_t sx2, const int64_t sx3,
        const int64_t sz1, const int64_t sz2, const int64_t sz3, const float eps) {
    constexpr int ncols = 128;
    const int warp = threadIdx.x / 32;
    const int tid  = threadIdx.x % 32;
    const int r1   = blockIdx.x * 4 + warp;
    if (r1 >= nr1) {
        return;
    }
    const int r2  = blockIdx.y;
    const int r3  = blockIdx.z;
    const int64_t row = ((int64_t) r3*nr2 + r2)*nr1 + r1;

    const float4 xs = ((const float4 *) (x + r3*sx3 + r2*sx2 + r1*sx1))[tid];
    float tmp = rms_norm_sumsq4(xs);
    tmp = warp_reduce_sum<32>(tmp);
    const float scale = rsqrtf(tmp / ncols + eps);

    float4 r = make_float4(scale*xs.x, scale*xs.y, scale*xs.z, scale*xs.w);
    const float4 m = ((const float4 *) w)[tid];
    r.x *= m.x; r.y *= m.y; r.z *= m.z; r.w *= m.w;

    const float4 zz = ((const float4 *) (z + r3*sz3 + r2*sz2 + r1*sz1))[tid];
    float4 o;
    o.x = r.x * hc_sigmoid(zz.x);
    o.y = r.y * hc_sigmoid(zz.y);
    o.z = r.z * hc_sigmoid(zz.z);
    o.w = r.w * hc_sigmoid(zz.w);
    if (dst) {   // nullptr: the f16 or mmq copy is the only output (its GEMM runs in the same fusion)
        ((float4 *) (dst + row*ncols))[tid] = o;
    }
    if (q8) {   // the next GEMV's q8_1 copy (decode / verify widths): a block is 8 lanes, quantized as q8_side_store does
        float amax = fmaxf(fmaxf(fabsf(o.x), fabsf(o.y)), fmaxf(fabsf(o.z), fabsf(o.w)));
        amax = warp_reduce_max<8>(amax);
        const float d = amax / 127.0f;
        const int8_t q0 = amax == 0.0f ? 0 : roundf(o.x / d);
        const int8_t q1 = amax == 0.0f ? 0 : roundf(o.y / d);
        const int8_t q2 = amax == 0.0f ? 0 : roundf(o.z / d);
        const int8_t q3 = amax == 0.0f ? 0 : roundf(o.w / d);
        const int sumq = warp_reduce_sum<8>((int) q0 + (int) q1 + (int) q2 + (int) q3);
        const int64_t idx = row*ncols + 4*tid;
        block_q8_1 * bq = q8 + idx / QK8_1;
        const int iqs = idx % QK8_1;
        bq->qs[iqs + 0] = q0; bq->qs[iqs + 1] = q1; bq->qs[iqs + 2] = q2; bq->qs[iqs + 3] = q3;
        if (iqs == 0) {
            bq->ds = make_half2(d, d*sumq);
        }
    }
    if (mmq) {   // MMQ q8_1<D4> copy of [128*nr1, nr2] (r3 == 0): 8 lanes = 32 vals = 1 d4, 1 warp = 1 block_q8_1_mmq
        float amax = fmaxf(fmaxf(fabsf(o.x), fabsf(o.y)), fmaxf(fabsf(o.z), fabsf(o.w)));
        amax = warp_reduce_max<8>(amax);
        const float d_inv = 127.0f / amax;
        char4 q;
        q.x = (int8_t) roundf(o.x * d_inv);
        q.y = (int8_t) roundf(o.y * d_inv);
        q.z = (int8_t) roundf(o.z * d_inv);
        q.w = (int8_t) roundf(o.w * d_inv);
        block_q8_1_mmq * y = mmq + (int64_t) r1 * nr2 + r2;
        ((char4 *) y->qs)[tid] = q;
        if (tid % 8 == 0) {
            y->d4[tid / 8] = 1.0f / d_inv;
        }
    }
    if (d16) {
        const auto sat = [](const float v) { return v != v ? v : fminf(fmaxf(v, -65504.0f), 65504.0f); };
        half * h = d16 + row*ncols + 4*tid;
        h[0] = __float2half(sat(o.x));
        h[1] = __float2half(sat(o.y));
        h[2] = __float2half(sat(o.z));
        h[3] = __float2half(sat(o.w));
    }
}

void ggml_cuda_op_gdn_out_norm_gate(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * w,
        const ggml_tensor * z, float eps, ggml_tensor * dst, half * d16, bool skip_dst, block_q8_1_mmq * mmq) {
    GGML_ASSERT(!skip_dst || d16 || mmq);
    GGML_ASSERT(x->ne[0] == 128 && ggml_are_same_shape(x, z) && ggml_are_same_shape(x, dst) && ggml_is_contiguous(dst));
    GGML_ASSERT(x->ne[1] <= 65535 && x->ne[2] <= 65535 && x->ne[3] <= 65535);
    const dim3 grid((unsigned) ((x->ne[1] + 3) / 4), (unsigned) x->ne[2], (unsigned) x->ne[3]);
    // decode / verify widths: register the q8_1 copy of the [128*heads, nt] view the out projection reads; with
    // 128*heads % MATRIX_ROW_PADDING == 0 the consumer's padded column layout is the flat block sequence
    const int64_t ne0f = x->ne[0]*x->ne[1];
    block_q8_1 * q8 = !skip_dst && !d16 && !mmq && x->ne[3] == 1 && ne0f % MATRIX_ROW_PADDING == 0
        ? ggml_cuda_q8_side_reserve_rows(ctx, dst, ne0f, x->ne[2], ne0f) : nullptr;
    k_gdn_out_norm_gate<<<grid, 128, 0, ctx.stream()>>>((const float *) x->data, (const float *) w->data, (const float *) z->data,
            skip_dst ? nullptr : (float *) dst->data, d16, q8, mmq, (int) x->ne[1], (int) x->ne[2],
            x->nb[1] / sizeof(float), x->nb[2] / sizeof(float), x->nb[3] / sizeof(float),
            z->nb[1] / sizeof(float), z->nb[2] / sizeof(float), z->nb[3] / sizeof(float), eps);
    CUDA_CHECK(cudaGetLastError());
}

static __global__ void k_mul_sigmoid(const float * x, const float * g, const float * y, float * dst, block_q8_1 * q8, const int64_t n, const int64_t ne0, const bool g_per_col) {
    const int64_t stride = (int64_t) blockDim.x * gridDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const float gv = g_per_col ? g[i / ne0] : g[i];
        const float sg = hc_sigmoid(gv);
        // ADD(y, mul): same operand order as the separate kernel, and the product rounded before the add
        const float r  = y ? ggml_cuda_add_mul_rn(y[i], x[i], sg) : x[i] * sg;
        dst[i] = r;
        if (q8) { q8_side_store(q8, i, r); }
    }
}

static __global__ void k_weighted_sum(const float * e, const float * w, float * dst, const int64_t ne0, const int64_t m, const int64_t nt) {
    const int64_t n      = ne0 * nt;
    const int64_t stride = (int64_t) blockDim.x * gridDim.x;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += stride) {
        const int64_t t = idx / ne0;
        const int64_t i = idx - t * ne0;
        const float * er = e + t * m * ne0 + i;
        const float * wr = w + t * m;
        float acc = __fmul_rn(er[0], wr[0]);
        for (int64_t c = 1; c < m; ++c) {
            acc = ggml_cuda_add_mul_rn(acc, er[c * ne0], wr[c]);
        }
        dst[idx] = acc;
    }
}

static __device__ __forceinline__ float hc_softplus(float x) {
    return (x > 20.0f) ? x : logf(1.0f + expf(x));   // identical to unary.cu op_softplus
}

// sx / sdst, ns <= n: the beta sigmoid that follows the gate in the graph (ns = 0: none), as unary.cu op_sigmoid
static __global__ void k_gdn_gate(const float * x, const float * b, const float * a, float * dst, const int64_t n, const int64_t ne0,
        const float * sx, float * sdst, const int64_t ns) {
    const int64_t nmax = n > ns ? n : ns;
    const int64_t stride = (int64_t) blockDim.x * gridDim.x;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < nmax; i += stride) {
        if (i < n) {
            const int64_t r = i % ne0;
            dst[i] = __fmul_rn(hc_softplus(__fadd_rn(x[i], b[r])), a[r]);
        }
        if (i < ns) {   // sdst may be x (same base) only when ns == n; x[i] was read above
            sdst[i] = hc_sigmoid(sx[i]);
        }
    }
}

void ggml_cuda_op_mul_sigmoid(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * g, const ggml_tensor * y, ggml_tensor * dst) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 && g->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(x) && ggml_is_contiguous(g) && ggml_is_contiguous(dst));
    GGML_ASSERT(!y || (y->type == GGML_TYPE_F32 && ggml_is_contiguous(y)));
    const bool per_col = g->ne[0] == 1 && x->ne[0] != 1;
    const int64_t n = ggml_nelements(dst);
    block_q8_1 * q8 = y ? nullptr : ggml_cuda_q8_side_reserve(ctx, dst, n);
    k_mul_sigmoid<<<hc_grid(n), HC_BLOCK, 0, ctx.stream()>>>((const float *) x->data, (const float *) g->data, y ? (const float *) y->data : nullptr,
            (float *) dst->data, q8, n, x->ne[0], per_col);
}

void ggml_cuda_op_weighted_sum(ggml_backend_cuda_context & ctx, const ggml_tensor * e, const ggml_tensor * w,
        int64_t ne0, int64_t m, int64_t nt, ggml_tensor * dst) {
    GGML_ASSERT(e->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(e) && ggml_is_contiguous(w) && ggml_is_contiguous(dst));
    const int64_t n = ne0 * nt;
    k_weighted_sum<<<hc_grid(n), HC_BLOCK, 0, ctx.stream()>>>((const float *) e->data, (const float *) w->data, (float *) dst->data, ne0, m, nt);
}

void ggml_cuda_op_gdn_gate(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * b,
        const ggml_tensor * a, ggml_tensor * dst, ggml_tensor * sig) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 && b->type == GGML_TYPE_F32 && a->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(x) && ggml_is_contiguous(b) && ggml_is_contiguous(a) && ggml_is_contiguous(dst));
    const int64_t n  = ggml_nelements(dst);
    const int64_t ns = sig ? ggml_nelements(sig) : 0;
    k_gdn_gate<<<hc_grid(std::max(n, ns)), HC_BLOCK, 0, ctx.stream()>>>((const float *) x->data, (const float *) b->data, (const float *) a->data,
            (float *) dst->data, n, x->ne[0], sig ? (const float *) sig->src[0]->data : nullptr, sig ? (float *) sig->data : nullptr, ns);
}
