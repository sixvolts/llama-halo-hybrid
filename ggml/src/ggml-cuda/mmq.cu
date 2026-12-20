#include "common.cuh"
#include "mmq.cuh"
#include "hc.cuh"
#include "quantize.cuh"
#include "softcap.cuh"
#include "mmid.cuh"
#include "mmvq.cuh"

#include <cstdint>

// GGML_CUDA_MMQ_MOE_J_FACTOR=f (default 1, 0 = off): size the MoE column tile for f x the expected tokens per
// expert instead of the whole ubatch (mul_mat_q_switch_J); the grid still covers every column
static int64_t ggml_cuda_mmq_moe_ncols_hint(const int64_t n_tokens, const int64_t n_expert_used, const int64_t n_expert) {
    static const float factor = (float) ggml_env_float("GGML_CUDA_MMQ_MOE_J_FACTOR", 1.0);
    if (factor <= 0.0f || n_expert <= 0) {
        return 0;
    }
    const int64_t expected = (n_tokens * n_expert_used + n_expert - 1) / n_expert;
    return std::max<int64_t>(8, (int64_t) (factor * expected));
}

static void ggml_cuda_mul_mat_q_switch_type(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
    switch (args.type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_q_case<GGML_TYPE_Q1_0>(ctx, args, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_q_case<GGML_TYPE_Q2_0>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_q_case<GGML_TYPE_Q4_0>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_q_case<GGML_TYPE_Q4_1>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_q_case<GGML_TYPE_Q5_0>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_q_case<GGML_TYPE_Q5_1>(ctx, args, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_q_case<GGML_TYPE_Q8_0>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_Q2_K:
            mul_mat_q_case<GGML_TYPE_Q2_K>(ctx, args, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_q_case<GGML_TYPE_Q3_K>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_q_case<GGML_TYPE_Q4_K>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_q_case<GGML_TYPE_Q5_K>(ctx, args, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_q_case<GGML_TYPE_Q6_K>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_IQ1_S:
            mul_mat_q_case<GGML_TYPE_IQ1_S>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_q_case<GGML_TYPE_IQ2_XXS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_q_case<GGML_TYPE_IQ2_XS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_q_case<GGML_TYPE_IQ2_S>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_q_case<GGML_TYPE_IQ3_XXS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_q_case<GGML_TYPE_IQ3_S>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_q_case<GGML_TYPE_IQ4_XS>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_q_case<GGML_TYPE_IQ4_NL>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_MXFP4:
            mul_mat_q_case<GGML_TYPE_MXFP4>(ctx, args, stream);
            break;
        case GGML_TYPE_NVFP4:
            mul_mat_q_case<GGML_TYPE_NVFP4>(ctx, args, stream);
            break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

// Buffers of the MoE (MUL_MAT_ID) MMQ preparation, owned by the caller for the lifetime of the GEMM launches.
// Declared in allocation order so that they are released in reverse order.
struct mmq_moe_bufs {
    ggml_cuda_pool_alloc<int32_t> ids_src1;
    ggml_cuda_pool_alloc<int32_t> ids_dst;
    ggml_cuda_pool_alloc<int32_t> expert_bounds;
    ggml_cuda_pool_alloc<char>    src1_q8_1;
    ggml_cuda_pool_alloc<float>   src1_scale;

    explicit mmq_moe_bufs(ggml_cuda_pool & pool) :
        ids_src1(pool), ids_dst(pool), expert_bounds(pool), src1_q8_1(pool), src1_scale(pool) {}
};

// MoE preparation: sort the (token, slot) pairs by expert (mm_ids_helper) and quantize the activation rows in that
// order. Depends on src0 only through its type, shape and the fallback flag, so MUL_MAT_IDs that share src1, ids and
// the weight type/shape (gate and up) can share one preparation.
static mmq_args ggml_cuda_mmq_moe_prepare(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        const ggml_tensor * dst, mmq_moe_bufs & bufs, const float * softcap_params = nullptr) {
    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    const char  * src0_d = (const char  *) src0->data;
    const float * src1_d = (const float *) src1->data;
    float       *  dst_d = (float       *)  dst->data;

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const bool fallback = ne01 % 128 != 0;

    const bool use_native_fp4 = blackwell_mma_available(cc) && (src0->type == GGML_TYPE_MXFP4 || src0->type == GGML_TYPE_NVFP4);
    const size_t y_block_size       = use_native_fp4 ? sizeof(block_fp4_mmq) : sizeof(block_q8_1_mmq);
    const size_t y_values_per_block = use_native_fp4 ? QK_FP4_MMQ            : QK8_1_MMQ;

    GGML_ASSERT(ne13 == 1);
    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;
    GGML_ASSERT(ne1 == n_expert_used);

    bufs.ids_src1.alloc(ne_get_rows);
    bufs.ids_dst.alloc(ne_get_rows + MMQ_J_MAX - 1); // a J-wide tile reads up to J - 1 entries past the end (upstream #29953)
    bufs.expert_bounds.alloc(ne02 + 1);
    ggml_cuda_pool_alloc<int32_t> & ids_src1      = bufs.ids_src1;
    ggml_cuda_pool_alloc<int32_t> & ids_dst       = bufs.ids_dst;
    ggml_cuda_pool_alloc<int32_t> & expert_bounds = bufs.expert_bounds;

    // gate/up activations are broadcast across experts (ne11 == 1): quantize each token once and
    // scatter to its slots. ids_src1 then holds the inverse map (token slot -> compact row).
    const bool dedup_bcast = ne11 == 1 && n_expert_used > 1;

    {
        GGML_ASSERT(ids->nb[0] == ggml_element_size(ids));
        const int si1  = ids->nb[1] / ggml_element_size(ids);
        const int sis1 = nb12 / nb11;

        ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), expert_bounds.get(),
            ne02, ne12, n_expert_used, ne11, si1, sis1, /*write_inverse =*/ dedup_bcast, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    const size_t nbytes_src1_q8_1 = ne12*n_expert_used*ne10_padded * y_block_size/y_values_per_block + ggml_cuda_mmq_src1_padding();
    bufs.src1_q8_1.alloc(nbytes_src1_q8_1);
    ggml_cuda_pool_alloc<char>  & src1_q8_1  = bufs.src1_q8_1;
    ggml_cuda_pool_alloc<float> & src1_scale = bufs.src1_scale;
    if (src0->type == GGML_TYPE_NVFP4 && use_native_fp4) {
        src1_scale.alloc(ne12*n_expert_used);
    }

    const int64_t ne11_flat = ne12*n_expert_used;
    const int64_t ne12_flat = 1;
    const int64_t ne13_flat = 1;

    {
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;

        if (use_native_fp4) {
            static constexpr size_t align_float8 = 32;
            const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, align_float8);
            if (dedup_bcast) {
                quantize_scatter_mmq_fp4_cuda(src1_d, ids_src1.get(), src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10,
                                        /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
            } else {
                quantize_mmq_fp4_cuda(src1_d, ids_src1.get(), src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13,
                                        ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
            }
        } else if (dedup_bcast) {
            GGML_ASSERT(softcap_params == nullptr);
            quantize_scatter_mmq_q8_1_cuda(src1_d, ids_src1.get(), src1_q8_1.get(), src0->type, ne10,
                                    /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
        } else if (softcap_params != nullptr) {
            quantize_mmq_q8_1_softcap_relu_sqr_cuda(src1_d, ids_src1.get(), src1_q8_1.get(), src0->type, ne10, s11, s12, s13,
                                   ne10_padded, ne11_flat, ne12_flat, ne13_flat, softcap_params[0], softcap_params[1], stream);
        } else {
            quantize_mmq_q8_1_cuda(src1_d, ids_src1.get(), src1_q8_1.get(), src0->type, ne10, s11, s12, s13,
                                   ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    static_assert(QK_FP4_MMQ == 8 * QK_MXFP4, "QK_FP4_MMQ needs to be 8 * QK_MXFP4");
    const int64_t s12 = use_native_fp4 ? ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                         ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
    const int64_t s13 = ne12*s12;

    // Each expert only sees ne12*n_expert_used/ne02 tokens on average.
    // On RDNA3 and RDNA4 it is faster to pick the tile size against this value instead of ne12.
    // halo-hybrid: measured on gfx1151 (RDNA3.5) as well, so the hint applies to every arch; GGML_CUDA_MMQ_MOE_J_FACTOR
    // scales the expected count (0 restores ne12)
    int64_t ncols_opt = ggml_cuda_mmq_moe_ncols_hint(ne12, n_expert_used, ne02);
    if (ncols_opt <= 0) {
        ncols_opt = ne12;
    }
    GGML_UNUSED(cc);

    // Note that ne02 is used instead of ne12 because the number of y channels determines the z dimension of the CUDA grid.
    return {
        src0_d, src0->type, (const int *) src1_q8_1.get(), ids_dst.get(), expert_bounds.get(), dst_d,
        src1_scale.ptr,
        ne00, ne01, ne_get_rows, s01, ne_get_rows, s1,
        ne02, ne02, s02, s12, s2,
        ne03, ne13, s03, s13, s3,
        ne12, ncols_opt};
}


static void ggml_cuda_mul_mat_q_impl(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const float * softcap_params) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    const char  * src0_d = (const char  *) src0->data;
    const float * src1_d = (const float *) src1->data;
    float       *  dst_d = (float       *)  dst->data;

    // If src0 is a temporary compute buffer, clear any potential padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const bool fallback = ne01 % 128 != 0;

    const bool use_native_fp4 = blackwell_mma_available(cc) && (src0->type == GGML_TYPE_MXFP4 || src0->type == GGML_TYPE_NVFP4);
    const size_t y_block_size       = use_native_fp4 ? sizeof(block_fp4_mmq) : sizeof(block_q8_1_mmq);
    const size_t y_values_per_block = use_native_fp4 ? QK_FP4_MMQ            : QK8_1_MMQ;

    if (!ids) {
        const size_t nbytes_src1_q8_1 = ne13*ne12 * ne11*ne10_padded * y_block_size/y_values_per_block + ggml_cuda_mmq_src1_padding();
        ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
        const char * src1_q8_1_pre = nullptr;
        ggml_cuda_pool_alloc<float> src1_scale(ctx.pool());
        if (src0->type == GGML_TYPE_NVFP4 && use_native_fp4) {
            src1_scale.alloc(ne13*ne12*ne11);
        }

        {
            const int64_t s11 = src1->nb[1] / ts_src1;
            const int64_t s12 = src1->nb[2] / ts_src1;
            const int64_t s13 = src1->nb[3] / ts_src1;
            if (use_native_fp4) {
                src1_q8_1.alloc(nbytes_src1_q8_1);
                static constexpr size_t align_float8 = 32;
                const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, align_float8);
                static_assert(sizeof(block_fp4_mmq) == 4 * sizeof(block_q8_1));
                quantize_mmq_fp4_cuda(src1_d, nullptr, src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13, ne10_padded,
                                        ne11, ne12, ne13, stream);

            } else if (softcap_params == nullptr && (src1_q8_1_pre = ggml_cuda_mmq_side_find(ctx, src1, src0->type)) != nullptr) {
                // halo-hybrid: the producer already wrote this exact copy (hc.cu, k_hc_combine_norm / k_gdn_out_norm_gate)
            } else {
                src1_q8_1.alloc(nbytes_src1_q8_1);
                if (softcap_params != nullptr) {
                    quantize_mmq_q8_1_softcap_relu_sqr_cuda(src1_d, nullptr, src1_q8_1.get(), src0->type, ne10, s11, s12, s13, ne10_padded,
                                           ne11, ne12, ne13, softcap_params[0], softcap_params[1], stream);
                } else {
                    quantize_mmq_q8_1_cuda(src1_d, nullptr, src1_q8_1.get(), src0->type, ne10, s11, s12, s13, ne10_padded,
                                           ne11, ne12, ne13, stream);
                }
            }
            CUDA_CHECK(cudaGetLastError());
        }

        // Stride depends on quantization format
        const int64_t s12 = use_native_fp4 ?
                                ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
        const int64_t s13 = ne12*s12;

        const mmq_args args = {
            src0_d, src0->type, (const int *) (src1_q8_1_pre ? src1_q8_1_pre : src1_q8_1.ptr), nullptr, nullptr, dst_d,
            src0->type == GGML_TYPE_NVFP4 && use_native_fp4 ? src1_scale.ptr : nullptr,
            ne00, ne01, ne1, s01, ne11, s1,
            ne02, ne12, s02, s12, s2,
            ne03, ne13, s03, s13, s3,
            ne1, ne1};
        ggml_cuda_mul_mat_q_switch_type(ctx, args, stream);
        return;
    }

    mmq_moe_bufs bufs(ctx.pool());
    const mmq_args args = ggml_cuda_mmq_moe_prepare(ctx, src0, src1, ids, dst, bufs, softcap_params);
    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream);
}

void ggml_cuda_mul_mat_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst) {
    ggml_cuda_mul_mat_q_impl(ctx, src0, src1, ids, dst, nullptr);
}

void ggml_cuda_mul_mat_q_softcap_relu_sqr(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const float scale, const float softcap) {
    const float sc_params[2] = { scale, softcap };
    ggml_cuda_mul_mat_q_impl(ctx, src0, src1, ids, dst, sc_params);
}

// GGML_CUDA_MMQ_GATEUP: 0 off, 1 gate/up share one quantize + expert sort, 2 (default) fused gate+up+GLU kernel
static int ggml_cuda_mmq_gate_up_mode() {
    static const int mode = (int) ggml_env_int("GGML_CUDA_MMQ_GATEUP", 2);
    return mode;
}

int ggml_cuda_mul_mat_q_gate_up(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up, ggml_tensor * glu) {
    const int mode = ggml_cuda_mmq_gate_up_mode();
    if (mode <= 0) {
        return 0;
    }

    const ggml_tensor * src0_g = gate->src[0];
    const ggml_tensor * src0_u = up->src[0];
    const ggml_tensor * src1   = gate->src[1];
    const ggml_tensor * ids    = gate->src[2];

    // the caller (ggml_cuda_should_fuse_mul_mat) checked: same weight type, shape and strides, same src1 and ids
    if (gate->op != GGML_OP_MUL_MAT_ID || up->op != GGML_OP_MUL_MAT_ID || up->src[1] != src1 || up->src[2] != ids ||
            src0_g->type != src0_u->type || !ggml_are_same_shape(src0_g, src0_u) || !ggml_are_same_stride(src0_g, src0_u)) {
        return 0;
    }
    if (!ggml_is_quantized(src0_g->type) || src1->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 ||
            ids->type != GGML_TYPE_I32 || ids->nb[0] != ggml_type_size(GGML_TYPE_I32)) {
        return 0;
    }
    if (!ggml_is_contiguous(gate) || !ggml_is_contiguous(up) || !ggml_are_same_shape(gate, up) ||
            src0_g->nb[0] != ggml_type_size(src0_g->type) || src1->nb[0] != sizeof(float) || src1->ne[3] != 1) {
        return 0;
    }
    // weights in a compute buffer would need their padding cleared (see ggml_cuda_mul_mat_q)
    if (ggml_backend_buffer_get_usage(src0_g->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE ||
            ggml_backend_buffer_get_usage(src0_u->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return 0;
    }

    // only where ggml_cuda_mul_mat_id would take MMQ for both
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int64_t n_tokens = src1->ne[2];
    // rev/decode-profile: GGML_CUDA_MMQ_GATEUP_DECODE=1 also takes the verify widths at which mul_mat_id already runs MMQ
    // (n_tokens above the type's MMVQ cap: 3..8 for q4_K on RDNA3.5), instead of two separately prepared GEMMs
    static const bool decode_widths = ggml_env_int("GGML_CUDA_MMQ_GATEUP_DECODE", 0) > 0;
    const bool vec_width = decode_widths ? n_tokens <= get_mmvq_mmid_max_batch(src0_g->type, cc) : n_tokens <= MMVQ_MAX_BATCH_SIZE;
    if (vec_width || !ggml_cuda_should_use_mmq(src0_g->type, cc, n_tokens, src0_g->ne[2])) {
        return 0;
    }
    if (blackwell_mma_available(cc) && (src0_g->type == GGML_TYPE_MXFP4 || src0_g->type == GGML_TYPE_NVFP4)) {
        return 0;
    }

    cudaStream_t stream = ctx.stream();

    mmq_moe_bufs bufs(ctx.pool());
    mmq_args args = ggml_cuda_mmq_moe_prepare(ctx, src0_g, src1, ids, gate, bufs);

    if (mode >= 2 && glu && glu->op == GGML_OP_GLU && glu->type == GGML_TYPE_F32 && ggml_is_contiguous(glu) &&
            ggml_are_same_shape(glu, gate) && glu->src[0] == gate && glu->src[1] == up && ggml_get_op_params_i32(glu, 1) == 0) {
        const ggml_glu_op glu_op = ggml_get_glu_op(glu);
        if (glu_op == GGML_GLU_OP_SWIGLU || glu_op == GGML_GLU_OP_GEGLU || glu_op == GGML_GLU_OP_SWIGLU_OAI ||
                glu_op == GGML_GLU_OP_SWIGLU_CLAMP) {
            mmq_args args_f = args;
            args_f.dst = (float *) glu->data;
            if (ggml_cuda_mul_mat_q_gate_up_fused(ctx, args_f, (const char *) src0_u->data, glu_op,
                    ggml_get_op_params_f32(glu, 2), ggml_get_op_params_f32(glu, 3), stream)) {
                return 3;
            }
        }
    }

    // shared preparation, two GEMMs; the GLU node runs on its own
    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream);
    args.x   = (const char *) src0_u->data;
    args.dst = (float *) up->data;
    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream);
    return 2;
}

bool ggml_cuda_should_use_mmq(enum ggml_type type, int cc, int64_t ne11, int64_t n_experts) {
#ifdef GGML_CUDA_FORCE_CUBLAS
    return false;
#endif // GGML_CUDA_FORCE_CUBLAS

    bool mmq_supported;

    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
// -------------------------------------------------
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
// -------------------------------------------------
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
// -------------------------------------------------
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
            mmq_supported = true;
            break;
        default:
            mmq_supported = false;
            break;
    }

    if (!mmq_supported) {
        return false;
    }

    // MMQ tiles require at least 48 KiB per-block shared memory; fall back to BLAS otherwise.
    {
        const int    id    = ggml_cuda_get_device();
        const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
        if (smpbo < 48 * 1024) {
            return false;
        }
    }

    if (turing_mma_available(cc)) {
        return true;
    }

    if (ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_DP4A) {
        // for MoE, mmq is faster even without native dp4a
        // TODO: check if cards older than pascal might benefit from this as well
        return cc >= GGML_CUDA_CC_PASCAL && n_experts > 0;
    }

#ifdef GGML_CUDA_FORCE_MMQ
    return true;
#endif //GGML_CUDA_FORCE_MMQ

    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return !fp16_mma_hardware_available(cc) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
    }

    if (amd_mfma_available(cc)) {
        // As of ROCM 7.0 rocblas/tensile performs very poorly on CDNA3 and hipblaslt (via ROCBLAS_USE_HIPBLASLT)
        // performs better but is currently suffering from a crash on this architecture.
        // TODO: Revisit when hipblaslt is fixed on CDNA3
        if (GGML_CUDA_CC_IS_CDNA3(cc)) {
            return true;
        }
        if (n_experts > 64 || ne11 <= 128) {
            return true;
        }
        if (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1) {
            return true;
        }
        if (ne11 <= 256 && (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K)) {
            return true;
        }
        return false;
    }

    if (amd_wmma_available(cc)) {
        if (GGML_CUDA_CC_IS_RDNA3(cc)) {
            // High expert counts are almost always better on MMQ due to
            //     the synchronization overhead in the cuBLAS/hipBLAS path:
            // https://github.com/ggml-org/llama.cpp/pull/18202
            if (n_experts >= 64) {
                return true;
            }

            // For some quantization types MMQ can have lower peak TOPS than hipBLAS
            //     so it's only faster for sufficiently small batch sizes:
            switch (type) {
                case GGML_TYPE_Q2_K:
                    return ne11 <= 128;
                case GGML_TYPE_Q6_K:
                    return ne11 <= (GGML_CUDA_CC_IS_RDNA3_0(cc) ? 128 : 256);
                case GGML_TYPE_IQ2_XS:
                case GGML_TYPE_IQ2_S:
                    return GGML_CUDA_CC_IS_RDNA3_5(cc) || ne11 <= 128;
                default:
                    return true;
            }
        }

        // For RDNA4 MMQ is consistently faster than dequantization + hipBLAS:
        // https://github.com/ggml-org/llama.cpp/pull/18537#issuecomment-3706422301
        return true;
    }

    // gfx900 (Vega 10), gfx909, and gfx90c lack native dp4a, losing to dequant + hipBLAS
    // for dense matrices; keep MMQ only for MoE, where the
    // hipBLAS path is much slower.
    if (cc == GGML_CUDA_CC_VEGA || GGML_CUDA_CC_IS_GCN_APU(cc)) {
        return n_experts > 0;
    }

    // MUSA: the MMQ kernels compute wrong values on PH1 (MTT S5000).
    if (cc == GGML_CUDA_CC_PH1) {
        return false;
    }

    return (!GGML_CUDA_CC_IS_CDNA(cc)) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
}
