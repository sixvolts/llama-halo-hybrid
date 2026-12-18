#pragma once

#include "common.cuh"
#include "ggml.h"

// Hy4 Flash glue fusions. Each replaces a chain of small per-layer launches on the
// R9700 trunk and MTP draft block (decode/verify), with prefill widths added where noted.

// RMS_NORM(kv_cmpr) -> MUL(w_kv) + [neox reorder] + ROPE(k_pe) -> CONCAT(Kcur) -> [HY4_KV_STORE] + [SET_ROWS]
void ggml_cuda_op_hy4_mla_kv_prep(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * kv_cmpr_pe,
        const ggml_tensor * w_kv,
        float               eps,
        const ggml_tensor * rope,
        bool                neox_reorder,
        const ggml_tensor * kv_store,   // GGML_OP_HY4_KV_STORE, may be null
        const ggml_tensor * set_rows);  // GGML_OP_SET_ROWS, may be null

// [neox reorder] + ROPE(q_pe) -> CONCAT(q_nope_absorbed, q_pe) [+ direct F16 side copy for MLA64]
void ggml_cuda_op_hy4_mla_q_prep(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * q_nope_abs, // [512, n_head, nt] permuted view of [512, nt, n_head]
        const ggml_tensor * q_pe_src,   // [n_rot, n_head, nt] view of q
        const ggml_tensor * rope,
        bool                neox_reorder,
        ggml_tensor       * dst_f32,    // CONCAT dst [576, n_head, nt], may be null when dst_f16 is sole consumer
        half              * dst_f16);   // optional [576, n_head, nt] F16 side buffer for flash_attn_mla64

// wk_b * q_nope + q_pe RoPE -> direct F16 [nt, n_head, 576] MLA64 side buffer (RDNA3.5 prefill)
void ggml_cuda_op_hy4_mla_absorb(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * wk_b,
        const ggml_tensor * q_nope,     // [192, nt, n_head] view of q
        const ggml_tensor * q_pe_src,   // [n_rot, n_head, nt] view of q
        const ggml_tensor * rope,
        bool                neox_reorder,
        half              * dst_f16);   // [nt, n_head, 576] F16 side buffer

// wv_b per head on the F32 attention output, sigmoid gate in the epilogue, binary16 [nt, n_head*256] output
void ggml_cuda_op_hy4_attn_tail(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * wv_b,
        const ggml_tensor * attn,       // FLASH_ATTN_EXT dst [512, n_head, nt]
        const ggml_tensor * gate,       // raw gate logits [n_head*256, nt]
        const half        * attn16,     // optional F16 attention output (nullptr: read attn F32)
        half              * dst_f16);   // [nt, n_head*256] token-major F16 side buffer

// RMS_NORM(ik) -> MUL(w_knorm) -> MUL_MAT(W_v) + MUL_MAT(W_g) -> CONCAT -> SET_ROWS(k_lid F16)
void ggml_cuda_op_hy4_indexer_k_prep(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * ik,
        const ggml_tensor * w_knorm,
        float               eps,
        const ggml_tensor * w_v,
        const ggml_tensor * w_g,
        const ggml_tensor * set_rows);

// CONT(front) + CONT(back) [+ neox reorder] + ROPE(back) + CONCAT(front, back) for indexer Q
void ggml_cuda_op_hy4_indexer_q_rope(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * iq_src,     // [128, n_head, nt] F32 contiguous
        const ggml_tensor * rope,
        bool                neox_reorder,
        ggml_tensor       * dst);       // [128, n_head, nt] F32 contiguous

// Engram apply: ADD(kv_mm, kv_b) -> key/value norms + gated dot + signal * (gate + hc_scale) * any_valid + x
void ggml_cuda_op_hy4_engram_apply(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * x,          // [n_embd, hc, nt] F32
        const ggml_tensor * kv_mm,      // [n_embd*(hc+1), nt] F32 (before reshape/bias)
        const ggml_tensor * kv_b,       // [n_embd, hc+1] F32
        const ggml_tensor * engram_gate,// [n_embd, hc] F32
        const ggml_tensor * pre_gamma,  // [n_embd] F32
        const ggml_tensor * hc_scale,   // [n_embd, hc] F32
        const ggml_tensor * valid,      // [n_cols*nt] F32
        int                 n_cols,
        float               eps,
        ggml_tensor       * dst);       // [n_embd, hc, nt] F32

// MTP draft entry: RMS_NORM(e)*w_e + RMS_NORM(h)*w_h + CONCAT(e, h, 0) + q8_side for eh_proj
void ggml_cuda_op_hy4_mtp_eh_norm(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * e,
        const ggml_tensor * w_e,
        const ggml_tensor * h,
        const ggml_tensor * w_h,
        float               eps,
        ggml_tensor       * dst);

// Draft/dense sublayer boundary: RMS_NORM(x)*w1 + ADD(res) -> add_dst, then RMS_NORM(add_dst)*w2 -> norm_dst + q8_side
void ggml_cuda_op_hy4_norm_add_norm(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * x,
        const ggml_tensor * w1,
        float               eps1,
        const ggml_tensor * res,
        ggml_tensor       * add_dst,
        const ggml_tensor * w2,
        float               eps2,
        ggml_tensor       * norm_dst);

// Allocates ctx.mla_q16_buf once before graph capture on RDNA4.
void ggml_cuda_mla_q16_init(ggml_backend_cuda_context & ctx);
