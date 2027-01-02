#pragma once

#include "common.cuh"

// halo-hybrid: PopSieve v2 4-bit udot8 X x 1-bit W draft-head shortlist + exact Stage-2 rerank.
// Supports Q4_K, Q6_K, and Q8_0 output heads (N <= 32, K <= 8192, V >= 32768) on wave32 GPUs.
// Only invoked on draft output MUL_MAT nodes explicitly tagged with op_params[1] == GGML_HINT_DRAFT_HEAD.

struct ggml_cuda_draft_head_cache;

void ggml_cuda_draft_head_cache_free(ggml_backend_cuda_context & ctx);

bool ggml_cuda_draft_head_mul_mat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * src0,
        const ggml_tensor         * src1,
        ggml_tensor               * dst);

// Fused compact path for DFlash2 selector: MUL_MAT(GGML_HINT_DRAFT_HEAD) -> TOP_K -> GET_ROWS.
// Skips full-vocab -INFINITY fill, full-vocab scatter, full-vocab TOP_K, and GET_ROWS by
// evaluating Stage-2 exact logits into a compact [M, N] scratch buffer and running an in-register
// top-k directly into dst_ids ([top_k, N] I32) and dst_vals ([1, top_k, N] F32).
bool ggml_cuda_draft_head_topk_fused(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * src0,
        const ggml_tensor         * src1,
        const ggml_tensor         * mm_node,
        ggml_tensor               * dst_ids,
        ggml_tensor               * dst_vals);

// Internal custom ops for Joint DSpark shortlist (1b-Had output.weight + 2b markov_w2):
//   - "ggml_internal_dspark_base_scores"
//   - "ggml_internal_dspark_joint_topk"
//   - "ggml_internal_dspark_unpack_ids"
bool ggml_cuda_draft_head_custom_op_supported(int device, const ggml_tensor * op);
bool ggml_cuda_draft_head_custom_op_graph_ready(const ggml_backend_cuda_context & ctx, const ggml_tensor * op);
bool ggml_cuda_draft_head_custom_op(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
