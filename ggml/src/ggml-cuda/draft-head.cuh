#pragma once

#include "common.cuh"

// halo-hybrid: 1-bit sign-shortlist draft head (adapted from gufo-org/gufo #2263).
// Builds a ~51 MiB 1-bit sign copy of the top-1536 highest-energy input columns of
// output.weight (Q6_K or Q8_0) once on first use, ranks all vocab rows in 2048-row
// chunks to select 16 candidates/chunk (2048 candidates at 262k vocab, ~99.9% argmax
// recall), and evaluates exact Q6_K/Q8_0 dot products only on those candidate rows.
// Only invoked on MTP draft output MUL_MAT nodes explicitly tagged with op_params[1] == 1.

struct ggml_cuda_draft_head_cache;

void ggml_cuda_draft_head_cache_free(ggml_backend_cuda_context & ctx);

bool ggml_cuda_draft_head_mul_mat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * src0,
        const ggml_tensor         * src1,
        ggml_tensor               * dst);
