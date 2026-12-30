#pragma once

#include "common.cuh"

// 3-stage RaBitQ output-head screening for wide vocabularies (adapted from Gufo #2455/#2580/#2652).
// Computes exact logits for every vocab row with logit >= l_max + margin (probabilistic 8.32-sigma
// upper bound: < 2^-50 miss probability per row) and writes -INFINITY for pruned rows.
// Only invoked on output MUL_MAT nodes explicitly tagged with op_params[1] == 2 (margin packed in
// op_params[2]).

struct ggml_cuda_head_screen_cache;

void ggml_cuda_head_screen_cache_free(ggml_backend_cuda_context & ctx);

bool ggml_cuda_head_screen_mul_mat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * src0,
        const ggml_tensor         * src1,
        ggml_tensor               * dst);
