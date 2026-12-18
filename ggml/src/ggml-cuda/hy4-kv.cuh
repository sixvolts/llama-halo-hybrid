#pragma once

#include "common.cuh"

void ggml_cuda_op_hy4_kv_store(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_hy4_kv_union(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_hy4_kv_gather(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
