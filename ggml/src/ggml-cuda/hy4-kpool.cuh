#pragma once

#include "common.cuh"

void ggml_cuda_op_hy4_kpool(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_hy4_cell_list(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_hy4_cell_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
