#include "common.cuh"

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * w_override = nullptr, float w_scale = 1.0f);
bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst);
