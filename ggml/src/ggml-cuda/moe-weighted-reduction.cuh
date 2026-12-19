#include "common.cuh"

void ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         experts,
                                         const ggml_tensor *         expert_scale,
                                         const ggml_tensor *         weights,
                                         ggml_tensor *               dst);

// halo-hybrid: fused MoE weighted reduction + RMSNorm + MUL(norm_w) (+ padded q8_side_store)
void ggml_cuda_op_moe_weighted_reduction_rms_norm(ggml_backend_cuda_context & ctx,
                                                  const ggml_tensor *         experts,
                                                  const ggml_tensor *         expert_scale,
                                                  const ggml_tensor *         weights,
                                                  const ggml_tensor *         norm_w,
                                                  float                       eps,
                                                  ggml_tensor *               dst);
