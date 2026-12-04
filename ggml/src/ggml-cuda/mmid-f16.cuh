#pragma once
#include "common.cuh"

// halo-hybrid: F16-WMMA routed expert GEMM (adapted from gufo, MIT) - see mmid-f16.cu. Returns false when not taken.
bool ggml_cuda_mmid_f16_enabled();
// would ggml_cuda_mmid_f16 take this MUL_MAT_ID node (no launch)
bool ggml_cuda_mmid_f16_takes(ggml_backend_cuda_context & ctx, const ggml_tensor * node);
bool ggml_cuda_mmid_f16(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                        const ggml_tensor * ids, ggml_tensor * dst);
// gate + up + swiglu + down of one routed MoE block in two launches (paired gate/up, then down on its F16 output).
// x16_override: pre-existing contiguous [k, n_tokens] F16 input (e.g. from LLAMA_MOE_F16_CROSS), skipping src1 conversion.
// reduce_weights / reduce_out: when both non-null, fuse the trailing weighted_sum across experts directly into down's
// epilogue via atomicAdd into reduce_out [m_down, n_tokens], skipping down's [m_down, n_used, n_tokens] write & read.
bool ggml_cuda_mmid_f16_moe(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
                            const ggml_tensor * glu, ggml_tensor * down, const half * x16_override = nullptr,
                            const ggml_tensor * reduce_weights = nullptr, ggml_tensor * reduce_out = nullptr);
