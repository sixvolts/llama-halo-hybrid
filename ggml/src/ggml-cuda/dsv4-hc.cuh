#include "common.cuh"
#include "ggml.h"

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
void ggml_cuda_op_dsv4_hc_mix(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// halo-hybrid: DSV4_HC_MIX with the preceding DSV4_HC_POST (hc_post, whose dst is the prologue's x; may be null) and
// the following RMS_NORM -> MUL(w) of the pre-mix row (rms_norm/mul; may be null) in the same launch. The MUL's dst
// also gets a registered q8_1 copy at <= 8 tokens. write_out=false skips the un-normed row (only the norm reads it).
void ggml_cuda_op_dsv4_hc_mix_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * hc_post, const ggml_tensor * rms_norm, ggml_tensor * mul, bool write_out);

// halo-hybrid: allocates and zeroes ctx.hc_mix_scratch once (graph-compute start, before capture); the split
// DSV4_HC_MIX kernel falls back to the one-block-per-token kernel while it is null
void ggml_cuda_dsv4_hc_mix_scratch_init(ggml_backend_cuda_context & ctx);

// halo-hybrid: fused small-stream (S <= 8, e.g. NemoChonk S=3) hyper-connection read+RMSNorm and write
void ggml_cuda_hc_stream_read_rms_norm(ggml_backend_cuda_context & ctx,
        const ggml_tensor * weights, const ggml_tensor * streams, const ggml_tensor * norm_w,
        ggml_tensor * dst, float eps);
void ggml_cuda_hc_stream_write(ggml_backend_cuda_context & ctx,
        const ggml_tensor * mix, const ggml_tensor * streams,
        const ggml_tensor * weights, const ggml_tensor * update,
        ggml_tensor * dst);
void ggml_cuda_hc_stream_write_read_rms_norm(ggml_backend_cuda_context & ctx,
        const ggml_tensor * mix, const ggml_tensor * streams,
        const ggml_tensor * w_write, const ggml_tensor * update,
        ggml_tensor * dst_streams,
        const ggml_tensor * w_read, const ggml_tensor * norm_w,
        ggml_tensor * dst_norm, float eps);

// halo-hybrid: fused GDP output: strided view [v, h, n_tokens] -> silu(gate) * out -> RMSNorm(v) * ssm_norm + q8_side_store
void ggml_cuda_gdp_out_gate_rms_norm(ggml_backend_cuda_context & ctx,
        const ggml_tensor * out_view, const ggml_tensor * gate, const ggml_tensor * norm_w,
        ggml_tensor * dst, float eps);
