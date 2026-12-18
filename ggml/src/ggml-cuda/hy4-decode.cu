#include "hy4-decode.cuh"
#include "hc.cuh"
#include "norm.cuh"
#include "fattn-common.cuh"

#include <cmath>
#include <cstring>

namespace {

struct hy4_rope_params {
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float corr_dims[2];
    float theta_scale;
    int   sections[4];
    bool  is_neox;
    bool  is_mrope;
    bool  is_imrope;
    bool  neox_reorder;
};

static hy4_rope_params hy4_extract_rope_params(const ggml_tensor * rope, bool neox_reorder) {
    hy4_rope_params p{};
    const int n_dims     = ((const int32_t *) rope->op_params)[1];
    const int mode       = ((const int32_t *) rope->op_params)[2];
    const int n_ctx_orig = ((const int32_t *) rope->op_params)[4];

    float freq_base = 10000.0f;
    float beta_fast = 0.0f;
    float beta_slow = 0.0f;
    memcpy(&freq_base,     (const int32_t *) rope->op_params +  5, sizeof(float));
    memcpy(&p.freq_scale,  (const int32_t *) rope->op_params +  6, sizeof(float));
    memcpy(&p.ext_factor,  (const int32_t *) rope->op_params +  7, sizeof(float));
    memcpy(&p.attn_factor, (const int32_t *) rope->op_params +  8, sizeof(float));
    memcpy(&beta_fast,     (const int32_t *) rope->op_params +  9, sizeof(float));
    memcpy(&beta_slow,     (const int32_t *) rope->op_params + 10, sizeof(float));
    memcpy(p.sections,     (const int32_t *) rope->op_params + 11, sizeof(int) * 4);

    p.is_mrope     = (mode & GGML_ROPE_TYPE_MROPE) != 0;
    p.is_imrope    = (mode == GGML_ROPE_TYPE_IMROPE);
    p.is_neox      = ((mode & GGML_ROPE_TYPE_NEOX) != 0) || p.is_mrope;
    p.neox_reorder = neox_reorder;
    p.theta_scale  = powf(freq_base, -2.0f / n_dims);
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, p.corr_dims);
    return p;
}

static __device__ __forceinline__ void hy4_rope_cs(
        const hy4_rope_params & rp, const int32_t * pos, const int t, const int n_tokens,
        const int pair, float & cos_t, float & sin_t) {
    float theta_base;
    if (rp.is_mrope) {
        const int sect_dims = rp.sections[0] + rp.sections[1] + rp.sections[2] + rp.sections[3];
        const int sec_w     = rp.sections[0] + rp.sections[1];
        const int sector    = pair % sect_dims;
        int plane = 3;
        if (rp.is_imrope) {
            if (sector % 3 == 1 && sector < 3 * rp.sections[1]) {
                plane = 1;
            } else if (sector % 3 == 2 && sector < 3 * rp.sections[2]) {
                plane = 2;
            } else if (sector % 3 == 0 && sector < 3 * rp.sections[0]) {
                plane = 0;
            } else {
                plane = 3;
            }
        } else {
            if (sector < rp.sections[0]) {
                plane = 0;
            } else if (sector < sec_w) {
                plane = 1;
            } else if (sector < sec_w + rp.sections[2]) {
                plane = 2;
            } else {
                plane = 3;
            }
        }
        theta_base = pos[t + plane * n_tokens] * powf(rp.theta_scale, (float) pair);
    } else {
        theta_base = pos[t] * powf(rp.theta_scale, (float) pair);
    }

    const float theta_interp = rp.freq_scale * theta_base;
    float theta  = theta_interp;
    float mscale = rp.attn_factor;
    if (rp.ext_factor != 0.0f) {
        const float y = ((float) pair - rp.corr_dims[0]) / fmaxf(0.001f, rp.corr_dims[1] - rp.corr_dims[0]);
        const float ramp_mix = (1.0f - fminf(1.0f, fmaxf(0.0f, y))) * rp.ext_factor;
        theta = theta_interp * (1.0f - ramp_mix) + theta_base * ramp_mix;
        mscale *= 1.0f + 0.1f * logf(1.0f / rp.freq_scale);
    }
    cos_t = cosf(theta) * mscale;
    sin_t = sinf(theta) * mscale;
}

static __device__ __forceinline__ void hy4_rope_rotate_pair(
        const float * x, const int half_rot, const int pair, const hy4_rope_params & rp,
        const int32_t * pos, const int t, const int n_tokens,
        int & out0, int & out1, float & r0, float & r1) {
    float x0, x1;
    if (rp.neox_reorder) {
        // hy_v4_flash_rope_to_neox gathers even elements to [0..half_rot) and odd to [half_rot..2*half_rot)
        x0   = x[2 * pair + 0];
        x1   = x[2 * pair + 1];
        out0 = pair;
        out1 = pair + half_rot;
    } else if (rp.is_neox) {
        x0   = x[pair];
        x1   = x[pair + half_rot];
        out0 = pair;
        out1 = pair + half_rot;
    } else {
        x0   = x[2 * pair + 0];
        x1   = x[2 * pair + 1];
        out0 = 2 * pair + 0;
        out1 = 2 * pair + 1;
    }
    float c, s;
    hy4_rope_cs(rp, pos, t, n_tokens, pair, c, s);
    r0 = x0 * c - x1 * s;
    r1 = x0 * s + x1 * c;
}



// Writes the binary16 [n_tokens, heads, 576] layout MlaPrefill reads straight from q and the q8_0 wk_b,
// so the F32 q_nope absorption, its concat with q_pe and mla_q_to_f16 are skipped. HEADS (32/64) heads of
// a 64-token block share each weight matrix; each wave owns 32 output rows (two 16-row WMMA tiles).
#if defined(RDNA3)
using hy4_abs_half16 = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using hy4_abs_float8 = __attribute__((__vector_size__(8 * sizeof(float)))) float;

static __device__ __forceinline__ hy4_abs_float8 hy4_abs_wmma(hy4_abs_half16 a, hy4_abs_half16 b, hy4_abs_float8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

static __device__ __forceinline__ hy4_abs_half16 hy4_abs_load16(const half * p) {
    union { hy4_abs_half16 h; uint4 u[2]; } v;
    v.u[0] = *reinterpret_cast<const uint4 *>(p);
    v.u[1] = *reinterpret_cast<const uint4 *>(p + 8);
    return v.h;
}

static __device__ __forceinline__ half2 hy4_abs_q8_pair(uint32_t qx, uint32_t sel) {
    const uint32_t bits = __builtin_amdgcn_perm(0x64006400u, qx, sel);
    const half2 h = *reinterpret_cast<const half2 *>(&bits);
    return __hfma2(h, __float2half2_rn(1.0f), __float2half2_rn(-1152.0f));
}

static __device__ __forceinline__ hy4_abs_half16 hy4_abs_q8_frag(const block_q8_0 * b, int half_k) {
    const uint4 raw = *reinterpret_cast<const uint4 *>(b->qs + half_k * 16);
    const uint32_t q0 = raw.x ^ 0x80808080u;
    const uint32_t q1 = raw.y ^ 0x80808080u;
    const uint32_t q2 = raw.z ^ 0x80808080u;
    const uint32_t q3 = raw.w ^ 0x80808080u;
    union { hy4_abs_half16 h; half2 h2[8]; } o;
    o.h2[0] = hy4_abs_q8_pair(q0, 0x07010500u);
    o.h2[1] = hy4_abs_q8_pair(q0, 0x07030502u);
    o.h2[2] = hy4_abs_q8_pair(q1, 0x07010500u);
    o.h2[3] = hy4_abs_q8_pair(q1, 0x07030502u);
    o.h2[4] = hy4_abs_q8_pair(q2, 0x07010500u);
    o.h2[5] = hy4_abs_q8_pair(q2, 0x07030502u);
    o.h2[6] = hy4_abs_q8_pair(q3, 0x07010500u);
    o.h2[7] = hy4_abs_q8_pair(q3, 0x07030502u);
    return o.h;
}
#endif

static __global__ void __launch_bounds__(512) hy4_mla_absorb_kernel(
        const char    * __restrict__ wk_b,        const int64_t wb1, const int64_t wb2,
        const float   * __restrict__ q_nope,      const int64_t sn_tok, const int64_t sn_head,
        const float   * __restrict__ q_pe_src,    const int64_t sq_tok, const int64_t sq_head,
        const int32_t * __restrict__ pos,         const hy4_rope_params rp,
        const int heads, const int n_tokens, const int nope, const int n_rot,
        half          * __restrict__ out16) {
#if defined(RDNA3)
    constexpr int kTok = 64;
    constexpr int kTiles = kTok / 16;
    constexpr int kOut = 512;
    constexpr int kOutPitch = kOut + 8;
    constexpr int kMaxK = 192;
    constexpr int kBlocks = kMaxK / 32;
    const int g  = (int) blockIdx.x;
    const int t0 = (int) blockIdx.y * kTok;
    const int tid = (int) threadIdx.x;
    const int wave = tid / 32;
    const int lane = tid % 32;
    const int row = lane % 16;
    const int half_id = lane / 16;
    const int o0 = wave * 32;

    __shared__ __align__(16) half xs[kTok * (kMaxK + 8)];
    __shared__ __align__(16) half os[16 * kOutPitch];
    const int pitch = nope + 8;
    const int head_k = nope + n_rot;
    const int row_out = kOut + n_rot;

    for (int c = tid % 64 * 4; c < nope; c += 256) {
        for (int r = tid / 64; r < kTok; r += 8) {
            const int t = min(t0 + r, n_tokens - 1);
            const float4 v = *reinterpret_cast<const float4 *>(
                    q_nope + (int64_t) t * sn_tok + (int64_t) g * sn_head + c);
            half * d = xs + r * pitch + c;
            d[0] = __float2half(v.x);
            d[1] = __float2half(v.y);
            d[2] = __float2half(v.z);
            d[3] = __float2half(v.w);
        }
    }

    const int k_block_bytes = (int) sizeof(block_q8_0); // 34
    const char * wbase = wk_b + (int64_t) g * wb2;
    const int mrow[2] = { o0 + row, o0 + 16 + row };
    const char * wrow[2] = { wbase + (int64_t) mrow[0] * wb1, wbase + (int64_t) mrow[1] * wb1 };
    float dv[2][kBlocks];
#pragma unroll
    for (int c = 0; c < 2; ++c) {
#pragma unroll
        for (int b = 0; b < kBlocks; ++b) {
            dv[c][b] = __half2float(((const block_q8_0 *) (wrow[c] + b * k_block_bytes))->d);
        }
    }
    hy4_abs_half16 bv[2];
    bv[0] = hy4_abs_q8_frag((const block_q8_0 *) wrow[0], 0);
    bv[1] = hy4_abs_q8_frag((const block_q8_0 *) wrow[1], 0);
    __syncthreads();

    hy4_abs_float8 acc[kTiles][2] = {};
    hy4_abs_float8 part[kTiles][2] = {};
    const int steps = nope / 16;
    for (int s = 0; s < steps; ++s) {
        const int kk = s * 16;
        hy4_abs_half16 nb[2] = { bv[0], bv[1] };
        if (s + 1 < steps) {
            const int sb = (s + 1) / 2;
            const int sh = (s + 1) & 1;
            nb[0] = hy4_abs_q8_frag((const block_q8_0 *) (wrow[0] + sb * k_block_bytes), sh);
            nb[1] = hy4_abs_q8_frag((const block_q8_0 *) (wrow[1] + sb * k_block_bytes), sh);
        }
#pragma unroll
        for (int r = 0; r < kTiles; ++r) {
            const hy4_abs_half16 a = hy4_abs_load16(xs + (r * 16 + row) * pitch + kk);
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                part[r][c] = hy4_abs_wmma(a, bv[c], part[r][c]);
            }
        }
        if (s % 2 == 1) {
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const float d = dv[c][s / 2];
#pragma unroll
                for (int r = 0; r < kTiles; ++r) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        acc[r][c][i] += d * part[r][c][i];
                    }
                    part[r][c] = {};
                }
            }
        }
        bv[0] = nb[0];
        bv[1] = nb[1];
    }

#pragma unroll
    for (int r = 0; r < kTiles; ++r) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                os[(2 * i + half_id) * kOutPitch + o0 + c * 16 + row] = __float2half(acc[r][c][i]);
            }
        }
        __syncthreads();
        for (int i = tid; i < 16 * (kOut / 8); i += 512) {
            const int rr = i / (kOut / 8);
            const int c  = i % (kOut / 8) * 8;
            const int t  = t0 + r * 16 + rr;
            if (t < n_tokens) {
                *reinterpret_cast<uint4 *>(out16 + ((int64_t) t * heads + g) * row_out + c) =
                    *reinterpret_cast<const uint4 *>(os + rr * kOutPitch + c);
            }
        }
        {
            const int rr   = tid / 32;
            const int pair = tid % 32;
            const int t    = t0 + r * 16 + rr;
            if (t < n_tokens && pair < n_rot / 2) {
                const float * pe = q_pe_src + (int64_t) t * sq_tok + (int64_t) g * sq_head;
                int o0r, o1r;
                float r0, r1;
                hy4_rope_rotate_pair(pe, n_rot / 2, pair, rp, pos, t, n_tokens, o0r, o1r, r0, r1);
                half * d = out16 + ((int64_t) t * heads + g) * row_out + kOut;
                d[o0r] = __float2half(r0);
                d[o1r] = __float2half(r1);
            }
        }
        __syncthreads();
    }
#else
    GGML_UNUSED_VARS(wk_b, wb1, wb2, q_nope, sn_tok, sn_head, q_pe_src, sq_tok, sq_head,
        pos, rp, heads, n_tokens, nope, n_rot, out16);
    NO_DEVICE_CODE;
#endif
}



template <bool HOST_IDX64>
static __global__ void __launch_bounds__(128) hy4_mla_kv_prep_kernel(
        const float   * __restrict__ kv_src,     const int64_t s_kv1,
        const float   * __restrict__ w_kv,       const float   eps,
        const int32_t * __restrict__ pos,        const int     n_tokens,
        const int                    kv_dim,     const int     n_rot,
        const hy4_rope_params        rp,
        half          * __restrict__ card_dst,   const int64_t card_stride,
        const int64_t * __restrict__ card_idxs,
        char          * __restrict__ host_dst,   const int64_t host_stride,
        const void    * __restrict__ host_idxs) {
    const int t   = blockIdx.x;
    const int tid = threadIdx.x;

    const float * row = kv_src + (int64_t) t * s_kv1;

    // kv_dim == 512 -> 128 threads x float4 matches rms_norm_f32<128> summation order bit-for-bit
    float4 x4 = make_float4(row[4*tid + 0], row[4*tid + 1], row[4*tid + 2], row[4*tid + 3]);
    float ss  = rms_norm_sumsq4(x4);
    __shared__ float s_sum[128 / WARP_SIZE];
    ss = block_reduce<block_reduce_method::SUM, 128>(ss, s_sum);
    const float scale = rsqrtf(ss / (float) kv_dim + eps);

    const float4 w4 = ((const float4 *) w_kv)[tid];
    const float r0 = (scale * x4.x) * w4.x;
    const float r1 = (scale * x4.y) * w4.y;
    const float r2 = (scale * x4.z) * w4.z;
    const float r3 = (scale * x4.w) * w4.w;

    const half2 h01 = make_half2(r0, r1);
    const half2 h23 = make_half2(r2, r3);
    half * card_row = card_dst ? (card_dst + card_idxs[t] * card_stride) : nullptr;
    half * host_row = nullptr;
    if (host_dst) {
        const int64_t hidx = HOST_IDX64 ? ((const int64_t *) host_idxs)[t] : (int64_t) ((const int32_t *) host_idxs)[t];
        host_row = (half *) (host_dst + hidx * host_stride);
    }

    if (card_row) {
        ((half2 *) card_row)[2*tid + 0] = h01;
        ((half2 *) card_row)[2*tid + 1] = h23;
    }
    if (host_row) {
        ((half2 *) host_row)[2*tid + 0] = h01;
        ((half2 *) host_row)[2*tid + 1] = h23;
    }

    const int half_rot = n_rot / 2;
    if (tid < half_rot) {
        int o0, o1;
        float k0, k1;
        hy4_rope_rotate_pair(row + kv_dim, half_rot, tid, rp, pos, t, n_tokens, o0, o1, k0, k1);
        const half hk0 = __float2half(k0);
        const half hk1 = __float2half(k1);
        if (card_row) {
            card_row[kv_dim + o0] = hk0;
            card_row[kv_dim + o1] = hk1;
        }
        if (host_row) {
            host_row[kv_dim + o0] = hk0;
            host_row[kv_dim + o1] = hk1;
        }
    }
}



static __global__ void __launch_bounds__(160) hy4_mla_q_prep_kernel(
        const float   * __restrict__ q_nope,     const int64_t sn1, const int64_t sn2,
        const float   * __restrict__ q_pe_src,   const int64_t sq1, const int64_t sq2,
        const int32_t * __restrict__ pos,        const int     n_head, const int n_tokens,
        const int                    nope_dim,   const int     n_rot,
        const hy4_rope_params        rp,
        float         * __restrict__ dst_f32,    const int64_t sd1, const int64_t sd2,
        half          * __restrict__ dst_f16) {
    const int h   = blockIdx.y;
    const int tid = threadIdx.x;
    const int d_tot = nope_dim + n_rot;
    const int half_rot = n_rot / 2;

    for (int dt = 0; dt < 8; ++dt) {
        const int t = (int) blockIdx.x * 8 + dt;
        if (t >= n_tokens) {
            break;
        }
        float * out32 = dst_f32 ? (dst_f32 + (int64_t) t * sd2 + (int64_t) h * sd1) : nullptr;
        half  * out16 = dst_f16 ? (dst_f16 + ((int64_t) t * n_head + h) * d_tot) : nullptr;

        if (tid < 128) {
            // nope_dim == 512: 128 threads x float4, coalesced along dim 0 of q_nope
            const float * src = q_nope + (int64_t) h * sn1 + (int64_t) t * sn2;
            const float4 v = ((const float4 *) src)[tid];
            if (out32) {
                ((float4 *) out32)[tid] = v;
            }
            if (out16) {
                ((half2 *) out16)[2*tid + 0] = make_half2(v.x, v.y);
                ((half2 *) out16)[2*tid + 1] = make_half2(v.z, v.w);
            }
        } else {
            const int pair = tid - 128;
            if (pair < half_rot) {
                const float * pe = q_pe_src + (int64_t) h * sq1 + (int64_t) t * sq2;
                int o0, o1;
                float r0, r1;
                hy4_rope_rotate_pair(pe, half_rot, pair, rp, pos, t, n_tokens, o0, o1, r0, r1);
                if (out32) {
                    out32[nope_dim + o0] = r0;
                    out32[nope_dim + o1] = r1;
                }
                if (out16) {
                    out16[nope_dim + o0] = __float2half(r0);
                    out16[nope_dim + o1] = __float2half(r1);
                }
            }
        }
    }
}



template <ggml_type WTYPE>
static __global__ void __launch_bounds__(256) hy4_indexer_k_prep_kernel(
        const float   * __restrict__ ik,       const int64_t s_ik1,
        const float   * __restrict__ w_knorm,  const float   eps,
        const void    * __restrict__ w_v,      const size_t  nb_v1,
        const void    * __restrict__ w_g,      const size_t  nb_g1,
        const int64_t * __restrict__ k_idxs,
        half          * __restrict__ dst,      const int64_t dst_stride) {
    // n_idx == 128; grid (n_tokens, 8): blocks 0..3 compute W_v rows 0..127, blocks 4..7 compute W_g rows 0..127.
    // block (32, 8): 8 warps, 4 rows per warp -> 32 rows per block.
    const int t    = blockIdx.x;
    const int blk  = blockIdx.y;
    const int lane = threadIdx.x;
    const int wv   = threadIdx.y;

    __shared__ float s_ik[128];

    if (wv == 0) {
        const float * row = ik + (int64_t) t * s_ik1;
        const float4 x4 = make_float4(row[4*lane + 0], row[4*lane + 1], row[4*lane + 2], row[4*lane + 3]);
        const float ss  = warp_reduce_sum(rms_norm_sumsq4(x4));
        const float scl = rsqrtf(ss / 128.0f + eps);
        const float4 w4 = ((const float4 *) w_knorm)[lane];
        ((float4 *) s_ik)[lane] = make_float4(
            (scl * x4.x) * w4.x, (scl * x4.y) * w4.y, (scl * x4.z) * w4.z, (scl * x4.w) * w4.w);
    }
    __syncthreads();

    const float4 xv = ((const float4 *) s_ik)[lane];
    const bool is_gate = blk >= 4;
    const int  row0    = (blk & 3) * 32 + wv * 4;
    const char * wbase = (const char *) (is_gate ? w_g : w_v);
    const size_t wnb1  = is_gate ? nb_g1 : nb_v1;
    half * drow = dst + k_idxs[t] * dst_stride + (is_gate ? 128 : 0);

#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int r = row0 + k;
        float4 w4;
        if constexpr (WTYPE == GGML_TYPE_F32) {
            w4 = ((const float4 *) (wbase + (size_t) r * wnb1))[lane];
        } else {
            constexpr dequantize_V_t deq = get_dequantize_V<WTYPE, float, 4>();
            deq(wbase + (size_t) r * wnb1, &w4, lane * 4);
        }
        float dot = xv.x * w4.x + xv.y * w4.y + xv.z * w4.z + xv.w * w4.w;
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            drow[r] = __float2half(dot);
        }
    }
}



static __global__ void __launch_bounds__(64) hy4_indexer_q_rope_kernel(
        const float   * __restrict__ src, const int64_t ss1, const int64_t ss2,
        const int32_t * __restrict__ pos, const int     n_tokens,
        const int                    n_nope, const int  n_rot,
        const hy4_rope_params        rp,
        float         * __restrict__ dst, const int64_t sd1, const int64_t sd2) {
    const int t   = blockIdx.x;
    const int h   = blockIdx.y;
    const int tid = threadIdx.x;

    const float * srow = src + (int64_t) t * ss2 + (int64_t) h * ss1;
    float       * drow = dst + (int64_t) t * sd2 + (int64_t) h * sd1;

    if (tid < n_nope) {
        drow[tid] = srow[tid];
    }
    const int half_rot = n_rot / 2;
    if (tid < half_rot) {
        int o0, o1;
        float r0, r1;
        hy4_rope_rotate_pair(srow + n_nope, half_rot, tid, rp, pos, t, n_tokens, o0, o1, r0, r1);
        drow[n_nope + o0] = r0;
        drow[n_nope + o1] = r1;
    }
}



static __global__ void __launch_bounds__(256) hy4_engram_apply_kernel(
        const float * __restrict__ x,          const int64_t sx1, const int64_t sx2,
        const float * __restrict__ kv_mm,      const int64_t sk1, const int64_t sk2,
        const float * __restrict__ kv_b,       const int64_t sb1,
        const float * __restrict__ egate,      const int64_t sg1,
        const float * __restrict__ pre_gamma,
        const float * __restrict__ hc_scale,   const int64_t sh1,
        const float * __restrict__ valid,      const int     n_cols,
        const int                  n_embd,     const int     hc,
        const float                eps,
        float       * __restrict__ dst,        const int64_t sd1, const int64_t sd2) {
    const int h   = blockIdx.x;
    const int t   = blockIdx.y;
    const int tid = threadIdx.x;

    float vsum = 0.0f;
    const float * vrow = valid + (int64_t) t * n_cols;
    for (int i = 0; i < n_cols; ++i) {
        vsum += vrow[i];
    }
    const float any_mask = (vsum > 0.0f) ? 1.0f : 0.0f;

    const float * x_row = x     + (int64_t) t * sx2 + (int64_t) h  * sx1;
    const float * k_row = kv_mm + (int64_t) t * sk2 + (int64_t) h  * sk1;
    const float * v_row = kv_mm + (int64_t) t * sk2 + (int64_t) hc * sk1;
    const float * kb_k  = kv_b  + (int64_t) h  * sb1;
    const float * kb_v  = kv_b  + (int64_t) hc * sb1;
    const float * eg_r  = egate + (int64_t) h  * sg1;
    const float * hs_r  = hc_scale + (int64_t) h * sh1;
    float       * d_row = dst   + (int64_t) t * sd2 + (int64_t) h  * sd1;

    constexpr int MAX_V = 4; // n_embd <= 4096 -> <= 4 float4s per thread at 256 threads
    float4 xv[MAX_V], kv[MAX_V], vv[MAX_V];
    float ss_x = 0.0f, ss_k = 0.0f, ss_v = 0.0f;
    const int n4 = n_embd / 4;

#pragma unroll
    for (int j = 0; j < MAX_V; ++j) {
        const int i = tid + j * 256;
        if (i < n4) {
            const float4 xi = ((const float4 *) x_row)[i];
            const float4 km = ((const float4 *) k_row)[i];
            const float4 bk = ((const float4 *) kb_k)[i];
            const float4 vm = ((const float4 *) v_row)[i];
            const float4 bv = ((const float4 *) kb_v)[i];
            const float4 ki = make_float4(km.x + bk.x, km.y + bk.y, km.z + bk.z, km.w + bk.w);
            const float4 vi = make_float4(vm.x + bv.x, vm.y + bv.y, vm.z + bv.z, vm.w + bv.w);
            xv[j] = xi; kv[j] = ki; vv[j] = vi;
            ss_x += rms_norm_sumsq4(xi);
            ss_k += rms_norm_sumsq4(ki);
            ss_v += rms_norm_sumsq4(vi);
        }
    }

    __shared__ float s_rx[256 / WARP_SIZE];
    __shared__ float s_rk[256 / WARP_SIZE];
    __shared__ float s_rv[256 / WARP_SIZE];
    __shared__ float s_rd[256 / WARP_SIZE];

    ss_x = block_reduce<block_reduce_method::SUM, 256>(ss_x, s_rx);
    ss_k = block_reduce<block_reduce_method::SUM, 256>(ss_k, s_rk);
    ss_v = block_reduce<block_reduce_method::SUM, 256>(ss_v, s_rv);

    const float scl_x = rsqrtf(ss_x / (float) n_embd + eps);
    const float scl_k = rsqrtf(ss_k / (float) n_embd + eps);
    const float scl_v = rsqrtf(ss_v / (float) n_embd + eps);

    float d_part = 0.0f;
#pragma unroll
    for (int j = 0; j < MAX_V; ++j) {
        const int i = tid + j * 256;
        if (i < n4) {
            const float4 eg = ((const float4 *) eg_r)[i];
            d_part += ((scl_x * xv[j].x) * (scl_k * kv[j].x)) * eg.x;
            d_part += ((scl_x * xv[j].y) * (scl_k * kv[j].y)) * eg.y;
            d_part += ((scl_x * xv[j].z) * (scl_k * kv[j].z)) * eg.z;
            d_part += ((scl_x * xv[j].w) * (scl_k * kv[j].w)) * eg.w;
        }
    }
    const float dot  = block_reduce<block_reduce_method::SUM, 256>(d_part, s_rd) * rsqrtf((float) n_embd);
    const float mag  = sqrtf(fmaxf(fabsf(dot), 1e-6f));
    const float sgn  = (dot < 0.0f) ? -1.0f : 1.0f;
    const float gate = 1.0f / (1.0f + expf(-(mag * sgn)));

#pragma unroll
    for (int j = 0; j < MAX_V; ++j) {
        const int i = tid + j * 256;
        if (i < n4) {
            const float4 pg = ((const float4 *) pre_gamma)[i];
            const float4 hs = ((const float4 *) hs_r)[i];
            const float4 o = make_float4(
                xv[j].x + (((scl_v * vv[j].x) * pg.x) * (gate + hs.x)) * any_mask,
                xv[j].y + (((scl_v * vv[j].y) * pg.y) * (gate + hs.y)) * any_mask,
                xv[j].z + (((scl_v * vv[j].z) * pg.z) * (gate + hs.z)) * any_mask,
                xv[j].w + (((scl_v * vv[j].w) * pg.w) * (gate + hs.w)) * any_mask);
            ((float4 *) d_row)[i] = o;
        }
    }
}



static __global__ void __launch_bounds__(1024) hy4_mtp_eh_norm_kernel(
        const float * __restrict__ e,   const int64_t se1, const float * __restrict__ w_e,
        const float * __restrict__ h,   const int64_t sh1, const float * __restrict__ w_h,
        const int                  n_embd, const float eps,
        float       * __restrict__ dst, const int64_t sd1,
        block_q8_1  * __restrict__ q8) {
    const int half_id = blockIdx.x; // 0 = e (front half), 1 = h (back half)
    const int t       = blockIdx.y;
    const int tid     = threadIdx.x;

    const float * src = half_id == 0 ? (e + (int64_t) t * se1) : (h + (int64_t) t * sh1);
    const float * w   = half_id == 0 ? w_e : w_h;

    float tmp = rms_norm_vec_partial(src, n_embd, tid);
    __shared__ float s_sum[1024 / WARP_SIZE];
    tmp = block_reduce<block_reduce_method::SUM, 1024>(tmp, s_sum);
    const float scl = rsqrtf(tmp / (float) n_embd + eps);

    const int64_t out_off = (int64_t) t * sd1 + (int64_t) half_id * n_embd;
    const int64_t q8_off  = (int64_t) t * (2 * n_embd) + (int64_t) half_id * n_embd;
    for (int col = tid; col < n_embd; col += 1024) {
        const float v = (scl * src[col]) * w[col];
        dst[out_off + col] = v;
        if (q8) {
            q8_side_store(q8, q8_off + col, v);
        }
    }
}



static __global__ void __launch_bounds__(1024) hy4_norm_add_norm_kernel(
        const float * __restrict__ x,       const int64_t sx1,
        const float * __restrict__ w1,      const float   eps1,
        const float * __restrict__ res,     const int64_t sr1,
        float       * __restrict__ add_dst, const int64_t sa1,
        const float * __restrict__ w2,      const float   eps2,
        float       * __restrict__ norm_dst,const int64_t sn1,
        block_q8_1  * __restrict__ q8,
        const int                  n_embd) {
    const int t   = blockIdx.x;
    const int tid = threadIdx.x;

    const float * xrow = x       + (int64_t) t * sx1;
    const float * rrow = res     + (int64_t) t * sr1;
    float       * arow = add_dst + (int64_t) t * sa1;
    float       * nrow = norm_dst+ (int64_t) t * sn1;

    __shared__ float s1[1024 / WARP_SIZE];
    __shared__ float s2[1024 / WARP_SIZE];

    float tmp1 = rms_norm_vec_partial(xrow, n_embd, tid);
    tmp1 = block_reduce<block_reduce_method::SUM, 1024>(tmp1, s1);
    const float scl1 = rsqrtf(tmp1 / (float) n_embd + eps1);

    for (int col = tid; col < n_embd; col += 1024) {
        arow[col] = (scl1 * xrow[col]) * w1[col] + rrow[col];
    }
    __syncthreads();

    float tmp2 = rms_norm_vec_partial(arow, n_embd, tid);
    tmp2 = block_reduce<block_reduce_method::SUM, 1024>(tmp2, s2);
    const float scl2 = rsqrtf(tmp2 / (float) n_embd + eps2);

    const int64_t q8_off = (int64_t) t * n_embd;
    for (int col = tid; col < n_embd; col += 1024) {
        const float v = (scl2 * arow[col]) * w2[col];
        nrow[col] = v;
        if (q8) {
            q8_side_store(q8, q8_off + col, v);
        }
    }
}

// Hy4 attention tail: wv_b per head on the F32 attention output, sigmoid gate in the epilogue, binary16
// output in the token-major [n_tokens, heads*256] layout the output projection's WMMA pre-pass reads.
// One block per (head, 64-token tile); 8 waves cover the 256 output rows (32 rows per wave), the token
// input is staged per 128-dim K chunk so the whole K=512 tile fits LDS.
static __device__ __forceinline__ float hy4_tail_f16_sat(const float x) {
    return x != x ? x : fminf(fmaxf(x, -65504.0f), 65504.0f);
}

#if defined(RDNA3)
static __device__ __forceinline__ half2 hy4_tail_q8_pair(uint32_t qx, uint32_t sel, half2 d2, half2 nd2) {
    const uint32_t bits = __builtin_amdgcn_perm(0x64006400u, qx, sel);
    return __hfma2(*reinterpret_cast<const half2 *>(&bits), d2, nd2);
}

static __device__ __forceinline__ hy4_abs_half16 hy4_tail_q8_frag(const block_q8_0 * b, int half_k, half2 d2, half2 nd2) {
    const uint4 raw = *reinterpret_cast<const uint4 *>(b->qs + half_k * 16);
    const uint32_t q0 = raw.x ^ 0x80808080u;
    const uint32_t q1 = raw.y ^ 0x80808080u;
    const uint32_t q2 = raw.z ^ 0x80808080u;
    const uint32_t q3 = raw.w ^ 0x80808080u;
    union { hy4_abs_half16 h; half2 h2[8]; } o;
    o.h2[0] = hy4_tail_q8_pair(q0, 0x07010500u, d2, nd2);
    o.h2[1] = hy4_tail_q8_pair(q0, 0x07030502u, d2, nd2);
    o.h2[2] = hy4_tail_q8_pair(q1, 0x07010500u, d2, nd2);
    o.h2[3] = hy4_tail_q8_pair(q1, 0x07030502u, d2, nd2);
    o.h2[4] = hy4_tail_q8_pair(q2, 0x07010500u, d2, nd2);
    o.h2[5] = hy4_tail_q8_pair(q2, 0x07030502u, d2, nd2);
    o.h2[6] = hy4_tail_q8_pair(q3, 0x07010500u, d2, nd2);
    o.h2[7] = hy4_tail_q8_pair(q3, 0x07030502u, d2, nd2);
    return o.h;
}
#endif

static __global__ void __launch_bounds__(256) hy4_attn_tail_kernel(
        const char  * __restrict__ wv,       const int64_t wb1, const int64_t wb2,
        const void  * __restrict__ attn,     const int64_t sa_tok, const int64_t sa_head, const int attn_f16,
        const float * __restrict__ gate,     const int64_t sg_tok,
        const int heads, const int n_tokens,
        half        * __restrict__ out16,    const int64_t so_tok) {
#if defined(RDNA3)
    constexpr int kTok       = 64;
    constexpr int kTiles     = kTok / 16;
    constexpr int kOut       = 256;
    constexpr int kK         = 512;
    constexpr int kChunk     = 128;
    constexpr int kChunkPad  = kChunk + 8;
    constexpr int kStepsCh   = kChunk / 16;
    constexpr int kBlocks    = kK / 32;

    __shared__ __align__(16) half  xs[kTok * kChunkPad];
    __shared__ __align__(16) float os[16][kOut + 8];

    const int g      = (int) blockIdx.x;
    const int t0     = (int) blockIdx.y * kTok;
    const int tid    = (int) threadIdx.x;
    const int wave   = tid / 32;
    const int lane   = tid % 32;
    const int row    = lane % 16;
    const int half_id = lane / 16;
    const int o0     = wave * 32;

    const int k_block_bytes = (int) sizeof(block_q8_0);
    const char * wbase = wv + (int64_t) g * wb2;
    const char * wrow[2] = {
        wbase + (int64_t) (o0 + row) * wb1,
        wbase + (int64_t) (o0 + 16 + row) * wb1
    };

    hy4_abs_float8 acc[kTiles][2] = {};

    for (int kc = 0; kc < kK / kChunk; ++kc) {
        const int k0 = kc * kChunk;
        for (int i = tid; i < kTok * (kChunk / 4); i += 256) {
            const int r   = i / (kChunk / 4);
            const int c4  = (i % (kChunk / 4)) * 4;
            const int t   = min(t0 + r, n_tokens - 1);
            const int64_t off = (int64_t) t * sa_tok + (int64_t) g * sa_head + k0 + c4;
            half * d = xs + r * kChunkPad + c4;
            if (attn_f16) {
                const uint2 v = *reinterpret_cast<const uint2 *>((const half *) attn + off);
                *reinterpret_cast<uint2 *>(d) = v;
            } else {
                const float4 v = *reinterpret_cast<const float4 *>((const float *) attn + off);
                d[0] = __float2half(v.x);
                d[1] = __float2half(v.y);
                d[2] = __float2half(v.z);
                d[3] = __float2half(v.w);
            }
        }
        __syncthreads();

        for (int ls = 0; ls < kStepsCh; ++ls) {
            const int s  = kc * kStepsCh + ls;
            const int sb = s / 2;
            const int hk = s & 1;
            const block_q8_0 * b0 = (const block_q8_0 *) (wrow[0] + sb * k_block_bytes);
            const block_q8_0 * b1 = (const block_q8_0 *) (wrow[1] + sb * k_block_bytes);
            const float d0 = __half2float(b0->d);
            const float d1 = __half2float(b1->d);
            const half2 d20 = __float2half2_rn(d0), nd20 = __float2half2_rn(-1152.0f * d0);
            const half2 d21 = __float2half2_rn(d1), nd21 = __float2half2_rn(-1152.0f * d1);
            const hy4_abs_half16 bv0 = hy4_tail_q8_frag(b0, hk, d20, nd20);
            const hy4_abs_half16 bv1 = hy4_tail_q8_frag(b1, hk, d21, nd21);
#pragma unroll
            for (int r = 0; r < kTiles; ++r) {
                const hy4_abs_half16 a = hy4_abs_load16(xs + (r * 16 + row) * kChunkPad + ls * 16);
                acc[r][0] = hy4_abs_wmma(a, bv0, acc[r][0]);
                acc[r][1] = hy4_abs_wmma(a, bv1, acc[r][1]);
            }
        }
        __syncthreads();
    }

    for (int r = 0; r < kTiles; ++r) {
#pragma unroll
        for (int c = 0; c < 2; ++c) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                os[2 * i + half_id][o0 + c * 16 + row] = acc[r][c][i];
            }
        }
        __syncthreads();
        const int tbase = t0 + r * 16;
        for (int tok = 0; tok < 16; ++tok) {
            const int t = tbase + tok;
            if (t < n_tokens) {
                const int64_t off = (int64_t) g * kOut + tid;
                const float gl = gate[(int64_t) t * sg_tok + off];
                const float gv = 1.0f / (1.0f + __expf(-gl));
                const float v  = os[tok][tid] * gv;
                out16[(int64_t) t * so_tok + off] = __float2half_rn(hy4_tail_f16_sat(v));
            }
        }
        __syncthreads();
    }
#else
    GGML_UNUSED_VARS(wv, wb1, wb2, attn, sa_tok, sa_head, attn_f16, gate, sg_tok, heads, n_tokens, out16, so_tok);
    NO_DEVICE_CODE;
#endif
}

} // namespace

void ggml_cuda_mla_q16_init(ggml_backend_cuda_context & ctx) {
    if (ctx.mla_q16_buf != nullptr) {
        return;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_RDNA4(cc) && !GGML_CUDA_CC_IS_RDNA3(cc)) {
        return;
    }
    // decode/verify keeps 8 tokens; RDNA3.5 prefill keeps a 4096-token side copy so the fused Q prep can write
    // Q16 directly and skip the F32 concat + mla_q_to_f16 pass
    const size_t cap = GGML_CUDA_CC_IS_RDNA3_5(cc) ? 4096u * 64u * 576u : 8u * 64u * 576u;
    void * p = nullptr;
    if (cudaMalloc(&p, cap * sizeof(half)) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    ctx.mla_q16_buf = (half *) p;
    ctx.mla_q16_cap = cap;
    if (GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        // preallocate the attention side buffers before graph capture so the FA16/tail fusions stay active
        // in captured HIP graphs; 4096 tokens covers the prefill widths the Q16 side buffer covers
        const size_t attn_cap = 4096u * 64u * 512u;
        const size_t tail_cap = 4096u * 64u * 256u;
        void * pa = nullptr;
        if (ctx.attn16_buf == nullptr && cudaMalloc(&pa, attn_cap * sizeof(half)) == cudaSuccess) {
            ctx.attn16_buf = (half *) pa;
            ctx.attn16_cap = attn_cap;
        } else {
            (void) cudaGetLastError();
        }
        void * pt = nullptr;
        if (ctx.tail16_buf == nullptr && cudaMalloc(&pt, tail_cap * sizeof(half)) == cudaSuccess) {
            ctx.tail16_buf = (half *) pt;
            ctx.tail16_cap = tail_cap;
        } else {
            (void) cudaGetLastError();
        }
    }
}

void ggml_cuda_op_hy4_mla_kv_prep(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * kv_cmpr_pe,
        const ggml_tensor * w_kv,
        float               eps,
        const ggml_tensor * rope,
        bool                neox_reorder,
        const ggml_tensor * kv_store,
        const ggml_tensor * set_rows) {
    const int kv_dim   = (int) w_kv->ne[0];
    const int n_rot    = (int) rope->ne[0];
    const int n_tokens = (int) kv_cmpr_pe->ne[1];
    GGML_ASSERT(kv_dim == 512 && n_rot > 0 && n_rot <= 128 && (n_rot % 2 == 0));

    const hy4_rope_params rp = hy4_extract_rope_params(rope, neox_reorder);
    const int32_t * pos = (const int32_t *) rope->src[1]->data;

    half          * card_dst    = set_rows ? (half *) set_rows->data : nullptr;
    const int64_t   card_stride = set_rows ? (int64_t) (set_rows->nb[1] / sizeof(half)) : 0;
    const int64_t * card_idxs   = set_rows ? (const int64_t *) set_rows->src[1]->data : nullptr;

    char        * host_dst    = nullptr;
    int64_t       host_stride = 0;
    const void  * host_idxs   = nullptr;
    bool          host_idx64  = true;
    if (kv_store) {
        uintptr_t ptr = 0;
        memcpy(&ptr,         kv_store->op_params + 0, sizeof(ptr));
        memcpy(&host_stride, kv_store->op_params + 2, sizeof(host_stride));
        host_dst   = (char *) ptr;
        host_idxs  = kv_store->src[1]->data;
        host_idx64 = kv_store->src[1]->type == GGML_TYPE_I64;
    }

    const auto lp = ggml_cuda_kernel_launch_params(dim3(n_tokens, 1, 1), dim3(128, 1, 1), 0, ctx.stream());
    if (host_idx64) {
        ggml_cuda_kernel_launch(hy4_mla_kv_prep_kernel<true>, lp,
            (const float *) kv_cmpr_pe->data, kv_cmpr_pe->nb[1] / sizeof(float),
            (const float *) w_kv->data, eps, pos, n_tokens, kv_dim, n_rot, rp,
            card_dst, card_stride, card_idxs, host_dst, host_stride, host_idxs);
    } else {
        ggml_cuda_kernel_launch(hy4_mla_kv_prep_kernel<false>, lp,
            (const float *) kv_cmpr_pe->data, kv_cmpr_pe->nb[1] / sizeof(float),
            (const float *) w_kv->data, eps, pos, n_tokens, kv_dim, n_rot, rp,
            card_dst, card_stride, card_idxs, host_dst, host_stride, host_idxs);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_op_hy4_mla_q_prep(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * q_nope_abs,
        const ggml_tensor * q_pe_src,
        const ggml_tensor * rope,
        bool                neox_reorder,
        ggml_tensor       * dst_f32,
        half              * dst_f16) {
    const int nope_dim = (int) q_nope_abs->ne[0];
    const int n_head   = (int) q_nope_abs->ne[1];
    const int n_tokens = (int) q_nope_abs->ne[2];
    const int n_rot    = (int) rope->ne[0];
    GGML_ASSERT(nope_dim == 512 && n_rot > 0 && n_rot <= 64 && (n_rot % 2 == 0));

    const hy4_rope_params rp = hy4_extract_rope_params(rope, neox_reorder);
    const int32_t * pos = (const int32_t *) rope->src[1]->data;

    const auto lp = ggml_cuda_kernel_launch_params(dim3((n_tokens + 7) / 8, n_head, 1), dim3(160, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(hy4_mla_q_prep_kernel, lp,
        (const float *) q_nope_abs->data, q_nope_abs->nb[1] / sizeof(float), q_nope_abs->nb[2] / sizeof(float),
        (const float *) q_pe_src->data,   q_pe_src->nb[1]   / sizeof(float), q_pe_src->nb[2]   / sizeof(float),
        pos, n_head, n_tokens, nope_dim, n_rot, rp,
        dst_f32 ? (float *) dst_f32->data : nullptr,
        dst_f32 ? (int64_t) (dst_f32->nb[1] / sizeof(float)) : 0,
        dst_f32 ? (int64_t) (dst_f32->nb[2] / sizeof(float)) : 0,
        dst_f16);
    CUDA_CHECK(cudaGetLastError());
}


void ggml_cuda_op_hy4_mla_absorb(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * wk_b,
        const ggml_tensor * q_nope,
        const ggml_tensor * q_pe_src,
        const ggml_tensor * rope,
        bool                neox_reorder,
        half              * dst_f16) {
    const int heads    = (int) q_nope->ne[2];
    const int n_tokens = (int) q_nope->ne[1];
    const int nope     = (int) q_nope->ne[0];
    const int n_rot    = (int) rope->ne[0];
    GGML_ASSERT(nope == 192 && n_rot > 0 && n_rot <= 64 && (n_rot % 2 == 0));
    GGML_ASSERT(wk_b->type == GGML_TYPE_Q8_0 && wk_b->ne[0] == nope && wk_b->ne[1] == 512 && wk_b->ne[2] == heads);
    GGML_ASSERT(q_nope->type == GGML_TYPE_F32 && q_nope->nb[0] == sizeof(float));
    GGML_ASSERT(q_pe_src->type == GGML_TYPE_F32 && q_pe_src->nb[0] == sizeof(float));
    const hy4_rope_params rp = hy4_extract_rope_params(rope, neox_reorder);
    const int32_t * pos = (const int32_t *) rope->src[1]->data;
    const auto lp = ggml_cuda_kernel_launch_params(dim3(heads, (n_tokens + 63) / 64, 1), dim3(512, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(hy4_mla_absorb_kernel, lp,
        (const char *) wk_b->data, wk_b->nb[1], wk_b->nb[2],
        (const float *) q_nope->data, q_nope->nb[1] / sizeof(float), q_nope->nb[2] / sizeof(float),
        (const float *) q_pe_src->data, q_pe_src->nb[2] / sizeof(float), q_pe_src->nb[1] / sizeof(float),
        pos, rp, heads, n_tokens, nope, n_rot, dst_f16);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_op_hy4_attn_tail(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * wv_b,
        const ggml_tensor * attn,
        const ggml_tensor * gate,
        const half        * attn16,
        half              * dst_f16) {
    const int heads    = (int) wv_b->ne[2];
    const int n_tokens = (int) attn->ne[2];
    GGML_ASSERT(wv_b->type == GGML_TYPE_Q8_0 && wv_b->ne[0] == 512 && wv_b->ne[1] == 256 && heads > 0);
    GGML_ASSERT(attn->type == GGML_TYPE_F32 && attn->ne[0] == 512 && attn->ne[1] == heads && attn->ne[2] == n_tokens);
    GGML_ASSERT(gate->type == GGML_TYPE_F32 && gate->ne[0] == heads * 256 && gate->ne[1] == n_tokens);
    const bool f16 = attn16 != nullptr;
    const uintptr_t base = f16 ? (uintptr_t) attn16 : (uintptr_t) attn->data;
    // the side copy has the same element layout as the F32 attention result
    const int64_t sa_tok  = (int64_t) attn->nb[2] / sizeof(float);
    const int64_t sa_head = (int64_t) attn->nb[1] / sizeof(float);
    const auto lp = ggml_cuda_kernel_launch_params(dim3(heads, (n_tokens + 63) / 64, 1), dim3(256, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(hy4_attn_tail_kernel, lp,
        (const char *) wv_b->data, wv_b->nb[1], wv_b->nb[2],
        (const void *) base, sa_tok, sa_head, (int) f16,
        (const float *) gate->data, gate->nb[1] / sizeof(float),
        heads, n_tokens, dst_f16, (int64_t) heads * 256);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_op_hy4_indexer_k_prep(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * ik,
        const ggml_tensor * w_knorm,
        float               eps,
        const ggml_tensor * w_v,
        const ggml_tensor * w_g,
        const ggml_tensor * set_rows) {
    const int n_tokens = (int) ik->ne[1];
    GGML_ASSERT(ik->ne[0] == 128 && w_v->ne[0] == 128 && w_v->ne[1] == 128 && w_g->ne[0] == 128 && w_g->ne[1] == 128);
    GGML_ASSERT(w_v->type == w_g->type);

    const auto lp = ggml_cuda_kernel_launch_params(dim3(n_tokens, 8, 1), dim3(32, 8, 1), 0, ctx.stream());
    auto launch = [&](auto kernel) {
        ggml_cuda_kernel_launch(kernel, lp,
            (const float *) ik->data, ik->nb[1] / sizeof(float),
            (const float *) w_knorm->data, eps,
            w_v->data, w_v->nb[1], w_g->data, w_g->nb[1],
            (const int64_t *) set_rows->src[1]->data,
            (half *) set_rows->data, set_rows->nb[1] / sizeof(half));
    };
    switch (w_v->type) {
        case GGML_TYPE_F32:  launch(hy4_indexer_k_prep_kernel<GGML_TYPE_F32>);  break;
        case GGML_TYPE_F16:  launch(hy4_indexer_k_prep_kernel<GGML_TYPE_F16>);  break;
        case GGML_TYPE_Q8_0: launch(hy4_indexer_k_prep_kernel<GGML_TYPE_Q8_0>); break;
        case GGML_TYPE_Q5_0: launch(hy4_indexer_k_prep_kernel<GGML_TYPE_Q5_0>); break;
        default: GGML_ABORT("hy4_indexer_k_prep: unsupported weight type %s", ggml_type_name(w_v->type));
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_op_hy4_indexer_q_rope(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * iq_src,
        const ggml_tensor * rope,
        bool                neox_reorder,
        ggml_tensor       * dst) {
    const int n_rot    = (int) rope->ne[0];
    const int n_nope   = (int) dst->ne[0] - n_rot;
    const int n_head   = (int) dst->ne[1];
    const int n_tokens = (int) dst->ne[2];
    GGML_ASSERT(n_nope > 0 && n_nope <= 64 && n_rot > 0 && n_rot <= 128 && (n_rot % 2 == 0));

    const hy4_rope_params rp = hy4_extract_rope_params(rope, neox_reorder);
    const int32_t * pos = (const int32_t *) rope->src[1]->data;

    const auto lp = ggml_cuda_kernel_launch_params(dim3(n_tokens, n_head, 1), dim3(64, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(hy4_indexer_q_rope_kernel, lp,
        (const float *) iq_src->data, iq_src->nb[1] / sizeof(float), iq_src->nb[2] / sizeof(float),
        pos, n_tokens, n_nope, n_rot, rp,
        (float *) dst->data, dst->nb[1] / sizeof(float), dst->nb[2] / sizeof(float));
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_op_hy4_engram_apply(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * x,
        const ggml_tensor * kv_mm,
        const ggml_tensor * kv_b,
        const ggml_tensor * engram_gate,
        const ggml_tensor * pre_gamma,
        const ggml_tensor * hc_scale,
        const ggml_tensor * valid,
        int                 n_cols,
        float               eps,
        ggml_tensor       * dst) {
    const int n_embd   = (int) x->ne[0];
    const int hc       = (int) x->ne[1];
    const int n_tokens = (int) x->ne[2];
    GGML_ASSERT(n_embd > 0 && n_embd <= 4096 && (n_embd % 4 == 0));

    const auto lp = ggml_cuda_kernel_launch_params(dim3(hc, n_tokens, 1), dim3(256, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(hy4_engram_apply_kernel, lp,
        (const float *) x->data,          x->nb[1] / sizeof(float), x->nb[2] / sizeof(float),
        (const float *) kv_mm->data,      (int64_t) n_embd,         kv_mm->nb[1] / sizeof(float),
        (const float *) kv_b->data,       kv_b->nb[1] / sizeof(float),
        (const float *) engram_gate->data, engram_gate->nb[1] / sizeof(float),
        (const float *) pre_gamma->data,
        (const float *) hc_scale->data,   hc_scale->nb[1] / sizeof(float),
        (const float *) valid->data,      n_cols,
        n_embd, hc, eps,
        (float *) dst->data,              dst->nb[1] / sizeof(float), dst->nb[2] / sizeof(float));
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_op_hy4_mtp_eh_norm(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * e,
        const ggml_tensor * w_e,
        const ggml_tensor * h,
        const ggml_tensor * w_h,
        float               eps,
        ggml_tensor       * dst) {
    const int n_embd   = (int) e->ne[0];
    const int n_tokens = (int) e->ne[1];
    GGML_ASSERT(n_embd % QK8_1 == 0 && rms_norm_vec_order(n_embd));

    const int64_t ne0_tot = 2 * n_embd;
    block_q8_1 * q8 = nullptr;
    if (ggml_is_contiguous(dst) && ne0_tot % MATRIX_ROW_PADDING == 0) {
        q8 = n_tokens == 1 ? ggml_cuda_q8_side_reserve(ctx, dst, ne0_tot)
                           : ggml_cuda_q8_side_reserve_rows(ctx, dst, ne0_tot, n_tokens, ne0_tot);
    }

    const auto lp = ggml_cuda_kernel_launch_params(dim3(2, n_tokens, 1), dim3(1024, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(hy4_mtp_eh_norm_kernel, lp,
        (const float *) e->data, e->nb[1] / sizeof(float), (const float *) w_e->data,
        (const float *) h->data, h->nb[1] / sizeof(float), (const float *) w_h->data,
        n_embd, eps, (float *) dst->data, dst->nb[1] / sizeof(float), q8);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_op_hy4_norm_add_norm(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * x,
        const ggml_tensor * w1,
        float               eps1,
        const ggml_tensor * res,
        ggml_tensor       * add_dst,
        const ggml_tensor * w2,
        float               eps2,
        ggml_tensor       * norm_dst) {
    const int n_embd   = (int) x->ne[0];
    const int n_tokens = (int) x->ne[1];
    GGML_ASSERT(n_embd % QK8_1 == 0 && rms_norm_vec_order(n_embd));

    block_q8_1 * q8 = nullptr;
    if (ggml_is_contiguous(norm_dst) && n_embd % MATRIX_ROW_PADDING == 0) {
        q8 = n_tokens == 1 ? ggml_cuda_q8_side_reserve(ctx, norm_dst, n_embd)
                           : ggml_cuda_q8_side_reserve_rows(ctx, norm_dst, n_embd, n_tokens, n_embd);
    }

    const auto lp = ggml_cuda_kernel_launch_params(dim3(n_tokens, 1, 1), dim3(1024, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(hy4_norm_add_norm_kernel, lp,
        (const float *) x->data,        x->nb[1] / sizeof(float),
        (const float *) w1->data,       eps1,
        (const float *) res->data,      res->nb[1] / sizeof(float),
        (float *)       add_dst->data,  add_dst->nb[1] / sizeof(float),
        (const float *) w2->data,       eps2,
        (float *)       norm_dst->data, norm_dst->nb[1] / sizeof(float),
        q8, n_embd);
    CUDA_CHECK(cudaGetLastError());
}
