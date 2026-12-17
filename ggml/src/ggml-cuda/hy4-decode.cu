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
    const int h   = blockIdx.x;
    const int t   = blockIdx.y;
    const int tid = threadIdx.x;
    const int d_tot = nope_dim + n_rot;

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
        const int half_rot = n_rot / 2;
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

} // namespace

void ggml_cuda_mla_q16_init(ggml_backend_cuda_context & ctx) {
    if (ctx.mla_q16_buf != nullptr) {
        return;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_RDNA4(cc)) {
        return;
    }
    // 8 verify tokens x 64 heads x 576 halfs = 576 KiB; allocated once before HIP graph capture
    constexpr size_t cap = 8u * 64u * 576u;
    void * p = nullptr;
    if (cudaMalloc(&p, cap * sizeof(half)) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    ctx.mla_q16_buf = (half *) p;
    ctx.mla_q16_cap = cap;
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

    const auto lp = ggml_cuda_kernel_launch_params(dim3(n_head, n_tokens, 1), dim3(160, 1, 1), 0, ctx.stream());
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
