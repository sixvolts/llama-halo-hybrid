#include "draft-head.cuh"
#include "ggml-env.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>

// ============================================================================
// Draft LM-Head 3-bit Bit-Sliced X x 1-bit W Shortlist + Exact Stage-2 Rerank
// (Q4_K / Q6_K / Q8_0, wave32 RDNA3.5/RDNA4)
//
// Features:
//   - Table layout: [n_words + 1][V_pad], where n_waves = (V + 255) / 256,
//     V_pad = n_waves * 256, n_words = K / 32.
//   - Wave-interleaved coalesced bijection:
//       slot = wave * 256 + u * 32 + lane  <->  orig = (u * 32 + lane) * n_waves + wave
//     Every u in 0..7 is a contiguous 128-byte cache line per wave, spreading frequent
//     low-ID BPE tokens evenly across all waves and enabling zero-reread row-tile passes.
//   - Stage 1 quantizes each query x into 3-bit symmetric odd q in {-7,-5,-3,-1,+1,+3,+5,+7}
//     (RMS-clipped at 3*rms) stored pre-inverted (~p0,~p1,~p2) in LDS, scoring via pure
//     XOR + POPCNT (v_bcnt_u32_b32) with zero LDS LUT bank conflicts:
//       * kR in {1,2,4,8}: single-pass 8 rows/thread, zero-barrier wave-local top-K.
//       * kR == 16:        row-tiled (2x4 rows/tile, 64-VGPR accumulator) reading each
//         sign-table cache line once per 16 rows (2x less Stage-1 traffic at np=4 DFlash2).
//   - Dynamic batch X-energy word cap: defaults to 1536 dims (48 words = 49 MiB, fitting
//     R9700 64 MiB L3) for large-vocab K<=3072 heads (e.g. NemoChonk), 2560 dims (80w) for
//     wide-K MTP/DFlash1, and op_params[2] (e.g. 128w = 4096 dims) for DFlash2 selector.
//   - Stage 2 evaluates exact Q4_K / Q6_K / coalesced Q8_0 dot products on the shortlisted
//     rows, either scattered into full dst or compacted into [M, N] for fused register top-K.
// ============================================================================

struct ggml_cuda_draft_head_cache {
    const void * weight_data = nullptr;
    const void * weight_buf  = nullptr;
    int64_t      ne00        = 0;
    int64_t      ne01        = 0;
    ggml_type    type        = GGML_TYPE_COUNT;
    int          n_waves     = 0;
    int          v_pad       = 0;
    int          n_words     = 0;
    bool         failed      = false;
    uint32_t   * table       = nullptr; // [(n_words + 1) * v_pad]
    int32_t    * ids         = nullptr; // [kMaxBatch * n_waves * 2]
    float      * scores      = nullptr; // [kMaxBatch * n_waves * 2] (compact Stage-2 logits)

    void release(int device) {
        if (table || ids || scores) {
            ggml_cuda_set_device(device);
            if (table)  { CUDA_CHECK(cudaFree(table));  table  = nullptr; }
            if (ids)    { CUDA_CHECK(cudaFree(ids));    ids    = nullptr; }
            if (scores) { CUDA_CHECK(cudaFree(scores)); scores = nullptr; }
        }
        weight_data = nullptr;
        weight_buf  = nullptr;
        ne00        = 0;
        ne01        = 0;
        type        = GGML_TYPE_COUNT;
        n_waves     = 0;
        v_pad       = 0;
        n_words     = 0;
        failed      = false;
    }
};

namespace {

constexpr int kWave        = 32;
constexpr int kRowsPerWave = 256;
constexpr int kMaxWords    = 256; // K <= 8192
constexpr int kMaxK        = kMaxWords * 32;
constexpr int kMaxBatch    = 32;
constexpr int kMaxTopK     = 64;

template <typename T>
static __device__ __forceinline__ T dh_shfl_xor(T val, int off) {
#if defined(GGML_USE_HIP)
    return __shfl_xor(val, off, kWave);
#else
    return __shfl_xor_sync(0xffffffffu, val, off, kWave);
#endif
}

static __device__ __forceinline__ void dh_get_scale_min_k4(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >>   4) | ((q[j    ] >> 6) << 4);
    }
}

static __device__ __forceinline__ float dh_dequant_q6_K_elem(const block_q6_K & blk, int idx) {
    const int half_n = idx >> 7;
    const int rem    = idx & 127;
    const int q_grp  = rem >> 5;
    const int l      = rem & 31;
    const int is     = l >> 4;
    const uint8_t * ql = blk.ql + half_n * 64;
    const uint8_t * qh = blk.qh + half_n * 32;
    const int8_t  * sc = blk.scales + half_n * 8;
    int q, s_idx;
    if (q_grp == 0) {
        q = (int) ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
        s_idx = is + 0;
    } else if (q_grp == 1) {
        q = (int) ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
        s_idx = is + 2;
    } else if (q_grp == 2) {
        q = (int) ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
        s_idx = is + 4;
    } else {
        q = (int) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
        s_idx = is + 6;
    }
    return __half2float(blk.d) * (float) sc[s_idx] * (float) q;
}

// One-time build: packs sign(w) >= 0 into wave-interleaved [n_words + 1][V_pad] table
// plus mean(|w|) in row n_words.
// qtype: 0 = Q6_K, 1 = Q8_0, 2 = Q4_K
template <int qtype>
static __global__ __launch_bounds__(256) void k_draft_head_build_sign(
        const void * __restrict__ src,
        int V,
        int K,
        int n_waves,
        int V_pad,
        uint32_t   * __restrict__ table) {
    const int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot >= V_pad) {
        return;
    }
    const int wave    = slot >> 8;
    const int local   = slot & 255;
    const int orig    = local * n_waves + wave;
    const int n_words = K >> 5;

    if (orig >= V) {
        for (int w = 0; w < n_words; ++w) {
            table[(size_t) w * V_pad + slot] = 0u;
        }
        reinterpret_cast<float *>(table + (size_t) n_words * V_pad)[slot] = 0.0f;
        return;
    }

    float abs_sum = 0.0f;
    if constexpr (qtype == 0) {
        const int nb = K / QK_K;
        const block_q6_K * row = ((const block_q6_K *) src) + (size_t) orig * nb;
        for (int w = 0; w < n_words; ++w) {
            const int b = w >> 3;
            const int off = (w & 7) << 5;
            const block_q6_K & blk = row[b];
            uint32_t word = 0u;
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                const float v = dh_dequant_q6_K_elem(blk, off + i);
                abs_sum += fabsf(v);
                if (v >= 0.0f) {
                    word |= (1u << i);
                }
            }
            table[(size_t) w * V_pad + slot] = word;
        }
    } else if constexpr (qtype == 1) {
        const block_q8_0 * row = ((const block_q8_0 *) src) + (size_t) orig * n_words;
        for (int w = 0; w < n_words; ++w) {
            const block_q8_0 & blk = row[w];
            const float d = __half2float(blk.d);
            uint32_t word = 0u;
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                const float v = d * (float) blk.qs[i];
                abs_sum += fabsf(v);
                if (v >= 0.0f) {
                    word |= (1u << i);
                }
            }
            table[(size_t) w * V_pad + slot] = word;
        }
    } else {
        const int nb = K / QK_K;
        const block_q4_K * row = ((const block_q4_K *) src) + (size_t) orig * nb;
        for (int w = 0; w < n_words; ++w) {
            const int b   = w >> 3;
            const int sub = w & 7;
            const block_q4_K & blk = row[b];
            const float2 dm = __half22float2(blk.dm);
            uint8_t sc, mn;
            dh_get_scale_min_k4(sub, blk.scales, sc, mn);
            const float d = dm.x * (float) sc;
            const float m = dm.y * (float) mn;
            const uint8_t * qs = blk.qs + (sub >> 1) * 32;
            const int shift = (sub & 1) ? 4 : 0;
            uint32_t word = 0u;
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                const int q = (qs[i] >> shift) & 0x0F;
                const float v = d * (float) q - m;
                abs_sum += fabsf(v);
                if (v >= 0.0f) {
                    word |= (1u << i);
                }
            }
            table[(size_t) w * V_pad + slot] = word;
        }
    }
    reinterpret_cast<float *>(table + (size_t) n_words * V_pad)[slot] = abs_sum / (float) K;
}

static __global__ __launch_bounds__(256) void k_draft_head_fill_neginf(
        float * __restrict__ dst,
        int64_t n_elem) {
    const int64_t n_vec  = n_elem >> 2;
    const int64_t tid    = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    const float4 neg_inf4 = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
    float4 * dst4 = reinterpret_cast<float4 *>(dst);
    for (int64_t i = tid; i < n_vec; i += stride) {
        dst4[i] = neg_inf4;
    }
    if (tid < (n_elem & 3)) {
        dst[(n_vec << 2) + tid] = -INFINITY;
    }
}

// Stage 1 (narrow batch kR in {1, 2, 4, 8}): single-pass 8 rows/thread, zero-barrier wave top-K.
// Uses coalesced wave-lane layout: slot = wave_global * 256 + u * 32 + lane.
template <int kR, int kPerWave, int kFixedWords>
static __global__ __launch_bounds__(256, 2) void k_draft_head_bitslice3_wavetop(
        const uint32_t * __restrict__ table,
        int V_limit,
        int K,
        int n_waves,
        int V_pad,
        const float    * __restrict__ x,
        int rows,
        int32_t        * __restrict__ ids,
        int ld_ids,
        int max_active_words) {
    constexpr int kThreads     = 256;
    constexpr int kBits        = 3;
    constexpr int kWavesPerBlk = kThreads / kWave;       // 8
    constexpr int kRowsPerThr  = kRowsPerWave / kWave;   // 8
    constexpr int kRowsPerBlk  = kWavesPerBlk * kRowsPerWave;
    constexpr int kLdsWords    = (kFixedWords > 0 && kFixedWords <= kMaxWords) ? kFixedWords : kMaxWords;
    static_assert(kMaxWords <= kThreads, "dynamic word ranking assumes n_words <= kThreads");

    __shared__ union {
        uint32_t nxb[kLdsWords * kR * kBits];
        float    we[kLdsWords];
    } s_buf;
    __shared__ int   s_widx[kLdsWords];
    __shared__ float s_reduce[kWavesPerBlk * kR];

    const int tid     = threadIdx.x;
    const int lane    = tid & (kWave - 1);
    const int wave    = tid / kWave;
    const int n_words = (kFixedWords > 0) ? kFixedWords : (K >> 5);
    const int nw_use  = (max_active_words > 0 && max_active_words < n_words) ? max_active_words : n_words;

    // 1. Per-query overflow-safe magnitude scale, RMS, and inverse clip scale (clip at 3 * rms)
    float scale_dn[kR];
    float inv_clip[kR];
    float row_ss[kR];
    #pragma unroll
    for (int r = 0; r < kR; ++r) {
        const float * xp = x + (size_t) (r < rows ? r : 0) * K;
        float ma = 0.0f;
        for (int c = tid; c < K; c += kThreads) {
            const float v = xp[c];
            if (isfinite(v)) {
                ma = fmaxf(ma, fabsf(v));
            }
        }
        #pragma unroll
        for (int off = kWave / 2; off > 0; off >>= 1) {
            ma = fmaxf(ma, dh_shfl_xor(ma, off));
        }
        if (lane == 0) {
            s_reduce[r * kWavesPerBlk + wave] = ma;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < kR; ++r) {
        float ma = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWavesPerBlk; ++w) {
            ma = fmaxf(ma, s_reduce[r * kWavesPerBlk + w]);
        }
        if (ma <= 1e-35f) {
            scale_dn[r] = 0.0f;
        } else if (ma > 1e16f) {
            scale_dn[r] = 1e-23f;
        } else if (ma < 1e-16f) {
            scale_dn[r] = 1e23f;
        } else {
            scale_dn[r] = 1.0f;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < kR; ++r) {
        const float * xp = x + (size_t) (r < rows ? r : 0) * K;
        const float sd = scale_dn[r];
        float ss = 0.0f;
        if (sd > 0.0f) {
            for (int c = tid; c < K; c += kThreads) {
                const float v = xp[c];
                if (isfinite(v)) {
                    const float vs = v * sd;
                    ss = fmaf(vs, vs, ss);
                }
            }
        }
        #pragma unroll
        for (int off = kWave / 2; off > 0; off >>= 1) {
            ss += dh_shfl_xor(ss, off);
        }
        if (lane == 0) {
            s_reduce[r * kWavesPerBlk + wave] = ss;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < kR; ++r) {
        float ss = 0.0f;
        #pragma unroll
        for (int w = 0; w < kWavesPerBlk; ++w) {
            ss += s_reduce[r * kWavesPerBlk + w];
        }
        if (scale_dn[r] == 0.0f || !isfinite(ss) || ss <= 0.0f) {
            scale_dn[r] = 0.0f;
            row_ss[r]   = 1.0f;
            inv_clip[r] = 0.0f;
        } else {
            row_ss[r] = fmaxf(ss, 1e-30f);
            const float rms = sqrtf(fmaxf(ss / (float) K, 1e-30f));
            inv_clip[r] = 4.0f / (3.0f * rms);
        }
    }
    __syncthreads();

    // 2. Dynamic batch X-energy word ranking when nw_use < n_words
    const bool use_dyn = (nw_use < n_words);
    if (use_dyn) {
        for (int w = tid; w < n_words; w += kThreads) {
            if (w < nw_use) {
                s_widx[w] = w;
            }
            float e = 0.0f;
            for (int r = 0; r < rows; ++r) {
                const float sd = scale_dn[r];
                if (sd == 0.0f) {
                    continue;
                }
                const float * xp = x + (size_t) r * K + (w << 5);
                float we = 0.0f;
                #pragma unroll
                for (int i = 0; i < 32; ++i) {
                    const float v = xp[i];
                    if (isfinite(v)) {
                        const float vs = v * sd;
                        we = fmaf(vs, vs, we);
                    }
                }
                e += we / row_ss[r];
            }
            s_buf.we[w] = isfinite(e) ? e : 0.0f;
        }
        __syncthreads();
        if (tid < n_words) {
            const float my_e = s_buf.we[tid];
            int rank = 0;
            for (int j = 0; j < n_words; ++j) {
                if (s_buf.we[j] > my_e || (s_buf.we[j] == my_e && j < tid)) {
                    rank++;
                }
            }
            if (rank < nw_use) {
                s_widx[rank] = tid;
            }
        }
        __syncthreads();
    }

    // 3. Quantize selected words into 3 symmetric odd bitplanes, stored pre-inverted (~xb)
    const int total_wq = nw_use * kR;
    for (int t = tid; t < total_wq; t += kThreads) {
        const int wi = t / kR;
        const int r  = t % kR;
        const int w  = use_dyn ? s_widx[wi] : wi;
        const float * xp = x + (size_t) (r < rows ? r : 0) * K + (w << 5);
        const float sd  = scale_dn[r];
        const float inv = inv_clip[r];
        uint32_t p0 = 0u, p1 = 0u, p2 = 0u;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float vf = xp[i];
            const float vn = isfinite(vf) ? (vf * sd) * inv : 0.0f;
            int k = (int) floorf(vn + 4.0f);
            k = (k < 0) ? 0 : ((k > 7) ? 7 : k);
            const uint32_t bit = 1u << i;
            if (k & 1) p0 |= bit;
            if (k & 2) p1 |= bit;
            if (k & 4) p2 |= bit;
        }
        const int base = (wi * kR + r) * kBits;
        s_buf.nxb[base + 0] = ~p0;
        s_buf.nxb[base + 1] = ~p1;
        s_buf.nxb[base + 2] = ~p2;
    }
    __syncthreads();

    // 4. Score rows via XOR + POPCNT and pick wave-local top-kPerWave (zero barriers)
    const float * scale  = reinterpret_cast<const float *>(table + (size_t) n_words * V_pad);
    const int num_chunks = (V_pad + kRowsPerBlk - 1) / kRowsPerBlk;
    const int K_eff      = nw_use * 32;
    const int K_bias     = K_eff * 7;

    for (int chunk = blockIdx.x; chunk < num_chunks; chunk += gridDim.x) {
        const int wave_global = chunk * kWavesPerBlk + wave;
        if (wave_global >= n_waves) {
            continue;
        }
        const int wbase = wave_global * kRowsPerWave + lane;

        float sc[kRowsPerThr];
        int orig[kRowsPerThr];
        #pragma unroll
        for (int u = 0; u < kRowsPerThr; ++u) {
            const int local = u * kWave + lane;
            orig[u] = local * n_waves + wave_global;
            sc[u]   = (orig[u] < V_limit) ? scale[wbase + u * kWave] : 0.0f;
        }

        if constexpr (kR <= 2) {
            int acc[kRowsPerThr][kR][kBits];
            #pragma unroll
            for (int u = 0; u < kRowsPerThr; ++u) {
                #pragma unroll
                for (int r = 0; r < kR; ++r) {
                    acc[u][r][0] = 0;
                    acc[u][r][1] = 0;
                    acc[u][r][2] = 0;
                }
            }

            #pragma unroll 1
            for (int wi = 0; wi < nw_use; ++wi) {
                const int w = use_dyn ? s_widx[wi] : wi;
                const uint32_t * tp = table + (size_t) w * V_pad + wbase;
                uint32_t nxb[kR][kBits];
                #pragma unroll
                for (int r = 0; r < kR; ++r) {
                    const int base = (wi * kR + r) * kBits;
                    nxb[r][0] = s_buf.nxb[base + 0];
                    nxb[r][1] = s_buf.nxb[base + 1];
                    nxb[r][2] = s_buf.nxb[base + 2];
                }
                #pragma unroll
                for (int u = 0; u < kRowsPerThr; ++u) {
                    const uint32_t wd = tp[u * kWave];
                    #pragma unroll
                    for (int r = 0; r < kR; ++r) {
                        acc[u][r][0] += __popc(wd ^ nxb[r][0]);
                        acc[u][r][1] += __popc(wd ^ nxb[r][1]);
                        acc[u][r][2] += __popc(wd ^ nxb[r][2]);
                    }
                }
            }

            #pragma unroll
            for (int r = 0; r < kR; ++r) {
                if (r >= rows) {
                    break;
                }
                float vals[kRowsPerThr];
                int   cur_id[kRowsPerThr];
                #pragma unroll
                for (int u = 0; u < kRowsPerThr; ++u) {
                    const int tot = (2 * acc[u][r][0] - K_eff)
                                  + ((2 * acc[u][r][1] - K_eff) << 1)
                                  + ((2 * acc[u][r][2] - K_eff) << 2);
                    const float v = (orig[u] < V_limit) ? sc[u] * (float) tot : -INFINITY;
                    vals[u]   = isnan(v) ? -INFINITY : v;
                    cur_id[u] = (orig[u] < V_limit) ? orig[u] : 0x7fffffff;
                }

                #pragma unroll
                for (int round = 0; round < kPerWave; ++round) {
                    float bv = vals[0];
                    int   bi = cur_id[0];
                    #pragma unroll
                    for (int u = 1; u < kRowsPerThr; ++u) {
                        if (vals[u] > bv || (vals[u] == bv && cur_id[u] < bi)) {
                            bv = vals[u];
                            bi = cur_id[u];
                        }
                    }
                    #pragma unroll
                    for (int off = kWave / 2; off > 0; off >>= 1) {
                        const float ov = dh_shfl_xor(bv, off);
                        const int   oi = dh_shfl_xor(bi, off);
                        if (ov > bv || (ov == bv && oi < bi)) {
                            bv = ov;
                            bi = oi;
                        }
                    }
                    if (lane == 0) {
                        ids[(size_t) r * ld_ids + wave_global * kPerWave + round] = (bi < V_limit) ? bi : -1;
                    }
                    if constexpr (kPerWave > 1) {
                        #pragma unroll
                        for (int u = 0; u < kRowsPerThr; ++u) {
                            if (cur_id[u] == bi) {
                                vals[u]   = -INFINITY;
                                cur_id[u] = 0x7fffffff;
                            }
                        }
                    }
                }
            }
        } else {
            int acc[kRowsPerThr][kR];
            #pragma unroll
            for (int u = 0; u < kRowsPerThr; ++u) {
                #pragma unroll
                for (int r = 0; r < kR; ++r) {
                    acc[u][r] = 0;
                }
            }

            #pragma unroll 1
            for (int wi = 0; wi < nw_use; ++wi) {
                const int w = use_dyn ? s_widx[wi] : wi;
                const uint32_t * tp = table + (size_t) w * V_pad + wbase;
                uint32_t wreg[kRowsPerThr];
                #pragma unroll
                for (int u = 0; u < kRowsPerThr; ++u) {
                    wreg[u] = tp[u * kWave];
                }
                #pragma unroll
                for (int r = 0; r < kR; ++r) {
                    const int base = (wi * kR + r) * kBits;
                    const uint32_t nxb0 = s_buf.nxb[base + 0];
                    const uint32_t nxb1 = s_buf.nxb[base + 1];
                    const uint32_t nxb2 = s_buf.nxb[base + 2];
                    #pragma unroll
                    for (int u = 0; u < kRowsPerThr; ++u) {
                        const uint32_t wd = wreg[u];
                        acc[u][r] += __popc(wd ^ nxb0)
                                   + (__popc(wd ^ nxb1) << 1)
                                   + (__popc(wd ^ nxb2) << 2);
                    }
                }
            }

            #pragma unroll
            for (int r = 0; r < kR; ++r) {
                if (r >= rows) {
                    break;
                }
                float vals[kRowsPerThr];
                int   cur_id[kRowsPerThr];
                #pragma unroll
                for (int u = 0; u < kRowsPerThr; ++u) {
                    const float v = (orig[u] < V_limit) ? sc[u] * (float) (2 * acc[u][r] - K_bias) : -INFINITY;
                    vals[u]   = isnan(v) ? -INFINITY : v;
                    cur_id[u] = (orig[u] < V_limit) ? orig[u] : 0x7fffffff;
                }

                #pragma unroll
                for (int round = 0; round < kPerWave; ++round) {
                    float bv = vals[0];
                    int   bi = cur_id[0];
                    #pragma unroll
                    for (int u = 1; u < kRowsPerThr; ++u) {
                        if (vals[u] > bv || (vals[u] == bv && cur_id[u] < bi)) {
                            bv = vals[u];
                            bi = cur_id[u];
                        }
                    }
                    #pragma unroll
                    for (int off = kWave / 2; off > 0; off >>= 1) {
                        const float ov = dh_shfl_xor(bv, off);
                        const int   oi = dh_shfl_xor(bi, off);
                        if (ov > bv || (ov == bv && oi < bi)) {
                            bv = ov;
                            bi = oi;
                        }
                    }
                    if (lane == 0) {
                        ids[(size_t) r * ld_ids + wave_global * kPerWave + round] = (bi < V_limit) ? bi : -1;
                    }
                    if constexpr (kPerWave > 1) {
                        #pragma unroll
                        for (int u = 0; u < kRowsPerThr; ++u) {
                            if (cur_id[u] == bi) {
                                vals[u]   = -INFINITY;
                                cur_id[u] = 0x7fffffff;
                            }
                        }
                    }
                }
            }
        }
    }
}

// Stage 1 (wide batch kR == 16): sub-tiles the 8 rows/thread into 2x4 contiguous 128B
// cache-line tiles, keeping a 64-VGPR accumulator and reading every sign-table cache line
// once across all 16 query tokens.
template <int kR, int kPerWave, int kLdsWords>
static __global__ __launch_bounds__(256, 1) void k_draft_head_bitslice3_wavetop_wide(
        const uint32_t * __restrict__ table,
        int V_limit,
        int K,
        int n_waves,
        int V_pad,
        const float    * __restrict__ x,
        int rows,
        int32_t        * __restrict__ ids,
        int ld_ids,
        int max_active_words) {
    constexpr int kThreads     = 256;
    constexpr int kBits        = 3;
    constexpr int kWavesPerBlk = kThreads / kWave;        // 8
    constexpr int kRowsPerThr  = kRowsPerWave / kWave;    // 8
    constexpr int kRowsPerBlk  = kWavesPerBlk * kRowsPerWave;
    constexpr int kTileRows    = 4;                       // acc[4][16] = 64 ints
    constexpr int kNumTiles    = kRowsPerThr / kTileRows; // 2
    static_assert(kR == 16, "wide kernel expects kR == 16");
    static_assert(kMaxWords <= kThreads, "dynamic word ranking assumes n_words <= kThreads");

    __shared__ union {
        uint32_t nxb[kLdsWords * kR * kBits];
        float    we[kMaxWords];
    } s_buf;
    __shared__ int   s_widx[kMaxWords];
    __shared__ float s_reduce[kWavesPerBlk * kR];
    __shared__ float s_top_v[kWavesPerBlk][kR][kPerWave];
    __shared__ int   s_top_i[kWavesPerBlk][kR][kPerWave];

    const int tid     = threadIdx.x;
    const int lane    = tid & (kWave - 1);
    const int wave    = tid / kWave;
    const int n_words = K >> 5;
    const int nw_use  = (max_active_words > 0 && max_active_words < n_words) ? max_active_words : n_words;

    // 1. Per-query overflow-safe scale_dn, row_ss, and inv_clip stored in LDS (avoids 3*kR VGPRs)
    __shared__ float s_scale_dn[kR];
    __shared__ float s_inv_clip[kR];
    __shared__ float s_row_ss[kR];

    for (int r = 0; r < rows; ++r) {
        const float * xp = x + (size_t) r * K;
        float ma = 0.0f;
        for (int c = tid; c < K; c += kThreads) {
            const float v = xp[c];
            if (isfinite(v)) {
                ma = fmaxf(ma, fabsf(v));
            }
        }
        #pragma unroll
        for (int off = kWave / 2; off > 0; off >>= 1) {
            ma = fmaxf(ma, dh_shfl_xor(ma, off));
        }
        if (lane == 0) {
            s_reduce[r * kWavesPerBlk + wave] = ma;
        }
    }
    __syncthreads();
    if (tid < kR) {
        if (tid < rows) {
            float ma = 0.0f;
            #pragma unroll
            for (int w = 0; w < kWavesPerBlk; ++w) {
                ma = fmaxf(ma, s_reduce[tid * kWavesPerBlk + w]);
            }
            if (ma <= 1e-35f) {
                s_scale_dn[tid] = 0.0f;
            } else if (ma > 1e16f) {
                s_scale_dn[tid] = 1e-23f;
            } else if (ma < 1e-16f) {
                s_scale_dn[tid] = 1e23f;
            } else {
                s_scale_dn[tid] = 1.0f;
            }
        } else {
            s_scale_dn[tid] = 0.0f;
        }
    }
    __syncthreads();
    for (int r = 0; r < rows; ++r) {
        const float * xp = x + (size_t) r * K;
        const float sd = s_scale_dn[r];
        float ss = 0.0f;
        if (sd > 0.0f) {
            for (int c = tid; c < K; c += kThreads) {
                const float v = xp[c];
                if (isfinite(v)) {
                    const float vs = v * sd;
                    ss = fmaf(vs, vs, ss);
                }
            }
        }
        #pragma unroll
        for (int off = kWave / 2; off > 0; off >>= 1) {
            ss += dh_shfl_xor(ss, off);
        }
        if (lane == 0) {
            s_reduce[r * kWavesPerBlk + wave] = ss;
        }
    }
    __syncthreads();
    if (tid < kR) {
        if (tid < rows) {
            float ss = 0.0f;
            #pragma unroll
            for (int w = 0; w < kWavesPerBlk; ++w) {
                ss += s_reduce[tid * kWavesPerBlk + w];
            }
            if (s_scale_dn[tid] == 0.0f || !isfinite(ss) || ss <= 0.0f) {
                s_scale_dn[tid] = 0.0f;
                s_row_ss[tid]   = 1.0f;
                s_inv_clip[tid] = 0.0f;
            } else {
                s_row_ss[tid]   = fmaxf(ss, 1e-30f);
                const float rms = sqrtf(fmaxf(ss / (float) K, 1e-30f));
                s_inv_clip[tid] = 4.0f / (3.0f * rms);
            }
        } else {
            s_scale_dn[tid] = 0.0f;
            s_row_ss[tid]   = 1.0f;
            s_inv_clip[tid] = 0.0f;
        }
    }
    __syncthreads();

    // 2. Dynamic batch X-energy word ranking when nw_use < n_words
    const bool use_dyn = (nw_use < n_words);
    if (use_dyn) {
        for (int w = tid; w < n_words; w += kThreads) {
            if (w < nw_use) {
                s_widx[w] = w;
            }
            float e = 0.0f;
            for (int r = 0; r < rows; ++r) {
                const float sd = s_scale_dn[r];
                if (sd == 0.0f) {
                    continue;
                }
                const float * xp = x + (size_t) r * K + (w << 5);
                float we = 0.0f;
                #pragma unroll
                for (int i = 0; i < 32; ++i) {
                    const float v = xp[i];
                    if (isfinite(v)) {
                        const float vs = v * sd;
                        we = fmaf(vs, vs, we);
                    }
                }
                e += we / s_row_ss[r];
            }
            s_buf.we[w] = isfinite(e) ? e : 0.0f;
        }
        __syncthreads();
        if (tid < n_words) {
            const float my_e = s_buf.we[tid];
            int rank = 0;
            for (int j = 0; j < n_words; ++j) {
                if (s_buf.we[j] > my_e || (s_buf.we[j] == my_e && j < tid)) {
                    rank++;
                }
            }
            if (rank < nw_use) {
                s_widx[rank] = tid;
            }
        }
        __syncthreads();
    }

    // 3. Quantize selected words into 3 symmetric odd bitplanes, stored pre-inverted (~xb)
    const int total_wq = nw_use * kR;
    for (int t = tid; t < total_wq; t += kThreads) {
        const int wi = t / kR;
        const int r  = t % kR;
        const int w  = use_dyn ? s_widx[wi] : wi;
        const float * xp = x + (size_t) (r < rows ? r : 0) * K + (w << 5);
        const float sd  = s_scale_dn[r];
        const float inv = s_inv_clip[r];
        uint32_t p0 = 0u, p1 = 0u, p2 = 0u;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float vf = xp[i];
            const float vn = isfinite(vf) ? (vf * sd) * inv : 0.0f;
            int k = (int) floorf(vn + 4.0f);
            k = (k < 0) ? 0 : ((k > 7) ? 7 : k);
            const uint32_t bit = 1u << i;
            if (k & 1) p0 |= bit;
            if (k & 2) p1 |= bit;
            if (k & 4) p2 |= bit;
        }
        const int base = (wi * kR + r) * kBits;
        s_buf.nxb[base + 0] = ~p0;
        s_buf.nxb[base + 1] = ~p1;
        s_buf.nxb[base + 2] = ~p2;
    }
    __syncthreads();

    // 4. Score row tiles via XOR + POPCNT, merging running wave-local top-kPerWave per token in LDS
    const float * scale  = reinterpret_cast<const float *>(table + (size_t) n_words * V_pad);
    const int num_chunks = (V_pad + kRowsPerBlk - 1) / kRowsPerBlk;
    const int K_bias     = nw_use * 32 * 7;

    for (int chunk = blockIdx.x; chunk < num_chunks; chunk += gridDim.x) {
        const int wave_global = chunk * kWavesPerBlk + wave;
        if (wave_global >= n_waves) {
            continue;
        }
        const int wbase = wave_global * kRowsPerWave + lane;

        if (lane == 0) {
            for (int r = 0; r < rows; ++r) {
                #pragma unroll
                for (int rd = 0; rd < kPerWave; ++rd) {
                    s_top_v[wave][r][rd] = -INFINITY;
                    s_top_i[wave][r][rd] = 0x7fffffff;
                }
            }
        }

        #pragma unroll 1
        for (int u_tile = 0; u_tile < kNumTiles; ++u_tile) {
            const int u_base = u_tile * kTileRows;
            int acc[kTileRows][kR];
            #pragma unroll
            for (int u = 0; u < kTileRows; ++u) {
                #pragma unroll
                for (int r = 0; r < kR; ++r) {
                    acc[u][r] = 0;
                }
            }

            #pragma unroll 1
            for (int wi = 0; wi < nw_use; ++wi) {
                const int w = use_dyn ? s_widx[wi] : wi;
                const uint32_t * tp = table + (size_t) w * V_pad + wbase + u_base * kWave;
                uint32_t wreg[kTileRows];
                #pragma unroll
                for (int u = 0; u < kTileRows; ++u) {
                    wreg[u] = tp[u * kWave];
                }
                #pragma unroll
                for (int r = 0; r < kR; ++r) {
                    const int base = (wi * kR + r) * kBits;
                    const uint32_t nxb0 = s_buf.nxb[base + 0];
                    const uint32_t nxb1 = s_buf.nxb[base + 1];
                    const uint32_t nxb2 = s_buf.nxb[base + 2];
                    #pragma unroll
                    for (int u = 0; u < kTileRows; ++u) {
                        const uint32_t wd = wreg[u];
                        acc[u][r] += __popc(wd ^ nxb0)
                                   + (__popc(wd ^ nxb1) << 1)
                                   + (__popc(wd ^ nxb2) << 2);
                    }
                }
            }

            float sc[kTileRows];
            int orig[kTileRows];
            #pragma unroll
            for (int u = 0; u < kTileRows; ++u) {
                const int local = (u_base + u) * kWave + lane;
                orig[u] = local * n_waves + wave_global;
                sc[u]   = (orig[u] < V_limit) ? scale[wbase + (u_base + u) * kWave] : 0.0f;
            }

            #pragma unroll
            for (int r = 0; r < kR; ++r) {
                if (r >= rows) {
                    continue;
                }
                float vals[kTileRows];
                int   cur_id[kTileRows];
                #pragma unroll
                for (int u = 0; u < kTileRows; ++u) {
                    const float v = (orig[u] < V_limit) ? sc[u] * (float) (2 * acc[u][r] - K_bias) : -INFINITY;
                    vals[u]   = isnan(v) ? -INFINITY : v;
                    cur_id[u] = (orig[u] < V_limit) ? orig[u] : 0x7fffffff;
                }

                #pragma unroll
                for (int round = 0; round < kPerWave; ++round) {
                    float bv = vals[0];
                    int   bi = cur_id[0];
                    #pragma unroll
                    for (int u = 1; u < kTileRows; ++u) {
                        if (vals[u] > bv || (vals[u] == bv && cur_id[u] < bi)) {
                            bv = vals[u];
                            bi = cur_id[u];
                        }
                    }
                    #pragma unroll
                    for (int off = kWave / 2; off > 0; off >>= 1) {
                        const float ov = dh_shfl_xor(bv, off);
                        const int   oi = dh_shfl_xor(bi, off);
                        if (ov > bv || (ov == bv && oi < bi)) {
                            bv = ov;
                            bi = oi;
                        }
                    }
                    if (lane == 0 && bi < V_limit) {
                        if constexpr (kPerWave == 1) {
                            const float tv0 = s_top_v[wave][r][0];
                            const int   ti0 = s_top_i[wave][r][0];
                            if (bv > tv0 || (bv == tv0 && bi < ti0)) {
                                s_top_v[wave][r][0] = bv;
                                s_top_i[wave][r][0] = bi;
                            }
                        } else {
                            const float tv0 = s_top_v[wave][r][0];
                            const int   ti0 = s_top_i[wave][r][0];
                            const float tv1 = s_top_v[wave][r][1];
                            const int   ti1 = s_top_i[wave][r][1];
                            if (bv > tv0 || (bv == tv0 && bi < ti0)) {
                                s_top_v[wave][r][1] = tv0;
                                s_top_i[wave][r][1] = ti0;
                                s_top_v[wave][r][0] = bv;
                                s_top_i[wave][r][0] = bi;
                            } else if (bv > tv1 || (bv == tv1 && bi < ti1)) {
                                s_top_v[wave][r][1] = bv;
                                s_top_i[wave][r][1] = bi;
                            }
                        }
                    }
                    if constexpr (kPerWave > 1) {
                        #pragma unroll
                        for (int u = 0; u < kTileRows; ++u) {
                            if (cur_id[u] == bi) {
                                vals[u]   = -INFINITY;
                                cur_id[u] = 0x7fffffff;
                            }
                        }
                    }
                }
            }
        }

        if (lane == 0) {
            for (int r = 0; r < rows; ++r) {
                #pragma unroll
                for (int rd = 0; rd < kPerWave; ++rd) {
                    const int bi = s_top_i[wave][r][rd];
                    ids[(size_t) r * ld_ids + wave_global * kPerWave + rd] = (bi < V_limit) ? bi : -1;
                }
            }
        }
    }
}

template <int kR, int kPerWave>
static void dh_dispatch_words(
        cudaStream_t stream,
        int grid,
        const uint32_t * table,
        int V_limit,
        int K,
        int n_waves,
        int V_pad,
        const float * x,
        int rows,
        int32_t * ids,
        int ld_ids,
        int max_active_words) {
    switch (K / 32) {
        case 64:
            k_draft_head_bitslice3_wavetop<kR, kPerWave, 64><<<grid, 256, 0, stream>>>(
                table, V_limit, K, n_waves, V_pad, x, rows, ids, ld_ids, max_active_words);
            break;
        case 72:
            k_draft_head_bitslice3_wavetop<kR, kPerWave, 72><<<grid, 256, 0, stream>>>(
                table, V_limit, K, n_waves, V_pad, x, rows, ids, ld_ids, max_active_words);
            break;
        case 80:
            k_draft_head_bitslice3_wavetop<kR, kPerWave, 80><<<grid, 256, 0, stream>>>(
                table, V_limit, K, n_waves, V_pad, x, rows, ids, ld_ids, max_active_words);
            break;
        case 96:
            k_draft_head_bitslice3_wavetop<kR, kPerWave, 96><<<grid, 256, 0, stream>>>(
                table, V_limit, K, n_waves, V_pad, x, rows, ids, ld_ids, max_active_words);
            break;
        case 128:
            k_draft_head_bitslice3_wavetop<kR, kPerWave, 128><<<grid, 256, 0, stream>>>(
                table, V_limit, K, n_waves, V_pad, x, rows, ids, ld_ids, max_active_words);
            break;
        case 160:
            k_draft_head_bitslice3_wavetop<kR, kPerWave, 160><<<grid, 256, 0, stream>>>(
                table, V_limit, K, n_waves, V_pad, x, rows, ids, ld_ids, max_active_words);
            break;
        case 208:
            k_draft_head_bitslice3_wavetop<kR, kPerWave, 208><<<grid, 256, 0, stream>>>(
                table, V_limit, K, n_waves, V_pad, x, rows, ids, ld_ids, max_active_words);
            break;
        default:
            k_draft_head_bitslice3_wavetop<kR, kPerWave, 0><<<grid, 256, 0, stream>>>(
                table, V_limit, K, n_waves, V_pad, x, rows, ids, ld_ids, max_active_words);
            break;
    }
}

template <int kPerWave>
static void dh_dispatch_rows(
        cudaStream_t stream,
        int grid,
        const uint32_t * table,
        int V_limit,
        int K,
        int n_waves,
        int V_pad,
        const float * x,
        int N,
        int32_t * ids,
        int ld_ids,
        int max_active_words) {
    const int n_words = K >> 5;
    const int nw_eff  = (max_active_words > 0 && max_active_words < n_words) ? max_active_words : n_words;

    // kR=16 uses ~28 KiB LDS (kLdsWords=128) or ~34 KiB (kLdsWords=160) and reads each sign-table
    // cache line once per 16 rows.
    if (N > 8 && nw_eff <= 160) {
        for (int q0 = 0; q0 < N; q0 += 16) {
            const int rows   = std::min(16, N - q0);
            const float * xq = x + (size_t) q0 * K;
            int32_t * idsq   = ids + (size_t) q0 * ld_ids;
            if (rows == 1) {
                dh_dispatch_words<1, kPerWave>(stream, grid, table, V_limit, K, n_waves, V_pad, xq, rows, idsq, ld_ids, max_active_words);
            } else if (rows == 2) {
                dh_dispatch_words<2, kPerWave>(stream, grid, table, V_limit, K, n_waves, V_pad, xq, rows, idsq, ld_ids, max_active_words);
            } else if (rows <= 4) {
                dh_dispatch_words<4, kPerWave>(stream, grid, table, V_limit, K, n_waves, V_pad, xq, rows, idsq, ld_ids, max_active_words);
            } else if (rows <= 8) {
                dh_dispatch_words<8, kPerWave>(stream, grid, table, V_limit, K, n_waves, V_pad, xq, rows, idsq, ld_ids, max_active_words);
            } else if (nw_eff <= 128) {
                k_draft_head_bitslice3_wavetop_wide<16, kPerWave, 128><<<grid, 256, 0, stream>>>(
                    table, V_limit, K, n_waves, V_pad, xq, rows, idsq, ld_ids, max_active_words);
            } else {
                k_draft_head_bitslice3_wavetop_wide<16, kPerWave, 160><<<grid, 256, 0, stream>>>(
                    table, V_limit, K, n_waves, V_pad, xq, rows, idsq, ld_ids, max_active_words);
            }
        }
        return;
    }

    for (int q0 = 0; q0 < N; q0 += 8) {
        const int rows   = std::min(8, N - q0);
        const float * xq = x + (size_t) q0 * K;
        int32_t * idsq   = ids + (size_t) q0 * ld_ids;
        if (rows == 1) {
            dh_dispatch_words<1, kPerWave>(stream, grid, table, V_limit, K, n_waves, V_pad, xq, rows, idsq, ld_ids, max_active_words);
        } else if (rows == 2) {
            dh_dispatch_words<2, kPerWave>(stream, grid, table, V_limit, K, n_waves, V_pad, xq, rows, idsq, ld_ids, max_active_words);
        } else if (rows <= 4) {
            dh_dispatch_words<4, kPerWave>(stream, grid, table, V_limit, K, n_waves, V_pad, xq, rows, idsq, ld_ids, max_active_words);
        } else {
            dh_dispatch_words<8, kPerWave>(stream, grid, table, V_limit, K, n_waves, V_pad, xq, rows, idsq, ld_ids, max_active_words);
        }
    }
}

template <bool kCompact>
static __global__ __launch_bounds__(256) void k_draft_head_gather_gemv_q4_K(
        const void    * __restrict__ vx,
        int k_embd,
        int n_vocab,
        const int32_t * __restrict__ ids_all,
        int m,
        const float   * __restrict__ x_all,
        float         * __restrict__ dst_all) {
    const int lane = threadIdx.x & (kWave - 1);
    const int j    = blockIdx.x * (blockDim.x / kWave) + (threadIdx.x / kWave);
    if (j >= m) {
        return;
    }
    const int col = blockIdx.y;
    const int row = ids_all[(size_t) col * m + j];
    if (row < 0 || row >= n_vocab) {
        if constexpr (kCompact) {
            if (lane == 0) {
                dst_all[(size_t) col * m + j] = -INFINITY;
            }
        }
        return;
    }
    const int nb = k_embd / QK_K;
    const block_q4_K * wrow = ((const block_q4_K *) vx) + (size_t) row * nb;
    const float * xq = x_all + (size_t) col * k_embd;

    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const block_q4_K & blk = wrow[b];
        const float2 dm = __half22float2(blk.dm);
        const float * xb = xq + b * QK_K;
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const uint8_t qbyte = blk.qs[pair * 32 + lane];
            uint8_t sc0, m0, sc1, m1;
            dh_get_scale_min_k4(pair * 2 + 0, blk.scales, sc0, m0);
            dh_get_scale_min_k4(pair * 2 + 1, blk.scales, sc1, m1);
            const float w0 = dm.x * (float) sc0 * (float) (qbyte & 0x0F) - dm.y * (float) m0;
            const float w1 = dm.x * (float) sc1 * (float) (qbyte >>   4) - dm.y * (float) m1;
            acc = fmaf(w0, xb[pair * 64 +      lane], acc);
            acc = fmaf(w1, xb[pair * 64 + 32 + lane], acc);
        }
    }
    acc = warp_reduce_sum<kWave>(acc);
    if (lane == 0) {
        if constexpr (kCompact) {
            dst_all[(size_t) col * m + j] = acc;
        } else {
            dst_all[(size_t) col * n_vocab + row] = acc;
        }
    }
}

template <bool kCompact>
static __global__ __launch_bounds__(256) void k_draft_head_gather_gemv_q6_K(
        const void    * __restrict__ vx,
        int k_embd,
        int n_vocab,
        const int32_t * __restrict__ ids_all,
        int m,
        const float   * __restrict__ x_all,
        float         * __restrict__ dst_all) {
    const int lane = threadIdx.x & (kWave - 1);
    const int j    = blockIdx.x * (blockDim.x / kWave) + (threadIdx.x / kWave);
    if (j >= m) {
        return;
    }
    const int col = blockIdx.y;
    const int row = ids_all[(size_t) col * m + j];
    if (row < 0 || row >= n_vocab) {
        if constexpr (kCompact) {
            if (lane == 0) {
                dst_all[(size_t) col * m + j] = -INFINITY;
            }
        }
        return;
    }
    const int n_blocks = k_embd / QK_K;
    const block_q6_K * row_blks = ((const block_q6_K *) vx) + (size_t) row * n_blocks;
    const float * x = x_all + (size_t) col * k_embd;

    float acc = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        const block_q6_K & blk = row_blks[b];
        const float d = __half2float(blk.d);
        const float * xb = x + b * QK_K;
        float blk_sum = 0.0f;
        #pragma unroll
        for (int ip = 0; ip < 2; ++ip) {
            const int is = (ip << 3) + (lane >> 4);
            const uint8_t ql0 = blk.ql[(ip << 6) + lane];
            const uint8_t ql1 = blk.ql[(ip << 6) + 32 + lane];
            const uint8_t qh  = blk.qh[(ip << 5) + lane];
            const int8_t q0 = (int8_t) ((ql0 & 0xF) | (((qh >> 0) & 3) << 4)) - 32;
            const int8_t q1 = (int8_t) ((ql1 & 0xF) | (((qh >> 2) & 3) << 4)) - 32;
            const int8_t q2 = (int8_t) ((ql0 >>  4) | (((qh >> 4) & 3) << 4)) - 32;
            const int8_t q3 = (int8_t) ((ql1 >>  4) | (((qh >> 6) & 3) << 4)) - 32;
            const float * xp = xb + (ip << 7) + lane;
            blk_sum = fmaf((float) (blk.scales[is + 0] * q0), xp[ 0], blk_sum);
            blk_sum = fmaf((float) (blk.scales[is + 2] * q1), xp[32], blk_sum);
            blk_sum = fmaf((float) (blk.scales[is + 4] * q2), xp[64], blk_sum);
            blk_sum = fmaf((float) (blk.scales[is + 6] * q3), xp[96], blk_sum);
        }
        acc = fmaf(d, blk_sum, acc);
    }
    acc = warp_reduce_sum<kWave>(acc);
    if (lane == 0) {
        if constexpr (kCompact) {
            dst_all[(size_t) col * m + j] = acc;
        } else {
            dst_all[(size_t) col * n_vocab + row] = acc;
        }
    }
}

// Coalesced Q8_0 gather: 8 lanes per 32-element block (each lane loads 4 contiguous int8 + float4)
template <bool kCompact>
static __global__ __launch_bounds__(256) void k_draft_head_gather_gemv_q8_0(
        const void    * __restrict__ vx,
        int k_embd,
        int n_vocab,
        const int32_t * __restrict__ ids_all,
        int m,
        const float   * __restrict__ x_all,
        float         * __restrict__ dst_all) {
    const int lane = threadIdx.x & (kWave - 1);
    const int j    = blockIdx.x * (blockDim.x / kWave) + (threadIdx.x / kWave);
    if (j >= m) {
        return;
    }
    const int col = blockIdx.y;
    const int row = ids_all[(size_t) col * m + j];
    if (row < 0 || row >= n_vocab) {
        if constexpr (kCompact) {
            if (lane == 0) {
                dst_all[(size_t) col * m + j] = -INFINITY;
            }
        }
        return;
    }
    const int nb = k_embd / QK8_0;
    const block_q8_0 * wrow = ((const block_q8_0 *) vx) + (size_t) row * nb;
    const float * xq = x_all + (size_t) col * k_embd;

    constexpr int kBlocksPerStep = kWave / 8; // 4
    const int blk_in_step = lane >> 3;
    const int sub4        = (lane & 7) << 2;

    float acc = 0.0f;
    for (int b = blk_in_step; b < nb; b += kBlocksPerStep) {
        const block_q8_0 & blk = wrow[b];
        const float d = __half2float(blk.d);
        const float4 xv = *reinterpret_cast<const float4 *>(xq + b * QK8_0 + sub4);
        const int8_t * qs = blk.qs + sub4;
        const float s = fmaf((float) qs[0], xv.x,
                        fmaf((float) qs[1], xv.y,
                        fmaf((float) qs[2], xv.z, (float) qs[3] * xv.w)));
        acc = fmaf(d, s, acc);
    }
    acc = warp_reduce_sum<kWave>(acc);
    if (lane == 0) {
        if constexpr (kCompact) {
            dst_all[(size_t) col * m + j] = acc;
        } else {
            dst_all[(size_t) col * n_vocab + row] = acc;
        }
    }
}

// Stage 3 (fused DFlash2 selector path): in-register top-K over compact [M, N] shortlist scores,
// writing sorted candidate vocab IDs into out_ids [k_top, N] and exact logits into out_vals [k_top, N].
// Tie-breaks by smallest vocab ID (matching ggml_top_k semantics).
static __global__ __launch_bounds__(256) void k_draft_head_compact_topk(
        const float   * __restrict__ scores,
        const int32_t * __restrict__ ids,
        int M,
        int k_top,
        int32_t       * __restrict__ out_ids,
        float         * __restrict__ out_vals) {
    constexpr int kThreads  = 256;
    constexpr int kNumWaves = kThreads / kWave; // 8
    constexpr int kMaxRegs  = 8;                // handles M <= 2048 completely in registers

    __shared__ float s_v[kNumWaves];
    __shared__ int   s_i[kNumWaves];
    __shared__ int   s_pick;
    __shared__ int   s_picked[kMaxTopK];

    const int q    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid / kWave;

    scores   += (size_t) q * M;
    ids      += (size_t) q * M;
    out_ids  += (size_t) q * k_top;
    if (out_vals) {
        out_vals += (size_t) q * k_top;
    }

    if (M <= kMaxRegs * kThreads) {
        float vr[kMaxRegs];
        int   ir[kMaxRegs];
        #pragma unroll
        for (int u = 0; u < kMaxRegs; ++u) {
            const int idx = tid + u * kThreads;
            if (idx < M) {
                const int tok = ids[idx];
                const float v = (tok >= 0) ? scores[idx] : -INFINITY;
                vr[u] = isnan(v) ? -INFINITY : v;
                ir[u] = (tok >= 0) ? tok : 0x7fffffff;
            } else {
                vr[u] = -INFINITY;
                ir[u] = 0x7fffffff;
            }
        }

        for (int r = 0; r < k_top; ++r) {
            float bv = vr[0];
            int   bi = ir[0];
            #pragma unroll
            for (int u = 1; u < kMaxRegs; ++u) {
                if (vr[u] > bv || (vr[u] == bv && ir[u] < bi)) {
                    bv = vr[u];
                    bi = ir[u];
                }
            }
            #pragma unroll
            for (int off = kWave / 2; off > 0; off >>= 1) {
                const float ov = dh_shfl_xor(bv, off);
                const int   oi = dh_shfl_xor(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                s_v[wave] = bv;
                s_i[wave] = bi;
            }
            __syncthreads();
            if (tid == 0) {
                float gv = s_v[0];
                int   gi = s_i[0];
                #pragma unroll
                for (int w = 1; w < kNumWaves; ++w) {
                    if (s_v[w] > gv || (s_v[w] == gv && s_i[w] < gi)) {
                        gv = s_v[w];
                        gi = s_i[w];
                    }
                }
                s_pick = gi;
                out_ids[r] = (gi < 0x7fffffff) ? gi : 0;
                if (out_vals) {
                    out_vals[r] = gv;
                }
            }
            __syncthreads();
            const int pick = s_pick;
            #pragma unroll
            for (int u = 0; u < kMaxRegs; ++u) {
                if (ir[u] == pick) {
                    vr[u] = -INFINITY;
                    ir[u] = 0x7fffffff;
                }
            }
        }
    } else {
        for (int r = 0; r < k_top; ++r) {
            float bv = -INFINITY;
            int   bi = 0x7fffffff;
            for (int idx = tid; idx < M; idx += kThreads) {
                const int tok = ids[idx];
                if (tok < 0) {
                    continue;
                }
                bool used = false;
                for (int p = 0; p < r; ++p) {
                    if (s_picked[p] == tok) {
                        used = true;
                        break;
                    }
                }
                if (used) {
                    continue;
                }
                const float v = scores[idx];
                const float vf = isnan(v) ? -INFINITY : v;
                if (vf > bv || (vf == bv && tok < bi)) {
                    bv = vf;
                    bi = tok;
                }
            }
            #pragma unroll
            for (int off = kWave / 2; off > 0; off >>= 1) {
                const float ov = dh_shfl_xor(bv, off);
                const int   oi = dh_shfl_xor(bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                s_v[wave] = bv;
                s_i[wave] = bi;
            }
            __syncthreads();
            if (tid == 0) {
                float gv = s_v[0];
                int   gi = s_i[0];
                #pragma unroll
                for (int w = 1; w < kNumWaves; ++w) {
                    if (s_v[w] > gv || (s_v[w] == gv && s_i[w] < gi)) {
                        gv = s_v[w];
                        gi = s_i[w];
                    }
                }
                s_picked[r] = gi;
                out_ids[r]  = (gi < 0x7fffffff) ? gi : 0;
                if (out_vals) {
                    out_vals[r] = gv;
                }
            }
            __syncthreads();
        }
    }
}

static bool build_draft_head_cache(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * src0) {
    cudaStream_t stream = ctx.stream();
#if defined(GGML_USE_HIP)
    hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(stream, &cap_st) == hipSuccess && cap_st != hipStreamCaptureStatusNone) {
        return false;
    }
#elif defined(USE_CUDA_GRAPH)
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) {
        return false;
    }
#endif

    if (ctx.draft_head == nullptr) {
        ctx.draft_head = new ggml_cuda_draft_head_cache();
    }
    auto & c = *ctx.draft_head;
    c.release(ctx.device);

    const int n       = (int) src0->ne[1];
    const int k       = (int) src0->ne[0];
    const int n_waves = (n + kRowsPerWave - 1) / kRowsPerWave;
    const int v_pad   = n_waves * kRowsPerWave;
    const int n_words = k / 32;

    c.weight_data = src0->data;
    c.weight_buf  = src0->buffer;
    c.ne00        = src0->ne[0];
    c.ne01        = src0->ne[1];
    c.type        = src0->type;

    const size_t table_bytes  = (size_t) (n_words + 1) * (size_t) v_pad * sizeof(uint32_t);
    const size_t ids_bytes    = (size_t) kMaxBatch * (size_t) n_waves * 2 * sizeof(int32_t);
    const size_t scores_bytes = (size_t) kMaxBatch * (size_t) n_waves * 2 * sizeof(float);
    const size_t total_bytes  = table_bytes + ids_bytes + scores_bytes;

    ggml_cuda_set_device(ctx.device);

#if defined(GGML_USE_HIP)
    size_t mem_free = 0, mem_total = 0;
    if (hipMemGetInfo(&mem_free, &mem_total) != hipSuccess ||
            mem_free < total_bytes + (128ULL << 20)) {
        GGML_LOG_WARN("%s: skipping draft head shortlist for %dx%d %s (need %.1f + 128.0 MiB, free %.1f MiB)\n",
                __func__, n, k, ggml_type_name(src0->type),
                total_bytes / (1024.0 * 1024.0), mem_free / (1024.0 * 1024.0));
        c.failed = true;
        return false;
    }
#endif

    if (cudaMalloc(&c.table, table_bytes) != cudaSuccess ||
            cudaMalloc(&c.ids, ids_bytes) != cudaSuccess ||
            cudaMalloc(&c.scores, scores_bytes) != cudaSuccess) {
        (void) cudaGetLastError(); // clear sticky allocation error before returning false
        c.release(ctx.device);
        c.weight_data = src0->data;
        c.weight_buf  = src0->buffer;
        c.ne00        = src0->ne[0];
        c.ne01        = src0->ne[1];
        c.type        = src0->type;
        c.failed      = true;
        return false;
    }

    const unsigned blocks = (unsigned) ((v_pad + 255) / 256);
    if (src0->type == GGML_TYPE_Q6_K) {
        k_draft_head_build_sign<0><<<blocks, 256, 0, stream>>>(src0->data, n, k, n_waves, v_pad, c.table);
    } else if (src0->type == GGML_TYPE_Q8_0) {
        k_draft_head_build_sign<1><<<blocks, 256, 0, stream>>>(src0->data, n, k, n_waves, v_pad, c.table);
    } else {
        k_draft_head_build_sign<2><<<blocks, 256, 0, stream>>>(src0->data, n, k, n_waves, v_pad, c.table);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));

    c.n_waves = n_waves;
    c.v_pad   = v_pad;
    c.n_words = n_words;
    GGML_LOG_INFO("%s: built 3-bit bitwise draft shortlist for %dx%d %s on dev %d (%.1f MiB)\n",
            __func__, n, k, ggml_type_name(src0->type), ctx.device,
            total_bytes / (1024.0 * 1024.0));
    return true;
}

static bool prepare_draft_head(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * src0,
        const ggml_tensor         * src1,
        const ggml_tensor         * mm_node,
        int                       & k_per_wave_out,
        int                       & max_active_words_out) {
    if (ggml_get_op_params_i32(mm_node, 1) != GGML_HINT_DRAFT_HEAD) {
        return false;
    }
    static const bool off = ggml_env_flag("GGML_CUDA_NO_DRAFT_HEAD", false);
    if (off) {
        return false;
    }

    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    if (warp_size != kWave) {
        return false;
    }
    if (src0->type != GGML_TYPE_Q4_K && src0->type != GGML_TYPE_Q6_K && src0->type != GGML_TYPE_Q8_0) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne11 = src1->ne[1];
    if (ne00 < 32 || ne00 > kMaxK || (ne00 % 32) != 0) {
        return false;
    }
    if ((src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q6_K) && (ne00 % QK_K) != 0) {
        return false;
    }
    if (ne01 < 32768 || ne01 > INT32_MAX - kRowsPerWave || ne11 < 1 || ne11 > kMaxBatch) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
        return false;
    }
    if (((uintptr_t) src1->data & 15u) != 0) {
        return false;
    }
    if (src0->buffer && ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }

    if (ctx.draft_head == nullptr ||
            ctx.draft_head->weight_data != src0->data ||
            ctx.draft_head->weight_buf  != src0->buffer ||
            ctx.draft_head->ne00        != ne00 ||
            ctx.draft_head->ne01        != ne01 ||
            ctx.draft_head->type        != src0->type) {
        if (!build_draft_head_cache(ctx, src0)) {
            return false;
        }
    }
    if (ctx.draft_head->failed) {
        return false;
    }

    static const int k_per_wave = []() -> int {
        if (const char * env_k = std::getenv("LLAMA_MTP_SHORTLIST_K")) {
            const int v = std::atoi(env_k);
            if (v == 1 || v == 2) {
                return v;
            }
        }
        return 2;
    }();

    static const int env_max_k = []() -> int {
        if (const char * env_mk = std::getenv("LLAMA_MTP_SHORTLIST_MAX_K")) {
            return std::max(0, std::atoi(env_mk));
        }
        return -1;
    }();

    const auto & c = *ctx.draft_head;
    int max_active_words = 0;
    const int op_max_words = ggml_get_op_params_i32(mm_node, 2);
    if (env_max_k >= 0) {
        max_active_words = (env_max_k + 31) / 32;
    } else if (op_max_words > 0) {
        max_active_words = op_max_words;
    } else if (c.n_words > 96) {
        // Wide-K MTP/DFlash1 (e.g. K=5120/6656): 2560-dim (80-word) dynamic batch X-energy cap.
        max_active_words = 80;
    } else if (c.n_words > 48 && (size_t) c.v_pad * 80 * sizeof(uint32_t) > (64ULL << 20)) {
        // Large-vocab K<=3072 heads (e.g. NemoChonk 262k x 3072): 1536-dim (48w = 49 MiB) fits R9700 64 MiB L3.
        max_active_words = 48;
    } else if (c.n_words > 80) {
        max_active_words = 80;
    }

    k_per_wave_out       = k_per_wave;
    max_active_words_out = max_active_words;
    return true;
}

template <bool kCompact>
static void launch_stage1_and_stage2(
        cudaStream_t                  stream,
        const ggml_cuda_draft_head_cache & c,
        const ggml_tensor           * src0,
        const ggml_tensor           * src1,
        float                       * dst_data,
        int                           k_per_wave,
        int                           max_active_words) {
    const int n  = (int) src0->ne[1];
    const int k  = (int) src0->ne[0];
    const int nb = (int) src1->ne[1];
    const int m  = c.n_waves * k_per_wave;

    // Stage 1: 3-bit bit-sliced X x 1-bit W shortlist with wave-local top-k_per_wave (full-grid dispatch).
    const int rows_per_blk = (256 / kWave) * kRowsPerWave;
    const int grid = (c.v_pad + rows_per_blk - 1) / rows_per_blk;
    if (k_per_wave == 1) {
        dh_dispatch_rows<1>(stream, grid, c.table, n, k, c.n_waves, c.v_pad,
                            (const float *) src1->data, nb, c.ids, m, max_active_words);
    } else {
        dh_dispatch_rows<2>(stream, grid, c.table, n, k, c.n_waves, c.v_pad,
                            (const float *) src1->data, nb, c.ids, m, max_active_words);
    }

    // Stage 2: Exact gathered GEMV on the shortlisted rows (compact [m, nb] or scattered [n, nb]).
    const unsigned gather_bx = (unsigned) ((m + (256 / kWave) - 1) / (256 / kWave));
    const dim3 gather_grid(gather_bx, (unsigned) nb, 1);
    if (src0->type == GGML_TYPE_Q6_K) {
        k_draft_head_gather_gemv_q6_K<kCompact><<<gather_grid, 256, 0, stream>>>(
                src0->data, k, n, c.ids, m, (const float *) src1->data, dst_data);
    } else if (src0->type == GGML_TYPE_Q8_0) {
        k_draft_head_gather_gemv_q8_0<kCompact><<<gather_grid, 256, 0, stream>>>(
                src0->data, k, n, c.ids, m, (const float *) src1->data, dst_data);
    } else {
        k_draft_head_gather_gemv_q4_K<kCompact><<<gather_grid, 256, 0, stream>>>(
                src0->data, k, n, c.ids, m, (const float *) src1->data, dst_data);
    }
}

} // namespace

void ggml_cuda_draft_head_cache_free(ggml_backend_cuda_context & ctx) {
    if (ctx.draft_head != nullptr) {
        ctx.draft_head->release(ctx.device);
        delete ctx.draft_head;
        ctx.draft_head = nullptr;
    }
}

bool ggml_cuda_draft_head_mul_mat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * src0,
        const ggml_tensor         * src1,
        ggml_tensor               * dst) {
    if (dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) || ((uintptr_t) dst->data & 15u) != 0) {
        return false;
    }
    int k_per_wave = 2;
    int max_active_words = 0;
    if (!prepare_draft_head(ctx, src0, src1, dst, k_per_wave, max_active_words)) {
        return false;
    }

    const auto & c = *ctx.draft_head;
    cudaStream_t stream = ctx.stream();

    // 1. Fill output logits with -INFINITY (vectorized float4).
    const int64_t n_elem = src0->ne[1] * src1->ne[1];
    const unsigned fill_blocks = (unsigned) std::min<int64_t>((n_elem / 4 + 255) / 256, 4096);
    k_draft_head_fill_neginf<<<std::max(1u, fill_blocks), 256, 0, stream>>>((float *) dst->data, n_elem);

    // 2 + 3. Stage 1 shortlist + Stage 2 exact scattered gather GEMV.
    launch_stage1_and_stage2<false>(stream, c, src0, src1, (float *) dst->data, k_per_wave, max_active_words);
    return true;
}

bool ggml_cuda_draft_head_topk_fused(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * src0,
        const ggml_tensor         * src1,
        const ggml_tensor         * mm_node,
        ggml_tensor               * dst_ids,
        ggml_tensor               * dst_vals) {
    if (!mm_node || mm_node->type != GGML_TYPE_F32) {
        return false;
    }
    if (!dst_ids || dst_ids->type != GGML_TYPE_I32 || !ggml_is_contiguous(dst_ids)) {
        return false;
    }
    if (dst_vals && (dst_vals->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst_vals))) {
        return false;
    }
    const int k_top = (int) dst_ids->ne[0];
    const int nb    = (int) src1->ne[1];
    if (k_top < 1 || k_top > kMaxTopK || dst_ids->ne[1] != nb || dst_ids->ne[2] != 1 || dst_ids->ne[3] != 1) {
        return false;
    }
    if (dst_vals && (dst_vals->ne[0] != 1 || dst_vals->ne[1] != k_top || dst_vals->ne[2] != nb || dst_vals->ne[3] != 1)) {
        return false;
    }

    int k_per_wave = 2;
    int max_active_words = 0;
    if (!prepare_draft_head(ctx, src0, src1, mm_node, k_per_wave, max_active_words)) {
        return false;
    }

    const auto & c = *ctx.draft_head;
    const int m = c.n_waves * k_per_wave;
    if (k_top > m) {
        return false;
    }

    cudaStream_t stream = ctx.stream();

    // 1 + 2. Stage 1 shortlist + Stage 2 exact compact gather GEMV into c.scores [m, nb].
    launch_stage1_and_stage2<true>(stream, c, src0, src1, c.scores, k_per_wave, max_active_words);

    // 3. Stage 3 compact in-register top-K directly into dst_ids [k_top, nb] and dst_vals [1, k_top, nb].
    k_draft_head_compact_topk<<<(unsigned) nb, 256, 0, stream>>>(
            c.scores, c.ids, m, k_top,
            (int32_t *) dst_ids->data,
            dst_vals ? (float *) dst_vals->data : nullptr);
    return true;
}
