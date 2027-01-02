#include "draft-head.cuh"
#include "ggml-env.h"
#include "ggml-impl.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

// ============================================================================
// PopSieve v2 Draft LM-Head: Stateless Hadamard + 4-bit Native udot8 x 1-bit W
// Shortlist (Full-K Linear + Two-Stage MALL-Resident Split) + Exact Rerank
// (Q4_K / Q6_K / Q8_0, wave32 RDNA3.5 / RDNA4 + portable SWAR fallback)
//
// Features:
//   - Stateless fmix32 involution FWHT (0 bytes rotation metadata, 1*K*4 LDS in-place
//     for both 1-round and 2-round Hadamard; fused with ldexpf(+-80) overflow-safe RMS
//     and 4-bit query quantization in a single Prep kernel launch).
//   - Wave-interleaved coalesced bijection:
//       slot = wave * 256 + local  <->  orig = local * n_waves + wave
//     Spreads frequent low-ID BPE tokens evenly across all 256-row chunks.
//   - 4-bit symmetric-odd activation quantization (q = 2*k - 15 in {-15..+15}, 16 levels,
//     clip = 2.9*rms under Hadamard / 3.2*rms unrotated) x 1-bit sign weights via native
//     RDNA3/4 v_dot8_u32_u4 (__builtin_amdgcn_udot8) and 128-bit uint4 loads:
//       * Full-K Linear mode (when 1-bit table fits GPU MALL, e.g. <= 62 MiB on R9700
//         gfx1201): [n_steps][V_pad] uint4, 8 rows/thread, zero-barrier wave-local top-K.
//       * Two-Stage MALL-Resident mode (when full table exceeds MALL, e.g. NemoChonk 96 MiB
//         on R9700 or Qwen4/Inkling/NemoChonk on Strix Halo 32 MiB MALL): contiguous
//         MALL-resident lead [n_waves][lead_steps][256] + row-major rest [V_pad][rest_steps]
//         gated by per-block mean + z*std, scoring 100% of K dims on every candidate.
//   - Joint DSpark shortlist (1-bit Hadamard output.weight + 2-bit {-3,-1,+1,+3} markov_w2)
//     with build-time empirical gain calibration (score_gain = sum||w||^2 / sum(w_hat.w))
//     folded into query scales at zero runtime cost.
//   - Stage 2 evaluates exact Q4_K / Q6_K / coalesced Q8_0 dot products on the shortlisted
//     rows, either scattered into full dst or compacted into [M, N] for fused register top-K.
// ============================================================================

namespace {

constexpr int kWave           = 32;
constexpr int kRowsPerWave    = 256;
constexpr int kMaxWords       = 256; // K <= 8192
constexpr int kMaxSteps       = 64;  // ceil(kMaxWords / 4) = 128-dim uint4 steps
constexpr int kMaxK           = kMaxWords * 32;
constexpr int kMaxBatch       = 32;
constexpr int kMaxTopK        = 64;
constexpr int kMaxMarkovWords = 32;  // R <= 1024
constexpr int kMaxMarkovR     = kMaxMarkovWords * 32;

// Compact L2/sL1-resident buffer written once per batch by k_draft_head_prep_4b (~128 KiB).
struct dh_prep4b_buf {
    uint32_t q[kMaxSteps][kMaxBatch][4][4]; // [step][r][nibble_group 0..3][word 0..3]
    int32_t  sum_all[kMaxBatch];            // sum_{i=0}^{K-1} k_i
    int32_t  sum_lead[kMaxBatch];           // sum_{i=0}^{lead_dims-1} k_i
    float    q_unit[kMaxBatch];             // calibrated float unit per odd-integer step
    uint8_t  zero_row[kMaxBatch];           // 1 if query row is all-zero / empty
};

} // namespace

struct ggml_cuda_draft_head_cache {
    const void * weight_data = nullptr;
    const void * weight_buf  = nullptr;
    int64_t      ne00        = 0;
    int64_t      ne01        = 0;
    ggml_type    type        = GGML_TYPE_COUNT;
    int          n_waves       = 0;
    int          v_pad         = 0;
    int          n_words       = 0;
    int          n_steps       = 0;
    int          lead_steps    = 0;
    int          rest_steps    = 0;
    bool         failed        = false;
    bool         use_hadamard  = false;
    bool         use_two_stage = false;
    int          had_blk       = 0;
    bool         had_two_round = false;
    float        score_gain    = 1.0f; // empirical sum(||w'||^2) / sum(w_hat . w')

    uint4         * table_full    = nullptr; // [n_steps][v_pad] when !use_two_stage
    uint4         * table_lead    = nullptr; // [n_waves][lead_steps][256] when use_two_stage
    uint4         * table_rest    = nullptr; // [v_pad][rest_steps] when use_two_stage
    float         * row_scale     = nullptr; // [v_pad] mean(|w'|)
    int16_t       * pop_diff_all  = nullptr; // [v_pad] (2*popcnt(w) - K)
    int16_t       * pop_diff_lead = nullptr; // [v_pad] (2*popcnt(w_lead) - lead_dims)
    dh_prep4b_buf * prep4b        = nullptr; // single-instance L2/sL1 query prep buffer
    int32_t       * ids           = nullptr; // [kMaxBatch * n_waves * 2]
    float         * scores        = nullptr; // [kMaxBatch * n_waves * 2]

    // Nested 2-bit symmetric-odd {-3,-1,+1,+3} cache for DSpark markov_w2 + pre-permuted bias,
    // aligned to the exact same V_pad wave-interleaved permutation as the 1-bit sign table.
    struct markov_cache {
        const void * w2_data    = nullptr;
        const void * w2_buf     = nullptr;
        int64_t      w2_ne0     = 0;
        int64_t      w2_ne1     = 0;
        ggml_type    w2_type    = GGML_TYPE_COUNT;
        const void * b2_data    = nullptr;
        const void * b2_buf     = nullptr;
        int          v_pad      = 0;
        int          n_words    = 0;
        float        score_gain = 1.0f;
        uint32_t   * table      = nullptr; // [(2 * n_words + 3) * v_pad]

        void release(int device) {
            if (table) {
                ggml_cuda_set_device(device);
                CUDA_CHECK(cudaFree(table));
                table = nullptr;
            }
            w2_data    = nullptr;
            w2_buf     = nullptr;
            w2_ne0     = 0;
            w2_ne1     = 0;
            w2_type    = GGML_TYPE_COUNT;
            b2_data    = nullptr;
            b2_buf     = nullptr;
            v_pad      = 0;
            n_words    = 0;
            score_gain = 1.0f;
        }
    } markov;

    void release(int device) {
        markov.release(device);
        if (table_full || table_lead || table_rest || row_scale ||
                pop_diff_all || pop_diff_lead || prep4b || ids || scores) {
            ggml_cuda_set_device(device);
            if (table_full)    { CUDA_CHECK(cudaFree(table_full));    table_full    = nullptr; }
            if (table_lead)    { CUDA_CHECK(cudaFree(table_lead));    table_lead    = nullptr; }
            if (table_rest)    { CUDA_CHECK(cudaFree(table_rest));    table_rest    = nullptr; }
            if (row_scale)     { CUDA_CHECK(cudaFree(row_scale));     row_scale     = nullptr; }
            if (pop_diff_all)  { CUDA_CHECK(cudaFree(pop_diff_all));  pop_diff_all  = nullptr; }
            if (pop_diff_lead) { CUDA_CHECK(cudaFree(pop_diff_lead)); pop_diff_lead = nullptr; }
            if (prep4b)        { CUDA_CHECK(cudaFree(prep4b));        prep4b        = nullptr; }
            if (ids)           { CUDA_CHECK(cudaFree(ids));           ids           = nullptr; }
            if (scores)        { CUDA_CHECK(cudaFree(scores));        scores        = nullptr; }
        }
        weight_data   = nullptr;
        weight_buf    = nullptr;
        ne00          = 0;
        ne01          = 0;
        type          = GGML_TYPE_COUNT;
        n_waves       = 0;
        v_pad         = 0;
        n_words       = 0;
        n_steps       = 0;
        lead_steps    = 0;
        rest_steps    = 0;
        failed        = false;
        use_hadamard  = false;
        use_two_stage = false;
        had_blk       = 0;
        had_two_round = false;
        score_gain    = 1.0f;
    }
};

namespace {

template <typename T>
static __device__ __forceinline__ T dh_shfl_xor(T val, int off) {
#if defined(GGML_USE_HIP)
    return __shfl_xor(val, off, kWave);
#else
    return __shfl_xor_sync(0xffffffffu, val, off, kWave);
#endif
}

static __device__ __forceinline__ uint32_t dh_ballot(bool pred) {
#if defined(GGML_USE_HIP)
    return (uint32_t) __ballot(pred);
#else
    return __ballot_sync(0xffffffffu, pred);
#endif
}

static __device__ __forceinline__ float dh_wave_sum_f32(float v) {
    v += dh_shfl_xor(v, 16);
    v += dh_shfl_xor(v, 8);
    v += dh_shfl_xor(v, 4);
    v += dh_shfl_xor(v, 2);
    v += dh_shfl_xor(v, 1);
    return v;
}

static __device__ __forceinline__ float dh_wave_max_f32(float v) {
    v = fmaxf(v, dh_shfl_xor(v, 16));
    v = fmaxf(v, dh_shfl_xor(v, 8));
    v = fmaxf(v, dh_shfl_xor(v, 4));
    v = fmaxf(v, dh_shfl_xor(v, 2));
    v = fmaxf(v, dh_shfl_xor(v, 1));
    return v;
}

static __device__ __forceinline__ int dh_wave_sum_i32(int v) {
    v += dh_shfl_xor(v, 16);
    v += dh_shfl_xor(v, 8);
    v += dh_shfl_xor(v, 4);
    v += dh_shfl_xor(v, 2);
    v += dh_shfl_xor(v, 1);
    return v;
}

static __device__ __forceinline__ void dh_atomic_add_f64(double * addr, double val) {
#if defined(GGML_USE_HIP) || !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 600
    atomicAdd(addr, val);
#else
    unsigned long long * addr_ull = reinterpret_cast<unsigned long long *>(addr);
    unsigned long long old = *addr_ull;
    unsigned long long assumed;
    do {
        assumed = old;
        old = atomicCAS(addr_ull, assumed, __double_as_longlong(val + __longlong_as_double(assumed)));
    } while (assumed != old);
#endif
}

// Native RDNA3/RDNA4 8x 4-bit unsigned dot product (v_dot8_u32_u4) with exact SWAR fallback.
// u4_w has each 4-bit nibble in {0, 1}; u4_q has each 4-bit nibble in [0, 15].
static __device__ __forceinline__ int dh_udot8_u4(uint32_t u4_w, uint32_t u4_q, int acc) {
#if defined(GGML_USE_HIP) && (defined(__GFX11__) || defined(__GFX12__))
    return (int) __builtin_amdgcn_udot8(u4_w, u4_q, (uint32_t) acc, false);
#else
    const uint32_t mask = u4_w * 15u; // 0x0 or 0xF per nibble (zero carry across nibbles)
    const uint32_t v    = u4_q & mask;
    const uint32_t s1   = (v  & 0x0F0F0F0Fu) + ((v  >> 4) & 0x0F0F0F0Fu);
    const uint32_t s2   = (s1 & 0x00FF00FFu) + ((s1 >> 8) & 0x00FF00FFu);
    return acc + (int) ((s2 & 0xFFFFu) + (s2 >> 16));
#endif
}

// Stateless Murmur3 fmix32 Rademacher signs (0 bytes metadata VRAM).
static __device__ __forceinline__ uint32_t dh_fmix32(uint32_t h) {
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h;
}

static __device__ __forceinline__ float dh_had_sign(uint32_t seed, int idx) {
    return (dh_fmix32(seed ^ (uint32_t) idx) & 1u) ? 1.0f : -1.0f;
}

static __device__ __forceinline__ uint32_t dh_had_seed1(int K) {
    return 0x504f5053u ^ ((uint32_t) K * 0x9e3779b9u);
}

static __device__ __forceinline__ uint32_t dh_had_seed2(int K) {
    return 0x53494556u ^ ((uint32_t) K * 0x85ebca6bu);
}

static inline int dh_hadamard_block_size(int K) {
    int b = K & -K; // largest power of 2 dividing K (K is a multiple of 32, <= 8192)
    if (b > 8192) {
        b = 8192;
    }
    return b;
}

// Exact in-place 1-round or 2-round unnormalized block-FWHT in LDS (256 threads/block).
// Uses exact in-place involution P(b, i) = ((i - b) mod n_blks, i) for 2-round mixing
// in 1 * K * sizeof(float) LDS (zero auxiliary permutation/sign tables in VRAM).
// Note: output is scaled by sqrt(had_blk) (1-round) or had_blk (2-round) relative to Q*v.
static __device__ __forceinline__ void dh_fwht_inplace_lds(
        float * __restrict__ s_x,
        int K,
        int had_blk,
        bool had_two_round,
        int tid) {
    const int half_blk   = had_blk >> 1;
    const int half_mask  = half_blk - 1;
    const int half_shift = __ffs(half_blk) - 1;
    const int blk_shift  = half_shift + 1;
    const int tot_pairs  = K >> 1;

    // Round 1 block-FWHT
    for (int h = 1; h < had_blk; h <<= 1) {
        const int mask = h - 1;
        for (int gp = tid; gp < tot_pairs; gp += 256) {
            const int blk = gp >> half_shift;
            const int p   = gp & half_mask;
            const int i0  = (blk << blk_shift) + (((p & ~mask) << 1) | (p & mask));
            const int i1  = i0 | h;
            const float u = s_x[i0];
            const float v = s_x[i1];
            s_x[i0] = u + v;
            s_x[i1] = u - v;
        }
        __syncthreads();
    }

    if (had_two_round) {
        const int n_blks = K >> blk_shift;
        // Exact in-place involution P(b, i) = ((i - b) mod n_blks, i):
        // Distinct threads handle distinct i -> zero cross-thread data races.
        for (int i = tid; i < had_blk; i += 256) {
            const int i_mod = i % n_blks;
            for (int b = 0; b < n_blks; ++b) {
                int b2 = i_mod - b;
                if (b2 < 0) {
                    b2 += n_blks;
                }
                if (b < b2) {
                    const int idx0 = (b  << blk_shift) + i;
                    const int idx1 = (b2 << blk_shift) + i;
                    const float tmp = s_x[idx0];
                    s_x[idx0] = s_x[idx1];
                    s_x[idx1] = tmp;
                }
            }
        }
        __syncthreads();

        const uint32_t seed2 = dh_had_seed2(K);
        for (int j = tid; j < K; j += 256) {
            s_x[j] *= dh_had_sign(seed2, j);
        }
        __syncthreads();

        // Round 2 block-FWHT
        for (int h = 1; h < had_blk; h <<= 1) {
            const int mask = h - 1;
            for (int gp = tid; gp < tot_pairs; gp += 256) {
                const int blk = gp >> half_shift;
                const int p   = gp & half_mask;
                const int i0  = (blk << blk_shift) + (((p & ~mask) << 1) | (p & mask));
                const int i1  = i0 | h;
                const float u = s_x[i0];
                const float v = s_x[i1];
                s_x[i0] = u + v;
                s_x[i1] = u - v;
            }
            __syncthreads();
        }
    }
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

// ============================================================================
// One-time 1-bit Sign Table Builders (Unrotated & Stateless Hadamard)
// ============================================================================

// Unrotated builder (LLAMA_MTP_SHORTLIST_HADAMARD=0 or LDS-constrained fallback):
// Packs sign(w) >= 0 into linear [n_steps][V_pad] uint4, row_scale[V_pad], pop_diff_all[V_pad],
// and accumulates global empirical gain moments into d_gain[2].
// qtype: 0 = Q6_K, 1 = Q8_0, 2 = Q4_K
template <int qtype>
static __global__ __launch_bounds__(256) void k_draft_head_build_sign(
        const void * __restrict__ src,
        int V,
        int K,
        int n_waves,
        int V_pad,
        int n_steps,
        uint4      * __restrict__ table_full,
        float      * __restrict__ row_scale,
        int16_t    * __restrict__ pop_diff_all,
        double     * __restrict__ d_gain) {
    __shared__ double s_w2[256];
    __shared__ double s_ad[256];

    const int tid     = (int) threadIdx.x;
    const int slot    = (int) blockIdx.x * 256 + tid;
    const int n_words = K >> 5;

    double loc_w2 = 0.0;
    double loc_ad = 0.0;

    if (slot < V_pad) {
        const int wave  = slot >> 8;
        const int local = slot & 255;
        const int orig  = local * n_waves + wave;

        if (orig >= V) {
            const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
            for (int s = 0; s < n_steps; ++s) {
                table_full[(size_t) s * V_pad + slot] = zero4;
            }
            row_scale[slot]    = 0.0f;
            pop_diff_all[slot] = 0;
        } else {
            double abs_sum = 0.0;
            double w2_sum  = 0.0;
            int    pop_all = 0;

            for (int s = 0; s < n_steps; ++s) {
                uint32_t words[4] = { 0u, 0u, 0u, 0u };
                #pragma unroll
                for (int wi = 0; wi < 4; ++wi) {
                    const int w = s * 4 + wi;
                    if (w >= n_words) {
                        continue;
                    }
                    uint32_t word = 0u;
                    if constexpr (qtype == 0) {
                        const int nb = K / QK_K;
                        const block_q6_K & blk = (((const block_q6_K *) src) + (size_t) orig * nb)[w >> 3];
                        const int off = (w & 7) << 5;
                        #pragma unroll
                        for (int i = 0; i < 32; ++i) {
                            const float vf = dh_dequant_q6_K_elem(blk, off + i);
                            const float v  = isfinite(vf) ? vf : 0.0f;
                            abs_sum += (double) fabsf(v);
                            w2_sum  += (double) v * (double) v;
                            if (v >= 0.0f) {
                                word |= (1u << i);
                            }
                        }
                    } else if constexpr (qtype == 1) {
                        const block_q8_0 & blk = (((const block_q8_0 *) src) + (size_t) orig * n_words)[w];
                        const float d = __half2float(blk.d);
                        #pragma unroll
                        for (int i = 0; i < 32; ++i) {
                            const float vf = d * (float) blk.qs[i];
                            const float v  = isfinite(vf) ? vf : 0.0f;
                            abs_sum += (double) fabsf(v);
                            w2_sum  += (double) v * (double) v;
                            if (v >= 0.0f) {
                                word |= (1u << i);
                            }
                        }
                    } else {
                        const int nb = K / QK_K;
                        const block_q4_K & blk = (((const block_q4_K *) src) + (size_t) orig * nb)[w >> 3];
                        const int sub = w & 7;
                        const float2 dm = __half22float2(blk.dm);
                        uint8_t sc, mn;
                        dh_get_scale_min_k4(sub, blk.scales, sc, mn);
                        const float d = dm.x * (float) sc;
                        const float m = dm.y * (float) mn;
                        const uint8_t * qs = blk.qs + (sub >> 1) * 32;
                        const int shift = (sub & 1) ? 4 : 0;
                        #pragma unroll
                        for (int i = 0; i < 32; ++i) {
                            const int q = (qs[i] >> shift) & 0x0F;
                            const float vf = d * (float) q - m;
                            const float v  = isfinite(vf) ? vf : 0.0f;
                            abs_sum += (double) fabsf(v);
                            w2_sum  += (double) v * (double) v;
                            if (v >= 0.0f) {
                                word |= (1u << i);
                            }
                        }
                    }
                    words[wi] = word;
                    pop_all  += __popc(word);
                }
                table_full[(size_t) s * V_pad + slot] = make_uint4(words[0], words[1], words[2], words[3]);
            }

            const float m_abs  = (float) (abs_sum / (double) K);
            row_scale[slot]    = isfinite(m_abs) ? m_abs : 0.0f;
            pop_diff_all[slot] = (int16_t) (2 * pop_all - K);
            loc_w2 = w2_sum;
            loc_ad = (double) m_abs * abs_sum;
        }
    }

    s_w2[tid] = loc_w2;
    s_ad[tid] = loc_ad;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_w2[tid] += s_w2[tid + stride];
            s_ad[tid] += s_ad[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0 && (s_w2[0] > 0.0 || s_ad[0] > 0.0)) {
        dh_atomic_add_f64(&d_gain[0], s_w2[0]);
        dh_atomic_add_f64(&d_gain[1], s_ad[0]);
    }
}

// One-time Stateless PopSieve Hadamard-rotated builder: 1 block (256 threads) per vocab slot.
// Applies Q = H_K D1 (1-round) or Q = H_blk D2 P H_blk D1 (2-round) in-place in K*4 LDS,
// then packs into either full-K linear [n_steps][V_pad] or two-stage lead + rest uint4 tables.
template <int qtype, bool kTwoStage>
static __global__ __launch_bounds__(256) void k_draft_head_build_sign_hadamard(
        const void * __restrict__ src,
        int V,
        int K,
        int n_waves,
        int V_pad,
        int n_steps,
        int lead_steps,
        int rest_steps,
        int had_blk,
        bool had_two_round,
        uint4      * __restrict__ table_full,
        uint4      * __restrict__ table_lead,
        uint4      * __restrict__ table_rest,
        float      * __restrict__ row_scale,
        int16_t    * __restrict__ pop_diff_all,
        int16_t    * __restrict__ pop_diff_lead,
        double     * __restrict__ d_gain) {
    extern __shared__ float s_w[]; // K floats (<= 32 KiB)
    __shared__ uint32_t s_words[kMaxSteps * 4];
    __shared__ float    s_abs[8];
    __shared__ double   s_w2[8];
    __shared__ int      s_pop[8];
    __shared__ int      s_popl[8];

    const int slot = (int) blockIdx.x;
    if (slot >= V_pad) {
        return;
    }
    const int tid     = (int) threadIdx.x;
    const int lane    = tid & (kWave - 1);
    const int wave    = tid / kWave;
    const int w_idx   = slot >> 8;
    const int local   = slot & 255;
    const int orig    = local * n_waves + w_idx;
    const int n_words = K >> 5;

    if (orig >= V) {
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (!kTwoStage) {
            for (int s = tid; s < n_steps; s += 256) {
                table_full[(size_t) s * V_pad + slot] = zero4;
            }
        } else {
            for (int s = tid; s < lead_steps; s += 256) {
                table_lead[(size_t) w_idx * lead_steps * 256 + (size_t) s * 256 + local] = zero4;
            }
            for (int s = tid; s < rest_steps; s += 256) {
                table_rest[(size_t) slot * rest_steps + s] = zero4;
            }
        }
        if (tid == 0) {
            row_scale[slot]    = 0.0f;
            pop_diff_all[slot] = 0;
            if constexpr (kTwoStage) {
                pop_diff_lead[slot] = 0;
            }
        }
        return;
    }

    // 1. Cooperative dequantization of row `orig` * d1 (stateless fmix32) into LDS s_w[0..K-1].
    const uint32_t seed1 = dh_had_seed1(K);
    if constexpr (qtype == 0) {
        const int nb = K / QK_K;
        const block_q6_K * row = ((const block_q6_K *) src) + (size_t) orig * nb;
        for (int j = tid; j < K; j += 256) {
            const float v = dh_dequant_q6_K_elem(row[j >> 8], j & 255);
            s_w[j] = (isfinite(v) ? v : 0.0f) * dh_had_sign(seed1, j);
        }
    } else if constexpr (qtype == 1) {
        const block_q8_0 * row = ((const block_q8_0 *) src) + (size_t) orig * n_words;
        for (int j = tid; j < K; j += 256) {
            const block_q8_0 & blk = row[j >> 5];
            const float v = __half2float(blk.d) * (float) blk.qs[j & 31];
            s_w[j] = (isfinite(v) ? v : 0.0f) * dh_had_sign(seed1, j);
        }
    } else {
        const int nb = K / QK_K;
        const block_q4_K * row = ((const block_q4_K *) src) + (size_t) orig * nb;
        for (int j = tid; j < K; j += 256) {
            const int b   = j >> 8;
            const int sub = (j >> 5) & 7;
            const int l   = j & 31;
            const block_q4_K & blk = row[b];
            const float2 dm = __half22float2(blk.dm);
            uint8_t sc, mn;
            dh_get_scale_min_k4(sub, blk.scales, sc, mn);
            const float d = dm.x * (float) sc;
            const float m = dm.y * (float) mn;
            const uint8_t * qs = blk.qs + (sub >> 1) * 32;
            const int shift = (sub & 1) ? 4 : 0;
            const int q     = (qs[l] >> shift) & 0x0F;
            const float v   = d * (float) q - m;
            s_w[j] = (isfinite(v) ? v : 0.0f) * dh_had_sign(seed1, j);
        }
    }
    __syncthreads();

    // 2. Stateless in-place 1-round or 2-round FWHT in LDS.
    dh_fwht_inplace_lds(s_w, K, had_blk, had_two_round, tid);

    // 3. Pack sign bits into s_words[0..n_steps*4-1] (zero-padding trailing words if K % 128 != 0).
    for (int w = tid; w < n_steps * 4; w += 256) {
        s_words[w] = 0u;
    }
    __syncthreads();

    for (int w = wave; w < n_words; w += 8) {
        const float v = s_w[(w << 5) + lane];
        const uint32_t bits = dh_ballot(v >= 0.0f);
        if (lane == 0) {
            s_words[w] = bits;
        }
    }
    __syncthreads();

    // 4. Write uint4 packed sign tables.
    if constexpr (!kTwoStage) {
        for (int s = tid; s < n_steps; s += 256) {
            table_full[(size_t) s * V_pad + slot] = make_uint4(
                    s_words[s * 4 + 0], s_words[s * 4 + 1], s_words[s * 4 + 2], s_words[s * 4 + 3]);
        }
    } else {
        for (int s = tid; s < lead_steps; s += 256) {
            table_lead[(size_t) w_idx * lead_steps * 256 + (size_t) s * 256 + local] = make_uint4(
                    s_words[s * 4 + 0], s_words[s * 4 + 1], s_words[s * 4 + 2], s_words[s * 4 + 3]);
        }
        for (int s = tid; s < rest_steps; s += 256) {
            const int gs = lead_steps + s;
            table_rest[(size_t) slot * rest_steps + s] = make_uint4(
                    s_words[gs * 4 + 0], s_words[gs * 4 + 1], s_words[gs * 4 + 2], s_words[gs * 4 + 3]);
        }
    }

    // 5. Compute exact pop_all, pop_lead, mean(|w'|), and ||w'||^2 for empirical score_gain.
    const float inv_had = had_two_round ? (1.0f / (float) had_blk) : rsqrtf((float) had_blk);
    float  loc_abs = 0.0f;
    double loc_w2  = 0.0;
    for (int j = tid; j < K; j += 256) {
        const float v = s_w[j] * inv_had;
        loc_abs += fabsf(v);
        loc_w2  += (double) v * (double) v;
    }
    loc_abs = dh_wave_sum_f32(loc_abs);
    // Double wave sum via two float-lane shuffles (or simple LDS wave sum)
    // Use per-wave LDS reduction for double precision (8 waves -> exact).
    __shared__ double s_w2_t[256];
    s_w2_t[tid] = loc_w2;

    int loc_pop  = 0;
    int loc_popl = 0;
    const int lead_words = lead_steps * 4;
    for (int w = tid; w < n_words; w += 256) {
        const int pc = __popc(s_words[w]);
        loc_pop += pc;
        if constexpr (kTwoStage) {
            if (w < lead_words) {
                loc_popl += pc;
            }
        }
    }
    loc_pop = dh_wave_sum_i32(loc_pop);
    if constexpr (kTwoStage) {
        loc_popl = dh_wave_sum_i32(loc_popl);
    }

    if (lane == 0) {
        s_abs[wave] = loc_abs;
        s_pop[wave] = loc_pop;
        if constexpr (kTwoStage) {
            s_popl[wave] = loc_popl;
        }
    }
    __syncthreads();

    if (lane == 0) {
        double w2w = 0.0;
        const int base = wave * kWave;
        for (int i = 0; i < kWave; ++i) {
            w2w += s_w2_t[base + i];
        }
        s_w2[wave] = w2w;
    }
    __syncthreads();

    if (tid == 0) {
        float  tot_abs = 0.0f;
        double tot_w2  = 0.0;
        int    tot_pop = 0;
        int    tot_pl  = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot_abs += s_abs[w];
            tot_w2  += s_w2[w];
            tot_pop += s_pop[w];
            if constexpr (kTwoStage) {
                tot_pl += s_popl[w];
            }
        }
        const float m_abs  = tot_abs / (float) K;
        row_scale[slot]    = isfinite(m_abs) ? m_abs : 0.0f;
        pop_diff_all[slot] = (int16_t) (2 * tot_pop - K);
        if constexpr (kTwoStage) {
            pop_diff_lead[slot] = (int16_t) (2 * tot_pl - lead_steps * 128);
        }
        const double ad = (double) m_abs * (double) tot_abs;
        if (tot_w2 > 0.0 || ad > 0.0) {
            dh_atomic_add_f64(&d_gain[0], tot_w2);
            dh_atomic_add_f64(&d_gain[1], ad);
        }
    }
}

// ============================================================================
// Fused Prep Kernel: Stateless FWHT (optional) + Overflow-Safe RMS + 4-bit Quant
// Grid: (nb, 1, 1), Block: 256, Dynamic LDS: use_hadamard ? K*sizeof(float) : 0
// ============================================================================
static __global__ __launch_bounds__(256) void k_draft_head_prep_4b(
        const float   * __restrict__ x,
        dh_prep4b_buf * __restrict__ out,
        int K,
        int n_steps,
        int lead_steps,
        bool use_hadamard,
        int had_blk,
        bool had_two_round,
        float clip_sigma) {
    extern __shared__ float s_x[]; // K floats when use_hadamard == true
    __shared__ float sw[8];
    __shared__ int   si[8];
    __shared__ float s_scale_dn;
    __shared__ float s_scale_up;
    __shared__ float s_rms;

    const int r    = (int) blockIdx.x;
    const int tid  = (int) threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid / kWave;
    const float * xp = x + (size_t) r * K;

    // 1. Overflow/underflow-safe max_abs scan (sanitizing non-finite elements to 0.0f).
    float ma = 0.0f;
    for (int i = tid; i < K; i += 256) {
        const float v = xp[i];
        if (isfinite(v)) {
            ma = fmaxf(ma, fabsf(v));
        }
    }
    ma = dh_wave_max_f32(ma);
    if (lane == 0) {
        sw[wave] = ma;
    }
    __syncthreads();

    if (tid == 0) {
        float gma = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            gma = fmaxf(gma, sw[w]);
        }
        // Threshold 1e12 leaves >1e7 headroom for unnormalized FWHT amplification (up to K=8192).
        if (gma <= 1e-35f) {
            s_scale_dn = 0.0f;
            s_scale_up = 0.0f;
        } else if (gma > 1e12f) {
            s_scale_dn = ldexpf(1.0f, -80);
            s_scale_up = ldexpf(1.0f,  80);
        } else if (gma < 1e-12f) {
            s_scale_dn = ldexpf(1.0f,  80);
            s_scale_up = ldexpf(1.0f, -80);
        } else {
            s_scale_dn = 1.0f;
            s_scale_up = 1.0f;
        }
    }
    __syncthreads();

    const float scale_dn = s_scale_dn;
    const float scale_up = s_scale_up;
    const int   n_words  = K >> 5;

    if (scale_dn == 0.0f) {
        for (int w = tid; w < n_steps * 4; w += 256) {
            const int st = w >> 2;
            const int wi = w & 3;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                out->q[st][r][g][wi] = 0u;
            }
        }
        if (tid == 0) {
            out->sum_all[r]  = 0;
            out->sum_lead[r] = 0;
            out->q_unit[r]   = 0.0f;
            out->zero_row[r] = 1u;
        }
        return;
    }

    // 2. Optional stateless 1-round or 2-round FWHT in LDS (with exact power-of-2 scale_dn).
    if (use_hadamard) {
        const uint32_t seed1 = dh_had_seed1(K);
        for (int i = tid; i < K; i += 256) {
            const float vf = xp[i];
            s_x[i] = (isfinite(vf) ? vf * scale_dn : 0.0f) * dh_had_sign(seed1, i);
        }
        __syncthreads();
        dh_fwht_inplace_lds(s_x, K, had_blk, had_two_round, tid);
    }

    // 3. Compute RMS of scaled (and optionally FWHT-rotated) vector.
    float ss = 0.0f;
    if (use_hadamard) {
        for (int i = tid; i < K; i += 256) {
            const float v = s_x[i];
            ss = fmaf(v, v, ss);
        }
    } else {
        for (int i = tid; i < K; i += 256) {
            const float vf = xp[i];
            if (isfinite(vf)) {
                const float v = vf * scale_dn;
                ss = fmaf(v, v, ss);
            }
        }
    }
    ss = dh_wave_sum_f32(ss);
    if (lane == 0) {
        sw[wave] = ss;
    }
    __syncthreads();
    if (tid == 0) {
        float tot_ss = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot_ss += sw[w];
        }
        s_rms = (isfinite(tot_ss) && tot_ss > 0.0f) ? sqrtf(fmaxf(tot_ss / (float) K, 1e-30f)) : 0.0f;
    }
    __syncthreads();

    const float rms_s = s_rms;
    if (rms_s <= 0.0f) {
        for (int w = tid; w < n_steps * 4; w += 256) {
            const int st = w >> 2;
            const int wi = w & 3;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                out->q[st][r][g][wi] = 0u;
            }
        }
        if (tid == 0) {
            out->sum_all[r]  = 0;
            out->sum_lead[r] = 0;
            out->q_unit[r]   = 0.0f;
            out->zero_row[r] = 1u;
        }
        return;
    }

    // 4. Quantize into 4-bit unsigned k in [0, 15] (q = 2*k - 15 in {-15,-13,...,+15}),
    //    packed into 4 nibble groups [g=0..3] matching ((word >> g) & 0x11111111u) for udot8.
    const float inv = 8.0f / (clip_sigma * rms_s);
    int s_all  = 0;
    int s_lead = 0;

    for (int w = tid; w < n_steps * 4; w += 256) {
        uint32_t nib[4] = { 0u, 0u, 0u, 0u };
        if (w < n_words) {
            int ws = 0;
            const int base = w << 5;
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                float val;
                if (use_hadamard) {
                    val = s_x[base + i];
                } else {
                    const float vf = xp[base + i];
                    val = isfinite(vf) ? vf * scale_dn : 0.0f;
                }
                int k = (int) floorf(val * inv + 8.0f);
                k = k < 0 ? 0 : (k > 15 ? 15 : k);
                ws += k;
                nib[i & 3] |= ((uint32_t) k) << ((i >> 2) * 4);
            }
            s_all += ws;
            if ((w >> 2) < lead_steps) {
                s_lead += ws;
            }
        }
        const int st = w >> 2;
        const int wi = w & 3;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            out->q[st][r][g][wi] = nib[g];
        }
    }

    s_all  = dh_wave_sum_i32(s_all);
    s_lead = dh_wave_sum_i32(s_lead);
    if (lane == 0) {
        si[wave] = s_all;
    }
    __syncthreads();
    if (tid == 0) {
        int sa = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            sa += si[w];
        }
        out->sum_all[r] = sa;
    }
    __syncthreads();
    if (lane == 0) {
        si[wave] = s_lead;
    }
    __syncthreads();
    if (tid == 0) {
        int sl = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            sl += si[w];
        }
        out->sum_lead[r] = sl;
        const float inv_had = use_hadamard
                ? (had_two_round ? (1.0f / (float) had_blk) : rsqrtf((float) had_blk))
                : 1.0f;
        out->q_unit[r]   = (clip_sigma * rms_s * scale_up * inv_had) * (1.0f / 16.0f);
        out->zero_row[r] = 0u;
    }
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

// ============================================================================
// Stage 1A: Full-K Linear 4-bit udot8 x 1-bit W (8 rows/thread, zero barriers)
// Layout: table_full[n_steps][V_pad] uint4, grid = dim3((N+kR-1)/kR, ceil(V_pad/2048))
// ============================================================================
template <int kR, int kPerWave>
static __global__ __launch_bounds__(256, 2) void k_draft_head_vdot8_4b_full(
        const uint4         * __restrict__ table_full,
        const float         * __restrict__ row_scale,
        const int16_t       * __restrict__ pop_diff_all,
        const dh_prep4b_buf * __restrict__ prep,
        int n_steps,
        int V_limit,
        int n_waves,
        int V_pad,
        int N,
        int32_t             * __restrict__ ids,
        int ld_ids) {
#if defined(GGML_USE_HIP)
    const auto * pc = (const __attribute__((address_space(4))) dh_prep4b_buf *) prep;
#else
    const dh_prep4b_buf * pc = prep;
#endif
    const int r0          = (int) blockIdx.x * kR;
    const int blk         = (int) blockIdx.y;
    const int tid         = (int) threadIdx.x;
    const int lane        = tid & (kWave - 1);
    const int wave        = tid / kWave;
    const int wave_global = blk * 8 + wave;
    if (wave_global >= n_waves) {
        return;
    }
    const int wbase = wave_global * kRowsPerWave + lane;

    int acc[8][kR] = {};
    #pragma unroll 1
    for (int s = 0; s < n_steps; ++s) {
        const uint4 * wp = table_full + (size_t) s * V_pad + wbase;
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const uint4 cj = wp[u * kWave];
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const uint32_t o0 = (cj.x >> g) & 0x11111111u;
                const uint32_t o1 = (cj.y >> g) & 0x11111111u;
                const uint32_t o2 = (cj.z >> g) & 0x11111111u;
                const uint32_t o3 = (cj.w >> g) & 0x11111111u;
                #pragma unroll
                for (int t = 0; t < kR; ++t) {
                    acc[u][t] = dh_udot8_u4(o0, pc->q[s][r0 + t][g][0], acc[u][t]);
                    acc[u][t] = dh_udot8_u4(o1, pc->q[s][r0 + t][g][1], acc[u][t]);
                    acc[u][t] = dh_udot8_u4(o2, pc->q[s][r0 + t][g][2], acc[u][t]);
                    acc[u][t] = dh_udot8_u4(o3, pc->q[s][r0 + t][g][3], acc[u][t]);
                }
            }
        }
    }

    float sc[8];
    int   rb[8];
    int   orig[8];
    #pragma unroll
    for (int u = 0; u < 8; ++u) {
        const int local = u * kWave + lane;
        const int slot  = wbase + u * kWave;
        orig[u] = local * n_waves + wave_global;
        const bool valid = orig[u] < V_limit;
        sc[u] = valid ? row_scale[slot] : 0.0f;
        rb[u] = valid ? 15 * (int) pop_diff_all[slot] : 0;
    }

    #pragma unroll
    for (int t = 0; t < kR; ++t) {
        const int r = r0 + t;
        if (r >= N) {
            break;
        }
        const bool zero_r = (pc->zero_row[r] != 0u);
        const int  sq2    = 2 * pc->sum_all[r];
        float vals[8];
        int   cur_id[8];
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            if (orig[u] < V_limit) {
                const float v = zero_r ? 0.0f : sc[u] * (float) (4 * acc[u][t] - sq2 - rb[u]);
                vals[u]   = isnan(v) ? -INFINITY : v;
                cur_id[u] = orig[u];
            } else {
                vals[u]   = -INFINITY;
                cur_id[u] = 0x7fffffff;
            }
        }

        #pragma unroll
        for (int rd = 0; rd < kPerWave; ++rd) {
            float bv = vals[0];
            int   bi = cur_id[0];
            #pragma unroll
            for (int u = 1; u < 8; ++u) {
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
                ids[(size_t) r * ld_ids + wave_global * kPerWave + rd] = (bi < V_limit) ? bi : -1;
            }
            if constexpr (kPerWave > 1) {
                #pragma unroll
                for (int u = 0; u < 8; ++u) {
                    if (cur_id[u] == bi) {
                        vals[u]   = -INFINITY;
                        cur_id[u] = 0x7fffffff;
                    }
                }
            }
        }
    }
}

// Block-level Top-kPerChunk over 256 rows (8 waves x 32 lanes, zero WAR LDS races).
template <int kPerChunk>
static __device__ __forceinline__ void dh_block_topk_256(
        float     val,
        int       id,
        int       V_limit,
        int       lane,
        int       wave,
        int       tid,
        int32_t * __restrict__ out_slot,
        float   * __restrict__ s_wv,
        int     * __restrict__ s_wi,
        int     * __restrict__ s_win) {
    #pragma unroll
    for (int rd = 0; rd < kPerChunk; ++rd) {
        float bv = val;
        int   bi = id;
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
            s_wv[wave] = bv;
            s_wi[wave] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float gv = s_wv[0];
            int   gi = s_wi[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                const float wv = s_wv[w];
                const int   wi = s_wi[w];
                if (wv > gv || (wv == gv && wi < gi)) {
                    gv = wv;
                    gi = wi;
                }
            }
            out_slot[rd] = (gi < V_limit) ? gi : -1;
            *s_win = gi;
        }
        __syncthreads();
        if constexpr (kPerChunk > 1) {
            if (id == *s_win) {
                val = -INFINITY;
                id  = 0x7fffffff;
            }
        }
    }
}

// ============================================================================
// Stage 1B: Two-Stage MALL-Resident 4-bit udot8 x 1-bit W (1 row/thread, 0 spills)
// Layout: table_lead[n_waves][lead_steps][256] + table_rest[V_pad][rest_steps]
// Grid:   dim3((N+kR-1)/kR, n_waves), Block: 256 (1 block = 256 rows = 1 wave chunk)
// ============================================================================
template <int kR, int kPerChunk>
static __global__ __launch_bounds__(256, 2) void k_draft_head_twostage_vdot8_4b(
        const uint4         * __restrict__ table_lead,
        const uint4         * __restrict__ table_rest,
        const float         * __restrict__ row_scale,
        const int16_t       * __restrict__ pop_diff_lead,
        const int16_t       * __restrict__ pop_diff_all,
        const dh_prep4b_buf * __restrict__ prep,
        int lead_steps,
        int rest_steps,
        float keep_z,
        int V_limit,
        int n_waves,
        int N,
        int32_t             * __restrict__ ids,
        int ld_ids) {
#if defined(GGML_USE_HIP)
    const auto * pc = (const __attribute__((address_space(4))) dh_prep4b_buf *) prep;
#else
    const dh_prep4b_buf * pc = prep;
#endif
    const int r0   = (int) blockIdx.x * kR;
    const int blk  = (int) blockIdx.y; // wave chunk in [0, n_waves)
    const int tid  = (int) threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid / kWave;
    const int slot = blk * kRowsPerWave + tid;
    const int orig = tid * n_waves + blk;
    const bool valid = (orig < V_limit);

    int acc[kR] = {};
    const uint4 * lp = table_lead + (size_t) blk * lead_steps * kRowsPerWave + tid;

    auto accum_u4 = [&](const uint4 & cj, int step_idx) {
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t o0 = (cj.x >> g) & 0x11111111u;
            const uint32_t o1 = (cj.y >> g) & 0x11111111u;
            const uint32_t o2 = (cj.z >> g) & 0x11111111u;
            const uint32_t o3 = (cj.w >> g) & 0x11111111u;
            #pragma unroll
            for (int t = 0; t < kR; ++t) {
                acc[t] = dh_udot8_u4(o0, pc->q[step_idx][r0 + t][g][0], acc[t]);
                acc[t] = dh_udot8_u4(o1, pc->q[step_idx][r0 + t][g][1], acc[t]);
                acc[t] = dh_udot8_u4(o2, pc->q[step_idx][r0 + t][g][2], acc[t]);
                acc[t] = dh_udot8_u4(o3, pc->q[step_idx][r0 + t][g][3], acc[t]);
            }
        }
    };

    // Pass 1: MALL-resident contiguous lead scan (single-step loop avoids SGPR spills on gfx1201).
    #pragma unroll 1
    for (int s = 0; s < lead_steps; ++s) {
        accum_u4(lp[(size_t) s * kRowsPerWave], s);
    }

    const float sc = valid ? row_scale[slot] : 0.0f;
    const int   bl = valid ? 15 * (int) pop_diff_lead[slot] : 0;
    const float lead_scale = (float) (lead_steps + rest_steps) / (float) lead_steps;

    __shared__ float sw_s[8];
    __shared__ float sw_s2[8];
    __shared__ int   sw_nv[8];
    __shared__ float s_inv_nv;
    __shared__ float s_thr;
    __shared__ float s_wv[8];
    __shared__ int   s_wi[8];
    __shared__ int   s_win;

    const int wave_nv = __popc(dh_ballot(valid));
    if (lane == 0) {
        sw_nv[wave] = wave_nv;
    }
    __syncthreads();
    if (tid == 0) {
        int tot_nv = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot_nv += sw_nv[w];
        }
        s_inv_nv = 1.0f / fmaxf((float) tot_nv, 1.0f);
    }
    __syncthreads();
    const float inv_nv = s_inv_nv;

    // Gate: mark rows exceeding block mean + keep_z * std for exact full-K Stage-1 refinement.
    uint32_t keep_mask = 0u;
    #pragma unroll
    for (int t = 0; t < kR; ++t) {
        const int  r      = r0 + t;
        const bool active = (r < N);
        const bool zero_r = active ? (pc->zero_row[r] != 0u) : true;
        const int  sq2    = active ? 2 * pc->sum_lead[r] : 0;
        const float vt    = (valid && active && !zero_r)
                ? sc * lead_scale * (float) (4 * acc[t] - sq2 - bl) : 0.0f;
        const float fv    = isfinite(vt) ? vt : 0.0f;
        const float ws    = dh_wave_sum_f32(fv);
        const float ws2   = dh_wave_sum_f32(fv * fv);
        if (lane == 0) {
            sw_s[wave]  = ws;
            sw_s2[wave] = ws2;
        }
        __syncthreads();
        if (tid == 0) {
            float s1 = 0.0f;
            float s2 = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                s1 += sw_s[w];
                s2 += sw_s2[w];
            }
            const float mean = s1 * inv_nv;
            const float var  = fmaxf(s2 * inv_nv - mean * mean, 0.0f);
            s_thr = mean + keep_z * sqrtf(var);
        }
        __syncthreads();
        if (valid && active && !zero_r && fv >= s_thr) {
            keep_mask |= (1u << t);
        }
    }

    // Pass 2: Sparse row-major remainder scan ONLY for surviving rows.
    if (dh_ballot(keep_mask != 0u) != 0u) {
        if (keep_mask != 0u) {
            const uint4 * rp = table_rest + (size_t) slot * rest_steps;
            auto accum_rest_u4 = [&](const uint4 & cj, int gs) {
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const uint32_t o0 = (cj.x >> g) & 0x11111111u;
                    const uint32_t o1 = (cj.y >> g) & 0x11111111u;
                    const uint32_t o2 = (cj.z >> g) & 0x11111111u;
                    const uint32_t o3 = (cj.w >> g) & 0x11111111u;
                    #pragma unroll
                    for (int t = 0; t < kR; ++t) {
                        if (((keep_mask >> t) & 1u) == 0u) {
                            continue;
                        }
                        int a = acc[t];
                        a = dh_udot8_u4(o0, pc->q[gs][r0 + t][g][0], a);
                        a = dh_udot8_u4(o1, pc->q[gs][r0 + t][g][1], a);
                        a = dh_udot8_u4(o2, pc->q[gs][r0 + t][g][2], a);
                        a = dh_udot8_u4(o3, pc->q[gs][r0 + t][g][3], a);
                        acc[t] = a;
                    }
                }
            };
            #pragma unroll 1
            for (int s = 0; s < rest_steps; ++s) {
                accum_rest_u4(rp[s], lead_steps + s);
            }
        }
    }

    const int ba = (valid && keep_mask != 0u) ? 15 * (int) pop_diff_all[slot] : 0;

    #pragma unroll
    for (int t = 0; t < kR; ++t) {
        const int r = r0 + t;
        if (r >= N) {
            break;
        }
        const bool zero_r = (pc->zero_row[r] != 0u);
        float val = -INFINITY;
        if (valid) {
            if (zero_r) {
                val = 0.0f;
            } else if ((keep_mask >> t) & 1u) {
                val = sc * (float) (4 * acc[t] - 2 * pc->sum_all[r] - ba);
            } else {
                val = sc * lead_scale * (float) (4 * acc[t] - 2 * pc->sum_lead[r] - bl);
            }
            if (isnan(val)) {
                val = -INFINITY;
            }
        }
        const int id = valid ? orig : 0x7fffffff;
        dh_block_topk_256<kPerChunk>(val, id, V_limit, lane, wave, tid,
                                     ids + (size_t) r * ld_ids + blk * kPerChunk,
                                     s_wv, s_wi, &s_win);
    }
}

template <int kPerWave>
static void dh_dispatch_stage1(
        cudaStream_t                       stream,
        const ggml_cuda_draft_head_cache & c,
        int                                V_limit,
        int                                nb,
        int32_t                          * ids,
        int                                ld_ids) {
    if (c.use_two_stage) {
        const float lead_frac = (float) c.lead_steps / (float) c.n_steps;
        const float keep_z    = (lead_frac >= 0.45f) ? 0.85f : 0.55f;
        const unsigned gy     = (unsigned) c.n_waves;
        if (nb == 1) {
            k_draft_head_twostage_vdot8_4b<1, kPerWave><<<dim3(1u, gy), 256, 0, stream>>>(
                    c.table_lead, c.table_rest, c.row_scale, c.pop_diff_lead, c.pop_diff_all,
                    c.prep4b, c.lead_steps, c.rest_steps, keep_z, V_limit, c.n_waves, nb, ids, ld_ids);
        } else if (nb == 2) {
            k_draft_head_twostage_vdot8_4b<2, kPerWave><<<dim3(1u, gy), 256, 0, stream>>>(
                    c.table_lead, c.table_rest, c.row_scale, c.pop_diff_lead, c.pop_diff_all,
                    c.prep4b, c.lead_steps, c.rest_steps, keep_z, V_limit, c.n_waves, nb, ids, ld_ids);
        } else if (nb == 3) {
            k_draft_head_twostage_vdot8_4b<3, kPerWave><<<dim3(1u, gy), 256, 0, stream>>>(
                    c.table_lead, c.table_rest, c.row_scale, c.pop_diff_lead, c.pop_diff_all,
                    c.prep4b, c.lead_steps, c.rest_steps, keep_z, V_limit, c.n_waves, nb, ids, ld_ids);
        } else {
            const unsigned gx = (unsigned) ((nb + 3) / 4);
            k_draft_head_twostage_vdot8_4b<4, kPerWave><<<dim3(gx, gy), 256, 0, stream>>>(
                    c.table_lead, c.table_rest, c.row_scale, c.pop_diff_lead, c.pop_diff_all,
                    c.prep4b, c.lead_steps, c.rest_steps, keep_z, V_limit, c.n_waves, nb, ids, ld_ids);
        }
    } else {
        const unsigned gy = (unsigned) ((c.v_pad + 2047) / 2048);
        if (nb == 1) {
            k_draft_head_vdot8_4b_full<1, kPerWave><<<dim3(1u, gy), 256, 0, stream>>>(
                    c.table_full, c.row_scale, c.pop_diff_all, c.prep4b,
                    c.n_steps, V_limit, c.n_waves, c.v_pad, nb, ids, ld_ids);
        } else if (nb == 2) {
            k_draft_head_vdot8_4b_full<2, kPerWave><<<dim3(1u, gy), 256, 0, stream>>>(
                    c.table_full, c.row_scale, c.pop_diff_all, c.prep4b,
                    c.n_steps, V_limit, c.n_waves, c.v_pad, nb, ids, ld_ids);
        } else if (nb == 3) {
            k_draft_head_vdot8_4b_full<3, kPerWave><<<dim3(1u, gy), 256, 0, stream>>>(
                    c.table_full, c.row_scale, c.pop_diff_all, c.prep4b,
                    c.n_steps, V_limit, c.n_waves, c.v_pad, nb, ids, ld_ids);
        } else if (nb == 4) {
            k_draft_head_vdot8_4b_full<4, kPerWave><<<dim3(1u, gy), 256, 0, stream>>>(
                    c.table_full, c.row_scale, c.pop_diff_all, c.prep4b,
                    c.n_steps, V_limit, c.n_waves, c.v_pad, nb, ids, ld_ids);
        } else {
            const unsigned gx = (unsigned) ((nb + 7) / 8);
            k_draft_head_vdot8_4b_full<8, kPerWave><<<dim3(gx, gy), 256, 0, stream>>>(
                    c.table_full, c.row_scale, c.pop_diff_all, c.prep4b,
                    c.n_steps, V_limit, c.n_waves, c.v_pad, nb, ids, ld_ids);
        }
    }
}

// ============================================================================
// Stage 2: Exact Gathered GEMV (Q4_K / Q6_K / Q8_0)
// ============================================================================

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

// ============================================================================
// Stage 3: Compact In-Register Top-K
// ============================================================================
template <bool kPacked = false>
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

    scores += (size_t) q * M;
    ids    += (size_t) q * M;
    if constexpr (kPacked) {
        out_vals += (size_t) q * (2 * k_top);
    } else {
        out_ids += (size_t) q * k_top;
        if (out_vals) {
            out_vals += (size_t) q * k_top;
        }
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
                const int32_t tok = (gi < 0x7fffffff) ? gi : 0;
                if constexpr (kPacked) {
                    out_vals[r]         = gv;
                    out_vals[k_top + r] = __int_as_float(tok);
                } else {
                    out_ids[r] = tok;
                    if (out_vals) {
                        out_vals[r] = gv;
                    }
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
                const int32_t tok = (gi < 0x7fffffff) ? gi : 0;
                if constexpr (kPacked) {
                    out_vals[r]         = gv;
                    out_vals[k_top + r] = __int_as_float(tok);
                } else {
                    out_ids[r] = tok;
                    if (out_vals) {
                        out_vals[r] = gv;
                    }
                }
            }
            __syncthreads();
        }
    }
}

// ============================================================================
// Joint Bitwise Shortlist for DSpark (4b-Had output.weight + 2b markov_w2)
// ============================================================================

// One-time build: packs markov_w2 (BF16/F16/Q8_0, [R, V_m2]) into 2-bit {-3,-1,+1,+3}
// sign + hi-mag bits + hi_cnt + unbiased scale + pre-permuted bias aligned to V_pad,
// plus accumulates global empirical gain moments into d_gain[2].
template <int kMode> // 0=BF16, 1=F16, 2=Q8_0
static __global__ __launch_bounds__(256) void k_dspark_markov_build(
        const void  * __restrict__ w_raw,
        const float * __restrict__ bias,
        int V,
        int R,
        int n_waves,
        int V_pad,
        uint32_t    * __restrict__ table,
        double      * __restrict__ d_gain) {
    __shared__ double s_w2[256];
    __shared__ double s_ad[256];

    const int tid     = (int) threadIdx.x;
    const int slot    = (int) blockIdx.x * 256 + tid;
    const int n_words = R >> 5;

    double loc_w2 = 0.0;
    double loc_ad = 0.0;

    if (slot < V_pad) {
        const int wave  = slot >> 8;
        const int local = slot & 255;
        const int orig  = local * n_waves + wave;

        if (orig >= V) {
            for (int w = 0; w < 2 * n_words + 3; ++w) {
                table[(size_t) w * V_pad + slot] = 0u;
            }
        } else {
            auto read_elem = [&](int c) -> float {
                if constexpr (kMode == 0) {
                    const uint16_t u = reinterpret_cast<const uint16_t *>(w_raw)[(size_t) orig * R + c];
                    return __uint_as_float((uint32_t) u << 16);
                } else if constexpr (kMode == 1) {
                    const half h = reinterpret_cast<const half *>(w_raw)[(size_t) orig * R + c];
                    return __half2float(h);
                } else {
                    const int nb = R / QK8_0;
                    const block_q8_0 & blk = reinterpret_cast<const block_q8_0 *>(w_raw)[(size_t) orig * nb + (c >> 5)];
                    return __half2float(blk.d) * (float) blk.qs[c & 31];
                }
            };

            double abs_sum = 0.0;
            double w2_sum  = 0.0;
            for (int c = 0; c < R; ++c) {
                const float v = read_elem(c);
                if (isfinite(v)) {
                    abs_sum += (double) fabsf(v);
                    w2_sum  += (double) v * (double) v;
                }
            }
            const float thresh = 1.23f * (float) (abs_sum / (double) R);

            int    hi_cnt     = 0;
            double hi_abs_sum = 0.0;
            for (int w = 0; w < n_words; ++w) {
                uint32_t sgn_w = 0u;
                uint32_t hi_w  = 0u;
                const int c_base = w << 5;
                #pragma unroll
                for (int i = 0; i < 32; ++i) {
                    const float vf = read_elem(c_base + i);
                    const float v  = isfinite(vf) ? vf : 0.0f;
                    const float av = fabsf(v);
                    if (v >= 0.0f) {
                        sgn_w |= (1u << i);
                    }
                    if (av > thresh) {
                        hi_w |= (1u << i);
                        hi_abs_sum += (double) av;
                    }
                }
                hi_cnt += __popc(hi_w);
                table[(size_t) w * V_pad + slot]            = sgn_w;
                table[(size_t) (n_words + w) * V_pad + slot] = hi_w;
            }

            const float sc = (float) (abs_sum / (double) (R + 2 * hi_cnt));
            const float bv = (bias != nullptr) ? bias[orig] : 0.0f;
            table[(size_t) (2 * n_words + 0) * V_pad + slot] = (uint32_t) hi_cnt;
            reinterpret_cast<float *>(table + (size_t) (2 * n_words + 1) * V_pad)[slot] = isfinite(sc) ? sc : 0.0f;
            reinterpret_cast<float *>(table + (size_t) (2 * n_words + 2) * V_pad)[slot] = isfinite(bv) ? bv : 0.0f;
            loc_w2 = w2_sum;
            loc_ad = (double) sc * (abs_sum + 2.0 * hi_abs_sum);
        }
    }

    s_w2[tid] = loc_w2;
    s_ad[tid] = loc_ad;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_w2[tid] += s_w2[tid + stride];
            s_ad[tid] += s_ad[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0 && (s_w2[0] > 0.0 || s_ad[0] > 0.0)) {
        dh_atomic_add_f64(&d_gain[0], s_w2[0]);
        dh_atomic_add_f64(&d_gain[1], s_ad[0]);
    }
}

// Calibrated FP16 approximate base logits [V_pad, N] in wave-interleaved coalesced slot order.
// Variant A: full-K linear [n_steps][V_pad] uint4, 1 row/thread (12-28 VGPRs, full occupancy).
template <int kR>
static __global__ __launch_bounds__(256, 2) void k_dspark_base_scores_vdot8_full(
        const uint4         * __restrict__ table_full,
        const float         * __restrict__ row_scale,
        const int16_t       * __restrict__ pop_diff_all,
        const dh_prep4b_buf * __restrict__ prep,
        int n_steps,
        int V_pad,
        int N,
        float score_gain,
        half                * __restrict__ out_f16) {
#if defined(GGML_USE_HIP)
    const auto * pc = (const __attribute__((address_space(4))) dh_prep4b_buf *) prep;
#else
    const dh_prep4b_buf * pc = prep;
#endif
    const int r0   = (int) blockIdx.x * kR;
    const int blk  = (int) blockIdx.y;
    const int tid  = (int) threadIdx.x;
    const int slot = blk * kRowsPerWave + tid;

    int acc[kR] = {};
    #pragma unroll 1
    for (int s = 0; s < n_steps; ++s) {
        const uint4 cj = table_full[(size_t) s * V_pad + slot];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t o0 = (cj.x >> g) & 0x11111111u;
            const uint32_t o1 = (cj.y >> g) & 0x11111111u;
            const uint32_t o2 = (cj.z >> g) & 0x11111111u;
            const uint32_t o3 = (cj.w >> g) & 0x11111111u;
            #pragma unroll
            for (int t = 0; t < kR; ++t) {
                acc[t] = dh_udot8_u4(o0, pc->q[s][r0 + t][g][0], acc[t]);
                acc[t] = dh_udot8_u4(o1, pc->q[s][r0 + t][g][1], acc[t]);
                acc[t] = dh_udot8_u4(o2, pc->q[s][r0 + t][g][2], acc[t]);
                acc[t] = dh_udot8_u4(o3, pc->q[s][r0 + t][g][3], acc[t]);
            }
        }
    }

    const float sc = row_scale[slot];
    const int   rb = 15 * (int) pop_diff_all[slot];

    #pragma unroll
    for (int t = 0; t < kR; ++t) {
        const int r = r0 + t;
        if (r >= N) {
            break;
        }
        const bool  zero_r = (pc->zero_row[r] != 0u);
        const float qu     = pc->q_unit[r] * score_gain;
        float v = zero_r ? 0.0f : sc * qu * (float) (4 * acc[t] - 2 * pc->sum_all[r] - rb);
        v = isnan(v) ? 0.0f : fminf(fmaxf(v, -65504.0f), 65504.0f);
        out_f16[(size_t) r * V_pad + slot] = __float2half_rn(v);
    }
}

// Variant B: split two-stage table (table_lead + table_rest), 1 row/thread -> bit-identical FP16.
template <int kR>
static __global__ __launch_bounds__(256, 2) void k_dspark_base_scores_vdot8_split(
        const uint4         * __restrict__ table_lead,
        const uint4         * __restrict__ table_rest,
        const float         * __restrict__ row_scale,
        const int16_t       * __restrict__ pop_diff_all,
        const dh_prep4b_buf * __restrict__ prep,
        int lead_steps,
        int rest_steps,
        int V_pad,
        int N,
        float score_gain,
        half                * __restrict__ out_f16) {
#if defined(GGML_USE_HIP)
    const auto * pc = (const __attribute__((address_space(4))) dh_prep4b_buf *) prep;
#else
    const dh_prep4b_buf * pc = prep;
#endif
    const int r0   = (int) blockIdx.x * kR;
    const int blk  = (int) blockIdx.y;
    const int tid  = (int) threadIdx.x;
    const int slot = blk * kRowsPerWave + tid;

    int acc[kR] = {};
    auto accum_u4 = [&](const uint4 & cj, int step_idx) {
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t o0 = (cj.x >> g) & 0x11111111u;
            const uint32_t o1 = (cj.y >> g) & 0x11111111u;
            const uint32_t o2 = (cj.z >> g) & 0x11111111u;
            const uint32_t o3 = (cj.w >> g) & 0x11111111u;
            #pragma unroll
            for (int t = 0; t < kR; ++t) {
                acc[t] = dh_udot8_u4(o0, pc->q[step_idx][r0 + t][g][0], acc[t]);
                acc[t] = dh_udot8_u4(o1, pc->q[step_idx][r0 + t][g][1], acc[t]);
                acc[t] = dh_udot8_u4(o2, pc->q[step_idx][r0 + t][g][2], acc[t]);
                acc[t] = dh_udot8_u4(o3, pc->q[step_idx][r0 + t][g][3], acc[t]);
            }
        }
    };

    const uint4 * lp = table_lead + (size_t) blk * lead_steps * kRowsPerWave + tid;
    #pragma unroll 1
    for (int s = 0; s < lead_steps; ++s) {
        accum_u4(lp[(size_t) s * kRowsPerWave], s);
    }
    const uint4 * rp = table_rest + (size_t) slot * rest_steps;
    #pragma unroll 1
    for (int s = 0; s < rest_steps; ++s) {
        accum_u4(rp[s], lead_steps + s);
    }

    const float sc = row_scale[slot];
    const int   rb = 15 * (int) pop_diff_all[slot];

    #pragma unroll
    for (int t = 0; t < kR; ++t) {
        const int r = r0 + t;
        if (r >= N) {
            break;
        }
        const bool  zero_r = (pc->zero_row[r] != 0u);
        const float qu     = pc->q_unit[r] * score_gain;
        float v = zero_r ? 0.0f : sc * qu * (float) (4 * acc[t] - 2 * pc->sum_all[r] - rb);
        v = isnan(v) ? 0.0f : fminf(fmaxf(v, -65504.0f), 65504.0f);
        out_f16[(size_t) r * V_pad + slot] = __float2half_rn(v);
    }
}

static void dh_dispatch_dspark_base_scores(
        cudaStream_t                       stream,
        const ggml_cuda_draft_head_cache & c,
        int                                N,
        half                             * out_f16) {
    if (c.use_two_stage) {
        const unsigned gy = (unsigned) c.n_waves;
        if (N == 1) {
            k_dspark_base_scores_vdot8_split<1><<<dim3(1u, gy), 256, 0, stream>>>(
                    c.table_lead, c.table_rest, c.row_scale, c.pop_diff_all, c.prep4b,
                    c.lead_steps, c.rest_steps, c.v_pad, N, c.score_gain, out_f16);
        } else if (N == 2) {
            k_dspark_base_scores_vdot8_split<2><<<dim3(1u, gy), 256, 0, stream>>>(
                    c.table_lead, c.table_rest, c.row_scale, c.pop_diff_all, c.prep4b,
                    c.lead_steps, c.rest_steps, c.v_pad, N, c.score_gain, out_f16);
        } else if (N <= 4) {
            k_dspark_base_scores_vdot8_split<4><<<dim3(1u, gy), 256, 0, stream>>>(
                    c.table_lead, c.table_rest, c.row_scale, c.pop_diff_all, c.prep4b,
                    c.lead_steps, c.rest_steps, c.v_pad, N, c.score_gain, out_f16);
        } else {
            const unsigned gx = (unsigned) ((N + 7) / 8);
            k_dspark_base_scores_vdot8_split<8><<<dim3(gx, gy), 256, 0, stream>>>(
                    c.table_lead, c.table_rest, c.row_scale, c.pop_diff_all, c.prep4b,
                    c.lead_steps, c.rest_steps, c.v_pad, N, c.score_gain, out_f16);
        }
    } else {
        const unsigned gy = (unsigned) c.n_waves;
        if (N == 1) {
            k_dspark_base_scores_vdot8_full<1><<<dim3(1u, gy), 256, 0, stream>>>(
                    c.table_full, c.row_scale, c.pop_diff_all, c.prep4b,
                    c.n_steps, c.v_pad, N, c.score_gain, out_f16);
        } else if (N == 2) {
            k_dspark_base_scores_vdot8_full<2><<<dim3(1u, gy), 256, 0, stream>>>(
                    c.table_full, c.row_scale, c.pop_diff_all, c.prep4b,
                    c.n_steps, c.v_pad, N, c.score_gain, out_f16);
        } else if (N <= 4) {
            k_dspark_base_scores_vdot8_full<4><<<dim3(1u, gy), 256, 0, stream>>>(
                    c.table_full, c.row_scale, c.pop_diff_all, c.prep4b,
                    c.n_steps, c.v_pad, N, c.score_gain, out_f16);
        } else {
            const unsigned gx = (unsigned) ((N + 7) / 8);
            k_dspark_base_scores_vdot8_full<8><<<dim3(gx, gy), 256, 0, stream>>>(
                    c.table_full, c.row_scale, c.pop_diff_all, c.prep4b,
                    c.n_steps, c.v_pad, N, c.score_gain, out_f16);
        }
    }
}

// Joint DSpark Stage 1: 3-bit Markov hidden x 2-bit markov_w2 (gain-calibrated) +
// gain-calibrated FP16 approx_base + bias -> wave-local top-K.
template <int kR, int kPerWave, int kFixedWords>
static __global__ __launch_bounds__(256, 2) void k_dspark_joint_shortlist(
        const uint32_t * __restrict__ table,
        int V_limit,
        int R,
        int n_waves,
        int V_pad,
        const float    * __restrict__ m,
        const half     * __restrict__ approx_base,
        int rows,
        float markov_gain,
        int32_t        * __restrict__ ids,
        int ld_ids) {
    constexpr int kThreads     = 256;
    constexpr int kBits        = 3;
    constexpr int kWavesPerBlk = kThreads / kWave;       // 8
    constexpr int kRowsPerThr  = kRowsPerWave / kWave;   // 8
    constexpr int kRowsPerBlk  = kWavesPerBlk * kRowsPerWave;
    constexpr int kLdsWords    = (kFixedWords > 0 && kFixedWords <= kMaxMarkovWords) ? kFixedWords : kMaxMarkovWords;

    __shared__ uint32_t s_nxb[kLdsWords * kR * kBits];
    __shared__ float    s_reduce[kWavesPerBlk * kR];

    const int tid     = threadIdx.x;
    const int lane    = tid & (kWave - 1);
    const int wave    = tid / kWave;
    const int n_words = (kFixedWords > 0) ? kFixedWords : (R >> 5);

    float scale_dn[kR];
    float scale_up[kR];
    float inv_clip[kR];
    float q_unit[kR];
    #pragma unroll
    for (int r = 0; r < kR; ++r) {
        const float * mp = m + (size_t) (r < rows ? r : 0) * R;
        float ma = 0.0f;
        for (int c = tid; c < R; c += kThreads) {
            const float v = mp[c];
            if (isfinite(v)) {
                ma = fmaxf(ma, fabsf(v));
            }
        }
        ma = dh_wave_max_f32(ma);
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
            scale_up[r] = 0.0f;
        } else if (ma > 1e16f) {
            scale_dn[r] = ldexpf(1.0f, -80);
            scale_up[r] = ldexpf(1.0f,  80);
        } else if (ma < 1e-16f) {
            scale_dn[r] = ldexpf(1.0f,  80);
            scale_up[r] = ldexpf(1.0f, -80);
        } else {
            scale_dn[r] = 1.0f;
            scale_up[r] = 1.0f;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < kR; ++r) {
        const float * mp = m + (size_t) (r < rows ? r : 0) * R;
        const float sd = scale_dn[r];
        float ss = 0.0f;
        if (sd > 0.0f) {
            for (int c = tid; c < R; c += kThreads) {
                const float v = mp[c];
                if (isfinite(v)) {
                    const float vs = v * sd;
                    ss = fmaf(vs, vs, ss);
                }
            }
        }
        ss = dh_wave_sum_f32(ss);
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
            inv_clip[r] = 0.0f;
            q_unit[r]   = 0.0f;
        } else {
            const float rms_s = sqrtf(fmaxf(ss / (float) R, 1e-30f));
            inv_clip[r] = 4.0f / (3.0f * rms_s);
            q_unit[r]   = ((3.0f * rms_s * scale_up[r]) * (1.0f / 8.0f)) * markov_gain;
        }
    }
    __syncthreads();

    const int total_wq = n_words * kR;
    for (int t = tid; t < total_wq; t += kThreads) {
        const int wi = t / kR;
        const int r  = t % kR;
        const float * mp = m + (size_t) (r < rows ? r : 0) * R + (wi << 5);
        const float sd  = scale_dn[r];
        const float inv = inv_clip[r];
        uint32_t p0 = 0u, p1 = 0u, p2 = 0u;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float vf = mp[i];
            const float vn = isfinite(vf) ? (vf * sd) * inv : 0.0f;
            int k = (int) floorf(vn + 4.0f);
            k = (k < 0) ? 0 : ((k > 7) ? 7 : k);
            const uint32_t bit = 1u << i;
            if (k & 1) p0 |= bit;
            if (k & 2) p1 |= bit;
            if (k & 4) p2 |= bit;
        }
        const int base = (wi * kR + r) * kBits;
        s_nxb[base + 0] = ~p0;
        s_nxb[base + 1] = ~p1;
        s_nxb[base + 2] = ~p2;
    }
    __syncthreads();

    const uint32_t * hi_cnt_ptr = table + (size_t) (2 * n_words + 0) * V_pad;
    const float    * scale_ptr  = reinterpret_cast<const float *>(table + (size_t) (2 * n_words + 1) * V_pad);
    const float    * bias_ptr   = reinterpret_cast<const float *>(table + (size_t) (2 * n_words + 2) * V_pad);
    const int num_chunks        = (V_pad + kRowsPerBlk - 1) / kRowsPerBlk;

    for (int chunk = blockIdx.x; chunk < num_chunks; chunk += gridDim.x) {
        const int wave_global = chunk * kWavesPerBlk + wave;
        if (wave_global >= n_waves) {
            continue;
        }
        const int wbase = wave_global * kRowsPerWave + lane;

        int acc[kRowsPerThr][kR];
        #pragma unroll
        for (int u = 0; u < kRowsPerThr; ++u) {
            #pragma unroll
            for (int r = 0; r < kR; ++r) {
                acc[u][r] = 0;
            }
        }

        #pragma unroll 1
        for (int wi = 0; wi < n_words; ++wi) {
            const uint32_t * sp = table + (size_t) wi * V_pad + wbase;
            const uint32_t * hp = table + (size_t) (n_words + wi) * V_pad + wbase;
            uint32_t sreg[kRowsPerThr];
            uint32_t hreg[kRowsPerThr];
            #pragma unroll
            for (int u = 0; u < kRowsPerThr; ++u) {
                sreg[u] = sp[u * kWave];
                hreg[u] = hp[u * kWave];
            }
            #pragma unroll
            for (int r = 0; r < kR; ++r) {
                const int base = (wi * kR + r) * kBits;
                const uint32_t nxb0 = s_nxb[base + 0];
                const uint32_t nxb1 = s_nxb[base + 1];
                const uint32_t nxb2 = s_nxb[base + 2];
                #pragma unroll
                for (int u = 0; u < kRowsPerThr; ++u) {
                    const uint32_t wd = sreg[u];
                    const uint32_t wh = hreg[u];
                    const uint32_t a0 = wd ^ nxb0;
                    const uint32_t a1 = wd ^ nxb1;
                    const uint32_t a2 = wd ^ nxb2;
                    acc[u][r] += __popc(a0) + (__popc(a1) << 1) + (__popc(a2) << 2)
                               + ((__popc(a0 & wh) + (__popc(a1 & wh) << 1) + (__popc(a2 & wh) << 2)) << 1);
                }
            }
        }

        int   hi_bias[kRowsPerThr];
        float sc[kRowsPerThr];
        float bv_row[kRowsPerThr];
        int   orig[kRowsPerThr];
        #pragma unroll
        for (int u = 0; u < kRowsPerThr; ++u) {
            const int local = u * kWave + lane;
            const int slot  = wbase + u * kWave;
            orig[u]    = local * n_waves + wave_global;
            hi_bias[u] = 7 * (R + 2 * (int) hi_cnt_ptr[slot]);
            sc[u]      = scale_ptr[slot];
            bv_row[u]  = bias_ptr[slot];
        }

        #pragma unroll
        for (int r = 0; r < kR; ++r) {
            if (r >= rows) {
                break;
            }
            const float qu = q_unit[r];
            const half * bp = approx_base + (size_t) r * V_pad + wbase;
            float vals[kRowsPerThr];
            int   cur_id[kRowsPerThr];
            #pragma unroll
            for (int u = 0; u < kRowsPerThr; ++u) {
                if (orig[u] < V_limit) {
                    const float bf = __half2float(bp[u * kWave]);
                    const float ms = sc[u] * qu * (float) (2 * acc[u][r] - hi_bias[u]);
                    const float v  = bf + bv_row[u] + ms;
                    vals[u]   = isnan(v) ? -INFINITY : v;
                    cur_id[u] = orig[u];
                } else {
                    vals[u]   = -INFINITY;
                    cur_id[u] = 0x7fffffff;
                }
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

template <int kR, int kPerWave>
static void dh_dispatch_dspark_joint_words(
        cudaStream_t stream, int grid,
        const uint32_t * table, int V_limit, int R, int n_waves, int V_pad,
        const float * m, const half * approx_base, int rows, float markov_gain, int32_t * ids, int ld_ids) {
    const int n_words = R / 32;
    if (n_words == 8) {
        k_dspark_joint_shortlist<kR, kPerWave, 8><<<grid, 256, 0, stream>>>(
                table, V_limit, R, n_waves, V_pad, m, approx_base, rows, markov_gain, ids, ld_ids);
    } else {
        k_dspark_joint_shortlist<kR, kPerWave, 0><<<grid, 256, 0, stream>>>(
                table, V_limit, R, n_waves, V_pad, m, approx_base, rows, markov_gain, ids, ld_ids);
    }
}

template <int kPerWave>
static void dh_dispatch_dspark_joint_rows(
        cudaStream_t stream, int grid,
        const uint32_t * table, int V_limit, int R, int n_waves, int V_pad,
        const float * m, const half * approx_base, int N, float markov_gain, int32_t * ids, int ld_ids) {
    for (int q0 = 0; q0 < N; q0 += 8) {
        const int rows = std::min(8, N - q0);
        const float * mq = m           + (size_t) q0 * R;
        const half  * bq = approx_base + (size_t) q0 * V_pad;
        int32_t     * iq = ids         + (size_t) q0 * ld_ids;
        if (rows == 1) {
            dh_dispatch_dspark_joint_words<1, kPerWave>(stream, grid, table, V_limit, R, n_waves, V_pad, mq, bq, rows, markov_gain, iq, ld_ids);
        } else if (rows == 2) {
            dh_dispatch_dspark_joint_words<2, kPerWave>(stream, grid, table, V_limit, R, n_waves, V_pad, mq, bq, rows, markov_gain, iq, ld_ids);
        } else if (rows <= 4) {
            dh_dispatch_dspark_joint_words<4, kPerWave>(stream, grid, table, V_limit, R, n_waves, V_pad, mq, bq, rows, markov_gain, iq, ld_ids);
        } else {
            dh_dispatch_dspark_joint_words<8, kPerWave>(stream, grid, table, V_limit, R, n_waves, V_pad, mq, bq, rows, markov_gain, iq, ld_ids);
        }
    }
}

// Stage 2b (DSpark): exact gathered GEMV over markov_w2 (BF16/F16/Q8_0) + optional bias + optional softcap,
// accumulated in-place onto scores_all [M, nb] (which already holds exact lm_w . h_i).
template <int kMode> // 0=BF16, 1=F16, 2=Q8_0
static __global__ __launch_bounds__(256) void k_dspark_gather_gemv_add(
        const void    * __restrict__ w_raw,
        int R,
        int v_m2,
        const int32_t * __restrict__ ids_all,
        int m,
        const float   * __restrict__ x_all,
        const float   * __restrict__ bias,
        float         softcap,
        float         * __restrict__ scores_all) {
    const int lane = threadIdx.x & (kWave - 1);
    const int j    = blockIdx.x * (blockDim.x / kWave) + (threadIdx.x / kWave);
    if (j >= m) {
        return;
    }
    const int col = blockIdx.y;
    const int row = ids_all[(size_t) col * m + j];
    if (row < 0 || row >= v_m2) {
        if (lane == 0) {
            scores_all[(size_t) col * m + j] = -INFINITY;
        }
        return;
    }

    const float * xq = x_all + (size_t) col * R;
    float acc = 0.0f;

    if constexpr (kMode == 0 || kMode == 1) {
        const uint16_t * wrow = reinterpret_cast<const uint16_t *>(w_raw) + (size_t) row * R;
        const int n4 = R >> 2;
        for (int c4 = lane; c4 < n4; c4 += kWave) {
            const uint2  w4 = *reinterpret_cast<const uint2  *>(wrow + c4 * 4);
            const float4 xv = *reinterpret_cast<const float4 *>(xq   + c4 * 4);
            if constexpr (kMode == 0) {
                acc = fmaf(__uint_as_float(w4.x << 16),          xv.x, acc);
                acc = fmaf(__uint_as_float(w4.x & 0xFFFF0000u),  xv.y, acc);
                acc = fmaf(__uint_as_float(w4.y << 16),          xv.z, acc);
                acc = fmaf(__uint_as_float(w4.y & 0xFFFF0000u),  xv.w, acc);
            } else {
                const float2 f0 = __half22float2(*reinterpret_cast<const half2 *>(&w4.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const half2 *>(&w4.y));
                acc = fmaf(f0.x, xv.x, acc);
                acc = fmaf(f0.y, xv.y, acc);
                acc = fmaf(f1.x, xv.z, acc);
                acc = fmaf(f1.y, xv.w, acc);
            }
        }
    } else {
        const int nb = R / QK8_0;
        const block_q8_0 * wrow = reinterpret_cast<const block_q8_0 *>(w_raw) + (size_t) row * nb;
        constexpr int kBlocksPerStep = kWave / 8; // 4
        const int blk_in_step = lane >> 3;
        const int sub4        = (lane & 7) << 2;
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
    }

    acc = warp_reduce_sum<kWave>(acc);
    if (lane == 0) {
        float v = scores_all[(size_t) col * m + j] + acc + (bias != nullptr ? bias[row] : 0.0f);
        if (softcap > 0.0f) {
            v = softcap * tanhf(v / softcap);
        }
        scores_all[(size_t) col * m + j] = v;
    }
}

static __global__ void k_dspark_unpack_ids(
        const int32_t * __restrict__ packed_i32,
        int k_top,
        int N,
        int32_t       * __restrict__ out_ids) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (size_t) k_top * (size_t) N) {
        return;
    }
    const size_t q = idx / (size_t) k_top;
    const size_t r = idx % (size_t) k_top;
    out_ids[idx] = packed_i32[q * (size_t) (2 * k_top) + (size_t) k_top + r];
}

// ============================================================================
// Cache Build & Dispatch Helpers
// ============================================================================

static bool build_draft_head_cache(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * src0,
        bool                        strict = false) {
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
    const int n_steps = (n_words + 3) / 4;

    c.weight_data = src0->data;
    c.weight_buf  = src0->buffer;
    c.ne00        = src0->ne[0];
    c.ne01        = src0->ne[1];
    c.type        = src0->type;

    const bool env_hadamard = ggml_env_flag("LLAMA_MTP_SHORTLIST_HADAMARD", true);
    int  had_blk       = env_hadamard ? dh_hadamard_block_size(k) : 0;
    bool had_two_round = env_hadamard && (had_blk < k);
    bool use_hadamard  = env_hadamard && (had_blk >= 32);

    ggml_cuda_set_device(ctx.device);

    // Stateless involution FWHT needs only 1*K*4 dynamic LDS + ~3.3 KiB static LDS even for 2-round.
    const size_t build_lds_bytes = (size_t) k * sizeof(float);
    if (use_hadamard) {
        int max_smem = 0;
#if defined(GGML_USE_HIP)
        if (hipDeviceGetAttribute(&max_smem, hipDeviceAttributeMaxSharedMemoryPerBlock, ctx.device) != hipSuccess ||
                build_lds_bytes + 4096 > (size_t) max_smem) {
            use_hadamard = false;
        }
#else
        if (cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlock, ctx.device) != cudaSuccess ||
                build_lds_bytes + 4096 > (size_t) max_smem) {
            use_hadamard = false;
        }
#endif
    }

    // Determine GPU MALL budget for full-K vs two-stage MALL-resident split.
    //   RDNA4 discrete (R9700, 64 MiB MALL):  full <= 62 MiB, lead <= 48 MiB
    //   RDNA3.5 APU (Strix Halo, 32 MiB MALL): full <= 30 MiB, lead <= 31 MiB
    const auto & dev = ggml_cuda_info().devices[ctx.device];
    const bool is_apu_mall32 = GGML_CUDA_CC_IS_RDNA3_5(dev.cc) || dev.integrated;
    const size_t full_mall_limit = is_apu_mall32 ? (30ULL << 20) : (62ULL << 20);
    const size_t lead_mall_limit = is_apu_mall32 ? (31ULL << 20) : (48ULL << 20);

    int env_two_stage = -1;
    if (const char * ev = std::getenv("LLAMA_MTP_SHORTLIST_TWO_STAGE"); ev != nullptr && ev[0] != '\0') {
        char * end = nullptr;
        const long parsed = std::strtol(ev, &end, 10);
        if (end != ev && *end == '\0' && (parsed == 0 || parsed == 1)) {
            env_two_stage = (int) parsed;
        }
    }

    const size_t full_table_bytes = (size_t) n_steps * (size_t) v_pad * sizeof(uint4);
    const bool use_two_stage = use_hadamard && (n_steps >= 8) && (k % 128 == 0) &&
            (env_two_stage == 1 || (env_two_stage < 0 && full_table_bytes > full_mall_limit));

    int lead_steps = 0;
    int rest_steps = 0;
    if (use_two_stage) {
        const size_t step_bytes = (size_t) v_pad * sizeof(uint4);
        const int max_lead_mall = std::max(4, (int) (lead_mall_limit / step_bytes));
        lead_steps = std::min(n_steps / 2, max_lead_mall);
        lead_steps = std::max(4, std::min(lead_steps, n_steps - 2));
        rest_steps = n_steps - lead_steps;
    }

    const size_t table_lead_bytes = use_two_stage ? (size_t) lead_steps * (size_t) v_pad * sizeof(uint4) : 0;
    const size_t table_rest_bytes = use_two_stage ? (size_t) rest_steps * (size_t) v_pad * sizeof(uint4) : 0;
    const size_t table_full_bytes = use_two_stage ? 0 : full_table_bytes;
    const size_t row_scale_bytes  = (size_t) v_pad * sizeof(float);
    const size_t pop_all_bytes    = (size_t) v_pad * sizeof(int16_t);
    const size_t pop_lead_bytes   = use_two_stage ? (size_t) v_pad * sizeof(int16_t) : 0;
    const size_t prep4b_bytes     = sizeof(dh_prep4b_buf);
    const size_t ids_bytes        = (size_t) kMaxBatch * (size_t) n_waves * 2 * sizeof(int32_t);
    const size_t scores_bytes     = (size_t) kMaxBatch * (size_t) n_waves * 2 * sizeof(float);
    const size_t total_bytes      = table_full_bytes + table_lead_bytes + table_rest_bytes +
                                    row_scale_bytes + pop_all_bytes + pop_lead_bytes +
                                    prep4b_bytes + ids_bytes + scores_bytes;

#if defined(GGML_USE_HIP)
    if (!strict) {
        size_t mem_free = 0, mem_total = 0;
        if (hipMemGetInfo(&mem_free, &mem_total) != hipSuccess ||
                mem_free < total_bytes + (128ULL << 20)) {
            GGML_LOG_WARN("%s: skipping draft head shortlist for %dx%d %s (need %.1f + 128.0 MiB, free %.1f MiB)\n",
                    __func__, n, k, ggml_type_name(src0->type),
                    total_bytes / (1024.0 * 1024.0), mem_free / (1024.0 * 1024.0));
            c.failed = true;
            return false;
        }
    }
#else
    GGML_UNUSED(strict);
#endif

    double * d_gain = nullptr;
    bool alloc_ok = (cudaMalloc(&c.row_scale, row_scale_bytes) == cudaSuccess) &&
                    (cudaMalloc(&c.pop_diff_all, pop_all_bytes) == cudaSuccess) &&
                    (cudaMalloc(&c.prep4b, prep4b_bytes) == cudaSuccess) &&
                    (cudaMalloc(&c.ids, ids_bytes) == cudaSuccess) &&
                    (cudaMalloc(&c.scores, scores_bytes) == cudaSuccess) &&
                    (cudaMalloc(&d_gain, 2 * sizeof(double)) == cudaSuccess);
    if (alloc_ok) {
        if (use_two_stage) {
            alloc_ok = (cudaMalloc(&c.table_lead, table_lead_bytes) == cudaSuccess) &&
                       (cudaMalloc(&c.table_rest, table_rest_bytes) == cudaSuccess) &&
                       (cudaMalloc(&c.pop_diff_lead, pop_lead_bytes) == cudaSuccess);
        } else {
            alloc_ok = (cudaMalloc(&c.table_full, table_full_bytes) == cudaSuccess);
        }
    }
    if (!alloc_ok) {
        (void) cudaGetLastError();
        if (d_gain) { (void) cudaFree(d_gain); }
        c.release(ctx.device);
        c.weight_data = src0->data;
        c.weight_buf  = src0->buffer;
        c.ne00        = src0->ne[0];
        c.ne01        = src0->ne[1];
        c.type        = src0->type;
        c.failed      = true;
        return false;
    }

    CUDA_CHECK(cudaMemsetAsync(c.prep4b, 0, prep4b_bytes, stream));
    CUDA_CHECK(cudaMemsetAsync(d_gain, 0, 2 * sizeof(double), stream));

    if (use_hadamard) {
        if (use_two_stage) {
            if (src0->type == GGML_TYPE_Q6_K) {
                k_draft_head_build_sign_hadamard<0, true><<<(unsigned) v_pad, 256, build_lds_bytes, stream>>>(
                        src0->data, n, k, n_waves, v_pad, n_steps, lead_steps, rest_steps, had_blk, had_two_round,
                        nullptr, c.table_lead, c.table_rest, c.row_scale, c.pop_diff_all, c.pop_diff_lead, d_gain);
            } else if (src0->type == GGML_TYPE_Q8_0) {
                k_draft_head_build_sign_hadamard<1, true><<<(unsigned) v_pad, 256, build_lds_bytes, stream>>>(
                        src0->data, n, k, n_waves, v_pad, n_steps, lead_steps, rest_steps, had_blk, had_two_round,
                        nullptr, c.table_lead, c.table_rest, c.row_scale, c.pop_diff_all, c.pop_diff_lead, d_gain);
            } else {
                k_draft_head_build_sign_hadamard<2, true><<<(unsigned) v_pad, 256, build_lds_bytes, stream>>>(
                        src0->data, n, k, n_waves, v_pad, n_steps, lead_steps, rest_steps, had_blk, had_two_round,
                        nullptr, c.table_lead, c.table_rest, c.row_scale, c.pop_diff_all, c.pop_diff_lead, d_gain);
            }
        } else {
            if (src0->type == GGML_TYPE_Q6_K) {
                k_draft_head_build_sign_hadamard<0, false><<<(unsigned) v_pad, 256, build_lds_bytes, stream>>>(
                        src0->data, n, k, n_waves, v_pad, n_steps, 0, 0, had_blk, had_two_round,
                        c.table_full, nullptr, nullptr, c.row_scale, c.pop_diff_all, nullptr, d_gain);
            } else if (src0->type == GGML_TYPE_Q8_0) {
                k_draft_head_build_sign_hadamard<1, false><<<(unsigned) v_pad, 256, build_lds_bytes, stream>>>(
                        src0->data, n, k, n_waves, v_pad, n_steps, 0, 0, had_blk, had_two_round,
                        c.table_full, nullptr, nullptr, c.row_scale, c.pop_diff_all, nullptr, d_gain);
            } else {
                k_draft_head_build_sign_hadamard<2, false><<<(unsigned) v_pad, 256, build_lds_bytes, stream>>>(
                        src0->data, n, k, n_waves, v_pad, n_steps, 0, 0, had_blk, had_two_round,
                        c.table_full, nullptr, nullptr, c.row_scale, c.pop_diff_all, nullptr, d_gain);
            }
        }
    } else {
        const unsigned blocks = (unsigned) ((v_pad + 255) / 256);
        if (src0->type == GGML_TYPE_Q6_K) {
            k_draft_head_build_sign<0><<<blocks, 256, 0, stream>>>(
                    src0->data, n, k, n_waves, v_pad, n_steps, c.table_full, c.row_scale, c.pop_diff_all, d_gain);
        } else if (src0->type == GGML_TYPE_Q8_0) {
            k_draft_head_build_sign<1><<<blocks, 256, 0, stream>>>(
                    src0->data, n, k, n_waves, v_pad, n_steps, c.table_full, c.row_scale, c.pop_diff_all, d_gain);
        } else {
            k_draft_head_build_sign<2><<<blocks, 256, 0, stream>>>(
                    src0->data, n, k, n_waves, v_pad, n_steps, c.table_full, c.row_scale, c.pop_diff_all, d_gain);
        }
    }
    CUDA_CHECK(cudaGetLastError());

    double h_gain[2] = { 0.0, 0.0 };
    CUDA_CHECK(cudaMemcpyAsync(h_gain, d_gain, 2 * sizeof(double), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(d_gain));

    const float score_gain = (h_gain[1] > 1e-30 && std::isfinite(h_gain[0] / h_gain[1]))
            ? (float) (h_gain[0] / h_gain[1]) : 1.0f;

    c.n_waves       = n_waves;
    c.v_pad         = v_pad;
    c.n_words       = n_words;
    c.n_steps       = n_steps;
    c.lead_steps    = lead_steps;
    c.rest_steps    = rest_steps;
    c.use_hadamard  = use_hadamard;
    c.use_two_stage = use_two_stage;
    c.had_blk       = had_blk;
    c.had_two_round = had_two_round;
    c.score_gain    = score_gain;

    GGML_LOG_INFO("%s: built PopSieve v2 4-bit udot8 shortlist%s (%s, gain=%.3f) for %dx%d %s on dev %d (%.1f MiB)\n",
            __func__,
            use_hadamard ? (had_two_round ? " (stateless Hadamard 2-round)" : " (stateless Hadamard 1-round)") : "",
            use_two_stage ? "two-stage MALL" : "full-K linear",
            score_gain,
            n, k, ggml_type_name(src0->type), ctx.device,
            total_bytes / (1024.0 * 1024.0));
    return true;
}

static bool prepare_draft_head(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * src0,
        const ggml_tensor         * src1,
        const ggml_tensor         * mm_node,
        int                       & k_per_wave_out) {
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

    k_per_wave_out = k_per_wave;
    return true;
}

static void launch_prep_4b(
        cudaStream_t                       stream,
        const ggml_cuda_draft_head_cache & c,
        const float                      * x_in,
        int                                k,
        int                                nb) {
    const size_t prep_lds   = c.use_hadamard ? (size_t) k * sizeof(float) : 0;
    const float  clip_sigma = c.use_hadamard ? 2.9f : 3.2f;
    k_draft_head_prep_4b<<<(unsigned) nb, 256, prep_lds, stream>>>(
            x_in, c.prep4b, k, c.n_steps, c.lead_steps,
            c.use_hadamard, c.had_blk, c.had_two_round, clip_sigma);
}

template <bool kCompact>
static void launch_stage1_and_stage2(
        cudaStream_t                       stream,
        const ggml_cuda_draft_head_cache & c,
        const ggml_tensor                * src0,
        const ggml_tensor                * src1,
        float                            * dst_data,
        int                                k_per_wave) {
    const int n  = (int) src0->ne[1];
    const int k  = (int) src0->ne[0];
    const int nb = (int) src1->ne[1];
    const int m  = c.n_waves * k_per_wave;

    // 1. Fused stateless FWHT + overflow-safe RMS + 4-bit quantization (once per batch).
    launch_prep_4b(stream, c, (const float *) src1->data, k, nb);

    // 2. Stage 1: Full-K linear or two-stage MALL-resident 4-bit udot8 x 1-bit W shortlist.
    if (k_per_wave == 1) {
        dh_dispatch_stage1<1>(stream, c, n, nb, c.ids, m);
    } else {
        dh_dispatch_stage1<2>(stream, c, n, nb, c.ids, m);
    }

    // 3. Stage 2: Exact gathered GEMV on the shortlisted rows (compact [m, nb] or scattered [n, nb]).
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

static bool draft_head_matches(const ggml_cuda_draft_head_cache * c, const ggml_tensor * lm_w) {
    if (c == nullptr || c->failed || c->row_scale == nullptr || c->pop_diff_all == nullptr ||
            c->prep4b == nullptr || c->ids == nullptr || c->scores == nullptr) {
        return false;
    }
    const bool has_table = c->use_two_stage
            ? (c->table_lead != nullptr && c->table_rest != nullptr && c->pop_diff_lead != nullptr)
            : (c->table_full != nullptr);
    return has_table &&
           c->weight_data == lm_w->data &&
           c->weight_buf  == lm_w->buffer &&
           c->ne00        == lm_w->ne[0] &&
           c->ne01        == lm_w->ne[1] &&
           c->type        == lm_w->type;
}

static bool markov_cache_matches(
        const ggml_cuda_draft_head_cache::markov_cache & m,
        const ggml_tensor * w2,
        const ggml_tensor * b2,
        int v_pad) {
    const void * b2_data = b2 ? b2->data   : nullptr;
    const void * b2_buf  = b2 ? b2->buffer : nullptr;
    return m.table   != nullptr &&
           m.w2_data == w2->data &&
           m.w2_buf  == w2->buffer &&
           m.w2_ne0  == w2->ne[0] &&
           m.w2_ne1  == w2->ne[1] &&
           m.w2_type == w2->type &&
           m.b2_data == b2_data &&
           m.b2_buf  == b2_buf &&
           m.v_pad   == v_pad;
}

static bool build_dspark_markov_cache(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * w2,
        const ggml_tensor         * b2) {
    GGML_ASSERT(ctx.draft_head != nullptr);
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

    auto & c = *ctx.draft_head;
    auto & m = c.markov;
    m.release(ctx.device);

    const int R       = (int) w2->ne[0];
    const int V       = (int) w2->ne[1];
    const int n_words = R / 32;
    const int v_pad   = c.v_pad;
    const int n_waves = c.n_waves;
    const size_t bytes = (size_t) (2 * n_words + 3) * (size_t) v_pad * sizeof(uint32_t);

    ggml_cuda_set_device(ctx.device);
    double * d_gain = nullptr;
    if (cudaMalloc(&m.table, bytes) != cudaSuccess || cudaMalloc(&d_gain, 2 * sizeof(double)) != cudaSuccess) {
        (void) cudaGetLastError();
        if (d_gain) { (void) cudaFree(d_gain); }
        GGML_LOG_ERROR("%s: cudaMalloc failed for %.1f MiB DSpark markov table (%dx%d %s, V_pad=%d) on dev %d\n",
                __func__, bytes / (1024.0 * 1024.0), V, R, ggml_type_name(w2->type), v_pad, ctx.device);
        m.release(ctx.device);
        return false;
    }

    CUDA_CHECK(cudaMemsetAsync(d_gain, 0, 2 * sizeof(double), stream));

    const float * b_ptr = b2 != nullptr ? (const float *) b2->data : nullptr;
    const unsigned blocks = (unsigned) ((v_pad + 255) / 256);
    if (w2->type == GGML_TYPE_BF16) {
        k_dspark_markov_build<0><<<blocks, 256, 0, stream>>>(w2->data, b_ptr, V, R, n_waves, v_pad, m.table, d_gain);
    } else if (w2->type == GGML_TYPE_F16) {
        k_dspark_markov_build<1><<<blocks, 256, 0, stream>>>(w2->data, b_ptr, V, R, n_waves, v_pad, m.table, d_gain);
    } else {
        k_dspark_markov_build<2><<<blocks, 256, 0, stream>>>(w2->data, b_ptr, V, R, n_waves, v_pad, m.table, d_gain);
    }
    CUDA_CHECK(cudaGetLastError());

    double h_gain[2] = { 0.0, 0.0 };
    CUDA_CHECK(cudaMemcpyAsync(h_gain, d_gain, 2 * sizeof(double), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(d_gain));

    const float markov_gain = (h_gain[1] > 1e-30 && std::isfinite(h_gain[0] / h_gain[1]))
            ? (float) (h_gain[0] / h_gain[1]) : 1.0f;

    m.w2_data    = w2->data;
    m.w2_buf     = w2->buffer;
    m.w2_ne0     = w2->ne[0];
    m.w2_ne1     = w2->ne[1];
    m.w2_type    = w2->type;
    m.b2_data    = b2 ? b2->data   : nullptr;
    m.b2_buf     = b2 ? b2->buffer : nullptr;
    m.v_pad      = v_pad;
    m.n_words    = n_words;
    m.score_gain = markov_gain;

    GGML_LOG_INFO("%s: built 2-bit DSpark markov table (gain=%.3f) for %dx%d %s (V_pad=%d, bias=%s) on dev %d (%.1f MiB)\n",
            __func__, markov_gain, V, R, ggml_type_name(w2->type), v_pad, b2 ? "yes" : "no",
            ctx.device, bytes / (1024.0 * 1024.0));
    return true;
}

static bool dspark_lm_w_valid(const ggml_tensor * lm_w) {
    if (lm_w == nullptr || lm_w->view_src != nullptr || !ggml_is_contiguous(lm_w) || ggml_n_dims(lm_w) != 2) {
        return false;
    }
    if (lm_w->type != GGML_TYPE_Q4_K && lm_w->type != GGML_TYPE_Q6_K && lm_w->type != GGML_TYPE_Q8_0) {
        return false;
    }
    const int64_t K = lm_w->ne[0];
    const int64_t V = lm_w->ne[1];
    if (K < 32 || K > kMaxK || (K % 32) != 0) {
        return false;
    }
    if ((lm_w->type == GGML_TYPE_Q4_K || lm_w->type == GGML_TYPE_Q6_K) && (K % QK_K) != 0) {
        return false;
    }
    if (V < 32768 || V > INT32_MAX - kRowsPerWave) {
        return false;
    }
    if (lm_w->buffer && ggml_backend_buffer_get_usage(lm_w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }
    return true;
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
    if (!prepare_draft_head(ctx, src0, src1, dst, k_per_wave)) {
        return false;
    }

    const auto & c = *ctx.draft_head;
    cudaStream_t stream = ctx.stream();

    // 1. Fill output logits with -INFINITY (vectorized float4).
    const int64_t n_elem = src0->ne[1] * src1->ne[1];
    const unsigned fill_blocks = (unsigned) std::min<int64_t>((n_elem / 4 + 255) / 256, 4096);
    k_draft_head_fill_neginf<<<std::max(1u, fill_blocks), 256, 0, stream>>>((float *) dst->data, n_elem);

    // 2 + 3. Stage 1 shortlist + Stage 2 exact scattered gather GEMV.
    launch_stage1_and_stage2<false>(stream, c, src0, src1, (float *) dst->data, k_per_wave);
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
    if (!prepare_draft_head(ctx, src0, src1, mm_node, k_per_wave)) {
        return false;
    }

    const auto & c = *ctx.draft_head;
    const int m = c.n_waves * k_per_wave;
    if (k_top > m) {
        return false;
    }

    cudaStream_t stream = ctx.stream();

    // 1 + 2. Stage 1 shortlist + Stage 2 exact compact gather GEMV into c.scores [m, nb].
    launch_stage1_and_stage2<true>(stream, c, src0, src1, c.scores, k_per_wave);

    // 3. Stage 3 compact in-register top-K directly into dst_ids [k_top, nb] and dst_vals [1, k_top, nb].
    k_draft_head_compact_topk<false><<<(unsigned) nb, 256, 0, stream>>>(
            c.scores, c.ids, m, k_top,
            (int32_t *) dst_ids->data,
            dst_vals ? (float *) dst_vals->data : nullptr);
    return true;
}

bool ggml_cuda_draft_head_custom_op_supported(int device, const ggml_tensor * op) {
    const char * id = ggml_internal_op_id(op);
    if (id == nullptr) {
        return false;
    }
    static const bool off = ggml_env_flag("GGML_CUDA_NO_DRAFT_HEAD", false);
    if (off) {
        return false;
    }
    if (ggml_cuda_info().devices[device].warp_size != kWave) {
        return false;
    }

    if (std::strcmp(id, "ggml_internal_dspark_base_scores") == 0) {
        const ggml_tensor * lm_w = op->src[0];
        const ggml_tensor * x    = op->src[1];
        if (!dspark_lm_w_valid(lm_w) || x == nullptr) {
            return false;
        }
        if (x->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F16) {
            return false;
        }
        if (!ggml_is_contiguous(x) || !ggml_is_contiguous(op)) {
            return false;
        }
        if ((x->view_offs % 16) != 0 || (op->view_offs % 8) != 0) {
            return false;
        }
        if (ggml_n_dims(x) > 2 || op->ne[2] != 1 || op->ne[3] != 1) {
            return false;
        }
        const int64_t K     = lm_w->ne[0];
        const int64_t V_pad = ((lm_w->ne[1] + kRowsPerWave - 1) / kRowsPerWave) * kRowsPerWave;
        const int64_t N     = x->ne[1];
        return x->ne[0] == K && N >= 1 && N <= 65535 && op->ne[0] == V_pad && op->ne[1] == N;
    }

    if (std::strcmp(id, "ggml_internal_dspark_joint_topk") == 0) {
        const ggml_tensor * lm_w   = op->src[0];
        const ggml_tensor * h_i    = op->src[1];
        const ggml_tensor * w2     = op->src[2];
        const ggml_tensor * markov = op->src[3];
        const ggml_tensor * approx = op->src[4];
        const ggml_tensor * b2     = op->src[5];
        if (!dspark_lm_w_valid(lm_w) || h_i == nullptr || w2 == nullptr || markov == nullptr || approx == nullptr) {
            return false;
        }
        if (w2->type != GGML_TYPE_BF16 && w2->type != GGML_TYPE_F16 && w2->type != GGML_TYPE_Q8_0) {
            return false;
        }
        if (w2->view_src != nullptr || !ggml_is_contiguous(w2) || ggml_n_dims(w2) != 2) {
            return false;
        }
        if (w2->buffer && ggml_backend_buffer_get_usage(w2->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            return false;
        }
        if (h_i->type != GGML_TYPE_F32 || markov->type != GGML_TYPE_F32 ||
                approx->type != GGML_TYPE_F16 || op->type != GGML_TYPE_F32) {
            return false;
        }
        if (!ggml_is_contiguous(h_i) || !ggml_is_contiguous(markov) ||
                !ggml_is_contiguous(approx) || !ggml_is_contiguous(op)) {
            return false;
        }
        if ((h_i->view_offs % 16) != 0 || (markov->view_offs % 16) != 0 ||
                (approx->view_offs % 8) != 0 || (op->view_offs % 4) != 0) {
            return false;
        }
        if (ggml_n_dims(h_i) > 2 || ggml_n_dims(markov) > 2 || ggml_n_dims(approx) > 2 ||
                op->ne[2] != 1 || op->ne[3] != 1) {
            return false;
        }
        const int64_t K       = lm_w->ne[0];
        const int64_t V_lm    = lm_w->ne[1];
        const int64_t n_waves = (V_lm + kRowsPerWave - 1) / kRowsPerWave;
        const int64_t V_pad   = n_waves * kRowsPerWave;
        const int64_t R       = w2->ne[0];
        const int64_t V_m2    = w2->ne[1];
        const int64_t nb      = h_i->ne[1];
        if (R < 32 || R > kMaxMarkovR || (R % 32) != 0 || V_m2 < kRowsPerWave || V_m2 > V_pad) {
            return false;
        }
        if (b2 != nullptr) {
            if (b2->type != GGML_TYPE_F32 || !ggml_is_contiguous(b2) || (b2->view_offs % 4) != 0 ||
                    ggml_n_dims(b2) != 1 || b2->ne[0] != V_m2) {
                return false;
            }
        }
        if (h_i->ne[0] != K || markov->ne[0] != R || markov->ne[1] != nb ||
                approx->ne[0] != V_pad || approx->ne[1] != nb || nb < 1 || nb > 65535) {
            return false;
        }
        const int32_t V_limit    = op->op_params[GGML_INTERNAL_OP_PARAMS + 0];
        const int32_t k_per_wave = op->op_params[GGML_INTERNAL_OP_PARAMS + 1];
        const int32_t k_top      = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];
        float softcap = 0.0f;
        std::memcpy(&softcap, &op->op_params[GGML_INTERNAL_OP_PARAMS + 3], sizeof(float));
        if (!std::isfinite(softcap) || softcap < 0.0f) {
            return false;
        }
        const int64_t V_max = std::min<int64_t>(V_lm, V_m2);
        return (k_per_wave == 1 || k_per_wave == 2) &&
               V_limit >= kRowsPerWave && V_limit <= V_max &&
               k_top >= 1 && k_top <= kMaxTopK && k_top <= n_waves * k_per_wave &&
               op->ne[0] == 2 * k_top && op->ne[1] == nb;
    }

    if (std::strcmp(id, "ggml_internal_dspark_unpack_ids") == 0) {
        const ggml_tensor * packed = op->src[0];
        if (packed == nullptr || ggml_n_dims(packed) > 2 || op->ne[2] != 1 || op->ne[3] != 1) {
            return false;
        }
        return packed->type == GGML_TYPE_F32 && op->type == GGML_TYPE_I32 &&
               ggml_is_contiguous(packed) && ggml_is_contiguous(op) &&
               op->ne[0] >= 1 && op->ne[0] <= kMaxTopK && op->ne[1] >= 1 && op->ne[1] <= 65535 &&
               packed->ne[0] == 2 * op->ne[0] && packed->ne[1] == op->ne[1];
    }

    return false;
}

bool ggml_cuda_draft_head_custom_op_graph_ready(const ggml_backend_cuda_context & ctx, const ggml_tensor * op) {
    const char * id = ggml_internal_op_id(op);
    if (id == nullptr) {
        return true;
    }
    if (std::strcmp(id, "ggml_internal_dspark_unpack_ids") == 0) {
        return true;
    }
    if (std::strcmp(id, "ggml_internal_dspark_base_scores") == 0) {
        return draft_head_matches(ctx.draft_head, op->src[0]);
    }
    if (std::strcmp(id, "ggml_internal_dspark_joint_topk") == 0) {
        if (!draft_head_matches(ctx.draft_head, op->src[0])) {
            return false;
        }
        return markov_cache_matches(ctx.draft_head->markov, op->src[2], op->src[5], ctx.draft_head->v_pad);
    }
    return false;
}

bool ggml_cuda_draft_head_custom_op(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const char * id = ggml_internal_op_id(dst);
    if (id == nullptr) {
        return false;
    }

    cudaStream_t stream = ctx.stream();

    if (std::strcmp(id, "ggml_internal_dspark_base_scores") == 0) {
        const ggml_tensor * lm_w = dst->src[0];
        const ggml_tensor * x    = dst->src[1];
        GGML_ASSERT(((uintptr_t) x->data & 15u) == 0);
        if (!draft_head_matches(ctx.draft_head, lm_w)) {
            if (!build_draft_head_cache(ctx, lm_w, /*strict=*/true)) {
                GGML_ABORT("%s: failed to build draft_head cache for dspark_base_scores", __func__);
            }
        }
        const auto & c = *ctx.draft_head;
        const int K    = (int) x->ne[0];
        const int N    = (int) x->ne[1];

        for (int t0 = 0; t0 < N; t0 += kMaxBatch) {
            const int tn = std::min(kMaxBatch, N - t0);
            const float * x_src = (const float *) x->data + (size_t) t0 * K;
            half        * o_dst = (half        *) dst->data + (size_t) t0 * c.v_pad;
            launch_prep_4b(stream, c, x_src, K, tn);
            dh_dispatch_dspark_base_scores(stream, c, tn, o_dst);
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    if (std::strcmp(id, "ggml_internal_dspark_joint_topk") == 0) {
        const ggml_tensor * lm_w   = dst->src[0];
        const ggml_tensor * h_i    = dst->src[1];
        const ggml_tensor * w2     = dst->src[2];
        const ggml_tensor * markov = dst->src[3];
        const ggml_tensor * approx = dst->src[4];
        const ggml_tensor * b2     = dst->src[5];

        GGML_ASSERT(((uintptr_t) h_i->data & 15u) == 0);
        GGML_ASSERT(((uintptr_t) markov->data & 15u) == 0);
        if (w2->type == GGML_TYPE_BF16 || w2->type == GGML_TYPE_F16) {
            GGML_ASSERT(((uintptr_t) w2->data & 7u) == 0);
        }

        if (!draft_head_matches(ctx.draft_head, lm_w)) {
            if (!build_draft_head_cache(ctx, lm_w, /*strict=*/true)) {
                GGML_ABORT("%s: failed to build draft_head cache for dspark_joint_topk", __func__);
            }
        }
        if (!markov_cache_matches(ctx.draft_head->markov, w2, b2, ctx.draft_head->v_pad)) {
            if (!build_dspark_markov_cache(ctx, w2, b2)) {
                GGML_ABORT("%s: failed to build DSpark markov cache for dspark_joint_topk", __func__);
            }
        }

        const auto & c = *ctx.draft_head;
        const int V_limit    = dst->op_params[GGML_INTERNAL_OP_PARAMS + 0];
        const int k_per_wave = dst->op_params[GGML_INTERNAL_OP_PARAMS + 1];
        const int k_top      = dst->op_params[GGML_INTERNAL_OP_PARAMS + 2];
        float softcap = 0.0f;
        std::memcpy(&softcap, &dst->op_params[GGML_INTERNAL_OP_PARAMS + 3], sizeof(float));

        const int K    = (int) lm_w->ne[0];
        const int V_lm = (int) lm_w->ne[1];
        const int R    = (int) w2->ne[0];
        const int V_m2 = (int) w2->ne[1];
        const int nb   = (int) h_i->ne[1];
        const int M    = c.n_waves * k_per_wave;
        const float * b2_ptr = b2 != nullptr ? (const float *) b2->data : nullptr;

        const int rows_per_blk = (256 / kWave) * kRowsPerWave;
        const int s1_grid      = (c.v_pad + rows_per_blk - 1) / rows_per_blk;
        const unsigned gather_bx = (unsigned) ((M + (256 / kWave) - 1) / (256 / kWave));

        for (int q0 = 0; q0 < nb; q0 += kMaxBatch) {
            const int qn = std::min(kMaxBatch, nb - q0);
            const float * hq = (const float *) h_i->data    + (size_t) q0 * K;
            const float * mq = (const float *) markov->data + (size_t) q0 * R;
            const half  * aq = (const half  *) approx->data + (size_t) q0 * c.v_pad;
            float       * dq = (float       *) dst->data    + (size_t) q0 * (2 * k_top);

            // Stage 1: Joint 2-bit Markov + FP16 approx_base + bias wave-local shortlist -> c.ids [M, qn]
            if (k_per_wave == 1) {
                dh_dispatch_dspark_joint_rows<1>(stream, s1_grid, c.markov.table, V_limit, R,
                                                 c.n_waves, c.v_pad, mq, aq, qn, c.markov.score_gain, c.ids, M);
            } else {
                dh_dispatch_dspark_joint_rows<2>(stream, s1_grid, c.markov.table, V_limit, R,
                                                 c.n_waves, c.v_pad, mq, aq, qn, c.markov.score_gain, c.ids, M);
            }

            // Stage 2a: Exact lm_w . h_i on shortlisted rows -> c.scores [M, qn]
            const dim3 gather_grid(gather_bx, (unsigned) qn, 1);
            if (lm_w->type == GGML_TYPE_Q6_K) {
                k_draft_head_gather_gemv_q6_K<true><<<gather_grid, 256, 0, stream>>>(
                        lm_w->data, K, V_lm, c.ids, M, hq, c.scores);
            } else if (lm_w->type == GGML_TYPE_Q8_0) {
                k_draft_head_gather_gemv_q8_0<true><<<gather_grid, 256, 0, stream>>>(
                        lm_w->data, K, V_lm, c.ids, M, hq, c.scores);
            } else {
                k_draft_head_gather_gemv_q4_K<true><<<gather_grid, 256, 0, stream>>>(
                        lm_w->data, K, V_lm, c.ids, M, hq, c.scores);
            }

            // Stage 2b: Exact markov_w2 . markov + b2 + softcap accumulated in-place onto c.scores [M, qn]
            if (w2->type == GGML_TYPE_BF16) {
                k_dspark_gather_gemv_add<0><<<gather_grid, 256, 0, stream>>>(
                        w2->data, R, V_m2, c.ids, M, mq, b2_ptr, softcap, c.scores);
            } else if (w2->type == GGML_TYPE_F16) {
                k_dspark_gather_gemv_add<1><<<gather_grid, 256, 0, stream>>>(
                        w2->data, R, V_m2, c.ids, M, mq, b2_ptr, softcap, c.scores);
            } else {
                k_dspark_gather_gemv_add<2><<<gather_grid, 256, 0, stream>>>(
                        w2->data, R, V_m2, c.ids, M, mq, b2_ptr, softcap, c.scores);
            }

            // Stage 3: Compact in-register top-k -> packed [k_top logits | k_top bitcast ids] in dq
            k_draft_head_compact_topk<true><<<(unsigned) qn, 256, 0, stream>>>(
                    c.scores, c.ids, M, k_top, nullptr, dq);
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    if (std::strcmp(id, "ggml_internal_dspark_unpack_ids") == 0) {
        const ggml_tensor * packed = dst->src[0];
        const int k_top  = (int) dst->ne[0];
        const int N      = (int) dst->ne[1];
        const int total  = k_top * N;
        const int blocks = (total + 127) / 128;
        k_dspark_unpack_ids<<<(unsigned) blocks, 128, 0, stream>>>(
                (const int32_t *) packed->data, k_top, N, (int32_t *) dst->data);
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    return false;
}
