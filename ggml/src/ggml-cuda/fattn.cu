#include "common.cuh"
#include "fattn-common.cuh"
#include "fattn-mma-f16.cuh"
#include "fattn-tile.cuh"
#include "fattn-vec.cuh"
#include "fattn.cuh"
#include "fattn-wmma-gqa.cuh"

#if defined(GGML_USE_HIP)
#include <rocwmma/rocwmma.hpp>
#endif

#if defined(GGML_USE_HIP)
namespace {

// Hy4 Flash MLA prefill: one token's 32 or 64 query heads attend to its own
// keys, with matmul fragments staged through rocWMMA. The gfx12 native wmma
// fragment layout differs from gfx11's; load_matrix_sync/mma_sync avoid
// hand-building it. Numerics follow the MMA kernel: Q rounded to f16, scale
// applied to f16 x f16 -> f32 scores, f32 online softmax with the same FTZ
// threshold, P rounded to f16 and f16 x f16 -> f32 PV.
constexpr int kMlaDk = 576;
constexpr int kMlaDv = 512;
constexpr int kMlaKeys = 16;
constexpr int kMlaProbPitch = 16;
constexpr int kMlaKSteps = 9;   // 144 score dimensions / 16
constexpr int kMlaVSteps = 8;   // 128 output dimensions / 16

using mla_q_frag = rocwmma::fragment<rocwmma::matrix_a, 16, 16, 16, half, rocwmma::row_major>;
using mla_v_frag = rocwmma::fragment<rocwmma::matrix_b, 16, 16, 16, half, rocwmma::row_major>;
// QK needs K transposed (dims x keys): the staged key tile is column-major in that orientation.
using mla_k_frag = rocwmma::fragment<rocwmma::matrix_b, 16, 16, 16, half, rocwmma::col_major>;
using mla_c_frag = rocwmma::fragment<rocwmma::accumulator, 16, 16, 16, float, rocwmma::row_major>;

static __device__ __forceinline__ float mla_exp(float diff) {
    return diff >= SOFTMAX_FTZ_THRESHOLD ? __expf(diff) : 0.0f;
}

// Q is [token, head, 576] F32; stage it as [token, head, 576] F16.
static __global__ void mla_q_to_f16(const float * __restrict__ Q, half * __restrict__ Q16,
        const float scale, const int heads, const int64_t nbq1, const int64_t nbq2,
        const int64_t nbo1, const int64_t nbo2) {
    const int row = blockIdx.x;
    const int t = row / heads;
    const int h = row % heads;
    const float2 * src = reinterpret_cast<const float2 *>(reinterpret_cast<const char *>(Q) + t*nbq1 + h*nbq2);
    half2 * dst = reinterpret_cast<half2 *>(Q16 + t*nbo1 + h*nbo2);
    for (int i = threadIdx.x; i < kMlaDk/2; i += blockDim.x) {
        const float2 v = src[i];
        dst[i] = make_half2(v.x, v.y);
    }
}

// grid (n_q, n_seg), block (heads*8): 4 waves per 16-head group, each wave owning
// 144 score dimensions and 128 output dimensions of its 16 heads. A decode or verify batch has 1-8 queries, so
// one block per query leaves most of the GPU idle while each block walks its whole list serially: the walk is cut
// into n_seg consecutive segments, one block each, and mla_merge combines the partial softmaxes. n_seg == 1 is the
// single-block walk that writes dst itself.
template <int HEADS, bool KQ8>
static __global__ void __launch_bounds__(HEADS*8, 1) flash_attn_mla64(
        const half * __restrict__ Q16, const char * __restrict__ K, const half * __restrict__ mask,
        const int32_t * __restrict__ lists, const float * __restrict__ sinks, float * __restrict__ dst,
        const float scale, const int n_kv, const int list_stride, const bool sparse,
        const int64_t nbk1, const int64_t nb31, const int64_t nbd1, const int64_t nbd2,
        // KV streaming: list cells below n_first are rows of K, the rest are rows of K_stream (lookup[cell]) or,
        // when the cell did not fit the stream's cap (lookup[cell] == -1), rows of the host cache
        const char    * __restrict__ K_stream, const int32_t * __restrict__ lookup,
        const int32_t   n_first,               const char    * __restrict__ K_host,
        // the segment split: this block walks segment blockIdx.y of the list; n_seg > 1 writes, per query and
        // segment, acc(512) to partials (skipped when no tile was live) and [m, l, live, 0] to meta (the sink counts once, in segment 0)
        const int n_seg, float * __restrict__ partials, float * __restrict__ meta) {
    constexpr int kThreads = HEADS*8;
    const int     seg      = (int) blockIdx.y;
    __shared__ __align__(16) half kt[kMlaKeys*kMlaDk];
    __shared__ __align__(16) half probs[HEADS][kMlaProbPitch];
    __shared__ float part[4][HEADS][kMlaKeys];
    __shared__ int32_t rows[kMlaKeys];
    __shared__ half mval[kMlaKeys];   // the mask entry of each key of the tile
    __shared__ const char * rowbase[kMlaKeys];
    __shared__ float m_s[HEADS], l_s[HEADS], alpha_s[HEADS];

    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int wave = tid / 32;
    const int row = lane % 16;
    const int half_id = lane / 16;
    const int qg = (wave / 4) * 16;
    const int sub = wave % 4;
    const int t = blockIdx.x;

    const int32_t * list = lists != nullptr ? lists + int64_t(t)*list_stride : nullptr;
    // a streamed list names rows past the card prefix, so its bound is the list's own cap, not the card's row count
    const int count = sparse ? std::min(list[0], lookup != nullptr ? list_stride - 1 : n_kv) : n_kv;
    // a prebuilt list names only visible cells, so the bias is zero and no mask row is read
    const half * mask_row = mask != nullptr ? mask + int64_t(t)*nb31 : nullptr;

    mla_q_frag qa[kMlaKSteps];
#pragma unroll
    for (int s = 0; s < kMlaKSteps; ++s) {
        rocwmma::load_matrix_sync(qa[s], Q16 + (int64_t(t)*HEADS + qg)*kMlaDk
                                  + sub*(kMlaDk/4) + s*16, kMlaDk);
    }
    if (tid < HEADS) {
        m_s[tid] = (sinks && seg == 0) ? sinks[tid] : -FLT_MAX/2.0f;
        l_s[tid] = (sinks && seg == 0) ? 1.0f : 0.0f;
        alpha_s[tid] = 1.0f;
    }
    mla_c_frag acc[kMlaVSteps];
#pragma unroll
    for (int c = 0; c < kMlaVSteps; ++c) {
        rocwmma::fill_fragment(acc[c], 0.0f);
    }

    // the tiles [j_lo, j_hi) of this segment, in ascending key order
    const int n_tiles  = (count + kMlaKeys - 1)/kMlaKeys;
    const int t_per_seg = (n_tiles + n_seg - 1)/n_seg;
    const int j_lo = std::min(seg*t_per_seg*kMlaKeys, count);
    const int j_hi = std::min((seg + 1)*t_per_seg*kMlaKeys, count);

    bool any_live = false;
    for (int j0 = j_lo; j0 < j_hi; j0 += kMlaKeys) {
        if (tid < kMlaKeys) {
            int32_t k = -1;
            if (sparse) {
                if (j0 + tid < count) {
                    k = list[1 + j0 + tid];
                }
            } else if (j0 + tid < n_kv) {
                k = j0 + tid;
            }
            const char * base = K;
            if (k >= 0 && lookup != nullptr && k >= n_first) {
                const int32_t pos = lookup[k];
                if (pos >= 0) {
                    base = K_stream;
                    k    = pos;
                } else {
                    base = K_host;
                }
            }
            rows[tid] = k;
            rowbase[tid] = base;
            mval[tid] = k < 0 ? __float2half(-INFINITY) : (mask_row ? mask_row[k] : __float2half(0.0f));
        }
        __syncthreads();

        // The sliding-window layers walk a cache three times their window. A tile whose mask entries are all -inf
        // has probabilities of exactly zero and rescales nothing, so it is not staged. The barrier keeps the next
        // tile's mval writes behind every thread's reads.
        bool live = false;
#pragma unroll
        for (int i = 0; i < kMlaKeys; ++i) {
            live = live || isfinite(__half2float(mval[i]));
        }
        if (!live) {
            __syncthreads();
            continue;
        }
        any_live = true;

        // Stage 16 keys x 576 halves: one aligned 16-byte group per load for an f16 cache row, or 18
        // q8_0 blocks dequantized into the same shared tile for a quantized row.
        constexpr int kVecLoads = kMlaKeys * (kMlaDk/8);
#pragma unroll
        for (int i = tid; i < kVecLoads; i += kThreads) {
            const int r = i / (kMlaDk/8);
            const int c = (i % (kMlaDk/8)) * 8;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (rows[r] >= 0) {
                if constexpr (!KQ8) {
                    v = *reinterpret_cast<const uint4 *>(rowbase[r] + int64_t(rows[r])*nbk1 + c*sizeof(half));
                } else {
                    const int blk = c / QK8_0;
                    const int off = c - blk*QK8_0;
                    const char * bp = rowbase[r] + int64_t(rows[r])*nbk1 + (int64_t) blk*sizeof(block_q8_0);
                    const block_q8_0 * b = (const block_q8_0 *) bp;
                    const float d = b->d;
                    const uint16_t * q16 = (const uint16_t *) (b->qs + off);
                    half h[8];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint16_t w = q16[j];
                        h[2*j + 0] = __float2half(d * (float) (int8_t) (w & 0xff));
                        h[2*j + 1] = __float2half(d * (float) (int8_t) (w >> 8));
                    }
                    v = *reinterpret_cast<const uint4 *>(h);
                }
            }
            *reinterpret_cast<uint4 *>(&kt[r*kMlaDk + c]) = v;
        }
        __syncthreads();

        // Q times this wave's 144-dimensional slice of the staged keys.
        mla_c_frag sc;
        rocwmma::fill_fragment(sc, 0.0f);
        mla_k_frag kb;
#pragma unroll
        for (int s = 0; s < kMlaKSteps; ++s) {
            rocwmma::load_matrix_sync(kb, (const half *) kt + sub*(kMlaDk/4) + s*16, kMlaDk);
            rocwmma::mma_sync(sc, qa[s], kb, sc);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            part[sub][qg + i + 8*half_id][row] = sc[i];
        }
        __syncthreads();

        // 8 lanes per head, 2 keys each.
        if (tid < HEADS*8) {
            const int h = tid / 8;
            const int kl = tid % 8;
            float x[2];
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int kidx = kl*2 + kk;
                float v = -FLT_MAX/2.0f;
                if (rows[kidx] >= 0) {
                    const int mcol = sparse ? rows[kidx] : j0 + kidx;
                    const float bias = mask_row ? __half2float(mask_row[mcol]) : 0.0f;
                    if (!mask_row || isfinite(bias)) {
                        v = (part[0][h][kidx] + part[1][h][kidx] +
                            part[2][h][kidx] + part[3][h][kidx])*scale + bias;
                    }
                }
                x[kk] = v;
            }
            float mx = m_s[h];
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                mx = fmaxf(mx, x[kk]);
            }
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                mx = fmaxf(mx, __shfl_xor(mx, off));
            }
            float sum = 0.0f;
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const float e = mla_exp(x[kk] - mx);
                sum += e;
                ((half *) probs)[h*kMlaProbPitch + kl*2 + kk] = (__half)e;
            }
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                sum += __shfl_xor(sum, off);
            }
            if (kl == 0) {
                const float alpha = mla_exp(m_s[h] - mx);
                l_s[h] = l_s[h]*alpha + sum;
                m_s[h] = mx;
                alpha_s[h] = alpha;
            }
        }
        __syncthreads();

#pragma unroll
        for (int c = 0; c < kMlaVSteps; ++c) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[c][i] *= alpha_s[qg + i + 8*half_id];
            }
        }
        mla_q_frag pa;
        rocwmma::load_matrix_sync(pa, (const half *) probs + qg*kMlaProbPitch, kMlaProbPitch);
        mla_v_frag vb;
#pragma unroll
        for (int c = 0; c < kMlaVSteps; ++c) {
            rocwmma::load_matrix_sync(vb, (const half *) kt + sub*(kMlaDv/4) + c*16, kMlaDk);
            rocwmma::mma_sync(acc[c], pa, vb, acc[c]);
        }
        __syncthreads();
    }

    if (n_seg == 1 || any_live) {
#pragma unroll
        for (int c = 0; c < kMlaVSteps; ++c) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int head = qg + i + 8*half_id;
                const int d = sub*(kMlaDv/4) + c*16 + row;
                if (n_seg == 1) {
                    const float inv = l_s[head] > 0.0f ? 1.0f/l_s[head] : 0.0f;
                    dst[int64_t(t)*nbd2 + int64_t(head)*nbd1 + d] = acc[c][i]*inv;
                } else {
                    partials[((int64_t(t)*n_seg + seg)*HEADS + head)*kMlaDv + d] = acc[c][i];
                }
            }
        }
    }
    if (n_seg > 1 && tid < HEADS) {
        *(float4 *) (meta + ((int64_t(t)*HEADS + tid)*n_seg + seg)*4) =
            make_float4(m_s[tid], l_s[tid], any_live ? 1.0f : 0.0f, 0.0f);
    }
}


#if defined(RDNA3)
using mla_r3_half16 = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using mla_r3_float8 = __attribute__((__vector_size__(8 * sizeof(float)))) float;

static __device__ __forceinline__ mla_r3_float8 mla_r3_wmma(mla_r3_half16 a, mla_r3_half16 b, mla_r3_float8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

static __device__ __forceinline__ mla_r3_half16 mla_r3_load16(const _Float16 * p) {
    union {
        mla_r3_half16 h;
        uint4 u[2];
    } v;
    v.u[0] = *reinterpret_cast<const uint4 *>(p);
    v.u[1] = *reinterpret_cast<const uint4 *>(p + 8);
    return v.h;
}
#endif

// gfx11 (RDNA3) MLA64 prefill: match gufo's MlaPrefill layout. HEADS query heads of one token share
// each 32-key tile in LDS; waves split over 16-head groups and 4 dimension quarters. Q16 is contiguous
// [n_q, heads, 576]. Sparse calls read the compact cell list, dense calls read the mask and skip key
// tiles whose entries are all masked.
template <int HEADS, bool KQ8>
static __global__ void __launch_bounds__(HEADS*8, 1) flash_attn_mla64_r3(
        const half * __restrict__ Q16, const char * __restrict__ K, const half * __restrict__ mask,
        const int32_t * __restrict__ lists, const float * __restrict__ sinks, float * __restrict__ dst, half * __restrict__ dst16,
        const float scale, const int n_kv, const int list_stride, const bool sparse,
        const int64_t nbk1, const int64_t nb31, const int64_t nbd1, const int64_t nbd2,
        const char * __restrict__ K_stream, const int32_t * __restrict__ lookup,
        const int32_t n_first, const char * __restrict__ K_host,
        const int n_seg, float * __restrict__ partials, float * __restrict__ meta) {
#if defined(RDNA3)
    constexpr int kThreads = HEADS * 8;
    constexpr int kSplit   = 4;
    constexpr int kTile    = 32;
    constexpr int kKtPitch = kMlaDk + 8;
    constexpr int kProbPitch = kTile + 8;
    constexpr int kQkSteps = kMlaDk / kSplit / 16;
    constexpr int kPvTiles = kMlaDv / kSplit / 16;
    constexpr int kRowGroups = kMlaDk / 8;
    constexpr int kVecLoads = kTile * kRowGroups;
    constexpr int kGroups = (kVecLoads + kThreads - 1) / kThreads;

    __shared__ __align__(16) half kt[kTile * kKtPitch];
    __shared__ __align__(16) half probs[HEADS * kProbPitch];
    __shared__ float part[kSplit][HEADS][16];
    __shared__ int32_t rows[kTile];
    __shared__ const char * rowbase[kTile];
    __shared__ half mval[kTile];
    __shared__ float m_s[HEADS], l_s[HEADS], alpha_s[HEADS];
    __shared__ int sh_lo, sh_hi;

    const int t = (int) blockIdx.x;
    const int seg = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int lane = tid % 32;
    const int wave = tid / 32;
    const int row = lane % 16;
    const int half_id = lane / 16;
    const int qg = (wave / kSplit) * 16;
    const int sub = wave % kSplit;
    const int qi = tid / 8;
    const int kl = tid % 8;
    const int k0 = kl * 4;

    const int32_t * list = lists != nullptr ? lists + int64_t(t)*list_stride : nullptr;
    const int count = sparse ? std::min(list[0], lookup != nullptr ? list_stride - 1 : n_kv) : n_kv;
    const half * mask_row = mask != nullptr ? mask + int64_t(t)*nb31 : nullptr;

    mla_r3_half16 qa[kQkSteps];
    {
        const _Float16 * qr = (const _Float16 *) Q16 + (int64_t(t)*HEADS + qg + row)*kMlaDk + sub*(kMlaDk/kSplit);
#pragma unroll
        for (int s = 0; s < kQkSteps; ++s) {
            qa[s] = mla_r3_load16(qr + s*16);
        }
    }
    if (tid < HEADS) {
        m_s[tid] = (sinks && seg == 0) ? sinks[tid] : -INFINITY;
        l_s[tid] = (sinks && seg == 0) ? 1.0f : 0.0f;
    }
    mla_r3_float8 acc[kPvTiles] = {};

    int base_lo = 0, base_hi = count;
    if (!sparse && mask_row) {
        if (tid == 0) { sh_lo = n_kv; sh_hi = -1; }
        __syncthreads();
        int lmin = n_kv, lmax = -1;
        for (int i = tid; i < n_kv; i += kThreads) {
            const uint16_t u = __half_as_ushort(mask_row[i]);
            if ((u & 0x7C00u) != 0x7C00u) {
                lmin = lmin < i ? lmin : i;
                lmax = lmax > i ? lmax : i;
            }
        }
        if (lmax >= 0) {
            atomicMin(&sh_lo, lmin);
            atomicMax(&sh_hi, lmax);
        }
        __syncthreads();
        if (sh_hi < 0) {
            base_lo = base_hi = 0;
        } else {
            base_lo = (sh_lo / kTile) * kTile;
            base_hi = std::min(n_kv, ((sh_hi / kTile) + 1) * kTile);
        }
    }
    const int n_tiles = (base_hi - base_lo + kTile - 1)/kTile;
    const int t_per_seg = n_seg > 1 ? (n_tiles + n_seg - 1)/n_seg : n_tiles;
    const int j_lo = n_seg > 1 ? std::min(base_lo + seg*t_per_seg*kTile, base_hi) : base_lo;
    const int j_hi = n_seg > 1 ? std::min(base_lo + (seg + 1)*t_per_seg*kTile, base_hi) : base_hi;

    bool any_live = false;
    for (int j0 = j_lo; j0 < j_hi; j0 += kTile) {
        if (tid < kTile) {
            int32_t k = -1;
            int32_t cell = -1;
            const char * base = K;
            if (sparse) {
                if (j0 + tid < count) {
                    cell = list[1 + j0 + tid];
                    k = cell;
                }
            } else if (j0 + tid < count) {
                cell = j0 + tid;
                k = cell;
            }
            if (k >= 0 && lookup != nullptr && k >= n_first) {
                const int32_t pos = lookup[k];
                if (pos >= 0) {
                    base = K_stream;
                    k = pos;
                } else {
                    base = K_host;
                }
            }
            half mv = __float2half(-INFINITY);
            if (k >= 0) {
                if (mask_row) {
                    mv = mask_row[cell >= 0 ? cell : k];
                    if (isinf(__half2float(mv))) {
                        k = -1;
                    }
                } else {
                    mv = __float2half(0.0f);
                }
            }
            rows[tid] = k;
            rowbase[tid] = base;
            mval[tid] = mv;
        }
        __syncthreads();
        bool live = false;
        if (tid < kTile) {
            live = rows[tid] >= 0;
        }
        if (!__syncthreads_or(live)) {
            continue;
        }
        any_live = true;

        uint4 v[kGroups];
#pragma unroll
        for (int g = 0; g < kGroups; ++g) {
            const int i = tid + g*kThreads;
            v[g] = make_uint4(0, 0, 0, 0);
            if (i < kVecLoads) {
                const int r = i / kRowGroups;
                const int c = (i % kRowGroups) * 8;
                if (rows[r] >= 0) {
                    if constexpr (!KQ8) {
                        v[g] = *reinterpret_cast<const uint4 *>(rowbase[r] + int64_t(rows[r])*nbk1 + c*sizeof(half));
                    } else {
                        const int blk = c / QK8_0;
                        const int off = c - blk*QK8_0;
                        const char * bp = rowbase[r] + int64_t(rows[r])*nbk1 + (int64_t) blk*sizeof(block_q8_0);
                        const block_q8_0 * b = (const block_q8_0 *) bp;
                        const float d = b->d;
                        const uint16_t * q16 = (const uint16_t *) (b->qs + off);
                        half h[8];
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const uint16_t w = q16[j];
                            h[2*j + 0] = __float2half(d * (float) (int8_t) (w & 0xff));
                            h[2*j + 1] = __float2half(d * (float) (int8_t) (w >> 8));
                        }
                        v[g] = *reinterpret_cast<const uint4 *>(h);
                    }
                }
            }
        }
#pragma unroll
        for (int g = 0; g < kGroups; ++g) {
            const int i = tid + g*kThreads;
            if (i < kVecLoads) {
                const int r = i / kRowGroups;
                const int c = (i % kRowGroups) * 8;
                *reinterpret_cast<uint4 *>(kt + r*kKtPitch + c) = v[g];
            }
        }
        __syncthreads();

        mla_r3_float8 sc[2] = {};
        {
            const _Float16 * kr = (const _Float16 *) kt + row*kKtPitch + sub*(kMlaDk/kSplit);
#pragma unroll
            for (int s = 0; s < kQkSteps; ++s) {
#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    sc[b] = mla_r3_wmma(qa[s], mla_r3_load16(kr + b*16*kKtPitch + s*16), sc[b]);
                }
            }
        }

        float x[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
#pragma unroll
        for (int b = 0; b < 2; ++b) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                part[sub][qg + 2*i + half_id][row] = sc[b][i];
            }
            __syncthreads();
            if ((kl >> 2) == b) {
                const int base_k = (kl & 3)*4;
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int kidx = base_k + kk;
                    const int tile_k = b*16 + kidx;
                    if (rows[tile_k] >= 0) {
                        float val = (part[0][qi][kidx] + part[1][qi][kidx] +
                                     part[2][qi][kidx] + part[3][qi][kidx])*scale;
                        if (mask_row) {
                            val += __half2float(mval[tile_k]);
                        }
                        x[kk] = val;
                    }
                }
            }
            if (b == 0) {
                __syncthreads();
            }
        }

        {
            const float m_old = m_s[qi];
            float mx = m_old;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                mx = fmaxf(mx, x[k]);
            }
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                mx = fmaxf(mx, __shfl_xor(mx, off));
            }
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float e = x[k] == -INFINITY ? 0.0f : __expf(x[k] - mx);
                sum += e;
                probs[qi*kProbPitch + k0 + k] = __float2half(e);
            }
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                sum += __shfl_xor(sum, off);
            }
            if (kl == 0) {
                const float alpha = mx == -INFINITY ? 1.0f : __expf(m_old - mx);
                l_s[qi] = l_s[qi]*alpha + sum;
                m_s[qi] = mx;
                alpha_s[qi] = alpha;
            }
        }
        __syncthreads();

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float a = alpha_s[qg + 2*i + half_id];
#pragma unroll
            for (int c = 0; c < kPvTiles; ++c) {
                acc[c][i] *= a;
            }
        }
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const mla_r3_half16 pa = mla_r3_load16((const _Float16 *) probs + (qg + row)*kProbPitch + b*16);
#pragma unroll
            for (int c = 0; c < kPvTiles; c += 2) {
                const uint32_t d = sub*(kMlaDv/kSplit) + c*16 + 2*row;
                uint32_t ev[8], od[8];
#pragma unroll
                for (int k = 0; k < 16; k += 2) {
                    const uint32_t w0 = *reinterpret_cast<const uint32_t *>(kt + (b*16 + k)*kKtPitch + d);
                    const uint32_t w1 = *reinterpret_cast<const uint32_t *>(kt + (b*16 + k + 1)*kKtPitch + d);
                    ev[k/2] = __builtin_amdgcn_perm(w1, w0, 0x05040100u);
                    od[k/2] = __builtin_amdgcn_perm(w1, w0, 0x07060302u);
                }
                acc[c]   = mla_r3_wmma(pa, __builtin_bit_cast(mla_r3_half16, ev), acc[c]);
                acc[c+1] = mla_r3_wmma(pa, __builtin_bit_cast(mla_r3_half16, od), acc[c+1]);
            }
        }
        __syncthreads();
    }

    if (n_seg == 1 || any_live) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int head = qg + 2*i + half_id;
            const float inv = n_seg == 1 && l_s[head] > 0.0f ? 1.0f/l_s[head] : 0.0f;
#pragma unroll
            for (int c = 0; c < kPvTiles; c += 2) {
                const int d = sub*(kMlaDv/kSplit) + c*16 + 2*row;
                if (n_seg == 1 && dst16 != nullptr) {
                    half * p = dst16 + int64_t(t)*nbd2 + int64_t(head)*nbd1 + d;
                    p[0] = __float2half_rn(acc[c][i]*inv);
                    p[1] = __float2half_rn(acc[c+1][i]*inv);
                } else {
                    float * p = n_seg == 1
                        ? dst + int64_t(t)*nbd2 + int64_t(head)*nbd1 + d
                        : partials + ((int64_t(t)*n_seg + seg)*HEADS + head)*kMlaDv + d;
                    p[0] = n_seg == 1 ? acc[c][i]*inv   : acc[c][i];
                    p[1] = n_seg == 1 ? acc[c+1][i]*inv : acc[c+1][i];
                }
            }
        }
    }
    if (n_seg > 1 && tid < HEADS) {
        *(float4 *) (meta + ((int64_t(t)*HEADS + tid)*n_seg + seg)*4) =
            make_float4(m_s[tid], l_s[tid], any_live ? 1.0f : 0.0f, 0.0f);
    }
#else
    GGML_UNUSED_VARS(Q16, K, mask, lists, sinks, dst, dst16, scale, n_kv, list_stride, sparse,
        nbk1, nb31, nbd1, nbd2, K_stream, lookup, n_first, K_host, n_seg, partials, meta);
    NO_DEVICE_CODE;
#endif
}

// combines the n_seg partial softmaxes of one query (grid (n_q, heads), block 128: one float4 per thread):
// m* = max_s m_s, l* = sum_s l_s exp(m_s - m*), out = sum_{live s} acc_s exp(m_s - m*) / l*.
// Metadata is contiguous per (t, head) across segments, and masked-out segments (v.z == 0) skip reading partials.
template <int HEADS>
static __global__ void __launch_bounds__(128, 2) mla_merge(
        const float * __restrict__ partials, const float * __restrict__ meta, float * __restrict__ dst,
        block_q8_1  * __restrict__ v_q8,
        const int n_q, const int n_seg, const int64_t nbd1, const int64_t nbd2) {
    const int t    = blockIdx.x;
    const int head = blockIdx.y;

    __shared__ float s_w[64];
    __shared__ int   s_idx[64];
    __shared__ float s_inv;
    __shared__ int   s_nact;

    if (threadIdx.x == 0) {
        const float4 * mrow = (const float4 *) meta + (int64_t(t)*HEADS + head)*n_seg;
        float m = -FLT_MAX/2.0f, l = 0.0f;
        for (int s = 0; s < n_seg; ++s) {
            const float4 v = mrow[s];
            const float m_s = v.x;
            const float l_s = v.y;
            if (m_s > m) {
                l = l*mla_exp(m - m_s) + l_s;
                m = m_s;
            } else {
                l += l_s*mla_exp(m_s - m);
            }
        }
        int nact = 0;
        for (int s = 0; s < n_seg; ++s) {
            const float4 v = mrow[s];
            if (v.z != 0.0f) {
                s_idx[nact] = s;
                s_w[nact]   = mla_exp(v.x - m);
                ++nact;
            }
        }
        s_nact = nact;
        s_inv  = l > 0.0f ? 1.0f/l : 0.0f;
    }
    __syncthreads();

    const int   nact = s_nact;
    const float inv  = s_inv;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 * base = (const float4 *) (partials + (int64_t(t)*n_seg*HEADS + head)*kMlaDv) + threadIdx.x;
    const int64_t seg_stride = (int64_t) HEADS * (kMlaDv / 4);
    for (int k = 0; k < nact; ++k) {
        const float  w = s_w[k];
        const float4 p = base[s_idx[k]*seg_stride];
        acc.x += p.x*w;
        acc.y += p.y*w;
        acc.z += p.z*w;
        acc.w += p.w*w;
    }
    acc.x *= inv; acc.y *= inv; acc.z *= inv; acc.w *= inv;
    float * out = dst + int64_t(t)*nbd2 + int64_t(head)*nbd1 + 4*threadIdx.x;
    if (((uintptr_t) out & 15) == 0) {
        *(float4 *) out = acc;
    } else {
        out[0] = acc.x; out[1] = acc.y; out[2] = acc.z; out[3] = acc.w;
    }
    if (v_q8) {
        // 8 consecutive threads own 32 consecutive elements = 1 block_q8_1; written in wv_b's [head, token, 512] layout
        const int lane8 = threadIdx.x & 7;
        const int blk   = threadIdx.x >> 3;
        float amax = fmaxf(fmaxf(fabsf(acc.x), fabsf(acc.y)), fmaxf(fabsf(acc.z), fabsf(acc.w)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, 4, 32));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, 2, 32));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, 1, 32));
        const float d = amax / 127.0f;
        int8_t qs[4];
        qs[0] = amax == 0.0f ? 0 : (int8_t) roundf(acc.x / d);
        qs[1] = amax == 0.0f ? 0 : (int8_t) roundf(acc.y / d);
        qs[2] = amax == 0.0f ? 0 : (int8_t) roundf(acc.z / d);
        qs[3] = amax == 0.0f ? 0 : (int8_t) roundf(acc.w / d);
        int sumq = (int) qs[0] + (int) qs[1] + (int) qs[2] + (int) qs[3];
        sumq += __shfl_xor_sync(0xFFFFFFFF, sumq, 4, 32);
        sumq += __shfl_xor_sync(0xFFFFFFFF, sumq, 2, 32);
        sumq += __shfl_xor_sync(0xFFFFFFFF, sumq, 1, 32);
        block_q8_1 * b = v_q8 + ((int64_t) head * n_q + t) * (kMlaDv / QK8_1) + blk;
        *(int32_t *) (b->qs + 4 * lane8) = *(const int32_t *) qs;
        if (lane8 == 0) {
            b->ds = make_half2(d, d * sumq);
        }
    }
}

} // namespace

// the gate, per device: the scheduler asks supports_op before it picks a backend, so the same predicate has to answer
// there (a list call has no dense fallback)
static bool fa_mla64_fits_cc(int cc, const ggml_tensor * dst) {
    static const int mla64_env = getenv("GGML_CUDA_FA_MLA64") ? (ggml_env_flag("GGML_CUDA_FA_MLA64", false) ? 1 : 0) : -1;
    const bool enabled = mla64_env >= 0 ? mla64_env != 0 : (GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4(cc));
    if (!enabled) {
        return false;
    }
    if (!(GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_RDNA3(cc))) {
        return false;
    }
    // Keep one query on MMA. DFly2 acceptance depends on MMA numerics.
    int min_q = ggml_get_op_params_i32(dst, 9);
    if (min_q <= 0) {
        min_q = GGML_CUDA_CC_IS_RDNA3_5(cc) ? 1 : 2;
    }
    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);
    if (n_kv_max < 0) {
        return false;
    }
    const bool sparse = n_kv_max > 0;
    // with a selection bound the walk is the list, not the cache: with the split MLA64 walk, parallelized
    // hy4_cell_list, and fused Q/V side copies, the list kernel beats MMA at every cache length from 1 query up
    // (including the 1-token MTP draft steps).
    int sparse_min_q = ggml_get_op_params_i32(dst, 10);
    if (sparse_min_q <= 0) {
        sparse_min_q = 1;
    }
    const int sparse_ratio = ggml_get_op_params_i32(dst, 11);
    // KV streaming: the cache's rows past the card-resident prefix live in host memory, so there is no dense
    // fallback (it would copy the whole view) and the list walk is the only path, at any row count
    const ggml_tensor * stream = dst->src[6];
    const bool streamed = stream != nullptr;
    const int64_t n_q = dst->src[0]->ne[1];
    if (streamed) {
        if (!sparse) {
            return false;
        }
        if (n_q < 1) {
            return false;
        }
    } else if (sparse && n_q <= 8) {
        if (n_q < sparse_min_q) {
            return false;
        }
        if (dst->src[1]->ne[1] < (int64_t) sparse_ratio*n_kv_max) {
            return false;
        }
    } else if (n_q < min_q) {
        return false;
    }
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    const ggml_tensor * list = dst->src[5];   // a prebuilt compact cell list
    const ggml_tensor * lookup = dst->src[7];
    int32_t stream_first = 0;
    int64_t host_stride = 0;
    memcpy(&host_stride, dst->op_params + 8, sizeof(host_stride));
    if (streamed) {
        stream_first = ggml_get_op_params_i32(dst, 5);
        if (lookup == nullptr || lookup->type != GGML_TYPE_I32 || lookup->ne[0] < stream_first ||
                stream->type != dst->src[1]->type || stream->ne[0] != dst->src[1]->ne[0] ||
                stream->nb[1] != dst->src[1]->nb[1] || host_stride != dst->src[1]->nb[1]) {
            return false;
        }
    }

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) { return false; }
    // the mask is optional with a prebuilt list: every listed key is visible, so its bias is zero
    const bool mask_ok = list != nullptr ? mask == nullptr :
        (mask != nullptr && mask->type == GGML_TYPE_F16 && mask->ne[0] == K->ne[1] &&
         mask->ne[1] >= Q->ne[1] && mask->ne[2] == 1 && mask->ne[3] == 1);
    const bool list_ok = list == nullptr ||
        (n_kv_max > 0 && list->type == GGML_TYPE_I32 && list->ne[0] >= 2 && list->ne[2] == 1 && list->ne[3] == 1 &&
         (list->ne[1] == 1 || list->ne[1] == Q->ne[1]));
    if (Q->type != GGML_TYPE_F32 ||
            (K->type != GGML_TYPE_F16 && K->type != GGML_TYPE_Q8_0) ||
            V->type != K->type || dst->type != GGML_TYPE_F32 || !mask_ok || !list_ok ||
            Q->ne[0] != kMlaDk || K->ne[0] != kMlaDk || V->ne[0] != kMlaDv ||
            (Q->ne[2] != 32 && Q->ne[2] != 64) || K->ne[2] != 1 || V->ne[2] != 1 ||
            Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1 || K->ne[1] == 0 ||
            (sinks != nullptr && (sinks->type != GGML_TYPE_F32 || sinks->ne[0] != Q->ne[2]))) {
        return false;
    }
    // V must share K's rows: PV reads the first 512 halves of the staged key row.
    const bool v_is_k = V->data == K->data && (V->view_src == nullptr || V->view_src == K->view_src || V->view_src == K);
    if (!v_is_k || V->nb[1] != K->nb[1]) { return false; }
    // Q is either a contiguous [576, tokens, heads] tensor (head-major) or the model's permuted view of
    // [576, heads, tokens] (token-major); the staging kernel takes both strides
    const bool q_layout_ok = Q->nb[0] == sizeof(float) &&
        ((Q->nb[2] == kMlaDk*sizeof(float) && Q->nb[1] == (int64_t) Q->ne[2]*Q->nb[2]) ||
         (Q->nb[1] == kMlaDk*sizeof(float) && Q->nb[2] == (int64_t) Q->ne[1]*Q->nb[1]));
    const bool final_ok = q_layout_ok && K->nb[0] == ggml_type_size(K->type) &&
        V->nb[0] == ggml_type_size(V->type) &&
        K->nb[1] == ggml_row_size(K->type, kMlaDk) && V->nb[1] == K->nb[1] &&
        (mask == nullptr || (mask->nb[0] == sizeof(half) && (uintptr_t) mask->data % 16 == 0)) &&
        (list == nullptr || (list->nb[0] == sizeof(int32_t) && (uintptr_t) list->data % 4 == 0)) &&
        dst->nb[0] == sizeof(float) && dst->nb[1] == kMlaDv*sizeof(float) &&
        dst->ne[0] == kMlaDv && dst->ne[1] == Q->ne[2] && dst->ne[2] == Q->ne[1] &&
        (uintptr_t) Q->data % 16 == 0 && (uintptr_t) K->data % 16 == 0 &&
        (!streamed || ((uintptr_t) stream->data % 16 == 0 && (uintptr_t) lookup->data % 4 == 0)) &&
        (uintptr_t) dst->data % 16 == 0;
    return final_ok;
}

static bool fa_mla64_fits(ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    return fa_mla64_fits_cc(ggml_cuda_info().devices[ctx.device].cc, dst);
}

static bool ggml_cuda_flash_attn_ext_mla64(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!fa_mla64_fits(ctx, dst)) {
        return false;
    }
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    const ggml_tensor * list = dst->src[5];
    const ggml_tensor * stream = dst->src[6];
    const ggml_tensor * lookup = dst->src[7];
    const float scale = *(const float *) dst->op_params;
    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);
    const bool sparse = n_kv_max > 0;
    const int32_t stream_first = stream ? ggml_get_op_params_i32(dst, 5) : 0;
    uintptr_t host_ptr = 0;
    memcpy(&host_ptr, dst->op_params + 6, sizeof(host_ptr));
    const int n_q = (int) Q->ne[1];
    const int heads = (int) Q->ne[2];

    const int64_t q_nelem = (int64_t) n_q * heads * kMlaDk;
    ggml_cuda_pool_alloc<half> q16_pool(ctx.pool());
    const half * q16_ptr = nullptr;
    if (ctx.mla_q16_buf != nullptr && ctx.mla_q16_src == Q->data && ctx.mla_q16_nelem == q_nelem &&
            Q->nb[2] == kMlaDk*sizeof(float) && Q->nb[1] == (size_t) heads*kMlaDk*sizeof(float)) {
        q16_ptr = ctx.mla_q16_buf;
        ctx.mla_q16_src = nullptr;
    } else {
        q16_pool.alloc((size_t) q_nelem);
        const dim3 q_blocks(n_q*heads, 1, 1);
        const auto q_launch = ggml_cuda_kernel_launch_params(q_blocks, dim3(128, 1, 1), 0, ctx.stream());
        ggml_cuda_kernel_launch(mla_q_to_f16, q_launch, (const float *) Q->data, q16_pool.ptr, scale, heads,
            Q->nb[1], Q->nb[2], (int64_t) heads*kMlaDk, (int64_t) kMlaDk);
        q16_ptr = q16_pool.ptr;
    }

    // the graph's list is already compact; otherwise the sparse mask is compacted per call
    const int list_cap = list ? (int) list->ne[0] - 1 : (int) std::min<int64_t>(n_kv_max, K->ne[1]);
    const int list_stride = list ? (int) (list->nb[1]/sizeof(int32_t)) : list_cap + 1;
    ggml_cuda_pool_alloc<int32_t> lists(ctx.pool());
    const int32_t * lists_ptr = nullptr;
    if (list) {
        lists_ptr = (const int32_t *) list->data;
    } else if (sparse) {
        lists.alloc(size_t(n_q)*(list_cap + 1));
        ggml_cuda_flash_attn_ext_compact_mask(mask, lists.ptr, list_cap, 1, ctx.stream());
        lists_ptr = lists.ptr;
    }

    const int64_t nb31 = mask ? mask->nb[1]/sizeof(half) : 0;
    const char                * k_stream = stream ? (const char *) stream->data : nullptr;
    const int32_t             * k_lookup = lookup ? (const int32_t *) lookup->data : nullptr;
    const char                * k_host   = stream ? (const char *) host_ptr : nullptr;
    const bool                  k_q8     = K->type == GGML_TYPE_Q8_0;

    // one block per query per segment: a decode or verify batch (1-16 queries) is cut so the blocks fill the GPU,
    // two 16-key tiles per segment at least; a prefill batch has queries enough and keeps the single-block walk
    const int split_max = 64;
    const int n_walk = list || sparse ? list_cap : (int) K->ne[1];
    const int n_tiles_max = std::max(1, (n_walk + kMlaKeys - 1)/kMlaKeys);
    int n_seg = 1;
    if (split_max > 0 && n_q <= 16) {
        n_seg = std::max(1, std::min({ split_max, std::min(32, split_max/n_q), (n_tiles_max + 1)/2 }));
    }
    const size_t n_acc  = size_t(n_q)*n_seg*heads*kMlaDv;
    const size_t n_meta = size_t(n_q)*heads*n_seg*4;
    ggml_cuda_pool_alloc<float> part(ctx.pool(), n_seg > 1 ? n_acc + n_meta : 0);
    float * meta_ptr = n_seg > 1 ? part.ptr + n_acc : nullptr;
    const auto launch = ggml_cuda_kernel_launch_params(dim3(n_q, n_seg, 1), dim3(heads*8, 1, 1), 0, ctx.stream());
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (GGML_CUDA_CC_IS_RDNA3(cc)) {
        half * dst16 = nullptr;
        if (n_seg == 1 && ctx.attn16_buf != nullptr && ctx.attn16_src == dst->data &&
                ctx.attn16_nelem == ggml_nelements(dst)) {
            dst16 = ctx.attn16_buf;
        }
        if (heads == 64) {
            if (k_q8) {
                ggml_cuda_kernel_launch(flash_attn_mla64_r3<64, true>, launch, q16_ptr, (const char *) K->data,
                    mask ? (const half *) mask->data : nullptr, lists_ptr, sinks ? (const float *) sinks->data : nullptr,
                    (float *) dst->data, dst16, scale, (int) K->ne[1], list_stride, sparse,
                    K->nb[1], nb31, dst->nb[1]/sizeof(float), dst->nb[2]/sizeof(float),
                    k_stream, k_lookup, stream_first, k_host, n_seg, part.ptr, meta_ptr);
            } else {
                ggml_cuda_kernel_launch(flash_attn_mla64_r3<64, false>, launch, q16_ptr, (const char *) K->data,
                    mask ? (const half *) mask->data : nullptr, lists_ptr, sinks ? (const float *) sinks->data : nullptr,
                    (float *) dst->data, dst16, scale, (int) K->ne[1], list_stride, sparse,
                    K->nb[1], nb31, dst->nb[1]/sizeof(float), dst->nb[2]/sizeof(float),
                    k_stream, k_lookup, stream_first, k_host, n_seg, part.ptr, meta_ptr);
            }
        } else {
            if (k_q8) {
                ggml_cuda_kernel_launch(flash_attn_mla64_r3<32, true>, launch, q16_ptr, (const char *) K->data,
                    mask ? (const half *) mask->data : nullptr, lists_ptr, sinks ? (const float *) sinks->data : nullptr,
                    (float *) dst->data, dst16, scale, (int) K->ne[1], list_stride, sparse,
                    K->nb[1], nb31, dst->nb[1]/sizeof(float), dst->nb[2]/sizeof(float),
                    k_stream, k_lookup, stream_first, k_host, n_seg, part.ptr, meta_ptr);
            } else {
                ggml_cuda_kernel_launch(flash_attn_mla64_r3<32, false>, launch, q16_ptr, (const char *) K->data,
                    mask ? (const half *) mask->data : nullptr, lists_ptr, sinks ? (const float *) sinks->data : nullptr,
                    (float *) dst->data, dst16, scale, (int) K->ne[1], list_stride, sparse,
                    K->nb[1], nb31, dst->nb[1]/sizeof(float), dst->nb[2]/sizeof(float),
                    k_stream, k_lookup, stream_first, k_host, n_seg, part.ptr, meta_ptr);
            }
        }
        if (n_seg > 1) {
            block_q8_1 * v_q8 = nullptr;
            if (n_q <= 8 && ctx.q8_arena != nullptr &&
                    dst->nb[1] == kMlaDv * sizeof(float) && dst->nb[2] == (size_t) heads * kMlaDv * sizeof(float)) {
                const size_t bytes = (size_t) (kMlaDv / QK8_1) * n_q * heads * sizeof(block_q8_1);
                const size_t off   = (ctx.q8_arena_used + 255) & ~(size_t) 255;
                if (off + bytes <= ctx.q8_arena_size) {
                    ctx.q8_arena_used = off + bytes;
                    v_q8 = (block_q8_1 *) (ctx.q8_arena + off);
                    ctx.mla_v_q8_ptr = (const char *) v_q8;
                    ctx.mla_v_q8_src = dst;
                    ctx.mla_v_q8_ne1 = n_q;
                    ctx.mla_v_q8_ne2 = heads;
                }
            }
            const auto merge = ggml_cuda_kernel_launch_params(dim3(n_q, heads, 1), dim3(128, 1, 1), 0, ctx.stream());
            if (heads == 64) {
                ggml_cuda_kernel_launch(mla_merge<64>, merge, part.ptr, meta_ptr, (float *) dst->data, v_q8, n_q, n_seg,
                    dst->nb[1]/sizeof(float), dst->nb[2]/sizeof(float));
            } else {
                ggml_cuda_kernel_launch(mla_merge<32>, merge, part.ptr, meta_ptr, (float *) dst->data, v_q8, n_q, n_seg,
                    dst->nb[1]/sizeof(float), dst->nb[2]/sizeof(float));
            }
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
    if (heads == 64) {
        if (k_q8) {
            ggml_cuda_kernel_launch(flash_attn_mla64<64, true>, launch, q16_ptr, (const char *) K->data,
                mask ? (const half *) mask->data : nullptr, lists_ptr, sinks ? (const float *) sinks->data : nullptr,
                (float *) dst->data, scale, (int) K->ne[1], list_stride, sparse,
                K->nb[1], nb31, dst->nb[1]/sizeof(float), dst->nb[2]/sizeof(float),
                k_stream, k_lookup, stream_first, k_host, n_seg, part.ptr, meta_ptr);
        } else {
            ggml_cuda_kernel_launch(flash_attn_mla64<64, false>, launch, q16_ptr, (const char *) K->data,
                mask ? (const half *) mask->data : nullptr, lists_ptr, sinks ? (const float *) sinks->data : nullptr,
                (float *) dst->data, scale, (int) K->ne[1], list_stride, sparse,
                K->nb[1], nb31, dst->nb[1]/sizeof(float), dst->nb[2]/sizeof(float),
                k_stream, k_lookup, stream_first, k_host, n_seg, part.ptr, meta_ptr);
        }
    } else {
        if (k_q8) {
            ggml_cuda_kernel_launch(flash_attn_mla64<32, true>, launch, q16_ptr, (const char *) K->data,
                mask ? (const half *) mask->data : nullptr, lists_ptr, sinks ? (const float *) sinks->data : nullptr,
                (float *) dst->data, scale, (int) K->ne[1], list_stride, sparse,
                K->nb[1], nb31, dst->nb[1]/sizeof(float), dst->nb[2]/sizeof(float),
                k_stream, k_lookup, stream_first, k_host, n_seg, part.ptr, meta_ptr);
        } else {
            ggml_cuda_kernel_launch(flash_attn_mla64<32, false>, launch, q16_ptr, (const char *) K->data,
                mask ? (const half *) mask->data : nullptr, lists_ptr, sinks ? (const float *) sinks->data : nullptr,
                (float *) dst->data, scale, (int) K->ne[1], list_stride, sparse,
                K->nb[1], nb31, dst->nb[1]/sizeof(float), dst->nb[2]/sizeof(float),
                k_stream, k_lookup, stream_first, k_host, n_seg, part.ptr, meta_ptr);
        }
    }
    if (n_seg > 1) {
        block_q8_1 * v_q8 = nullptr;
        if (n_q <= 8 && ctx.q8_arena != nullptr &&
                dst->nb[1] == kMlaDv * sizeof(float) && dst->nb[2] == (size_t) heads * kMlaDv * sizeof(float)) {
            const size_t bytes = (size_t) (kMlaDv / QK8_1) * n_q * heads * sizeof(block_q8_1);
            const size_t off   = (ctx.q8_arena_used + 255) & ~(size_t) 255;
            if (off + bytes <= ctx.q8_arena_size) {
                ctx.q8_arena_used = off + bytes;
                v_q8 = (block_q8_1 *) (ctx.q8_arena + off);
                ctx.mla_v_q8_ptr = (const char *) v_q8;
                ctx.mla_v_q8_src = dst;
                ctx.mla_v_q8_ne1 = n_q;
                ctx.mla_v_q8_ne2 = heads;
            }
        }
        const auto merge = ggml_cuda_kernel_launch_params(dim3(n_q, heads, 1), dim3(128, 1, 1), 0, ctx.stream());
        if (heads == 64) {
            ggml_cuda_kernel_launch(mla_merge<64>, merge, part.ptr, meta_ptr, (float *) dst->data, v_q8, n_q, n_seg,
                dst->nb[1]/sizeof(float), dst->nb[2]/sizeof(float));
        } else {
            ggml_cuda_kernel_launch(mla_merge<32>, merge, part.ptr, meta_ptr, (float *) dst->data, v_q8, n_q, n_seg,
                dst->nb[1]/sizeof(float), dst->nb[2]/sizeof(float));
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_flash_attn_ext_mla64_fits(ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    return fa_mla64_fits(ctx, dst);
}
#else
bool ggml_cuda_flash_attn_ext_mla64_fits(ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    GGML_UNUSED_VARS(ctx, dst);
    return false;
}
#endif // defined(GGML_USE_HIP)

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
__launch_bounds__(256, 1)
static __global__ void flash_attn_mask_to_sparse_indices(
        const half * mask_ptr, int32_t * indices_ptr, const int ne30, const int n_kv_max,
        const int64_t s31, const int64_t s33) {
    ggml_cuda_pdl_sync();

    constexpr int values_per_lane = 8;
    const int tid      = threadIdx.x;
    const int warp     = tid / WARP_SIZE;
    const int lane     = tid % WARP_SIZE;
    const int sequence = blockIdx.y;
    const int query    = blockIdx.x;

    const half * mask = mask_ptr + sequence*s33 + query*s31;
    // row layout: [count, entries..., -1 padding], capacity n_kv_max + 1 (see the HIP kernel below)
    int32_t * indices = indices_ptr + (int64_t(sequence)*gridDim.x + query)*(n_kv_max + 1) + 1;

    __shared__ int warp_offsets[256/WARP_SIZE];
    __shared__ int row_count;
    __shared__ int chunk_count;

    if (tid == 0) {
        row_count = 0;
    }
    __syncthreads();

    for (int i0 = 0; i0 < ne30; i0 += blockDim.x*values_per_lane) {
        uint32_t selected_warp[values_per_lane];
        int warp_count = 0;
#pragma unroll
        for (int item = 0; item < values_per_lane; ++item) {
            const int i = i0 + (warp*values_per_lane + item)*WARP_SIZE + lane;
            const bool selected = i < ne30 && isfinite(__half2float(mask[i]));
            selected_warp[item] = __ballot_sync(0xFFFFFFFF, selected);
            warp_count += __popc(selected_warp[item]);
        }

        if (lane == 0) {
            warp_offsets[warp] = warp_count;
        }
        __syncthreads();

        if (tid == 0) {
            int offset = 0;
#pragma unroll
            for (int iw = 0; iw < 256/WARP_SIZE; ++iw) {
                const int count = warp_offsets[iw];
                warp_offsets[iw] = offset;
                offset += count;
            }
            chunk_count = offset;
        }
        __syncthreads();

        const uint32_t lane_mask = lane == 0 ? 0 : (1u << lane) - 1;
        int warp_item_offset = 0;
#pragma unroll
        for (int item = 0; item < values_per_lane; ++item) {
            const int i = i0 + (warp*values_per_lane + item)*WARP_SIZE + lane;
            const int dst = row_count + warp_offsets[warp] + warp_item_offset + __popc(selected_warp[item] & lane_mask);
            if ((selected_warp[item] & (uint32_t(1) << lane)) && dst < n_kv_max) {
                indices[dst] = i;
            }
            warp_item_offset += __popc(selected_warp[item]);
        }
        __syncthreads();

        if (tid == 0) {
            row_count += chunk_count;
        }
        __syncthreads();
    }

    const int count = row_count;
    for (int i = count + tid; i < n_kv_max; i += blockDim.x) {
        indices[i] = -1;
    }
    if (tid == 0) {
        indices[-1] = min(count, n_kv_max);
    }
    __syncthreads();

    // the dependent grid reads indices, signal once the row is complete
    ggml_cuda_pdl_lc();
}
#else
// halo-hybrid: a warp-size-agnostic compaction for HIP (RDNA runs wave32, CDNA wave64; no __ballot_sync).
// One block per mask row; each thread takes ITEMS consecutive entries per chunk, the block prefix-sums the
// per-thread counts through shared memory, and every selected entry is written at its rank. Same output
// as the ballot version: the finite entries' positions in row order, then -1 up to n_kv_max.
// group > 1: one index list per GROUP of consecutive query rows, the union of their finite columns (the
// kernel's ncols1 queries of a tile share the gathered K/V tile and each keeps its own mask values), list
// layout [count, entries..., -1 padding] with capacity cap + 1 (cap = min(group*n_kv_max, n_kv)), one list per
// group: list g of sequence s at (s*gridDim.x + g)*(cap + 1).
__launch_bounds__(256, 1)
static __global__ void flash_attn_mask_to_sparse_indices(
        const half * mask_ptr, int32_t * indices_ptr, const int ne30, const int cap, const int group, const int ne31,
        const int64_t s31, const int64_t s33) {
    constexpr int NT    = 256;
    constexpr int ITEMS = 8;
    const int tid      = threadIdx.x;
    const int sequence = blockIdx.y;
    const int query0   = blockIdx.x * group;
    const int nrows    = min(group, ne31 - query0);

    const half * mask = mask_ptr + sequence*s33 + int64_t(query0)*s31;
    int32_t * indices = indices_ptr + (int64_t(sequence)*gridDim.x + blockIdx.x)*(cap + 1) + 1;
    // the ITEMS halves of a thread are one aligned 16-byte load per row when the layout allows it (the group
    // walks group x n_kv halves: 16 rows x 32K cells for Qwen3.8's QSA prefill)
    const bool vec16 = (reinterpret_cast<uintptr_t>(mask_ptr) % 16 == 0) && s31 % ITEMS == 0 && s33 % ITEMS == 0 && ne30 % ITEMS == 0;

    constexpr int NWARPS = NT / WARP_SIZE;
    __shared__ int warp_sums[NWARPS];
    __shared__ int row_count;
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    if (tid == 0) {
        row_count = 0;
    }
    __syncthreads();

    auto h_is_finite = [](half h) -> bool {
        return (__half_as_ushort(h) & 0x7C00u) != 0x7C00u;
    };

    for (int i0 = 0; i0 < ne30; i0 += NT*ITEMS) {
        bool sel[ITEMS];
        int  my_count = 0;
#pragma unroll
        for (int item = 0; item < ITEMS; ++item) {
            sel[item] = false;
        }
        if (vec16) {
            const int i = i0 + tid*ITEMS;
            if (i < ne30) {
                for (int r = 0; r < nrows; ++r) {
                    half tmp[ITEMS];
                    ggml_cuda_memcpy_1<sizeof(tmp)>(tmp, mask + int64_t(r)*s31 + i);
#pragma unroll
                    for (int item = 0; item < ITEMS; ++item) {
                        sel[item] = sel[item] || h_is_finite(tmp[item]);
                    }
                }
            }
        } else {
#pragma unroll
            for (int item = 0; item < ITEMS; ++item) {
                const int i = i0 + tid*ITEMS + item;
                if (i < ne30) {
                    for (int r = 0; r < nrows; ++r) {
                        sel[item] = sel[item] || h_is_finite(mask[int64_t(r)*s31 + i]);
                    }
                }
            }
        }
#pragma unroll
        for (int item = 0; item < ITEMS; ++item) {
            my_count += sel[item] ? 1 : 0;
        }
        // 2-barrier warp-shuffle exclusive scan over NT counts
        const int v = warp_prefix_inclusive_sum<int>(my_count);
        if (lane == WARP_SIZE - 1) {
            warp_sums[warp] = v;
        }
        __syncthreads();
        if (warp == 0) {
            const int w = lane < NWARPS ? warp_sums[lane] : 0;
            const int ws = warp_prefix_inclusive_sum<int>(w);
            if (lane < NWARPS) {
                warp_sums[lane] = ws;
            }
        }
        __syncthreads();
        const int warp_off = warp > 0 ? warp_sums[warp - 1] : 0;
        const int my_off = row_count + warp_off + v - my_count;
        int rank = my_off;
#pragma unroll
        for (int item = 0; item < ITEMS; ++item) {
            if (sel[item]) {
                if (rank < cap) {
                    indices[rank] = i0 + tid*ITEMS + item;
                }
                rank++;
            }
        }
        __syncthreads();
        if (tid == 0) {
            row_count += warp_sums[NWARPS - 1];
        }
        __syncthreads();
    }
    const int count = row_count;
    for (int i = count + tid; i < cap; i += NT) {
        indices[i] = -1;
    }
    if (tid == 0) {
        indices[-1] = min(count, cap);
    }
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

void ggml_cuda_flash_attn_ext_compact_mask(
        const ggml_tensor * mask, int32_t * indices, int32_t cap, int group, cudaStream_t stream) {
#if defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(mask, indices, cap, group, stream);
    GGML_ABORT("sparse flash attention is not supported on MUSA");
#else
    const int64_t s31 = mask->nb[1] / sizeof(half);
    const int64_t s33 = mask->nb[3] / sizeof(half);
    const dim3 block_dim(256, 1, 1);
#if defined(GGML_USE_HIP)
    const dim3 blocks_num((mask->ne[1] + group - 1) / group, mask->ne[3], 1);
    const ggml_cuda_kernel_launch_params launch_params(blocks_num, block_dim, 0, stream);
    ggml_cuda_kernel_launch(flash_attn_mask_to_sparse_indices, launch_params,
        (const half *) mask->data, indices, int(mask->ne[0]), cap, group, int(mask->ne[1]), s31, s33);
    // debug (with GGML_CUDA_DISABLE_GRAPHS=1): GGML_CUDA_FA_UNION_STATS=1 prints the mean / max list length per call
    static const bool union_stats = ggml_env_flag("GGML_CUDA_FA_UNION_STATS", false);
    if (union_stats) {
        const int64_t n_lists = int64_t(blocks_num.x) * blocks_num.y;
        std::vector<int32_t> h(n_lists * (int64_t(cap) + 1));
        CUDA_CHECK(cudaMemcpyAsync(h.data(), indices, h.size()*sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        double sum = 0; int mx = 0;
        for (int64_t l = 0; l < n_lists; ++l) { const int c = h[l*(int64_t(cap) + 1)]; sum += c; mx = std::max(mx, c); }
        GGML_LOG_WARN("fa-union: n_kv %lld rows %lld group %d cap %d: mean %.0f max %d\n", (long long) mask->ne[0],
            (long long) mask->ne[1], group, cap, sum / n_lists, mx);
    }
#else
    GGML_ASSERT(group == 1);
    const dim3 blocks_num(mask->ne[1], mask->ne[3], 1);
    const ggml_cuda_kernel_launch_params launch_params(blocks_num, block_dim, 0, stream);
    ggml_cuda_kernel_launch(flash_attn_mask_to_sparse_indices, launch_params,
        (const half *) mask->data, indices, int(mask->ne[0]), cap, s31, s33);
#endif // defined(GGML_USE_HIP)
    CUDA_CHECK(cudaGetLastError());
#endif // !defined(GGML_USE_MUSA)
}

bool ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(ctx, dst);
    return false;
#else
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * mask = dst->src[3];
    const int cc = ggml_cuda_info().devices[ctx.device].cc;

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);
    // halo-hybrid: RDNA (WMMA) parts too - GLM-5.3-Flash's DSA layers select 2051 of the cache's cells per
    // query and otherwise walk the whole context under a mask (GGML_CUDA_FA_NO_SPARSE=1 restores that)
    static const bool no_sparse = ggml_env_flag("GGML_CUDA_FA_NO_SPARSE", false);
    const bool amd = !no_sparse && amd_wmma_available(cc);
    const bool arch_ok = (GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc)) || amd;
    // RDNA, measured on gfx1201 / gfx1151 at DKQ = DV = 512, 64 heads, bound 2052 (GGML_CUDA_FA_SPARSE_MIN_RATIO
    // overrides): the one-query-column sparse tile costs ~3x a 32-column dense tile, so the sparse walk of 33
    // tiles per query pays off only once the dense walk is long enough; the 3-token verify batch gains from 2x
    // the bound on both parts
    // after the upstream sync (#28102's tuning): the sparse walk is ~flat at 25-28 ms (gfx1201) / 99-120 ms (gfx1151)
    // per 1024 queries while dense grows with the context, break-even ~8K on gfx1201 and ~14K on gfx1151
    // with two blocks per WGP for the 16-column tile and 32 heads per tile (fattn-mma-f16.cuh): 19-21 ms (gfx1201)
    // / 76-78 ms (gfx1151) per 1024 queries against a dense walk of 2.8 / 7.7 ms per 1K of context, break-even
    // ~6.7K (ratio 3.3) on gfx1201 and ~10K (ratio 4.9) on gfx1151
    // (the env value is read once; the per-architecture default is resolved per call, so a card and the APU in one
    //  process each get their own)
    static const int64_t amd_pp_ratio_env = ggml_env_int("GGML_CUDA_FA_SPARSE_MIN_RATIO", -1);
    const int64_t amd_pp_ratio = amd_pp_ratio_env >= 0 ? amd_pp_ratio_env : (GGML_CUDA_CC_IS_RDNA4(cc) ? 3 : 5);
    const int64_t min_ratio = amd && Q->ne[1] > 8 ? amd_pp_ratio : 2;
    // halo-hybrid: Qwen3.8's QSA layers (D = 256, GQA 12, 2051 cells of top-k per query): only prefill-width
    // batches, whose 16-query tiles walk the union of their selections (fattn-mma-f16.cuh, (256, 256, 16, 4));
    // decode keeps the dense walk (and the graph's gather path). GGML_CUDA_FA_SPARSE_D256=0 disables it
    if (K->ne[0] == 256 && dst->src[2]->ne[0] == 256) {
        static const bool d256 = ggml_env_flag("GGML_CUDA_FA_SPARSE_D256", true);
        static const int64_t d256_ratio = ggml_env_int("GGML_CUDA_FA_SPARSE_D256_MIN_RATIO", 4);
        // WMMA cards only (RDNA2 has its own walk in the tile kernel). On RDNA3 (gfx1101, RX 7800 XT) a 2560-query
        // batch against 28K of context takes 38.5 ms sparse vs 97 ms dense; at 8K the gate keeps it dense
        const bool d256_arch = GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc);
        return d256 && amd && d256_arch && Q->ne[1] >= 64 && (Q->ne[2] / K->ne[2]) % 4 == 0 &&
            mask != nullptr && n_kv_max > 0 && max_bias == 0.0f && logit_softcap == 0.0f &&
            mask->ne[0] == K->ne[1] && mask->ne[1] >= Q->ne[1] && mask->ne[2] == 1 &&
            K->ne[1] >= d256_ratio*n_kv_max;
    }
    // the sparse variants with device code on RDNA are (512, 512, 1, 16), (512, 512, 2, 16) and (512, 512, 1, 32)
    if (amd && !(K->ne[0] == 512 && dst->src[2]->ne[0] == 512 && (Q->ne[2] / K->ne[2]) % 16 == 0)) {
        return false;
    }
    return arch_ok &&
        mask != nullptr && n_kv_max > 0 && max_bias == 0.0f && logit_softcap == 0.0f &&
        mask->ne[0] == K->ne[1] && mask->ne[1] >= Q->ne[1] && mask->ne[2] == 1 &&
        K->ne[1] >= std::max<int64_t>(4096, min_ratio*n_kv_max);
#endif // !defined(GGML_USE_MUSA)
}

template <int DKQ, int DV, int ncols2>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * Q = dst->src[0];

#if !defined(GGML_USE_MUSA)
    if constexpr (ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 1, ncols2)) {
        if (ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(ctx, dst)) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 1, ncols2>(ctx, dst);
            return;
        }
    }
#endif // !defined(GGML_USE_MUSA)

    if constexpr (ncols2 <= 8) {
        if (turing_mma_available(cc) && Q->ne[1] <= 8/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 8/ncols2, ncols2>(ctx, dst);
            return;
        }
    }

    if constexpr (ncols2 <= 16) {
        if (Q->ne[1] <= 16/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 16/ncols2, ncols2>(ctx, dst);
            return;
        }
    }

    if (Q->ne[1] <= 32/ncols2 || (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_TURING) ||
            (GGML_CUDA_CC_IS_AMD(cc) && DKQ > 256)) {
        ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 32/ncols2, ncols2>(ctx, dst);
        return;
    }

    ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 64/ncols2, ncols2>(ctx, dst);
}

template <int DKQ, int DV>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // Edge cases like no mask, ALiBi, unpadded K/V, or misaligned addresses for large data transfers
    //     are put into the template specialization without GQA optimizations.
    bool use_gqa_opt = mask && max_bias == 0.0f && K->ne[1] % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                use_gqa_opt = false;
                break;
            }
        }
    }

    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
    const int gqa_ratio = Q->ne[2] / K->ne[2];

#if defined(GGML_USE_HIP)
    // halo-hybrid: the RDNA WMMA kernel needs 16 columns per tile, and the sparse variant has one query column,
    // so a sparse DKQ=512 call takes the 16-head variant (GLM-5.3-Flash: 64 query heads over one MLA head)
    if constexpr (DKQ == 512 && DV == 512) {
        if (use_gqa_opt && gqa_ratio % 16 == 0 && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(ctx, dst)) {
            // prefill: two consecutive queries share one gathered tile (the union of their selections, 32
            // columns = the tuned config); decode and the verify batch keep the one-query variant
            static const bool pairs = ggml_env_flag("GGML_CUDA_FA_SPARSE_PAIRS", true);
            // 32 heads of one query per tile (GGML_CUDA_FA_SPARSE_HEADS=16 restores the 16-head tiles): the
            // same 32-column tile as the pair variant, but every column shares the query's exact selection,
            // so each gathered row feeds twice the MMA work of a 16-head tile and the union padding is gone
            static const int sparse_heads = (int) ggml_env_int("GGML_CUDA_FA_SPARSE_HEADS", 32);
            if (sparse_heads == 32 && gqa_ratio % 32 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 1, 32>(ctx, dst);
            } else if (pairs && Q->ne[1] > 8) {
                ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 2, 16>(ctx, dst);
            } else {
                ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 1, 16>(ctx, dst);
            }
            return;
        }
        // one query per sequence slot (a per-token gathered key set): 16 heads fill the tile instead of
        // padding 4 query columns with one query (GGML_CUDA_FA_NCOLS16=0 restores the 8-head dispatch)
        static const bool ncols16 = ggml_env_flag("GGML_CUDA_FA_NCOLS16", true);
        if (ncols16 && use_gqa_opt && gqa_ratio % 16 == 0 && Q->ne[1] == 1) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 16>(ctx, dst);
            return;
        }
    }
    if constexpr (DKQ == 256 && DV == 256) {
        // Qwen3.8 QSA prefill: 16 queries x 4 heads per tile over the union of the queries' selections
        // (GGML_CUDA_FA_SPARSE_NCOLS1=8 takes the 32-column tile of 8 queries)
        if (use_gqa_opt && gqa_ratio % 4 == 0 && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(ctx, dst)) {
            static const int sparse_ncols1 = (int) ggml_env_int("GGML_CUDA_FA_SPARSE_NCOLS1", 16);
            if (sparse_ncols1 == 8) {
                ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 8, 4>(ctx, dst);
            } else {
                ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 16, 4>(ctx, dst);
            }
            return;
        }
    }
#endif // defined(GGML_USE_HIP)

    // On Volta the GQA optimizations aren't as impactful vs. minimizing wasted compute:
    if (cc == GGML_CUDA_CC_VOLTA) {
        if (use_gqa_opt && gqa_ratio % 8 == 0) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 8>(ctx, dst);
            return;
        }

        if (use_gqa_opt && gqa_ratio % 4 == 0) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 4>(ctx, dst);
            return;
        }

        if constexpr (DKQ <= 256) {
            if (use_gqa_opt && gqa_ratio % 2 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 2>(ctx, dst);
                return;
            }

            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 1>(ctx, dst);
            return;
        } else {
            GGML_ABORT("fatal error");
        }
    }

    // On RDNA it is preferable to minimize wasted compute vs. duplicate I/O for the mask.
    if (amd_wmma_available(cc)) {
        if (use_gqa_opt && gqa_ratio % 8 == 0) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 8>(ctx, dst);
            return;
        }

        if (use_gqa_opt && gqa_ratio % 4 == 0) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 4>(ctx, dst);
            return;
        }

        if (use_gqa_opt && gqa_ratio % 2 == 0) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 2>(ctx, dst);
            return;
        }
    }

    if (use_gqa_opt && gqa_ratio > 4) {
        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 8>(ctx, dst);
        return;
    }

    if (use_gqa_opt && gqa_ratio > 2) {
        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 4>(ctx, dst);
        return;
    }

    if (use_gqa_opt && gqa_ratio > 1) {
        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 2>(ctx, dst);
        return;
    }

    if constexpr (DKQ <= 256) {
        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 1>(ctx, dst);
    } else {
        GGML_ABORT("fatal error");
    }
}

static void ggml_cuda_flash_attn_ext_mma_f16(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    switch (Q->ne[0]) {
        case 64:
            GGML_ASSERT(V->ne[0] == 64);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 64,  64>(ctx, dst);
            break;
        case 80:
            GGML_ASSERT(V->ne[0] == 80);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 80,  80>(ctx, dst);
            break;
        case 96:
            GGML_ASSERT(V->ne[0] == 96);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 96,  96>(ctx, dst);
            break;
        case 112:
            GGML_ASSERT(V->ne[0] == 112);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<112, 112>(ctx, dst);
            break;
        case 128:
            GGML_ASSERT(V->ne[0] == 128);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<128, 128>(ctx, dst);
            break;
        case 192: {
            // MiMo-V2.5 / V2.5-Pro / V2-Flash: gqa_ratio is 8 (SWA) or 16 (full attn)
            GGML_ASSERT(V->ne[0] == 128);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));
            const bool use_gqa_opt = mask && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);
            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128, 16>(ctx, dst);
            } else {
                GGML_ASSERT(gqa_ratio % 8 == 0);
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128,  8>(ctx, dst);
            }
        } break;
        case 256:
            GGML_ASSERT(V->ne[0] == 256);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<256, 256>(ctx, dst);
            break;
        case 320:
            // For Mistral Small 4, go straight to the ncols1 switch (ncols2=32-only build).
            GGML_ASSERT(V->ne[0] == 256);
            {
                float max_bias = 0.0f;
                memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

                const bool use_gqa_opt = mask && max_bias == 0.0f;
                GGML_ASSERT(use_gqa_opt);
                GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
                const int gqa_ratio = Q->ne[2] / K->ne[2];
                GGML_ASSERT(gqa_ratio % 32 == 0);

                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<320, 256, 32>(ctx, dst);
            }
            break;
        case 512:
            GGML_ASSERT(V->ne[0] == 512);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<512, 512>(ctx, dst);
            break;
        case 576: {
            // For Deepseek, go straight to the ncols1 switch to avoid compiling unnecessary kernels.
            GGML_ASSERT(V->ne[0] == 512);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

            const bool use_gqa_opt = mask && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);

            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (gqa_ratio == 20 && GGML_CUDA_CC_IS_NVIDIA(cc)) { // GLM 4.7 Flash
                if (cc >= GGML_CUDA_CC_DGX_SPARK) {
                    if (Q->ne[1] <= 8) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_BLACKWELL) {
                    if (Q->ne[1] <= 4 && K->ne[1] >= 65536) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 4) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_TURING) {
                    if (Q->ne[1] <= 4) {
                        if (K->ne[1] <= 16384) {
                            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
                            break;
                        }
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 32>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst);
                    break;
                }
                // Volta:
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst);
            } else if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
            } else {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512,  4>(ctx, dst);
            }
        } break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

#define FATTN_VEC_CASE(D, type_K_case, type_V_case)                                                                                \
    if constexpr (GGML_CUDA_FA_##type_K_case##_##type_V_case) {                                                                    \
        const bool type_K_okay = type_K == GGML_TYPE_##type_K_case || (type_K == GGML_TYPE_F32 && GGML_TYPE_##type_K_case == GGML_TYPE_F16); \
        const bool type_V_okay = type_V == GGML_TYPE_##type_V_case || (type_V == GGML_TYPE_F32 && GGML_TYPE_##type_V_case == GGML_TYPE_F16); \
        if (head_size == (D) && type_K_okay && type_V_okay) {                                                                      \
            return ggml_cuda_flash_attn_ext_vec_case<D, GGML_TYPE_##type_K_case, GGML_TYPE_##type_V_case>;                         \
        }                                                                                                                          \
    }                                                                                                                              \

#define FATTN_VEC_CASES_ALL_D(type_K_case, type_V_case) \
    FATTN_VEC_CASE( 64, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(128, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(256, type_K_case, type_V_case)       \

typedef void (* fattn_vec_case_t)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Vector kernel for the given head size and K/V types, nullptr if its template instance was not compiled:
static fattn_vec_case_t ggml_cuda_get_fattn_vec_case(const int64_t head_size, const ggml_type type_K, const ggml_type type_V) {
    FATTN_VEC_CASES_ALL_D(F16,  F16)
    FATTN_VEC_CASES_ALL_D(Q4_0, F16)
    FATTN_VEC_CASES_ALL_D(Q4_1, F16)
    FATTN_VEC_CASES_ALL_D(Q5_0, F16)
    FATTN_VEC_CASES_ALL_D(Q5_1, F16)
    FATTN_VEC_CASES_ALL_D(Q8_0, F16)
    FATTN_VEC_CASES_ALL_D(BF16, F16)

    FATTN_VEC_CASES_ALL_D(F16,  Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q4_0)

    FATTN_VEC_CASES_ALL_D(F16,  Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(BF16, Q4_1)

    FATTN_VEC_CASES_ALL_D(F16,  Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q5_0)

    FATTN_VEC_CASES_ALL_D(F16,  Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(BF16, Q5_1)

    FATTN_VEC_CASES_ALL_D(F16,  Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q8_0)

    FATTN_VEC_CASES_ALL_D(F16,  BF16)
    FATTN_VEC_CASES_ALL_D(Q4_0, BF16)
    FATTN_VEC_CASES_ALL_D(Q4_1, BF16)
    FATTN_VEC_CASES_ALL_D(Q5_0, BF16)
    FATTN_VEC_CASES_ALL_D(Q5_1, BF16)
    FATTN_VEC_CASES_ALL_D(Q8_0, BF16)
    FATTN_VEC_CASES_ALL_D(BF16, BF16)

    return nullptr;
}

static void ggml_cuda_flash_attn_ext_vec(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    fattn_vec_case_t vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type);
    if (vec_case == nullptr) {
        static bool warned = false;
        if (!warned) {
            GGML_LOG_WARN("%s: no FlashAttention vector kernel compiled for K/V types %s-%s, converting K and V to f16 instead (slow). "
                "Add \"%s-%s\" to GGML_CUDA_FA_QUANTS to compile it.\n",
                __func__, ggml_type_name(K->type), ggml_type_name(V->type), ggml_type_name(K->type), ggml_type_name(V->type));
            warned = true;
        }
        vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], GGML_TYPE_F16, GGML_TYPE_F16);
    }
    GGML_ASSERT(vec_case != nullptr);
    vec_case(ctx, dst);
}

// Best FlashAttention kernel for a specific GPU:
enum best_fattn_kernel {
    BEST_FATTN_KERNEL_NONE    =   0,
    BEST_FATTN_KERNEL_TILE    = 200,
    BEST_FATTN_KERNEL_VEC     = 100,
    BEST_FATTN_KERNEL_MMA_F16 = 400,
};

// K/V types for which there is a vector kernel template instance, other kernels convert these to f16:
static bool ggml_cuda_fattn_kv_type_supported(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
            return true;
        default:
            return false;
    }
}

static best_fattn_kernel ggml_cuda_get_best_fattn_kernel(const int device, const ggml_tensor * dst) {
#ifndef FLASH_ATTN_AVAILABLE
    GGML_UNUSED(device); GGML_UNUSED(dst);
    return BEST_FATTN_KERNEL_NONE;
#endif// FLASH_ATTN_AVAILABLE

    const ggml_tensor * KQV   = dst;
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];

    const int gqa_ratio = Q->ne[2] / K->ne[2];
    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // The effective batch size for the kernel can be increased by gqa_ratio.
    // The kernel versions without this optimization are also used for ALiBi, if there is no mask, or if the KV cache is not padded,
    bool gqa_opt_applies = gqa_ratio >= 2 && mask && max_bias == 0.0f && K->ne[1] % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                gqa_opt_applies = false;
                break;
            }
        }
    }

    const int cc = ggml_cuda_info().devices[device].cc;

    switch (K->ne[0]) {
        case  40:
        case  64:
        case  72:
        case  80:
        case  96:
        case 128:
        case 112:
        case 256:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 192:
            if (V->ne[0] != 128 || !gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (gqa_ratio % 8 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 320:
            if (V->ne[0] != 256 || !gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (gqa_ratio % 32 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 512:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 576:
            if (V->ne[0] != 512) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        default:
            return BEST_FATTN_KERNEL_NONE;
    }

    if (!ggml_cuda_fattn_kv_type_supported(K->type) || !ggml_cuda_fattn_kv_type_supported(V->type)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    if (mask && mask->ne[2] != 1) {
        return BEST_FATTN_KERNEL_NONE;
    }

    // For small batch sizes the vector kernel may be preferable over the kernels optimized for large batch sizes:
    // 192 satisfies % 64 == 0 but has no vec instance (DKQ != DV); force it onto the MMA path.
    const bool can_use_vector_kernel = Q->ne[0] <= 256 && Q->ne[0] % 64 == 0 && Q->ne[0] != 192 && K->ne[1] % FATTN_KQ_STRIDE == 0;

    // If Turing tensor cores are available, use them:
    if (turing_mma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if (can_use_vector_kernel) {
            if (!ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE && Q->ne[1] == 1 && Q->ne[3] == 1 && !(gqa_ratio > 4 && K->ne[1] >= 8192)) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            } else {
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 2) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                } else {
                    if (Q->ne[1] == 1) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                }
            }
            if (!gqa_opt_applies && Q->ne[1] == 1) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    const int ncols2_max = Q->ne[0] == 320 ? 32 : ((Q->ne[0] == 576 || Q->ne[0] == 192) ? 16 : 8);
    int gqa_ratio_eff = 1;
    while (max_bias == 0.0f && gqa_ratio % (2*gqa_ratio_eff) == 0 && gqa_ratio_eff < ncols2_max) {
        gqa_ratio_eff *= 2;
    }

    if (volta_mma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if (can_use_vector_kernel && Q->ne[1] * gqa_ratio_eff <= 2) {
            return BEST_FATTN_KERNEL_VEC;
        }
        if (Q->ne[1] * gqa_ratio_eff <= 16) {
            return BEST_FATTN_KERNEL_TILE; // On Volta tensor cores are only faster for sufficiently large matrices.
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // AMD MFMA needs a certain minimum batch size to outscale the tile kernel for large head sizes.
    if (amd_mfma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if ((Q->ne[0] <= 64 && Q->ne[1] * gqa_ratio_eff > 8)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 128 && Q->ne[1] * gqa_ratio_eff > 16)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 256 && Q->ne[1] * gqa_ratio_eff > 64)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if (Q->ne[0] > 256 && gqa_opt_applies && Q->ne[1] * gqa_ratio_eff > 128) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
    }

    // AMD WMMA is faster than the tile kernel if the wide tiles with high arithmetic intensity can be utilized.
    // halo-hybrid: D=256 and D=512 are governed by the measured rules below (upstream's 16-column threshold at
    // D=256 would take the draft head's 3-token verify batch off the faster tile kernel)
    // (the RDNA kernel has device code for DKQ <= 128, 256 and 512 only; 192 would launch NO_DEVICE_CODE)
    if ((amd_wmma_available(cc) && gqa_opt_applies && Q->ne[0] <= 128) && Q->ne[0] != 40 && Q->ne[0] != 72 &&
            Q->ne[1] * gqa_ratio_eff > (Q->ne[0] <= 128 ? 8 : 16)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }
    // D=512 (MLA): the tile kernel is FMA-bound and its cost grows with context (GLM-5.3-Flash prefill on the R9700:
    //     7 ms per call at 1K, 130 ms at 13K); the WMMA kernel with the RDNA 512/512 config takes over above
    //     GGML_CUDA_FA_MMA512_MIN columns (env, default 8; -1 disables). Measured on gfx1201 and gfx1151.
    // D=256 (Qwen3.8-Flash-Next, 24 q heads over 2 kv heads): same kernel above GGML_CUDA_FA_MMA256_MIN columns (default 64,
    //     -1 disables): the 64-column prefill config halves the tile kernel on the R9700, the 16-column config used by the
    //     3-token verify batch is slower than tile, so small batches stay on it
    if (amd_wmma_available(cc) && gqa_opt_applies && Q->ne[0] == 256 && V->ne[0] == 256) {
        static const int min_cols = (int) ggml_env_int("GGML_CUDA_FA_MMA256_MIN", 64);
        if (min_cols >= 0 && Q->ne[1] * gqa_ratio_eff > min_cols) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
    }
    if (amd_wmma_available(cc) && gqa_opt_applies && Q->ne[0] == 512 && V->ne[0] == 512) {
        static const int min_cols = (int) ggml_env_int("GGML_CUDA_FA_MMA512_MIN", 8);
        if (min_cols >= 0 && Q->ne[1] * gqa_ratio_eff > min_cols) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
    }

    // If there are no tensor cores available, use the generic tile kernel:
    if (can_use_vector_kernel) {
        if (!ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
            if (Q->ne[1] == 1) {
                if (!gqa_opt_applies) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            }
        } else {
            if (Q->ne[1] <= 2) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
    }
    return BEST_FATTN_KERNEL_TILE;
}

size_t ggml_cuda_flash_attn_ext_get_alloc_size(int device, const ggml_tensor * dst) {
    GGML_ASSERT(dst->op == GGML_OP_FLASH_ATTN_EXT);

    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    GGML_ASSERT(K != nullptr);
    GGML_ASSERT(V != nullptr);

    const best_fattn_kernel kernel = ggml_cuda_get_best_fattn_kernel(device, dst);

    bool need_f16_K = false;
    bool need_f16_V = false;

    switch (kernel) {
        case BEST_FATTN_KERNEL_TILE:
        case BEST_FATTN_KERNEL_MMA_F16:
            need_f16_K = true;
            need_f16_V = true;
            break;
        case BEST_FATTN_KERNEL_VEC: {
            const bool f16_fallback = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) == nullptr;
            need_f16_K = K->type == GGML_TYPE_F32 || f16_fallback;
            need_f16_V = V->type == GGML_TYPE_F32 || f16_fallback;
        } break;
        case BEST_FATTN_KERNEL_NONE:
            break;
    }

    const ggml_cuda_flash_attn_ext_f16_extra_data f16_extra =
        ggml_cuda_flash_attn_ext_get_f16_extra_data(dst, need_f16_K, need_f16_V);

    return f16_extra.end - (uintptr_t) dst->data;
}

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_set_device(ctx.device);
#if defined(GGML_USE_HIP)
    if (ggml_cuda_flash_attn_ext_mla64(ctx, dst)) {
        return;
    }
#endif
    if (dst->src[5] != nullptr) {
        // the graph dropped the dense mask in favour of a prebuilt list, which only the MLA64 list kernel reads;
        // the build-time gate is the same one that accepted the call there, so reaching this is a configuration bug
        GGML_ABORT("flash_attn_ext: a compact cell list needs the MLA64 list kernel "
                   "(GGML_CUDA_FA_MLA64=1 on RDNA4, RDNA4 attention device, n_kv/n_tokens inside its gate)");
    }
    if (ggml_cuda_flash_attn_ext_wmma_gqa12(ctx, dst)) {
        return;
    }
    switch (ggml_cuda_get_best_fattn_kernel(ggml_cuda_get_device(), dst)) {
        case BEST_FATTN_KERNEL_NONE:
            GGML_ABORT("fatal error");
        case BEST_FATTN_KERNEL_TILE:
            ggml_cuda_flash_attn_ext_tile(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_VEC:
            ggml_cuda_flash_attn_ext_vec(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_MMA_F16:
            ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);
            break;
    }
}

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    if (dst->src[5] != nullptr) {
        return fa_mla64_fits_cc(ggml_cuda_info().devices[device].cc, dst);
    }
#endif
    return ggml_cuda_get_best_fattn_kernel(device, dst) != BEST_FATTN_KERNEL_NONE;
}
