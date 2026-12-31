#include "head-screen.cuh"
#include "ggml-env.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#if defined(GGML_USE_HIP)

struct ggml_cuda_head_screen_cache {
    const void * weight_data = nullptr;
    const void * weight_buf  = nullptr;
    int64_t      ne00        = 0;
    int64_t      ne01        = 0;
    ggml_type    type        = GGML_TYPE_COUNT;
    bool         failed      = false;

    void       * sketch_mem  = nullptr;
    void       * scratch_mem = nullptr;

    const uint4    * prefix        = nullptr;
    const uint32_t * rest          = nullptr;
    const float    * prefix_scales = nullptr;
    const float2   * scales        = nullptr;
    const float    * columns       = nullptr;
    const float    * mean          = nullptr;
    float2           slack[3]      = {};

    void release(int device) {
        if (sketch_mem || scratch_mem) {
            ggml_cuda_set_device(device);
            if (sketch_mem)  { CUDA_CHECK(cudaFree(sketch_mem));  sketch_mem  = nullptr; }
            if (scratch_mem) { CUDA_CHECK(cudaFree(scratch_mem)); scratch_mem = nullptr; }
        }
        weight_data   = nullptr;
        weight_buf    = nullptr;
        ne00          = 0;
        ne01          = 0;
        type          = GGML_TYPE_COUNT;
        failed        = false;
        prefix        = nullptr;
        rest          = nullptr;
        prefix_scales = nullptr;
        scales        = nullptr;
        columns       = nullptr;
        mean          = nullptr;
        slack[0] = slack[1] = slack[2] = make_float2(0.0f, 0.0f);
    }
};

namespace {

constexpr int   kWave            = 32;
constexpr int   kThreads         = 256;
constexpr int   kScreenTokens    = 16;
constexpr int   kExactBlocks     = 256;
constexpr int   kScreenBlockRows = kThreads;
constexpr int   kShardBlocks     = 4;

constexpr int   kCols            = 3072;
constexpr int   kWords           = kCols / 32;             // 96
constexpr int   kSteps           = kWords / 4;             // 24
constexpr int   kPrefixSteps     = 16;
constexpr int   kPrefixWords     = 4 * kPrefixSteps;       // 64
constexpr int   kSignWords       = kWords - kPrefixWords;  // 32
constexpr int   kRestWords       = kSignWords + kWords;    // 128

constexpr float kMeanScale       = 0.3f;
constexpr int   kRestBlocks      = 64;
constexpr int   kPlanes          = 5;
constexpr int   kInputMax        = (1 << (kPlanes - 1)) - 1; // 15
// Code error bound in standard deviations: exp(-z^2 / 2) = 2^-50 per row and input.
constexpr float kSigmas          = 8.3256f;
constexpr float kRounding        = 2e-5f;
constexpr float kStep            = 0.996f;

struct hs_query {
    uint32_t planes[kSteps][kPlanes][4];
    float    delta;
    int      prefix_sum;
    int      sum;
    float    add[3];
    uint32_t halves[kSteps][5][4];
};

struct hs_scratch {
    hs_query query[kScreenTokens];
    uint32_t lmax[kScreenTokens];
    int      left[kScreenTokens];
    int      count;
    int      pad[15];
};

static_assert(sizeof(hs_scratch) % 16 == 0, "hs_scratch must be 16-byte aligned");

static size_t hs_sketch_bytes(int n) {
    return (size_t) n * ((size_t) kCols / 4 + sizeof(float) + sizeof(float2)) +
           2 * (size_t) kCols * sizeof(float);
}

static size_t hs_scratch_bytes(int n, int max_rows) {
    const size_t blocks = (size_t) ((n + kScreenBlockRows - 1) / kScreenBlockRows);
    return sizeof(hs_scratch) +
           2 * (size_t) n * (size_t) max_rows * sizeof(int32_t) +
           blocks * (size_t) max_rows * sizeof(int2);
}

// Raw GGML block weight loaders (Q6_K and Q8_0)
static __device__ __forceinline__ float hs_load_q6_K(const block_q6_K * row_blks, int col) {
    const int b      = col >> 8;
    const int r      = col & 255;
    const int ip     = r >> 7;
    const int rem    = r & 127;
    const int q_slot = rem >> 5;
    const int il     = rem & 31;
    const int is     = (ip << 3) + (q_slot << 1) + (il >> 4);
    const block_q6_K & blk = row_blks[b];
    const int ql_idx = (ip << 6) + ((q_slot & 1) ? 32 : 0) + il;
    const uint8_t ql_nib  = (q_slot & 2) ? (blk.ql[ql_idx] >> 4) : (blk.ql[ql_idx] & 0xF);
    const uint8_t qh_bits = (blk.qh[(ip << 5) + il] >> (q_slot << 1)) & 3;
    const int8_t  q6      = (int8_t) ((ql_nib | (qh_bits << 4)) - 32);
    return __half2float(blk.d) * (float) (blk.scales[is] * q6);
}

static __device__ __forceinline__ float hs_load_q8_0(const block_q8_0 * row_blks, int col) {
    const block_q8_0 & blk = row_blks[col >> 5];
    return __half2float(blk.d) * (float) blk.qs[col & 31];
}

template <ggml_type TYPE>
static __device__ __forceinline__ float hs_load_weight(const void * vx, int row, int col, int n_blocks) {
    if constexpr (TYPE == GGML_TYPE_Q6_K) {
        return hs_load_q6_K(((const block_q6_K *) vx) + (size_t) row * n_blocks, col);
    } else {
        return hs_load_q8_0(((const block_q8_0 *) vx) + (size_t) row * n_blocks, col);
    }
}

template <ggml_type TYPE>
static __global__ __launch_bounds__(256) void k_hs_col_stats(
        const void * __restrict__ vx,
        int n,
        int n_blocks,
        float * __restrict__ energy,
        float * __restrict__ mean) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= kCols) {
        return;
    }
    float e = 0.0f;
    float s = 0.0f;
    for (int row = 0; row < n; row += 16) {
        const float v = hs_load_weight<TYPE>(vx, row, col, n_blocks);
        e = fmaf(v, v, e);
        s += v;
    }
    energy[col] = e;
    mean[col]   = s;
}

#if defined(RDNA3) || defined(RDNA4)

template <int kOffset, class T>
static __device__ __forceinline__ T hs_xor_lane(T x) {
    const int v = __builtin_bit_cast(int, x);
    if constexpr (kOffset < 16) {
        return __builtin_bit_cast(T, __builtin_amdgcn_update_dpp(0, v, 0x160 | kOffset, 0xF, 0xF, false));
    } else {
        return __builtin_bit_cast(T, __builtin_amdgcn_permlanex16(v, v, 0x76543210, 0xfedcba98, false, false));
    }
}

template <class T>
static __device__ __forceinline__ T hs_wave_sum(T v) {
    v += hs_xor_lane<16>(v);
    v += hs_xor_lane<8>(v);
    v += hs_xor_lane<4>(v);
    v += hs_xor_lane<2>(v);
    v += hs_xor_lane<1>(v);
    return v;
}

static __device__ __forceinline__ void hs_count_bits(uint32_t x, uint32_t plane, int & n) {
    uint32_t both;
    asm("v_and_b32_e32 %1, %2, %3\n\tv_bcnt_u32_b32 %0, %1, %0"
        : "+v"(n), "=&v"(both)
        : "s"(plane), "v"(x));
}

static __device__ __forceinline__ void hs_dot_nibbles(uint32_t x, uint32_t y, int & n) {
    asm("v_dot8_i32_iu4 %0, %1, %2, %0 neg_lo:[0,1,0]"
        : "+v"(n)
        : "v"(x), "s"(y));
}

static __device__ __forceinline__ uint32_t hs_key(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) != 0 ? ~u : (u | 0x80000000u);
}

static __device__ __forceinline__ float hs_unkey(uint32_t k) {
    return __uint_as_float((k & 0x80000000u) != 0 ? (k & 0x7FFFFFFFu) : ~k);
}

static __device__ __forceinline__ uint32_t hs_random(int r, int i) {
    uint32_t h = (uint32_t) (r * kCols + i + 1) * 0x9E3779B9u;
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    h ^= h >> 16;
    return h;
}

static __device__ __forceinline__ uint32_t hs_sign_bit(int r, int i) {
    return hs_random(r, i) & 0x80000000u;
}

static __device__ __forceinline__ int hs_dither(float v, int i) {
    const float u = (float) (hs_random(2, i) >> 8) * 0x1p-24f;
    return min((int) floorf(v + u), kInputMax);
}

static __device__ __forceinline__ float hs_flip(float v, uint32_t sign) {
    return __uint_as_float(__float_as_uint(v) ^ sign);
}

static __device__ __forceinline__ int hs_plane_weight(int b) {
    return b == kPlanes - 1 ? -(1 << b) : (1 << b);
}

template <class Load>
static __device__ __forceinline__ void hs_rotate(float (&a)[kCols], const Load & load) {
    constexpr int kPoints = 1024;
    constexpr int kThirds = kCols / kPoints;
    static_assert(kThreads == kPoints / 4 && kThirds == 3);
    const int tid = threadIdx.x;
    const auto at = [&](int p, int i) {
        const int low = tid & ((1 << (2 * p)) - 1);
        return ((tid >> (2 * p)) << (2 * p + 2)) | (i << (2 * p)) | low;
    };
    float v[kThirds][4];
    #pragma unroll
    for (int round = 0; round < 2; ++round) {
        #pragma unroll
        for (int p = 4; p >= 0; --p) {
            #pragma unroll
            for (int c = 0; c < kThirds; ++c) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int j = c * kPoints + at(p, i);
                    if (p == 4) {
                        v[c][i] = hs_flip(round == 0 ? load(j) : a[(j % 3) * kPoints + j / 3],
                                          hs_sign_bit(round, j));
                    } else {
                        v[c][i] = a[j];
                    }
                }
            }
            if (p == 4 && round > 0) {
                __syncthreads();
            }
            #pragma unroll
            for (int c = 0; c < kThirds; ++c) {
                const float s0 = v[c][0] + v[c][1], d0 = v[c][0] - v[c][1];
                const float s1 = v[c][2] + v[c][3], d1 = v[c][2] - v[c][3];
                a[c * kPoints + at(p, 0)] = 0.5f * (s0 + s1);
                a[c * kPoints + at(p, 1)] = 0.5f * (d0 + d1);
                a[c * kPoints + at(p, 2)] = 0.5f * (s0 - s1);
                a[c * kPoints + at(p, 3)] = 0.5f * (d0 - d1);
            }
            __syncthreads();
        }
    }
}

static __device__ __forceinline__ float hs_block_sum(float v, float (&part)[kThreads / kWave][3]) {
    v = hs_wave_sum(v);
    if (threadIdx.x % kWave == 0) {
        part[threadIdx.x / kWave][0] = v;
    }
    __syncthreads();
    v = 0.0f;
    #pragma unroll
    for (int w = 0; w < kThreads / kWave; ++w) {
        v += part[w][0];
    }
    __syncthreads();
    return v;
}

template <ggml_type TYPE>
static __device__ __forceinline__ float hs_exact_logit(
        const void * __restrict__ vx,
        int row,
        const float * __restrict__ x,
        int lane) {
    if constexpr (TYPE == GGML_TYPE_Q6_K) {
        constexpr int n_blocks = kCols / QK_K;
        const block_q6_K * row_blks = ((const block_q6_K *) vx) + (size_t) row * n_blocks;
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
        return hs_wave_sum(acc);
    } else {
        constexpr int n_blocks = kCols / QK8_0;
        const block_q8_0 * row_blks = ((const block_q8_0 *) vx) + (size_t) row * n_blocks;
        float acc = 0.0f;
        for (int b = lane; b < n_blocks; b += kWave) {
            const block_q8_0 & blk = row_blks[b];
            const float d = __half2float(blk.d);
            const float4 * xp = reinterpret_cast<const float4 *>(x + b * QK8_0);
            float s = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float4 xv = xp[i];
                const int8_t * qs = blk.qs + i * 4;
                s = fmaf((float) qs[0], xv.x, s);
                s = fmaf((float) qs[1], xv.y, s);
                s = fmaf((float) qs[2], xv.z, s);
                s = fmaf((float) qs[3], xv.w, s);
            }
            acc = fmaf(d, s, acc);
        }
        return hs_wave_sum(acc);
    }
}

#endif // defined(RDNA3) || defined(RDNA4)

template <ggml_type TYPE>
static __global__ __launch_bounds__(kThreads) void k_hs_build(
        const void     * __restrict__ vx,
        const float    * __restrict__ columns,
        const float    * __restrict__ mean,
        uint32_t       * __restrict__ prefix,
        uint32_t       * __restrict__ rest,
        float          * __restrict__ prefix_scales,
        float2         * __restrict__ scales,
        uint32_t       * __restrict__ peaks) {
#if defined(RDNA3) || defined(RDNA4)
    __shared__ float a[kCols];
    __shared__ float part[kThreads / kWave][3];
    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid % kWave;
    const int wave = tid / kWave;
    constexpr int n_blocks = (TYPE == GGML_TYPE_Q6_K) ? (kCols / QK_K) : (kCols / QK8_0);

    const auto scaled = [&](int i) {
        return hs_load_weight<TYPE>(vx, row, i, n_blocks) * columns[i];
    };

    float along = 0.0f;
    #pragma unroll
    for (int i = tid; i < kCols; i += kThreads) {
        along = fmaf(scaled(i), mean[i], along);
    }
    along = (kMeanScale - 1.0f) * hs_block_sum(along, part);
    hs_rotate(a, [&](int i) { return fmaf(along, mean[i], scaled(i)); });

    const auto total = [&](float x, float y, float (&out)[2]) {
        x = hs_wave_sum(x);
        y = hs_wave_sum(y);
        if (lane == 0) {
            part[wave][0] = x;
            part[wave][1] = y;
        }
        __syncthreads();
        out[0] = out[1] = 0.0f;
        #pragma unroll
        for (int w = 0; w < kThreads / kWave; ++w) {
            out[0] += part[w][0];
            out[1] += part[w][1];
        }
        __syncthreads();
    };

    float square = 0.0f, one = 0.0f, first = 0.0f;
    #pragma unroll
    for (int i = tid; i < kCols; i += kThreads) {
        square = fmaf(a[i], a[i], square);
        one += fabsf(a[i]);
        if (i < 32 * kPrefixWords) {
            first += fabsf(a[i]);
        }
    }
    float s[2], t[2], h[2];
    total(square, one, s);
    total(first, 0.0f, h);

    const float step = kStep * sqrtf(s[0] / (float) kCols);
    float dot = 0.0f, codes = 0.0f;
    #pragma unroll
    for (int i = tid; i < kCols; i += kThreads) {
        const float m = fabsf(a[i]) >= step ? 3.0f : 1.0f;
        dot = fmaf(m, fabsf(a[i]), dot);
        codes += m * m;
    }
    total(dot, codes, t);

    if (tid < kWords) {
        uint32_t b1 = 0, b0 = 0;
        #pragma unroll 4
        for (int i = 0; i < 32; ++i) {
            const float v = a[32 * tid + i];
            const uint32_t up  = v >= 0.0f ? 1u : 0u;
            const uint32_t far = fabsf(v) >= step ? 1u : 0u;
            b1 |= up << i;
            b0 |= (far == up ? 1u : 0u) << i;
        }
        const size_t block = (size_t) (row / kThreads);
        uint32_t * others = rest + (size_t) row * kRestWords;
        if (tid < kPrefixWords) {
            prefix[((block * kPrefixSteps + (size_t) (tid / 4)) * kThreads + (size_t) (row % kThreads)) * 4 + (size_t) (tid % 4)] = b1;
        } else {
            others[tid - kPrefixWords] = b1;
        }
        others[kSignWords + tid] = b0;
    }

    if (tid == 0) {
        const bool some = s[0] > 0.0f;
        const float f0 = some ? s[0] / h[0] : 0.0f;
        const float f1 = some ? s[0] / s[1] : 0.0f;
        const float f2 = some ? s[0] / t[0] : 0.0f;
        prefix_scales[row] = f0;
        scales[row]        = make_float2(f1, f2);
        if (some) {
            const auto peak = [&](int code, float f, float squares) {
                const float v = s[0] / (f * f);
                atomicMax(&peaks[2 * code],     __float_as_uint(sqrtf(fmaxf(squares - v, 0.0f))));
                atomicMax(&peaks[2 * code + 1], __float_as_uint(sqrtf(v)));
            };
            peak(0, f0, (float) (32 * kPrefixWords));
            peak(1, f1, (float) kCols);
            peak(2, f2, t[1]);
        }
        if (!(s[0] < 1e30f) || (some && !(s[0] >= 1e-30f && h[0] > 0.0f))) {
            atomicMax(&peaks[0], 0x7F800000u);
        }
    }
#else
    GGML_UNUSED(vx); GGML_UNUSED(columns); GGML_UNUSED(mean);
    GGML_UNUSED(prefix); GGML_UNUSED(rest); GGML_UNUSED(prefix_scales);
    GGML_UNUSED(scales); GGML_UNUSED(peaks);
    NO_DEVICE_CODE;
#endif
}

static __global__ __launch_bounds__(kThreads) void k_hs_prepare(
        const float * __restrict__ x,
        const float * __restrict__ columns,
        const float * __restrict__ mean,
        float2 slack0,
        float2 slack1,
        float2 slack2,
        hs_scratch * __restrict__ sc) {
#if defined(RDNA3) || defined(RDNA4)
    __shared__ float a[kCols];
    __shared__ float part[kThreads / kWave][3];
    const int t    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid % kWave;
    const int wave = tid / kWave;
    const float * in = x + (size_t) t * kCols;

    float along = 0.0f;
    #pragma unroll
    for (int i = tid; i < kCols; i += kThreads) {
        along = fmaf(in[i] * columns[i], mean[i], along);
    }
    along = (1.0f / kMeanScale - 1.0f) * hs_block_sum(along, part);
    hs_rotate(a, [&](int i) { return fmaf(along, mean[i], in[i] * columns[i]); });

    float top = 0.0f;
    #pragma unroll
    for (int i = tid; i < kCols; i += kThreads) {
        top = fmaxf(top, fabsf(a[i]));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        top = fmaxf(top, __shfl_xor(top, o, kWave));
    }
    if (lane == 0) {
        part[wave][0] = top;
    }
    __syncthreads();
    top = 0.0f;
    #pragma unroll
    for (int w = 0; w < kThreads / kWave; ++w) {
        top = fmaxf(top, part[w][0]);
    }
    __syncthreads();

    const float delta = top / (float) kInputMax;
    const float inv   = delta > 0.0f ? 1.0f / delta : 0.0f;
    int sum = 0, prefix_sum = 0;
    float square = 0.0f;
    #pragma unroll
    for (int i = tid; i < kCols; i += kThreads) {
        const int k = hs_dither(a[i] * inv, i);
        sum += k;
        if (i < 32 * kPrefixWords) {
            prefix_sum += k;
        }
        square = fmaf(a[i], a[i], square);
    }
    sum        = hs_wave_sum(sum);
    prefix_sum = hs_wave_sum(prefix_sum);
    square     = hs_wave_sum(square);
    if (lane == 0) {
        part[wave][0] = __int_as_float(sum);
        part[wave][1] = square;
        part[wave][2] = __int_as_float(prefix_sum);
    }
    __syncthreads();

    hs_query & q = sc->query[t];
    if (tid < kWords) {
        uint32_t planes[kPlanes] = {};
        uint32_t high[4] = {};
        #pragma unroll 4
        for (int i = 0; i < 32; ++i) {
            const int k = hs_dither(a[32 * tid + i] * inv, 32 * tid + i);
            #pragma unroll
            for (int b = 0; b < kPlanes; ++b) {
                planes[b] |= ((uint32_t) (k >> b) & 1u) << i;
            }
            high[i % 4] |= ((uint32_t) (k >> 1) & 15u) << ((i / 4) * 4);
        }
        #pragma unroll
        for (int b = 0; b < kPlanes; ++b) {
            q.planes[tid / 4][b][tid % 4] = planes[b];
        }
        q.halves[tid / 4][0][tid % 4] = planes[0];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            q.halves[tid / 4][1 + g][tid % 4] = high[g];
        }
    }
    if (tid == 0) {
        sum = prefix_sum = 0;
        square = 0.0f;
        for (int w = 0; w < kThreads / kWave; ++w) {
            sum        += __float_as_int(part[w][0]);
            square     += part[w][1];
            prefix_sum += __float_as_int(part[w][2]);
        }
        const float norm = sqrtf(square);
        q.delta      = delta;
        q.prefix_sum = prefix_sum;
        q.sum        = sum;
        const auto add = [&](float2 slack) {
            const float error  = slack.x;
            const float scaled = slack.y;
            const float code   = error * norm / sqrtf((float) (kCols - 1));
            const float input  = 0.5f * delta * sqrtf(error * error + scaled * scaled);
            return kSigmas * sqrtf(code * code + input * input) + kRounding * scaled * norm;
        };
        q.add[0] = add(slack0);
        q.add[1] = add(slack1);
        q.add[2] = add(slack2);
        sc->lmax[t] = hs_key(-INFINITY);
        sc->left[t] = 0;
        if (t == 0) {
            sc->count = 0;
        }
    }
#else
    GGML_UNUSED(x); GGML_UNUSED(columns); GGML_UNUSED(mean);
    GGML_UNUSED(slack0); GGML_UNUSED(slack1); GGML_UNUSED(slack2); GGML_UNUSED(sc);
    NO_DEVICE_CODE;
#endif
}

template <int kT>
static __global__ __launch_bounds__(kThreads) void k_hs_screen(
        const uint4      * __restrict__ signs,
        const float      * __restrict__ scales,
        float            * __restrict__ y,
        int                             ldy,
        const hs_scratch * __restrict__ sc,
        int2             * __restrict__ best) {
#if defined(RDNA3) || defined(RDNA4)
    __shared__ int2 top[kThreads / kWave][kT];
    const int lane = threadIdx.x % kWave;
    const int wave = threadIdx.x / kWave;
    const int row  = blockIdx.x * kThreads + threadIdx.x;
    const uint4 * at = signs + (size_t) blockIdx.x * kPrefixSteps * kThreads + threadIdx.x;
    const float f = scales[row];

    constexpr int kChunk = kT <= 4 ? kPrefixSteps
                         : kT <= 8 ? kPrefixSteps / 2
                                   : kPrefixSteps / 4;
    static_assert(kPrefixSteps % kChunk == 0);
    int low[kT] = {};
    int high[kT] = {};

    #pragma nounroll
    for (int from = 0; from < kPrefixSteps; from += kChunk) {
        uint4 c[kChunk];
        #pragma unroll
        for (int j = 0; j < kChunk; ++j) {
            c[j] = at[(from + j) * kThreads];
        }
        #pragma unroll
        for (int j = 0; j < kChunk; ++j) {
            const uint32_t bits[4] = { c[j].x, c[j].y, c[j].z, c[j].w };
            uint32_t ones[4][4];
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    ones[g][w] = (bits[w] >> g) & 0x11111111u;
                }
            }
            #pragma unroll
            for (int t = 0; t < kT; ++t) {
                const auto * half = (const __attribute__((address_space(4))) uint32_t *) sc->query[t].halves[from + j];
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    hs_count_bits(bits[w], half[w], low[t]);
                }
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        hs_dot_nibbles(ones[g][w], half[4 * (1 + g) + w], high[t]);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < kT; ++t) {
        const int s = 2 * (2 * high[t] + low[t]) - sc->query[t].prefix_sum;
        const float dot = sc->query[t].delta * (float) s;
        y[(size_t) t * ldy + row] = f * (dot + sc->query[t].add[0]);
        float v = f * dot;
        if (v != v) {
            v = -INFINITY;
        }
        int vi = lane;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor(v, o, kWave);
            const int   oi = __shfl_xor(vi, o, kWave);
            if (ov > v || (ov == v && oi < vi)) {
                v  = ov;
                vi = oi;
            }
        }
        if (lane == 0) {
            top[wave][t] = make_int2(__float_as_int(v), row + vi);
        }
    }
    __syncthreads();
    if (threadIdx.x < kT) {
        const int t = threadIdx.x;
        int2 v = top[0][t];
        float vf = __int_as_float(v.x);
        for (int w = 1; w < kThreads / kWave; ++w) {
            const float wf = __int_as_float(top[w][t].x);
            if (wf > vf) {
                v  = top[w][t];
                vf = wf;
            }
        }
        best[(size_t) t * gridDim.x + blockIdx.x] = v;
    }
#else
    GGML_UNUSED(signs); GGML_UNUSED(scales); GGML_UNUSED(y);
    GGML_UNUSED(ldy); GGML_UNUSED(sc); GGML_UNUSED(best);
    NO_DEVICE_CODE;
#endif
}

template <ggml_type TYPE>
static __global__ __launch_bounds__(256) void k_hs_peak(
        const void * __restrict__ vx,
        const float * __restrict__ x,
        const int2  * __restrict__ best,
        int                        blocks,
        hs_scratch  * __restrict__ sc) {
#if defined(RDNA3) || defined(RDNA4)
    const int t     = blockIdx.y;
    const int lane  = threadIdx.x % kWave;
    const int wave  = threadIdx.x / kWave;
    const int shard = blockIdx.x * (blockDim.x / kWave) + wave;
    const int b0    = shard * kShardBlocks;
    if (b0 >= blocks) {
        return;
    }
    int2 e = make_int2(__float_as_int(-INFINITY), -1);
    if (b0 + lane < blocks && lane < kShardBlocks) {
        e = best[(size_t) t * blocks + b0 + lane];
    }
    float v  = e.y >= 0 ? __int_as_float(e.x) : -INFINITY;
    int   vi = e.y;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor(v, o, kWave);
        const int   oi = __shfl_xor(vi, o, kWave);
        if (oi >= 0 && (vi < 0 || ov > v || (ov == v && oi < vi))) {
            v  = ov;
            vi = oi;
        }
    }
    if (vi < 0) {
        return;
    }
    const float exact = hs_exact_logit<TYPE>(vx, vi, x + (size_t) t * kCols, lane);
    if (lane == 0 && exact == exact) {
        atomicMax(&sc->lmax[t], hs_key(exact));
    }
#else
    GGML_UNUSED(vx); GGML_UNUSED(x); GGML_UNUSED(best); GGML_UNUSED(blocks); GGML_UNUSED(sc);
    NO_DEVICE_CODE;
#endif
}

static __global__ __launch_bounds__(256) void k_hs_select(
        int                       n,
        float      * __restrict__ y,
        int                       ldy,
        hs_scratch * __restrict__ sc,
        int32_t    * __restrict__ list,
        float                     margin) {
#if defined(RDNA3) || defined(RDNA4)
    const int lane = threadIdx.x % kWave;
    const int i    = blockIdx.y * blockDim.x + threadIdx.x;
    const int t    = blockIdx.x;
    float * p = y + (size_t) t * ldy + i;
    const bool keep = i < n && *p >= hs_unkey(sc->lmax[t]) + margin;
    if (i < n && !keep) {
        *p = -INFINITY;
    }
    const uint32_t mask = (uint32_t) __ballot(keep);
    if (mask == 0) {
        return;
    }
    int at = 0;
    if (lane == 0) {
        at = atomicAdd(&sc->left[t], __popc(mask));
    }
    at = __builtin_amdgcn_readfirstlane(hs_wave_sum(at));
    if (keep) {
        list[(size_t) t * n + at + __popc(mask & ((1u << lane) - 1u))] = i;
    }
#else
    GGML_UNUSED(n); GGML_UNUSED(y); GGML_UNUSED(ldy);
    GGML_UNUSED(sc); GGML_UNUSED(list); GGML_UNUSED(margin);
    NO_DEVICE_CODE;
#endif
}

static __global__ __launch_bounds__(kThreads) void k_hs_rest(
        int                          n,
        const uint32_t * __restrict__ rest,
        const float    * __restrict__ prefix_scales,
        const float2   * __restrict__ scales,
        float          * __restrict__ y,
        int                           ldy,
        hs_scratch     * __restrict__ sc,
        const int32_t  * __restrict__ left,
        int32_t        * __restrict__ list,
        float                         margin) {
#if defined(RDNA3) || defined(RDNA4)
    constexpr int kRest = kSteps - kPrefixSteps;
    const int lane = threadIdx.x % kWave;
    const int t    = blockIdx.x;
    const int m    = sc->left[t];
    const float threshold = hs_unkey(sc->lmax[t]) + margin;
    const hs_query & q = sc->query[t];
    left += (size_t) t * n;
    y    += (size_t) t * ldy;

    for (int j = blockIdx.y * kThreads + threadIdx.x; j - lane < m; j += gridDim.y * kThreads) {
        const bool valid = j < m;
        const int row = left[valid ? j : j - lane];
        const uint4 * at = reinterpret_cast<const uint4 *>(rest + (size_t) row * kRestWords);
        uint4 c[kRest];
        #pragma unroll
        for (int i = 0; i < kRest; ++i) {
            c[i] = at[i];
        }
        int low = 0, high = 0;
        #pragma unroll
        for (int i = 0; i < kRest; ++i) {
            const uint32_t bits[4] = { c[i].x, c[i].y, c[i].z, c[i].w };
            const auto * half = (const __attribute__((address_space(4))) uint32_t *) q.halves[kPrefixSteps + i];
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                hs_count_bits(bits[w], half[w], low);
            }
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    hs_dot_nibbles((bits[w] >> g) & 0x11111111u, half[4 * (1 + g) + w], high);
                }
            }
        }
        const int s = 2 * (2 * high + low) - (q.sum - q.prefix_sum);
        const float f0 = prefix_scales[row];
        const float first = f0 > 0.0f ? y[row] / f0 - q.add[0] : 0.0f;
        const float bound = scales[row].x * (first + q.delta * (float) s + q.add[1]);
        const bool keep = valid && bound >= threshold;
        if (valid) {
            y[row] = keep ? bound : -INFINITY;
        }
        const uint32_t mask = (uint32_t) __ballot(keep);
        if (mask == 0) {
            continue;
        }
        int to = 0;
        if (lane == 0) {
            to = atomicAdd(&sc->count, __popc(mask));
        }
        to = __builtin_amdgcn_readfirstlane(hs_wave_sum(to));
        if (keep) {
            list[to + __popc(mask & ((1u << lane) - 1u))] = t * n + row;
        }
    }
#else
    GGML_UNUSED(n); GGML_UNUSED(rest); GGML_UNUSED(prefix_scales); GGML_UNUSED(scales);
    GGML_UNUSED(y); GGML_UNUSED(ldy); GGML_UNUSED(sc); GGML_UNUSED(left);
    GGML_UNUSED(list); GGML_UNUSED(margin);
    NO_DEVICE_CODE;
#endif
}

template <ggml_type TYPE>
static __global__ __launch_bounds__(256) void k_hs_exact(
        const void       * __restrict__ vx,
        int                             n,
        const uint32_t   * __restrict__ rest,
        const float2     * __restrict__ scales,
        const float      * __restrict__ x,
        float            * __restrict__ y,
        int                             ldy,
        const hs_scratch * __restrict__ sc,
        const int32_t    * __restrict__ list,
        float                           margin) {
#if defined(RDNA3) || defined(RDNA4)
    constexpr int kLaneWords = kWords / kWave;
    const int lane  = threadIdx.x % kWave;
    const int waves = gridDim.x * (blockDim.x / kWave);
    const int m     = sc->count;
    int held = -1;
    uint32_t planes[kLaneWords][kPlanes];

    for (int j = blockIdx.x * (blockDim.x / kWave) + threadIdx.x / kWave; j < m; j += waves) {
        const int code = list[j];
        const int t    = code / n;
        const int row  = code % n;
        const hs_query & q = sc->query[t];
        if (t != held) {
            #pragma unroll
            for (int i = 0; i < kLaneWords; ++i) {
                const int w = lane + kWave * i;
                #pragma unroll
                for (int b = 0; b < kPlanes; ++b) {
                    planes[i][b] = q.planes[w / 4][b][w % 4];
                }
            }
            held = t;
        }
        int s = 0;
        const uint32_t * bits = rest + (size_t) row * kRestWords + kSignWords;
        #pragma unroll
        for (int i = 0; i < kLaneWords; ++i) {
            const uint32_t c = bits[lane + kWave * i];
            #pragma unroll
            for (int b = 0; b < kPlanes; ++b) {
                s += hs_plane_weight(b) * __builtin_popcount(c & planes[i][b]);
            }
        }
        s = 2 * hs_wave_sum(s) - q.sum;
        float * out = y + (size_t) t * ldy + row;
        const float2 f = scales[row];
        const float one = f.x > 0.0f ? *out / f.x - q.add[1] : 0.0f;
        const float bound = f.y * (2.0f * one + q.delta * (float) s + q.add[2]);
        float v = -INFINITY;
        if (__builtin_amdgcn_readfirstlane(bound >= hs_unkey(sc->lmax[t]) + margin ? 1 : 0) != 0) {
            v = hs_exact_logit<TYPE>(vx, row, x + (size_t) t * kCols, lane);
        }
        if (lane == 0) {
            *out = v;
        }
    }
#else
    GGML_UNUSED(vx); GGML_UNUSED(n); GGML_UNUSED(rest); GGML_UNUSED(scales);
    GGML_UNUSED(x); GGML_UNUSED(y); GGML_UNUSED(ldy); GGML_UNUSED(sc);
    GGML_UNUSED(list); GGML_UNUSED(margin);
    NO_DEVICE_CODE;
#endif
}

static bool build_head_screen_cache(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * src0,
        const ggml_tensor         * src1) {
    cudaStream_t stream = ctx.stream();
    hipStreamCaptureStatus cap_st = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(stream, &cap_st) == hipSuccess && cap_st != hipStreamCaptureStatusNone) {
        return false;
    }

    if (ctx.head_screen == nullptr) {
        ctx.head_screen = new ggml_cuda_head_screen_cache();
    }
    auto & c = *ctx.head_screen;
    c.release(ctx.device);

    const int n = (int) src0->ne[1];
    const size_t sketch_sz  = hs_sketch_bytes(n);
    const size_t scratch_sz = hs_scratch_bytes(n, kScreenTokens);

    c.weight_data = src0->data;
    c.weight_buf  = src0->buffer;
    c.ne00        = src0->ne[0];
    c.ne01        = src0->ne[1];
    c.type        = src0->type;

    ggml_cuda_set_device(ctx.device);

    // Require at least 128 MiB free VRAM headroom after allocating sketch + scratch so tight configs
    // fall back cleanly to full GEMV without OOM.
    size_t mem_free = 0, mem_total = 0;
    if (hipMemGetInfo(&mem_free, &mem_total) != hipSuccess ||
            mem_free < sketch_sz + scratch_sz + (128ULL << 20)) {
        GGML_LOG_WARN("%s: skipping RaBitQ head screen for %dx%d %s (need %.1f + 128.0 MiB, free %.1f MiB)\n",
                __func__, n, kCols, ggml_type_name(src0->type),
                (sketch_sz + scratch_sz) / (1024.0 * 1024.0), mem_free / (1024.0 * 1024.0));
        c.failed = true;
        return false;
    }

    if (hipMalloc(&c.sketch_mem, sketch_sz) != hipSuccess) {
        c.release(ctx.device);
        c.weight_data = src0->data;
        c.weight_buf  = src0->buffer;
        c.ne00        = src0->ne[0];
        c.ne01        = src0->ne[1];
        c.type        = src0->type;
        c.failed      = true;
        return false;
    }
    if (hipMalloc(&c.scratch_mem, scratch_sz) != hipSuccess) {
        c.release(ctx.device);
        c.weight_data = src0->data;
        c.weight_buf  = src0->buffer;
        c.ne00        = src0->ne[0];
        c.ne01        = src0->ne[1];
        c.type        = src0->type;
        c.failed      = true;
        return false;
    }

    // 1. Compute per-column energy and mean from the head weights (stride-16 sample).
    auto * d_energy = static_cast<float *>(c.scratch_mem);
    auto * d_mean   = d_energy + kCols;
    const unsigned col_blocks = (unsigned) ((kCols + 255) / 256);
    if (src0->type == GGML_TYPE_Q6_K) {
        k_hs_col_stats<GGML_TYPE_Q6_K><<<col_blocks, 256, 0, stream>>>(
                src0->data, n, kCols / QK_K, d_energy, d_mean);
    } else {
        k_hs_col_stats<GGML_TYPE_Q8_0><<<col_blocks, 256, 0, stream>>>(
                src0->data, n, kCols / QK8_0, d_energy, d_mean);
    }

    std::vector<float> h_energy(kCols), h_mean(kCols);
    CUDA_CHECK(cudaMemcpyAsync(h_energy.data(), d_energy, kCols * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_mean.data(),   d_mean,   kCols * sizeof(float), cudaMemcpyDeviceToHost, stream));

    // Peek at output_norm weights from src1 (either MUL(rms_norm, output_norm) or GET_ROWS(MUL(...))).
    // Only affects pruning speed, never correctness.
    const ggml_tensor * norm_mul = src1;
    if (norm_mul && norm_mul->op == GGML_OP_GET_ROWS && norm_mul->src[0]) {
        norm_mul = norm_mul->src[0];
    }
    const ggml_tensor * norm_w = nullptr;
    if (norm_mul && norm_mul->op == GGML_OP_MUL && norm_mul->src[1] &&
            norm_mul->src[1]->type == GGML_TYPE_F32 &&
            norm_mul->src[1]->ne[0] == kCols &&
            ggml_is_contiguous(norm_mul->src[1]) &&
            norm_mul->src[1]->data != nullptr) {
        hipPointerAttribute_t attr = {};
        if (hipPointerGetAttributes(&attr, norm_mul->src[1]->data) == hipSuccess &&
                attr.type == hipMemoryTypeDevice && attr.device == ctx.device) {
            norm_w = norm_mul->src[1];
        }
    }

    std::vector<float> h_gain;
    if (norm_w) {
        h_gain.resize(kCols);
        CUDA_CHECK(cudaMemcpyAsync(h_gain.data(), norm_w->data, kCols * sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<float> h_col(kCols, 1.0f);
    const float inv_n = 16.0f / (float) n;
    if (!h_gain.empty()) {
        constexpr float kGain = 2.36f;
        constexpr float kColumn = 0.676f;
        for (int i = 0; i < kCols; ++i) {
            const float rms = sqrtf(fmaxf(h_energy[i] * inv_n, 1e-12f));
            h_col[i] = sqrtf(powf(fabsf(h_gain[i]), kGain) * powf(rms, kColumn - 1.0f));
        }
        if (n == 262144) {
            constexpr std::pair<int, float> kOutliers[] = {
                {2953, 31.1f}, {2643, 5.65f}, {1573, 4.02f}, {729, 3.25f},
                {662,  3.18f}, {2186, 3.06f}, {466,  2.90f}, {1721, 2.77f}
            };
            for (const auto & kv : kOutliers) {
                h_col[kv.first] *= sqrtf(kv.second);
            }
        }
    } else {
        for (int i = 0; i < kCols; ++i) {
            const float rms = sqrtf(fmaxf(h_energy[i] * inv_n, 1e-12f));
            h_col[i] = 1.0f / sqrtf(rms);
        }
    }

    std::vector<float> sorted = h_col;
    std::nth_element(sorted.begin(), sorted.begin() + kCols / 2, sorted.end());
    const float median = sorted[kCols / 2];
    for (float & f : h_col) {
        f = (median > 0.0f && std::isfinite(median) && std::isfinite(f))
                ? std::clamp(f / median, 1.0f / 32.0f, 32.0f)
                : 1.0f;
    }

    double mean_sq = 0.0;
    for (int i = 0; i < kCols; ++i) {
        h_mean[i] *= h_col[i];
        mean_sq += (double) h_mean[i] * (double) h_mean[i];
    }
    const double mean_inv = mean_sq > 0.0 ? 1.0 / sqrt(mean_sq) : 0.0;
    for (int i = 0; i < kCols; ++i) {
        h_mean[i] = (float) ((double) h_mean[i] * mean_inv);
    }

    // 2. Layout sketch memory and build rotated 1-bit + 2-bit codes and error slacks.
    auto * prefix        = static_cast<uint32_t *>(c.sketch_mem);
    auto * rest          = prefix + (size_t) n * kPrefixWords;
    auto * scales        = reinterpret_cast<float2 *>(rest + (size_t) n * kRestWords);
    auto * prefix_scales = reinterpret_cast<float *>(scales + (size_t) n);
    auto * factors       = prefix_scales + (size_t) n;
    auto * direction     = factors + kCols;

    auto * d_peaks = static_cast<uint32_t *>(c.scratch_mem);
    float2 h_slack[3] = {};

    CUDA_CHECK(cudaMemsetAsync(d_peaks, 0, sizeof(h_slack), stream));
    CUDA_CHECK(cudaMemcpyAsync(factors,   h_col.data(),  kCols * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(direction, h_mean.data(), kCols * sizeof(float), cudaMemcpyHostToDevice, stream));

    if (src0->type == GGML_TYPE_Q6_K) {
        k_hs_build<GGML_TYPE_Q6_K><<<n, kThreads, 0, stream>>>(
                src0->data, factors, direction, prefix, rest, prefix_scales, scales, d_peaks);
    } else {
        k_hs_build<GGML_TYPE_Q8_0><<<n, kThreads, 0, stream>>>(
                src0->data, factors, direction, prefix, rest, prefix_scales, scales, d_peaks);
    }

    CUDA_CHECK(cudaMemcpyAsync(h_slack, d_peaks, sizeof(h_slack), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<float> h_inv(kCols);
    for (int i = 0; i < kCols; ++i) {
        h_inv[i] = 1.0f / h_col[i];
    }
    CUDA_CHECK(cudaMemcpyAsync(factors, h_inv.data(), kCols * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    if (!std::isfinite(h_slack[0].x) || !std::isfinite(h_slack[1].x) || !std::isfinite(h_slack[2].x)) {
        c.release(ctx.device);
        c.weight_data = src0->data;
        c.weight_buf  = src0->buffer;
        c.ne00        = src0->ne[0];
        c.ne01        = src0->ne[1];
        c.type        = src0->type;
        c.failed      = true;
        return false;
    }

    c.prefix        = reinterpret_cast<const uint4 *>(prefix);
    c.rest          = rest;
    c.prefix_scales = prefix_scales;
    c.scales        = scales;
    c.columns       = factors;
    c.mean          = direction;
    c.slack[0]      = h_slack[0];
    c.slack[1]      = h_slack[1];
    c.slack[2]      = h_slack[2];
    GGML_LOG_INFO("%s: built 3-stage RaBitQ head screen for %dx%d %s on dev %d (sketch %.1f MiB + scratch %.1f MiB, norm=%s)\n",
            __func__, n, kCols, ggml_type_name(src0->type), ctx.device,
            sketch_sz / (1024.0 * 1024.0), scratch_sz / (1024.0 * 1024.0),
            norm_w ? "yes" : "no");
    return true;
}

template <int... kI>
static void hs_dispatch_screen_rows(
        int rows,
        int blocks,
        cudaStream_t stream,
        const uint4 * prefix,
        const float * prefix_scales,
        float * logits,
        int ldy,
        const hs_scratch * sc,
        int2 * best,
        std::integer_sequence<int, kI...>) {
    ((rows == (kI + 1)
          ? (k_hs_screen<kI + 1><<<blocks, kThreads, 0, stream>>>(prefix, prefix_scales, logits, ldy, sc, best), 0)
          : 0), ...);
}

} // namespace

void ggml_cuda_head_screen_cache_free(ggml_backend_cuda_context & ctx) {
    if (ctx.head_screen != nullptr) {
        ctx.head_screen->release(ctx.device);
        delete ctx.head_screen;
        ctx.head_screen = nullptr;
    }
}

bool ggml_cuda_head_screen_mul_mat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * src0,
        const ggml_tensor         * src1,
        ggml_tensor               * dst) {
    if (ggml_get_op_params_i32(dst, 1) != GGML_HINT_HEAD_SCREEN) {
        return false;
    }
    static const bool off = ggml_env_flag("GGML_CUDA_NO_HEAD_SCREEN", false);
    if (off) {
        return false;
    }

    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    if (warp_size != kWave || !(GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc))) {
        return false;
    }
    if (src0->type != GGML_TYPE_Q6_K && src0->type != GGML_TYPE_Q8_0) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne11 = src1->ne[1];
    if (ne00 != kCols || ne01 < kScreenBlockRows || (ne01 % kScreenBlockRows) != 0 ||
            ne01 > INT_MAX / kScreenTokens || ne11 < 1 || ne11 > kScreenTokens) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (((uintptr_t) src1->data & 15u) != 0) {
        return false;
    }
    if (src0->buffer && ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }

    float margin = -INFINITY;
    memcpy(&margin, &dst->op_params[2], sizeof(float));
    if (!std::isfinite(margin) || margin > 0.0f || margin < -12.0f) {
        return false;
    }

    if (ctx.head_screen == nullptr ||
            ctx.head_screen->weight_data != src0->data ||
            ctx.head_screen->weight_buf  != src0->buffer ||
            ctx.head_screen->ne00        != ne00 ||
            ctx.head_screen->ne01        != ne01 ||
            ctx.head_screen->type        != src0->type) {
        if (!build_head_screen_cache(ctx, src0, src1)) {
            return false;
        }
    }
    if (ctx.head_screen->failed) {
        return false;
    }

    const auto & c = *ctx.head_screen;
    cudaStream_t stream = ctx.stream();
    const int n      = (int) ne01;
    const int rows   = (int) ne11;
    const int blocks = n / kScreenBlockRows;
    const int shards = (blocks + kShardBlocks - 1) / kShardBlocks;

    const size_t entries = (size_t) n * (size_t) rows;
    auto * sc   = static_cast<hs_scratch *>(c.scratch_mem);
    auto * left = reinterpret_cast<int32_t *>(sc + 1);
    auto * list = left + entries;
    auto * best = reinterpret_cast<int2 *>(list + entries);

    const float * x      = (const float *) src1->data;
    float       * logits = (float *) dst->data;

    k_hs_prepare<<<rows, kThreads, 0, stream>>>(
            x, c.columns, c.mean, c.slack[0], c.slack[1], c.slack[2], sc);

    hs_dispatch_screen_rows(
            rows, blocks, stream, c.prefix, c.prefix_scales, logits, n, sc, best,
            std::make_integer_sequence<int, kScreenTokens>{});

    const dim3 peaks((shards + (256 / kWave) - 1) / (256 / kWave), rows, 1);
    if (src0->type == GGML_TYPE_Q6_K) {
        k_hs_peak<GGML_TYPE_Q6_K><<<peaks, 256, 0, stream>>>(src0->data, x, best, blocks, sc);
    } else {
        k_hs_peak<GGML_TYPE_Q8_0><<<peaks, 256, 0, stream>>>(src0->data, x, best, blocks, sc);
    }

    k_hs_select<<<dim3(rows, blocks, 1), 256, 0, stream>>>(n, logits, n, sc, left, margin);

    k_hs_rest<<<dim3(rows, kRestBlocks, 1), kThreads, 0, stream>>>(
            n, c.rest, c.prefix_scales, c.scales, logits, n, sc, left, list, margin);

    if (src0->type == GGML_TYPE_Q6_K) {
        k_hs_exact<GGML_TYPE_Q6_K><<<kExactBlocks, 256, 0, stream>>>(
                src0->data, n, c.rest, c.scales, x, logits, n, sc, list, margin);
    } else {
        k_hs_exact<GGML_TYPE_Q8_0><<<kExactBlocks, 256, 0, stream>>>(
                src0->data, n, c.rest, c.scales, x, logits, n, sc, list, margin);
    }

    return true;
}

#else // !defined(GGML_USE_HIP)

void ggml_cuda_head_screen_cache_free(ggml_backend_cuda_context & ctx) {
    GGML_UNUSED(ctx);
}

bool ggml_cuda_head_screen_mul_mat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * src0,
        const ggml_tensor         * src1,
        ggml_tensor               * dst) {
    GGML_UNUSED(ctx); GGML_UNUSED(src0); GGML_UNUSED(src1); GGML_UNUSED(dst);
    return false;
}

#endif // defined(GGML_USE_HIP)
