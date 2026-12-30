#include "draft-head.cuh"
#include "ggml-env.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

struct ggml_cuda_draft_head_cache {
    const void * weight_data = nullptr;
    const void * weight_buf  = nullptr;
    int64_t      ne00        = 0;
    int64_t      ne01        = 0;
    ggml_type    type        = GGML_TYPE_COUNT;
    int          num_chunks  = 0;
    uint32_t   * bits        = nullptr; // [kSignWords][ne01]
    float      * scale       = nullptr; // [ne01]
    int32_t    * dims        = nullptr; // [kSignDims], ascending
    int32_t    * ids         = nullptr; // [kMaxBatch][num_chunks * kPerChunk]

    void release(int device) {
        if (bits || scale || dims || ids) {
            ggml_cuda_set_device(device);
            if (bits)  { CUDA_CHECK(cudaFree(bits));  bits  = nullptr; }
            if (scale) { CUDA_CHECK(cudaFree(scale)); scale = nullptr; }
            if (dims)  { CUDA_CHECK(cudaFree(dims));  dims  = nullptr; }
            if (ids)   { CUDA_CHECK(cudaFree(ids));   ids   = nullptr; }
        }
        weight_data = nullptr;
        weight_buf  = nullptr;
        ne00        = 0;
        ne01        = 0;
        type        = GGML_TYPE_COUNT;
        num_chunks  = 0;
    }
};

namespace {

constexpr int kSignDims    = 1536;
constexpr int kSignWords   = kSignDims / 32; // 48
constexpr int kSignGroups  = kSignDims / 4;  // 384 (24 KiB LUT)
constexpr int kSignThreads = 1024;
constexpr int kChunkRows   = 2 * kSignThreads; // 2048
constexpr int kPerChunk    = 16;
constexpr int kMaxBatch    = 8;
constexpr int kWave        = 32;

static __device__ __forceinline__ float dh_load_weight_q6_K(const block_q6_K * row_blks, int col) {
    const int b      = col >> 8;
    const int r      = col & 255;
    const int ip     = r >> 7;
    const int rem    = r & 127;
    const int q_slot = rem >> 5;
    const int il     = rem & 31;
    const int is     = (ip << 3) + (q_slot << 1) + (il >> 4);
    const block_q6_K & blk = row_blks[b];
    const int ql_idx = (ip << 6) + ((q_slot & 1) ? 32 : 0) + il;
    const uint8_t ql_nib = (q_slot & 2) ? (blk.ql[ql_idx] >> 4) : (blk.ql[ql_idx] & 0xF);
    const uint8_t qh_bits = (blk.qh[(ip << 5) + il] >> (q_slot << 1)) & 3;
    const int8_t q6 = (int8_t)((ql_nib | (qh_bits << 4)) - 32);
    return __half2float(blk.d) * (float)(blk.scales[is] * q6);
}

static __device__ __forceinline__ float dh_load_weight_q8_0(const block_q8_0 * row_blks, int col) {
    const block_q8_0 & blk = row_blks[col >> 5];
    return __half2float(blk.d) * (float) blk.qs[col & 31];
}

template <ggml_type TYPE>
static __device__ __forceinline__ float dh_load_weight(const void * vx, int row, int col, int n_blocks) {
    if constexpr (TYPE == GGML_TYPE_Q6_K) {
        const block_q6_K * row_blks = ((const block_q6_K *) vx) + (size_t) row * n_blocks;
        return dh_load_weight_q6_K(row_blks, col);
    } else {
        const block_q8_0 * row_blks = ((const block_q8_0 *) vx) + (size_t) row * n_blocks;
        return dh_load_weight_q8_0(row_blks, col);
    }
}

template <ggml_type TYPE>
static __global__ __launch_bounds__(256) void k_draft_head_col_energy(
        const void * __restrict__ vx,
        int n,
        int k,
        int n_blocks,
        float * __restrict__ energy) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= k) {
        return;
    }
    float e = 0.0f;
    for (int row = 0; row < n; row += 16) {
        const float v = dh_load_weight<TYPE>(vx, row, col, n_blocks);
        e = fmaf(v, v, e);
    }
    energy[col] = e;
}

// Interleave vocab rows across shortlist chunks (strided by num_chunks) so frequent low-ID BPE tokens
// spread evenly across all chunks instead of crowding into the first few chunks. Bijection on [0, n).
__host__ __device__ static constexpr int dh_sign_row(int slot, int n) {
    if (n % kChunkRows != 0) {
        return slot;
    }
    const int chunks = n / kChunkRows;
    return (slot % kChunkRows) * chunks + slot / kChunkRows;
}

template <ggml_type TYPE>
static __global__ __launch_bounds__(256) void k_draft_head_build_sign(
        const void * __restrict__ vx,
        int n,
        int n_blocks,
        const int32_t * __restrict__ dims,
        uint32_t * __restrict__ bits,
        float * __restrict__ scale) {
    const int lane = threadIdx.x & (kWave - 1);
    const int slot = blockIdx.x * (blockDim.x / kWave) + (threadIdx.x / kWave);
    if (slot >= n) {
        return;
    }
    const int row = dh_sign_row(slot, n);
    float sum = 0.0f;
    for (int w = lane; w < kSignWords; w += kWave) {
        uint32_t word = 0;
        float a = 0.0f;
        #pragma unroll 4
        for (int i = 0; i < 32; ++i) {
            const int c = dims[w * 32 + i];
            const float v = dh_load_weight<TYPE>(vx, row, c, n_blocks);
            word |= (v >= 0.0f ? 1u : 0u) << i;
            a += fabsf(v);
        }
        bits[(size_t) w * n + slot] = word;
        sum += a;
    }
    sum = warp_reduce_sum<kWave>(sum);
    if (lane == 0) {
        scale[slot] = sum / (float) kSignDims;
    }
}

static __global__ __launch_bounds__(256) void k_draft_head_fill_neginf(
        float * __restrict__ dst,
        int64_t n_elem) {
    const int64_t n_vec = n_elem >> 2;
    const int64_t tid   = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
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

template <bool kPair>
static __global__ __launch_bounds__(kSignThreads, 1) void k_draft_head_sign_shortlist(
        const uint32_t * __restrict__ bits,
        const float    * __restrict__ scale,
        const int32_t  * __restrict__ dims,
        int n,
        int k_embd,
        const float    * __restrict__ x_all,
        int32_t        * __restrict__ ids_all) {
    __shared__ float lut[kSignGroups * 16];
    __shared__ float s_v[kSignThreads / kWave];
    __shared__ int   s_i[kSignThreads / kWave];
    __shared__ int   s_pick;

    const int col = blockIdx.y;
    const float * x = x_all + (size_t) col * k_embd;
    const int num_chunks = (n + kChunkRows - 1) / kChunkRows;
    int32_t * ids = ids_all + (size_t) col * num_chunks * kPerChunk;

    for (int e = threadIdx.x; e < kSignGroups * 16; e += kSignThreads) {
        const int g = e >> 4;
        const int v = e & 15;
        const int4 c = reinterpret_cast<const int4 *>(dims)[g];
        float t = (v & 1) ? x[c.x] : -x[c.x];
        t += (v & 2) ? x[c.y] : -x[c.y];
        t += (v & 4) ? x[c.z] : -x[c.z];
        t += (v & 8) ? x[c.w] : -x[c.w];
        lut[e] = t;
    }
    __syncthreads();

    const int tid  = threadIdx.x;
    const int lane = tid & (kWave - 1);
    const int wave = tid / kWave;

    for (int chunk = blockIdx.x; chunk < num_chunks; chunk += gridDim.x) {
        const int base = chunk * kChunkRows;
        const int r0 = kPair ? base + 2 * tid : base + tid;
        const int r1 = kPair ? r0 + 1         : base + kSignThreads + tid;
        const bool valid0 = r0 < n;
        const bool valid1 = r1 < n;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        #pragma unroll 4
        for (int w = 0; w < kSignWords; ++w) {
            const size_t woff = (size_t) w * n;
            uint32_t word0, word1;
            if constexpr (kPair) {
                const uint2 p2 = valid1
                    ? *reinterpret_cast<const uint2 *>(bits + woff + r0)
                    : make_uint2(valid0 ? bits[woff + r0] : 0u, 0u);
                word0 = p2.x;
                word1 = p2.y;
            } else {
                word0 = valid0 ? bits[woff + r0] : 0u;
                word1 = valid1 ? bits[woff + r1] : 0u;
            }
            const float * l = lut + w * 8 * 16;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc0 += l[j * 16 + ((word0 >> (4 * j)) & 15u)];
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc1 += l[j * 16 + ((word1 >> (4 * j)) & 15u)];
            }
        }
        float v0 = valid0 ? scale[r0] * acc0 : -INFINITY;
        float v1 = valid1 ? scale[r1] * acc1 : -INFINITY;
        if (v0 != v0) { v0 = -INFINITY; }
        if (v1 != v1) { v1 = -INFINITY; }

        for (int r = 0; r < kPerChunk; ++r) {
            float bv = v0;
            int   bi = r0;
            if (v1 > bv || (v1 == bv && r1 < bi)) {
                bv = v1;
                bi = r1;
            }
            #pragma unroll
            for (int off = kWave / 2; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off, kWave);
                const int   oi = __shfl_xor_sync(0xffffffffu, bi, off, kWave);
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
            if (wave == 0) {
                bv = s_v[lane];
                bi = s_i[lane];
                #pragma unroll
                for (int off = kWave / 2; off > 0; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, bv, off, kWave);
                    const int   oi = __shfl_xor_sync(0xffffffffu, bi, off, kWave);
                    if (ov > bv || (ov == bv && oi < bi)) {
                        bv = ov;
                        bi = oi;
                    }
                }
                if (lane == 0) {
                    const int pick = (bi < n && bv > -INFINITY) ? bi : -1;
                    ids[chunk * kPerChunk + r] = pick >= 0 ? dh_sign_row(pick, n) : -1;
                    s_pick = pick;
                }
            }
            __syncthreads();
            const int pick = s_pick;
            if (r0 == pick) { v0 = -INFINITY; }
            if (r1 == pick) { v1 = -INFINITY; }
        }
    }
}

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
            const int8_t q0 = (int8_t)((ql0 & 0xF) | (((qh >> 0) & 3) << 4)) - 32;
            const int8_t q1 = (int8_t)((ql1 & 0xF) | (((qh >> 2) & 3) << 4)) - 32;
            const int8_t q2 = (int8_t)((ql0 >>  4) | (((qh >> 4) & 3) << 4)) - 32;
            const int8_t q3 = (int8_t)((ql1 >>  4) | (((qh >> 6) & 3) << 4)) - 32;
            const float * xp = xb + (ip << 7) + lane;
            blk_sum = fmaf((float)(blk.scales[is + 0] * q0), xp[ 0], blk_sum);
            blk_sum = fmaf((float)(blk.scales[is + 2] * q1), xp[32], blk_sum);
            blk_sum = fmaf((float)(blk.scales[is + 4] * q2), xp[64], blk_sum);
            blk_sum = fmaf((float)(blk.scales[is + 6] * q3), xp[96], blk_sum);
        }
        acc = fmaf(d, blk_sum, acc);
    }
    acc = warp_reduce_sum<kWave>(acc);
    if (lane == 0) {
        dst_all[(size_t) col * n_vocab + row] = acc;
    }
}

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
        return;
    }
    const int n_blocks = k_embd / QK8_0;
    const block_q8_0 * row_blks = ((const block_q8_0 *) vx) + (size_t) row * n_blocks;
    const float * x = x_all + (size_t) col * k_embd;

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
    acc = warp_reduce_sum<kWave>(acc);
    if (lane == 0) {
        dst_all[(size_t) col * n_vocab + row] = acc;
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

    const int n = (int) src0->ne[1];
    const int k = (int) src0->ne[0];
    const int num_chunks = (n + kChunkRows - 1) / kChunkRows;

    ggml_cuda_set_device(ctx.device);

    float * d_energy = nullptr;
    CUDA_CHECK(cudaMalloc(&d_energy, (size_t) k * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c.bits,  (size_t) kSignWords * n * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&c.scale, (size_t) n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&c.dims,  (size_t) kSignDims * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&c.ids,   (size_t) kMaxBatch * num_chunks * kPerChunk * sizeof(int32_t)));

    const unsigned col_blocks = (unsigned) ((k + 255) / 256);
    if (src0->type == GGML_TYPE_Q6_K) {
        k_draft_head_col_energy<GGML_TYPE_Q6_K><<<col_blocks, 256, 0, stream>>>(
                src0->data, n, k, k / QK_K, d_energy);
    } else {
        k_draft_head_col_energy<GGML_TYPE_Q8_0><<<col_blocks, 256, 0, stream>>>(
                src0->data, n, k, k / QK8_0, d_energy);
    }

    std::vector<float> h_energy(k);
    CUDA_CHECK(cudaMemcpyAsync(h_energy.data(), d_energy, (size_t) k * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(d_energy));

    std::vector<int32_t> order(k);
    std::iota(order.begin(), order.end(), 0);
    std::nth_element(order.begin(), order.begin() + kSignDims, order.end(),
            [&](int32_t a, int32_t b) {
                if (h_energy[a] != h_energy[b]) {
                    return h_energy[a] > h_energy[b];
                }
                return a < b;
            });
    order.resize(kSignDims);
    std::sort(order.begin(), order.end());

    CUDA_CHECK(cudaMemcpyAsync(c.dims, order.data(), (size_t) kSignDims * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    const unsigned row_blocks = (unsigned) ((n + (256 / kWave) - 1) / (256 / kWave));
    if (src0->type == GGML_TYPE_Q6_K) {
        k_draft_head_build_sign<GGML_TYPE_Q6_K><<<row_blocks, 256, 0, stream>>>(
                src0->data, n, k / QK_K, c.dims, c.bits, c.scale);
    } else {
        k_draft_head_build_sign<GGML_TYPE_Q8_0><<<row_blocks, 256, 0, stream>>>(
                src0->data, n, k / QK8_0, c.dims, c.bits, c.scale);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    c.weight_data = src0->data;
    c.weight_buf  = src0->buffer;
    c.ne00        = src0->ne[0];
    c.ne01        = src0->ne[1];
    c.type        = src0->type;
    c.num_chunks  = num_chunks;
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
    if (ggml_get_op_params_i32(dst, 1) != 1) {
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
    if (src0->type != GGML_TYPE_Q6_K && src0->type != GGML_TYPE_Q8_0) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne11 = src1->ne[1];
    if (ne00 < kSignDims || (ne00 % QK_K) != 0 || ne01 < 65536 || ne11 < 1 || ne11 > kMaxBatch) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (((uintptr_t) dst->data & 15u) != 0 || ((uintptr_t) src1->data & 15u) != 0) {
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

    const auto & c = *ctx.draft_head;
    cudaStream_t stream = ctx.stream();
    const int n = (int) ne01;
    const int k = (int) ne00;
    const int nb = (int) ne11;
    const int m = c.num_chunks * kPerChunk;

    // 1. Fill output logits with -INFINITY (vectorized float4, ~2 us for 262k rows on R9700).
    const int64_t n_elem = ne01 * ne11;
    const unsigned fill_blocks = (unsigned) std::min<int64_t>((n_elem / 4 + 255) / 256, 4096);
    k_draft_head_fill_neginf<<<std::max(1u, fill_blocks), 256, 0, stream>>>((float *) dst->data, n_elem);

    // 2. Score all vocab rows using the 1-bit sign matrix and select top-16 per 2048-row chunk.
    const unsigned n_sm = (unsigned) std::max(1, ggml_cuda_info().devices[ctx.device].nsm);
    const unsigned chunks = (unsigned) c.num_chunks;
    const unsigned per  = (chunks + n_sm - 1) / n_sm;
    const unsigned gx   = (chunks + per - 1) / per;
    const dim3 sign_grid(gx, (unsigned) nb, 1);
    if ((n & 1) == 0) {
        k_draft_head_sign_shortlist<true><<<sign_grid, kSignThreads, 0, stream>>>(
                c.bits, c.scale, c.dims, n, k, (const float *) src1->data, c.ids);
    } else {
        k_draft_head_sign_shortlist<false><<<sign_grid, kSignThreads, 0, stream>>>(
                c.bits, c.scale, c.dims, n, k, (const float *) src1->data, c.ids);
    }

    // 3. Evaluate exact Q6_K / Q8_0 dot products on the selected shortlist rows and scatter into dst.
    const unsigned gather_bx = (unsigned) ((m + (256 / kWave) - 1) / (256 / kWave));
    const dim3 gather_grid(gather_bx, (unsigned) nb, 1);
    if (src0->type == GGML_TYPE_Q6_K) {
        k_draft_head_gather_gemv_q6_K<<<gather_grid, 256, 0, stream>>>(
                src0->data, k, n, c.ids, m, (const float *) src1->data, (float *) dst->data);
    } else {
        k_draft_head_gather_gemv_q8_0<<<gather_grid, 256, 0, stream>>>(
                src0->data, k, n, c.ids, m, (const float *) src1->data, (float *) dst->data);
    }

    return true;
}
