#include "argsort.cuh"
#include "top-k.cuh"

// Adjusted implementation thresholds from #28547, can be overridden at build time
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
// not measured on HIP/MUSA, keep the old split
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 1024
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 512
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC

#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT
#    define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT 4096
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT

// bitonic up to this width while nrows fits in one wave of SMs, 0 disables
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 0
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 1024
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
// DeviceTopK has a race condition before CCCL 3.4.3.
// https://github.com/NVIDIA/cccl/pull/10627
#    if (CCCL_MAJOR_VERSION > 3 || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION > 4) || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 4 && CCCL_PATCH_VERSION >= 3))
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL >= 3.4.3
#endif      // GGML_CUDA_USE_CUB

// max rows for the per-row DeviceTopK / CUB argsort path before switching to radix / bitonic
#ifndef GGML_CUDA_TOP_K_NROWS_THRESHOLD
#    ifdef CUB_TOP_K_AVAILABLE
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 2
#    else
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 1
#    endif
#endif // GGML_CUDA_TOP_K_NROWS_THRESHOLD

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#endif                            // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

struct top_k_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
    int greater_count;
    int equal_count;
};

// the Hy4 indexer score is f16; the selectors read either width.
template<bool SRC16>
static __device__ __forceinline__ float top_k_src_load(const void * src, int64_t i) {
    return SRC16 ? __half2float(((const half *) src)[i]) : ((const float *) src)[i];
}

// the argsort paths only take f32 rows; stage f16 scores into a scratch row-major copy
static __global__ void top_k_f16_to_f32(const half * __restrict__ src, float * __restrict__ dst, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __half2float(src[i]);
    }
}

static __global__ void top_k_radix_init(top_k_radix_state * states, int nrows, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row] = {0, 0, k, 0, 0};
    }
}

template<int BLOCK_SIZE, int RADIX_BITS, bool SRC16>
static __global__ void top_k_radix_histogram(
        const void * __restrict__ src,
        const top_k_radix_state * __restrict__ states,
        int * __restrict__ block_histograms,
        int ncols,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const void * row_src = (const char *) src + (size_t) row * ncols * (SRC16 ? sizeof(half) : sizeof(float));
    __shared__ int histogram[NBINS];

    histogram[tid] = 0;
    __syncthreads();

    const top_k_radix_state state = states[row];
    for (int64_t col = row_block * BLOCK_SIZE + tid;
         col < ncols;
         col += blocks_per_row * BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(top_k_src_load<SRC16>(row_src, col));
        if ((key & state.prefix_mask) == state.prefix) {
            atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
        }
    }
    __syncthreads();

    const size_t histogram_offset =
        ((size_t) row * blocks_per_row + row_block) * NBINS;
    block_histograms[histogram_offset + tid] = histogram[tid];
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_select(
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int histogram[NBINS];

    int count = 0;
    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
        count += block_histograms[offset + tid];
    }
    histogram[tid] = count;
    __syncthreads();

    if (tid == 0) {
        top_k_radix_state state = states[row];
        int bin = NBINS - 1;
        while (bin > 0 && histogram[bin] < state.rank) {
            state.rank -= histogram[bin--];
        }
        state.prefix |= (uint32_t) bin << shift;
        state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        states[row] = state;
    }
}

static __global__ void top_k_radix_reset_counters(top_k_radix_state * states, int nrows) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row].greater_count = 0;
        states[row].equal_count = 0;
    }
}

template<int BLOCK_SIZE, bool SRC16>
static __global__ void top_k_radix_gather(
        const void * __restrict__ src,
        int * __restrict__ dst,
        top_k_radix_state * __restrict__ states,
        int ncols,
        int k,
        int blocks_per_row) {
    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const void * row_src = (const char *) src + (size_t) row * ncols * (SRC16 ? sizeof(half) : sizeof(float));
    int * row_dst = dst + (size_t) row * k;
    top_k_radix_state * state = &states[row];

    // the entries above the k-th key; the ties at the k-th key are gathered separately, in column order
    for (int64_t col = row_block * BLOCK_SIZE + tid;
         col < ncols;
         col += blocks_per_row * BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(top_k_src_load<SRC16>(row_src, col));
        if (key > state->prefix) {
            const int pos = atomicAdd(&state->greater_count, 1);
            row_dst[pos] = col;
        }
    }
}

// gather keys at the threshold in column order.
// Atomic arrival order made the selected set differ from run to run when the k-th key was tied (the Hy4/GLM
// indexer scores whole runs of pools at exactly 0 after the ReLU), and the DSA selection was not reproducible.
template<int BLOCK_SIZE, bool SRC16, bool GREATER>
static __device__ void top_k_gather_keys(
        const void * src, int * dst, int ncols, uint32_t threshold, int limit, int offset) {
    const int tid = threadIdx.x;
    const int lane = tid % warpSize;
    const int warp = tid / warpSize;
    const int nwarps = BLOCK_SIZE / warpSize;
    __shared__ int warp_counts[32];
    int count = 0;

    for (int base = 0; base < ncols && count < limit; base += BLOCK_SIZE) {
        const int col = base + tid;
        const uint32_t key = col < ncols ? top_k_float_to_ordered(top_k_src_load<SRC16>(src, col)) : 0;
        const bool take = col < ncols && (GREATER ? key > threshold : key == threshold);
        const unsigned long long mask = __ballot(take);
        if (lane == 0) {
            warp_counts[warp] = __popcll(mask);
        }
        __syncthreads();
        int before = count;
        for (int w = 0; w < nwarps; ++w) {
            if (w < warp) {
                before += warp_counts[w];
            }
            count += warp_counts[w];
        }
        const unsigned long long lane_mask = (1ULL << lane) - 1;
        const int pos = before + __popcll(mask & lane_mask);
        if (take && pos < limit) {
            dst[offset + pos] = col;
        }
        __syncthreads();
    }
}

template<int BLOCK_SIZE, bool SRC16>
static __global__ void top_k_radix_gather_equal(
        const void * __restrict__ src,
        int * __restrict__ dst,
        const top_k_radix_state * __restrict__ states,
        int ncols,
        int k) {
    const int row = blockIdx.x;
    const top_k_radix_state state = states[row];
    const void * row_src = (const char *) src + (size_t) row * ncols * (SRC16 ? sizeof(half) : sizeof(float));
    top_k_gather_keys<BLOCK_SIZE, SRC16, false>(row_src, dst + (size_t) row * k,
                                                ncols, state.prefix, state.rank, k - state.rank);
}

template<bool SRC16>
static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const void * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS = 1 << RADIX_BITS;
    const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, 64);

    // chunk the rows to bound the histogram memory to 64 MB
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) blocks_per_row * NBINS * sizeof(int), nrows);

    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, chunk_nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, (size_t) chunk_nrows * blocks_per_row * NBINS);
    top_k_radix_state * states = states_alloc.get();
    int * histograms = histograms_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        top_k_radix_init<<<(iter_nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, iter_nrows, k);

        const dim3 row_grid(blocks_per_row * iter_nrows);
        for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
            top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS, SRC16>
                <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                    src, states, histograms, ncols, blocks_per_row, shift);
            top_k_radix_select<BLOCK_SIZE, RADIX_BITS>
                <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(histograms, states, blocks_per_row, shift);
        }

        top_k_radix_reset_counters
            <<<(iter_nrows + BLOCK_SIZE - 1) / BLOCK_SIZE, BLOCK_SIZE, 0, stream>>>(states, iter_nrows);
        top_k_radix_gather<BLOCK_SIZE, SRC16>
            <<<row_grid, BLOCK_SIZE, 0, stream>>>(
                src, dst, states, ncols, k, blocks_per_row);
        top_k_radix_gather_equal<BLOCK_SIZE, SRC16>
            <<<iter_nrows, BLOCK_SIZE, 0, stream>>>(src, dst, states, ncols, k);

        src = (const char *) src + (size_t) ncols * iter_nrows * (SRC16 ? sizeof(half) : sizeof(float));
        dst += (size_t) k     * iter_nrows;
    }
}

// halo-hybrid: single-block top-k for short rows (the DSA indexer's pool selection at decode: k=128 of a few hundred
// to a few thousand pool scores, 1-8 rows). The generic path above costs 4-5 launches plus a pool allocation and a
// strided memcpy per call (~85 us in situ on the R9700); this is one launch of a per-row radix select in shared
// memory followed by a compacting gather. Output order is unspecified, like the CPU op. GGML_CUDA_NO_TOPK_SMALL=1
// restores the generic path.
template<int BLOCK_SIZE, bool SRC16>
static __global__ void top_k_small(const void * __restrict__ src, int * __restrict__ dst, const int ncols, const int k) {
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS      = 1 << RADIX_BITS;
    __shared__ int histogram[NBINS];
    __shared__ int s_rank;
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_prefix_mask;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const void * row_src = (const char *) src + (size_t) row * ncols * (SRC16 ? sizeof(half) : sizeof(float));
    int * row_dst = dst + (size_t) row * k;

    if (tid == 0) {
        s_rank = k; s_prefix = 0; s_prefix_mask = 0;
    }
    __syncthreads();

    // 4 passes of 8 bits, most significant first: after each pass the prefix identifies the bin that holds the k-th
    // largest key, and rank is how many of the keys inside that bin still have to be taken
    for (int shift = 24; shift >= 0; shift -= RADIX_BITS) {
        for (int b = tid; b < NBINS; b += BLOCK_SIZE) {
            histogram[b] = 0;
        }
        __syncthreads();
        const uint32_t prefix = s_prefix, prefix_mask = s_prefix_mask;
        for (int col = tid; col < ncols; col += BLOCK_SIZE) {
            const uint32_t key = top_k_float_to_ordered(top_k_src_load<SRC16>(row_src, col));
            if ((key & prefix_mask) == prefix) {
                atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int rank = s_rank;
            int bin = NBINS - 1;
            while (bin > 0 && histogram[bin] < rank) {
                rank -= histogram[bin--];
            }
            s_rank        = rank;
            s_prefix      = prefix | ((uint32_t) bin << shift);
            s_prefix_mask = prefix_mask | ((uint32_t) (NBINS - 1) << shift);
        }
        __syncthreads();
    }

    // threshold = the k-th largest key; every key above it is taken, and `rank` of the keys equal to it
    const uint32_t threshold = s_prefix;
    const int      n_equal   = s_rank;
    const int      n_greater = k - n_equal;
    top_k_gather_keys<BLOCK_SIZE, SRC16, true>(row_src, row_dst, ncols, threshold, n_greater, 0);
    __syncthreads();
    top_k_gather_keys<BLOCK_SIZE, SRC16, false>(row_src, row_dst, ncols, threshold, n_equal, n_greater);
}

static bool top_k_small_enabled() {
    static const bool disabled = ggml_env_flag("GGML_CUDA_NO_TOPK_SMALL", false);
    return !disabled;
}

// halo-hybrid: two-stage block-parallel top-k for small k (e.g. MTP draft top-k=10..20 and target sampling top-k<=32
// over 248K vocabulary rows). Reads src once in coalesced order with deterministic lower-index tie-breaking via packed
// (ordered_key, ~col) keys (2 launches instead of top_k_radix_cuda's 12 launches + 970-barrier single-block gather).
static __device__ __forceinline__ uint64_t top_k_pack(float val, int col) {
    const uint32_t key = top_k_float_to_ordered(val);
    return ((uint64_t) key << 32) | (uint32_t) (~(uint32_t) col);
}

static __device__ __forceinline__ uint64_t top_k_shfl_xor_u64(uint64_t v, int mask) {
    const uint32_t lo = __shfl_xor((uint32_t) (v & 0xFFFFFFFFULL), mask);
    const uint32_t hi = __shfl_xor((uint32_t) (v >> 32), mask);
    return ((uint64_t) hi << 32) | lo;
}

template<int BLOCK_SIZE>
static __device__ __forceinline__ uint64_t top_k_block_max_u64(uint64_t val, uint64_t * s_warp) {
    const int tid    = threadIdx.x;
    const int lane   = tid % warpSize;
    const int warp   = tid / warpSize;
    const int nwarps = BLOCK_SIZE / warpSize;

    for (int mask = warpSize / 2; mask > 0; mask >>= 1) {
        const uint64_t other = top_k_shfl_xor_u64(val, mask);
        if (other > val) { val = other; }
    }
    if (lane == 0) {
        s_warp[warp] = val;
    }
    __syncthreads();
    if (warp == 0) {
        uint64_t wmax = lane < nwarps ? s_warp[lane] : 0ULL;
        for (int mask = warpSize / 2; mask > 0; mask >>= 1) {
            const uint64_t other = top_k_shfl_xor_u64(wmax, mask);
            if (other > wmax) { wmax = other; }
        }
        if (lane == 0) {
            s_warp[0] = wmax;
        }
    }
    __syncthreads();
    return s_warp[0];
}

template<bool SRC16, int BLOCK_SIZE, int MAX_ITEMS>
static __global__ void top_k_small_k_stage1(
        const void * __restrict__ src,
        uint64_t * __restrict__ tmp,
        int ncols, int k, int blocks_per_row) {
    __shared__ uint64_t s_warp[BLOCK_SIZE / 32];

    const int row       = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid       = threadIdx.x;
    const int stride    = blocks_per_row * BLOCK_SIZE;
    const char * row_src = (const char *) src + (size_t) row * ncols * (SRC16 ? sizeof(half) : sizeof(float));

    uint64_t v[MAX_ITEMS];
    #pragma unroll
    for (int j = 0; j < MAX_ITEMS; ++j) {
        const int col = row_block * BLOCK_SIZE + tid + j * stride;
        v[j] = col < ncols ? top_k_pack(top_k_src_load<SRC16>(row_src, col), col) : 0ULL;
    }

    uint64_t * out = tmp + ((size_t) row * blocks_per_row + row_block) * k;
    for (int step = 0; step < k; ++step) {
        uint64_t best_p = 0ULL;
        int      best_j = 0;
        #pragma unroll
        for (int j = 0; j < MAX_ITEMS; ++j) {
            if (v[j] > best_p) {
                best_p = v[j];
                best_j = j;
            }
        }
        const uint64_t bmax = top_k_block_max_u64<BLOCK_SIZE>(best_p, s_warp);
        if (bmax == 0ULL) {
            if (tid == 0) { out[step] = 0ULL; }
            continue;
        }
        if (best_p == bmax) {
            v[best_j] = 0ULL;
            out[step] = bmax;
        }
    }
}

template<int BLOCK_SIZE, int MAX_ITEMS>
static __global__ void top_k_small_k_stage2(
        const uint64_t * __restrict__ tmp,
        int * __restrict__ dst,
        int n_cand, int k) {
    __shared__ uint64_t s_warp[BLOCK_SIZE / 32];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const uint64_t * row_tmp = tmp + (size_t) row * n_cand;
    int * row_dst = dst + (size_t) row * k;

    uint64_t v[MAX_ITEMS];
    #pragma unroll
    for (int j = 0; j < MAX_ITEMS; ++j) {
        const int idx = tid + j * BLOCK_SIZE;
        v[j] = idx < n_cand ? row_tmp[idx] : 0ULL;
    }

    for (int step = 0; step < k; ++step) {
        uint64_t best_p = 0ULL;
        int      best_j = 0;
        #pragma unroll
        for (int j = 0; j < MAX_ITEMS; ++j) {
            if (v[j] > best_p) {
                best_p = v[j];
                best_j = j;
            }
        }
        const uint64_t bmax = top_k_block_max_u64<BLOCK_SIZE>(best_p, s_warp);
        if (bmax == 0ULL) {
            break;
        }
        if (best_p == bmax) {
            v[best_j] = 0ULL;
            row_dst[step] = (int) (~(uint32_t) (bmax & 0xFFFFFFFFULL));
        }
    }
}

template<bool SRC16>
static void top_k_small_k_cuda(
        ggml_cuda_pool & pool,
        const void * src, int * dst, int ncols, int nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int MAX_S1     = 8;   // 256 * 8 = 2048 elements/block -> up to 262,144 cols at 128 blocks
    const int min_blocks     = (ncols + BLOCK_SIZE * MAX_S1 - 1) / (BLOCK_SIZE * MAX_S1);
    const int blocks_per_row = std::min(128, std::max(min_blocks, std::min(64, (ncols + BLOCK_SIZE - 1) / BLOCK_SIZE)));
    const int n_cand         = blocks_per_row * k;

    ggml_cuda_pool_alloc<uint64_t> tmp_alloc(pool, (size_t) nrows * n_cand);
    uint64_t * tmp = tmp_alloc.get();

    top_k_small_k_stage1<SRC16, BLOCK_SIZE, MAX_S1>
        <<<nrows * blocks_per_row, BLOCK_SIZE, 0, stream>>>(src, tmp, ncols, k, blocks_per_row);
    if (n_cand <= BLOCK_SIZE * 8) {
        top_k_small_k_stage2<BLOCK_SIZE, 8><<<nrows, BLOCK_SIZE, 0, stream>>>(tmp, dst, n_cand, k);
    } else {
        top_k_small_k_stage2<BLOCK_SIZE, 16><<<nrows, BLOCK_SIZE, 0, stream>>>(tmp, dst, n_cand, k);
    }
}

static void top_k_argsort_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, bool use_cub, cudaStream_t stream) {
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) ncols * sizeof(int), nrows);

    ggml_cuda_pool_alloc<int> tmp_alloc(pool, (size_t) ncols * chunk_nrows);
    int * tmp = tmp_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        if (use_cub) {
#ifdef GGML_CUDA_USE_CUB
            argsort_f32_i32_cuda_cub(pool, src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
#else
            GGML_ABORT("CUB is not available");
#endif // GGML_CUDA_USE_CUB
        } else {
            argsort_f32_i32_cuda_bitonic(src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst, k * sizeof(int), tmp, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();
    const bool src16 = src0->type == GGML_TYPE_F16;
    ggml_cuda_pool_alloc<float> src_f32_alloc;

    // the argsort/CUB paths read f32 rows; stage f16 scores once before those paths
    auto stage_f32 = [&]() -> const float * {
        if (!src16) {
            return (const float *) src0->data;
        }
        src_f32_alloc.alloc(pool, (size_t) ncols * nrows);
        top_k_f16_to_f32<<<(int) ((ncols*nrows + 255) / 256), 256, 0, stream>>>(
            (const half *) src0->data, src_f32_alloc.get(), ncols*nrows);
        return src_f32_alloc.get();
    };

#if defined(GGML_USE_HIP)
    if (top_k_small_enabled() && nrows <= 64 && k >= 1 && k <= 32 && ncols > 4096 && ncols <= 262144 && k <= ncols) {
        if (src16) {
            top_k_small_k_cuda<true>(pool, src0->data, dst_d, (int) ncols, (int) nrows, (int) k, stream);
        } else {
            top_k_small_k_cuda<false>(pool, src0->data, dst_d, (int) ncols, (int) nrows, (int) k, stream);
        }
        return;
    }
    if (top_k_small_enabled() && nrows <= 64 && ncols <= 16384 && k <= ncols) {
        if (src16) {
            top_k_small<512, true><<<nrows, 512, 0, stream>>>((const void *) src0->data, dst_d, (int) ncols, (int) k);
        } else {
            top_k_small<512, false><<<nrows, 512, 0, stream>>>((const void *) src0->data, dst_d, (int) ncols, (int) k);
        }
        return;
    }
#endif // defined(GGML_USE_HIP)

    const int device = ggml_cuda_get_device();

#ifdef CUB_TOP_K_AVAILABLE
    // a single row always uses DeviceTopK if available
    const bool bitonic_short    = nrows > 1 && ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#else
    const bool bitonic_short    = ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#endif // CUB_TOP_K_AVAILABLE
    const bool bitonic_few_rows = nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
                                  ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS &&
                                  nrows <= ggml_cuda_info().devices[device].nsm;

    if (bitonic_short || bitonic_few_rows) {
        // the padded row must fit in shared memory
        const int ncols_pad = next_power_of_2(ncols);
        if (ncols_pad * sizeof(int) <= ggml_cuda_info().devices[device].smpb) {
            top_k_argsort_cuda(pool, stage_f32(), dst_d, ncols, nrows, k, false, stream);
            return;
        }
    }

    if (nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD) {
        if (src16) {
            top_k_radix_cuda<true>(pool, src0->data, dst_d, ncols, nrows, k, stream);
        } else {
            top_k_radix_cuda<false>(pool, src0->data, dst_d, ncols, nrows, k, stream);
        }
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Assess perf of `DeviceBatchedTopK` for multi-row TopK & CCCL >= 3.5.0, re-running perf sweep of https://github.com/ggml-org/llama.cpp/pull/28713
    const float * src_f32 = stage_f32();
    for (int64_t i = 0; i < nrows; i++) {
        top_k_cub(pool, src_f32 + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    if (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT) {
        top_k_argsort_cuda(pool, stage_f32(), dst_d, ncols, nrows, k, true, stream);
    } else {
        if (src16) {
            top_k_radix_cuda<true>(pool, src0->data, dst_d, ncols, nrows, k, stream);
        } else {
            top_k_radix_cuda<false>(pool, src0->data, dst_d, ncols, nrows, k, stream);
        }
    }
#else                             // GGML_CUDA_USE_CUB
    if (src16) {
        top_k_radix_cuda<true>(pool, src0->data, dst_d, ncols, nrows, k, stream);
    } else {
        top_k_radix_cuda<false>(pool, src0->data, dst_d, ncols, nrows, k, stream);
    }
#endif                            // CUB_TOP_K_AVAILABLE
}
