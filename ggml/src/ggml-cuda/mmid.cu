#include "common.cuh"
#include "mmid.cuh"

// To reduce shared memory use, store "it" and "iex_used" with 22/10 bits each.
struct mm_ids_helper_store {
    uint32_t data;

    __device__ mm_ids_helper_store(const uint32_t it, const uint32_t iex_used) {
        data = (it & 0x003FFFFF) | (iex_used << 22);
    }

    __device__ uint32_t it() const {
        return data & 0x003FFFFF;
    }

    __device__ uint32_t iex_used() const {
        return data >> 22;
    }
};
static_assert(sizeof(mm_ids_helper_store) == 4, "unexpected size for mm_ids_helper_store");

// the generic path passes 0, which needs no padding since it never groups lanes by token
template <int n> struct mm_ids_pow2 { static constexpr int value = 2*mm_ids_pow2<(n + 1)/2>::value; };
template <>      struct mm_ids_pow2<1> { static constexpr int value = 1; };
template <>      struct mm_ids_pow2<0> { static constexpr int value = 1; };

// Helper function for mul_mat_id, converts ids to a more convenient format.
// ids_src1 describes how to permute the flattened column indices of src1 in order to get a compact src1 tensor sorted by expert.
// ids_dst describes the same mapping but for the dst tensor.
// The upper and lower bounds for the ith expert in the compact src1 tensor are stored in expert_bounds[i:i+1].
template <int n_expert_used_template>
__launch_bounds__(ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mm_ids_helper(
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, int32_t * __restrict__ expert_bounds,
        const int n_tokens, const int n_expert_used_var, const int nchannels_y, const int si1, const int sis1, const bool write_inverse) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int n_expert_used = n_expert_used_template == 0 ? n_expert_used_var : n_expert_used_template;
    const int expert = blockIdx.x;

    // token slots per warp lane group, padded to a power of 2 so a warp divides evenly
    constexpr int neu_padded = mm_ids_pow2<n_expert_used_template>::value;

    extern __shared__ char data_mm_ids_helper[];
    mm_ids_helper_store * store = (mm_ids_helper_store *) data_mm_ids_helper;

    int nex_prev   = 0; // Number of columns for experts with a lower index.
    int it_compact = 0; // Running index for the compact slice of this expert.

    if constexpr (n_expert_used_template == 0) {
        // Generic implementation:
        for (int it = 0; it < n_tokens; ++it) {
            int iex_used = -1; // The index at which the expert is used, if any.
            for (int iex = threadIdx.x; iex < n_expert_used; iex += warp_size) {
                const int expert_used = ids[it*si1 + iex];
                nex_prev += expert_used < expert;
                if (expert_used == expert) {
                    iex_used = iex;
                }
            }

            if (iex_used != -1) {
                store[it_compact] = mm_ids_helper_store(it, iex_used);
            }

            if (warp_reduce_any<warp_size>(iex_used != -1)) {
                it_compact++;
            }
        }
    } else {
        // Implementation optimized for specific numbers of experts used:
        // a warp holds a whole number of token slots, so the slot count is padded to a power of 2
        static_assert(neu_padded <= warp_size && warp_size % neu_padded == 0, "bad n_expert_used");
        for (int it0 = 0; it0 < n_tokens; it0 += warp_size/neu_padded) {
            const int it = it0 + threadIdx.x / neu_padded;

            const int iex = threadIdx.x % neu_padded; // The index at which the expert is used, if any.
            const int expert_used = (neu_padded == n_expert_used || iex < n_expert_used) && it < n_tokens ?
                ids[it*si1 + iex] : INT_MAX;
            const int iex_used = expert_used == expert ? iex : -1;
            nex_prev += expert_used < expert;

            // Whether the threads at this token position have used the expert:
            const int it_compact_add_self = warp_reduce_any<neu_padded>(iex_used != -1);

            // Do a scan over threads at lower token positions in warp to get the correct index for writing data:
            int it_compact_add_lower = 0;
#pragma unroll
            for (int offset = neu_padded; offset < warp_size; offset += neu_padded) {
                const int tmp = __shfl_up_sync(0xFFFFFFFF, it_compact_add_self, offset, warp_size);
                if (threadIdx.x >= static_cast<unsigned int>(offset)) {
                    it_compact_add_lower += tmp;
                }
            }

            if (iex_used != -1) {
                store[it_compact + it_compact_add_lower] = mm_ids_helper_store(it, iex_used);
            }

            // The thread with the highest index in the warp always has the sum over the whole warp, use it to increment all threads:
            it_compact += __shfl_sync(0xFFFFFFFF, it_compact_add_lower + it_compact_add_self, warp_size - 1, warp_size);
        }
    }
    nex_prev = warp_reduce_sum<warp_size>(nex_prev);
    ggml_cuda_syncwarp();

    for (int itc = threadIdx.x; itc < it_compact; itc += warp_size) {
        const mm_ids_helper_store store_it = store[itc];
        const int it       = store_it.it();
        const int iex_used = store_it.iex_used();
        ids_dst[nex_prev + itc] = it*n_expert_used + iex_used;
        // ids_src1 holds the forward map, or the inverse map (token slot -> compact row) for quant dedup
        if (write_inverse) {
            ids_src1[it*n_expert_used + iex_used] = nex_prev + itc;
        } else {
            ids_src1[nex_prev + itc] = it*sis1 + iex_used % nchannels_y;
        }
    }

    if (threadIdx.x != 0) {
        return;
    }

    expert_bounds[expert] = nex_prev;

    if (expert < static_cast<int>(gridDim.x) - 1) {
        return;
    }

    expert_bounds[gridDim.x] = nex_prev + it_compact;
}

// Histogram variant (port of asf0/strix-llama.cpp 5e9c68c22): one block counts every (token, slot) pair per expert in
// shared memory, scans the counts into the bounds and scatters the pairs, O(n_tokens*n_used) work for up to
// MM_IDS_HIST_MAX_EXPERTS experts. The wide kernel below reads every pair once per expert (twice): on gfx1151 with 10 of
// 512 experts it takes 402 us at 4096 tokens against 39 here (52 vs 7 at 512), 96 calls per Swift ubatch.
// The scatter takes a slot with an atomic, so the order of the rows inside one expert's slice varies between runs; every
// consumer computes a row independently of its neighbours (ids_dst / the inverse map carry the position).
static constexpr int MM_IDS_HIST_MAX_EXPERTS = 1024;
static constexpr int MM_IDS_HIST_BLOCK       = 1024; // one thread per expert in the scan
// on gfx1151 (512 experts, 10 used) it is the fastest helper from 8 tokens up: 2.8 / 3.0 / 4.8 / 39 us at 8 / 64 / 256 / 4096
// against 3.2 / 9.3 / 30.5 / 396 for the warp and wide kernels, and MUL_MAT_ID outputs are bit-identical to theirs
static constexpr int MM_IDS_HIST_MIN_DEFAULT = 1;    // tokens

template <int n_expert_used_template>
__launch_bounds__(MM_IDS_HIST_BLOCK, 1)
static __global__ void mm_ids_helper_hist(
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, int32_t * __restrict__ expert_bounds,
        const int n_experts, const int n_tokens, const int n_expert_used_var, const int nchannels_y, const int si1, const int sis1,
        const bool write_inverse) {
    constexpr int warp_size = 32;
    constexpr int n_warps   = MM_IDS_HIST_BLOCK / warp_size;
    static_assert(n_warps <= warp_size, "the block scan reduces the warp sums in one warp");
    const int n_used = n_expert_used_template == 0 ? n_expert_used_var : n_expert_used_template;

    __shared__ int counts[MM_IDS_HIST_MAX_EXPERTS];  // per expert: count, then the slice start
    __shared__ int cursors[MM_IDS_HIST_MAX_EXPERTS];
    __shared__ int warp_sums[n_warps];

    const int tid  = threadIdx.x;
    const int lane = tid % warp_size;
    const int warp = tid / warp_size;

    for (int e = tid; e < n_experts; e += MM_IDS_HIST_BLOCK) {
        counts[e]  = 0;
        cursors[e] = 0;
    }
    __syncthreads();

    // an id outside [0, n_experts) is dropped, as the per-expert kernels drop it, instead of indexing shared memory
    const int n_slots = n_tokens * n_used;
    for (int slot = tid; slot < n_slots; slot += MM_IDS_HIST_BLOCK) {
        const int      it  = slot / n_used;
        const int      iex = slot - it*n_used;
        const unsigned e   = ids[it*si1 + iex];
        if (e < (unsigned) n_experts) {
            atomicAdd(&counts[e], 1);
        }
    }
    __syncthreads();

    // exclusive scan of the counts, one expert per thread
    const int c    = tid < n_experts ? counts[tid] : 0;
    const int incl = warp_prefix_inclusive_sum<int, warp_size>(c);
    if (lane == warp_size - 1) {
        warp_sums[warp] = incl;
    }
    __syncthreads();
    if (warp == 0) {
        const int w = warp_prefix_inclusive_sum<int, warp_size>(lane < n_warps ? warp_sums[lane] : 0);
        if (lane < n_warps) {
            warp_sums[lane] = w;
        }
    }
    __syncthreads();
    const int excl = incl - c + (warp > 0 ? warp_sums[warp - 1] : 0);
    if (tid < n_experts) {
        counts[tid]        = excl;
        expert_bounds[tid] = excl;
        if (tid == n_experts - 1) {
            expert_bounds[n_experts] = excl + c;
        }
    }
    __syncthreads();

    for (int slot = tid; slot < n_slots; slot += MM_IDS_HIST_BLOCK) {
        const int it     = slot / n_used;
        const int iex    = slot - it*n_used;
        const unsigned expert = ids[it*si1 + iex];
        if (expert >= (unsigned) n_experts) {
            continue;
        }
        const int itc = counts[expert] + atomicAdd(&cursors[expert], 1);
        ids_dst[itc] = it*n_used + iex;
        if (write_inverse) {
            ids_src1[it*n_used + iex] = itc;
        } else {
            ids_src1[itc] = it*sis1 + iex % nchannels_y;
        }
    }
}

// Wide variant for large token counts: one block per expert, two passes over the (token, slot) array.
// The warp kernel above runs one wave per expert that walks the tokens two at a time with a shared-memory
// store the size of the ubatch, which makes it superlinear in the ubatch (measured on gfx1151 with 10 of
// 512 experts: 182 us at 1024 tokens, 628 at 2048, 2453 at 4096 = 15% of the device's prefill time).
// Here pass 1 counts the slots below and at this expert, pass 2 does a stable block scan of the matching
// slots and writes them straight to global memory, in the same (token, slot) order as the warp kernel.
template <int block_size>
__launch_bounds__(block_size, 1)
static __global__ void mm_ids_helper_wide(
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, int32_t * __restrict__ expert_bounds,
        const int n_tokens, const int n_expert_used, const int nchannels_y, const int si1, const int sis1, const bool write_inverse) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int n_warps   = block_size / warp_size;
    static_assert(block_size % warp_size == 0, "bad block size");

    const int expert  = blockIdx.x;
    const int n_slots = n_tokens * n_expert_used;
    const int lane    = threadIdx.x % warp_size;
    const int warp    = threadIdx.x / warp_size;

    __shared__ int s_lower[n_warps];
    __shared__ int s_self[n_warps];
    __shared__ int s_scan[n_warps];

    // pass 1: slots that use an expert with a lower index (this expert's offset in the compact tensor) and slots that use this expert
    int n_lower = 0;
    int n_self  = 0;
    for (int slot = threadIdx.x; slot < n_slots; slot += block_size) {
        const int it  = slot / n_expert_used;
        const int iex = slot - it*n_expert_used;
        const int e   = ids[it*si1 + iex];
        n_lower += e < expert;
        n_self  += e == expert;
    }
    n_lower = warp_reduce_sum<warp_size>(n_lower);
    n_self  = warp_reduce_sum<warp_size>(n_self);
    if (lane == 0) {
        s_lower[warp] = n_lower;
        s_self[warp]  = n_self;
    }
    __syncthreads();
    int nex_prev = 0;
    int n_this   = 0;
#pragma unroll
    for (int w = 0; w < n_warps; ++w) {
        nex_prev += s_lower[w];
        n_this   += s_self[w];
    }

    // pass 2: stable compaction of the matching slots
    int base = 0;
    for (int slot0 = 0; slot0 < n_slots; slot0 += block_size) {
        const int slot = slot0 + threadIdx.x;
        int it = 0, iex = 0, flag = 0;
        if (slot < n_slots) {
            it   = slot / n_expert_used;
            iex  = slot - it*n_expert_used;
            flag = ids[it*si1 + iex] == expert;
        }
        const int incl = warp_prefix_inclusive_sum<int, warp_size>(flag);
        if (lane == warp_size - 1) {
            s_scan[warp] = incl;
        }
        __syncthreads();
        int warp_off = 0;
        int total    = 0;
#pragma unroll
        for (int w = 0; w < n_warps; ++w) {
            warp_off += w < warp ? s_scan[w] : 0;
            total    += s_scan[w];
        }
        __syncthreads(); // s_scan is rewritten by the next iteration
        if (flag) {
            const int itc = nex_prev + base + warp_off + incl - 1;
            ids_dst[itc] = it*n_expert_used + iex;
            if (write_inverse) {
                ids_src1[it*n_expert_used + iex] = itc;
            } else {
                ids_src1[itc] = it*sis1 + iex % nchannels_y;
            }
        }
        base += total;
    }

    if (threadIdx.x != 0) {
        return;
    }
    expert_bounds[expert] = nex_prev;
    if (expert == static_cast<int>(gridDim.x) - 1) {
        expert_bounds[gridDim.x] = nex_prev + n_this;
    }
}

// Small-batch sparse variant for high expert counts (e.g. MoE cache banks with > 1024 slots):
// one block ranks the <= MM_IDS_SMALL_MAX_SLOTS (token, slot) pairs in shared memory and fills
// expert_bounds[0..n_experts] via binary search, avoiding launching n_experts separate blocks.
static constexpr int MM_IDS_SMALL_MAX_SLOTS = 512;
static constexpr int MM_IDS_SMALL_BLOCK     = 512;

__launch_bounds__(MM_IDS_SMALL_BLOCK, 1)
static __global__ void mm_ids_helper_small(
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, int32_t * __restrict__ expert_bounds,
        const int n_experts, const int n_tokens, const int n_expert_used, const int nchannels_y, const int si1, const int sis1,
        const bool write_inverse) {
    __shared__ int s_e[MM_IDS_SMALL_MAX_SLOTS];
    __shared__ int s_sorted_e[MM_IDS_SMALL_MAX_SLOTS];
    __shared__ int s_n_valid;

    const int tid     = threadIdx.x;
    const int n_slots = n_tokens * n_expert_used;
    if (tid == 0) {
        s_n_valid = 0;
    }

    int my_it  = 0;
    int my_iex = 0;
    int my_e   = INT_MAX;
    if (tid < n_slots) {
        my_it  = tid / n_expert_used;
        my_iex = tid - my_it * n_expert_used;
        const int e = ids[my_it * si1 + my_iex];
        if ((unsigned) e < (unsigned) n_experts) {
            my_e = e;
        }
        s_e[tid] = my_e;
    }
    __syncthreads();

    if (tid < n_slots && my_e < n_experts) {
        int r = 0;
        for (int j = 0; j < n_slots; ++j) {
            const int ej = s_e[j];
            r += (ej < my_e) || (ej == my_e && j < tid);
        }
        s_sorted_e[r] = my_e;
        ids_dst[r] = my_it * n_expert_used + my_iex;
        if (write_inverse) {
            ids_src1[my_it * n_expert_used + my_iex] = r;
        } else {
            ids_src1[r] = my_it * sis1 + my_iex % nchannels_y;
        }
        atomicAdd(&s_n_valid, 1);
    }
    __syncthreads();

    const int n_valid = s_n_valid;
    for (int e = tid; e <= n_experts; e += MM_IDS_SMALL_BLOCK) {
        int lo = 0;
        int hi = n_valid;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (s_sorted_e[mid] < e) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        expert_bounds[e] = lo;
    }
}

static bool mm_ids_helper_use_hist(const int n_experts, const int n_tokens) {
    static const int min_tokens = (int) ggml_env_int("GGML_CUDA_MMID_HIST_MIN", MM_IDS_HIST_MIN_DEFAULT); // 0 disables the histogram kernel
    // the block scan assumes 32-lane warps
    return min_tokens > 0 && n_tokens >= min_tokens && n_experts <= MM_IDS_HIST_MAX_EXPERTS &&
        ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size == 32;
}

static bool mm_ids_helper_use_wide(const int n_tokens) {
    static const int min_tokens = (int) ggml_env_int("GGML_CUDA_MMID_WIDE_MIN", 512); // 0 disables the wide kernel
    return min_tokens > 0 && n_tokens >= min_tokens;
}

template <int n_expert_used_template>
static void launch_mm_ids_helper(
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, int32_t * __restrict__ expert_bounds,
        const int n_experts, const int n_tokens, const int n_expert_used_var, const int nchannels_y, const int si1, const int sis1, const bool write_inverse, cudaStream_t stream) {
    GGML_ASSERT(n_tokens          < (1 << 22) && "too few bits in mm_ids_helper_store");
    GGML_ASSERT(n_expert_used_var < (1 << 10) && "too few bits in mm_ids_helper_store");

    const int id = ggml_cuda_get_device();
    const int warp_size = ggml_cuda_info().devices[id].warp_size;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
    CUDA_SET_SHARED_MEMORY_LIMIT(mm_ids_helper<n_expert_used_template>, smpbo);

    const dim3 num_blocks(n_experts, 1, 1);
    const dim3 block_size(warp_size, 1, 1);
    const size_t nbytes_shared = n_tokens*sizeof(mm_ids_helper_store);
    GGML_ASSERT(nbytes_shared <= smpbo);
    mm_ids_helper<n_expert_used_template><<<num_blocks, block_size, nbytes_shared, stream>>>
        (ids, ids_src1, ids_dst, expert_bounds, n_tokens, n_expert_used_var, nchannels_y, si1, sis1, write_inverse);
}

void ggml_cuda_launch_mm_ids_helper(
        const int32_t * __restrict__ ids, int32_t * __restrict__ ids_src1, int32_t * __restrict__ ids_dst, int32_t * __restrict__ expert_bounds,
        const int n_experts, const int n_tokens, const int n_expert_used, const int nchannels_y, const int si1, const int sis1, const bool write_inverse, cudaStream_t stream) {
    if (mm_ids_helper_use_hist(n_experts, n_tokens)) {
        switch (n_expert_used) {
            case  8: mm_ids_helper_hist< 8><<<1, MM_IDS_HIST_BLOCK, 0, stream>>>
                (ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse); break;
            case 10: mm_ids_helper_hist<10><<<1, MM_IDS_HIST_BLOCK, 0, stream>>>
                (ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse); break;
            default: mm_ids_helper_hist< 0><<<1, MM_IDS_HIST_BLOCK, 0, stream>>>
                (ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse); break;
        }
        return;
    }
    if (n_experts > MM_IDS_HIST_MAX_EXPERTS && int64_t(n_tokens) * n_expert_used <= MM_IDS_SMALL_MAX_SLOTS) {
        mm_ids_helper_small<<<1, MM_IDS_SMALL_BLOCK, 0, stream>>>
            (ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse);
        return;
    }
    if (mm_ids_helper_use_wide(n_tokens)) {
        constexpr int block_size = 256;
        mm_ids_helper_wide<block_size><<<n_experts, block_size, 0, stream>>>
            (ids, ids_src1, ids_dst, expert_bounds, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse);
        return;
    }
    switch (n_expert_used) {
        case  2:
            launch_mm_ids_helper< 2>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream);
            break;
        case  4:
            launch_mm_ids_helper< 4>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream);
            break;
        case  6:
            launch_mm_ids_helper< 6>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream);
            break;
        case  8:
            launch_mm_ids_helper< 8>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream);
            break;
        case 10:
            launch_mm_ids_helper<10>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream);
            break;
        case 16:
            launch_mm_ids_helper<16>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream);
            break;
        case 32:
            launch_mm_ids_helper<32>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream);
            break;
        default:
            launch_mm_ids_helper< 0>(ids, ids_src1, ids_dst, expert_bounds, n_experts, n_tokens, n_expert_used, nchannels_y, si1, sis1, write_inverse, stream);
            break;
    }
}
