#include "hy4-kv.cuh"
#include "cpy-utils.cuh"

// the DSA layers' MLA cache keeps the first cells on the card and mirrors every row to
// pinned host memory. The host is mapped into the GPU's address space, so these are ordinary kernels - the store
// writes the host rows over PCIe, the gather reads them - and no host round trip sits between the writes and the
// attention of the same graph.



template<typename T, typename I>
static __global__ void __launch_bounds__(128) hy4_kv_store_kernel(
        const T       * __restrict__ src, const int64_t src_stride,
        const I       * __restrict__ idxs,
        char          * __restrict__ dst, const int64_t dst_stride,
        const int64_t n_embd, const int32_t n_tokens) {
    const int32_t t = blockIdx.x;
    if (t >= n_tokens) {
        return;
    }
    const T    * s = src + (int64_t) t*src_stride;
    char       * d = dst + (int64_t) idxs[t]*dst_stride;
    for (int64_t e = threadIdx.x*8; e < n_embd; e += blockDim.x*8) {
        half h[8];
        for (int i = 0; i < 8; ++i) {
            h[i] = __float2half((float) s[e + i]);
        }
        *reinterpret_cast<uint4 *>(d + e*sizeof(half)) = *reinterpret_cast<const uint4 *>(h);
    }
}

template<typename T>
static __device__ __forceinline__ float hy4_kv_store_to_float(T v);
template<> __device__ __forceinline__ float hy4_kv_store_to_float<float>(float v) { return v; }
template<> __device__ __forceinline__ float hy4_kv_store_to_float<half>(half v) { return __half2float(v); }

template<typename T, typename I>
static __global__ void __launch_bounds__(128) hy4_kv_store_q8_0_kernel(
        const T       * __restrict__ src, const int64_t src_stride,
        const I       * __restrict__ idxs,
        char          * __restrict__ dst, const int64_t dst_stride,
        const int64_t n_embd, const int32_t n_tokens) {
    const int32_t t = blockIdx.x;
    if (t >= n_tokens) {
        return;
    }
    const int32_t lane = threadIdx.x & 31;
    const int32_t warp = threadIdx.x >> 5;
    const T     * s = src + (int64_t) t*src_stride;
    char        * d = dst + (int64_t) idxs[t]*dst_stride;
    const int32_t nb = (int32_t) (n_embd/QK8_0);
    for (int32_t b = warp; b < nb; b += 4) {
        const float v = hy4_kv_store_to_float(s[(int64_t) b*QK8_0 + lane]);
        float amax = fabsf(v);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor(amax, off));
        }
        const float dscale = amax / ((1 << 7) - 1);
        const float id = dscale ? 1.0f/dscale : 0.0f;
        block_q8_0 * bp = (block_q8_0 *) (d + (size_t) b*sizeof(block_q8_0));
        if (lane == 0) {
            bp->d = dscale;
        }
        bp->qs[lane] = (int8_t) roundf(v*id);
    }
}

void ggml_cuda_op_hy4_kv_store(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * k_cur = dst->src[0];
    const ggml_tensor * idxs  = dst->src[1];

    uintptr_t ptr = 0;
    int64_t   dst_stride = 0;
    memcpy(&ptr,        dst->op_params + 0, sizeof(ptr));
    memcpy(&dst_stride, dst->op_params + 2, sizeof(dst_stride));
    const ggml_type dst_type = (ggml_type) ggml_get_op_params_i32(dst, 4);

    const int32_t n_tokens = (int32_t) k_cur->ne[1];
    const int64_t n_embd   = (int64_t) k_cur->ne[0];

    CUDA_CHECK(cudaMemsetAsync(dst->data, 0, sizeof(float), ctx.stream()));

    const auto launch = ggml_cuda_kernel_launch_params(dim3(n_tokens, 1, 1), dim3(128, 1, 1), 0, ctx.stream());
    const bool idx64 = idxs->type == GGML_TYPE_I64;
    if (dst_type == GGML_TYPE_Q8_0) {
        if (k_cur->type == GGML_TYPE_F32) {
            if (idx64) {
                ggml_cuda_kernel_launch(hy4_kv_store_q8_0_kernel<float, int64_t>, launch,
                    (const float *) k_cur->data, k_cur->nb[1]/sizeof(float),
                    (const int64_t *) idxs->data, (char *) ptr, dst_stride, n_embd, n_tokens);
            } else {
                ggml_cuda_kernel_launch(hy4_kv_store_q8_0_kernel<float, int32_t>, launch,
                    (const float *) k_cur->data, k_cur->nb[1]/sizeof(float),
                    (const int32_t *) idxs->data, (char *) ptr, dst_stride, n_embd, n_tokens);
            }
        } else {
            if (idx64) {
                ggml_cuda_kernel_launch(hy4_kv_store_q8_0_kernel<half, int64_t>, launch,
                    (const half *) k_cur->data, k_cur->nb[1]/sizeof(half),
                    (const int64_t *) idxs->data, (char *) ptr, dst_stride, n_embd, n_tokens);
            } else {
                ggml_cuda_kernel_launch(hy4_kv_store_q8_0_kernel<half, int32_t>, launch,
                    (const half *) k_cur->data, k_cur->nb[1]/sizeof(half),
                    (const int32_t *) idxs->data, (char *) ptr, dst_stride, n_embd, n_tokens);
            }
        }
    } else if (k_cur->type == GGML_TYPE_F32) {
        if (idx64) {
            ggml_cuda_kernel_launch(hy4_kv_store_kernel<float, int64_t>, launch,
                (const float *) k_cur->data, k_cur->nb[1]/sizeof(float),
                (const int64_t *) idxs->data, (char *) ptr, dst_stride, n_embd, n_tokens);
        } else {
            ggml_cuda_kernel_launch(hy4_kv_store_kernel<float, int32_t>, launch,
                (const float *) k_cur->data, k_cur->nb[1]/sizeof(float),
                (const int32_t *) idxs->data, (char *) ptr, dst_stride, n_embd, n_tokens);
        }
    } else {
        if (idx64) {
            ggml_cuda_kernel_launch(hy4_kv_store_kernel<half, int64_t>, launch,
                (const half *) k_cur->data, k_cur->nb[1]/sizeof(half),
                (const int64_t *) idxs->data, (char *) ptr, dst_stride, n_embd, n_tokens);
        } else {
            ggml_cuda_kernel_launch(hy4_kv_store_kernel<half, int32_t>, launch,
                (const half *) k_cur->data, k_cur->nb[1]/sizeof(half),
                (const int32_t *) idxs->data, (char *) ptr, dst_stride, n_embd, n_tokens);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}



#define HY4_KV_UNION_NTHR 256

static __global__ void __launch_bounds__(HY4_KV_UNION_NTHR) hy4_kv_mark_kernel(
        const int32_t * __restrict__ cells, const int64_t cb1,
        uint32_t      * __restrict__ bits,
        const int32_t n_first, const int32_t n_kv, const int32_t n_tokens) {
    const int32_t t = blockIdx.x;
    if (t >= n_tokens) {
        return;
    }
    const int32_t * crow  = cells + (int64_t) t*cb1;
    const int32_t   count = crow[0];

    for (int32_t j = 1 + (int32_t) threadIdx.x; j <= count; j += blockDim.x) {
        const int32_t c = crow[j];
        if (c < n_first || c >= n_kv) {
            continue;
        }
        atomicOr(&bits[c >> 5], 1u << (c & 31));
    }
}

// one block: count the set bits per thread's chunk, prefix-sum, then emit ascending. The bitmap's words and bits are
// both ascending, so the union comes out in ascending cell order - the order the MLA list kernel's softmax needs.
static __global__ void __launch_bounds__(HY4_KV_UNION_NTHR) hy4_kv_compact_kernel(
        uint32_t * __restrict__ bits,
        int32_t  * __restrict__ lookup,
        int32_t  * __restrict__ out,
        const int32_t n_words, const int32_t n_cap) {
    __shared__ int32_t sh_cnt[HY4_KV_UNION_NTHR];
    __shared__ int32_t sh_off[HY4_KV_UNION_NTHR];
    __shared__ int32_t sh_total;

    const int32_t tid = threadIdx.x;
    const int32_t nth = blockDim.x;

    const int32_t per = (n_words + nth - 1)/nth;
    const int32_t w0  = tid*per;
    const int32_t w1  = min(w0 + per, n_words);

    int32_t n = 0;
    for (int32_t w = w0; w < w1; ++w) {
        n += __popc(bits[w]);
    }
    sh_cnt[tid] = n;
    __syncthreads();

    if (tid == 0) {
        int32_t acc = 0;
        for (int32_t i = 0; i < nth; ++i) {
            sh_off[i] = acc;
            acc += sh_cnt[i];
        }
        sh_total = acc;
    }
    __syncthreads();

    int32_t pos = sh_off[tid];
    for (int32_t w = w0; w < w1; ++w) {
        uint32_t v = bits[w];
        for (; v; v &= v - 1) {
            const int32_t cell = w*32 + __builtin_ctz(v);
            if (pos < n_cap) {
                lookup[cell] = pos;
                out[1 + pos] = cell;
            } else {
                lookup[cell] = -1;
            }
            ++pos;
        }
    }
    __syncthreads();

    if (tid == 0) {
        const int32_t count = min(sh_total, n_cap);
        out[0] = count;
        for (int32_t i = 1 + count; i <= n_cap; ++i) {
            out[i] = 0;
        }
    }
}

void ggml_cuda_op_hy4_kv_union(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * cells  = dst->src[0];
    ggml_tensor       * bitmap = dst->src[1];
    ggml_tensor       * lookup = dst->src[2];

    const int32_t n_first = ggml_get_op_params_i32(dst, 0);
    const int32_t n_cap   = ggml_get_op_params_i32(dst, 1);
    const int32_t n_kv    = (int32_t) lookup->ne[0];
    const int32_t n_words = (int32_t) bitmap->ne[0];

    CUDA_CHECK(cudaMemsetAsync(bitmap->data, 0, (size_t) n_words*sizeof(int32_t), ctx.stream()));

    const auto mark = ggml_cuda_kernel_launch_params(dim3((unsigned) cells->ne[1], 1, 1), dim3(128, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(hy4_kv_mark_kernel, mark,
        (const int32_t *) cells->data, cells->nb[1]/sizeof(int32_t),
        (uint32_t *) bitmap->data,
        n_first, n_kv, (int32_t) cells->ne[1]);

    const auto compact = ggml_cuda_kernel_launch_params(dim3(1, 1, 1), dim3(HY4_KV_UNION_NTHR, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(hy4_kv_compact_kernel, compact,
        (uint32_t *) bitmap->data,
        (int32_t *) lookup->data,
        (int32_t *) dst->data,
        n_words, n_cap);
    CUDA_CHECK(cudaGetLastError());

}



static __global__ void __launch_bounds__(128) hy4_kv_gather_kernel(
        const int32_t * __restrict__ un,
        const char    * __restrict__ src, const int64_t src_stride,
        char          * __restrict__ dst, const int64_t dst_stride,
        const int32_t n_rows, const int32_t n_cap, const int32_t has_count, const int64_t row_bytes,
        const bool vec16) {
    // grid-stride over the rows: the stream is sized for the cap, so a fixed small grid keeps a short union (a
    // decode step's ~300 cells) from scheduling cap blocks that all exit immediately
    const int32_t count = has_count ? min(un[0], n_cap) : n_rows;
    for (int32_t i = blockIdx.x; i < count; i += gridDim.x) {
        const int32_t cell = un[i + (has_count ? 1 : 0)];
        const char * s = src + (int64_t) cell*src_stride;
        char       * d = dst + (int64_t) i*dst_stride;
        if (vec16) {
            for (int64_t j = threadIdx.x*16; j < row_bytes; j += blockDim.x*16) {
                *reinterpret_cast<uint4 *>(d + j) = *reinterpret_cast<const uint4 *>(s + j);
            }
        } else {
            for (int64_t j = threadIdx.x*4; j < row_bytes; j += blockDim.x*4) {
                *reinterpret_cast<uint32_t *>(d + j) = *reinterpret_cast<const uint32_t *>(s + j);
            }
        }
    }
}

void ggml_cuda_op_hy4_kv_gather(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * un = dst->src[0];

    uintptr_t ptr = 0;
    int64_t   src_stride = 0;
    memcpy(&ptr,        dst->op_params + 0, sizeof(ptr));
    memcpy(&src_stride, dst->op_params + 2, sizeof(src_stride));

    const int32_t n_cap     = (int32_t) dst->ne[1];
    const int32_t n_rows    = (int32_t) un->ne[0];
    const int32_t has_count = ggml_get_op_params_i32(dst, 4);
    const int64_t row_bytes = (int64_t) ggml_row_size(dst->type, dst->ne[0]);
    const bool vec16 = row_bytes % 16 == 0 && src_stride % 16 == 0 && dst->nb[1] % 16 == 0 &&
        ptr % 16 == 0 && (uintptr_t) dst->data % 16 == 0;

    const int max_blocks = 1024;
    const int n_blocks = std::max(1, std::min(n_cap, max_blocks));
    const auto launch = ggml_cuda_kernel_launch_params(dim3(n_blocks, 1, 1), dim3(128, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(hy4_kv_gather_kernel, launch,
        (const int32_t *) un->data,
        (const char *) ptr, src_stride,
        (char *) dst->data, dst->nb[1],
        n_rows, n_cap, has_count, row_bytes, vec16);
    CUDA_CHECK(cudaGetLastError());
}
