// GGML_OP_HY4_KPOOL - the Hy4 Flash pooled indexer key in one pass.
#include "hy4-kpool.cuh"
#include "convert.cuh"

#include <cfloat>
#include <cstring>

#define HY4_KPOOL_NTHR 128
#define HY4_KPOOL_R_MAX 8

// one block per pool, one thread per channel. The per-pool RMS reduction needs the whole pooled row, so keep it in
// shared memory instead of launching a separate norm and weight multiply.
template <typename T, int R>
static __global__ void __launch_bounds__(HY4_KPOOL_NTHR) hy4_kpool_kernel(
        const char * __restrict__ k, const int64_t kb1,
        const int32_t * __restrict__ idx,
        const float * __restrict__ ape,
        const float * __restrict__ norm_w,
        const int32_t * __restrict__ pos,
        float * __restrict__ dst, const int64_t db1,
        const int d, const int n_pool, const float eps, const int n_rot, const float theta_scale) {
    __shared__ float s_pooled[HY4_KPOOL_NTHR];
    __shared__ float s_scale;

    const int p = blockIdx.x;
    const int c = threadIdx.x;
    (void) n_pool;

    if (c < d) {
        const int32_t * members = idx + (int64_t) p*R;
        float logits[R];
        float vals[R];
        float mx = -FLT_MAX;
#pragma unroll
        for (int j = 0; j < R; ++j) {
            const int32_t cell = members[j];
            const T * row = (const T *) (k + (int64_t) cell*kb1);
            vals[j]   = ggml_cuda_cast<float>(row[c]);
            logits[j] = ggml_cuda_cast<float>(row[d + c]) + ape[c + (int64_t) j*d];
            mx = fmaxf(mx, logits[j]);
        }

        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < R; ++j) {
            logits[j] = expf(logits[j] - mx);
            sum += logits[j];
        }

        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < R; ++j) {
            acc += vals[j] * (logits[j]/sum);
        }
        s_pooled[c] = acc;
    }
    __syncthreads();

    if (c == 0) {
        float ss = 0.0f;
        for (int i = 0; i < d; ++i) {
            ss += s_pooled[i]*s_pooled[i];
        }
        s_scale = 1.0f/sqrtf(ss/d + eps);
    }
    __syncthreads();

    if (c < d) {
        s_pooled[c] = s_pooled[c]*s_scale*norm_w[c];
    }
    __syncthreads();

    const int n_keep = d - n_rot;
    if (c < n_keep) {
        dst[p*db1 + c] = s_pooled[c];
    } else if (n_rot > 0 && c < d && ((c - n_keep) & 1) == 0) {
        const int   pair  = (c - n_keep)/2;
        const float theta = (float) pos[p]*powf(theta_scale, pair);
        const float cs = cosf(theta);
        const float sn = sinf(theta);
        const float x0 = s_pooled[c  ];
        const float x1 = s_pooled[c+1];
        dst[p*db1 + c  ] = x0*cs - x1*sn;
        dst[p*db1 + c+1] = x0*sn + x1*cs;
    }
}

template <typename T>
static void hy4_kpool_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst, int r) {
    const ggml_tensor * k      = dst->src[0];
    const ggml_tensor * idx    = dst->src[1];
    const ggml_tensor * ape    = dst->src[2];
    const ggml_tensor * norm_w = dst->src[3];

    const float * params = (const float *) dst->op_params;
    const float eps = params[0];
    const int   n_rot = (int) params[1];
    const float theta_scale = n_rot ? powf(params[2], -2.0f/n_rot) : 0.0f;
    const int32_t * pos = dst->src[4] ? (const int32_t *) dst->src[4]->data : nullptr;

    const dim3 grid((unsigned) dst->ne[1], 1, 1);
    const dim3 block(HY4_KPOOL_NTHR, 1, 1);
    const int  d    = (int) dst->ne[0];
    const int64_t kb1 = (int64_t) (k->ne[1] == 1 ? k->nb[2] : k->nb[1]);

#define HY4_KPOOL_CASE(R) \
    case R: \
        hy4_kpool_kernel<T, R><<<grid, block, 0, ctx.stream()>>>( \
            (const char *) k->data, kb1, (const int32_t *) idx->data, \
            (const float *) ape->data, (const float *) norm_w->data, pos, \
            (float *) dst->data, dst->nb[1]/sizeof(float), d, (int) dst->ne[1], eps, n_rot, theta_scale); \
        break

    switch (r) {
        HY4_KPOOL_CASE(1);
        HY4_KPOOL_CASE(2);
        HY4_KPOOL_CASE(4);
        HY4_KPOOL_CASE(8);
    default:
        GGML_ABORT("hy4_kpool: unsupported pool size %d", r);
    }
#undef HY4_KPOOL_CASE

    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_op_hy4_kpool(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * k = dst->src[0];

    if (k->type == GGML_TYPE_F16) {
        hy4_kpool_launch<half>(ctx, dst, (int) dst->src[1]->ne[0]);
    } else {
        hy4_kpool_launch<float>(ctx, dst, (int) dst->src[1]->ne[0]);
    }
}



#define HY4_CELL_NTHR 256
#define HY4_CELL_TABLE 4096

// the indexer score is f16 on the Hy4 graph; the mask/list builders read either width
template<bool SCORE16>
static __device__ __forceinline__ float hy4_score_at(const char * p) {
    return SCORE16 ? __half2float(*(const half *) p) : *(const float *) p;
}



// One block per token. The dense compact-list scan the kernel replaces lists a token's picked cells in ascending
// cell order, and the MLA64 kernel's running-max softmax is sensitive to that order (a reordering alone moves the
// model's logits; measured as ~0.12 KL at 2K), so the picks are sorted by pool first. Pools are kpool consecutive
// ranks of the token's own sequence and the tail is the token's own group, so ascending pool id is ascending cell.
#define HY4_CELL_LIST_NTHR 256

// bitonic sort of the padded pick ids in shared memory; descending=0 sorts ascending
static __device__ void hy4_cell_list_sort(int32_t * ids, const int n) {
    for (int k = 2; k <= n; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = threadIdx.x; i < n; i += blockDim.x) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool ascending = ((i & k) == 0);
                    const int32_t a = ids[i];
                    const int32_t b = ids[ixj];
                    if ((a > b) == ascending) {
                        ids[i]   = b;
                        ids[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
}

template<bool SCORE16>
static __global__ void __launch_bounds__(HY4_CELL_LIST_NTHR) hy4_cell_list_kernel(
        const int32_t * __restrict__ pool_idxs, const int64_t pb1,
        const int32_t * __restrict__ top_k,     const int64_t tb1,
        const void    * __restrict__ score,     const int64_t sb1, const int64_t ss0,
        const int32_t * __restrict__ pool_pos,
        const int32_t * __restrict__ pos_q,
        const int32_t * __restrict__ tail,      const int64_t xb1,
        int32_t       * __restrict__ dst,       const int64_t db1,
        const int n_top, const int n_pool, const int n_planes, const int n_tokens,
        const int kpool, const int n_sel, const int n_sort) {
    extern __shared__ int32_t ids[];
    const int t = blockIdx.x;

    const int32_t * krow = top_k + (int64_t) t*tb1;
    const char    * srow = (const char *) score + (int64_t) t*sb1;
    int32_t       * drow = dst   + (int64_t) t*db1;

    for (int i = threadIdx.x; i < n_sort; i += blockDim.x) {
        ids[i] = i < n_top ? krow[i] : INT32_MAX;
    }
    __syncthreads();

    hy4_cell_list_sort(ids, n_sort);

    if (threadIdx.x != 0) {
        return;
    }

    // a pick scored -inf is not visible to this token; its pool starts after the query or is another sequence's
    const int32_t qt = pos_q[t];
    int count = 0;
    for (int i = 0; i < n_top; ++i) {
        const int32_t pool = ids[i];
        if (pool < 0 || pool >= n_pool) {
            continue;
        }
        if (!(hy4_score_at<SCORE16>(srow + pool*ss0) > -INFINITY)) {
            continue;
        }
        const int32_t pt = pool_pos[pool];
        if (pt > qt) {
            continue;
        }
        bool vis = true;
        for (int k = 1; k < n_planes && k < 3 && vis; ++k) {
            vis = pool_pos[(int64_t) k*n_pool + pool] <= pos_q[(int64_t) k*n_tokens + t];
        }
        if (!vis) {
            continue;
        }
        for (int m = 0; m < kpool; ++m) {
            drow[1 + count++] = pool_idxs[(int64_t) pool*pb1 + m];
        }
    }

    // the tail is the token's own group, after every pick, and non-decreasing; only the token's own cell repeats
    if (tail != nullptr) {
        const int32_t * xrow = tail + (int64_t) t*xb1;
        for (int m = 0; m < kpool; ++m) {
            bool dup = false;
            for (int j = 0; j < m; ++j) {
                dup = dup || xrow[j] == xrow[m];
            }
            if (!dup) {
                drow[1 + count++] = xrow[m];
            }
        }
    }

    drow[0] = count;
    for (int i = 1 + count; i <= n_sel; ++i) {
        drow[i] = -1;
    }
}

void ggml_cuda_op_hy4_cell_list(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * pool_idxs = dst->src[0];
    const ggml_tensor * top_k     = dst->src[1];
    const ggml_tensor * score     = dst->src[2];
    const ggml_tensor * pool_pos  = dst->src[3];
    const ggml_tensor * pos_q     = dst->src[4];
    const ggml_tensor * tail      = dst->src[5];

    // the sort pads to a power of two, at least one element
    int n_sort = 1;
    while (n_sort < (int) top_k->ne[0]) {
        n_sort <<= 1;
    }

    const dim3 grid((unsigned) dst->ne[1], 1, 1);
    const dim3 block(HY4_CELL_LIST_NTHR, 1, 1);
    ggml_cuda_kernel_launch_params launch_params(grid, block, (size_t) n_sort*sizeof(int32_t), ctx.stream());
    auto launch = [&](auto kernel) {
    ggml_cuda_kernel_launch(kernel, launch_params,
        (const int32_t *) pool_idxs->data, pool_idxs->nb[1]/sizeof(int32_t),
        (const int32_t *) top_k->data,     top_k->nb[1]/sizeof(int32_t),
        (const void    *) score->data,     score->nb[1], score->nb[0],
        (const int32_t *) pool_pos->data,
        (const int32_t *) pos_q->data,
        tail ? (const int32_t *) tail->data : nullptr, tail ? tail->nb[1]/sizeof(int32_t) : 0,
        (int32_t *) dst->data, dst->nb[1]/sizeof(int32_t),
        (int) top_k->ne[0], (int) score->ne[0], (int) (pool_pos->ne[0] / score->ne[0]),
        (int) top_k->ne[1], ggml_get_op_params_i32(dst, 0), (int) dst->ne[0] - 1, n_sort);
    };
    if (score->type == GGML_TYPE_F16) {
        launch(hy4_cell_list_kernel<true>);
    } else {
        launch(hy4_cell_list_kernel<false>);
    }
    CUDA_CHECK(cudaGetLastError());
}



// One block per drafter tap row. The columns are the picks' cells; a column is 0 when its pick is live and its cell
// is visible and not already kept in this row, -inf otherwise. This is the visibility the DFly2 taps used to read
// from the dense [n_kv, n_tokens] DSA mask, computed from the picks and positions.
template<bool SCORE16>
static __global__ void __launch_bounds__(HY4_CELL_NTHR) hy4_cell_mask_kernel(
        const int32_t * __restrict__ cells,    const int64_t cb1,
        const int32_t * __restrict__ top_k,    const int64_t tb1,
        const void    * __restrict__ score,    const int64_t sb1, const int64_t ss0,
        const int32_t * __restrict__ pool_pos,
        const int32_t * __restrict__ pos_q,
        float         * __restrict__ dst,      const int64_t db1,
        const int n_sel, const int n_top, const int n_pool, const int n_planes,
        const int n_tokens, const int kpool, const int tail, const int row0) {
    __shared__ int seen[HY4_CELL_TABLE];
    const int tid = threadIdx.x;
    const int r   = blockIdx.x;

    for (int i = tid; i < HY4_CELL_TABLE; i += HY4_CELL_NTHR) {
        seen[i] = -1;
    }
    __syncthreads();

    const int     t     = row0 + r;
    const int     n_hist = kpool*n_top;
    const int32_t * crow = cells    + (int64_t) t*cb1;
    const int32_t * krow = top_k    + (int64_t) t*tb1;
    const char    * srow = (const char *) score + (int64_t) t*sb1;
    const int32_t * qpos = pos_q    + t;
    float         * drow = dst      + (int64_t) r*db1;

    GGML_UNUSED(tail);

    const int32_t qt = qpos[0];
    for (int j = tid; j < n_sel; j += HY4_CELL_NTHR) {
        bool live = true;
        if (j < n_hist) {
            const int32_t pool = krow[j/kpool];
            live = pool >= 0 && pool < n_pool && hy4_score_at<SCORE16>(srow + pool*ss0) > -INFINITY;
            if (live) {
                live = pool_pos[pool] <= qt;
                for (int k = 1; live && k < n_planes && k < 3; ++k) {
                    live = pool_pos[(int64_t) k*n_pool + pool] <= qpos[(int64_t) k*n_tokens];
                }
            }
        }
        float val = -INFINITY;
        if (live) {
            const int32_t c = crow[j];
            uint32_t h = (uint32_t) c & (HY4_CELL_TABLE - 1);
            for (int probe = 0; probe < HY4_CELL_TABLE; ++probe) {
                const int old = atomicCAS(&seen[h], -1, c);
                if (old == -1) {
                    val = 0.0f;
                    break;
                }
                if (old == c) {
                    break;
                }
                h = (h + 1) & (HY4_CELL_TABLE - 1);
            }
        }
        drow[j] = val;
    }
}

void ggml_cuda_op_hy4_cell_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * cells    = dst->src[0];
    const ggml_tensor * top_k    = dst->src[1];
    const ggml_tensor * score    = dst->src[2];
    const ggml_tensor * pool_pos = dst->src[3];
    const ggml_tensor * pos_q    = dst->src[4];

    const dim3 grid((unsigned) dst->ne[1], 1, 1);
    const dim3 block(HY4_CELL_NTHR, 1, 1);
    auto launch = [&](auto kernel) {
        kernel<<<grid, block, 0, ctx.stream()>>>(
            (const int32_t *) cells->data,    cells->nb[1]/sizeof(int32_t),
            (const int32_t *) top_k->data,    top_k->nb[1]/sizeof(int32_t),
            (const void    *) score->data,    score->nb[1], score->nb[0],
            (const int32_t *) pool_pos->data,
            (const int32_t *) pos_q->data,
            (float         *) dst->data,      dst->nb[1]/sizeof(float),
            (int) dst->ne[0], (int) top_k->ne[0], (int) score->ne[0],
            (int) (pool_pos->ne[0] / score->ne[0]), (int) cells->ne[1],
            ggml_get_op_params_i32(dst, 0), ggml_get_op_params_i32(dst, 1), ggml_get_op_params_i32(dst, 2));
    };
    if (score->type == GGML_TYPE_F16) {
        launch(hy4_cell_mask_kernel<true>);
    } else {
        launch(hy4_cell_mask_kernel<false>);
    }
    CUDA_CHECK(cudaGetLastError());
}
