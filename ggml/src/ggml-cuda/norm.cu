#include "norm.cuh"
#include "hc.cuh"
#include <cstdint>

template <int block_size, bool do_mul_add = false>
static __global__ void norm_f32(
        const float * x, float * dst, const int ncols, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps,
        const float * mul                  = nullptr,
        const int64_t mul_stride_row       = 0,
        const int64_t mul_stride_channel   = 0,
        const int64_t mul_stride_sample    = 0,
        const uint3   mul_ncols_packed     = make_uint3(0, 0, 0),
        const uint3   mul_nrows_packed     = make_uint3(0, 0, 0),
        const uint3   mul_nchannels_packed = make_uint3(0, 0, 0),
        const uint3   mul_nsamples_packed  = make_uint3(0, 0, 0),
        const float * add                  = nullptr,
        const int64_t add_stride_row       = 0,
        const int64_t add_stride_channel   = 0,
        const int64_t add_stride_sample    = 0,
        const uint3   add_ncols_packed     = make_uint3(0, 0, 0),
        const uint3   add_nrows_packed     = make_uint3(0, 0, 0),
        const uint3   add_nchannels_packed = make_uint3(0, 0, 0),
        const uint3   add_nsamples_packed  = make_uint3(0, 0, 0),
        block_q8_1  * q8                   = nullptr,
        const int     q8_row_stride        = 0) {
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    extern __shared__ float2 s_sum2[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc      = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            const int64_t out_row = (int64_t) (sample*nchannels + channel)*nrows + row;
            float       * dstc    = dst + out_row*ncols;

            [[maybe_unused]] const float * mulc = nullptr;
            [[maybe_unused]] const float * addc = nullptr;
            if constexpr (do_mul_add) {
                const uint32_t mul_row     = fastmodulo(row, mul_nrows_packed);
                const uint32_t mul_channel = fastmodulo(channel, mul_nchannels_packed);
                const uint32_t mul_sample  = fastmodulo(sample, mul_nsamples_packed);
                mulc = mul + mul_sample * mul_stride_sample + mul_channel * mul_stride_channel + mul_row * mul_stride_row;

                const uint32_t add_row     = fastmodulo(row, add_nrows_packed);
                const uint32_t add_channel = fastmodulo(channel, add_nchannels_packed);
                const uint32_t add_sample  = fastmodulo(sample, add_nsamples_packed);
                addc = add + add_sample * add_stride_sample + add_channel * add_stride_channel + add_row * add_stride_row;
            }

            float2 mean_var = make_float2(0.0f, 0.0f);

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = xc[col];
                mean_var.x += xi;
                mean_var.y += xi * xi;
            }

            // sum up partial sums
            mean_var = block_reduce<block_reduce_method::SUM, block_size>(mean_var, s_sum2);

            const float mean = mean_var.x / ncols;
            const float var = mean_var.y / ncols - mean * mean;
            const float inv_std = rsqrtf(var + eps);

            const int64_t q8_stride = q8_row_stride > 0 ? q8_row_stride : ncols;
            for (int col = tid; col < ncols; col += block_size) {
                float v = (xc[col] - mean) * inv_std;
                if constexpr (do_mul_add) {
                    const int mul_col = fastmodulo(col, mul_ncols_packed);
                    const int add_col = fastmodulo(col, add_ncols_packed);
                    v = v * mulc[mul_col] + addc[add_col];
                }
                dstc[col] = v;
                if constexpr (do_mul_add) {
                    if (q8) {
                        q8_side_store(q8, out_row*q8_stride + col, v);
                    }
                }
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum2 across block_reduce invocations, see #26385
                __syncthreads();
            }
        }
    }
}

template <int block_size>
static __global__ void group_norm_f32(const float * x, float * dst, const int group_size, const int ne_elements, const float eps) {
    // blockIdx.x: num_groups idx
    // threadIdx.x: block_size idx
    const int start =     blockIdx.x*group_size + threadIdx.x;
    const int end   = min(blockIdx.x*group_size + group_size,  ne_elements);

    float tmp = 0.0f; // partial sum for thread in warp

    ggml_cuda_pdl_sync();
    for (int j = start; j < end; j += block_size) {
        tmp += x[j];
    }

    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean = tmp / group_size;
    tmp = 0.0f;

    for (int j = start; j < end; j += block_size) {
        const float xi = x[j] - mean;
        dst[j] = xi;
        tmp += xi * xi;
    }

    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum + 32);

    const float variance = tmp / group_size;
    const float scale = rsqrtf(variance + eps);
    for (int j = start; j < end; j += block_size) {
        dst[j] *= scale;
    }
}

// vpt > 0: the float4 order of norm.cuh (vpt = rms_norm_vec_per_thread(ncols); block_size = rms_norm_vec_block(ncols),
// or wider when vpt == 1: rms_norm_vec_launch_block);
// f4: also float4 loads and stores (host-checked: 16-byte aligned rows, mul without broadcast along the row, no add,
// no q8 copy); otherwise the output loop below. vpt == 0: rows outside the float4 order, strided scalar loop.
template <int block_size, bool do_multiply = false, bool do_add = false, bool do_scale = false, int vpt = 0, bool f4 = false>
static __global__ void rms_norm_f32(const float * x,
                                    float *       dst,
                                    const int     ncols,
                                    const int     nchannels,
                                    const int     nsamples,
                                    const int64_t stride_row,
                                    const int64_t stride_channel,
                                    const int64_t stride_sample,
                                    const float   eps,
                                    const float * mul                  = nullptr,
                                    const int64_t mul_stride_row       = 0,
                                    const int64_t mul_stride_channel   = 0,
                                    const int64_t mul_stride_sample    = 0,
                                    const uint3   mul_ncols_packed     = make_uint3(0, 0, 0),
                                    const uint3   mul_nrows_packed     = make_uint3(0, 0, 0),
                                    const uint3   mul_nchannels_packed = make_uint3(0, 0, 0),
                                    const uint3   mul_nsamples_packed  = make_uint3(0, 0, 0),
                                    const float * add                  = nullptr,
                                    const int64_t add_stride_row       = 0,
                                    const int64_t add_stride_channel   = 0,
                                    const int64_t add_stride_sample    = 0,
                                    const uint3   add_ncols_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nrows_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nchannels_packed = make_uint3(0, 0, 0),
                                    const uint3   add_nsamples_packed  = make_uint3(0, 0, 0),
                                    block_q8_1  * q8                   = nullptr,
                                    const float   scale_out            = 1.0f,
                                    const int     q8_row_stride        = 0) {
    ggml_cuda_pdl_lc();
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    static_assert(!do_add || do_multiply, "fusing add is not supported without multiplying");
    static_assert(!do_scale || !do_multiply, "fusing scale is not supported with multiplying");

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            const int64_t out_row = (int64_t) (sample*nchannels + channel)*nrows + row;   // q8 side copy is indexed on the flat output
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            [[maybe_unused]] const float * mulc = nullptr;
            if constexpr (do_multiply) {
                const uint32_t mul_row     = fastmodulo(row, mul_nrows_packed);
                const uint32_t mul_channel = fastmodulo(channel, mul_nchannels_packed);
                const uint32_t mul_sample  = fastmodulo(sample, mul_nsamples_packed);
                mulc = mul + mul_sample * mul_stride_sample + mul_channel * mul_stride_channel + mul_row * mul_stride_row;
            }

            [[maybe_unused]] const float * addc = nullptr;
            if constexpr (do_add) {
                const int add_row     = fastmodulo(row, add_nrows_packed);
                const int add_channel = fastmodulo(channel, add_nchannels_packed);
                const int add_sample  = fastmodulo(sample, add_nsamples_packed);
                addc = add + add_sample * add_stride_sample + add_channel * add_stride_channel + add_row * add_stride_row;
            }

            float scale;
            if constexpr (vpt > 0) {
                static_assert(!f4 || !do_add, "the float4 stores have no add");
                const int n4 = ncols / 4;
                float4 xs[vpt];
                float  tmp = 0.0f;

#pragma unroll
                for (int k = 0; k < vpt; k++) {
                    const int i = tid + k*block_size;
                    if (i < n4) {
                        xs[k] = f4 ? ((const float4 *) xc)[i] : make_float4(xc[4*i + 0], xc[4*i + 1], xc[4*i + 2], xc[4*i + 3]);
                        tmp += rms_norm_sumsq4(xs[k]);
                    }
                }
                tmp   = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
                scale = rsqrtf(tmp / ncols + eps);

                if constexpr (f4) {
                    float4 * dst4 = (float4 *) dstc;
#pragma unroll
                    for (int k = 0; k < vpt; k++) {
                        const int i = tid + k*block_size;
                        if (i < n4) {
                            float4 r = make_float4(scale*xs[k].x, scale*xs[k].y, scale*xs[k].z, scale*xs[k].w);
                            if constexpr (do_multiply) {
                                const float4 m = ((const float4 *) mulc)[i];
                                r.x *= m.x; r.y *= m.y; r.z *= m.z; r.w *= m.w;
                            }
                            if constexpr (do_scale) {
                                r.x *= scale_out; r.y *= scale_out; r.z *= scale_out; r.w *= scale_out;
                            }
                            dst4[i] = r;
                        }
                    }
                    if constexpr (block_size > WARP_SIZE) {
                        if (channel + gridDim.y < nchannels || sample + gridDim.z < nsamples) {
                            __syncthreads();
                        }
                    }
                    continue;
                }
            } else {
                float tmp = 0.0f; // partial sum for thread in warp

                for (int col = tid; col < ncols; col += block_size) {
                    const float xi = xc[col];
                    tmp += xi * xi;
                }

                // sum up partial sums
                tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

                const float mean = tmp / ncols;
                scale = rsqrtf(mean + eps);
            }

            for (int col = tid; col < ncols; col += block_size) {
                if constexpr (do_multiply && do_add) {
                    const int mul_col = fastmodulo(col, mul_ncols_packed);
                    const int add_col = fastmodulo(col, add_ncols_packed);
                    dstc[col]         = scale * xc[col] * mulc[mul_col] + addc[add_col];
                } else if constexpr (do_multiply) {
                    const int mul_col = fastmodulo(col, mul_ncols_packed);
                    const float v     = scale * xc[col] * mulc[mul_col];
                    dstc[col]         = v;
                    if (q8) {
                        const int64_t q8_stride = q8_row_stride > 0 ? q8_row_stride : ncols;
                        q8_side_store(q8, out_row*q8_stride + col, v);
                    }
                } else if constexpr (do_scale) {
                    dstc[col] = scale_out * (scale * xc[col]);
                } else {
                    dstc[col] = scale * xc[col];
                }
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum across block_reduce invocations, see #26385
                if (channel + gridDim.y < nchannels || sample + gridDim.z < nsamples) {
                    __syncthreads();
                }
            }
        }
    }
}

template <int block_size>
static __global__ void rms_norm_back_f32(
        const float * grad, const float * xf, float * dst, const int ncols, const float eps) {
    const int row = blockIdx.x*blockDim.y + threadIdx.y;
    const int tid = threadIdx.x;

    grad += int64_t(row)*ncols;
    xf   += int64_t(row)*ncols;
    dst  += int64_t(row)*ncols;

    float sum_xx = 0.0f; // sum for squares of x, equivalent to forward pass
    float sum_xg = 0.0f; // sum for x * gradient, needed because RMS norm mixes inputs

    ggml_cuda_pdl_sync();
    for (int col = tid; col < ncols; col += block_size) {
        const float xfi = xf[col];
        sum_xx += xfi * xfi;
        sum_xg += xfi * grad[col];
    }

    // sum up partial sums
    sum_xx = warp_reduce_sum(sum_xx);
    sum_xg = warp_reduce_sum(sum_xg);
    if constexpr (block_size > WARP_SIZE) {
        static_assert(block_size == 1024, "unexpected block_size");
        __shared__ float s_sum_xx[32];
        __shared__ float s_sum_xg[32];
        const int warp_id = threadIdx.x / WARP_SIZE;
        const int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            s_sum_xx[warp_id] = sum_xx;
            s_sum_xg[warp_id] = sum_xg;
        }
        __syncthreads();

        sum_xx = s_sum_xx[lane_id];
        sum_xx = warp_reduce_sum(sum_xx);

        sum_xg = s_sum_xg[lane_id];
        sum_xg = warp_reduce_sum(sum_xg);
    }

    const float mean_eps = sum_xx / ncols + eps;
    const float sum_eps  = sum_xx + ncols*eps;

    const float scale_grad = rsqrtf(mean_eps);
    const float scale_x    = -scale_grad * sum_xg/sum_eps;

    for (int col = tid; col < ncols; col += block_size) {
        dst[col] = scale_grad*grad[col] + scale_x*xf[col];
    }
}

// template <int block_size>
// static __global__ void l2_norm_f32(const float * x, float * dst, const int ncols, const float eps) {
//     const int row = blockIdx.x*blockDim.y + threadIdx.y;
//     const int tid = threadIdx.x;

//     float tmp = 0.0f; // partial sum for thread in warp

//     for (int col = tid; col < ncols; col += block_size) {
//         const float xi = x[row*ncols + col];
//         tmp += xi * xi;
//     }

//     // sum up partial sums
//     tmp = warp_reduce_sum(tmp);
//     if (block_size > WARP_SIZE) {
//         __shared__ float s_sum[32];
//         int warp_id = threadIdx.x / WARP_SIZE;
//         int lane_id = threadIdx.x % WARP_SIZE;
//         if (lane_id == 0) {
//             s_sum[warp_id] = tmp;
//         }
//         __syncthreads();
//         tmp = s_sum[lane_id];
//         tmp = warp_reduce_sum(tmp);
//     }

//     // from https://pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html
//     const float scale = rsqrtf(fmaxf(tmp, eps * eps));

//     for (int col = tid; col < ncols; col += block_size) {
//         dst[row*ncols + col] = scale * x[row*ncols + col];
//     }
// }

template <int block_size>
static __global__ void l2_norm_f32(
        const float * x, float * dst, const int ncols, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps) {
    const int nrows = gridDim.x;
    const int row   = blockIdx.x;
    const int tid   = threadIdx.x;

    extern __shared__ float s_sum[];

    ggml_cuda_pdl_sync();

    // grid.y and grid.z are clamped to the CUDA limit, iterate over the excess channels/samples
    for (int sample = blockIdx.z; sample < nsamples; sample += gridDim.z) {
        for (int channel = blockIdx.y; channel < nchannels; channel += gridDim.y) {
            const float * xc   = x   + sample*stride_sample + channel*stride_channel + row*stride_row;
            float       * dstc = dst + ((sample*nchannels + channel)*nrows + row)*ncols;

            float tmp = 0.0f; // partial sum for thread in warp

            for (int col = tid; col < ncols; col += block_size) {
                const float xi = xc[col];
                tmp += xi * xi;
            }

            // sum up partial sums
            tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

            // from https://pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html
            const float scale = rsqrtf(fmaxf(tmp, eps * eps));

            for (int col = tid; col < ncols; col += block_size) {
                dstc[col] = scale * xc[col];
            }

            if constexpr (block_size > WARP_SIZE) {
                // sync is needed as we reuse s_sum across block_reduce invocations, see #26385
                if (channel + gridDim.y < nchannels || sample + gridDim.z < nsamples) {
                    __syncthreads();
                }
            }
        }
    }
}

static void norm_f32_cuda(
        const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        norm_f32<WARP_SIZE><<<blocks_num, block_dims, 0, stream>>>(x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        norm_f32<1024><<<blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float2): 0, stream>>>(x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps);
    }
}

static void group_norm_f32_cuda(
        const float * x, float * dst, const int num_groups, const float eps, const int group_size, const int ne_elements, cudaStream_t stream) {
    if (group_size < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        group_norm_f32<WARP_SIZE><<<num_groups, block_dims, 0, stream>>>(x, dst, group_size, ne_elements, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        group_norm_f32<1024><<<num_groups, block_dims, block_dims.x > WARP_SIZE ? 2 * 32 * sizeof(float): 0, stream>>>(x, dst, group_size, ne_elements, eps);
    }
}

// rows in the float4 order (norm.cuh) launch at its block width; f4 adds float4 loads and stores where the row allows them
static bool rms_norm_f4_ok(const float * x, const float * dst, const float * mul, const int ncols, const uint32_t mul_ncols,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample,
        const int64_t mul_stride_row, const int64_t mul_stride_channel, const int64_t mul_stride_sample) {
    if ((((uintptr_t) x | (uintptr_t) dst) & 15) || ((stride_row | stride_channel | stride_sample) & 3)) {
        return false;
    }
    if (mul && (mul_ncols != (uint32_t) ncols || ((uintptr_t) mul & 15) || ((mul_stride_row | mul_stride_channel | mul_stride_sample) & 3))) {
        return false;
    }
    return true;
}

// launch width of a row in the float4 order: its own width when the stores are float4 from registers; the scalar
// output loop (q8 copy, add, rows the float4 stores cannot take) at the legacy width instead, 256 below 1024 columns
// and 1024 above, so that loop takes the passes it took before. The extra threads add zeros, so the sum keeps its
// bits (greedy hashes identical, 10-17). In situ the narrow launch cost about 1-2 us per row (decode, op timer):
// gfx1151 2048 x 1 7.00 -> 8.01 us (this: 7.14), 128 x 32 5.80 -> 7.66 (6.03); R9700 2048 x 1 9.89 -> 10.86 (9.88);
// test-backend-ops perf, with the row in cache and one kernel repeated, showed the narrow launch faster.
static int rms_norm_vec_launch_block(const int ncols, const bool f4) {
    const int vb = rms_norm_vec_block(ncols) * rms_norm_vec_per_thread(ncols);
    if (f4 || rms_norm_vec_per_thread(ncols) > 1) {
        return vb;
    }
    return std::max(vb, ncols < 1024 ? 256 : 1024);
}

#define RMS_NORM_VEC_LAUNCH_1(BS, VPT, MUL, ADD, SCALE, F4, ...)                                                       \
    ggml_cuda_kernel_launch(rms_norm_f32<BS, MUL, ADD, SCALE, VPT, F4>,                                                 \
        ggml_cuda_kernel_launch_params{blocks_num, dim3(BS, 1, 1), BS > WARP_SIZE ? 32 * sizeof(float) : 0, stream}, __VA_ARGS__)

#define RMS_NORM_VEC_LAUNCH_F4(MUL, ADD, SCALE, F4, ...)                                                               \
    do {                                                                                                                \
        switch (rms_norm_vec_launch_block(ncols, F4)) {                                                                 \
            case 32:   RMS_NORM_VEC_LAUNCH_1(32,   1, MUL, ADD, SCALE, F4, __VA_ARGS__); break;                         \
            case 128:  RMS_NORM_VEC_LAUNCH_1(128,  1, MUL, ADD, SCALE, F4, __VA_ARGS__); break;                         \
            case 256:  RMS_NORM_VEC_LAUNCH_1(256,  1, MUL, ADD, SCALE, F4, __VA_ARGS__); break;                         \
            case 512:  RMS_NORM_VEC_LAUNCH_1(512,  1, MUL, ADD, SCALE, F4, __VA_ARGS__); break;                         \
            case 1024: RMS_NORM_VEC_LAUNCH_1(1024, 1, MUL, ADD, SCALE, F4, __VA_ARGS__); break;                         \
            default:   RMS_NORM_VEC_LAUNCH_1(1024, 4, MUL, ADD, SCALE, F4, __VA_ARGS__); break;                         \
        }                                                                                                               \
    } while (0)

#define RMS_NORM_VEC_LAUNCH(MUL, ADD, SCALE, F4, ...)                                                                  \
    do {                                                                                                                \
        if (F4) {                                                                                                       \
            RMS_NORM_VEC_LAUNCH_F4(MUL, ADD, SCALE, true, __VA_ARGS__);                                                 \
        } else {                                                                                                        \
            RMS_NORM_VEC_LAUNCH_F4(MUL, ADD, SCALE, false, __VA_ARGS__);                                                \
        }                                                                                                               \
    } while (0)

template <bool do_scale = false>
static void rms_norm_f32_cuda(
        const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream,
        const float scale_out = 1.0f) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (rms_norm_vec_order(ncols)) {
        const bool f4 = rms_norm_f4_ok(x, dst, nullptr, ncols, 0, stride_row, stride_channel, stride_sample, 0, 0, 0);
        RMS_NORM_VEC_LAUNCH(false, false, do_scale, f4, x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
            nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0),
            nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), nullptr, scale_out, 0);
    } else if (ncols < 1024) {
        const dim3 block_dims(256, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = {blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
        ggml_cuda_kernel_launch(rms_norm_f32<256, false, false, do_scale>, launch_params,
            x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
        // underlying cudaLaunchKernelEx does not support default params
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0),
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), nullptr, scale_out, 0);
    } else {
        const dim3 block_dims(1024, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
        ggml_cuda_kernel_launch(rms_norm_f32<1024, false, false, do_scale>, launch_params, x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps,
        // underlying cudaLaunchKernelEx does not support default params
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0),
        nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), nullptr, scale_out, 0);
    }
}

static void rms_norm_mul_f32_cuda(const float *  x,
                                  const float *  mul,
                                  const float *  add,
                                  float *        dst,
                                  const int      ncols,
                                  const int      nrows,
                                  const int      nchannels,
                                  const int      nsamples,
                                  const int64_t  stride_row,
                                  const int64_t  stride_channel,
                                  const int64_t  stride_sample,
                                  const int64_t  mul_stride_row,
                                  const int64_t  mul_stride_channel,
                                  const int64_t  mul_stride_sample,
                                  const uint32_t mul_ncols,
                                  const uint32_t mul_nrows,
                                  const uint32_t mul_nchannels,
                                  const uint32_t mul_nsamples,
                                  const int64_t  add_stride_row,
                                  const int64_t  add_stride_channel,
                                  const int64_t  add_stride_sample,
                                  const uint32_t add_ncols,
                                  const uint32_t add_nrows,
                                  const uint32_t add_nchannels,
                                  const uint32_t add_nsamples,
                                  const float    eps,
                                  cudaStream_t   stream,
                                  block_q8_1 *   q8 = nullptr,
                                  const int      q8_row_stride = 0) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (mul == nullptr) {
        rms_norm_f32_cuda(x, dst, ncols, nrows, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, stream);
        return;
    }
    if (add == nullptr) {
        const uint3 mul_ncols_packed     = init_fastdiv_values(mul_ncols);
        const uint3 mul_nrows_packed     = init_fastdiv_values(mul_nrows);
        const uint3 mul_nchannels_packed = init_fastdiv_values(mul_nchannels);
        const uint3 mul_nsamples_packed  = init_fastdiv_values(mul_nsamples);
        if (rms_norm_vec_order(ncols)) {
            const bool f4 = q8 == nullptr && rms_norm_f4_ok(x, dst, mul, ncols, mul_ncols, stride_row, stride_channel, stride_sample,
                    mul_stride_row, mul_stride_channel, mul_stride_sample);
            RMS_NORM_VEC_LAUNCH(true, false, false, f4, x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel,
                mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), q8, 1.0f, q8_row_stride);
        } else if (ncols < 1024) {
            const dim3 block_dims(256, 1, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
            ggml_cuda_kernel_launch(rms_norm_f32<256, true>, launch_params,
                x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel,
                mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                // underlying cudaLaunchKernelEx does not support default params
            nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), q8, 1.0f, q8_row_stride);
        } else {
            const dim3 block_dims(1024, 1, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
            ggml_cuda_kernel_launch(rms_norm_f32<1024, true>, launch_params,
                x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel,
                mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
                // underlying cudaLaunchKernelEx does not support default params
            nullptr, 0, 0, 0, make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), make_uint3(0, 0, 0), q8, 1.0f, q8_row_stride);
        }
    } else {
        const uint3 mul_ncols_packed     = init_fastdiv_values(mul_ncols);
        const uint3 mul_nrows_packed     = init_fastdiv_values(mul_nrows);
        const uint3 mul_nchannels_packed = init_fastdiv_values(mul_nchannels);
        const uint3 mul_nsamples_packed  = init_fastdiv_values(mul_nsamples);

        const uint3 add_ncols_packed     = init_fastdiv_values(add_ncols);
        const uint3 add_nrows_packed     = init_fastdiv_values(add_nrows);
        const uint3 add_nchannels_packed = init_fastdiv_values(add_nchannels);
        const uint3 add_nsamples_packed  = init_fastdiv_values(add_nsamples);
        if (rms_norm_vec_order(ncols)) {
            RMS_NORM_VEC_LAUNCH_F4(true, true, false, false,
                x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel,
                mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed, add,
                add_stride_row, add_stride_channel, add_stride_sample, add_ncols_packed, add_nrows_packed,
                add_nchannels_packed, add_nsamples_packed, q8, 1.0f, q8_row_stride);
        } else if (ncols < 1024) {
            const dim3 block_dims(256, 1, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims,block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
            ggml_cuda_kernel_launch(rms_norm_f32<256, true, true>, launch_params,
                x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel,
                mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed, add,
                add_stride_row, add_stride_channel, add_stride_sample, add_ncols_packed, add_nrows_packed,
                add_nchannels_packed, add_nsamples_packed, q8, 1.0f, q8_row_stride);
        } else {
            const dim3 block_dims(1024, 1, 1);
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
            ggml_cuda_kernel_launch(rms_norm_f32<1024, true, true>, launch_params,
                x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps, mul, mul_stride_row, mul_stride_channel,
                mul_stride_sample, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed, add,
                add_stride_row, add_stride_channel, add_stride_sample, add_ncols_packed, add_nrows_packed,
                add_nchannels_packed, add_nsamples_packed, q8, 1.0f, q8_row_stride);
        }
    }
}

static void rms_norm_back_f32_cuda(const float * grad, const float * xf, float * dst, const int ncols, const int nrows, const float eps, cudaStream_t stream) {
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        rms_norm_back_f32<WARP_SIZE><<<nrows, block_dims, 0, stream>>>(grad, xf, dst, ncols, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        rms_norm_back_f32<1024><<<nrows, block_dims, 0, stream>>>(grad, xf, dst, ncols, eps);
    }
}

static void l2_norm_f32_cuda(
        const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t stride_row, const int64_t stride_channel, const int64_t stride_sample, const float eps, cudaStream_t stream) {
    const dim3 blocks_num(nrows, MIN(nchannels, UINT16_MAX), MIN(nsamples, UINT16_MAX));
    if (ncols < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, 0, stream};
        ggml_cuda_kernel_launch(l2_norm_f32<WARP_SIZE>, launch_params, x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps);
    } else {
        const dim3 block_dims(1024, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params{blocks_num, block_dims, block_dims.x > WARP_SIZE ? 32 * sizeof(float): 0, stream};
        ggml_cuda_kernel_launch(l2_norm_f32<1024>, launch_params, x, dst, ncols, nchannels, nsamples, stride_row, stride_channel, stride_sample, eps);
    }
}

void ggml_cuda_op_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
}

void ggml_cuda_op_norm_fused_add(ggml_backend_cuda_context & ctx,
                                 ggml_tensor *               dst,
                                 ggml_tensor *               mul_tensor,
                                 ggml_tensor *               add_tensor) {
    const ggml_tensor * norm_src = dst->src[0];
    float               eps      = 0.0f;
    memcpy(&eps, dst->op_params, sizeof(float));

    const ggml_tensor * mul_src = mul_tensor->src[0] == dst ? mul_tensor->src[1] : mul_tensor->src[0];
    const ggml_tensor * add_src = add_tensor->src[0] == mul_tensor ? add_tensor->src[1] : add_tensor->src[0];
    GGML_ASSERT(mul_tensor->src[0] == dst || mul_tensor->src[1] == dst);
    GGML_ASSERT(add_tensor->src[0] == mul_tensor || add_tensor->src[1] == mul_tensor);

    const float * src0_d = (const float *) norm_src->data;
    const float * mul_d  = (const float *) mul_src->data;
    const float * add_d  = (const float *) add_src->data;
    float *       dst_d  = (float *)       add_tensor->data;
    cudaStream_t  stream = ctx.stream();

    GGML_ASSERT(norm_src->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(mul_tensor->type == GGML_TYPE_F32 && add_tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = norm_src->ne[0];
    const int64_t ne01 = norm_src->ne[1];
    const int64_t ne02 = norm_src->ne[2];
    const int64_t ne03 = norm_src->ne[3];

    const size_t  ts0    = ggml_type_size(norm_src->type);
    const int64_t s01    = norm_src->nb[1] / ts0;
    const int64_t s02    = norm_src->nb[2] / ts0;
    const int64_t s03    = norm_src->nb[3] / ts0;

    const size_t  ts_mul  = ggml_type_size(mul_src->type);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const size_t  ts_add  = ggml_type_size(add_src->type);
    const int64_t add_s01 = add_src->nb[1] / ts_add;
    const int64_t add_s02 = add_src->nb[2] / ts_add;
    const int64_t add_s03 = add_src->nb[3] / ts_add;

    const uint3 mul_ncols_packed     = init_fastdiv_values((uint32_t) mul_src->ne[0]);
    const uint3 mul_nrows_packed     = init_fastdiv_values((uint32_t) mul_src->ne[1]);
    const uint3 mul_nchannels_packed = init_fastdiv_values((uint32_t) mul_src->ne[2]);
    const uint3 mul_nsamples_packed  = init_fastdiv_values((uint32_t) mul_src->ne[3]);

    const uint3 add_ncols_packed     = init_fastdiv_values((uint32_t) add_src->ne[0]);
    const uint3 add_nrows_packed     = init_fastdiv_values((uint32_t) add_src->ne[1]);
    const uint3 add_nchannels_packed = init_fastdiv_values((uint32_t) add_src->ne[2]);
    const uint3 add_nsamples_packed  = init_fastdiv_values((uint32_t) add_src->ne[3]);

    // Register q8_side copy for wide LayerNorm outputs feeding a GEMV (e.g. NemoChonk indexer_q_norm -> indexer_attn_q_b)
    const int64_t nrows_all   = ne01 * ne02 * ne03;
    const int64_t ne00_padded = GGML_PAD(ne00, MATRIX_ROW_PADDING);
    int q8_row_stride = (int) ne00;
    block_q8_1 * q8 = nullptr;
    if (ne00 >= 256 && ne00 % QK8_1 == 0 && ggml_is_contiguous(add_tensor) && nrows_all >= 1 && nrows_all <= 8) {
        q8 = ggml_cuda_q8_side_reserve_rows(ctx, add_tensor, ne00, nrows_all, ne00_padded);
        q8_row_stride = (int) ne00_padded;
    }

    const dim3 blocks_num((unsigned int) ne01, MIN((unsigned int) ne02, UINT16_MAX), MIN((unsigned int) ne03, UINT16_MAX));
    if (ne00 < 1024) {
        const dim3 block_dims(WARP_SIZE, 1, 1);
        norm_f32<WARP_SIZE, true><<<blocks_num, block_dims, 0, stream>>>(
            src0_d, dst_d, ne00, ne02, ne03, s01, s02, s03, eps,
            mul_d, mul_s01, mul_s02, mul_s03, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
            add_d, add_s01, add_s02, add_s03, add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed,
            q8, q8_row_stride);
    } else {
        const dim3 block_dims(1024, 1, 1);
        norm_f32<1024, true><<<blocks_num, block_dims, 32 * sizeof(float2), stream>>>(
            src0_d, dst_d, ne00, ne02, ne03, s01, s02, s03, eps,
            mul_d, mul_s01, mul_s02, mul_s03, mul_ncols_packed, mul_nrows_packed, mul_nchannels_packed, mul_nsamples_packed,
            add_d, add_s01, add_s02, add_s03, add_ncols_packed, add_nrows_packed, add_nchannels_packed, add_nsamples_packed,
            q8, q8_row_stride);
    }
}

void ggml_cuda_op_group_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *)src0->data;
    float * dst_d = (float *)dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    int num_groups = dst->op_params[0];

    float eps;
    memcpy(&eps, dst->op_params + 1, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    int group_size = src0->ne[0] * src0->ne[1] * ((src0->ne[2] + num_groups - 1) / num_groups);
    group_norm_f32_cuda(src0_d, dst_d, num_groups * src0->ne[3], eps, group_size, ggml_nelements(src0), stream);
}

void ggml_cuda_op_rms_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    rms_norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
}

void ggml_cuda_op_rms_norm_scale_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    float *             dst_d  = (float *) scale_tensor->data;
    cudaStream_t        stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(scale_tensor->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    float scale;
    memcpy(&scale, (const float *) scale_tensor->op_params + 0, sizeof(float));

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    rms_norm_f32_cuda<true>(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream, scale);
}

void ggml_cuda_op_rms_norm_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor) {
    const ggml_tensor * rms_norm_src = (ggml_tensor *) dst->src[0];
    float eps = 0.0f;

    memcpy(&eps, dst->op_params, sizeof(float));

    const float * src0_d = (const float *) rms_norm_src->data;
    const float * mul_d = nullptr;
    const ggml_tensor * mul_src = nullptr;

    if (mul_tensor->src[0] == dst) {
        mul_d = (float *) mul_tensor->src[1]->data;
        mul_src = mul_tensor->src[1];
    } else if(mul_tensor->src[1] == dst) {
        mul_d = (float *) mul_tensor->src[0]->data;
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    float * dst_d = (float *) mul_tensor->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(mul_tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const int mul_ncols     = mul_src->ne[0];
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    // single-row consumers (mul_mat_vec_q) can take a q8_1 copy written in this launch instead of quantising again.
    // 2..8 rows register per row with padded row stride (GGML_PAD(ne00, MATRIX_ROW_PADDING), mmvq's exact y layout)
    // so GEMVs with non-512-multiple K (e.g. NemoChonk ffn_routed_norm ne0=768 -> stride 1024) hit q8_side too.
    const int64_t nrows_all   = ne01*ne02*ne03;
    const int64_t ne00_padded = GGML_PAD(ne00, MATRIX_ROW_PADDING);
    int q8_row_stride = (int) ne00;
    block_q8_1 * q8 = nullptr;
    if (ne00 % QK8_1 == 0 && ggml_is_contiguous(mul_tensor)) {
        if (nrows_all >= 2 && nrows_all <= 8) {
            q8 = ggml_cuda_q8_side_reserve_rows(ctx, mul_tensor, ne00, nrows_all, ne00_padded);
            q8_row_stride = (int) ne00_padded;
        } else {
            q8 = ggml_cuda_q8_side_reserve(ctx, mul_tensor, ggml_nelements(mul_tensor));
        }
    }
    rms_norm_mul_f32_cuda(src0_d, mul_d, nullptr, dst_d,
                          ne00, ne01, ne02, ne03,
                          /*s00*/ s01, s02, s03,
                          /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                          mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                          /*add_s00*/ 0, 0, 0,
                          0, 0, 0, 0,
                          eps, stream, q8, q8_row_stride);
}

void ggml_cuda_op_rms_norm_fused_add(ggml_backend_cuda_context & ctx,
                                     ggml_tensor *               dst,
                                     ggml_tensor *               mul_tensor,
                                     ggml_tensor *               add_tensor) {
    const ggml_tensor * rms_norm_src = (ggml_tensor *) dst->src[0];
    float               eps          = 0.0f;

    memcpy(&eps, dst->op_params, sizeof(float));

    const float *       src0_d  = (const float *) rms_norm_src->data;
    const float *       mul_d   = nullptr;
    const ggml_tensor * mul_src = nullptr;

    if (mul_tensor->src[0] == dst) {
        mul_d   = (float *) mul_tensor->src[1]->data;
        mul_src = mul_tensor->src[1];
    } else if (mul_tensor->src[1] == dst) {
        mul_d   = (float *) mul_tensor->src[0]->data;
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    const float *       add_d   = nullptr;
    const ggml_tensor * add_src = nullptr;

    if (add_tensor->src[0] == mul_tensor) {
        add_d   = (float *) add_tensor->src[1]->data;
        add_src = add_tensor->src[1];
    } else if (add_tensor->src[1] == mul_tensor) {
        add_d   = (float *) add_tensor->src[0]->data;
        add_src = add_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    float *      dst_d  = (float *) add_tensor->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(mul_tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(add_tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;

    const int mul_ncols     = mul_src->ne[0];
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    const size_t ts_add = ggml_type_size(add_src->type);
    GGML_ASSERT(add_src->nb[0] == ts_add);
    const int64_t add_s01 = add_src->nb[1] / ts_add;
    const int64_t add_s02 = add_src->nb[2] / ts_add;
    const int64_t add_s03 = add_src->nb[3] / ts_add;

    const int add_ncols     = add_src->ne[0];
    const int add_nrows     = add_src->ne[1];
    const int add_nchannels = add_src->ne[2];
    const int add_nsamples  = add_src->ne[3];

    rms_norm_mul_f32_cuda(src0_d, mul_d,add_d,dst_d,
                          ne00,ne01, ne02, ne03,
                          /*s00*/ s01, s02, s03,
                          /*mul_s00*/ mul_s01, mul_s02, mul_s03,
                          mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                          /*add_s00*/ add_s01, add_s02, add_s03,
                          add_ncols, add_nrows, add_nchannels, add_nsamples,
                          eps, stream);
}

// halo-hybrid: fused dual RMSNorm + concat along dim 0 (+ q8_side_store) for MTP prologues
// (enorm(e) || hnorm(h) -> eh_proj). Grid: (n_tokens, 2, 1); blockIdx.y selects half 0 or 1.
template <int block_size>
static __global__ void dual_rms_norm_concat_f32(
        const float * __restrict__ src0,
        const float * __restrict__ w0,
        const float                eps0,
        const float * __restrict__ src1,
        const float * __restrict__ w1,
        const float                eps1,
        float * __restrict__       dst,
        block_q8_1 * __restrict__  q8,
        const int                  ncols,
        const int                  q8_row_stride) {
    const int tok  = (int) blockIdx.x;
    const int half = (int) blockIdx.y;
    const int tid  = (int) threadIdx.x;

    const float * __restrict__ xc = (half == 0 ? src0 : src1) + (int64_t) tok * ncols;
    const float * __restrict__ wc = (half == 0 ? w0 : w1);
    const float eps               = (half == 0 ? eps0 : eps1);
    float * __restrict__ dstc     = dst + (int64_t) tok * (2 * ncols) + (int64_t) half * ncols;

    extern __shared__ float s_sum[];

    float tmp = 0.0f;
    if (rms_norm_vec_order(ncols)) {
        tmp = rms_norm_vec_partial(xc, ncols, tid);
    } else {
        for (int col = tid; col < ncols; col += block_size) {
            const float xi = xc[col];
            tmp += xi * xi;
        }
    }
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale = rsqrtf(tmp / (float) ncols + eps);

    const int64_t q8_base = (int64_t) tok * q8_row_stride + (int64_t) half * ncols;
    for (int col = tid; col < ncols; col += block_size) {
        const float v = scale * xc[col] * wc[col];
        dstc[col] = v;
        if (q8) {
            q8_side_store(q8, q8_base + col, v);
        }
    }
}

void ggml_cuda_op_dual_rms_norm_concat(ggml_backend_cuda_context & ctx,
                                       const ggml_tensor *         src0,
                                       const ggml_tensor *         w0,
                                       float                       eps0,
                                       const ggml_tensor *         src1,
                                       const ggml_tensor *         w1,
                                       float                       eps1,
                                       ggml_tensor *               dst) {
    const int ncols    = (int) src0->ne[0];
    const int n_tokens = (int) src0->ne[1];
    cudaStream_t stream = ctx.stream();

    const int64_t out_ne0     = 2 * (int64_t) ncols;
    const int64_t out_padded  = GGML_PAD(out_ne0, MATRIX_ROW_PADDING);
    block_q8_1 * q8 = nullptr;
    if (ncols % QK8_1 == 0 && n_tokens >= 1 && n_tokens <= 8 && ggml_is_contiguous(dst)) {
        q8 = ggml_cuda_q8_side_reserve_rows(ctx, dst, out_ne0, n_tokens, out_padded);
    }

    const dim3 grid((unsigned int) n_tokens, 2, 1);
    const float * s0_d = (const float *) src0->data;
    const float * w0_d = (const float *) w0->data;
    const float * s1_d = (const float *) src1->data;
    const float * w1_d = (const float *) w1->data;
    float *       d_d  = (float *)       dst->data;

    if (ncols < 1024) {
        const dim3 block(256, 1, 1);
        dual_rms_norm_concat_f32<256><<<grid, block, 32 * sizeof(float), stream>>>(
            s0_d, w0_d, eps0, s1_d, w1_d, eps1, d_d, q8, ncols, (int) out_padded);
    } else {
        const dim3 block(1024, 1, 1);
        dual_rms_norm_concat_f32<1024><<<grid, block, 32 * sizeof(float), stream>>>(
            s0_d, w0_d, eps0, s1_d, w1_d, eps1, d_d, q8, ncols, (int) out_padded);
    }
}

// halo-hybrid: fused residual ADD(a, b) -> RMS_NORM -> MUL(w) (+ q8_side_store).
// Caches a+b in registers when ncols <= block_size * 8 so a and b are read only once (safe even if dst aliases a or b).
template <int block_size, int MAX_ITERS>
static __global__ void add_rms_norm_mul_f32(
        const float * __restrict__ a,
        const float * __restrict__ b,
        const float * __restrict__ w,
        float * __restrict__       dst,
        block_q8_1 * __restrict__  q8,
        const int                  ncols,
        const int                  q8_row_stride,
        const float                eps) {
    const int row = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;

    const int64_t row_off = (int64_t) row * ncols;
    const float * __restrict__ ac = a + row_off;
    const float * __restrict__ bc = b + row_off;
    float * __restrict__ dstc     = dst + row_off;

    extern __shared__ float s_sum[];

    const int64_t q8_base = (int64_t) row * q8_row_stride;
    if (ncols <= block_size * MAX_ITERS) {
        float vals[MAX_ITERS];
        float tmp = 0.0f;
        int it = 0;
        for (int col = tid; col < ncols; col += block_size) {
            const float v = ac[col] + bc[col];
            vals[it++] = v;
            tmp += v * v;
        }
        tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
        const float scale = rsqrtf(tmp / (float) ncols + eps);
        it = 0;
        for (int col = tid; col < ncols; col += block_size) {
            const float out_v = vals[it++] * scale * w[col];
            dstc[col] = out_v;
            if (q8) {
                q8_side_store(q8, q8_base + col, out_v);
            }
        }
    } else {
        float tmp = 0.0f;
        for (int col = tid; col < ncols; col += block_size) {
            const float v = ac[col] + bc[col];
            tmp += v * v;
        }
        tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
        const float scale = rsqrtf(tmp / (float) ncols + eps);
        for (int col = tid; col < ncols; col += block_size) {
            const float out_v = (ac[col] + bc[col]) * scale * w[col];
            dstc[col] = out_v;
            if (q8) {
                q8_side_store(q8, q8_base + col, out_v);
            }
        }
    }
}

void ggml_cuda_op_add_rms_norm_mul(ggml_backend_cuda_context & ctx,
                                   const ggml_tensor *         a,
                                   const ggml_tensor *         b,
                                   const ggml_tensor *         w,
                                   float                       eps,
                                   ggml_tensor *               dst) {
    const int ncols = (int) a->ne[0];
    const int nrows = (int) a->ne[1];
    cudaStream_t stream = ctx.stream();

    const int64_t ne0_padded = GGML_PAD(ncols, MATRIX_ROW_PADDING);
    block_q8_1 * q8 = nullptr;
    if (ncols % QK8_1 == 0 && nrows >= 1 && nrows <= 8 && ggml_is_contiguous(dst)) {
        q8 = ggml_cuda_q8_side_reserve_rows(ctx, dst, ncols, nrows, ne0_padded);
    }

    const dim3 grid((unsigned int) nrows, 1, 1);
    const float * a_d = (const float *) a->data;
    const float * b_d = (const float *) b->data;
    const float * w_d = (const float *) w->data;
    float *       d_d = (float *)       dst->data;

    if (ncols < 1024) {
        const dim3 block(256, 1, 1);
        add_rms_norm_mul_f32<256, 8><<<grid, block, 32 * sizeof(float), stream>>>(
            a_d, b_d, w_d, d_d, q8, ncols, (int) ne0_padded, eps);
    } else {
        const dim3 block(1024, 1, 1);
        add_rms_norm_mul_f32<1024, 8><<<grid, block, 32 * sizeof(float), stream>>>(
            a_d, b_d, w_d, d_d, q8, ncols, (int) ne0_padded, eps);
    }
}

void ggml_cuda_op_rms_norm_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * grad  = dst->src[0]; // gradients
    const ggml_tensor * src0f = dst->src[1]; // src0 from forward pass

    const float * grad_d  = (const float *) grad->data;
    const float * src0f_d = (const float *) src0f->data;
    float       * dst_d   = (float       *) dst->data;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(grad));

    GGML_ASSERT( grad->type == GGML_TYPE_F32);
    GGML_ASSERT(src0f->type == GGML_TYPE_F32);
    GGML_ASSERT(  dst->type == GGML_TYPE_F32);

    const int64_t ne00 = src0f->ne[0];
    const int64_t nrows = ggml_nrows(src0f);

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    rms_norm_back_f32_cuda(grad_d, src0f_d, dst_d, ne00, nrows, eps, stream);
}

void ggml_cuda_op_l2_norm(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == ts0);
    const int64_t s01 = nb01 / ts0;
    const int64_t s02 = nb02 / ts0;
    const int64_t s03 = nb03 / ts0;

    l2_norm_f32_cuda(src0_d, dst_d, ne00, ne01, ne02, ne03, s01, s02, s03, eps, stream);
}
