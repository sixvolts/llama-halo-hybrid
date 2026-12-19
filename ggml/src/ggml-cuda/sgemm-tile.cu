#include "sgemm-tile.cuh"
#include <cstdint>
#include <type_traits>

// dst[n][m] = sum_k A[m][k] * B[n][k]; A = src0 [K x M] and B = src1 [K x N], both K-contiguous rows.
// Grouped (halo-hybrid): rows m >= M1 come from a second weight A2 into a second output C2 (two projections of the same
// activations, e.g. qwen4exp's ssm_beta and ssm_alpha): one pass over B; each output's arithmetic is unchanged.
// Block tile 32 (m) x 128 (n) x 32 (k), 64 threads (4 x 16), 8 x 8 outputs per thread: four float4 LDS reads per
// 64 FMAs per lane, which is what keeps the LDS side (128 B/clk per CU, shared by two SIMDs) level with the FMAs.
#define SGT_TM 32
#define SGT_TN 128
#define SGT_TK 32
#define SGT_THREADS 64
#define SGT_PAD 4

static __global__ void __launch_bounds__(SGT_THREADS) mul_mat_f32_tile(
        const float * __restrict__ A, const float * __restrict__ B, float * __restrict__ C,
        const int M, const int N, const int K, const int64_t stride_a, const int64_t stride_b, const int64_t stride_c,
        const float * __restrict__ A2, float * __restrict__ C2, const int M1, const int64_t stride_a2, const int64_t stride_c2) {
    __shared__ float As[SGT_TK][SGT_TM + SGT_PAD];
    __shared__ float Bs[SGT_TK][SGT_TN + SGT_PAD];

    const int tid = threadIdx.x;
    const int tm  = tid % 4;   // 4 thread columns along m, 8 outputs each
    const int tn  = tid / 4;   // 16 thread rows along n, 8 outputs each
    // m-tiles fastest: the blocks that share an activation tile run together and read it from L2 once (n-tiles
    // fastest re-read each 128-token tile from memory once per m-tile: 16x at the 512-expert router)
    const int m0  = blockIdx.x * SGT_TM;
    const int n0  = blockIdx.y * SGT_TN;

    float acc[8][8] = {};

    // A tile: 32 rows (m) x 32 k -> 16 floats per thread: row = tid/2, k = (tid%2)*16
    // B tile: 128 rows (n) x 32 k -> 64 floats per thread: rows tid/2 + 32*j, k = (tid%2)*16
    const int lr = tid / 2;
    const int lk = (tid % 2) * 16;

    const bool a_ok = m0 + lr < M;
    const int  ar_m = m0 + (a_ok ? lr : 0);
    const float * Ap = ar_m < M1 ? A + (int64_t) ar_m * stride_a + lk : A2 + (int64_t)(ar_m - M1) * stride_a2 + lk;
    const float * Bp[4];
    bool b_ok[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        b_ok[j] = n0 + lr + 32*j < N;
        Bp[j]   = B + (int64_t)(n0 + (b_ok[j] ? lr + 32*j : 0)) * stride_b + lk;
    }

    float4 ar[4], br[4][4];
    auto load_tile = [&](const int k0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            ar[i] = a_ok ? *(const float4 *)(Ap + k0 + 4*i) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                br[j][i] = b_ok[j] ? *(const float4 *)(Bp[j] + k0 + 4*i) : make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
    };
    load_tile(0);

    for (int k0 = 0; k0 < K; k0 += SGT_TK) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            As[lk + 4*i + 0][lr] = ar[i].x; As[lk + 4*i + 1][lr] = ar[i].y; As[lk + 4*i + 2][lr] = ar[i].z; As[lk + 4*i + 3][lr] = ar[i].w;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                Bs[lk + 4*i + 0][lr + 32*j] = br[j][i].x; Bs[lk + 4*i + 1][lr + 32*j] = br[j][i].y;
                Bs[lk + 4*i + 2][lr + 32*j] = br[j][i].z; Bs[lk + 4*i + 3][lr + 32*j] = br[j][i].w;
            }
        }
        __syncthreads();

        if (k0 + SGT_TK < K) {
            load_tile(k0 + SGT_TK);
        }

#pragma unroll 8
        for (int k = 0; k < SGT_TK; ++k) {
            const float4 a0 = *(const float4 *)&As[k][tm*8];
            const float4 a1 = *(const float4 *)&As[k][tm*8 + 4];
            const float4 b0 = *(const float4 *)&Bs[k][tn*8];
            const float4 b1 = *(const float4 *)&Bs[k][tn*8 + 4];
            const float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const float b[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[j][i] += a[i]*b[j];
                }
            }
        }
    }

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int n = n0 + tn*8 + j;
        if (n >= N) {
            continue;
        }
        const int mo = m0 + tm*8;   // M1 % 8 == 0: the 8 outputs come from one of the two weights
        float * Cp = mo < M1 ? C + (int64_t) n * stride_c + mo : C2 + (int64_t) n * stride_c2 + (mo - M1);
        if (m0 + tm*8 + 7 < M) {
            *(float4 *) Cp       = make_float4(acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
            *(float4 *)(Cp + 4)  = make_float4(acc[j][4], acc[j][5], acc[j][6], acc[j][7]);
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (mo + i < M) {
                    Cp[i] = acc[j][i];
                }
            }
        }
    }
}

// Wider 64 (m) x 128 (n) x 16 (k) tile, 128 threads (8 x 16), 8 x 8 outputs per thread for M >= 64 (e.g. the
// 512-expert MoE router). Higher arithmetic intensity (42.7 vs 25.6 FMA/load), half the prefetch VGPRs (24 vs 80),
// and zero LDS bank conflicts (each wave writes 32 consecutive lr values across all 32 banks).
#define SGTW_TM 64
#define SGTW_TN 128
#define SGTW_TK 16
#define SGTW_THREADS 128

static __global__ void __launch_bounds__(SGTW_THREADS) mul_mat_f32_tile_wide(
        const float * __restrict__ A, const float * __restrict__ B, float * __restrict__ C,
        const int M, const int N, const int K, const int64_t stride_a, const int64_t stride_b, const int64_t stride_c) {
    __shared__ float As[SGTW_TK][SGTW_TM + SGT_PAD];
    __shared__ float Bs[SGTW_TK][SGTW_TN + SGT_PAD];

    const int tid = threadIdx.x;
    const int tm  = tid % 8;
    const int tn  = tid / 8;
    const int m0  = blockIdx.x * SGTW_TM;
    const int n0  = blockIdx.y * SGTW_TN;

    float acc[8][8] = {};

    const int lr = tid % 64;
    const int lk = (tid / 64) * 8;

    const bool a_ok = m0 + lr < M;
    const float * Ap = A + (int64_t)(m0 + (a_ok ? lr : 0)) * stride_a + lk;
    const float * Bp[2];
    bool b_ok[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        b_ok[j] = n0 + lr + 64 * j < N;
        Bp[j]   = B + (int64_t)(n0 + (b_ok[j] ? lr + 64 * j : 0)) * stride_b + lk;
    }

    float4 ar[2], br[2][2];
    auto load_tile = [&](const int k0) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            ar[i] = a_ok ? *(const float4 *)(Ap + k0 + 4 * i) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                br[j][i] = b_ok[j] ? *(const float4 *)(Bp[j] + k0 + 4 * i) : make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
    };
    load_tile(0);

    for (int k0 = 0; k0 < K; k0 += SGTW_TK) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            As[lk + 4 * i + 0][lr] = ar[i].x; As[lk + 4 * i + 1][lr] = ar[i].y;
            As[lk + 4 * i + 2][lr] = ar[i].z; As[lk + 4 * i + 3][lr] = ar[i].w;
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                Bs[lk + 4 * i + 0][lr + 64 * j] = br[j][i].x; Bs[lk + 4 * i + 1][lr + 64 * j] = br[j][i].y;
                Bs[lk + 4 * i + 2][lr + 64 * j] = br[j][i].z; Bs[lk + 4 * i + 3][lr + 64 * j] = br[j][i].w;
            }
        }
        __syncthreads();

        if (k0 + SGTW_TK < K) {
            load_tile(k0 + SGTW_TK);
        }

#pragma unroll 8
        for (int k = 0; k < SGTW_TK; ++k) {
            const float4 a0 = *(const float4 *)&As[k][tm * 8];
            const float4 a1 = *(const float4 *)&As[k][tm * 8 + 4];
            const float4 b0 = *(const float4 *)&Bs[k][tn * 8];
            const float4 b1 = *(const float4 *)&Bs[k][tn * 8 + 4];
            const float a[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const float b[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[j][i] += a[i] * b[j];
                }
            }
        }
    }

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int n = n0 + tn * 8 + j;
        if (n >= N) {
            continue;
        }
        const int mo = m0 + tm * 8;
        float * Cp = C + (int64_t) n * stride_c + mo;
        if (mo + 7 < M) {
            *(float4 *) Cp      = make_float4(acc[j][0], acc[j][1], acc[j][2], acc[j][3]);
            *(float4 *)(Cp + 4) = make_float4(acc[j][4], acc[j][5], acc[j][6], acc[j][7]);
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (mo + i < M) {
                    Cp[i] = acc[j][i];
                }
            }
        }
    }
}

#if defined(GGML_USE_HIP)
#if defined(RDNA4)
// halo-hybrid: RDNA4 3-pass BF16 WMMA SGEMM (A_hi*B_hi + A_hi*B_lo + A_lo*B_hi, exact FP32 exponent range,
// ~16-bit mantissa / rel_err ~3e-6, FP32 accumulation). 2.0x faster than scalar FMA mul_mat_f32_tile_wide
// on the 512-expert MoE router (3072x512 n=512: 165 -> 81 us; n=2048: 464 -> 232 us).
typedef __bf16 sgt_bf16x8 __attribute__((ext_vector_type(8)));
typedef float  sgt_f32x8  __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ sgt_f32x8 sgt_wmma_bf16(sgt_bf16x8 a, sgt_bf16x8 b, sgt_f32x8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

static __device__ __forceinline__ void sgt_split_bf16(float x, __bf16 & hi, __bf16 & lo) {
    const uint32_t u  = __builtin_bit_cast(uint32_t, x);
    const uint32_t h  = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    const float    hf = __builtin_bit_cast(float, h);
    const float    r  = isfinite(hf) ? (x - hf) : 0.0f;
    const uint32_t ru = __builtin_bit_cast(uint32_t, r);
    const uint32_t l  = (ru + 0x7FFFu + ((ru >> 16) & 1u)) >> 16;
    hi = __builtin_bit_cast(__bf16, (uint16_t) (h >> 16));
    lo = __builtin_bit_cast(__bf16, (uint16_t) l);
}

template <int BN, int NTHR>
static __global__ void __launch_bounds__(NTHR, NTHR == 128 ? 2 : 1) mul_mat_f32_wmma3_bf16_r4(
        const float * __restrict__ A, const float * __restrict__ B, float * __restrict__ C,
        const int M, const int N, const int K,
        const int64_t stride_a, const int64_t stride_b, const int64_t stride_c) {
    constexpr int BM = 64;
    constexpr int P  = 40; // 32 + 8 padding for bank-conflict-free 16B LDS reads
    __shared__ __bf16 Ahi[BM][P], Alo[BM][P];
    __shared__ __bf16 Bhi[BN][P], Blo[BN][P];

    const int tid     = threadIdx.x;
    const int wave    = tid >> 5;
    const int lane    = tid & 31;
    const int sub     = lane & 15;
    const int half_id = lane >> 4;
    const int wm      = (wave & 1) * 32;
    const int wn      = (wave >> 1) * 32;
    const int m0      = blockIdx.x * BM;
    const int n0      = blockIdx.y * BN;

    sgt_f32x8 acc[2][2] = {};

    // A: 64x32 floats. For NTHR=128: row=tid/2, k=(tid&1)*16 (4 float4s); for NTHR=256: row=tid/4, k=(tid&3)*8 (2 float4s)
    // B: BNx32 floats. Always row=tid/2, k=(tid&1)*16 (4 float4s) since BN=64@128t and BN=128@256t!
    constexpr int NA4 = (BM * 32) / (NTHR * 4);
    const int ar_r = tid / (32 / (NA4 * 4));
    const int ar_k = (tid % (32 / (NA4 * 4))) * (NA4 * 4);
    const int br_r = tid >> 1;
    const int br_k = (tid & 1) * 16;

    const bool a_ok = m0 + ar_r < M;
    const bool b_ok = n0 + br_r < N;
    const float * Ap = A + (int64_t) (m0 + (a_ok ? ar_r : 0)) * stride_a + ar_k;
    const float * Bp = B + (int64_t) (n0 + (b_ok ? br_r : 0)) * stride_b + br_k;

    float4 ar[NA4], br[4];
    auto load_tile = [&](const int k0) {
#pragma unroll
        for (int i = 0; i < NA4; ++i) {
            ar[i] = a_ok ? *(const float4 *) (Ap + k0 + 4 * i) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            br[i] = b_ok ? *(const float4 *) (Bp + k0 + 4 * i) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    auto stage_tile = [&]() {
#pragma unroll
        for (int i = 0; i < NA4; ++i) {
            const float fa[4] = { ar[i].x, ar[i].y, ar[i].z, ar[i].w };
            __bf16 ah[4], al[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                sgt_split_bf16(fa[e], ah[e], al[e]);
            }
            *(uint2 *) &Ahi[ar_r][ar_k + 4 * i] = *(const uint2 *) ah;
            *(uint2 *) &Alo[ar_r][ar_k + 4 * i] = *(const uint2 *) al;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float fb[4] = { br[i].x, br[i].y, br[i].z, br[i].w };
            __bf16 bh[4], bl[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                sgt_split_bf16(fb[e], bh[e], bl[e]);
            }
            *(uint2 *) &Bhi[br_r][br_k + 4 * i] = *(const uint2 *) bh;
            *(uint2 *) &Blo[br_r][br_k + 4 * i] = *(const uint2 *) bl;
        }
    };

    load_tile(0);
    for (int k0 = 0; k0 < K; k0 += 32) {
        stage_tile();
        __syncthreads();
        if (k0 + 32 < K) {
            load_tile(k0 + 32);
        }
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int ko = ks * 16 + half_id * 8;
            const sgt_bf16x8 ah0 = *(const sgt_bf16x8 *) &Ahi[wm + sub][ko];
            const sgt_bf16x8 ah1 = *(const sgt_bf16x8 *) &Ahi[wm + 16 + sub][ko];
            const sgt_bf16x8 al0 = *(const sgt_bf16x8 *) &Alo[wm + sub][ko];
            const sgt_bf16x8 al1 = *(const sgt_bf16x8 *) &Alo[wm + 16 + sub][ko];
            const sgt_bf16x8 bh0 = *(const sgt_bf16x8 *) &Bhi[wn + sub][ko];
            const sgt_bf16x8 bh1 = *(const sgt_bf16x8 *) &Bhi[wn + 16 + sub][ko];
            const sgt_bf16x8 bl0 = *(const sgt_bf16x8 *) &Blo[wn + sub][ko];
            const sgt_bf16x8 bl1 = *(const sgt_bf16x8 *) &Blo[wn + 16 + sub][ko];

            acc[0][0] = sgt_wmma_bf16(ah0, bh0, acc[0][0]);
            acc[0][0] = sgt_wmma_bf16(ah0, bl0, acc[0][0]);
            acc[0][0] = sgt_wmma_bf16(al0, bh0, acc[0][0]);

            acc[0][1] = sgt_wmma_bf16(ah1, bh0, acc[0][1]);
            acc[0][1] = sgt_wmma_bf16(ah1, bl0, acc[0][1]);
            acc[0][1] = sgt_wmma_bf16(al1, bh0, acc[0][1]);

            acc[1][0] = sgt_wmma_bf16(ah0, bh1, acc[1][0]);
            acc[1][0] = sgt_wmma_bf16(ah0, bl1, acc[1][0]);
            acc[1][0] = sgt_wmma_bf16(al0, bh1, acc[1][0]);

            acc[1][1] = sgt_wmma_bf16(ah1, bh1, acc[1][1]);
            acc[1][1] = sgt_wmma_bf16(ah1, bl1, acc[1][1]);
            acc[1][1] = sgt_wmma_bf16(al1, bh1, acc[1][1]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int n = n0 + wn + j * 16 + sub;
        if (n >= N) {
            continue;
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int mo = m0 + wm + i * 16 + 8 * half_id;
            float * Cp = C + (int64_t) n * stride_c + mo;
            if (mo + 7 < M && (uintptr_t) Cp % 16 == 0) {
                *(float4 *) Cp       = make_float4(acc[j][i][0], acc[j][i][1], acc[j][i][2], acc[j][i][3]);
                *(float4 *) (Cp + 4) = make_float4(acc[j][i][4], acc[j][i][5], acc[j][i][6], acc[j][i][7]);
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if (mo + e < M) {
                        Cp[e] = acc[j][i][e];
                    }
                }
            }
        }
    }
}
#else
template <int BN, int NTHR>
static __global__ void mul_mat_f32_wmma3_bf16_r4(
        const float * __restrict__, const float * __restrict__, float * __restrict__,
        const int, const int, const int, const int64_t, const int64_t, const int64_t) {
    NO_DEVICE_CODE;
}
#endif // defined(RDNA4)
#endif // defined(GGML_USE_HIP)

static bool f32_tile_disabled() {
    static const bool disabled = ggml_env_flag("GGML_CUDA_NO_F32_TILE", false);
    return disabled;
}

// the checks below without the launch: this GEMM would run on the tile kernel
static bool f32_tile_ok(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);

bool ggml_cuda_mul_mat_f32_tile(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    if (f32_tile_disabled() || !f32_tile_ok(src0, src1, dst)) {
        return false;
    }
    const int64_t K = src0->ne[0];
    const int64_t M = src0->ne[1];
    const int64_t N = src1->ne[1];
#if defined(GGML_USE_HIP)
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (GGML_CUDA_CC_IS_RDNA4(cc) && M >= 64 && N >= 64) {
        const int64_t blocks128 = ((M + 63) / 64) * ((N + 127) / 128);
        const int nsm = ggml_cuda_info().devices[ctx.device].nsm;
        if (blocks128 >= nsm) {
            const dim3 grid((M + 63) / 64, (N + 127) / 128, 1);
            mul_mat_f32_wmma3_bf16_r4<128, 256><<<grid, 256, 0, ctx.stream()>>>(
                (const float *) src0->data, (const float *) src1->data, (float *) dst->data,
                (int) M, (int) N, (int) K, src0->nb[1] / sizeof(float), src1->nb[1] / sizeof(float), dst->nb[1] / sizeof(float));
        } else {
            const dim3 grid((M + 63) / 64, (N + 63) / 64, 1);
            mul_mat_f32_wmma3_bf16_r4<64, 128><<<grid, 128, 0, ctx.stream()>>>(
                (const float *) src0->data, (const float *) src1->data, (float *) dst->data,
                (int) M, (int) N, (int) K, src0->nb[1] / sizeof(float), src1->nb[1] / sizeof(float), dst->nb[1] / sizeof(float));
        }
        CUDA_CHECK(cudaGetLastError());
        return true;
    }
#endif
    if (M >= SGTW_TM) {
        const dim3 grid((M + SGTW_TM - 1) / SGTW_TM, (N + SGTW_TN - 1) / SGTW_TN, 1);
        mul_mat_f32_tile_wide<<<grid, SGTW_THREADS, 0, ctx.stream()>>>(
            (const float *) src0->data, (const float *) src1->data, (float *) dst->data,
            (int) M, (int) N, (int) K, src0->nb[1] / sizeof(float), src1->nb[1] / sizeof(float), dst->nb[1] / sizeof(float));
    } else {
        const dim3 grid((M + SGT_TM - 1) / SGT_TM, (N + SGT_TN - 1) / SGT_TN, 1);
        mul_mat_f32_tile<<<grid, SGT_THREADS, 0, ctx.stream()>>>(
            (const float *) src0->data, (const float *) src1->data, (float *) dst->data,
            (int) M, (int) N, (int) K, src0->nb[1] / sizeof(float), src1->nb[1] / sizeof(float), dst->nb[1] / sizeof(float),
            nullptr, nullptr, (int) M, 0, 0);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

bool ggml_cuda_mul_mat_f32_tile_pair(ggml_backend_cuda_context & ctx, const ggml_tensor * w1, const ggml_tensor * w2,
        const ggml_tensor * src1, ggml_tensor * dst1, ggml_tensor * dst2) {
    static const bool off = ggml_env_flag("GGML_CUDA_NO_F32_TILE_PAIR", false);
    if (off || f32_tile_disabled() || !f32_tile_ok(w1, src1, dst1) || !f32_tile_ok(w2, src1, dst2) || w1->ne[0] != w2->ne[0] ||
            w1->ne[1] % 8 != 0 || w2->ne[1] % 4 != 0 || w1->ne[1] + w2->ne[1] > 1024 || (w2->nb[1] % 16) != 0 ||
            (dst1->nb[1] % 16) != 0 || (dst2->nb[1] % 16) != 0 || src1->ne[1] != dst2->ne[1]) {
        return false;
    }
    const int64_t K  = w1->ne[0];
    const int64_t M1 = w1->ne[1];
    const int64_t M  = M1 + w2->ne[1];
    const int64_t N  = src1->ne[1];
    const dim3 grid((M + SGT_TM - 1) / SGT_TM, (N + SGT_TN - 1) / SGT_TN, 1);
    mul_mat_f32_tile<<<grid, SGT_THREADS, 0, ctx.stream()>>>(
        (const float *) w1->data, (const float *) src1->data, (float *) dst1->data,
        (int) M, (int) N, (int) K, w1->nb[1] / sizeof(float), src1->nb[1] / sizeof(float), dst1->nb[1] / sizeof(float),
        (const float *) w2->data, (float *) dst2->data, (int) M1, w2->nb[1] / sizeof(float), dst2->nb[1] / sizeof(float));
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static bool f32_tile_ok(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (src0->nb[0] != sizeof(float) || src1->nb[0] != sizeof(float) || !ggml_is_contiguous(dst)) {
        return false;
    }
    const int64_t K = src0->ne[0];
    const int64_t M = src0->ne[1];
    const int64_t N = src1->ne[1];
    if (K % SGT_TK != 0 || (src0->nb[1] % 16) != 0 || (src1->nb[1] % 16) != 0 || M > (1 << 30) || N > (1 << 30)) {
        return false;
    }
    // the shape it is for: many tokens against a thin weight; wider weights keep the vendor GEMM
    if (N <= 16 || M > 1024) {
        return false;
    }
    GGML_UNUSED(K);
    return true;
}
