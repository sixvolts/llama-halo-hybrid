#include "mmvq.cuh"
#include "hc.cuh"
#include "quantize.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <cstdint>
#include <type_traits>

// only enabled on DGX Spark, where it is a gain on every type below. On the higher-bandwidth parts the kernel
// has little exposed latency left to hide and the extra requests cost more than they save.
// For perf data, see https://github.com/ggml-org/llama.cpp/pull/26705#issuecomment-5569335031
#if defined(GGML_USE_HIP) || __CUDA_ARCH__ == GGML_CUDA_CC_DGX_SPARK
// returns true only for those quants that benefit from prefetch and false otherwise
static constexpr __host__ __device__ bool mmvq_should_prefetch(ggml_type type) {
#if defined(GGML_USE_HIP)
    // IQ4_XS experts on gfx1151 stream 2.4 GB of weights per decode token; the next K blocks are
    // needed a few iterations later and the APU has less latency hiding than the card.
    return type == GGML_TYPE_IQ4_XS;
#else
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
#endif
}

static __device__ __forceinline__ void mmvq_prefetch_l2(const void * p) {
#if defined(GGML_USE_HIP)
    __builtin_prefetch(p, 0, 1);
#else
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
#endif
}
#endif

typedef float (*vec_dot_q_cuda_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return vec_dot_q1_0_q8_1;
        case GGML_TYPE_Q2_0:    return vec_dot_q2_0_q8_1;
        case GGML_TYPE_Q4_0:    return vec_dot_q4_0_q8_1;
        case GGML_TYPE_Q4_1:    return vec_dot_q4_1_q8_1;
        case GGML_TYPE_Q5_0:    return vec_dot_q5_0_q8_1;
        case GGML_TYPE_Q5_1:    return vec_dot_q5_1_q8_1;
        case GGML_TYPE_Q8_0:    return vec_dot_q8_0_q8_1;
        case GGML_TYPE_MXFP4:   return vec_dot_mxfp4_q8_1;
        case GGML_TYPE_NVFP4:   return vec_dot_nvfp4_q8_1;
        case GGML_TYPE_Q2_K:    return vec_dot_q2_K_q8_1;
        case GGML_TYPE_Q3_K:    return vec_dot_q3_K_q8_1;
        case GGML_TYPE_Q4_K:    return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K:    return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K:    return vec_dot_q6_K_q8_1;
        case GGML_TYPE_IQ2_XXS: return vec_dot_iq2_xxs_q8_1;
        case GGML_TYPE_IQ2_XS:  return vec_dot_iq2_xs_q8_1;
        case GGML_TYPE_IQ2_S:   return vec_dot_iq2_s_q8_1;
        case GGML_TYPE_IQ3_XXS: return vec_dot_iq3_xxs_q8_1;
        case GGML_TYPE_IQ1_S:   return vec_dot_iq1_s_q8_1;
        case GGML_TYPE_IQ1_M:   return vec_dot_iq1_m_q8_1;
        case GGML_TYPE_IQ4_NL:  return vec_dot_iq4_nl_q8_1;
        case GGML_TYPE_IQ4_XS:  return vec_dot_iq4_xs_q8_1;
        case GGML_TYPE_IQ3_S:   return vec_dot_iq3_s_q8_1;
        default:                return nullptr;
    }
}

static constexpr __host__ __device__ int get_vdr_mmvq(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return VDR_Q1_0_Q8_1_MMVQ;
        case GGML_TYPE_Q2_0:    return VDR_Q2_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_0:    return VDR_Q4_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_1:    return VDR_Q4_1_Q8_1_MMVQ;
        case GGML_TYPE_Q5_0:    return VDR_Q5_0_Q8_1_MMVQ;
        case GGML_TYPE_Q5_1:    return VDR_Q5_1_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0:    return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_MXFP4:   return VDR_MXFP4_Q8_1_MMVQ;
        case GGML_TYPE_NVFP4:   return VDR_NVFP4_Q8_1_MMVQ;
        case GGML_TYPE_Q2_K:    return VDR_Q2_K_Q8_1_MMVQ;
        case GGML_TYPE_Q3_K:    return VDR_Q3_K_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:    return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:    return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K:    return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XXS: return VDR_IQ2_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XS:  return VDR_IQ2_XS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_S:   return VDR_IQ2_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_XXS: return VDR_IQ3_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_S:   return VDR_IQ3_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_NL:  return VDR_IQ4_NL_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS:  return VDR_IQ4_XS_Q8_1_MMVQ;
        default:                return 1;
    }
}

enum mmvq_parameter_table_id {
    MMVQ_PARAMETERS_GENERIC = 0,
    MMVQ_PARAMETERS_TURING,
    MMVQ_PARAMETERS_GCN,
    MMVQ_PARAMETERS_RDNA2,
    MMVQ_PARAMETERS_RDNA3_0,
    MMVQ_PARAMETERS_RDNA4,
    MMVQ_PARAMETERS_GB10,
    // halo-hybrid: real RDNA2 (gfx103x). gfx1151 also uses the RDNA2 table above (measured against the RDNA3_0 one
    // on the real model), so the Navi21 tuning (llama-navi21-furnace 0aa20a02b, b5f65d215, 05512bb1d) gets its own id
    MMVQ_PARAMETERS_NAVI21
};

static constexpr __device__ mmvq_parameter_table_id get_device_table_id() {
#if defined(RDNA4)
    return MMVQ_PARAMETERS_RDNA4;
#elif defined(RDNA3_0)
    return MMVQ_PARAMETERS_RDNA3_0;
#elif defined(RDNA3_5)
    return MMVQ_PARAMETERS_RDNA2;
#elif defined(RDNA2)
    return MMVQ_PARAMETERS_NAVI21;
#elif defined(GCN) || defined(CDNA)
    return MMVQ_PARAMETERS_GCN;
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ < GGML_CUDA_CC_AMPERE
    return MMVQ_PARAMETERS_TURING;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_DGX_SPARK
    return MMVQ_PARAMETERS_GB10;
#else
    return MMVQ_PARAMETERS_GENERIC;
#endif
}

static __host__ mmvq_parameter_table_id get_device_table_id(int cc) {
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        return MMVQ_PARAMETERS_RDNA4;
    }
    if (GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return MMVQ_PARAMETERS_RDNA3_0;
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        return MMVQ_PARAMETERS_RDNA2;
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc)) {
        return MMVQ_PARAMETERS_NAVI21;
    }
    if (GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc)) {
        return MMVQ_PARAMETERS_GCN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return MMVQ_PARAMETERS_TURING;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_DGX_SPARK) {
        return MMVQ_PARAMETERS_GB10;
    }
    return MMVQ_PARAMETERS_GENERIC;
}

// Per-architecture maximum batch size for which MMVQ should be used for MUL_MAT_ID.
// Returns a value <= MMVQ_MAX_BATCH_SIZE. Default is MMVQ_MAX_BATCH_SIZE.
// Check https://github.com/ggml-org/llama.cpp/pull/20905#issuecomment-4145835627 for details

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_pascal_older(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 4;
        case GGML_TYPE_NVFP4:   return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 6;
        case GGML_TYPE_Q4_1:    return 6;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_0:    return 6;
        case GGML_TYPE_Q5_1:    return 6;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_turing_plus(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 7;
        case GGML_TYPE_IQ3_S:   return 6;
        case GGML_TYPE_IQ3_XXS: return 7;
        case GGML_TYPE_MXFP4:   return 7;
        case GGML_TYPE_NVFP4:   return 8;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_gcn(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 5;
        case GGML_TYPE_IQ1_M:   return 5;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 5;
        case GGML_TYPE_Q4_1:    return 5;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_cdna(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 5;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna1_rdna2(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_K:    return 6;
        case GGML_TYPE_Q6_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna3(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 6;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}
// halo-hybrid: Q4_K/Q5_K/Q6_K cap at 2 on RDNA3.5 (RDNA3 keeps 4). mul_mat_vec_q_moe streams an expert once per (token, slot)
//     pair, MMQ once per distinct expert; on real text the tokens of a speculative verify batch share experts, and on
//     gfx1151 (GLM-5.3-Flash, two-host) MMQ took the verify graph from 90.6 to 87.8 ms at 3 tokens and 112.9 to 107.3
//     at 4 while random-routing isolation showed a tie. GGML_CUDA_MMID_MMVQ_MAX_RDNA3=<n> (RDNA3 and 3.5) still lowers it further.
static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna3_5(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 6;
        case GGML_TYPE_Q4_K:    return 2;
        case GGML_TYPE_Q5_K:    return 2;
        case GGML_TYPE_Q6_K:    return 2;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna4(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 7;
        case GGML_TYPE_IQ1_M:   return 7;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 7;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 5;
        case GGML_TYPE_NVFP4:   return 5;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 7;
        case GGML_TYPE_Q4_1:    return 7;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_0:    return 7;
        case GGML_TYPE_Q5_1:    return 7;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 5;
        case GGML_TYPE_Q8_0:    return 7;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

// halo-hybrid: the multi-token MoE GEMV (mul_mat_vec_q_moe) gives every (token, expert slot) pair its own warp, so
//     an expert chosen by two tokens of a verify batch is streamed twice, while MMQ streams each distinct expert once.
//     On real text neighbouring tokens share experts, so the crossover is lower than the random-routing tables
//     assume. GGML_CUDA_MMID_MMVQ_MAX_RDNA3=<n> / _RDNA4=<n> caps the vector path at n tokens for the K-quants on
//     that family (lowering only; the compiled kernels cover every smaller width).
static int get_mmvq_mmid_max_batch_env_cap(int cc) {
    static const int cap3 = (int) ggml_env_int("GGML_CUDA_MMID_MMVQ_MAX_RDNA3", 0);
    static const int cap4 = (int) ggml_env_int("GGML_CUDA_MMID_MMVQ_MAX_RDNA4", 0);
    if (GGML_CUDA_CC_IS_RDNA4(cc)) { return cap4; }
    if (GGML_CUDA_CC_IS_RDNA3(cc)) { return cap3; }
    return 0;
}

static int get_mmvq_mmid_max_batch_uncapped(ggml_type type, int cc);

// Host function: returns the max batch size for the current arch+type at runtime.
bool ggml_cuda_mmvq_moe_grouped_enabled(ggml_type type);

int get_mmvq_mmid_max_batch(ggml_type type, int cc, int64_t n_used) {
    const int n = get_mmvq_mmid_max_batch_uncapped(type, cc);
    if (ggml_cuda_mmvq_moe_grouped_enabled(type)) {
        // halo-hybrid: the grouped MoE GEMV reads each distinct expert once, like MMQ, without MMQ's tile overhead;
        //     only widths whose n_tokens*n_used fit its 256-pair table (MMVQ_GRP_MAX_PAIRS) - wider ones fall to the
        //     per-pair kernel, which must stay within the arch's own max
        const int64_t grp = std::min<int64_t>(MMVQ_MAX_BATCH_SIZE, 256 / std::max<int64_t>(1, n_used));
        return std::max<int>(n, (int) grp);
    }
    const int cap = get_mmvq_mmid_max_batch_env_cap(cc);
    const bool kquant = type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K;
    return (cap > 0 && kquant) ? std::min(n, cap) : n;
}

static int get_mmvq_mmid_max_batch_uncapped(ggml_type type, int cc) {
    // NVIDIA: Volta, Ada Lovelace, and Blackwell always use MMVQ for MUL_MAT_ID.
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        if (cc == GGML_CUDA_CC_VOLTA || cc >= GGML_CUDA_CC_ADA_LOVELACE) {
            return MMVQ_MAX_BATCH_SIZE;
        }
        if (cc >= GGML_CUDA_CC_TURING) {
            return get_mmvq_mmid_max_batch_turing_plus(type);
        }
        return get_mmvq_mmid_max_batch_pascal_older(type);
    }

    // AMD
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        if (GGML_CUDA_CC_IS_RDNA4(cc)) {
            return get_mmvq_mmid_max_batch_rdna4(type);
        }
        if (GGML_CUDA_CC_IS_RDNA3_5(cc)) {
            return get_mmvq_mmid_max_batch_rdna3_5(type);
        }
        if (GGML_CUDA_CC_IS_RDNA3(cc)) {
            return get_mmvq_mmid_max_batch_rdna3(type);
        }
        if (GGML_CUDA_CC_IS_RDNA1(cc) || GGML_CUDA_CC_IS_RDNA2(cc)) {
            return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
        }
        if (GGML_CUDA_CC_IS_CDNA(cc)) {
            return get_mmvq_mmid_max_batch_cdna(type);
        }
        if (GGML_CUDA_CC_IS_GCN(cc)) {
            return get_mmvq_mmid_max_batch_gcn(type);
        }
    }
    return MMVQ_MAX_BATCH_SIZE;
}

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11) {
    if (!ggml_is_quantized(type)) {
        return false;
    }
    // k-quants cost more to decode and mvq redoes that per column, so MMQ wins sooner.
    // Only list quant-types MMQ supports, others would fall back to cuBLAS.
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ADA_LOVELACE) {
        switch (type) { // tuned on RTX 4090
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_BLACKWELL) {
        switch (type) { // tuned on RTX 5090
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_DGX_SPARK) {
        switch (type) { // tuned on DGX Spark GB10
            case GGML_TYPE_Q2_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ORIN) {
        switch (type) { // tuned for Jetson Orin
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
                return ne11 <= 1;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_VOLTA) {
        switch (type) {
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        if (GGML_CUDA_CC_IS_CDNA1(cc)) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q5_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q8_0:
                    return ne11 <= 6;
                case GGML_TYPE_Q2_K:
                    return ne11 <= 4;
                case GGML_TYPE_Q3_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q4_K:
                    return ne11 <= 2;
                case GGML_TYPE_Q5_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q6_K:
                    return ne11 <= 4;
                case GGML_TYPE_IQ1_S:
                    return ne11 <= 5;
                case GGML_TYPE_IQ2_XXS:
                case GGML_TYPE_IQ3_S:
                case GGML_TYPE_IQ4_XS:
                    return ne11 <= 6;
                default:
                    return ne11 <= MMVQ_MAX_BATCH_SIZE;
            }
        }
        switch (type) { // tuned for CDNA2
            case GGML_TYPE_Q2_K:
                return ne11 <= 5;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 3;
            case GGML_TYPE_Q6_K:
                return ne11 <= 5;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    return ne11 <= MMVQ_MAX_BATCH_SIZE;
}

// Device constexpr: returns the max batch size for the current arch+type at compile time.
template <ggml_type type>
static constexpr __device__ int get_mmvq_mmid_max_batch_for_device() {
#if defined(RDNA4)
    return get_mmvq_mmid_max_batch_rdna4(type);
#elif defined(RDNA3_5)
    return get_mmvq_mmid_max_batch_rdna3_5(type);
#elif defined(RDNA3)
    return get_mmvq_mmid_max_batch_rdna3(type);
#elif defined(RDNA2) || defined(RDNA1)
    return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
#elif defined(CDNA)
    return get_mmvq_mmid_max_batch_cdna(type);
#elif defined(GCN)
    return get_mmvq_mmid_max_batch_gcn(type);
#elif !defined(GGML_USE_MUSA) && (__CUDA_ARCH__ == GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ >= GGML_CUDA_CC_ADA_LOVELACE)
    return MMVQ_MAX_BATCH_SIZE;
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING
    return get_mmvq_mmid_max_batch_turing_plus(type);
#else
    return get_mmvq_mmid_max_batch_pascal_older(type);
#endif
}

// halo-hybrid: RDNA3 launch variants for ncols_dst 2..4 beyond upstream's one wave per row, the 8-warp wide block
// (halve_iters tag) and the 32-warp tall block (small_k tag): 2 or 4 warps splitting K, or one wave per 2 rows.
// The host picks one per launch (see the ncols_dst 2..4 planner in mul_mat_vec_q_switch_ncols_dst).
// RDNA4 uses the one-wave-per-2-rows variant at ncols_dst 5..8 over a short K, where a wave would otherwise re-read
// up to 8 activation columns for one short weight row.
enum mmvq_lv : int { MMVQ_LV_NONE = 0, MMVQ_LV_2W = 1, MMVQ_LV_4W = 2, MMVQ_LV_RPB2 = 3 };
static constexpr __host__ __device__ int mmvq_lv_nwarps(int lv) { return lv == MMVQ_LV_2W ? 2 : lv == MMVQ_LV_4W ? 4 : 1; }
static constexpr __host__ __device__ int mmvq_lv_rows(int lv) { return lv == MMVQ_LV_RPB2 ? 2 : 1; }

static constexpr __host__ __device__ int calc_nwarps(ggml_type type, int ncols_dst, mmvq_parameter_table_id table_id, bool small_k = false, bool halve_iters = false, int lv = MMVQ_LV_NONE) {
    if (lv != MMVQ_LV_NONE && table_id == MMVQ_PARAMETERS_RDNA3_0 && ncols_dst != 1 && ncols_dst <= 4 &&
            calc_nwarps(type, ncols_dst, table_id, false, true) > 1) {   // the types the wide block is promoted for
        return mmvq_lv_nwarps(lv);
    }
    if (lv != MMVQ_LV_NONE && table_id == MMVQ_PARAMETERS_RDNA4 && ncols_dst > 4 && ncols_dst <= 8 &&
            calc_nwarps(type, ncols_dst, table_id, false, true) > 1) {
        return mmvq_lv_nwarps(lv);
    }
    if (table_id == MMVQ_PARAMETERS_GENERIC) {
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    } else if (table_id == MMVQ_PARAMETERS_GCN) {
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 2;
            case 5:
            case 6:
            case 7:
            case 8:
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_RDNA4) {
        // nwarps=8 benefits types with simple vec_dot on RDNA4 (ncols_dst=1).
        // Types with complex vec_dot (Q3_K, IQ2_*, IQ3_*) regress due to register
        // pressure and lookup table contention at higher thread counts.
        // halo-hybrid: the same 8-warp block for ncols_dst 2..4 when the host asks for it (small_k or
        // halve_iters tag). Upstream launches ONE wave per row there, which on a 128-SIMD part leaves
        // short-M GEMVs (24..2048 rows) as serial latency chains at 2-35% of DRAM bandwidth; decode with
        // an MTP draft runs at n=3, so every dense GEMV of a decode step took that path.
        // The small_k tag at ncols_dst 2..4 is the TALL launch instead: 32 warps per block for a handful of rows
        // over a long K (hc_fn 24 x 16384: 24 blocks x 8 warps = 192 waves, 8 dependent DRAM trips each, 15-18 us
        // in situ; 32 warps make it 2 trips).
        // (2026-11-07: the wide block below through ncols_dst 8, the verify widths of a prompt-lookup copy; tall stays
        // at 2..4, its 31 x ncols x 32 float reduction buffers would take 63 KB of LDS at 8 columns with a fused gate)
        if (ncols_dst != 1 && ncols_dst <= 4 && small_k) {
            switch (type) {
                case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1: case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K: case GGML_TYPE_IQ4_NL:
                    return 32;
                default:
                    return 1;
            }
        }
        if (ncols_dst == 1 || (ncols_dst <= 8 && halve_iters)) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_IQ4_XS:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA3_0) {
        // halo-hybrid: ncols_dst 2..4 get RDNA4's tall (small_k tag, 32 warps) and wide (halve_iters tag, 8 warps)
        // blocks when the host asks for them (see the ncols_dst 2..4 launch); upstream ran one wave per row there.
        if (ncols_dst != 1 && ncols_dst <= 4 && (small_k || halve_iters)) {
            switch (type) {
                case GGML_TYPE_Q4_0: case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1: case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q4_K: case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K: case GGML_TYPE_IQ4_NL:
                    return small_k ? 32 : 8;
                case GGML_TYPE_Q2_K: case GGML_TYPE_IQ4_XS:
                    return small_k ? 1 : 8;
                default:
                    return 1;
            }
        }
        // RDNA3 (W7900): stricter whitelist than RDNA4.
        // Q2_K / Q5_K / IQ4_XS regress in full quant sweeps.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                    return 8;
                case GGML_TYPE_Q6_K:
                    return 2;
                case GGML_TYPE_IQ4_NL:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_TURING) {
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q3_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                    return 2;
                default:
                    return 4;
            }
        }
        switch (ncols_dst) {
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GB10) {
        const int generic = calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
        // Only worth the wider block when it actually retires the K loop in half the trips (Observation)
        if (ncols_dst == 1 && !small_k && halve_iters) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                    return 2 * generic;
                default:
                    break;
            }
        }
        return generic;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA2) {
        // gfx1151: long-K q8 rows starve a single wave; eight waves split K and meet in LDS (checked in
        // should_halve_iters so short K keeps the one-wave launch below).
        if (ncols_dst == 1 && halve_iters && type == GGML_TYPE_Q8_0) {
            return 8;
        }
        return 1;
    }
    // Navi21 (V620, from llama-navi21-furnace): upstream had no RDNA2 entry, so every dispatch ran as one wave32
    // workgroup. ncols_dst == 1 wants 4 waves to keep enough loads in flight; the verify shapes carry ncols_dst
    // accumulators per wave, so wider blocks stop paying (V620, Qwen3.8-27B: 2..4 at 2 waves +6.3%, 5..8 at 1 wave
    // with 4 rows per block +7.6%)
    if (table_id == MMVQ_PARAMETERS_NAVI21) {
        if (ncols_dst == 1) {
            return 4;
        }
        if (ncols_dst <= 4) {
            return 2;
        }
        return 1;
    }
    return 1;
}

static constexpr __host__ __device__ int calc_rows_per_block(int ncols_dst, int table_id, bool small_k = false, int nwarps = 1, int lv = MMVQ_LV_NONE) {
    if (lv != MMVQ_LV_NONE && ((table_id == MMVQ_PARAMETERS_RDNA3_0 && ncols_dst != 1 && ncols_dst <= 4) ||
                               (table_id == MMVQ_PARAMETERS_RDNA4 && ncols_dst > 4 && ncols_dst <= 8))) {
        return mmvq_lv_rows(lv);
    }
    if (table_id == MMVQ_PARAMETERS_RDNA4) {
        // halo-hybrid: small-K rows-per-block mode on RDNA4 (K=2560 rows took 2 loop trips + an 8-warp reduction)
        return (ncols_dst == 1 && small_k) ? nwarps : 1;
    }
    if (table_id == MMVQ_PARAMETERS_NAVI21) {
        switch (ncols_dst) {
            case 1:
                return small_k ? nwarps : 1;
            case 2:
            case 3:
            case 4:
                return 2;
            // 5..8 (block-drafter verify): 4 rows amortise the 8 y-columns each wave holds; 8 rows regress
            case 5:
            case 6:
            case 7:
            case 8:
                return 4;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_GCN || table_id == MMVQ_PARAMETERS_TURING || table_id == MMVQ_PARAMETERS_GB10) {
        switch (ncols_dst) {
            case 1:
                return small_k ? nwarps : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    return 1;
}

// halo-hybrid: upstream disables the small-K rows-per-block mode on every RDNA part. On RDNA4
// (R9700, gfx1201) it is what fixes short-K matvecs: a Q8_0 [10240 x 320] row went from 23 us
// (150 GB/s, one 256-thread block per row doing one loop trip) to 7 us (490 GB/s), and the
// large-K shapes are unchanged within 1%. Measured -6% per decoded token on Qwen3.8-Flash-Next.
// GGML_CUDA_MMVQ_NO_SMALLK=1 restores the upstream behaviour.
// halo-hybrid: 8-warp blocks for ncols_dst 2..4 on RDNA4 and RDNA3 (see calc_nwarps). GGML_CUDA_MMVQ_NO_WIDE=1
// restores the upstream one-wave-per-row launch for A/B.
static bool ggml_cuda_mmvq_wide() {
    static const bool enabled = !ggml_env_flag("GGML_CUDA_MMVQ_NO_WIDE", false);
    return enabled;
}

static bool ggml_cuda_mmvq_rdna4_small_k() {
    static const bool enabled = !ggml_env_flag("GGML_CUDA_MMVQ_NO_SMALLK", false);
    return enabled;
}

template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false, bool halve_iters = false, int lv = MMVQ_LV_NONE>
__launch_bounds__(calc_nwarps(type, ncols_dst, get_device_table_id(), small_k, halve_iters, lv)*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, float * dst_ptr,
        const uint32_t ncols_x, const uint32_t nrows_dst, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    constexpr int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters, lv);
    constexpr int rows_per_cuda_block = calc_rows_per_block(ncols_dst, table_id, small_k, nwarps, lv);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const     int tid = warp_size*threadIdx.y + threadIdx.x;
    const     int row0 = rows_per_cuda_block*blockIdx.x;
    const     int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps*warp_size / qi;

    const uint32_t channel_dst = blockIdx.y;

    uint32_t channel_x;
    uint32_t channel_y;
    uint32_t sample_dst;

    ggml_cuda_pdl_sync();
    channel_x  = ncols_dst == 1 && ids ? ids[channel_dst]                     : fastdiv(channel_dst, channel_ratio);
    channel_y  = ncols_dst == 1 && ids ? fastmodulo(channel_dst, nchannels_y) : channel_dst;
    sample_dst = blockIdx.z;


    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    if constexpr (has_fusion) {
        // halo-hybrid: the KDA beta sigmoid rides on block 0 (see ggml_cuda_mm_fusion_args_device::aux_dst); an
        // in-place alias of aux_src is fine, each element is read and written by the same thread
        if (fusion.aux_dst && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0) {
            for (uint32_t e = tid; e < fusion.aux_n; e += nwarps*warp_size) {
                fusion.aux_dst[e] = 1.0f / (1.0f + expf(-fusion.aux_src[e]));
            }
        }
    }

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    bool use_scale = false;
    bool use_gate_scale = false;
    [[maybe_unused]] const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    const float * x_scale = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op active_glu;
    float glu_limit = 0.0f;

    if constexpr (has_fusion) {
        use_gate      = fusion.gate      != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
        glu_limit     = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            use_scale      = fusion.x_scale    != nullptr;
            use_gate_scale = fusion.gate_scale != nullptr && use_gate;
            x_scale        = (const float *) fusion.x_scale;
            gate_scale     = (const float *) fusion.gate_scale;
        }
    }


    [[maybe_unused]] float x_biases[ncols_dst]    = { 0.0f };
    [[maybe_unused]] float gate_biases[ncols_dst] = { 0.0f };
    [[maybe_unused]] float x_scales = 1.0f;
    [[maybe_unused]] float gate_scales = 1.0f;
    [[maybe_unused]] float x_mul_v = 1.0f;
    if constexpr (has_fusion) {
        // 1. Hide latency by prefetching bias, gates and scales here
        // 2. load only on threads that won't die after partial sum calculation
        const uint32_t channel_bias = ids ? channel_x : channel_dst;
        if (threadIdx.x < rows_per_cuda_block && threadIdx.y == 0 &&
            (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_dst)) {
            if (fusion.x_mul) {   // halo-hybrid: KDA gate tail multiplier, same thread as the row's epilogue
                x_mul_v = fusion.x_mul[(row0 + threadIdx.x) / fusion.x_mul_div];
            }
            if (use_bias) {
                x_bias = x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    x_biases[j] = x_bias[j * fusion.x_bias_stride_col + threadIdx.x];
                }
            }
            if (use_gate_bias) {
                gate_bias = gate_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    gate_biases[j] = gate_bias[j * fusion.gate_bias_stride_col + threadIdx.x];
                }
            }
            if constexpr (type == GGML_TYPE_NVFP4) {
                if (use_scale) {
                    x_scales = x_scale[ids ? channel_x : 0];
                }
                if (use_gate_scale) {
                    gate_scales = gate_scale[ids ? channel_x : 0];
                }
            }
        }
    }

    // partial sum for each thread
    float tmp[ncols_dst][rows_per_cuda_block] = {{0.0f}};
    float tmp_gate[ncols_dst][rows_per_cuda_block] = {{0.0f}};

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x + row0*stride_row_x;

    // halo-hybrid: the K loop is instantiated once per gate state so its body carries no runtime branch: with
    // `if (use_gate)` inside the loop the compiler emitted one basic block per column, each waiting on its own y
    // (and re-loaded gate) fetch, so a fused trip cost one DRAM round trip plus ncols_dst serialized L2 round trips;
    // branch-free, every load of a trip is issued before the first s_waitcnt (same arithmetic, same order).
    const auto k_loop = [&](auto gate_tag) {
        constexpr bool with_gate = decltype(gate_tag)::value;
        for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

            // x block quant index when casting the quants to int
            const int kqs = vdr * (tid % (qi/vdr));

#if defined(GGML_USE_HIP) || __CUDA_ARCH__ == GGML_CUDA_CC_DGX_SPARK
            // start the next iterations' weight loads early
            if constexpr (mmvq_should_prefetch(type)) {
                constexpr int pf_dist = 2; // loop iterations, not blocks
                const int kbx_pf = kbx + pf_dist*blocks_per_iter;
                if (kbx_pf < blocks_per_row_x) {
#pragma unroll
                    for (int i = 0; i < rows_per_cuda_block; ++i) {
                        const size_t off = (size_t)(kbx_offset + i*stride_row_x + kbx_pf) * ggml_cuda_type_traits<type>::bs;
                        mmvq_prefetch_l2((const char *) vx + off);
                        if constexpr (has_fusion && with_gate) {
                            mmvq_prefetch_l2((const char *) vgate + off);
                        }
                    }
                }
            }
#endif

#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    tmp[j][i] += vec_dot_q_cuda(
                        vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    if constexpr (has_fusion && with_gate) {
                        tmp_gate[j][i] += vec_dot_q_cuda(
                            vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    };
    if constexpr (has_fusion) {
        if (use_gate) {
            k_loop(std::true_type{});
        } else {
            k_loop(std::false_type{});
        }
    } else {
        k_loop(std::false_type{});
    }

    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];
    [[maybe_unused]] __shared__ float tmp_shared_gate[(has_fusion && (nwarps-1 > 0)) ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];

    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_shared_gate[threadIdx.y-1][j][i][threadIdx.x] = tmp_gate[j][i];
                    }
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

    dst += sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;

    // sum up partial sums and write back result
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
            for (int l = 0; l < nwarps-1; ++l) {
                tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] += tmp_shared_gate[l][j][i][threadIdx.x];
                    }
                }
            }
            tmp[j][i] = warp_reduce_sum<warp_size>(tmp[j][i]);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[j][i] = warp_reduce_sum<warp_size>(tmp_gate[j][i]);
                }
            }

            if (threadIdx.x == i && (rows_per_cuda_block == 1 || uint32_t(row0 + i) < nrows_dst)) {
                float result = tmp[j][i];
                if constexpr (has_fusion) {
                    if constexpr (type == GGML_TYPE_NVFP4) {
                        result *= x_scales;
                    }
                    result += x_biases[j];
                    if (use_gate) {
                        float gate_value = tmp_gate[j][i];
                        if constexpr (type == GGML_TYPE_NVFP4) {
                            gate_value *= gate_scales;
                        }
                        gate_value += gate_biases[j];
                        switch (active_glu) {
                            case GGML_GLU_OP_SWIGLU:
                                result *= ggml_cuda_op_silu_single(gate_value);
                                break;
                            case GGML_GLU_OP_GEGLU:
                                result *= ggml_cuda_op_gelu_single(gate_value);
                                break;
                            case GGML_GLU_OP_SWIGLU_OAI:
                                result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                                break;
                            case GGML_GLU_OP_SWIGLU_CLAMP:
                                result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                                break;
                            default:
                                result = result * gate_value;
                                break;
                        }
                    }
                    if (fusion.tail_act) {   // halo-hybrid: KDA gate tail, same op order as the unfused chain
                        result *= x_mul_v;
                        result = fusion.tail_s0 * result + fusion.tail_b0;
                        if (fusion.tail_act == 1) {
                            result = 1.0f / (1.0f + expf(-result));
                        }
                        result = fusion.tail_s1 * result + fusion.tail_b1;
                    }
                }
                dst[j*stride_col_dst + i] = result;
            }
        }
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, active_glu, glu_limit, gate_bias, x_bias, x_scale, gate_scale, tmp_gate);
    }
    if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale, x_scales, gate_scales);
    }
}

// Dedicated MoE multi-token kernel.
// Grid: (ceil(nrows_x / c_rows_per_block), nchannels_dst)
// Block: (warp_size, ncols_dst) - each warp handles one token independently.
// No shared memory reduction needed since each warp works alone.
template <ggml_type type, int c_rows_per_block, bool has_fusion = false>
__launch_bounds__(get_mmvq_mmid_max_batch_for_device<type>()*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    // fuse gate, bias, scales, and glu_op into the up projection
    bool use_gate = false;
    const void  * vgate      = nullptr;
    const float * x_bias     = nullptr;
    const float * gate_bias  = nullptr;
    const float * x_scale    = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op   active_glu = GGML_GLU_OP_SWIGLU;
    float         glu_limit  = 0.0f;

    if constexpr (has_fusion) {
        use_gate   = fusion.gate != nullptr;
        vgate      = fusion.gate;
        x_bias     = (const float *) fusion.x_bias;
        gate_bias  = (const float *) fusion.gate_bias;
        active_glu = fusion.glu_op;
        glu_limit  = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            x_scale    = (const float *) fusion.x_scale;
            gate_scale = (const float *) fusion.gate_scale;
        }
    }

    const uint32_t token_idx   = threadIdx.y;
    const int      row0        = c_rows_per_block*blockIdx.x;
    const int      blocks_per_row_x = ncols_x / qk;
    constexpr int  blocks_per_iter  = vdr * warp_size / qi;

    const uint32_t channel_dst = blockIdx.y;

    if (token_idx >= ncols_dst) {
        return;
    }

    ggml_cuda_pdl_sync();
    uint32_t channel_x = ids[channel_dst + token_idx * ids_stride];
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);


    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;
    const int kbx_offset  = channel_x*stride_channel_x + row0*stride_row_x;

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};
    float tmp_gate[c_rows_per_block] = {0.0f};

    for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[i] += vec_dot_q_cuda(vgate, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                }
            }
        }
    }

    ggml_cuda_pdl_lc();

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = warp_reduce_sum<warp_size>(tmp[i]);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] = warp_reduce_sum<warp_size>(tmp_gate[i]);
            }
        }
    }

    // Write results
    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
        float result = tmp[threadIdx.x];
        if constexpr (has_fusion) {
            const uint32_t bias_idx = channel_x*stride_channel_dst + row0 + threadIdx.x;

            if constexpr (type == GGML_TYPE_NVFP4) {
                if (x_scale) {
                    result *= x_scale[channel_x];
                }
            }
            if (x_bias) {
                result += x_bias[bias_idx];
            }
            if (use_gate) {
                float gate_value = tmp_gate[threadIdx.x];
                if constexpr (type == GGML_TYPE_NVFP4) {
                    if (gate_scale) {
                        gate_value *= gate_scale[channel_x];
                    }
                }
                if (gate_bias) {
                    gate_value += gate_bias[bias_idx];
                }
                switch (active_glu) {
                    case GGML_GLU_OP_SWIGLU:
                        result *= ggml_cuda_op_silu_single(gate_value);
                        break;
                    case GGML_GLU_OP_GEGLU:
                        result *= ggml_cuda_op_gelu_single(gate_value);
                        break;
                    case GGML_GLU_OP_SWIGLU_OAI:
                        result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                        break;
                    case GGML_GLU_OP_SWIGLU_CLAMP:
                        result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                        break;
                    default:
                        result = result * gate_value;
                        break;
                }
            }
        }
        dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = result;
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, tmp_gate, vgate, x_bias, gate_bias, active_glu, glu_limit, x_scale, gate_scale);
    } else if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(x_scale, gate_scale);
    }
}

template<ggml_type type>
static std::pair<dim3, dim3> calc_launch_params(
        const int ncols_dst, const int nrows_x, const int nchannels_dst, const int nsamples_or_ntokens,
        const int warp_size, const mmvq_parameter_table_id table_id, const bool small_k = false, const bool halve_iters = false, const int lv = MMVQ_LV_NONE) {
    const int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters, lv);
    const int rpb = calc_rows_per_block(ncols_dst, table_id, small_k, nwarps, lv);
    const int64_t nblocks = (nrows_x + rpb - 1) / rpb;
    const dim3 block_nums(nblocks, nchannels_dst, nsamples_or_ntokens);
    const dim3 block_dims(warp_size, nwarps, 1);
    return {block_nums, block_dims};
}

template<ggml_type type, int c_ncols_dst, bool small_k = false, bool halve_iters = false, int lv = MMVQ_LV_NONE>
static void mul_mat_vec_q_switch_fusion(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint32_t nrows_dst, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const dim3 & block_nums, const dim3 & block_dims, const int nbytes_shared,
        const uint32_t ids_stride, cudaStream_t stream) {

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr ||
                            fusion.tail_act != 0 || fusion.aux_dst != nullptr;
    // fused gate/up + GLU and matmul + add up to MMVQ_MAX_BATCH_SIZE (8) columns
    // (the full verify batch of an MTP draft); see ggml_cuda_should_fuse_mul_mat_vec_q for why
    if constexpr (c_ncols_dst <= MMVQ_MAX_BATCH_SIZE) {
        if (has_fusion) {
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, small_k, halve_iters, lv>, launch_params,
                 vx, vy, ids, fusion, dst, ncols_x, nrows_dst, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            return;
        }
    }

    GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst<=MMVQ_MAX_BATCH_SIZE");

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
    ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, halve_iters, lv>, launch_params,
        vx, vy, ids, fusion, dst, ncols_x, nrows_dst, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
}

template <ggml_type type>
static void mul_mat_vec_q_moe_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, cudaStream_t stream) {

    constexpr int rows_per_block = 2; // 2 gives best perf based on tuning
    const int64_t nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    const dim3 block_nums(nblocks_rows, nchannels_dst);
    const dim3 block_dims(warp_size, ncols_dst);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;

    if (has_fusion) {
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, rows_per_block, true>, launch_params,
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride);
    } else {
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, rows_per_block, false>, launch_params,
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride);
    }
}

// halo-hybrid: grouped MoE GEMV (GGML_CUDA_MMVQ_GROUPED=1). mul_mat_vec_q_moe gives every (token, expert slot) pair its
// own warp, so an expert chosen by several tokens of a speculative verify batch is streamed from memory once per token:
// on gfx1151 the per-pair kernel runs at DRAM speed (234-257 GB/s at 4 tokens) on largely redundant bytes, and MMQ,
// which reads each distinct expert once, loses most of that back to its tile overhead at 3-4 tokens. Here one tiny
// kernel groups the pairs by expert and the GEMV runs one block per (row block, distinct expert), reading the expert's
// rows once and applying them to every token that routed to it.
#define MMVQ_GRP_MAX_PAIRS 256 // n_tokens * n_expert_used
#define MMVQ_GRP_MAX_COLS  MMVQ_MAX_BATCH_SIZE

// grp: [0] = number of distinct experts D, then D records of (2 + max_cols) ints: expert, count, count x (token << 16 | slot)
// in token-major pair order (the first token's experts first). A token never routes to one expert twice, so count <=
// n_tokens <= max_cols; malformed ids are clamped rather than written out of bounds.
static __global__ void mmvq_moe_group_ids(const int32_t * __restrict__ ids, int32_t * __restrict__ grp,
        const int n_tokens, const int n_slots, const int ids_stride, const int max_cols) {
    __shared__ int32_t e_sh[MMVQ_GRP_MAX_PAIRS];
    __shared__ int32_t lead_sh[MMVQ_GRP_MAX_PAIRS];

    const int p = threadIdx.x;
    const int P = n_tokens*n_slots;

    int e = -1;
    if (p < P) {
        e = ids[(p % n_slots) + (p / n_slots)*ids_stride];
    }
    e_sh[p] = e;
    __syncthreads();

    bool leader = p < P;
    for (int q = 0; q < p && leader; ++q) {
        leader = e_sh[q] != e;
    }
    lead_sh[p] = leader;
    __syncthreads();

    if (leader) {
        int d = 0;
        for (int q = 0; q < p; ++q) {
            d += lead_sh[q];
        }
        int32_t * rec = grp + 1 + d*(2 + max_cols);
        int cnt = 0;
        for (int q = p; q < P && cnt < max_cols; ++q) {
            if (e_sh[q] == e) {
                rec[2 + cnt++] = ((q / n_slots) << 16) | (q % n_slots);
            }
        }
        rec[0] = e;
        rec[1] = cnt;
    }
    if (p == 0) {
        int D = 0;
        for (int q = 0; q < P; ++q) {
            D += lead_sh[q];
        }
        grp[0] = D;
    }
}

// Grid: (ceil(nrows_x / c_rows_per_block), n_tokens*n_slots) - blockIdx.y = distinct expert d (blocks past D exit).
// Block: one warp; it reads c_rows_per_block rows of the expert once per K step and dots them with up to c_max_cols
// activations. Same epilogue (fused gate, biases, GLU) as mul_mat_vec_q_moe.
template <ggml_type type, int c_rows_per_block, int c_max_cols, bool has_fusion>
__launch_bounds__(ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe_grouped(
        const void * vx_ptr, const void * vy_ptr, const int32_t * grp_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT grp = grp_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    bool use_gate = false;
    const void  * vgate      = nullptr;
    const float * x_bias     = nullptr;
    const float * gate_bias  = nullptr;
    ggml_glu_op   active_glu = GGML_GLU_OP_SWIGLU;
    float         glu_limit  = 0.0f;

    if constexpr (has_fusion) {
        use_gate   = fusion.gate != nullptr;
        vgate      = fusion.gate;
        x_bias     = (const float *) fusion.x_bias;
        gate_bias  = (const float *) fusion.gate_bias;
        active_glu = fusion.glu_op;
        glu_limit  = fusion.glu_limit;
    }

    ggml_cuda_pdl_sync();

    const int d = blockIdx.y;
    if (d >= grp[0]) {
        return;
    }
    const int32_t * rec = grp + 1 + d*(2 + c_max_cols);
    const uint32_t channel_x = rec[0];
    const int      cnt       = rec[1];

    const int row0             = c_rows_per_block*blockIdx.x;
    const int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * warp_size / qi;

    const block_q8_1 * y[c_max_cols];
    uint32_t           dst_off[c_max_cols];
#pragma unroll
    for (int j = 0; j < c_max_cols; ++j) {
        const int      pk  = rec[2 + (j < cnt ? j : 0)];
        const uint32_t tok = pk >> 16;
        const uint32_t slt = pk & 0xFFFF;
        y[j]       = ((const block_q8_1 *) vy) + fastmodulo(slt, nchannels_y)*stride_channel_y + tok*stride_col_y;
        dst_off[j] = slt*stride_channel_dst + tok*stride_col_dst;
    }

    const int kbx_offset = channel_x*stride_channel_x + row0*stride_row_x;
    const int row_last   = (int) nrows_x - 1 - row0;   // rows past the expert read its last row; their stores are skipped

    float tmp[c_max_cols][c_rows_per_block]      = {{0.0f}};
    float tmp_gate[c_max_cols][c_rows_per_block] = {{0.0f}};

    const auto loop_vec_dot = [&](const int ncols) {
        for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk/QK8_1);
            const int kqs = vdr * (threadIdx.x % (qi/vdr));
#pragma unroll
            for (int j = 0; j < c_max_cols; ++j) {
                if (j < ncols) {
#pragma unroll
                    for (int i = 0; i < c_rows_per_block; ++i) {
                        const int off = kbx_offset + (i < row_last ? i : row_last)*stride_row_x + kbx;
                        tmp[j][i] += vec_dot_q_cuda(vx, &y[j][kby], off, kqs);
                        if constexpr (has_fusion) {
                            if (use_gate) {
                                tmp_gate[j][i] += vec_dot_q_cuda(vgate, &y[j][kby], off, kqs);
                            }
                        }
                    }
                }
            }
        }
    };

    // Read all columns' activation blocks first, then do the codebook
    // lookups, then advance the dot chains together. Keep each column's
    // sum order so the result stays bit-identical. One column per expert
    // keeps the simpler loop.
    const auto loop_iq4_xs_shared = [&]() {
        for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk/QK8_1);
            const int kqs = vdr * (threadIdx.x % (qi/vdr));

            int   q8[c_max_cols][8];
            float d8[c_max_cols];
#pragma unroll
            for (int j = 0; j < c_max_cols; ++j) {
                if (j < cnt) {
                    const block_q8_1 & y8 = y[j][kby + kqs/4];
#pragma unroll
                    for (int i8 = 0; i8 < 8; ++i8) {
                        q8[j][i8] = get_int_b4(y8.qs, i8);
                    }
                    d8[j] = __low2float(y8.ds);
                }
            }

            // both rows' lookups first: each is a dependent permute chain, and the dots below need all of them
            int2 v[c_rows_per_block][4];
            int2 vg[c_rows_per_block][4] = {};
            int   ls[c_rows_per_block]  = {};
            int   lsg[c_rows_per_block] = {};
            float dq[c_rows_per_block]  = {};
            float dqg[c_rows_per_block] = {};
#pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                const int off = kbx_offset + (i < row_last ? i : row_last)*stride_row_x + kbx;
                const block_iq4_xs * bq4 = (const block_iq4_xs *) vx + off;
#pragma unroll
                for (int j4 = 0; j4 < 4; ++j4) {
                    v[i][j4] = get_int_from_table_16(get_int_b4(bq4->qs, kqs + j4), kvalues_iq4nl);
                }
                ls[i] = ((bq4->scales_l[kqs/8] >> (kqs & 0x04)) & 0x0F) | (((bq4->scales_h >> (kqs/2)) & 0x03) << 4);
                dq[i] = __half2float(bq4->d);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        const block_iq4_xs * bq4g = (const block_iq4_xs *) vgate + off;
#pragma unroll
                        for (int j4 = 0; j4 < 4; ++j4) {
                            vg[i][j4] = get_int_from_table_16(get_int_b4(bq4g->qs, kqs + j4), kvalues_iq4nl);
                        }
                        lsg[i] = ((bq4g->scales_l[kqs/8] >> (kqs & 0x04)) & 0x0F) | (((bq4g->scales_h >> (kqs/2)) & 0x03) << 4);
                        dqg[i] = __half2float(bq4g->d);
                    }
                }
            }

            // the dp4a chains of the rows x columns are independent; advancing them together hides each dot's latency.
            // Per column the terms are added in the vec_dot's order (j4 ascending, x then y), so the sums are the same
            int sumi[c_rows_per_block][c_max_cols] = {};
            int sumg[c_rows_per_block][c_max_cols] = {};
#pragma unroll
            for (int j4 = 0; j4 < 4; ++j4) {
#pragma unroll
                for (int j = 0; j < c_max_cols; ++j) {
                    if (j < cnt) {
#pragma unroll
                        for (int i = 0; i < c_rows_per_block; ++i) {
                            sumi[i][j] = ggml_cuda_dp4a(v[i][j4].x, q8[j][j4 + 0], sumi[i][j]);
                            sumi[i][j] = ggml_cuda_dp4a(v[i][j4].y, q8[j][j4 + 4], sumi[i][j]);
                            if constexpr (has_fusion) {
                                if (use_gate) {
                                    sumg[i][j] = ggml_cuda_dp4a(vg[i][j4].x, q8[j][j4 + 0], sumg[i][j]);
                                    sumg[i][j] = ggml_cuda_dp4a(vg[i][j4].y, q8[j][j4 + 4], sumg[i][j]);
                                }
                            }
                        }
                    }
                }
            }

#pragma unroll
            for (int j = 0; j < c_max_cols; ++j) {
                if (j < cnt) {
#pragma unroll
                    for (int i = 0; i < c_rows_per_block; ++i) {
                        const float d = dq[i] * d8[j];
                        tmp[j][i]      += d * (sumi[i][j] * (ls[i] - 32));
                        if constexpr (has_fusion) {
                            if (use_gate) {
                                tmp_gate[j][i] += (dqg[i] * d8[j]) * (sumg[i][j] * (lsg[i] - 32));
                            }
                        }
                    }
                }
            }
        }
    };

    // q4_K / q5_K, an expert shared by several tokens: the same reorganization. The nibble unpacking and the scale/min
    // extraction of a weight block do not depend on the column, and the activation sums of the min term
    // (dot2 in vec_dot_q4_K_q8_1) depend on the column alone, so each is computed once. The dp4a results are
    // integers and the float terms keep the vec_dot's order (i ascending, scale times dot, d8 times that, then
    // dm.x * sum_d - dm.y * sum_m), so the sums are bit-identical.
    const auto loop_kq_shared = [&]() {
        constexpr bool is_q5 = type == GGML_TYPE_Q5_K;
        constexpr int  qr    = is_q5 ? QR5_K : QR4_K;
        using blk_kq_t = typename std::conditional<is_q5, block_q5_K, block_q4_K>::type;

        for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby        = kbx * (qk/QK8_1);
            const int kqs        = vdr * (threadIdx.x % (qi/vdr));
            const int bq8_offset = qr * ((kqs/2) / (QI8_1/2));
            const int q8i        = (kqs/2) % 4;

            int   u[c_max_cols][2*qr];
            int   usum[c_max_cols][qr];
            float d8[c_max_cols][qr];
#pragma unroll
            for (int j = 0; j < c_max_cols; ++j) {
                if (j < cnt) {
#pragma unroll
                    for (int i = 0; i < qr; ++i) {
                        const block_q8_1 & b8 = y[j][kby + bq8_offset + i];
                        const int * q8 = (const int *) b8.qs + q8i;
                        u[j][2*i + 0] = q8[0];
                        u[j][2*i + 1] = q8[4];
                        d8[j][i] = __low2float(b8.ds);
                        usum[j][i] = ggml_cuda_dp4a(0x01010101, u[j][2*i + 1], ggml_cuda_dp4a(0x01010101, u[j][2*i + 0], 0));
                    }
                }
            }

            const auto matrix = [&](const void * wmx, const int i_row, const int off) {
                const blk_kq_t * bq = (const blk_kq_t *) wmx + off;

                const int * ql = (const int *) (bq->qs + 16 * bq8_offset + 4 * q8i);
                int vl[2] = { ql[0], ql[4] };
                int vh[2] = {};
                if constexpr (is_q5) {
                    const int * qh = (const int *) (bq->qh + 4 * q8i);
                    vh[0] = qh[0] >> bq8_offset;
                    vh[1] = qh[4] >> bq8_offset;
                }

                const uint16_t * scales = (const uint16_t *) bq->scales;
                const int j  = bq8_offset/2;
                const int jm = j & 1;
                const uint32_t s0 = scales[jm + 0];
                const uint32_t s2 = scales[jm + 2];
                const uint32_t s4 = scales[jm + 4];
                const uint32_t hi = (uint32_t) -(int32_t) (j >= 2);
                uint16_t aux[2];
                aux[0] = (uint16_t) (((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
                aux[1] = (uint16_t) (((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
                const uint8_t * sc = (const uint8_t *) aux;
                const uint8_t * m  = sc + 2;
                const float2 dmf = __half22float2(bq->dm);

#pragma unroll
                for (int j2 = 0; j2 < c_max_cols; ++j2) {
                    if (j2 < cnt) {
                        float sumf_d = 0.0f;
                        float sumf_m = 0.0f;
#pragma unroll
                        for (int i = 0; i < qr; ++i) {
                            const int vl0i = (vl[0] >> (4*i)) & 0x0F0F0F0F;
                            const int vl1i = (vl[1] >> (4*i)) & 0x0F0F0F0F;
                            int v0i = vl0i;
                            int v1i = vl1i;
                            if constexpr (is_q5) {
                                v0i = vl0i | (((vh[0] >> i) << 4) & 0x10101010);
                                v1i = vl1i | (((vh[1] >> i) << 4) & 0x10101010);
                            }
                            const int dot1 = ggml_cuda_dp4a(v0i, u[j2][2*i + 0], ggml_cuda_dp4a(v1i, u[j2][2*i + 1], 0));
                            sumf_d += d8[j2][i] * ((float) sc[i] * (float) dot1);
                            sumf_m += d8[j2][i] * ((float) m[i]  * (float) usum[j2][i]);
                        }
                        tmp[j2][i_row] += dmf.x * sumf_d - dmf.y * sumf_m;
                    }
                }
            };

#pragma unroll
            for (int i = 0; i < c_rows_per_block; ++i) {
                const int off = kbx_offset + (i < row_last ? i : row_last)*stride_row_x + kbx;
                matrix(vx, i, off);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        float t[c_max_cols];
#pragma unroll
                        for (int j = 0; j < c_max_cols; ++j) { t[j] = tmp[j][i]; tmp[j][i] = tmp_gate[j][i]; tmp_gate[j][i] = t[j]; }
                        matrix(vgate, i, off);
#pragma unroll
                        for (int j = 0; j < c_max_cols; ++j) { t[j] = tmp[j][i]; tmp[j][i] = tmp_gate[j][i]; tmp_gate[j][i] = t[j]; }
                    }
                }
            }
        }
    };

    if constexpr (type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K) {
        if (cnt > 1) {
            if constexpr (type == GGML_TYPE_IQ4_XS) {
                loop_iq4_xs_shared();
            } else {
                loop_kq_shared();
            }
        } else {
            loop_vec_dot(1);
        }
    } else {
        loop_vec_dot(cnt);
    }

    ggml_cuda_pdl_lc();

#pragma unroll
    for (int j = 0; j < c_max_cols; ++j) {
        if (j >= cnt) {
            continue;
        }
#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[j][i] = warp_reduce_sum<warp_size>(tmp[j][i]);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[j][i] = warp_reduce_sum<warp_size>(tmp_gate[j][i]);
                }
            }
        }

        if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
            float result = tmp[j][threadIdx.x];
            if constexpr (has_fusion) {
                const uint32_t bias_idx = channel_x*stride_channel_dst + row0 + threadIdx.x;
                if (x_bias) {
                    result += x_bias[bias_idx];
                }
                if (use_gate) {
                    float gate_value = tmp_gate[j][threadIdx.x];
                    if (gate_bias) {
                        gate_value += gate_bias[bias_idx];
                    }
                    switch (active_glu) {
                        case GGML_GLU_OP_SWIGLU:
                            result *= ggml_cuda_op_silu_single(gate_value);
                            break;
                        case GGML_GLU_OP_GEGLU:
                            result *= ggml_cuda_op_gelu_single(gate_value);
                            break;
                        case GGML_GLU_OP_SWIGLU_OAI:
                            result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                            break;
                        case GGML_GLU_OP_SWIGLU_CLAMP:
                            result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                            break;
                        default:
                            result = result * gate_value;
                            break;
                    }
                }
            }
            dst[dst_off[j] + row0 + threadIdx.x] = result;
        }
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, tmp_gate, vgate, x_bias, gate_bias, active_glu, glu_limit);
    }
}

template <ggml_type type, int c_max_cols>
static void mul_mat_vec_q_moe_grouped_launch_cols(
        const void * vx, const void * vy, const int32_t * grp, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const int n_pairs, const int warp_size, cudaStream_t stream) {
    // q5_0: four rows a wave (2026-11-07, gfx1151; its 22-byte blocks take 16-bit loads, more rows keep more in flight):
    // Swift Q8T hybrid in situ at 4 tokens (27 distinct experts) 162 -> 149 us, at 5/6/8 tokens (bench) 286/338/455 ->
    // 254/303/410. q4_K loses at 4 rows (232 -> 247 us), q5_0 at 8 (149 -> 152). q8_0 at 4 rows was 1% faster in a launch but
    // made copy throughput bimodal across server launches (118 / 107-111 t/s vs a steady 117.5 at 2 rows), so it keeps 2.
    constexpr int rows_per_block = type == GGML_TYPE_Q5_0 ? 4 : 2;
    const int64_t nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    const dim3 block_nums(nblocks_rows, n_pairs);
    const dim3 block_dims(warp_size, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;
    if (has_fusion) {
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe_grouped<type, rows_per_block, c_max_cols, true>, launch_params,
            vx, vy, grp, fusion, dst, ncols_x, nchannels_y, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst);
    } else {
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe_grouped<type, rows_per_block, c_max_cols, false>, launch_params,
            vx, vy, grp, fusion, dst, ncols_x, nchannels_y, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst);
    }
}

bool ggml_cuda_mmvq_moe_grouped_enabled(ggml_type type) {
    // default on (2026-09-27): reads each distinct expert once per verify batch; Qwen3.8 base and Swift Q8T hybrid
    // decode -1.1 to -1.2 ms/step, KLD 0.042 at ub 3 (perturbation floor ~0.032), acceptance unchanged over 5 seeds.
    // GGML_CUDA_MMVQ_GROUPED=0 restores the per-pair kernel.
    static const bool enabled = ggml_env_flag("GGML_CUDA_MMVQ_GROUPED", true);
    if (!enabled) {
        return false;
    }
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}

// grouping (n_tokens*n_slots <= MMVQ_GRP_MAX_PAIRS) + grouped GEMV; the caller checked ggml_cuda_mmvq_moe_grouped_enabled.
// With the env set, get_mmvq_mmid_max_batch admits up to MMVQ_MAX_BATCH_SIZE tokens for these types, which the per-pair
// kernel's launch bounds do not cover: n_used <= MMVQ_GRP_MAX_PAIRS / MMVQ_MAX_BATCH_SIZE (32) keeps every such call here.
static void ggml_cuda_mul_mat_vec_q_moe_grouped(ggml_backend_cuda_context & ctx,
        const void * vx, const ggml_type type, const void * vy, const int32_t * ids, const ggml_tensor * ids_t,
        const ggml_cuda_mm_fusion_args_device fusion,
        float * dst, const int ncols_x, const int nrows_x, const int n_tokens, const int n_slots, const int ids_stride,
        const int nchannels_y, const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst, cudaStream_t stream) {
    const int n_pairs  = n_tokens*n_slots;
    // a 6-column instance for 5..6 tokens (q5_0 -5..7% against the 8-column one; the others unchanged)
    const int max_cols = n_tokens <= 4 ? 4 : n_tokens <= 6 ? 6 : MMVQ_GRP_MAX_COLS;
    GGML_ASSERT(n_pairs <= MMVQ_GRP_MAX_PAIRS && n_tokens <= MMVQ_GRP_MAX_COLS);

    // the persistent table (stream-ordered reuse across launches); the pool only if it could not be allocated
    ggml_cuda_pool_alloc<int32_t> grp_pool(ctx.pool());
    int32_t * grp = ctx.mmvq_grp ? ctx.mmvq_grp : grp_pool.alloc(1 + (size_t) n_pairs*(2 + max_cols));
    // the same ids tensor as the previous grouped GEMV (a layer's down after its gate_up): its groups are already in
    // the persistent table, written earlier on this stream and not overwritten since
    const int64_t key = ((int64_t) n_tokens << 40) | ((int64_t) n_slots << 24) | ((int64_t) max_cols << 16) | ids_stride;
    // (forked streams: another stream's grouped GEMV may have rewritten the shared table in between, so no reuse)
    const bool forked = !ctx.stream_context().concurrent_events.empty();
    if (!ctx.mmvq_grp || forked || ids_t != ctx.mmvq_grp_ids || key != ctx.mmvq_grp_key) {
        mmvq_moe_group_ids<<<1, MMVQ_GRP_MAX_PAIRS, 0, stream>>>(ids, grp, n_tokens, n_slots, ids_stride, max_cols);
        CUDA_CHECK(cudaGetLastError());
        ctx.mmvq_grp_ids = ctx.mmvq_grp && !forked ? ids_t : nullptr;
        ctx.mmvq_grp_key = key;
    }
    const int device    = ggml_cuda_get_device();
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const uint3 nchannels_y_fd = init_fastdiv_values(nchannels_y);

#define MMVQ_GRP_CASE(T) \
    case T: \
        if (max_cols == 4) { \
            mul_mat_vec_q_moe_grouped_launch_cols<T, 4>(vx, vy, grp, fusion, dst, ncols_x, nchannels_y_fd, nrows_x, \
                stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, \
                n_pairs, warp_size, stream); \
        } else if (max_cols == 6) { \
            mul_mat_vec_q_moe_grouped_launch_cols<T, 6>(vx, vy, grp, fusion, dst, ncols_x, nchannels_y_fd, nrows_x, \
                stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, \
                n_pairs, warp_size, stream); \
        } else { \
            mul_mat_vec_q_moe_grouped_launch_cols<T, MMVQ_GRP_MAX_COLS>(vx, vy, grp, fusion, dst, ncols_x, nchannels_y_fd, nrows_x, \
                stride_row_x, stride_col_y, stride_col_dst, stride_channel_x, stride_channel_y, stride_channel_dst, \
                n_pairs, warp_size, stream); \
        } \
        break;

    switch (type) {
        MMVQ_GRP_CASE(GGML_TYPE_Q4_0)
        MMVQ_GRP_CASE(GGML_TYPE_Q5_0)
        MMVQ_GRP_CASE(GGML_TYPE_Q5_1)
        MMVQ_GRP_CASE(GGML_TYPE_Q8_0)
        MMVQ_GRP_CASE(GGML_TYPE_Q4_K)
        MMVQ_GRP_CASE(GGML_TYPE_Q5_K)
        MMVQ_GRP_CASE(GGML_TYPE_Q6_K)
        MMVQ_GRP_CASE(GGML_TYPE_IQ4_XS)
        default:
            GGML_ABORT("grouped MoE GEMV: unsupported type %s", ggml_type_name(type));
    }
#undef MMVQ_GRP_CASE
}

template <ggml_type type>
static void mul_mat_vec_q_switch_ncols_dst(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {

    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);
    GGML_ASSERT(ncols_dst <= MMVQ_MAX_BATCH_SIZE);

    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0)              : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

    const bool has_ids = ids != nullptr;

    // How the K loop divides up at the baseline block width, both decisions below use these.
    constexpr int qk                    = ggml_cuda_type_traits<type>::qk;
    constexpr int qi                    = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr                   = get_vdr_mmvq(type);
    const int     blocks_per_row_x      = ncols_x / qk;
    const int     blocks_per_iter_1warp = vdr * warp_size / qi;

    const auto should_use_small_k = [&](int c_ncols_dst) {
        // When K is small, increase rows_per_block to match nwarps so each warp has more work to do
        // Trigger when the full thread block covers all K blocks in a single loop iteration and few threads remain idle.
        const int  nwarps = calc_nwarps(type, c_ncols_dst, table_id);
        bool       use    = nwarps > 1 && blocks_per_row_x < nwarps * blocks_per_iter_1warp;

        constexpr std::array<ggml_type, 2> iq_slow_turing = {
            GGML_TYPE_IQ3_XXS,
            GGML_TYPE_IQ3_S,
        };
        constexpr std::array<ggml_type, 8> iq_slow_other = {
            GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
            GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,   GGML_TYPE_IQ4_XS,
        };
        constexpr std::array<ggml_type, 3> slow_pascal = {
            GGML_TYPE_IQ3_S,
            GGML_TYPE_Q2_K,
            GGML_TYPE_Q3_K,
        };

        const bool is_nvidia_turing_plus  = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING;
        const bool is_nvidia_pascal_older = GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA;

        if (is_nvidia_turing_plus) {
            if (ncols_dst == 1 &&
                    std::find(iq_slow_turing.begin(), iq_slow_turing.end(), type) != iq_slow_turing.end()) {
                use = false;
            }
        } else if ((ncols_dst == 1 && std::find(iq_slow_other.begin(), iq_slow_other.end(), type) != iq_slow_other.end()) ||
                (is_nvidia_pascal_older && std::find(slow_pascal.begin(), slow_pascal.end(), type) != slow_pascal.end()) ||
                (GGML_CUDA_CC_IS_RDNA(cc) && !(GGML_CUDA_CC_IS_RDNA4(cc) && ggml_cuda_mmvq_rdna4_small_k()))) {
            use = false;
        }

        return use;
    };

    // Whether doubling nwarps pays off on the ncols_dst == 1 path, where K sets the K loop trip count.
    const auto should_halve_iters = [&] {
        if (table_id == MMVQ_PARAMETERS_RDNA2) {
            if (has_ids || type != GGML_TYPE_Q8_0) {
                return false;
            }
            const int wide = calc_nwarps(type, 1, table_id, false, true);
            if (wide <= 1 || wide == calc_nwarps(type, 1, table_id)) {
                return false;
            }
            return blocks_per_row_x >= 16 * blocks_per_iter_1warp;  // K >= 8192 on gfx1151
        }
        if (table_id != MMVQ_PARAMETERS_GB10) {
            return false;
        }

        // Expert rows are gathered per token, so a wider block adds reduction work without reuse.
        if (has_ids) {
            return false;
        }

        const int blocks_per_iter = calc_nwarps(type, 1, table_id) * blocks_per_iter_1warp;
        const int iters           = (blocks_per_row_x + blocks_per_iter - 1) /  blocks_per_iter;
        const int iters_wide      = (blocks_per_row_x + blocks_per_iter * 2 - 1) / (blocks_per_iter * 2);

        // An odd trip count leaves half the wider block idle for its last iteration, that tail is
        // only affordable once the loop is long enough to dilute it to an eighth of the work (observation).
        const int idle = iters_wide * 2 - iters;

        return idle * 8 <= iters_wide * 2;
    };

    if (has_ids && ncols_dst > 1) {
        // Multi-token MUL_MAT_ID path - dedicated MoE kernel
        mul_mat_vec_q_moe_launch<type>(
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, warp_size, nchannels_dst, stream);
        return;
    }

    switch (ncols_dst) {
        case 1: {
            // static, else MSVC lambda capture breaks the constexpr uses below
            static constexpr int c_ncols_dst = 1;

            // Tag types keep the flags compile-time, so __launch_bounds__ matches what is launched.
            const auto launch = [&](auto small_k_tag, auto halve_iters_tag) {
                constexpr bool c_small_k = decltype(small_k_tag)::value;
                // Types the table does not promote would compile a second, identical kernel.
                constexpr bool c_promoted =
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, false, true) !=
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, false, false);

                constexpr bool c_halve_iters = decltype(halve_iters_tag)::value && c_promoted;

                const std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst,
                                                                              nsamples_dst, warp_size, table_id, c_small_k, c_halve_iters);
                mul_mat_vec_q_switch_fusion<type, c_ncols_dst, c_small_k, c_halve_iters>(
                    vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, ids_stride,
                    stream);
            };

            if (should_use_small_k(c_ncols_dst)) {
                launch(std::true_type{},  std::false_type{});
            } else if (should_halve_iters()) {
                launch(std::false_type{}, std::true_type{});
            } else {
                launch(std::false_type{}, std::false_type{});
            }
        } break;
        case 2:
        case 3:
        case 4:
        case 5:
        case 6:
        case 7:
        case 8: {
            // halo-hybrid: RDNA4 (2..8) and RDNA3 (2..4) get more than upstream's one wave per row here; every other
            // table, and RDNA3 at 5..8 (its table promotes nothing there), keeps upstream's launch. Tag types keep the
            // flags compile-time.
            const bool wide_table = (table_id == MMVQ_PARAMETERS_RDNA4 || table_id == MMVQ_PARAMETERS_RDNA3_0) &&
                ggml_cuda_mmvq_wide();
            const auto launch_n = [&](auto ncols_tag) {
                static constexpr int c_ncols_dst = decltype(ncols_tag)::value;
                const auto launch = [&](auto small_k_tag, auto wide_tag, auto lv_tag) {
                    // Types neither table promotes would compile a second, identical kernel.
                    constexpr bool c_promoted = calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_RDNA4, false, true) > 1 ||
                                                calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_RDNA3_0, false, true) > 1;
                    constexpr bool c_small_k  = decltype(small_k_tag)::value && c_promoted;   // = tall on RDNA4 / RDNA3
                    constexpr bool c_wide     = decltype(wide_tag)::value && c_promoted;
                    constexpr int  c_lv       = c_promoted ? decltype(lv_tag)::value : MMVQ_LV_NONE;
                    const std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst,
                                                                                  nsamples_dst, warp_size, table_id, c_small_k, c_wide, c_lv);
                    mul_mat_vec_q_switch_fusion<type, c_ncols_dst, c_small_k, c_wide, c_lv>(
                        vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                        channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                        stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, ids_stride,
                        stream);
                };
                const auto launch_up   = [&] { launch(std::false_type{}, std::false_type{}, std::integral_constant<int, MMVQ_LV_NONE>{}); };
                const auto launch_wide = [&] { launch(std::false_type{}, std::true_type{},  std::integral_constant<int, MMVQ_LV_NONE>{}); };
                const auto launch_tall = [&] { launch(std::true_type{},  std::false_type{}, std::integral_constant<int, MMVQ_LV_NONE>{}); };
                if (wide_table && calc_nwarps(type, c_ncols_dst, table_id, false, true) > 1) {
                    // HIP reports RDNA WGPs as multiProcessorCount (32 on gfx1201, 30 on gfx1101, 20 on gfx1151):
                    // 4 SIMD32 x 16 wave slots each.
                    const int64_t slots    = (int64_t) ggml_cuda_info().devices[device].nsm * 64;
                    const int64_t launches = (int64_t) nchannels_dst * nsamples_dst;
                    // gfx1201 (and gfx1101) have a dispatch cliff when a launch's wave count lands within a few of
                    // the part's wave slots: 2048x4096 at one wave per row took 19.5 us on the R9700 where 2032 rows
                    // took 9.8, and 256 rows x 8 warps took 19.7 where 252 took 3.7. A shape that would land there
                    // takes another launch.
                    const auto on_cliff = [&](int64_t waves) { return waves >= slots - 12 && waves <= slots + 3; };
                    static const bool no_tall = ggml_env_flag("GGML_CUDA_MMVQ_NO_TALL", false);
                    static const bool dbg     = ggml_env_flag("GGML_CUDA_MMVQ_DEBUG", false);
                    const bool can_tall = !no_tall && calc_nwarps(type, c_ncols_dst, table_id, true, false) > 1;
                    if (table_id == MMVQ_PARAMETERS_RDNA3_0) {
                        // RDNA3 planner. Measured on the RX 7800 XT (1920 slots) with the weights streamed from DRAM
                        // (test-backend-ops TBO_MMV_ROT, 256 MB of distinct weights per shape; the MALL-warm numbers of
                        // the plain shape bench mislead here, the 64 MB Infinity Cache holds every trunk GEMV):
                        //  - one wave per row already fills the card at >= slots waves: every launch is within 3%
                        //    of DRAM speed (10240 / 12288 rows x K=2560 run at 455-480 GB/s under all of them), except
                        //    that one wave per TWO rows wins 1.04-1.24x while the launch is at most two rounds of the
                        //    slots (1920-2560 rows x K 640..6144) or the K loop is two trips or shorter (10240 rows x
                        //    K=320), and loses 4-5% beyond (4096-12288 rows x K >= 2048);
                        //  - below the slots the card idles, and splitting K across a block adds waves: 2 warps at
                        //    512-640 rows (1.11-1.19x, the 8-warp block loses there), 4 warps at 256-320 rows
                        //    (1.51 / 1.69x vs 8 warps 1.35 / 1.60), 8 warps at 64-128 rows (1.77-2.62x), 32 warps at
                        //    24-32 rows (4.7x). The smallest split that brings the launch to half the slots is the one
                        //    that wins, as long as every warp still gets two trips of the K loop (64 x 8192: 32 warps
                        //    would be one trip, 8 warps 2.62x vs 2.27x).
                        const int64_t waves = (int64_t) nrows_x * launches;
                        const auto trips = [&](int nwarps) {
                            return (blocks_per_row_x + nwarps * blocks_per_iter_1warp - 1) / (nwarps * blocks_per_iter_1warp);
                        };
                        int nwarps = 1, rpb = 1;
                        if (waves >= slots) {
                            if (nrows_x % 2 == 0 && (waves <= 2 * slots || trips(1) <= 2)) {
                                rpb = 2;
                            }
                        } else {
                            for (int w : {1, 2, 4, 8, 32}) {
                                if ((w == 32 && !can_tall) || trips(w) < 2) {
                                    break;
                                }
                                nwarps = w;
                                if (waves * w * 2 >= slots) {
                                    break;
                                }
                            }
                        }
                        if (on_cliff(waves / rpb * nwarps)) {
                            if (rpb == 2) {
                                rpb = 1;
                            } else if (nwarps > 1) {
                                nwarps = nwarps == 32 ? 8 : nwarps / 2;
                            } else if (nrows_x % 2 == 0) {
                                rpb = 2;
                            }
                        }
                        if (dbg) {
                            GGML_LOG_INFO("mmvq rdna3: rows=%d K=%d n=%d ch*s=%lld slots=%lld trips=%lld -> %d warps x %d rows\n",
                                nrows_x, ncols_x, c_ncols_dst, (long long) launches, (long long) slots, (long long) trips(1), nwarps, rpb);
                        }
                        switch (nwarps) {
                            case 32: launch_tall(); break;
                            case 8:  launch_wide(); break;
                            case 4:  launch(std::false_type{}, std::false_type{}, std::integral_constant<int, MMVQ_LV_4W>{}); break;
                            case 2:  launch(std::false_type{}, std::false_type{}, std::integral_constant<int, MMVQ_LV_2W>{}); break;
                            default:
                                if (rpb == 2) {
                                    launch(std::false_type{}, std::false_type{}, std::integral_constant<int, MMVQ_LV_RPB2>{});
                                } else {
                                    launch_up();
                                }
                        }
                        return;
                    }
                    // RDNA4: wide (8 warps, 1 row/block) when the 8-way K split still gives every warp a full trip and
                    // the matrix is under 2^25 weights; otherwise upstream (1 wave, 1 row). In situ on the R9700
                    // (v3s decode, n=3, op timer): 24x16384 30.8 -> 14.8 us, 2048x4096 39.1 -> 28.6,
                    // 4096x2048 38.7 -> 27.8; >= 2^25 weights unchanged (enough waves, reduction costs 3-5%);
                    // K=256/512 shapes LOST 1.3-2.1x under wide (idle warps + reduction) and K=128 gained nothing
                    // from a rows-per-block variant, so short K keeps the upstream launch.
                    // 5..8 columns (2026-11-07, DRAM-streamed q8_0 at n=8): wide pays only with ~3 K trips a warp left -
                    // 320x10240 20.7 -> 12.3 us, 2560x6144 47.5 -> 44.2 - and loses at K=2560 (1280..12288 rows 1.15-1.24x
                    // slower: the 8-column LDS reduction outweighs 1-2 trips)
                    const bool long_k = blocks_per_row_x >= (c_ncols_dst > 4 ? 24 : 8) * blocks_per_iter_1warp;
                    // halo-hybrid experiment: GGML_CUDA_MMVQ_BIG_WIDE=1 keeps the wide launch for >= 2^25 weights too
                    // (in situ the 8192-row K=4096 KDA q projection ran at ~170 GB/s under the one-wave-per-row launch)
                    static const bool big_wide = ggml_env_flag("GGML_CUDA_MMVQ_BIG_WIDE", false);
                    const bool big    = !big_wide && (int64_t) nrows_x * ncols_x >= (1 << 25);
                    const int64_t w_wide = (int64_t) nrows_x * 8 * launches;
                    const int64_t w_up   = (int64_t) nrows_x * launches;
                    bool wide = long_k && !big;
                    if (wide ? on_cliff(w_wide) : on_cliff(w_up)) {
                        wide = !wide;
                    }
                    // tall: <= 64 rows over K >= 8192 (q8_0), 32 warps split the K loop 4x deeper than wide
                    const bool tall = can_tall && wide && nrows_x <= 64 && blocks_per_row_x >= 32 * blocks_per_iter_1warp &&
                        !on_cliff((int64_t) nrows_x * 32 * launches);
                    if (dbg) {
                        GGML_LOG_INFO("mmvq rdna4: rows=%d K=%d n=%d ch*s=%lld slots=%lld long_k=%d big=%d -> %s\n",
                            nrows_x, ncols_x, c_ncols_dst,
                            (long long) launches, (long long) slots, long_k, big, tall ? "tall" : wide ? "wide" : "upstream");
                    }
                    // 5..8 columns over a short K (<= 3 trips of one wave): one wave per 2 rows, which reads the activation
                    // columns once for both (DRAM-streamed q8_0 at n=8: 10240x320 17.9 -> 15.7 us, 2560x640 9.9 -> 8.9,
                    // n=5/6 -9%; 4 rows a wave loses)
                    const bool rpb2 = c_ncols_dst > 4 && !wide && !tall && blocks_per_row_x <= 3 * blocks_per_iter_1warp &&
                        nrows_x % 2 == 0 && !on_cliff(w_up / 2);
                    if (tall) {
                        launch_tall();
                    } else if (wide) {
                        launch_wide();
                    } else if (rpb2) {
                        launch(std::false_type{}, std::false_type{}, std::integral_constant<int, MMVQ_LV_RPB2>{});
                    } else {
                        launch_up();
                    }
                } else {
                    launch_up();
                }
            };
            switch (ncols_dst) {
                case 2: launch_n(std::integral_constant<int, 2>{}); break;
                case 3: launch_n(std::integral_constant<int, 3>{}); break;
                case 4: launch_n(std::integral_constant<int, 4>{}); break;
                case 5: launch_n(std::integral_constant<int, 5>{}); break;
                case 6: launch_n(std::integral_constant<int, 6>{}); break;
                case 7: launch_n(std::integral_constant<int, 7>{}); break;
                default: launch_n(std::integral_constant<int, 8>{}); break;
            }
        } break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}
static void mul_mat_vec_q_switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {
    switch (type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q1_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q8_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_MXFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_NVFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_NVFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q3_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q6_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_M:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_M>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_NL>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

// halo-hybrid: ONE launch for several GEMVs that read the same activation (q/k/v, qkv+gate, the shared expert's
// gate/up, the per-layer-embedding key/value pair, the hyper-connection down-projection with its inject). The caller
// has already quantized the activation once; this also removes the per-matrix dispatch and lets the combined row
// space fill the GPU in a single ramp.
//
// Blocks are 8 waves. A quantized member gets 8 rows per block, one wave per row (measured on gfx1151: 1..16 rows
// per workgroup all stream at the same 225 GB/s, so this costs nothing). An f32 member gets ONE row per block with
// all 8 waves splitting K and an LDS reduction, which is what mul_mat_vec_f gives it; one wave per f32 row was a
// 7.6 ms/token regression on the 4-row hyper-connection inject. The block's member is found by a short
// block-uniform scan over the per-member block prefix sums.
#define MMVQ_GROUP_MAX 8
#define MMVQ_GROUP_WAVES 8

struct mmvq_group_args {
    const void * vx[MMVQ_GROUP_MAX];
    float *      dst[MMVQ_GROUP_MAX];
    int32_t      stride_row[MMVQ_GROUP_MAX];       // weight row stride, in blocks (f32 members: in floats)
    int32_t      stride_col_dst[MMVQ_GROUP_MAX];   // dst column stride, in floats
    int32_t      nrows[MMVQ_GROUP_MAX];
    int32_t      block_end[MMVQ_GROUP_MAX];        // exclusive prefix sums of the block counts
    int32_t      n;
    uint32_t     f32_mask;                         // members whose weights are f32: dot the f32 activation instead
    uint32_t     glu_mask;                         // members that are a (gate, up) pair: vx is the gate, vx2 the up
    const void * vx2[MMVQ_GROUP_MAX];
    int32_t      glu_op;                           // ggml_glu_op of the pairs (all pairs in a group share it)
    const float * vy_f32;                          // the unquantized activation, for those members
    int32_t      stride_col_y_f32;
};

template <ggml_type type, int ncols_dst>
__global__ void __launch_bounds__(MMVQ_GROUP_WAVES * ggml_cuda_get_physical_warp_size(), 1)
mul_mat_vec_q_group(const mmvq_group_args a, const void * __restrict__ vy,
                    const uint32_t ncols_x, const uint32_t stride_col_y) {
    constexpr int qk        = ggml_cuda_type_traits<type>::qk;
    constexpr int qi        = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr       = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);
    constexpr int blocks_per_iter = vdr * warp_size / qi;
    constexpr int nwarps = MMVQ_GROUP_WAVES;
    constexpr int block_threads = nwarps * warp_size;

    __shared__ float s_part[nwarps][ncols_dst];

    const int blk = blockIdx.x;
    int e = 0;
#pragma unroll
    for (int k = 1; k < MMVQ_GROUP_MAX; ++k) {
        if (k < a.n && blk >= a.block_end[k - 1]) {
            e = k;
        }
    }
    const int lblk = blk - (e == 0 ? 0 : a.block_end[e - 1]);   // block index within the member
    const int tid  = threadIdx.x;
    const int lane = tid % warp_size, wave = tid / warp_size;

    if (a.f32_mask & (1u << e)) {   // block-uniform: an f32 member, one row per block, the 8 waves split K
        const int row = lblk;
        float acc[ncols_dst];
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            acc[j] = 0.0f;
        }
        const float * w = (const float *) a.vx[e] + (int64_t) row * a.stride_row[e];
        const bool vec4 = (ncols_x % 4 == 0) && (((uintptr_t) w | (uintptr_t) a.vy_f32) % 16 == 0) && (a.stride_col_y_f32 % 4 == 0);
        if (vec4) {
            const int n4 = (int) ncols_x / 4;
            for (int c4 = tid; c4 < n4; c4 += block_threads) {
                const float4 wv = ((const float4 *) w)[c4];
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const float4 yv = ((const float4 *) (a.vy_f32 + j*a.stride_col_y_f32))[c4];
                    acc[j] += wv.x*yv.x + wv.y*yv.y + wv.z*yv.z + wv.w*yv.w;
                }
            }
        } else {
            for (int col = tid; col < (int) ncols_x; col += block_threads) {
                const float wv = w[col];
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    acc[j] += wv * a.vy_f32[j*a.stride_col_y_f32 + col];
                }
            }
        }
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            acc[j] = warp_reduce_sum<warp_size>(acc[j]);
            if (lane == 0) {
                s_part[wave][j] = acc[j];
            }
        }
        __syncthreads();
        if (tid == 0) {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                float v = 0.0f;
#pragma unroll
                for (int k = 0; k < nwarps; ++k) {
                    v += s_part[k][j];
                }
                a.dst[e][j*a.stride_col_dst[e] + row] = v;
            }
        }
        return;
    }

    // a quantized member: 8 rows per block, this wave owns one of them
    const int row = lblk * nwarps + wave;
    if (row >= a.nrows[e]) {
        return;
    }
    const int blocks_per_row_x = ncols_x / qk;
    const block_q8_1 * y = (const block_q8_1 *) vy;
    float tmp[ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        tmp[j] = 0.0f;
    }
    const int kqs = vdr * (lane % (qi/vdr));
    if (a.glu_mask & (1u << e)) {   // a (gate, up) pair: both rows in this wave, the GLU applied on the way out
        float tmp2[ncols_dst];
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            tmp2[j] = 0.0f;
        }
        for (int kbx = lane / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
            const int kby = kbx * (qk/QK8_1);
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                tmp[j]  += vec_dot_q_cuda(a.vx[e],  &y[j*stride_col_y + kby], row*a.stride_row[e] + kbx, kqs);
                tmp2[j] += vec_dot_q_cuda(a.vx2[e], &y[j*stride_col_y + kby], row*a.stride_row[e] + kbx, kqs);
            }
        }
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            tmp[j]  = warp_reduce_sum<warp_size>(tmp[j]);
            tmp2[j] = warp_reduce_sum<warp_size>(tmp2[j]);
            if (lane == 0) {
                const float g = a.glu_op == GGML_GLU_OP_GEGLU ? ggml_cuda_op_gelu_single(tmp[j]) : ggml_cuda_op_silu_single(tmp[j]);
                a.dst[e][j*a.stride_col_dst[e] + row] = g * tmp2[j];
            }
        }
        return;
    }
    for (int kbx = lane / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            tmp[j] += vec_dot_q_cuda(a.vx[e], &y[j*stride_col_y + kby], row*a.stride_row[e] + kbx, kqs);
        }
    }
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        tmp[j] = warp_reduce_sum<warp_size>(tmp[j]);
        if (lane == 0) {
            a.dst[e][j*a.stride_col_dst[e] + row] = tmp[j];
        }
    }
}

template <ggml_type type>
static void mul_mat_vec_q_group_ncols(const mmvq_group_args & a, const void * vy, int64_t ncols_x,
                                      int64_t stride_col_y, int64_t ncols_dst, int blocks, int warp_size, cudaStream_t stream) {
    const dim3 block_nums(blocks, 1, 1);
    const dim3 block_dims(MMVQ_GROUP_WAVES * warp_size, 1, 1);
    switch (ncols_dst) {
        case 1: mul_mat_vec_q_group<type, 1><<<block_nums, block_dims, 0, stream>>>(a, vy, ncols_x, stride_col_y); break;
        case 2: mul_mat_vec_q_group<type, 2><<<block_nums, block_dims, 0, stream>>>(a, vy, ncols_x, stride_col_y); break;
        case 3: mul_mat_vec_q_group<type, 3><<<block_nums, block_dims, 0, stream>>>(a, vy, ncols_x, stride_col_y); break;
        case 4: mul_mat_vec_q_group<type, 4><<<block_nums, block_dims, 0, stream>>>(a, vy, ncols_x, stride_col_y); break;
        case 5: mul_mat_vec_q_group<type, 5><<<block_nums, block_dims, 0, stream>>>(a, vy, ncols_x, stride_col_y); break;
        case 6: mul_mat_vec_q_group<type, 6><<<block_nums, block_dims, 0, stream>>>(a, vy, ncols_x, stride_col_y); break;
        case 7: mul_mat_vec_q_group<type, 7><<<block_nums, block_dims, 0, stream>>>(a, vy, ncols_x, stride_col_y); break;
        case 8: mul_mat_vec_q_group<type, 8><<<block_nums, block_dims, 0, stream>>>(a, vy, ncols_x, stride_col_y); break;
        default: GGML_ABORT("mul_mat_vec_q_group: ncols_dst %d", (int) ncols_dst);
    }
}

// true when the group ran; the caller falls back to one launch per matrix otherwise
bool ggml_cuda_mul_mat_vec_q_group(ggml_backend_cuda_context & ctx, ggml_tensor ** nodes, int n,
                                   const ggml_tensor * src1, const char * src1_q8_1) {
    static const bool disabled = ggml_env_flag("GGML_CUDA_NO_GEMV_GROUP", false);
    if (disabled || n < 2 || n > MMVQ_GROUP_MAX || !src1_q8_1) {
        return false;
    }
    ggml_type type = GGML_TYPE_COUNT;              // the one quantized type of the group (f32 entries ride along)
    for (int k = 0; k < n; ++k) {
        // a GLU node stands for its (gate, up) pair, both quantized alike (the detector checked the shape)
        const ggml_tensor * mm = nodes[k]->op == GGML_OP_GLU ? nodes[k]->src[0] : nodes[k];
        const ggml_type t = mm->src[0]->type;
        if (t == GGML_TYPE_F32) {
            continue;
        }
        if (type != GGML_TYPE_COUNT && t != type) {
            return false;
        }
        type = t;
    }
    if (type == GGML_TYPE_COUNT) {
        return false;                              // all-f32 groups keep the existing mul_mat_vec_f path
    }
    {   // rev/decode-profile: GGML_CUDA_GEMV_GROUP_MINROWS=<n> leaves a group whose quantized members have fewer than n
        // rows in total to the per-matrix path (one wave per row starves a 64-CU part: hc_down is 320 rows x K=10240)
        // default 512 (2026-09-27): Qwen3.8's hc_attn/ffn_down group (320 rows x K=10240 + the f32 inject) ran ~18 us in the
        // group kernel vs ~4 us per-matrix on gfx1201 (the group kernel's one wave per row leaves most CUs idle):
        // Swift Q8T decode 36.7 -> 36.2 ms/step. 0 = always group.
        static const int64_t min_rows = ggml_env_int("GGML_CUDA_GEMV_GROUP_MINROWS", 512);
        if (min_rows > 0) {
            int64_t rows = 0;
            for (int k = 0; k < n; ++k) {
                const ggml_tensor * mm = nodes[k]->op == GGML_OP_GLU ? nodes[k]->src[0] : nodes[k];
                if (mm->src[0]->type != GGML_TYPE_F32) { rows += mm->src[0]->ne[1]; }
            }
            if (rows < min_rows) {
                return false;
            }
        }
    }
    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    if (ne11 < 1 || ne11 > MMVQ_MAX_BATCH_SIZE || ne10 % ggml_blck_size(type) != 0) {
        return false;
    }
    mmvq_group_args a{};
    a.n = n;
    int blocks = 0;
    for (int k = 0; k < n; ++k) {
        const ggml_tensor * d = nodes[k];
        const ggml_tensor * mm = d;
        if (d->op == GGML_OP_GLU) {
            const ggml_tensor * gate = d->src[0], * up = d->src[1];
            const ggml_glu_op op = ggml_get_glu_op(d);
            if ((op != GGML_GLU_OP_SWIGLU && op != GGML_GLU_OP_GEGLU) || ggml_get_op_params_i32(d, 1) != 0 ||
                gate->op != GGML_OP_MUL_MAT || up->op != GGML_OP_MUL_MAT || gate->src[1] != src1 || up->src[1] != src1 ||
                up->src[0]->type != gate->src[0]->type || !ggml_is_contiguous(up->src[0]) ||
                up->src[0]->ne[0] != gate->src[0]->ne[0] || up->src[0]->ne[1] != gate->src[0]->ne[1] ||
                up->src[0]->nb[1] != gate->src[0]->nb[1] || (a.glu_mask && a.glu_op != (int32_t) op)) {
                return false;
            }
            mm = gate;
            a.glu_mask |= 1u << k;
            a.glu_op    = (int32_t) op;
            a.vx2[k]    = up->src[0]->data;
        }
        const ggml_tensor * w = mm->src[0];
        const bool is_f32 = w->type == GGML_TYPE_F32;
        if ((!is_f32 && w->type != type) || w->ne[0] != ne10 || !ggml_is_contiguous(w)) {
            return false;
        }
        if (is_f32) {
            if (!ggml_is_contiguous(src1) || src1->nb[0] != sizeof(float)) {
                return false;
            }
            a.f32_mask |= 1u << k;
        }
        if (d->type != GGML_TYPE_F32 || d->nb[0] != sizeof(float) || d->ne[1] != ne11 || d->ne[2] != 1 || d->ne[3] != 1) {
            return false;
        }
        if (w->ne[1] > INT32_MAX/2) {
            return false;
        }
        a.vx[k]             = w->data;
        a.dst[k]            = (float *) d->data;
        a.stride_row[k]     = (int32_t) (w->nb[1] / ggml_type_size(w->type));
        a.stride_col_dst[k] = (int32_t) (d->nb[1] / sizeof(float));
        a.nrows[k]          = (int32_t) w->ne[1];
        blocks             += is_f32 ? (int32_t) w->ne[1] : (int32_t) ((w->ne[1] + MMVQ_GROUP_WAVES - 1) / MMVQ_GROUP_WAVES);
        a.block_end[k]      = blocks;
    }
    const int64_t ne10_padded  = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const int64_t stride_col_y = ne10_padded / QK8_1;
    a.vy_f32           = (const float *) src1->data;
    a.stride_col_y_f32 = (int32_t) (src1->nb[1] / sizeof(float));

    ggml_cuda_set_device(ctx.device);
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    switch (type) {
        case GGML_TYPE_Q4_0: mul_mat_vec_q_group_ncols<GGML_TYPE_Q4_0>(a, src1_q8_1, ne10, stride_col_y, ne11, blocks, warp_size, ctx.stream()); break;
        case GGML_TYPE_Q4_1: mul_mat_vec_q_group_ncols<GGML_TYPE_Q4_1>(a, src1_q8_1, ne10, stride_col_y, ne11, blocks, warp_size, ctx.stream()); break;
        case GGML_TYPE_Q5_0: mul_mat_vec_q_group_ncols<GGML_TYPE_Q5_0>(a, src1_q8_1, ne10, stride_col_y, ne11, blocks, warp_size, ctx.stream()); break;
        case GGML_TYPE_Q5_1: mul_mat_vec_q_group_ncols<GGML_TYPE_Q5_1>(a, src1_q8_1, ne10, stride_col_y, ne11, blocks, warp_size, ctx.stream()); break;
        case GGML_TYPE_Q8_0: mul_mat_vec_q_group_ncols<GGML_TYPE_Q8_0>(a, src1_q8_1, ne10, stride_col_y, ne11, blocks, warp_size, ctx.stream()); break;
        case GGML_TYPE_Q4_K: mul_mat_vec_q_group_ncols<GGML_TYPE_Q4_K>(a, src1_q8_1, ne10, stride_col_y, ne11, blocks, warp_size, ctx.stream()); break;
        case GGML_TYPE_Q5_K: mul_mat_vec_q_group_ncols<GGML_TYPE_Q5_K>(a, src1_q8_1, ne10, stride_col_y, ne11, blocks, warp_size, ctx.stream()); break;
        case GGML_TYPE_Q6_K: mul_mat_vec_q_group_ncols<GGML_TYPE_Q6_K>(a, src1_q8_1, ne10, stride_col_y, ne11, blocks, warp_size, ctx.stream()); break;
        case GGML_TYPE_IQ4_NL: mul_mat_vec_q_group_ncols<GGML_TYPE_IQ4_NL>(a, src1_q8_1, ne10, stride_col_y, ne11, blocks, warp_size, ctx.stream()); break;
        case GGML_TYPE_IQ4_XS: mul_mat_vec_q_group_ncols<GGML_TYPE_IQ4_XS>(a, src1_q8_1, ne10, stride_col_y, ne11, blocks, warp_size, ctx.stream()); break;
        default: return false;
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

void ggml_cuda_mul_mat_vec_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion, const char * src1_q8_1_pre) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    GGML_ASSERT(!ids || ne12 <= MMVQ_MAX_BATCH_SIZE);

    const float   * src1_d =       (const float   *) src1->data;
    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    float         *  dst_d =       (float         *)  dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        GGML_ASSERT( !ids || dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc, dst->ne[1]));
        // up to MMVQ_MAX_BATCH_SIZE (8) columns (the kernel's epilogue is generic over ncols_dst; a
        // fused ADD operand is either a [rows] bias or a [rows, n_tokens] tensor, see x_bias_stride_col)
        GGML_ASSERT(  ids || dst->ne[1] <= MMVQ_MAX_BATCH_SIZE);
        // Scale fusion is only allowed for NVFP4 currently as the cost of checking this at run-time in the prologue is
        // non-negligible for some models such as gpt-oss-20b
        GGML_ASSERT((fusion->x_scale == nullptr && fusion->gate_scale == nullptr) || src0->type == GGML_TYPE_NVFP4);

        if (fusion->x_bias) {
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            GGML_ASSERT( ids || fusion->x_bias->ne[1] == 1 || fusion->x_bias->ne[1] == dst->ne[1]);
            fusion_local.x_bias = fusion->x_bias->data;
            fusion_local.x_bias_stride_col = (!ids && fusion->x_bias->ne[1] > 1) ? (uint32_t) (fusion->x_bias->nb[1] / sizeof(float)) : 0;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            GGML_ASSERT( ids || fusion->gate_bias->ne[1] == 1 || fusion->gate_bias->ne[1] == dst->ne[1]);
            fusion_local.gate_bias = fusion->gate_bias->data;
            fusion_local.gate_bias_stride_col = (!ids && fusion->gate_bias->ne[1] > 1) ? (uint32_t) (fusion->gate_bias->nb[1] / sizeof(float)) : 0;
        }
        if (fusion->x_scale) {
            GGML_ASSERT(fusion->x_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->x_scale));
            GGML_ASSERT(ggml_nelements(fusion->x_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.x_scale = fusion->x_scale->data;
        }
        if (fusion->gate_scale) {
            GGML_ASSERT(fusion->gate_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->gate_scale));
            GGML_ASSERT(ggml_nelements(fusion->gate_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.gate_scale = fusion->gate_scale->data;
        }
        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;
        if (fusion->tail_act || fusion->aux_dst) {   // halo-hybrid: KDA gate prologue, plain MUL_MAT only
            GGML_ASSERT(!ids && fusion->gate == nullptr);
            fusion_local.tail_act  = fusion->tail_act;
            fusion_local.tail_s0   = fusion->tail_s0;
            fusion_local.tail_b0   = fusion->tail_b0;
            fusion_local.tail_s1   = fusion->tail_s1;
            fusion_local.tail_b1   = fusion->tail_b1;
            fusion_local.x_mul     = fusion->x_mul ? (const float *) fusion->x_mul->data : nullptr;
            fusion_local.x_mul_div = fusion->x_mul_div;
            if (fusion->aux_dst) {
                GGML_ASSERT(fusion->aux_src && ggml_nelements(fusion->aux_src) == ggml_nelements(fusion->aux_dst));
                fusion_local.aux_src = (const float *) fusion->aux_src->data;
                fusion_local.aux_dst = (float *) fusion->aux_dst->data;
                fusion_local.aux_n   = (uint32_t) ggml_nelements(fusion->aux_dst);
            }
        }
    }

    // If src0 is a temporary compute buffer, clear any potential padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    // Batched multi-head GEMVs (e.g. wk_b, ne10=192, ne12=64) do not read past ne10 and never use q8_side;
    // skipping MATRIX_ROW_PADDING=512 avoids 2.67x wasted zero-padding work in quantize_q8_1.
    const int64_t ne10_padded = (!src1_q8_1_pre && ne12 > 1 && ne10 % QK8_1 == 0) ? ne10 : GGML_PAD(ne10, MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool());
    const char * src1_q8_1_d = src1_q8_1_pre;
    const bool side_ok = ne11 <= 8 && ne12 == 1 && ne13 == 1 && src1->type == GGML_TYPE_F32 && ggml_is_contiguous(src1);
    if (!src1_q8_1_d && side_ok) {
        src1_q8_1_d = ggml_cuda_q8_side_find(ctx, src1);   // a producer or an earlier GEMV already wrote the q8_1 copy
    }
    if (!src1_q8_1_d && !side_ok && ctx.mla_v_q8_src != nullptr &&
            src1->type == GGML_TYPE_F32 && ne10 == 512 && ne10_padded == 512 &&
            ne11 == ctx.mla_v_q8_ne1 && ne12 == ctx.mla_v_q8_ne2 && ne13 == 1 &&
            src1->data == ctx.mla_v_q8_src->data &&
            (src1->view_src == ctx.mla_v_q8_src || src1 == ctx.mla_v_q8_src) &&
            src1->nb[0] == sizeof(float) &&
            src1->nb[1] == (size_t) ne12 * 512 * sizeof(float) &&
            src1->nb[2] == 512 * sizeof(float)) {
        src1_q8_1_d = ctx.mla_v_q8_ptr;
        ctx.mla_v_q8_src = nullptr;
    }
    if (!src1_q8_1_d) {
        // halo-hybrid: at decode and verify widths the same activation feeds several GEMVs (q/k/v/f/g/beta of a KDA
        // layer, the q_a/kv_a/indexer projections of a DSA layer): quantize it once into the side arena and register it
        block_q8_1 * side = side_ok ? ggml_cuda_q8_side_reserve_rows(ctx, src1, ne10, ne11, ne10_padded) : nullptr;
        char * q8 = (char *) side;
        if (!q8) {
            src1_q8_1.alloc(ne13*ne12 * ne11*ne10_padded * sizeof(block_q8_1)/QK8_1);
            q8 = src1_q8_1.get();
        }
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;
        {   // halo-hybrid: GGML_CUDA_GEMV_GROUPS=1 names any activation that still needs a standalone quantize launch
            // (none during decode on Qwen3.8: the producer-side q8_1 registry and the shared-activation group cover it)
            static const int who = (int) ggml_env_int("GGML_CUDA_GEMV_GROUPS", 0);
            if (who) {
                GGML_LOG_WARN("q8-quantize: %s <- %s (%s) ne %lld x %lld, consumer %s\n",
                    src1->name, src1->src[0] ? src1->src[0]->name : "-", ggml_op_name(src1->op),
                    (long long) ne10, (long long) ne11, dst->name);
            }
        }
        quantize_row_q8_1_cuda(src1_d, nullptr, q8, src0->type, ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
        src1_q8_1_d = q8;
    }

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const int64_t s12 = ne11*s11;
    const int64_t s13 = ne12*s12;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    if (ids && ncols_dst > 1 && ne03 == 1 && ggml_cuda_mmvq_moe_grouped_enabled(src0->type) &&
            ncols_dst*nchannels_dst <= MMVQ_GRP_MAX_PAIRS) {
        ggml_cuda_mul_mat_vec_q_moe_grouped(ctx, src0->data, src0->type, src1_q8_1_d, ids_d, ids, fusion_local, dst_d, ne00, ne01,
            ncols_dst, nchannels_dst, ids_stride, nchannels_y, s01, stride_col_y, stride_col_dst,
            s02, stride_channel_y, stride_channel_dst, stream);
        return;
    }

    mul_mat_vec_q_switch_type(
        src0->data, src0->type, src1_q8_1_d, ids_d, fusion_local, dst_d, ne00,
        ne01,              ncols_dst,     s01, stride_col_y,     stride_col_dst,
        ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
        ne03,              ne3,           s03, s13,              s3,               ids_stride, stream);
}

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    int id = ggml_cuda_get_device();

    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;

    const int stride_row_x = ne00 / ggml_blck_size(src0->type);
    const int stride_col_y = src1_padded_row_size / QK8_1;

    ggml_cuda_mm_fusion_args_device fusion_local{};
    mul_mat_vec_q_switch_type(
        src0_dd_i, src0->type, src1_ddq_i, nullptr, fusion_local, dst_dd_i, ne00, row_diff, src1_ncols, stride_row_x, stride_col_y, nrows_dst,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, stream);

    GGML_UNUSED_VARS(src1, dst, src1_ddf_i, src1_ncols, src1_padded_row_size);
}

// halo-hybrid: MoE tail at decode widths (n_tokens <= 4), one launch for
//     MUL_MAT_ID(down_exps, act, ids) -> *router weights -> sum over the used experts          (moe_weighted_reduction)
//     MUL_MAT(down_shexp, sact) * sigmoid(g)                                                    (shared expert, gated)
//     ffn_out = moe_out + gated
// One block per (tile of rows_per_wave output rows, token) with n_used + 1 waves: wave s < n_used dots expert ids[s]'s
// rows, wave n_used the shared expert's rows; each wave runs the plain one-wave mul_mat_vec_q loop per row (the gfx1151
// launch shape: nwarps = 1, so each row's dot is bit-identical to the unfused GEMV there). One thread per row then sums
// the n_used partials in expert order with the same arithmetic as moe_weighted_reduction_f32_rows and applies the
// sigmoid gate + residual add as k_mul_sigmoid does. No partials leave the block, so there are no arrival counters.
#define MMVQ_MOE_TAIL_MAX_SLOTS 16

// rows_per_wave consecutive rows per wave, the kbx loop outermost as in mul_mat_vec_q (each row still accumulates
// its own partial over kbx in the same order, so the per-row result does not depend on rows_per_wave)
template <ggml_type type, int rows_per_wave>
static __device__ __forceinline__ void mmvq_moe_tail_dot(float (&tmp)[rows_per_wave], const void * vx, const block_q8_1 * y,
                                                         const int kbx_offset, const int stride_row, const int ncols, const int lane) {
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int blocks_per_iter = vdr * warp_size / qi;
    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

    const int blocks_per_row_x = ncols / qk;
    for (int kbx = lane / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (lane % (qi/vdr));
#pragma unroll
        for (int i = 0; i < rows_per_wave; ++i) {
            tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + i*stride_row + kbx, kqs);
        }
    }
}

struct mmvq_moe_tail_args {
    const void       * vxe;       // down_exps
    const void       * vxs;       // down_shexp
    const block_q8_1 * ye;        // q8_1 of the expert activations, row (token*n_used + slot)
    const block_q8_1 * ys;        // q8_1 of the shared-expert activation, row token
    const int32_t    * ids;
    const float      * wts;       // router weights
    const float      * escale;    // optional per-expert scale (nullptr: 1)
    const float      * g;         // shared-expert gate logits, one per token
    float            * dst;
    int32_t ncols_e, ncols_s, nrows, n_tokens, n_used;
    int32_t s01e, s01s;           // weight row strides (blocks)
    int64_t s02e;                 // expert stride (blocks)
    int32_t sye, sys;             // q8_1 row strides (blocks)
    int32_t ids_tok, w_slot, w_tok, es_slot, es_tok, g_tok, dst_tok;
};

template <ggml_type type_e, ggml_type type_s, int rows_per_wave>
__launch_bounds__(MMVQ_MOE_TAIL_MAX_SLOTS*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe_tail(const mmvq_moe_tail_args a) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(rows_per_wave <= warp_size, "one epilogue thread per row");
    const int token = blockIdx.x % a.n_tokens;   // the n_tokens blocks of one row tile run next to each other
    const int row0  = (blockIdx.x / a.n_tokens) * rows_per_wave;
    const int slot  = threadIdx.y;
    const int lane  = threadIdx.x;

    __shared__ float part[MMVQ_MOE_TAIL_MAX_SLOTS][rows_per_wave];

    // the host only picks rows_per_wave dividing nrows
    float tmp[rows_per_wave] = { 0.0f };
    if (slot < a.n_used) {
        const int expert = a.ids[token*a.ids_tok + slot];
        mmvq_moe_tail_dot<type_e, rows_per_wave>(tmp, a.vxe, a.ye + (int64_t) (token*a.n_used + slot)*a.sye,
                                                 (int) (expert*a.s02e + (int64_t) row0*a.s01e), a.s01e, a.ncols_e, lane);
    } else {
        mmvq_moe_tail_dot<type_s, rows_per_wave>(tmp, a.vxs, a.ys + (int64_t) token*a.sys, row0*a.s01s, a.s01s, a.ncols_s, lane);
    }
#pragma unroll
    for (int i = 0; i < rows_per_wave; ++i) {
        tmp[i] = warp_reduce_sum<warp_size>(tmp[i]);
    }
    if (lane == 0) {
#pragma unroll
        for (int i = 0; i < rows_per_wave; ++i) {
            part[slot][i] = tmp[i];
        }
    }
    __syncthreads();
    if (slot != 0 || lane >= rows_per_wave) {
        return;
    }
    const int i = lane;

    // moe_weighted_reduction_f32_rows: (v0*s0)*w0, then sum += (v*s)*w in expert order
    const float * w  = a.wts + token*a.w_tok;
    const float * es = a.escale ? a.escale + token*a.es_tok : nullptr;
    const float s0 = es != nullptr ? es[0] : 1.0f;
    float sum = (part[0][i] * s0) * w[0];
    for (int e = 1; e < a.n_used; ++e) {
        const float sc = es != nullptr ? es[e*a.es_slot] : 1.0f;
        sum = ggml_cuda_add_mul_rn(sum, part[e][i] * sc, w[e*a.w_slot]);
    }
    // k_mul_sigmoid with the trailing ADD(moe_out, shexp*sigmoid(g)): a rounded product, then the add (no FMA; HIP's
    // __fmul_rn/__fadd_rn are plain operators and would contract here, where the unfused kernel's branch keeps them apart)
    const float gv  = a.g[token*a.g_tok];
    const float sig = 1.0f / (1.0f + expf(-gv));
    float r;
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
        const float gated = part[a.n_used][i] * sig;
        r = sum + gated;
    }
    a.dst[(int64_t) token*a.dst_tok + row0 + i] = r;
}

template <ggml_type type_e, ggml_type type_s>
static void mul_mat_vec_q_moe_tail_launch_r(int rows, const mmvq_moe_tail_args & a, const dim3 & block, cudaStream_t stream) {
    const dim3 grid((unsigned) (a.nrows / rows * a.n_tokens), 1, 1);
    switch (rows) {
        case 1: mul_mat_vec_q_moe_tail<type_e, type_s, 1><<<grid, block, 0, stream>>>(a); break;
        case 2: mul_mat_vec_q_moe_tail<type_e, type_s, 2><<<grid, block, 0, stream>>>(a); break;
        case 4: mul_mat_vec_q_moe_tail<type_e, type_s, 4><<<grid, block, 0, stream>>>(a); break;
        case 8: mul_mat_vec_q_moe_tail<type_e, type_s, 8><<<grid, block, 0, stream>>>(a); break;
        default: GGML_ABORT("moe_tail rows %d", rows);
    }
}

template <ggml_type type_e>
static bool mul_mat_vec_q_moe_tail_launch_s(ggml_type type_s, int rows, const mmvq_moe_tail_args & a, const dim3 & block, cudaStream_t stream) {
    switch (type_s) {
        case GGML_TYPE_Q8_0: mul_mat_vec_q_moe_tail_launch_r<type_e, GGML_TYPE_Q8_0>(rows, a, block, stream); return true;
        case GGML_TYPE_Q6_K: mul_mat_vec_q_moe_tail_launch_r<type_e, GGML_TYPE_Q6_K>(rows, a, block, stream); return true;
        default: return false;
    }
}

static bool mmvq_moe_tail_type_ok(ggml_type te, ggml_type ts) {
    const bool e_ok = te == GGML_TYPE_Q5_1 || te == GGML_TYPE_Q8_0 || te == GGML_TYPE_Q4_K || te == GGML_TYPE_Q6_K;
    const bool s_ok = ts == GGML_TYPE_Q8_0 || ts == GGML_TYPE_Q6_K;
    return e_ok && s_ok;
}

bool ggml_cuda_mmvq_moe_tail_supported(int device, const ggml_tensor * down_exps, const ggml_tensor * act, const ggml_tensor * down_shexp,
                                       const ggml_tensor * sact, int64_t n_used, int64_t n_tokens) {
    static const bool disabled = ggml_env_flag("GGML_CUDA_NO_MOE_TAIL", false);
    if (disabled) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    if (!GGML_CUDA_CC_IS_RDNA3(cc) && !GGML_CUDA_CC_IS_RDNA4(cc)) {
        return false;   // measured on gfx1151 / gfx1201 only
    }
    if (!mmvq_moe_tail_type_ok(down_exps->type, down_shexp->type)) {
        return false;
    }
    if (n_tokens < 1 || n_tokens > 4 || n_used < 1 || n_used + 1 > MMVQ_MOE_TAIL_MAX_SLOTS) {
        return false;
    }
    if (down_exps->ne[3] != 1 || down_exps->ne[0] != act->ne[0] || down_shexp->ne[0] != sact->ne[0] ||
            down_exps->ne[1] != down_shexp->ne[1] || down_exps->ne[0] % ggml_blck_size(down_exps->type) != 0 ||
            down_shexp->ne[0] % ggml_blck_size(down_shexp->type) != 0 ||
            down_exps->nb[0] != ggml_type_size(down_exps->type) || down_shexp->nb[0] != ggml_type_size(down_shexp->type) ||
            down_exps->ne[1] > INT32_MAX / 4 || down_exps->ne[1] * n_tokens > INT32_MAX) {
        return false;
    }
    const int64_t bs = ggml_type_size(down_exps->type);
    if ((down_exps->nb[2] / bs) * down_exps->ne[2] > INT32_MAX) {
        return false;   // vec_dot takes an int block index
    }
    if (!ggml_is_contiguous(act) || !ggml_is_contiguous(sact) || act->type != GGML_TYPE_F32 || sact->type != GGML_TYPE_F32) {
        return false;
    }
    return true;
}

void ggml_cuda_mmvq_moe_tail(ggml_backend_cuda_context & ctx,
        const ggml_tensor * down_exps, const ggml_tensor * act, const ggml_tensor * ids,
        const ggml_tensor * weights, const ggml_tensor * expert_scale,
        const ggml_tensor * down_shexp, const ggml_tensor * sact, const ggml_tensor * g, ggml_tensor * dst) {
    cudaStream_t stream = ctx.stream();
    const int64_t n_used   = act->ne[1];
    const int64_t n_tokens = act->ne[2];

    // expert activations: [K, n_used, n_tokens] -> q8_1 rows (token*n_used + slot), as ggml_cuda_mul_mat_vec_q does
    const int64_t ke_pad = GGML_PAD(act->ne[0], MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<char> qe(ctx.pool());
    const char * ye = nullptr;
    {
        qe.alloc(n_tokens*n_used*ke_pad * sizeof(block_q8_1)/QK8_1);
        const int64_t ts = ggml_type_size(act->type);
        quantize_row_q8_1_cuda((const float *) act->data, nullptr, qe.get(), down_exps->type, act->ne[0],
            act->nb[1]/ts, act->nb[2]/ts, act->nb[3]/ts, ke_pad, n_used, n_tokens, 1, stream);
        ye = qe.get();
    }
    // shared-expert activation [K_s, n_tokens]: the q8_1 side copy when a producer registered one
    const int64_t ks_pad = GGML_PAD(sact->ne[0], MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<char> qs(ctx.pool());
    const char * ys = ggml_cuda_q8_side_find(ctx, sact);
    if (!ys) {
        char * q8 = (char *) ggml_cuda_q8_side_reserve_rows(ctx, sact, sact->ne[0], n_tokens, ks_pad);
        if (!q8) {
            qs.alloc(n_tokens*ks_pad * sizeof(block_q8_1)/QK8_1);
            q8 = qs.get();
        }
        const int64_t ts = ggml_type_size(sact->type);
        quantize_row_q8_1_cuda((const float *) sact->data, nullptr, q8, down_shexp->type, sact->ne[0],
            sact->nb[1]/ts, sact->nb[2]/ts, sact->nb[3]/ts, ks_pad, n_tokens, 1, 1, stream);
        ys = q8;
    }

    mmvq_moe_tail_args a{};
    a.vxe     = down_exps->data;
    a.vxs     = down_shexp->data;
    a.ye      = (const block_q8_1 *) ye;
    a.ys      = (const block_q8_1 *) ys;
    a.ids     = (const int32_t *) ids->data;
    a.wts     = (const float *) weights->data;
    a.escale  = expert_scale ? (const float *) expert_scale->data : nullptr;
    a.g       = (const float *) g->data;
    a.dst     = (float *) dst->data;
    a.ncols_e = (int32_t) down_exps->ne[0];
    a.ncols_s = (int32_t) down_shexp->ne[0];
    a.nrows   = (int32_t) down_exps->ne[1];
    a.n_tokens = (int32_t) n_tokens;
    a.n_used  = (int32_t) n_used;
    a.s01e    = (int32_t) (down_exps->nb[1] / ggml_type_size(down_exps->type));
    a.s02e    = (int64_t) (down_exps->nb[2] / ggml_type_size(down_exps->type));
    a.s01s    = (int32_t) (down_shexp->nb[1] / ggml_type_size(down_shexp->type));
    a.sye     = (int32_t) (ke_pad / QK8_1);
    a.sys     = (int32_t) (ks_pad / QK8_1);
    a.ids_tok = (int32_t) (ids->nb[1] / sizeof(int32_t));
    a.w_slot  = (int32_t) (weights->nb[1] / sizeof(float));
    a.w_tok   = (int32_t) (weights->nb[2] / sizeof(float));
    a.es_slot = expert_scale ? (int32_t) (expert_scale->nb[1] / sizeof(float)) : 0;
    a.es_tok  = expert_scale ? (int32_t) (expert_scale->nb[2] / sizeof(float)) : 0;
    a.g_tok   = (int32_t) (g->nb[1] / sizeof(float));
    a.dst_tok = (int32_t) (dst->nb[1] / sizeof(float));

    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    // rows per wave, measured in situ on gfx1151 (Qwen3.8, 2560 rows, K = 640, 10 experts + shared, rocprofv3 median):
    // q5_1 experts 76.7 / 72.1 / 73.7 / 75.2 us and q8_0 experts 106.4 / 100.3 / 96.7 / 99.6 us at 1 / 2 / 4 / 8.
    // GGML_CUDA_MOE_TAIL_ROWS=1|2|4|8 overrides.
    static const int rows_env = (int) ggml_env_int("GGML_CUDA_MOE_TAIL_ROWS", 0);
    int rows = rows_env == 1 || rows_env == 2 || rows_env == 4 || rows_env == 8 ? rows_env : (down_exps->type == GGML_TYPE_Q8_0 ? 4 : 2);
    while (rows > 1 && a.nrows % rows != 0) {
        rows /= 2;
    }
    const dim3 block(warp_size, (unsigned) (n_used + 1), 1);
    bool ok = false;
    switch (down_exps->type) {
        case GGML_TYPE_Q5_1: ok = mul_mat_vec_q_moe_tail_launch_s<GGML_TYPE_Q5_1>(down_shexp->type, rows, a, block, stream); break;
        case GGML_TYPE_Q8_0: ok = mul_mat_vec_q_moe_tail_launch_s<GGML_TYPE_Q8_0>(down_shexp->type, rows, a, block, stream); break;
        case GGML_TYPE_Q4_K: ok = mul_mat_vec_q_moe_tail_launch_s<GGML_TYPE_Q4_K>(down_shexp->type, rows, a, block, stream); break;
        case GGML_TYPE_Q6_K: ok = mul_mat_vec_q_moe_tail_launch_s<GGML_TYPE_Q6_K>(down_shexp->type, rows, a, block, stream); break;
        default: break;
    }
    GGML_ASSERT(ok);   // ggml_cuda_mmvq_moe_tail_supported() checked the pair
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_mmvq_grp_init(ggml_backend_cuda_context & ctx) {
    if (ctx.mmvq_grp != nullptr) {
        return;
    }
    const size_t bytes = (1 + (size_t) MMVQ_GRP_MAX_PAIRS*(2 + MMVQ_GRP_MAX_COLS)) * sizeof(int32_t);
    void * p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    ctx.mmvq_grp = (int32_t *) p;
}
