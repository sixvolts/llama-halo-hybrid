// routed (MoE) expert GEMM in F16 WMMA for RDNA3 / RDNA3.5 / RDNA4 at prefill widths.
//
// Adapted from gufo (https://github.com/gufo-org/gufo, src/models/qwen38_flash_next/kernels/rocm/kernels.hip.cpp,
// RoutedF16GEMMKernel), MIT License, Copyright (c) 2026 gufo contributors (licenses/LICENSE-gufo). The kernel body is kept close to the original;
// the adapter below feeds it ggml's MUL_MAT_ID inputs: the forward row maps of ggml_cuda_launch_mm_ids_helper
// (compact row -> src1 row / dst row, per-expert bounds, no padding - the kernel bounds-checks every row), a tile list
// (expert | token_tile << 16, -1 for unused slots) and the activations converted to F16 rows once.
//
// Difference from MMQ: the 4/5/8-bit codes are dequantized to F16 per wave right after the LDS read (magic-number
// construction + one packed FMA with a per-(row, K block) half2 scale/bias) and the activations are F16 rows, so the
// matrix core accumulates the whole K extent in F32 with no per-32 scale arithmetic (the VALU work that saturates MMQ's
// inner loop on gfx1151). Numerics differ from MMQ (F16 activations and weights instead of q8_1 activations).
// GGML_CUDA_MMID_F16 unset / 1 = f16 WMMA whenever the arch and the shape are eligible, 0 = off (MMQ).
// RDNA4 halves the per-lane decode and LDS traffic (8-half fragments, one K half per half-wave) and
// issues the same 16x16x16 WMMA at twice gfx11's rate, so the staging is the same and the arithmetic
// matches the dense k-quant WMMA path. Types: q4_K, q5_K, q5_0, q5_1, q8_0 and IQ4_XS (its codes are
// 4-bit indices into a 16-value codebook staged in LDS, so its dequant is a table read, not the affine
// CodesToHalves path).

#include "common.cuh"
#include "mmid.cuh"
#include "mmid-f16.cuh"
#include "hc.cuh"

#include <cstdint>
#include <cstddef>
#include <algorithm>

#if defined(GGML_USE_HIP) && (defined(RDNA3) || defined(RDNA4))
#define GGML_MMID_F16_DEVICE 1
#endif

namespace {

// halo-hybrid (A4): saturating f32 -> f16 for activations narrowed inside these kernels (|x| > 65504 would become inf and
// poison a whole output row); NaN passes through
static __device__ __forceinline__ float f16_sat(const float x) {
    return x != x ? x : fminf(fmaxf(x, -65504.0f), 65504.0f);
}

enum class WeightType : std::uint32_t {
  kQ5_0 = 6,
  kQ5_1 = 7,
  kQ8_0 = 8,
  kQ4_K = 12,
  kQ5_K = 13,
  kIQ4_XS = 20,
};

constexpr unsigned kThreads = 256;

__device__ __forceinline__ float SigmoidF(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float SiluF(float x) { return x * SigmoidF(x); }

struct Q8_0Block {
  __half d;
  std::int8_t qs[32];
};

#ifdef GGML_MMID_F16_DEVICE
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;
#ifdef RDNA4
// gfx12: one lane's fragment is 8 halves - row lane%16, K 8*(lane/16)..+7 - so a half-wave holds
// the low or the high eight K of a 16-element slice, without gfx11's duplicated half-waves.
typedef __attribute__((__vector_size__(8 * sizeof(_Float16)))) _Float16 MmidFrag;
__device__ __forceinline__ v8f Wmma(MmidFrag a, MmidFrag b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}
#else
typedef __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16 MmidFrag;
__device__ __forceinline__ v8f Wmma(MmidFrag a, MmidFrag b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}
#endif
// accumulator element e of lane l is C row 2e + l/16 (gfx11) or 8*(l/16) + e (gfx12), column l%16
static __device__ __forceinline__ int MmidAccRow(const int e, const int half) {
#ifdef RDNA4
  return 8 * half + e;
#else
  return 2 * e + half;
#endif
}
#endif


struct Q4KBlock {
  __half d;
  __half dmin;
  std::uint8_t scales[12];
  std::uint8_t qs[128];
};
static_assert(sizeof(Q4KBlock) == 144, "block_q4_K must be 144 bytes");

struct Q5_1Block {
  __half d;
  __half m;
  std::uint32_t qh;
  std::uint8_t qs[16];
};
static_assert(sizeof(Q5_1Block) == 24, "block_q5_1 must be 24 bytes");

/// Byte `i` of the 16-byte block header (d, dmin, scales[12]).
__device__ __forceinline__ std::uint32_t HeaderByte(const uint4& h,
                                                    std::uint32_t i) {
  const std::uint32_t word = i < 4 ? h.x : i < 8 ? h.y : i < 12 ? h.z : h.w;
  return (word >> (8U * (i & 3U))) & 0xFFU;
}

// Routed F16 WMMA expert GEMM. The int8 kernel above pays a float epilogue
// and an activation-sum correction every K block because the per-32 scales
// of both operands sit outside the integer dot product; here the weights are
// dequantized to F16 right after the LDS read (each wave decodes only its own
// sixteen rows) and the activations are F16 rows, so the matrix core
// accumulates the whole K extent in F32 with no per-block work. The codes
// stay packed in LDS (4 bits for Q4_K, 4 + 1 for Q5_1), which keeps a
// two-K-block stage at 11-12 KB and five blocks resident per WGP.
//
// A code becomes a half through a byte permute into the mantissa of 1024.0
// (0x6400 | q = 1024 + q exactly for q < 32, the half's unit being 1 there),
// a packed subtract of 1024 (exact), then one packed FMA:
//
//     w = q * scale + bias
//
// with (scale, bias) = (d * sc, -dmin * mn) for Q4_K and (d, m) for Q5_1,
// staged per (row, K block) as a half2.
//
// grid (m / BM, tiles): `tiles[y]` packs the expert in the low 16 bits and
// the token macro tile index in the high 16, so no block is launched for an
// empty tile; the row blocks of one tile are consecutive in dispatch order so
// they share the tile's gathered activations through L2. Block (x, y)
// computes rows x*BM.. of the expert against its
// compact rows [pad_bounds[e] + j*BN, +BN) and scatters them to
// out[rows_out[c]][row] (F32, or F16 with the SwiGLU applied when `out_half`
// is given: the up projection then writes the down projection's input).
constexpr std::uint32_t kHalfMagic = 0x64646464U;  // 1024.0 high bytes

/// block_q5_K: the Q4_K header, 32 high-bit bytes (bit s of byte j is the
/// fifth bit of element j of K block s), then the Q4_K nibble layout.
constexpr std::size_t kQ5KBlockBytes = 176;

/// block_iq4_xs (136 bytes): d (2), scales_h (2), scales_l[4] (6-bit sub-block scales, -32 biased),
/// then 128 qs bytes: 8 sub-blocks of 32 elements, each 16 bytes with element j in byte j's low nibble
/// and j + 16 in its high nibble. The codes are indices into a 16-value codebook, not an affine.
constexpr std::size_t kIQ4XSBlockBytes = 136;

template<WeightType kType>
__device__ __forceinline__ std::size_t RoutedF16RowBytes(std::size_t k) {
  return kType == WeightType::kQ4_K   ? (k / 256) * sizeof(Q4KBlock)
         : kType == WeightType::kQ5_K ? (k / 256) * kQ5KBlockBytes
         : kType == WeightType::kIQ4_XS ? (k / 256) * kIQ4XSBlockBytes
         : kType == WeightType::kQ5_1 ? (k / 32) * sizeof(Q5_1Block)
         : kType == WeightType::kQ5_0 ? (k / 32) * 22
                                      : (k / 32) * sizeof(Q8_0Block);
}

/// Bit `s` of each of the four bytes of `w`, packed into bits 0-3.
__device__ __forceinline__ std::uint32_t GatherBit(std::uint32_t w, int s) {
  // 0x01020408 moves byte b's bit to bit 24 + b.
  return (((w >> s) & 0x01010101U) * 0x01020408U) >> 24U;
}

/// Four packed 5-bit codes: `nib` holds the 4-bit parts one per byte, `bits`
/// bits j..j+3 of the Q5_1 high-bit word, spread to bit 4 of each byte.
__device__ __forceinline__ std::uint32_t SpreadHighBits(std::uint32_t bits) {
  // 0x00204081 = 1 + 2^7 + 2^14 + 2^21: bit b of `bits` lands at 8b, every
  // cross term falls off the 0x01010101 mask.
  return (__umul24(bits, 0x00204081U) & 0x01010101U) << 4U;
}

#ifdef GGML_MMID_F16_DEVICE
/// Four halves from four code bytes: 1024 + q as F16, minus `magic` (1024,
/// or 1152 for a signed byte carried as q + 128), then the affine.
__device__ __forceinline__ void CodesToHalves(std::uint32_t codes,
                                              __half2 magic, __half2 scale2,
                                              __half2 bias2, __half2& lo,
                                              __half2& hi) {
  const std::uint32_t p0 =
      __builtin_amdgcn_perm(codes, kHalfMagic, 0x01050004U);
  const std::uint32_t p1 =
      __builtin_amdgcn_perm(codes, kHalfMagic, 0x03070206U);
  lo = __hfma2(__hadd2(__builtin_bit_cast(__half2, p0), magic), scale2, bias2);
  hi = __hfma2(__hadd2(__builtin_bit_cast(__half2, p1), magic), scale2, bias2);
}

/// Four IQ4_XS code nibbles -> four halves = kvalues[code] * scale. The 16-value codebook
/// (ggml's kvalues_iq4nl) is staged in LDS: the codes are table indices, so this is eight table
/// reads per 16-element fragment instead of the affine CodesToHalves path.
__device__ __forceinline__ void KvQuads(std::uint32_t codes, const __half* kv,
                                        __half2 scale2, __half2& lo,
                                        __half2& hi) {
  const int i0 = static_cast<int>(codes & 0xFU);
  const int i1 = static_cast<int>((codes >> 8) & 0xFU);
  const int i2 = static_cast<int>((codes >> 16) & 0xFU);
  const int i3 = static_cast<int>((codes >> 24) & 0xFU);
  lo = __hmul2(__halves2half2(kv[i0], kv[i1]), scale2);
  hi = __hmul2(__halves2half2(kv[i2], kv[i3]), scale2);
}

template<WeightType kType, int BM, int BN, int BK, bool kPair = false>
__launch_bounds__(256) __global__
    void RoutedF16GEMMKernel(const void* __restrict__ w,
                             const __half* __restrict__ x,
                             const std::int32_t* __restrict__ tiles,
                             const std::int32_t* __restrict__ pad_bounds,
                             const std::int32_t* __restrict__ rows_in,
                             const std::int32_t* __restrict__ rows_out,
                             const float* __restrict__ swiglu_gate,
                             float* __restrict__ out,
                             __half* __restrict__ out_half, std::size_t m,
                             std::size_t k, const void* __restrict__ w_up,
                             const std::int32_t* __restrict__ rows_tok = nullptr,
                             const float* __restrict__ reduce_weights = nullptr,
                             const float glu_limit = 0.0f) {
  static_assert(BM == 128 || BM == 256, "eight waves, 16-row tiles");
  static_assert(!kPair || BM == 128);
  static_assert(BN % 16 == 0 && BN / 16 <= 8);
  static_assert(BK == 2, "one stage is one 32-byte Q4_K nibble group");
  constexpr int kTokTiles = BN / 16;
  constexpr int kWaveRowTiles = BM / 128;  // 16-row tiles per wave
  constexpr bool kQ50 = kType == WeightType::kQ5_0;
  constexpr bool kQ5 = kType == WeightType::kQ5_1 || kQ50;
  constexpr bool kQ5K = kType == WeightType::kQ5_K;
  constexpr bool kQ8 = kType == WeightType::kQ8_0;
  constexpr bool kIQ4XS = kType == WeightType::kIQ4_XS;
  constexpr bool kKQuant = kType == WeightType::kQ4_K || kQ5K;
  // 16-byte code chunks per row and stage: Q4_K's nibble pair and Q5_1's
  // two nibble blocks are two, Q8_0's two byte blocks are four.
  constexpr int kChunks = kQ8 ? 2 * BK : BK;

  // LDS plan (bytes): the code plane holds BM rows x kChunks 16-byte chunks
  // with the chunks of nearby rows permuted so a fragment read (one row per
  // lane) covers all bank groups; the activation plane is
  // [kb][16-element quarter][token][16 B] so a fragment read is 256
  // contiguous bytes; the epilogue reuses it all.
  constexpr int kCodeBytes = BM * kChunks * 16;
  constexpr int kHighBytes = (kQ5 || kQ5K) ? BK * BM * 4 : 0;
  constexpr int kScaleBytes = BK * BM * 4;
  // One slot of padding per activation quarter plane: the eight chunks of
  // a token then land on eight bank groups when they are written.
  constexpr int kActStride = BN + 1;
  constexpr int kActBytes = BK * 4 * kActStride * 16;
  // The epilogue transposes one 16x16 tile per wave through the same
  // bytes (8 KB), which the narrow tile's stages do not reach.
  constexpr int kStageBytes = kCodeBytes + kHighBytes + kScaleBytes + kActBytes;
  // (paired tiles pair the gate and up accumulators through 8 x 16 x 18 floats of it)
  constexpr int kLdsMin = kPair ? 8 * 16 * 18 * 4 : 8 * 1024;
  constexpr int kLdsBytes = kStageBytes > kLdsMin ? kStageBytes : kLdsMin;
  __shared__ __attribute__((aligned(16))) std::uint8_t lds[kLdsBytes];
  // IQ4_XS's 16-value codebook, staged once per block (see KvQuads).
  __shared__ __half kv_lds[16];
  auto* s_codes = reinterpret_cast<uint4*>(lds);
  auto* s_high = reinterpret_cast<std::uint32_t*>(lds + kCodeBytes);
  auto* s_scale =
      reinterpret_cast<std::uint32_t*>(lds + kCodeBytes + kHighBytes);
  auto* s_act =
      reinterpret_cast<uint4*>(lds + kCodeBytes + kHighBytes + kScaleBytes);

  const std::int32_t tile = tiles[blockIdx.y];
  if (tile < 0) {
    return;   // unused slot of the tile list
  }
  const int expert = tile & 0xFFFF;
  const int t_local = (tile >> 16) * BN;
  const int bucket_begin = pad_bounds[expert];
  const int bucket_rows = pad_bounds[expert + 1] - bucket_begin;
  const int live_tok_tiles =
      std::min(kTokTiles, (bucket_rows - t_local + 15) / 16);
  const int num_kb = static_cast<int>(k / 32);
  const int m_i = static_cast<int>(m);
  const std::size_t row_bytes = RoutedF16RowBytes<kType>(k);
  const auto* w_expert = static_cast<const std::uint8_t*>(w) +
                         static_cast<std::size_t>(expert) * m * row_bytes;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  constexpr int kRows = kPair ? BM / 2 : BM;
  const int r_block = static_cast<int>(blockIdx.x) * kRows;

  if constexpr (kIQ4XS) {
    // the codebook as four packed words (ggml's kvalues_iq4nl, byte j of word i is value 4i + j)
    if (tid < 16) {
      const std::uint32_t word = tid < 4 ? 0xBFAD9881U : tid < 8 ? 0xF6EADDCFU
                               : tid < 12 ? 0x26190D01U : 0x71594535U;
      const int v = static_cast<int>(static_cast<std::int8_t>((word >> (8 * (tid & 3))) & 0xFFU));
      kv_lds[tid] = __float2half_rn(static_cast<float>(v));
    }
  }

  // Weight fetch: unit u of a thread is (row = tid / 2 + 128 u, chunk c =
  // tid % 2). Q4_K: the two 16-byte halves of one 32-byte nibble group (two
  // K blocks, low and high nibbles); Q5_1: one 24-byte K block each.
  const int f_c = tid & 1;
  const std::uint8_t* f_ptr[kWaveRowTiles];
  bool f_live[kWaveRowTiles];
  uint4 f_header[kWaveRowTiles];
#pragma unroll
  for (int u = 0; u < kWaveRowTiles; ++u) {
    const int r =
        r_block + (kPair ? (tid >> 1) % kRows : (tid >> 1) + (u * 128));
    f_live[u] = r < m_i;
    const std::uint8_t* weights = w_expert;
    if constexpr (kPair) {
      if ((tid >> 1) >= kRows) {
        weights = static_cast<const std::uint8_t*>(w_up) +
                  static_cast<std::size_t>(expert) * m * row_bytes;
      }
    }
    f_ptr[u] = weights +
               static_cast<std::size_t>(f_live[u] ? r : (m_i - 1)) * row_bytes;
    f_header[u] = make_uint4(0u, 0u, 0u, 0u);
  }
  // The next stage's weights and activations, fetched one stage ahead. The
  // (scale, bias) pair is derived from the raw header word only when the
  // stage is committed, so nothing waits on the loads before the compute.
  uint4 f_codes[kWaveRowTiles];
  uint4 f_codes_hi[kWaveRowTiles];  ///< Q8_0: the block's second 16 codes
  uint4 f_qh[kWaveRowTiles][2];     ///< Q5_K: the superblock's high bits
  std::uint32_t f_high[kWaveRowTiles];
  std::uint32_t f_dm[kWaveRowTiles];  ///< Q5_1: d | m; Q8_0: d; IQ4_XS: d | scales_h
  std::uint32_t f_scales_l[kWaveRowTiles];  ///< IQ4_XS: scales_l[0..3]
  constexpr int kActFetch = BN <= 64 ? 2 : 4;
  uint4 a_data[kActFetch];

  // Activation fetch: BN tokens x (BK * 64) bytes per stage in 16-byte
  // chunks, eight per token; each thread fetches consecutive 256-chunk
  // strides, up to four for a 128-token tile.
  constexpr int kActChunks = BN * BK * 4;
  static_assert(kActChunks <= kActFetch * 256);
  const __half* a_src[kActFetch];
#pragma unroll
  for (int i = 0; i < kActFetch; ++i) {
    const int chunk = tid + (i * 256);
    const int t = chunk / (BK * 4);
    const int sub = chunk % (BK * 4);
    const int c_row = t_local + t;
    const std::int32_t src = (chunk < kActChunks && c_row < bucket_rows)
                                 ? (rows_in ? rows_in[bucket_begin + c_row] : (bucket_begin + c_row))
                                 : -1;
    a_src[i] = src >= 0 ? x + (static_cast<std::size_t>(src) * k) + (sub * 8)
                        : nullptr;
  }

  const auto swizzle = [](int row, int c) {
    return (row * kChunks) +
           (c ^ (kChunks == 4 ? ((row >> 1) & 3) : ((row >> 2) & 1)));
  };

  const auto fetch_stage = [&](int kb0) {
#pragma unroll
    for (int u = 0; u < kWaveRowTiles; ++u) {
      if constexpr (kQ50) {
        // block_q5_0 is 22 bytes (d, qh[4], qs[16]), so the loads are 2-byte aligned
        const auto* blk = f_ptr[u] + ((kb0 + f_c) * 22);
        f_dm[u] = *reinterpret_cast<const std::uint16_t*>(blk);
        __builtin_memcpy(&f_high[u], blk + 2, 4);
        __builtin_memcpy(&f_codes[u], blk + 6, 16);
      } else if constexpr (kQ5) {
        const int kb = kb0 + f_c;
        const auto* words = reinterpret_cast<const uint2*>(f_ptr[u]) + (kb * 3);
        const uint2 w0 = words[0];
        const uint2 w1 = words[1];
        const uint2 w2 = words[2];
        f_codes[u] = make_uint4(w1.x, w1.y, w2.x, w2.y);
        f_high[u] = w0.y;
        f_dm[u] = w0.x;
      } else if constexpr (kQ8) {
        // block_q8_0 is 34 bytes, so the code loads are 2-byte aligned.
        const auto* blk = f_ptr[u] + ((kb0 + f_c) * 34);
        f_dm[u] = *reinterpret_cast<const std::uint16_t*>(blk);
        __builtin_memcpy(&f_codes[u], blk + 2, 16);
        __builtin_memcpy(&f_codes_hi[u], blk + 18, 16);
      } else if constexpr (kIQ4XS) {
        // block_iq4_xs is 136 bytes: d | scales_h, scales_l[4], then the 8 sub-block chunks; the
        // stage's thread f_c takes sub-block (kb0 % 8) + f_c, whose 16 qs bytes sit at 8 + 16 * sb32.
        // The header covers all four stages of the superblock, so load it only on the first stage.
        const int block = kb0 / 8;
        const int sb32 = (kb0 % 8) + f_c;
        const std::uint8_t* bp = f_ptr[u] + block * kIQ4XSBlockBytes;
        if (kb0 % 8 == 0) {
          const uint2 h = *reinterpret_cast<const uint2*>(bp);
          f_dm[u] = h.x;            // low 16 bits: d, high 16 bits: scales_h
          f_scales_l[u] = h.y;
        }
        const uint2* w2 = reinterpret_cast<const uint2*>(bp);
        const uint2 c0 = w2[1 + 2 * sb32];
        const uint2 c1 = w2[2 + 2 * sb32];
        f_codes[u] = make_uint4(c0.x, c0.y, c1.x, c1.y);
      } else {
        constexpr int kBlockChunks = kQ5K ? 11 : 9;
        constexpr int kCodeChunk = kQ5K ? 3 : 1;
        const int block = kb0 / 8;
        const auto* blk =
            reinterpret_cast<const uint4*>(f_ptr[u]) + (block * kBlockChunks);
        // The K sweep enters a new superblock every eight Q8-sized blocks.
        if (kb0 % 8 == 0) {
          f_header[u] = blk[0];
          if constexpr (kQ5K) {
            f_qh[u][0] = blk[1];
            f_qh[u][1] = blk[2];
          }
        }
        const int sb32 = (kb0 % 8) + f_c;
        f_codes[u] = blk[kCodeChunk + (sb32 / 2) * 2 + f_c];
        if constexpr (kQ5K) {
          // Bit sb32 of the 32 high-bit bytes, packed as the Q5_1 word.
          const std::uint32_t qh[8] = {f_qh[u][0].x, f_qh[u][0].y, f_qh[u][0].z,
                                       f_qh[u][0].w, f_qh[u][1].x, f_qh[u][1].y,
                                       f_qh[u][1].z, f_qh[u][1].w};
          std::uint32_t high = 0;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            high |= GatherBit(qh[i], sb32) << (4 * i);
          }
          f_high[u] = high;
        }
      }
    }
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
      a_data[i] = a_src[i] != nullptr
                      ? *reinterpret_cast<const uint4*>(a_src[i] + (kb0 * 32))
                      : make_uint4(0u, 0u, 0u, 0u);
    }
  };

  const auto commit_stage = [&](int kb0) {
    const int sb32 = (kb0 % 8) + f_c;
#pragma unroll
    for (int u = 0; u < kWaveRowTiles; ++u) {
      const int row = (tid >> 1) + (u * 128);
      std::uint32_t scale_bias = 0;
      if constexpr (kQ8) {
        s_codes[swizzle(row, 2 * f_c)] = f_codes[u];
        s_codes[swizzle(row, (2 * f_c) + 1)] = f_codes_hi[u];
        scale_bias = f_live[u] ? f_dm[u] : 0U;  // half2 (d, 0)
      } else {
        s_codes[swizzle(row, f_c)] = f_codes[u];
      }
      if constexpr (kQ5K) {
        s_high[(f_c * BM) + row] = f_high[u];
      }
      if constexpr (kQ8) {
      } else if constexpr (kQ5) {
        s_high[(f_c * BM) + row] = f_high[u];
        const __half2 dm = __builtin_bit_cast(__half2, f_dm[u]);
        const float d = f_live[u] ? __low2float(dm) : 0.0F;
        // q5_0: w = (q - 16) d, i.e. bias -16 d (exact in half: a power-of-two multiple)
        const float mn = !f_live[u] ? 0.0F : kQ50 ? -16.0F * d : __high2float(dm);
        scale_bias =
            __builtin_bit_cast(std::uint32_t, __floats2half2_rn(d, mn));
      } else if constexpr (kIQ4XS) {
        // 6-bit sub-block scale with a -32 bias: scales_l[sb32/2] byte, low (even sb32) or high (odd)
        // nibble, plus the 2 high bits at scales_h[2*sb32..+1].
        const std::uint32_t ls_l = (f_scales_l[u] >> (8 * (sb32 >> 1) + 4 * (sb32 & 1))) & 0xFU;
        const std::uint32_t ls_h = (f_dm[u] >> (16 + 2 * sb32)) & 0x3U;
        const int ls = static_cast<int>(ls_l | (ls_h << 4)) - 32;
        const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(f_dm[u] & 0xFFFFU)));
        const float scale = f_live[u] ? d * static_cast<float>(ls) : 0.0F;
        scale_bias = __builtin_bit_cast(std::uint32_t, __floats2half2_rn(scale, scale));
      } else {
        std::uint32_t sc = 0;
        std::uint32_t mn = 0;
        if (sb32 < 4) {
          sc = HeaderByte(f_header[u], 4 + sb32) & 0x3FU;
          mn = HeaderByte(f_header[u], 8 + sb32) & 0x3FU;
        } else {
          sc = (HeaderByte(f_header[u], 8 + sb32) & 0x0FU) |
               ((HeaderByte(f_header[u], sb32) >> 6U) << 4U);
          mn = (HeaderByte(f_header[u], 8 + sb32) >> 4U) |
               ((HeaderByte(f_header[u], 4 + sb32) >> 6U) << 4U);
        }
        const __half2 dm = __builtin_bit_cast(__half2, f_header[u].x);
        const float scale =
            f_live[u] ? __low2float(dm) * static_cast<float>(sc) : 0.0F;
        const float offset =
            f_live[u] ? __high2float(dm) * static_cast<float>(mn) : 0.0F;
        scale_bias = __builtin_bit_cast(std::uint32_t,
                                        __floats2half2_rn(scale, -offset));
      }
      s_scale[(f_c * BM) + row] = scale_bias;
    }
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
      const int chunk = tid + (i * 256);
      if (chunk < kActChunks) {
        const int t = chunk / (BK * 4);
        const int sub = chunk % (BK * 4);
        s_act[(sub * kActStride) + t] = a_data[i];
      }
    }
  };

  v8f acc[kWaveRowTiles][kTokTiles];
#pragma unroll
  for (int u = 0; u < kWaveRowTiles; ++u) {
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
      acc[u][j] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    }
  }

  const __half2 magic =
      __floats2half2_rn(kQ8 ? -1152.0F : -1024.0F, kQ8 ? -1152.0F : -1024.0F);
  const auto compute_stage = [&]() {
    uint4 raw[kWaveRowTiles][BK];
    if constexpr (!kQ8) {
#pragma unroll
      for (int u = 0; u < kWaveRowTiles; ++u) {
        const int row = (wave_id * 16) + (u * 128) + sub_lane;
#pragma unroll
        for (int c = 0; c < BK; ++c) {
          raw[u][c] = s_codes[swizzle(row, c)];
        }
      }
    }
#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      MmidFrag a_lo[kWaveRowTiles];
      MmidFrag a_hi[kWaveRowTiles];
#pragma unroll
      for (int u = 0; u < kWaveRowTiles; ++u) {
        const int row = (wave_id * 16) + (u * 128) + sub_lane;
        const __half2 sb =
            __builtin_bit_cast(__half2, s_scale[(kb * BM) + row]);
        const __half2 scale2 = __low2half2(sb);
        const __half2 bias2 = __high2half2(sb);
        std::uint32_t nib[8];
#ifdef RDNA4
        if constexpr (kQ8) {
          // Q8_0: the block's 32 signed bytes are chunks 2 kb and 2 kb + 1; the lane's
          // half-wave takes words 2 half_id, 2 half_id + 1 of either chunk.
          const uint4 c0 = s_codes[swizzle(row, 2 * kb)];
          const uint4 c1 = s_codes[swizzle(row, (2 * kb) + 1)];
          nib[0] = (half_id ? c0.z : c0.x) ^ 0x80808080U;
          nib[1] = (half_id ? c0.w : c0.y) ^ 0x80808080U;
          nib[4] = (half_id ? c1.z : c1.x) ^ 0x80808080U;
          nib[5] = (half_id ? c1.w : c1.y) ^ 0x80808080U;
        } else if constexpr (kQ5) {
          // Q5_1: K block kb's 16 bytes hold elements 0-15 in the low nibbles and 16-31 in
          // the high; the high-bit word is indexed by the lane's element offset.
          const uint4 r = raw[u][kb];
          const std::uint32_t l0 = half_id ? r.z : r.x;
          const std::uint32_t l1 = half_id ? r.w : r.y;
          const std::uint32_t hi = s_high[(kb * BM) + row] >> (8 * half_id);
          nib[0] = (l0 & 0x0F0F0F0FU) | SpreadHighBits(hi & 0xFU);
          nib[1] = (l1 & 0x0F0F0F0FU) | SpreadHighBits((hi >> 4) & 0xFU);
          nib[4] = ((l0 >> 4U) & 0x0F0F0F0FU) | SpreadHighBits((hi >> 16) & 0xFU);
          nib[5] = ((l1 >> 4U) & 0x0F0F0F0FU) | SpreadHighBits((hi >> 20) & 0xFU);
        } else if constexpr (kIQ4XS) {
          // IQ4_XS: byte j of the sub-block chunk holds element j (low) and j + 16 (high)
          const uint4 r = raw[u][kb];
          const std::uint32_t l0 = half_id ? r.z : r.x;
          const std::uint32_t l1 = half_id ? r.w : r.y;
          nib[0] = l0 & 0x0F0F0F0FU;
          nib[1] = l1 & 0x0F0F0F0FU;
          nib[4] = (l0 >> 4U) & 0x0F0F0F0FU;
          nib[5] = (l1 >> 4U) & 0x0F0F0F0FU;
        } else {
          // Q4_K / Q5_K: the low (kb = 0) or high (kb = 1) nibbles of chunk 0 hold
          // elements 0-15 of the stage, chunk 1 elements 16-31; the high-bit word
          // covers the whole 32-element sub-block.
          const unsigned shift = 4U * static_cast<unsigned>(kb);
          const std::uint32_t l0 = half_id ? raw[u][0].z : raw[u][0].x;
          const std::uint32_t l1 = half_id ? raw[u][0].w : raw[u][0].y;
          const std::uint32_t h0 = half_id ? raw[u][1].z : raw[u][1].x;
          const std::uint32_t h1 = half_id ? raw[u][1].w : raw[u][1].y;
          nib[0] = (l0 >> shift) & 0x0F0F0F0FU;
          nib[1] = (l1 >> shift) & 0x0F0F0F0FU;
          nib[4] = (h0 >> shift) & 0x0F0F0F0FU;
          nib[5] = (h1 >> shift) & 0x0F0F0F0FU;
          if constexpr (kQ5K) {
            const std::uint32_t hi = s_high[(kb * BM) + row] >> (8 * half_id);
            nib[0] |= SpreadHighBits(hi & 0xFU);
            nib[1] |= SpreadHighBits((hi >> 4) & 0xFU);
            nib[4] |= SpreadHighBits((hi >> 16) & 0xFU);
            nib[5] |= SpreadHighBits((hi >> 20) & 0xFU);
          }
        }
        if constexpr (kIQ4XS) {
          __half2 h[8];
          KvQuads(nib[0], kv_lds, scale2, h[0], h[1]);
          KvQuads(nib[1], kv_lds, scale2, h[2], h[3]);
          KvQuads(nib[4], kv_lds, scale2, h[4], h[5]);
          KvQuads(nib[5], kv_lds, scale2, h[6], h[7]);
          __builtin_memcpy(&a_lo[u], &h[0], 16);
          __builtin_memcpy(&a_hi[u], &h[4], 16);
        } else {
          __half2 h[8];
          CodesToHalves(nib[0], magic, scale2, bias2, h[0], h[1]);
          CodesToHalves(nib[1], magic, scale2, bias2, h[2], h[3]);
          CodesToHalves(nib[4], magic, scale2, bias2, h[4], h[5]);
          CodesToHalves(nib[5], magic, scale2, bias2, h[6], h[7]);
          __builtin_memcpy(&a_lo[u], &h[0], 16);
          __builtin_memcpy(&a_hi[u], &h[4], 16);
        }
#else
        if constexpr (kQ8) {
          // Q8_0: the block's 32 signed bytes are chunks 2 kb and 2 kb + 1;
          // flipping the sign bit carries q + 128, which the 1152 magic
          // takes back out.
          const uint4 c0 = s_codes[swizzle(row, 2 * kb)];
          const uint4 c1 = s_codes[swizzle(row, (2 * kb) + 1)];
          const std::uint32_t words[8] = {c0.x, c0.y, c0.z, c0.w,
                                          c1.x, c1.y, c1.z, c1.w};
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            nib[i] = words[i] ^ 0x80808080U;
          }
        } else if constexpr (kQ5) {
          // Q5_1: K block kb's 16 bytes are chunk kb; elements 0-15 take
          // the low nibbles, 16-31 the high, plus bit j of the high-bit
          // word.
          const uint4 r = raw[u][kb];
          const std::uint32_t high = s_high[(kb * BM) + row];
          const std::uint32_t words[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            nib[i] = (words[i] & 0x0F0F0F0FU) |
                     SpreadHighBits((high >> (4 * i)) & 0xFU);
            nib[4 + i] = ((words[i] >> 4U) & 0x0F0F0F0FU) |
                         SpreadHighBits((high >> (16 + 4 * i)) & 0xFU);
          }
        } else if constexpr (kIQ4XS) {
          // IQ4_XS: K block kb's 16 bytes are chunk kb; elements 0-15 are the low nibbles,
          // 16-31 the high (the same layout as Q5_1 without the fifth bit)
          const uint4 r = raw[u][kb];
          const std::uint32_t words[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            nib[i] = words[i] & 0x0F0F0F0FU;
            nib[4 + i] = (words[i] >> 4U) & 0x0F0F0F0FU;
          }
        } else {
          // Q4_K / Q5_K: elements 0-15 of K block kb0 + kb are the low
          // (kb = 0) or high (kb = 1) nibbles of chunk 0, elements 16-31
          // of chunk 1; Q5_K adds bit j of the staged high-bit word.
          const unsigned shift = 4U * static_cast<unsigned>(kb);
          const std::uint32_t words[8] = {raw[u][0].x, raw[u][0].y, raw[u][0].z,
                                          raw[u][0].w, raw[u][1].x, raw[u][1].y,
                                          raw[u][1].z, raw[u][1].w};
          const std::uint32_t high = kQ5K ? s_high[(kb * BM) + row] : 0U;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            nib[i] = (words[i] >> shift) & 0x0F0F0F0FU;
            if constexpr (kQ5K) {
              nib[i] |= SpreadHighBits((high >> (4 * i)) & 0xFU);
            }
          }
        }
        if constexpr (kIQ4XS) {
          __half2 h[16];
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            KvQuads(nib[i], kv_lds, scale2, h[2 * i], h[2 * i + 1]);
          }
          __builtin_memcpy(&a_lo[u], &h[0], 32);
          __builtin_memcpy(&a_hi[u], &h[8], 32);
        } else {
          __half2 h[16];
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            CodesToHalves(nib[i], magic, scale2, bias2, h[2 * i], h[2 * i + 1]);
          }
          __builtin_memcpy(&a_lo[u], &h[0], 32);
          __builtin_memcpy(&a_hi[u], &h[8], 32);
        }
#endif
      }
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
        if constexpr (kPair || BN >= 48) {
          // Keep one token tile's LDS fragments live at a time. Hoisting
          // all tiles spills registers and defeats the wider tile's
          // reuse of each weight decode. This is a compiler barrier only.
          asm volatile("" ::: "memory");
        }
        // A short expert bucket has no output in the remaining token
        // tiles, so omit their WMMA work.
        if constexpr (BN >= 48 && kTokTiles > 1) {
          if (j >= live_tok_tiles)
            continue;
        }
        const uint4* frag =
            s_act + ((kb * 4) * kActStride) + (j * 16) + sub_lane;
        uint4 b[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          b[q] = frag[q * kActStride];
        }
        MmidFrag b_lo;
        MmidFrag b_hi;
#ifdef RDNA4
        const uint4 bl = half_id ? b[1] : b[0];
        const uint4 bh = half_id ? b[3] : b[2];
        __builtin_memcpy(&b_lo, &bl, 16);
        __builtin_memcpy(&b_hi, &bh, 16);
#else
        __builtin_memcpy(&b_lo, &b[0], 32);
        __builtin_memcpy(&b_hi, &b[2], 32);
#endif
#pragma unroll
        for (int u = 0; u < kWaveRowTiles; ++u) {
          acc[u][j] = Wmma(a_lo[u], b_lo, acc[u][j]);
          acc[u][j] = Wmma(a_hi[u], b_hi, acc[u][j]);
        }
      }
    }
  };

  fetch_stage(0);
  for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
    commit_stage(kb0);
    __syncthreads();
    if (kb0 + BK < num_kb) {
      fetch_stage(kb0 + BK);
    }
    compute_stage();
    __syncthreads();
  }

  if constexpr (kPair) {
    // Four waves compute gate rows and four compute the matching up rows.
    // Pair them in the existing LDS allocation, keeping the K accumulation
    // order and avoiding the gate's F32 write/read between projections.
    // Two padding floats keep the accumulator scatter off repeated banks.
    constexpr unsigned stride = 18;
    constexpr unsigned plane = 16 * stride;
    static_assert(8 * plane * sizeof(float) <= kLdsBytes);
    float* base = reinterpret_cast<float*>(lds);
    float* scratch = base + wave_id * plane;
    __shared__ int ep_dst[16];
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
      if (j >= live_tok_tiles) {
        break;
      }
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        scratch[sub_lane * stride + MmidAccRow(l, half_id)] = acc[0][j][l];
      }
      if (tid < 16) {
        const int t = t_local + j * 16 + tid;
        ep_dst[tid] = t < bucket_rows ? (rows_out ? rows_out[bucket_begin + t] : (bucket_begin + t)) : -1;
      }
      __syncthreads();
#pragma unroll
      for (int unit = 0; unit < 2; ++unit) {
        const int flat = (unit * 256 + tid) * 2;
        const int tr = flat / kRows;
        const int r = flat % kRows;
        const int dst = ep_dst[tr];
        if (dst >= 0 && r_block + r < m_i) {
          const int idx = (r / 16) * plane + tr * stride + r % 16;
          // Preserve the separate projection epilogue's F32 evaluation
          // order before narrowing. Fast-math can otherwise regroup the
          // products and change an F16 rounding tie.
          __half values[2];
#pragma unroll
          for (int v = 0; v < 2; ++v) {
            float gate = base[idx + v];
            float up = base[idx + v + 4 * plane];
            if (glu_limit > 0.0f) {  // GGML_GLU_OP_SWIGLU_CLAMP: silu(min(gate, limit)) * clamp(up, -limit, limit)
              gate = fminf(gate, glu_limit);
              up = fmaxf(fminf(up, glu_limit), -glu_limit);
            }
            float product = up * gate;
            asm volatile("" : "+v"(product));
            float value = product * SigmoidF(gate);
            asm volatile("" : "+v"(value));
            values[v] = __float2half(f16_sat(value));
          }
          const auto offset = static_cast<std::size_t>(dst) * m + r_block + r;
          if (m % 2 == 0 && r_block + r + 1 < m_i) {
            *reinterpret_cast<__half2*>(out_half + offset) =
                __halves2half2(values[0], values[1]);
          } else {
            out_half[offset] = values[0];
            if (r_block + r + 1 < m_i)
              out_half[offset + 1] = values[1];
          }
        }
      }
      __syncthreads();
    }
    return;
  }

  // One wave writes a complete 128-byte line of output (F16 or F32, including fused weighted atomicAdd reduction).
  // Padding the shared row by two floats also makes the accumulator scatter conflict-free.
  // Narrow buckets keep the lighter wave-local epilogue below.
  if constexpr (BN >= 48) {
    static_assert(kLdsBytes >= 16 * (BM + 2) * sizeof(float));
    constexpr unsigned stride = BM + 2;
    float* scratch = reinterpret_cast<float*>(lds);
    __shared__ int   ep_dst[16];
    __shared__ int   ep_tok[16];
    __shared__ float ep_rw[16];
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
      if (j >= live_tok_tiles) {
        break;
      }
#pragma unroll
      for (int u = 0; u < kWaveRowTiles; ++u) {
#pragma unroll
        for (int l = 0; l < 8; ++l)
          scratch[sub_lane * stride + wave_id * 16 + u * 128 +
                  MmidAccRow(l, half_id)] = acc[u][j][l];
      }
      if (tid < 16) {
        const unsigned t = t_local + j * 16 + tid;
        int dst = -1, tok = -1;
        float rw = 0.0f;
        if (t < unsigned(bucket_rows)) {
          dst = rows_out ? rows_out[bucket_begin + t] : int(bucket_begin + t);
          if (reduce_weights != nullptr && dst >= 0) {
            tok = rows_tok[bucket_begin + t];
            rw  = reduce_weights[dst];
          }
        }
        ep_dst[tid] = dst;
        ep_tok[tid] = tok;
        ep_rw[tid]  = rw;
      }
      __syncthreads();
      if (out_half != nullptr) {
#pragma unroll
        for (int round = 0; round < 16 * BM / (256 * 2); ++round) {
          const unsigned flat = (round * 256 + tid) * 2;
          const unsigned tr = flat / BM, row = flat % BM;
          const unsigned r = r_block + row;
          const int dst = ep_dst[tr];
          if (dst >= 0 && r < m) {
            float2 v =
                *reinterpret_cast<const float2*>(scratch + tr * stride + row);
            const size_t o = size_t(dst) * m + r;
            if (swiglu_gate != nullptr) {
              v.x *= SiluF(swiglu_gate[o]);
              if (r + 1 < m)
                v.y *= SiluF(swiglu_gate[o + 1]);
            }
            if (m % 2 == 0 && r + 1 < m)
              *reinterpret_cast<__half2*>(out_half + o) =
                  __floats2half2_rn(f16_sat(v.x), f16_sat(v.y));
            else {
              out_half[o] = __float2half(f16_sat(v.x));
              if (r + 1 < m)
                out_half[o + 1] = __float2half(f16_sat(v.y));
            }
          }
        }
      } else if (reduce_weights != nullptr) {
        // Fused MoE weighted reduction: 32 consecutive lanes atomically accumulate a full 128-byte line of one token
#pragma unroll
        for (int round = 0; round < 16 * BM / (256 * 2); ++round) {
          const unsigned flat = (round * 256 + tid) * 2;
          const unsigned tr = flat / BM, row = flat % BM;
          const unsigned r = r_block + row;
          const int tok = ep_tok[tr];
          if (tok >= 0 && r < m) {
            const float rw = ep_rw[tr];
            const float2 v = *reinterpret_cast<const float2*>(scratch + tr * stride + row);
            const size_t o = size_t(tok) * m + r;
            atomicAdd(out + o, v.x * rw);
            if (r + 1 < m) {
              atomicAdd(out + o + 1, v.y * rw);
            }
          }
        }
      } else {
        // Coalesced 128-byte F32 scatter (float2 per thread = 256 bytes/warp)
#pragma unroll
        for (int round = 0; round < 16 * BM / (256 * 2); ++round) {
          const unsigned flat = (round * 256 + tid) * 2;
          const unsigned tr = flat / BM, row = flat % BM;
          const unsigned r = r_block + row;
          const int dst = ep_dst[tr];
          if (dst >= 0 && r < m) {
            const float2 v =
                *reinterpret_cast<const float2*>(scratch + tr * stride + row);
            const size_t o = size_t(dst) * m + r;
            if (m % 2 == 0 && r + 1 < m) {
              *reinterpret_cast<float2*>(out + o) = v;
            } else {
              out[o] = v.x;
              if (r + 1 < m) {
                out[o + 1] = v.y;
              }
            }
          }
        }
      }
      __syncthreads();
    }
    return;
  }
  // Transpose each 16x16 tile through LDS, then scatter the 16 rows of each
  // token to its output row.
  float* tile_scratch = reinterpret_cast<float*>(lds) + (wave_id * 256);
#pragma unroll
  for (int u = 0; u < kWaveRowTiles; ++u) {
    const int r0 = r_block + (wave_id * 16) + (u * 128);
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
      if (j >= live_tok_tiles) {
        break;
      }
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        tile_scratch[(sub_lane * 16) + MmidAccRow(l, half_id)] = acc[u][j][l];
      }
      __builtin_amdgcn_wave_barrier();
      const int t0 = t_local + (j * 16);
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const int flat = (s * 32) + lane_id;
        const int t = t0 + (flat >> 4);
        const int r = r0 + (flat & 15);
        if (t < bucket_rows && r < m_i) {
          const std::int32_t dst = rows_out ? rows_out[bucket_begin + t] : (bucket_begin + t);
          if (dst >= 0) {
            float v = tile_scratch[flat];
            if (out_half != nullptr) {
              const std::size_t o = (static_cast<std::size_t>(dst) * m) +
                                    static_cast<std::size_t>(r);
              out_half[o] = __float2half(f16_sat(
                  swiglu_gate != nullptr ? v * SiluF(swiglu_gate[o]) : v));
            } else if (reduce_weights != nullptr) {
              const std::int32_t tok = rows_tok[bucket_begin + t];
              if (tok >= 0) {
                atomicAdd(out + (static_cast<std::size_t>(tok) * m) + static_cast<std::size_t>(r),
                          v * reduce_weights[dst]);
              }
            } else {
              const std::size_t o = (static_cast<std::size_t>(dst) * m) +
                                    static_cast<std::size_t>(r);
              out[o] = v;
            }
          }
        }
      }
      __builtin_amdgcn_wave_barrier();
    }
  }
}
#else
template<WeightType kType, int BM, int BN, int BK, bool kPair = false>
__launch_bounds__(256) __global__
    void RoutedF16GEMMKernel(const void* __restrict__, const __half* __restrict__, const std::int32_t* __restrict__,
                             const std::int32_t* __restrict__, const std::int32_t* __restrict__, const std::int32_t* __restrict__,
                             const float* __restrict__, float* __restrict__, __half* __restrict__, std::size_t, std::size_t,
                             const void* __restrict__, const std::int32_t* __restrict__ = nullptr,
                             const float* __restrict__ = nullptr, const float = 0.0f) { NO_DEVICE_CODE; }
#endif


// Tile list for BN-token tiles: one block, one thread per expert, 2-barrier warp-shuffle prefix sum in LDS.
// Unused slots up to cap get -1. Caller guarantees n_experts <= 1024 (mmid_f16_check).
template <int BN>
__global__ void mmid_f16_tile_list(const int32_t * __restrict__ bounds, const int n_experts, int32_t * __restrict__ tiles,
                                   const int cap) {
  constexpr int NTHR   = 1024;
  constexpr int NWARPS = NTHR / WARP_SIZE;
  __shared__ int offs[1025];
  __shared__ int wsum[NWARPS];
  const int tid  = threadIdx.x;
  const int warp = tid / WARP_SIZE;
  const int lane = tid % WARP_SIZE;
  const int v    = tid < n_experts ? (bounds[tid + 1] - bounds[tid] + BN - 1) / BN : 0;
  const int inc  = warp_prefix_inclusive_sum<int>(v);
  if (lane == WARP_SIZE - 1) {
    wsum[warp] = inc;
  }
  __syncthreads();
  if (warp == 0) {
    const int w  = lane < NWARPS ? wsum[lane] : 0;
    const int ws = warp_prefix_inclusive_sum<int>(w);
    if (lane < NWARPS) {
      wsum[lane] = ws;
    }
  }
  __syncthreads();
  const int excl = (warp > 0 ? wsum[warp - 1] : 0) + inc - v;
  if (tid < n_experts) {
    offs[tid] = excl;
  }
  if (tid == n_experts - 1) {
    offs[n_experts] = excl + v;
  }
  __syncthreads();
  if (tid < n_experts) {
    for (int j = offs[tid]; j < offs[tid + 1]; ++j) {
      tiles[j] = tid | ((j - offs[tid]) << 16);
    }
  }
  for (int j = offs[n_experts] + tid; j < cap; j += NTHR) {
    tiles[j] = -1;
  }
}

// src1 rows (ne10 floats, row stride nb11 bytes, token stride nb12) -> contiguous F16 rows [ne12 * ne11][ne10]
__global__ void mmid_f16_convert_src1(const char * __restrict__ src1, __half * __restrict__ dst, const int64_t ne10,
                                      const int64_t ne11, const size_t nb11, const size_t nb12) {
  const int64_t row = blockIdx.x;
  const int64_t i11 = row % ne11, i12 = row / ne11;
  const float * x = (const float *) (src1 + i12*nb12 + i11*nb11);
  __half * y = dst + row*ne10;
  for (int64_t i = threadIdx.x; i < ne10; i += blockDim.x) {
    y[i] = __float2half(f16_sat(x[i]));
  }
}

template <WeightType kType, int BN>
static void mmid_f16_launch_pair(const void * w_gate, const void * w_up, const __half * x, const int32_t * tiles, int n_tiles,
                                 const int32_t * bounds, const int32_t * rows_in, const int32_t * rows_out, __half * out_half,
                                 size_t m, size_t k, cudaStream_t stream, float glu_limit) {
  constexpr int kBM = 128;   // 64 gate rows + the 64 matching up rows per block
  constexpr int kBK = 2;
  const dim3 grid((unsigned) ((m + kBM / 2 - 1) / (kBM / 2)), (unsigned) n_tiles);
  RoutedF16GEMMKernel<kType, kBM, BN, kBK, true><<<grid, kThreads, 0, stream>>>(
      w_gate, x, tiles, bounds, rows_in, rows_out, nullptr, nullptr, out_half, m, k, w_up, nullptr, nullptr, glu_limit);
}

template <WeightType kType, int BN>
static void mmid_f16_launch(const void * w, const __half * x, const int32_t * tiles, int n_tiles, const int32_t * bounds,
                            const int32_t * rows_in, const int32_t * rows_out, float * out, size_t m, size_t k,
                            cudaStream_t stream, const int32_t * rows_tok = nullptr, const float * reduce_weights = nullptr) {
  constexpr int kBM = 128;
  constexpr int kBK = 2;
  const dim3 grid((unsigned) ((m + kBM - 1) / kBM), (unsigned) n_tiles);
  RoutedF16GEMMKernel<kType, kBM, BN, kBK><<<grid, kThreads, 0, stream>>>(
      w, x, tiles, bounds, rows_in, rows_out, nullptr, out, nullptr, m, k, nullptr, rows_tok, reduce_weights);
}

static int mmid_f16_choose_bn(const int64_t mean, WeightType type) {
  // GGML_CUDA_MMID_F16_BN: override token tile width (16, 48, 80, 112) for tuning/A/B
  static const int bn_env = (int) ggml_env_int("GGML_CUDA_MMID_F16_BN", 0);
  if (bn_env == 16 || bn_env == 48 || bn_env == 80 || bn_env == 112) {
    return bn_env;
  }
  // IQ4_XS's codebook lookups make the smaller tile's higher occupancy win at the model's 64-row buckets
  if (type == WeightType::kIQ4_XS) {
    return 80;
  }
  // A tile refetches its whole weight block. Use the widest tile so a
  // bucket that spans several token tiles does not stream the block again.
  return 112;
}

} // namespace

// GGML_CUDA_MMID_F16: unset / 1 = f16 WMMA for every eligible RDNA3 shape, 0 = off (MMQ)
static int ggml_cuda_mmid_f16_mode() {
  static const int mode = getenv("GGML_CUDA_MMID_F16") ? (ggml_env_flag("GGML_CUDA_MMID_F16", false) ? 1 : 0) : 1;
  return mode;
}

bool ggml_cuda_mmid_f16_enabled() {
  return ggml_cuda_mmid_f16_mode() != 0;
}

static bool mmid_f16_check(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                           const ggml_tensor * ids, const ggml_tensor * dst, WeightType & type) {
  if (!ggml_cuda_mmid_f16_enabled()) {
    return false;
  }
  const int cc = ggml_cuda_info().devices[ctx.device].cc;
  if (!(GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc))) {
    return false;
  }
  switch (src0->type) {
    case GGML_TYPE_Q4_K: type = WeightType::kQ4_K; break;
    case GGML_TYPE_Q5_K: type = WeightType::kQ5_K; break;
    case GGML_TYPE_Q5_0: type = WeightType::kQ5_0; break;
    case GGML_TYPE_Q5_1: type = WeightType::kQ5_1; break;
    case GGML_TYPE_Q8_0: type = WeightType::kQ8_0; break;
    case GGML_TYPE_IQ4_XS: type = WeightType::kIQ4_XS; break;
    default: return false;
  }
  // IQ4_XS uses a codebook. The fused gate/up and f16 path make the whole
  // block faster on both devices, so keep this path for every tile width.
  const int64_t k = src0->ne[0], m = src0->ne[1], n_experts = src0->ne[2];
  const int64_t block_elems = (type == WeightType::kQ4_K || type == WeightType::kQ5_K ||
                               type == WeightType::kIQ4_XS) ? 256 : 64;
  const int64_t n_used = ids->ne[0], n_tokens = ids->ne[1];
  static const int64_t min_tokens = ggml_env_int("GGML_CUDA_MMID_F16_MIN", 64);
  if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || k % block_elems != 0 || n_tokens < min_tokens ||
      n_experts > 1024 || src1->ne[0] != k || src1->nb[0] != sizeof(float) || src1->ne[3] != 1 ||
      !ggml_is_contiguous(src0) || !ggml_is_contiguous(dst) || dst->ne[0] != m || dst->ne[1] != n_used ||
      ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t)) {
    return false;
  }
  const int64_t n_rows = n_used*n_tokens;
  // auto: measured on gfx1151 (test-backend-ops perf, one call over all experts) - faster than MMQ for Qwen3.8's
  // small experts (640 x 2560, 512 experts, 10 used) once experts see ~40+ tokens on average (q4_K -16% at 2048 tokens,
  // -19% at 4096), slower for GLM-5.3's 2048 x 4096 experts at every width it uses (q4_K +15-35%, q5_K +30%) - so only
  // small expert matrices, q4_K / q5_0 / q5_1 / q8_0, and >= 40 rows per expert
  if (ggml_cuda_mmid_f16_mode() < 0) {
    const bool small  = k*m <= (int64_t) 4*1024*1024;
    const bool typeok = type == WeightType::kQ4_K || type == WeightType::kQ5_0 || type == WeightType::kQ5_1 || type == WeightType::kQ8_0;
    if (!GGML_CUDA_CC_IS_RDNA3_5(cc) || !small || !typeok || n_rows < 40*n_experts) {
      return false;
    }
  }

  return true;
}

bool ggml_cuda_mmid_f16_takes(ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
  WeightType type;
  return node->op == GGML_OP_MUL_MAT_ID && mmid_f16_check(ctx, node->src[0], node->src[1], node->src[2], node, type);
}

bool ggml_cuda_mmid_f16(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                        const ggml_tensor * ids, ggml_tensor * dst) {
  WeightType type;
  if (!mmid_f16_check(ctx, src0, src1, ids, dst, type)) {
    return false;
  }
  cudaStream_t stream = ctx.stream();
  const int64_t k = src0->ne[0], m = src0->ne[1], n_experts = src0->ne[2];
  const int64_t n_used = ids->ne[0], n_tokens = ids->ne[1];
  const int64_t ne11 = src1->ne[1], ne12 = src1->ne[2];
  const int64_t n_rows = n_used*n_tokens;
  ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), n_rows);
  ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), n_rows);
  ggml_cuda_pool_alloc<int32_t> bounds(ctx.pool(), n_experts + 1);

  // the producer may have written this f16 copy already (hc.cu f16 side copies: the hc mix epilogue), the same conversion
  // (allocated last: the pool frees in reverse order)
  ggml_cuda_pool_alloc<__half>  x16(ctx.pool());
  const __half * x16p = ggml_is_contiguous(src1) ? ggml_cuda_f16_side_find(ctx, src1) : nullptr;
  if (x16p == nullptr) {
    x16.alloc(ne11*ne12*k);
    mmid_f16_convert_src1<<<(unsigned) (ne11*ne12), 256, 0, stream>>>((const char *) src1->data, x16.get(), k, ne11,
                                                                      src1->nb[1], src1->nb[2]);
    x16p = x16.get();
  }
  const int si1  = (int) (ids->nb[1] / sizeof(int32_t));
  const int sis1 = (int) ne11;   // rows of the contiguous F16 copy per token
  ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), bounds.get(),
      (int) n_experts, (int) n_tokens, (int) n_used, (int) ne11, si1, sis1, /*write_inverse =*/ false, stream);

  const int64_t mean = n_rows / n_experts;
  const int bn = mmid_f16_choose_bn(mean, type);
  const int cap = (int) (n_rows / bn + n_experts);
  ggml_cuda_pool_alloc<int32_t> tiles(ctx.pool(), cap);
  switch (bn) {
    case 112: mmid_f16_tile_list<112><<<1, 1024, 0, stream>>>(bounds.get(), (int) n_experts, tiles.get(), cap); break;
    case  80: mmid_f16_tile_list< 80><<<1, 1024, 0, stream>>>(bounds.get(), (int) n_experts, tiles.get(), cap); break;
    case  48: mmid_f16_tile_list< 48><<<1, 1024, 0, stream>>>(bounds.get(), (int) n_experts, tiles.get(), cap); break;
    default:  mmid_f16_tile_list< 16><<<1, 1024, 0, stream>>>(bounds.get(), (int) n_experts, tiles.get(), cap); break;
  }
  float * out = (float *) dst->data;
#define MMID_F16_CASE(T) \
  switch (bn) { \
    case 112: mmid_f16_launch<T, 112>(src0->data, x16p, tiles.get(), cap, bounds.get(), ids_src1.get(), ids_dst.get(), out, m, k, stream); break; \
    case  80: mmid_f16_launch<T,  80>(src0->data, x16p, tiles.get(), cap, bounds.get(), ids_src1.get(), ids_dst.get(), out, m, k, stream); break; \
    case  48: mmid_f16_launch<T,  48>(src0->data, x16p, tiles.get(), cap, bounds.get(), ids_src1.get(), ids_dst.get(), out, m, k, stream); break; \
    default:  mmid_f16_launch<T,  16>(src0->data, x16p, tiles.get(), cap, bounds.get(), ids_src1.get(), ids_dst.get(), out, m, k, stream); break; \
  }
  switch (type) {
    case WeightType::kQ4_K: MMID_F16_CASE(WeightType::kQ4_K); break;
    case WeightType::kQ5_K: MMID_F16_CASE(WeightType::kQ5_K); break;
    case WeightType::kQ5_0: MMID_F16_CASE(WeightType::kQ5_0); break;
    case WeightType::kQ5_1: MMID_F16_CASE(WeightType::kQ5_1); break;
    case WeightType::kQ8_0: MMID_F16_CASE(WeightType::kQ8_0); break;
    case WeightType::kIQ4_XS: MMID_F16_CASE(WeightType::kIQ4_XS); break;
  }
#undef MMID_F16_CASE
  CUDA_CHECK(cudaGetLastError());
  return true;
}

// halo-hybrid: the whole routed MoE block (P6): MUL_MAT_ID(gate) + MUL_MAT_ID(up) + GLU(swiglu) + MUL_MAT_ID(down).
// gate and up run as one paired kernel (gufo's kPair: 4 waves of gate rows, 4 of the matching up rows, SwiGLU in the
// epilogue) writing F16 activations straight into the down projection's F16 input layout, so neither the gate/up
// F32 outputs nor the GLU output are written and down skips its conversion. The three skipped nodes must have no other
// reader (the caller checks). GGML_CUDA_MMID_F16_PAIR=0 disables.
bool ggml_cuda_mmid_f16_moe(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
                            const ggml_tensor * glu, ggml_tensor * down, const half * x16_override,
                            const ggml_tensor * reduce_weights, ggml_tensor * reduce_out) {
  static const bool disabled = !ggml_env_flag("GGML_CUDA_MMID_F16_PAIR", true);
  if (disabled) {
    return false;
  }
  const ggml_tensor * wg = gate->src[0], * wu = up->src[0], * src1 = gate->src[1], * ids = gate->src[2];
  WeightType tg, tu, td;
  const ggml_glu_op glu_op = glu->op == GGML_OP_GLU ? ggml_get_glu_op(glu) : GGML_GLU_OP_COUNT;
  // GGML_GLU_OP_SWIGLU_CLAMP (Hy4 Flash: silu(min(gate, limit)) * clamp(up, -limit, limit), limit 10) is the SwiGLU
  // epilogue with a limit.
  const float glu_limit = glu_op == GGML_GLU_OP_SWIGLU_CLAMP ? ggml_get_op_params_f32(glu, 3) : 0.0f;
  if (up->src[1] != src1 || up->src[2] != ids || down->src[2] != ids || down->src[1] != glu ||
      (glu_op != GGML_GLU_OP_SWIGLU && glu_op != GGML_GLU_OP_SWIGLU_CLAMP) || ggml_get_op_params_i32(glu, 1) != 0 ||
      glu->src[0] != gate || glu->src[1] != up || !ggml_are_same_shape(wg, wu) ||
      !mmid_f16_check(ctx, wg, src1, ids, gate, tg) || !mmid_f16_check(ctx, wu, src1, ids, up, tu) ||
      !mmid_f16_check(ctx, down->src[0], glu, ids, down, td) || tg != tu ||
      !(tg == WeightType::kQ4_K || tg == WeightType::kQ5_K || tg == WeightType::kIQ4_XS) || src1->ne[1] != 1 ||
      down->src[0]->ne[0] != wg->ne[1] || !ggml_is_contiguous(glu)) {
    return false;
  }
  const bool fuse_reduce = reduce_weights != nullptr && reduce_out != nullptr;
  cudaStream_t stream = ctx.stream();
  const int64_t k = wg->ne[0], m = wg->ne[1], n_experts = wg->ne[2];
  const int64_t n_used = ids->ne[0], n_tokens = ids->ne[1];
  const int64_t n_rows = n_used*n_tokens;
  const int64_t m_down = down->src[0]->ne[1];

  // halo-hybrid: gate/up and down share identical expert buckets and output row map (out_g[c] == in_d[c] == out_d[c] ==
  // token*n_used + slot, bounds_d == bounds), so one mm_ids_helper pass suffices. Moreover, storing intermediate F16
  // activations in bucket-sorted contiguous order (rows_out=nullptr on pair, rows_in=nullptr on down) avoids scattering
  // and gathering act across DRAM; GGML_CUDA_MMID_F16_NO_COMPACT_ACT=1 restores scattered act for A/B verification.
  static const bool compact_act = !ggml_env_flag("GGML_CUDA_MMID_F16_NO_COMPACT_ACT", false);

  ggml_cuda_pool_alloc<__half>  act(ctx.pool(), n_rows*m);
  ggml_cuda_pool_alloc<int32_t> in_g(ctx.pool(), n_rows), out_g(ctx.pool(), n_rows);
  ggml_cuda_pool_alloc<int32_t> bounds(ctx.pool(), n_experts + 1);

  ggml_cuda_pool_alloc<__half>  x16(ctx.pool());   // allocated last, as above
  const __half * x16p = x16_override != nullptr
      ? x16_override
      : (ggml_is_contiguous(src1) ? ggml_cuda_f16_side_find(ctx, src1) : nullptr);
  if (x16p == nullptr) {
    x16.alloc(n_tokens*k);
    mmid_f16_convert_src1<<<(unsigned) n_tokens, 256, 0, stream>>>((const char *) src1->data, x16.get(), k, 1,
                                                                  src1->nb[1], src1->nb[2]);
    x16p = x16.get();
  }
  const int si1 = (int) (ids->nb[1] / sizeof(int32_t));
  ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, in_g.get(), out_g.get(), bounds.get(),
      (int) n_experts, (int) n_tokens, (int) n_used, 1, si1, 1, /*write_inverse =*/ false, stream);

  const int64_t mean = n_rows / n_experts;
  const int bn = mmid_f16_choose_bn(mean, tg);
  const int cap = (int) (n_rows / bn + n_experts);
  ggml_cuda_pool_alloc<int32_t> tiles(ctx.pool(), cap);
  switch (bn) {
    case 112: mmid_f16_tile_list<112><<<1, 1024, 0, stream>>>(bounds.get(), (int) n_experts, tiles.get(), cap); break;
    case  80: mmid_f16_tile_list< 80><<<1, 1024, 0, stream>>>(bounds.get(), (int) n_experts, tiles.get(), cap); break;
    case  48: mmid_f16_tile_list< 48><<<1, 1024, 0, stream>>>(bounds.get(), (int) n_experts, tiles.get(), cap); break;
    default:  mmid_f16_tile_list< 16><<<1, 1024, 0, stream>>>(bounds.get(), (int) n_experts, tiles.get(), cap); break;
  }
  const int32_t * pair_out = compact_act ? nullptr : out_g.get();
  const int32_t * down_in  = compact_act ? nullptr : out_g.get();
#define MMID_F16_PAIR_CASE(T) \
  switch (bn) { \
    case 112: mmid_f16_launch_pair<T, 112>(wg->data, wu->data, x16p, tiles.get(), cap, bounds.get(), in_g.get(), pair_out, act.get(), m, k, stream, glu_limit); break; \
    case  80: mmid_f16_launch_pair<T,  80>(wg->data, wu->data, x16p, tiles.get(), cap, bounds.get(), in_g.get(), pair_out, act.get(), m, k, stream, glu_limit); break; \
    case  48: mmid_f16_launch_pair<T,  48>(wg->data, wu->data, x16p, tiles.get(), cap, bounds.get(), in_g.get(), pair_out, act.get(), m, k, stream, glu_limit); break; \
    default:  mmid_f16_launch_pair<T,  16>(wg->data, wu->data, x16p, tiles.get(), cap, bounds.get(), in_g.get(), pair_out, act.get(), m, k, stream, glu_limit); break; \
  }
  if (tg == WeightType::kQ4_K) { MMID_F16_PAIR_CASE(WeightType::kQ4_K) }
  else if (tg == WeightType::kQ5_K) { MMID_F16_PAIR_CASE(WeightType::kQ5_K) }
  else { MMID_F16_PAIR_CASE(WeightType::kIQ4_XS) }
#undef MMID_F16_PAIR_CASE

  // down over the F16 activations (same buckets and tiles; optionally fuse weighted_sum via atomicAdd into reduce_out)
  float * out = (float *) (fuse_reduce ? reduce_out->data : down->data);
  const int32_t * r_tok = fuse_reduce ? in_g.get() : nullptr;
  const float *   r_w   = fuse_reduce ? (const float *) reduce_weights->data : nullptr;
  if (fuse_reduce) {
    CUDA_CHECK(cudaMemsetAsync(out, 0, (size_t) m_down * n_tokens * sizeof(float), stream));
  }
#define MMID_F16_CASE(T) \
  switch (bn) { \
    case 112: mmid_f16_launch<T, 112>(down->src[0]->data, act.get(), tiles.get(), cap, bounds.get(), down_in, out_g.get(), out, m_down, m, stream, r_tok, r_w); break; \
    case  80: mmid_f16_launch<T,  80>(down->src[0]->data, act.get(), tiles.get(), cap, bounds.get(), down_in, out_g.get(), out, m_down, m, stream, r_tok, r_w); break; \
    case  48: mmid_f16_launch<T,  48>(down->src[0]->data, act.get(), tiles.get(), cap, bounds.get(), down_in, out_g.get(), out, m_down, m, stream, r_tok, r_w); break; \
    default:  mmid_f16_launch<T,  16>(down->src[0]->data, act.get(), tiles.get(), cap, bounds.get(), down_in, out_g.get(), out, m_down, m, stream, r_tok, r_w); break; \
  }
  switch (td) {
    case WeightType::kQ4_K: MMID_F16_CASE(WeightType::kQ4_K); break;
    case WeightType::kQ5_K: MMID_F16_CASE(WeightType::kQ5_K); break;
    case WeightType::kQ5_0: MMID_F16_CASE(WeightType::kQ5_0); break;
    case WeightType::kQ5_1: MMID_F16_CASE(WeightType::kQ5_1); break;
    case WeightType::kQ8_0: MMID_F16_CASE(WeightType::kQ8_0); break;
    case WeightType::kIQ4_XS: MMID_F16_CASE(WeightType::kIQ4_XS); break;
  }
#undef MMID_F16_CASE
  CUDA_CHECK(cudaGetLastError());
  return true;
}
