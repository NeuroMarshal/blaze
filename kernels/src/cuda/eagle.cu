// EAGLE-4 draft kernels (blaze/eagle.h).
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <atomic>
#include <cfloat>

#include "blaze/eagle.h"
#include "blaze/smem_attr.cuh"

namespace {

__device__ __forceinline__ float bf(uint16_t v) { return __uint_as_float(uint32_t(v) << 16); }
__device__ __forceinline__ uint16_t to_bf(float v) { return __bfloat16_as_ushort(__float2bfloat16(v)); }

constexpr int kThreads = 256;

__device__ float block_sum(float v, float* red) {
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  float t = 0.0f;
  for (int i = 0; i < int(blockDim.x >> 5); ++i) t += red[i];
  __syncthreads();
  return t;
}

// one block per row
__global__ void __launch_bounds__(kThreads) rmsnorm_ld_kernel(const uint16_t* __restrict__ x, int64_t ldx,
                                                              const uint16_t* __restrict__ w, float eps, int dim,
                                                              uint16_t* __restrict__ out, int64_t ldo) {
  __shared__ float red[kThreads / 32];
  const uint16_t* xr = x + int64_t(blockIdx.x) * ldx;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < dim; i += kThreads) {
    const float v = bf(xr[i]);
    ss += v * v;
  }
  const float inv = rsqrtf(block_sum(ss, red) / float(dim) + eps);
  uint16_t* o = out + int64_t(blockIdx.x) * ldo;
  for (int i = threadIdx.x; i < dim; i += kThreads) o[i] = to_bf(bf(xr[i]) * inv * bf(w[i]));
}

// the same with a zero-centered weight (1 + w)
__global__ void __launch_bounds__(kThreads) rmsnorm_ld_zc_kernel(const uint16_t* __restrict__ x, int64_t ldx,
                                                                 const uint16_t* __restrict__ w, float eps, int dim,
                                                                 uint16_t* __restrict__ out, int64_t ldo) {
  __shared__ float red[kThreads / 32];
  const uint16_t* xr = x + int64_t(blockIdx.x) * ldx;
  float ss = 0.0f;
  for (int i = threadIdx.x; i < dim; i += kThreads) {
    const float v = bf(xr[i]);
    ss += v * v;
  }
  const float inv = rsqrtf(block_sum(ss, red) / float(dim) + eps);
  uint16_t* o = out + int64_t(blockIdx.x) * ldo;
  for (int i = threadIdx.x; i < dim; i += kThreads) o[i] = to_bf(bf(xr[i]) * inv * (1.0f + bf(w[i])));
}

// one thread per (token, head, pair)
__global__ void rope_neox_kernel(uint16_t* __restrict__ x, int64_t ld, int tokens, int heads, int head_dim,
                                 const int64_t* __restrict__ positions, const float* __restrict__ inv_freq) {
  const int half = head_dim / 2;
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(tokens) * heads * half) return;
  const int j = int(i % half);
  const int64_t th = i / half;
  const int h = int(th % heads);
  const int64_t t = th / heads;
  uint16_t* p = x + t * ld + int64_t(h) * head_dim;
  float s, c;
  sincosf(float(positions[t]) * inv_freq[j], &s, &c);
  const float a = bf(p[j]), b = bf(p[j + half]);
  p[j] = to_bf(a * c - b * s);
  p[j + half] = to_bf(b * c + a * s);
}

__device__ __forceinline__ uint4 ld_cs_v4(const uint4* p) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

constexpr int kCandMaxBlocks = 140;

// Stage 1 of fused streaming candidate argmax: caches hidden[r] in shared memory, streams table rows with ld.cs
// (zero L2 pollution), reduces 8 warps per block to one (best_val, best_id) pair in scratch.
__global__ void __launch_bounds__(256) candidate_argmax_part_kernel(
    const uint16_t* __restrict__ hidden, int64_t ld_hidden, int dim, const uint16_t* __restrict__ table,
    const int32_t* __restrict__ ids, int c, float* __restrict__ scratch) {
  __shared__ uint4 sh[512];  // up to dim = 4096 (dim / 8 <= 512)
  const int r = blockIdx.y;
  const int bx = blockIdx.x;
  const int g = gridDim.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int vecs = dim >> 3;
  const bool use_smem = vecs <= 512;
  const uint4* h = reinterpret_cast<const uint4*>(hidden + int64_t(r) * ld_hidden);
  if (use_smem) {
    for (int i = tid; i < vecs; i += 256) sh[i] = h[i];
    __syncthreads();
  }
  const int32_t* row_ids = ids + int64_t(r) * c;
  float best = -FLT_MAX;
  int best_id = 0x7fffffff;
  const int step = g * 8;
  for (int j = bx * 8 + warp; j < c; j += step) {
    const int id = __ldg(row_ids + j);
    if (id < 0) continue;
    const uint4* t = reinterpret_cast<const uint4*>(table + int64_t(id) * dim);
    float acc = 0.0f;
    for (int i = lane; i < vecs; i += 32) {
      const uint4 a = ld_cs_v4(t + i);
      const uint4 b = use_smem ? sh[i] : h[i];
      const uint32_t aw[4] = {a.x, a.y, a.z, a.w}, bw[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        acc += bf(uint16_t(aw[k])) * bf(uint16_t(bw[k]));
        acc += bf(uint16_t(aw[k] >> 16)) * bf(uint16_t(bw[k] >> 16));
      }
    }
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0 && (acc > best || (acc == best && id < best_id))) {
      best = acc;
      best_id = id;
    }
  }
  __shared__ float sv[8];
  __shared__ int si[8];
  if (lane == 0) {
    sv[warp] = best;
    si[warp] = best_id;
  }
  __syncthreads();
  if (tid == 0) {
    float b = sv[0];
    int bi = si[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
      if (sv[w] > b || (sv[w] == b && si[w] < bi)) {
        b = sv[w];
        bi = si[w];
      }
    }
    const size_t at = (size_t(r) * g + bx) * 2;
    scratch[at] = b;
    scratch[at + 1] = __int_as_float(bi);
  }
}

// Stage 2: reduce `g <= kCandMaxBlocks` per-block winners into `pairs` (and directly `tok_out`/`record_out` if world==1).
__global__ void __launch_bounds__(256) candidate_argmax_reduce_kernel(
    const float* __restrict__ scratch, int g, int col0, float* __restrict__ pairs,
    int64_t* __restrict__ tok_out, int64_t* __restrict__ record_out) {
  const int r = blockIdx.x;
  const int tid = threadIdx.x;
  float best = -FLT_MAX;
  int best_id = 0x7fffffff;
  for (int i = tid; i < g; i += 256) {
    const size_t at = (size_t(r) * g + i) * 2;
    const float v = scratch[at];
    const int id = __float_as_int(scratch[at + 1]);
    if (id != 0x7fffffff && (v > best || (v == best && id < best_id))) {
      best = v;
      best_id = id;
    }
  }
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, best, o);
    const int oi = __shfl_xor_sync(0xffffffffu, best_id, o);
    if (ov > best || (ov == best && oi < best_id)) {
      best = ov;
      best_id = oi;
    }
  }
  __shared__ float sv[8];
  __shared__ int si[8];
  if ((tid & 31) == 0) {
    sv[tid >> 5] = best;
    si[tid >> 5] = best_id;
  }
  __syncthreads();
  if (tid == 0) {
    float b = sv[0];
    int bi = si[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
      if (sv[w] > b || (sv[w] == b && si[w] < bi)) {
        b = sv[w];
        bi = si[w];
      }
    }
    if (pairs) {
      pairs[r * 2] = bi == 0x7fffffff ? -3.0e38f : b;
      pairs[r * 2 + 1] = bi == 0x7fffffff ? 0.0f : float(bi + col0);
    }
    if (tok_out) {
      const int64_t chosen = bi == 0x7fffffff ? 0 : int64_t(bi + col0);
      tok_out[r] = chosen;
      if (record_out) record_out[r] = chosen;
    }
  }
}

// 1-bit sign-bit full-vocab LM-head packing & 2-stage screening (Stage 1: 4-bit FP32 LUT over all V rows; Stage 2:
// exact BF16 rerank of top-2 per warp via blz_candidate_argmax).
constexpr int kBinMaxBlocks = 140;
constexpr int kBinWarps = 8;
constexpr int kBinPerWarp = 2;

__device__ __forceinline__ uint32_t ld_cs_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

// 4 warps per block (1 warp per vocab row v): optional orthonormal FWHT (when dim is a power of two <= 2048) to
// eliminate hidden-state outlier channels, then packs sign bits into strided warp-coalesced SoA layout
// bits_out[(tile * words + w) * 32 + t_lane] and scales_out[tile * 32 + t_lane] using bijection:
//   tile = v % n_tiles, t_lane = v / n_tiles  <==>  v = t_lane * n_tiles + tile
// Striding consecutive vocab IDs across distinct warps prevents BPE-adjacent tokens (e.g. digits 0..9 in 15..24 or
// Cyrillic blocks) from colliding inside the same warp's top-2 selection.
__global__ void __launch_bounds__(128) binary_lm_head_pack_kernel(
    const uint16_t* __restrict__ table, int vocab, int dim, uint32_t* __restrict__ bits_out,
    float* __restrict__ scales_out) {
  extern __shared__ float sm_pack[];  // 4 * dim floats when using FWHT
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int v = int(blockIdx.x) * 4 + warp;
  const int n_tiles = (vocab + 31) >> 5;
  const int words = dim >> 5;
  if (v >= n_tiles * 32) return;
  const int tile = v % n_tiles;
  const int t_lane = v / n_tiles;
  if (v >= vocab) {
    if (lane == 0) {
      for (int w = 0; w < words; ++w) bits_out[(size_t(tile) * words + w) * 32 + t_lane] = 0u;
      scales_out[size_t(tile) * 32 + t_lane] = 0.0f;
    }
    return;
  }
  const uint16_t* row = table + size_t(v) * dim;
  const int fwht_blk = ((dim > 0) && ((dim & (dim - 1)) == 0) && (dim <= 2048))
                           ? dim
                           : ((dim > 2048 && dim <= 4096 && (dim % 1024) == 0) ? 1024 : 0);
  float sum_abs = 0.0f;
  if (fwht_blk > 0) {
    float* sr = sm_pack + warp * fwht_blk;
    const float inv_sq = rsqrtf(float(fwht_blk));
    const int n_blk = dim / fwht_blk;
    const int blk_words = fwht_blk >> 5;
    const int half = fwht_blk >> 1;
    for (int blk = 0; blk < n_blk; ++blk) {
      const uint16_t* bro = row + blk * fwht_blk;
      for (int d = lane; d < fwht_blk; d += 32) sr[d] = bf(__ldg(bro + d));
      __syncwarp();
      for (int h = 1; h < fwht_blk; h <<= 1) {
        const int mask = h - 1;
        for (int p = lane; p < half; p += 32) {
          const int i0 = ((p & ~mask) << 1) | (p & mask);
          const int i1 = i0 + h;
          const float a = sr[i0], b = sr[i1];
          sr[i0] = a + b;
          sr[i1] = a - b;
        }
        __syncwarp();
      }
      for (int bw = 0; bw < blk_words; ++bw) {
        const float val = sr[bw * 32 + lane] * inv_sq;
        sum_abs += fabsf(val);
        const uint32_t mask = __ballot_sync(0xffffffffu, val >= 0.0f);
        if (lane == 0) bits_out[(size_t(tile) * words + blk * blk_words + bw) * 32 + t_lane] = mask;
      }
    }
  } else {
    for (int w = 0; w < words; ++w) {
      const float val = bf(__ldg(row + w * 32 + lane));
      sum_abs += fabsf(val);
      const uint32_t mask = __ballot_sync(0xffffffffu, val >= 0.0f);
      if (lane == 0) bits_out[(size_t(tile) * words + w) * 32 + t_lane] = mask;
    }
  }
  for (int o = 16; o > 0; o >>= 1) sum_abs += __shfl_xor_sync(0xffffffffu, sum_abs, o);
  if (lane == 0) scales_out[size_t(tile) * 32 + t_lane] = sum_abs / float(dim);
}

// Stage 1: Grid (g_blocks, rows), Block 256 (8 warps). Applies matching orthonormal FWHT to hidden[r] (full for power-of-two
// dim <= 2048, block-1024 for dim <= 4096 divisible by 1024), builds a 4-bit sign-combination FP32 LUT [dim/4][16] in SMEM,
// streams all strided 1-bit tiles coalesced across warps, and emits exact top-2 per warp into cand_out[r][0..out_c).
__global__ void __launch_bounds__(256) binary_lm_head_screen_kernel(
    const uint16_t* __restrict__ hidden, int64_t ld_hidden, int vocab, int dim,
    const uint32_t* __restrict__ bits, const float* __restrict__ scales, int32_t* __restrict__ cand_out) {
  extern __shared__ float lut[];  // (dim / 4) * 16 floats (32 KiB for 2048, 48 KiB for 3072, 64 KiB for 4096)
  const int r = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_groups = dim >> 2;
  const uint16_t* hrow = hidden + size_t(r) * ld_hidden;
  const int fwht_blk = ((dim > 0) && ((dim & (dim - 1)) == 0) && (dim <= 2048))
                           ? dim
                           : ((dim > 2048 && dim <= 4096 && (dim % 1024) == 0) ? 1024 : 0);

  if (fwht_blk > 0) {
    // Stage hidden[r] into lut[0..dim-1], apply matching FWHT in place per block, cache each thread's groups in regs,
    // then expand into the 4-bit LUT across lut[0..dim*4-1] with zero extra SMEM.
    for (int d = tid; d < dim; d += 256) lut[d] = bf(hrow[d]);
    __syncthreads();
    const int n_blk = dim / fwht_blk;
    const int half = fwht_blk >> 1;
    for (int blk = 0; blk < n_blk; ++blk) {
      float* blut = lut + blk * fwht_blk;
      for (int h = 1; h < fwht_blk; h <<= 1) {
        const int mask = h - 1;
        for (int p = tid; p < half; p += 256) {
          const int i0 = ((p & ~mask) << 1) | (p & mask);
          const int i1 = i0 + h;
          const float a = blut[i0], b = blut[i1];
          blut[i0] = a + b;
          blut[i1] = a - b;
        }
        __syncthreads();
      }
    }
    // For dim <= 4096, n_groups <= 1024 => at most 4 groups per thread (256 threads).
    float g_h[4][4];
    const float inv_sq = rsqrtf(float(fwht_blk));
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int g = tid + k * 256;
      if (g < n_groups) {
        g_h[k][0] = lut[g * 4 + 0] * inv_sq;
        g_h[k][1] = lut[g * 4 + 1] * inv_sq;
        g_h[k][2] = lut[g * 4 + 2] * inv_sq;
        g_h[k][3] = lut[g * 4 + 3] * inv_sq;
      }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int g = tid + k * 256;
      if (g < n_groups) {
        const float h0 = g_h[k][0], h1 = g_h[k][1], h2 = g_h[k][2], h3 = g_h[k][3];
        const float p01 = h0 + h1, m01 = h0 - h1;
        const float p23 = h2 + h3, m23 = h2 - h3;
        float* dst = lut + g * 16;
        dst[0] = -p01 - p23;  dst[1] =  m01 - p23;  dst[2] = -m01 - p23;  dst[3] =  p01 - p23;
        dst[4] = -p01 + m23;  dst[5] =  m01 + m23;  dst[6] = -m01 + m23;  dst[7] =  p01 + m23;
        dst[8] = -p01 - m23;  dst[9] =  m01 - m23;  dst[10] = -m01 - m23; dst[11] =  p01 - m23;
        dst[12] = -p01 + p23; dst[13] =  m01 + p23; dst[14] = -m01 + p23; dst[15] =  p01 + p23;
      }
    }
    __syncthreads();
  } else {
    for (int g = tid; g < n_groups; g += 256) {
      const uint2 pack = *reinterpret_cast<const uint2*>(hrow + g * 4);
      const float h0 = bf(uint16_t(pack.x));
      const float h1 = bf(uint16_t(pack.x >> 16));
      const float h2 = bf(uint16_t(pack.y));
      const float h3 = bf(uint16_t(pack.y >> 16));
      const float p01 = h0 + h1, m01 = h0 - h1;
      const float p23 = h2 + h3, m23 = h2 - h3;
      float* dst = lut + g * 16;
      dst[0] = -p01 - p23;  dst[1] =  m01 - p23;  dst[2] = -m01 - p23;  dst[3] =  p01 - p23;
      dst[4] = -p01 + m23;  dst[5] =  m01 + m23;  dst[6] = -m01 + m23;  dst[7] =  p01 + m23;
      dst[8] = -p01 - m23;  dst[9] =  m01 - m23;  dst[10] = -m01 - m23; dst[11] =  p01 - m23;
      dst[12] = -p01 + p23; dst[13] =  m01 + p23; dst[14] = -m01 + p23; dst[15] =  p01 + p23;
    }
    __syncthreads();
  }

  const int n_tiles = (vocab + 31) >> 5;
  const int words = dim >> 5;
  const int total_warps = int(gridDim.x) * kBinWarps;
  const int g_warp = int(blockIdx.x) * kBinWarps + warp;

  float b1 = -FLT_MAX, b2 = -FLT_MAX;
  int i1 = 0x7fffffff, i2 = 0x7fffffff;

  for (int tile = g_warp; tile < n_tiles; tile += total_warps) {
    const int v = lane * n_tiles + tile;
    const uint32_t* bp = bits + size_t(tile) * words * 32 + lane;
    float acc = 0.0f;
    for (int w = 0; w < words; w += 2) {
      const uint32_t m0 = ld_cs_u32(bp + w * 32);
      const uint32_t m1 = (w + 1 < words) ? ld_cs_u32(bp + (w + 1) * 32) : 0u;
      const float* l0 = lut + (w * 8) * 16;
      acc += l0[0 * 16 + (m0 & 0xFu)];
      acc += l0[1 * 16 + ((m0 >> 4) & 0xFu)];
      acc += l0[2 * 16 + ((m0 >> 8) & 0xFu)];
      acc += l0[3 * 16 + ((m0 >> 12) & 0xFu)];
      acc += l0[4 * 16 + ((m0 >> 16) & 0xFu)];
      acc += l0[5 * 16 + ((m0 >> 20) & 0xFu)];
      acc += l0[6 * 16 + ((m0 >> 24) & 0xFu)];
      acc += l0[7 * 16 + ((m0 >> 28) & 0xFu)];
      if (w + 1 < words) {
        const float* l1 = l0 + 8 * 16;
        acc += l1[0 * 16 + (m1 & 0xFu)];
        acc += l1[1 * 16 + ((m1 >> 4) & 0xFu)];
        acc += l1[2 * 16 + ((m1 >> 8) & 0xFu)];
        acc += l1[3 * 16 + ((m1 >> 12) & 0xFu)];
        acc += l1[4 * 16 + ((m1 >> 16) & 0xFu)];
        acc += l1[5 * 16 + ((m1 >> 20) & 0xFu)];
        acc += l1[6 * 16 + ((m1 >> 24) & 0xFu)];
        acc += l1[7 * 16 + ((m1 >> 28) & 0xFu)];
      }
    }
    if (v < vocab) {
      const float sc = acc * __ldg(scales + size_t(tile) * 32 + lane);
      if (sc > b1 || (sc == b1 && v < i1)) {
        b2 = b1;
        i2 = i1;
        b1 = sc;
        i1 = v;
      } else if (sc > b2 || (sc == b2 && v < i2)) {
        b2 = sc;
        i2 = v;
      }
    }
  }

  // Exact warp top-2 extraction (10 instructions, zero SMEM).
  float w1v = b1;
  int w1i = i1;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, w1v, o);
    const int oi = __shfl_xor_sync(0xffffffffu, w1i, o);
    if (ov > w1v || (ov == w1v && oi < w1i)) {
      w1v = ov;
      w1i = oi;
    }
  }
  float w2v = (i1 == w1i) ? b2 : b1;
  int w2i = (i1 == w1i) ? i2 : i1;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, w2v, o);
    const int oi = __shfl_xor_sync(0xffffffffu, w2i, o);
    if (ov > w2v || (ov == w2v && oi < w2i)) {
      w2v = ov;
      w2i = oi;
    }
  }
  if (lane == 0) {
    const int out_c = total_warps * kBinPerWarp;
    cand_out[size_t(r) * out_c + g_warp * 2 + 0] = (w1i < vocab) ? w1i : -1;
    cand_out[size_t(r) * out_c + g_warp * 2 + 1] = (w2i < vocab) ? w2i : -1;
  }
}

// Multi-row Stage 1: Grid (g_blocks, ceil(rows / R)), Block 256 (8 warps).
// Streams the 1-bit weight matrix (`bits` + `scales`) ONCE across up to `R` hidden rows simultaneously using
// row-normalized int8 4-bit sign-sum LUTs in SMEM (`dim * 4` bytes/row: 48 KiB for R=4 @ dim=3072 -> 2 blocks/SM!)
// and exact int32 accumulation. Cuts binary screen GDDR7 traffic by R x while preserving Stage-1 top-2240 recall.
template <int R>
__global__ void __launch_bounds__(256) binary_lm_head_screen_multi_kernel(
    const uint16_t* __restrict__ hidden, int64_t ld_hidden, int rows, int vocab, int dim,
    const uint32_t* __restrict__ bits, const float* __restrict__ scales, int32_t* __restrict__ cand_out) {
  extern __shared__ int8_t smem_i8[];
  __shared__ float s_red[8];
  const int r0 = int(blockIdx.y) * R;
  const int active = (rows - r0 < R) ? (rows - r0) : R;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int n_groups = dim >> 2;
  const int lut_elems = n_groups * 16;  // dim * 4 bytes == sizeof(float) * dim (FWHT float scratch fits in-place!)
  const int fwht_blk = ((dim > 0) && ((dim & (dim - 1)) == 0) && (dim <= 2048))
                           ? dim
                           : ((dim > 2048 && dim <= 4096 && (dim % 1024) == 0) ? 1024 : 0);

  for (int k = 0; k < R; ++k) {
    int8_t* lut_k = smem_i8 + size_t(k) * lut_elems;
    if (k >= active) {
      for (int i = tid; i < lut_elems; i += 256) lut_k[i] = 0;
      __syncthreads();
      continue;
    }
    const uint16_t* hrow = hidden + size_t(r0 + k) * ld_hidden;
    float* ftmp = reinterpret_cast<float*>(lut_k);
    for (int d = tid; d < dim; d += 256) ftmp[d] = bf(hrow[d]);
    __syncthreads();
    if (fwht_blk > 0) {
      const int n_blk = dim / fwht_blk;
      const int half = fwht_blk >> 1;
      for (int blk = 0; blk < n_blk; ++blk) {
        float* blut = ftmp + blk * fwht_blk;
        for (int h = 1; h < fwht_blk; h <<= 1) {
          const int mask = h - 1;
          for (int p = tid; p < half; p += 256) {
            const int i0 = ((p & ~mask) << 1) | (p & mask);
            const int i1 = i0 + h;
            const float a = blut[i0], b = blut[i1];
            blut[i0] = a + b;
            blut[i1] = a - b;
          }
          __syncthreads();
        }
      }
    }
    float g_h[4][4];
    float lmax = 0.0f;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const int g = tid + m * 256;
      if (g < n_groups) {
        const float h0 = ftmp[g * 4 + 0];
        const float h1 = ftmp[g * 4 + 1];
        const float h2 = ftmp[g * 4 + 2];
        const float h3 = ftmp[g * 4 + 3];
        g_h[m][0] = h0;
        g_h[m][1] = h1;
        g_h[m][2] = h2;
        g_h[m][3] = h3;
        lmax = fmaxf(lmax, fabsf(h0) + fabsf(h1) + fabsf(h2) + fabsf(h3));
      }
    }
    for (int o = 16; o > 0; o >>= 1) lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));
    if (lane == 0) s_red[warp] = lmax;
    __syncthreads();
    if (tid == 0) {
      float mx = s_red[0];
      for (int w = 1; w < 8; ++w) mx = fmaxf(mx, s_red[w]);
      s_red[0] = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    }
    __syncthreads();
    const float norm = s_red[0];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const int g = tid + m * 256;
      if (g < n_groups) {
        const float h0 = g_h[m][0] * norm, h1 = g_h[m][1] * norm;
        const float h2 = g_h[m][2] * norm, h3 = g_h[m][3] * norm;
        const float p01 = h0 + h1, m01 = h0 - h1;
        const float p23 = h2 + h3, m23 = h2 - h3;
        int8_t* dst = lut_k + g * 16;
        dst[0] = int8_t(__float2int_rn(-p01 - p23));  dst[1] = int8_t(__float2int_rn( m01 - p23));
        dst[2] = int8_t(__float2int_rn(-m01 - p23));  dst[3] = int8_t(__float2int_rn( p01 - p23));
        dst[4] = int8_t(__float2int_rn(-p01 + m23));  dst[5] = int8_t(__float2int_rn( m01 + m23));
        dst[6] = int8_t(__float2int_rn(-m01 + m23));  dst[7] = int8_t(__float2int_rn( p01 + m23));
        dst[8] = int8_t(__float2int_rn(-p01 - m23));  dst[9] = int8_t(__float2int_rn( m01 - m23));
        dst[10] = int8_t(__float2int_rn(-m01 - m23)); dst[11] = int8_t(__float2int_rn( p01 - m23));
        dst[12] = int8_t(__float2int_rn(-p01 + p23)); dst[13] = int8_t(__float2int_rn( m01 + p23));
        dst[14] = int8_t(__float2int_rn(-m01 + p23)); dst[15] = int8_t(__float2int_rn( p01 + p23));
      }
    }
    __syncthreads();
  }

  const int n_tiles = (vocab + 31) >> 5;
  const int words = dim >> 5;
  const int total_warps = int(gridDim.x) * kBinWarps;
  const int g_warp = int(blockIdx.x) * kBinWarps + warp;

  float b1[R], b2[R];
  int i1[R], i2[R];
#pragma unroll
  for (int k = 0; k < R; ++k) {
    b1[k] = -FLT_MAX;
    b2[k] = -FLT_MAX;
    i1[k] = 0x7fffffff;
    i2[k] = 0x7fffffff;
  }

  for (int tile = g_warp; tile < n_tiles; tile += total_warps) {
    const int v = lane * n_tiles + tile;
    const uint32_t* bp = bits + size_t(tile) * words * 32 + lane;
    int32_t acc[R];
#pragma unroll
    for (int k = 0; k < R; ++k) acc[k] = 0;

    for (int w = 0; w < words; w += 2) {
      const uint32_t m0 = ld_cs_u32(bp + w * 32);
      const uint32_t m1 = (w + 1 < words) ? ld_cs_u32(bp + (w + 1) * 32) : 0u;
      const int off0 = (w * 8) * 16;
      const int off1 = off0 + 8 * 16;
#pragma unroll
      for (int k = 0; k < R; ++k) {
        const int8_t* l0 = smem_i8 + size_t(k) * lut_elems + off0;
        int32_t a = acc[k];
        a += int32_t(l0[0 * 16 + (m0 & 0xFu)]);
        a += int32_t(l0[1 * 16 + ((m0 >> 4) & 0xFu)]);
        a += int32_t(l0[2 * 16 + ((m0 >> 8) & 0xFu)]);
        a += int32_t(l0[3 * 16 + ((m0 >> 12) & 0xFu)]);
        a += int32_t(l0[4 * 16 + ((m0 >> 16) & 0xFu)]);
        a += int32_t(l0[5 * 16 + ((m0 >> 20) & 0xFu)]);
        a += int32_t(l0[6 * 16 + ((m0 >> 24) & 0xFu)]);
        a += int32_t(l0[7 * 16 + ((m0 >> 28) & 0xFu)]);
        if (w + 1 < words) {
          const int8_t* l1 = smem_i8 + size_t(k) * lut_elems + off1;
          a += int32_t(l1[0 * 16 + (m1 & 0xFu)]);
          a += int32_t(l1[1 * 16 + ((m1 >> 4) & 0xFu)]);
          a += int32_t(l1[2 * 16 + ((m1 >> 8) & 0xFu)]);
          a += int32_t(l1[3 * 16 + ((m1 >> 12) & 0xFu)]);
          a += int32_t(l1[4 * 16 + ((m1 >> 16) & 0xFu)]);
          a += int32_t(l1[5 * 16 + ((m1 >> 20) & 0xFu)]);
          a += int32_t(l1[6 * 16 + ((m1 >> 24) & 0xFu)]);
          a += int32_t(l1[7 * 16 + ((m1 >> 28) & 0xFu)]);
        }
        acc[k] = a;
      }
    }
    if (v < vocab) {
      const float sv = __ldg(scales + size_t(tile) * 32 + lane);
#pragma unroll
      for (int k = 0; k < R; ++k) {
        const float sc = float(acc[k]) * sv;
        if (sc > b1[k] || (sc == b1[k] && v < i1[k])) {
          b2[k] = b1[k];
          i2[k] = i1[k];
          b1[k] = sc;
          i1[k] = v;
        } else if (sc > b2[k] || (sc == b2[k] && v < i2[k])) {
          b2[k] = sc;
          i2[k] = v;
        }
      }
    }
  }

  const int out_c = total_warps * kBinPerWarp;
#pragma unroll
  for (int k = 0; k < R; ++k) {
    if (k >= active) break;
    float w1v = b1[k];
    int w1i = i1[k];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, w1v, o);
      const int oi = __shfl_xor_sync(0xffffffffu, w1i, o);
      if (ov > w1v || (ov == w1v && oi < w1i)) w1v = ov, w1i = oi;
    }
    float w2v = (i1[k] == w1i) ? b2[k] : b1[k];
    int w2i = (i1[k] == w1i) ? i2[k] : i1[k];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, w2v, o);
      const int oi = __shfl_xor_sync(0xffffffffu, w2i, o);
      if (ov > w2v || (ov == w2v && oi < w2i)) w2v = ov, w2i = oi;
    }
    if (lane == 0) {
      cand_out[size_t(r0 + k) * out_c + g_warp * 2 + 0] = (w1i < vocab) ? w1i : -1;
      cand_out[size_t(r0 + k) * out_c + g_warp * 2 + 1] = (w2i < vocab) ? w2i : -1;
    }
  }
}

inline size_t max_optin_smem_for_device() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 48 * 1024;
  static std::atomic<int> cached[64] = {};
  int v = cached[dev].load(std::memory_order_acquire);
  if (v <= 0) {
    int optin = 0;
    if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess || optin <= 0) {
      optin = 48 * 1024;
    }
    cached[dev].store(optin, std::memory_order_release);
    v = optin;
  }
  return size_t(v);
}

inline cudaError_t launch_binary_lm_head_screen(const uint16_t* hidden, int64_t ld_hidden, int rows, int vocab, int dim,
                                                const uint32_t* bits, const float* scales, int32_t* cand_buf,
                                                int g_blocks, cudaStream_t stream) {
  const size_t max_smem = max_optin_smem_for_device();
  const size_t per_row_i8 = size_t(dim >> 2) * 16;  // dim * 4 bytes (12 KiB @ 3072, 8 KiB @ 2048, 16 KiB @ 4096)
  if (rows >= 3 && 4 * per_row_i8 + 4096 <= max_smem) {
    const size_t smem = 4 * per_row_i8;
    const cudaError_t err = BLZ_ENSURE_MAX_DYNAMIC_SMEM(binary_lm_head_screen_multi_kernel<4>, smem);
    if (err != cudaSuccess) return err;
    const unsigned gy = unsigned((rows + 3) / 4);
    binary_lm_head_screen_multi_kernel<4><<<dim3(unsigned(g_blocks), gy), 256, smem, stream>>>(
        hidden, ld_hidden, rows, vocab, dim, bits, scales, cand_buf);
    return cudaGetLastError();
  }
  if (rows >= 2 && 2 * per_row_i8 + 4096 <= max_smem) {
    const size_t smem = 2 * per_row_i8;
    const cudaError_t err = BLZ_ENSURE_MAX_DYNAMIC_SMEM(binary_lm_head_screen_multi_kernel<2>, smem);
    if (err != cudaSuccess) return err;
    const unsigned gy = unsigned((rows + 1) / 2);
    binary_lm_head_screen_multi_kernel<2><<<dim3(unsigned(g_blocks), gy), 256, smem, stream>>>(
        hidden, ld_hidden, rows, vocab, dim, bits, scales, cand_buf);
    return cudaGetLastError();
  }
  const size_t smem = size_t(dim >> 2) * 16 * sizeof(float);
  const cudaError_t err = BLZ_ENSURE_MAX_DYNAMIC_SMEM(binary_lm_head_screen_kernel, smem);
  if (err != cudaSuccess) return err;
  binary_lm_head_screen_kernel<<<dim3(unsigned(g_blocks), unsigned(rows)), 256, smem, stream>>>(
      hidden, ld_hidden, vocab, dim, bits, scales, cand_buf);
  return cudaGetLastError();
}

// one warp per (row, candidate): 16-byte loads of the table row
__global__ void candidate_logits_kernel(const uint16_t* __restrict__ hidden, int64_t ld_hidden, int rows, int dim,
                                        const uint16_t* __restrict__ table, const int32_t* __restrict__ ids, int c,
                                        float* __restrict__ out) {
  const int64_t w = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x % 32;
  if (w >= int64_t(rows) * c) return;
  const int64_t r = w / c;
  const int id = ids[w];
  if (id < 0) {
    if (lane == 0) out[w] = -FLT_MAX;
    return;
  }
  const uint4* t = reinterpret_cast<const uint4*>(table + int64_t(id) * dim);
  const uint4* h = reinterpret_cast<const uint4*>(hidden + r * ld_hidden);
  float acc = 0.0f;
  for (int i = lane; i < dim / 8; i += 32) {
    const uint4 a = t[i], b = h[i];
    const uint32_t aw[4] = {a.x, a.y, a.z, a.w}, bw[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      acc += bf(uint16_t(aw[k])) * bf(uint16_t(bw[k]));
      acc += bf(uint16_t(aw[k] >> 16)) * bf(uint16_t(bw[k] >> 16));
    }
  }
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
  if (lane == 0) out[w] = acc;
}

// one warp per row
__global__ void candidate_pick_kernel(const float* __restrict__ logits, const int32_t* __restrict__ ids, int rows,
                                      int c, int64_t* __restrict__ token, int64_t* __restrict__ record) {
  const int r = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x % 32;
  if (r >= rows) return;
  float best = -FLT_MAX;
  int bid = 0x7fffffff;
  for (int j = lane; j < c; j += 32) {
    const float v = logits[int64_t(r) * c + j];
    const int id = ids[int64_t(r) * c + j];
    if (id >= 0 && (v > best || (v == best && id < bid))) best = v, bid = id;
  }
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, best, o);
    const int oi = __shfl_xor_sync(0xffffffffu, bid, o);
    if (ov > best || (ov == best && oi < bid)) best = ov, bid = oi;
  }
  if (lane == 0) {
    token[r] = bid;
    if (record) record[r] = bid;
  }
}

// one warp per (token, head)
__global__ void head_rmsnorm_kernel(uint16_t* __restrict__ x, int64_t ld, int tokens, int heads, int head_dim,
                                    const uint16_t* __restrict__ w, float eps) {
  const int64_t row = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x % 32;
  if (row >= int64_t(tokens) * heads) return;
  uint16_t* p = x + (row / heads) * ld + (row % heads) * head_dim;
  float ss = 0.0f;
  for (int i = lane; i < head_dim; i += 32) {
    const float v = bf(p[i]);
    ss += v * v;
  }
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float inv = rsqrtf(ss / float(head_dim) + eps);
  for (int i = lane; i < head_dim; i += 32) p[i] = to_bf(bf(p[i]) * inv * bf(w[i]));
}

// one thread per (row, channel)
__global__ void dflash_conv_kernel(const uint16_t* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ delta,
                                   int64_t delta_row, int64_t delta_tap, const uint16_t* __restrict__ base,
                                   uint16_t* __restrict__ out, int64_t ldo, int rows, int channels, int block_size,
                                   int group_size, int taps) {
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= int64_t(rows) * channels) return;
  const int r = int(i / channels), c = int(i % channels), g = c / group_size, pos = r % block_size;
  float acc = 0.0f;
  for (int t = 0; t < taps && t <= pos; ++t) {
    const float coef = bf(base[int64_t(t) * channels + c]) + bf(delta[int64_t(r) * delta_row + int64_t(t) * delta_tap + g]);
    acc += coef * bf(x[int64_t(r - t) * ldx + c]);
  }
  out[int64_t(r) * ldo + c] = to_bf(acc);
}

// one block per item: steps in order, one warp per candidate's dot product
constexpr int kWalkMaxK = 32, kWalkMaxRank = 512;
__global__ void dflash_walk_kernel(const int32_t* __restrict__ cand, const float* __restrict__ unary,
                                   const uint16_t* __restrict__ hproj, const int64_t* __restrict__ anchor,
                                   const uint16_t* __restrict__ pred, const uint16_t* __restrict__ succ, int steps,
                                   int k, int rank, int64_t* __restrict__ out) {
  __shared__ float v[kWalkMaxRank];
  __shared__ float score[kWalkMaxK];
  __shared__ int prev_idx;
  const int item = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32, warps = blockDim.x / 32;
  if (threadIdx.x == 0) prev_idx = 0;
  __syncthreads();
  for (int s = 0; s < steps; ++s) {
    const int64_t base = (int64_t(item) * steps + s) * k;
    const int64_t prev_tok = s == 0 ? anchor[item] : int64_t(cand[base - k + prev_idx]);
    // v = pred[prev] * hproj[s]
    for (int r = threadIdx.x; r < rank; r += blockDim.x)
      v[r] = prev_tok < 0 ? 0.0f
                         : bf(pred[prev_tok * rank + r]) * bf(hproj[(int64_t(item) * steps + s) * rank + r]);
    __syncthreads();
    for (int c = warp; c < k; c += warps) {
      const int token = cand[base + c];
      if (token < 0) {
        if (lane == 0) score[c] = -INFINITY;
        continue;
      }
      const uint16_t* sv = succ + int64_t(token) * rank;
      float d = 0.0f;
      for (int r = lane; r < rank; r += 32) d += v[r] * bf(sv[r]);
      for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
      if (lane == 0) score[c] = unary[base + c] + d;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      int best = 0;
      for (int c = 1; c < k; ++c)
        if (score[c] > score[best]) best = c;
      out[int64_t(item) * steps + s] = prev_tok < 0 ? -1 : cand[base + best];
      prev_idx = best;
    }
    __syncthreads();
  }
}

// one warp per row: up to 64 entries, each lane ranks its two against all (value desc, id asc)
__global__ void cand_merge_kernel(const float* __restrict__ pairs, int world, int rows, int k, int32_t* __restrict__ ids,
                                  float* __restrict__ vals) {
  const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
  if (row >= rows) return;
  const int n = world * k;
  float v[2];
  int id[2];
  for (int j = 0; j < 2; ++j) {
    const int e = lane + 32 * j;
    v[j] = -FLT_MAX, id[j] = -1;
    if (e < n) {
      const int w = e / k, c = e % k;
      const float* p = pairs + ((int64_t(w) * rows + row) * (k + 1) + c) * 2;
      const int pid = int(p[1]);
      if (pid >= 0) v[j] = p[0], id[j] = pid;
    }
  }
  for (int j = 0; j < 2; ++j) {
    const int e = lane + 32 * j;
    int rank = 0;
    for (int o = 0; o < 64; ++o) {
      const float ov = __shfl_sync(0xffffffffu, v[o / 32], o % 32);
      const int oi = __shfl_sync(0xffffffffu, id[o / 32], o % 32);
      const bool other_valid = oi >= 0, this_valid = id[j] >= 0;
      rank += other_valid != this_valid ? other_valid
                                        : (other_valid ? (ov > v[j] || (ov == v[j] && (oi < id[j] || (oi == id[j] && o < e))))
                                                       : (o < e));
    }
    if (rank < k && e < n) {
      ids[int64_t(row) * k + rank] = id[j];
      vals[int64_t(row) * k + rank] = id[j] >= 0 ? v[j] : -INFINITY;
    }
  }
}

}  // namespace

extern "C" cudaError_t blz_cand_merge(const float* pairs, int world, int rows, int k, int32_t* ids, float* vals,
                                      cudaStream_t stream) {
  if (rows == 0) return cudaSuccess;
  if (world * k > 64 || k < 1) return cudaErrorInvalidValue;
  cand_merge_kernel<<<unsigned((rows * 32 + 255) / 256), 256, 0, stream>>>(pairs, world, rows, k, ids, vals);
  return cudaGetLastError();
}

extern "C" cudaError_t blz_head_rmsnorm(uint16_t* x, int64_t ld, int tokens, int heads, int head_dim,
                                        const uint16_t* w, float eps, cudaStream_t stream) {
  const int64_t rows = int64_t(tokens) * heads;
  if (rows == 0) return cudaSuccess;
  head_rmsnorm_kernel<<<unsigned((rows * 32 + 255) / 256), 256, 0, stream>>>(x, ld, tokens, heads, head_dim, w, eps);
  return cudaGetLastError();
}

extern "C" cudaError_t blz_dflash_grouped_conv(const uint16_t* x, int64_t ldx, const uint16_t* delta, int64_t delta_row,
                                               int64_t delta_tap, const uint16_t* base, uint16_t* out, int64_t ldo,
                                               int rows, int channels, int block_size, int group_size, int taps,
                                               cudaStream_t stream) {
  const int64_t n = int64_t(rows) * channels;
  if (n == 0) return cudaSuccess;
  if (channels % group_size || block_size < 1) return cudaErrorInvalidValue;
  dflash_conv_kernel<<<unsigned((n + 255) / 256), 256, 0, stream>>>(x, ldx, delta, delta_row, delta_tap, base, out, ldo,
                                                                    rows, channels, block_size, group_size, taps);
  return cudaGetLastError();
}

extern "C" cudaError_t blz_dflash_walk(const int32_t* cand, const float* unary, const uint16_t* hproj,
                                       const int64_t* anchor, const uint16_t* pred, const uint16_t* succ, int items,
                                       int steps, int k, int rank, int64_t* out, cudaStream_t stream) {
  if (items == 0 || steps == 0) return cudaSuccess;
  if (k < 1 || k > kWalkMaxK || rank > kWalkMaxRank) return cudaErrorInvalidValue;
  dflash_walk_kernel<<<items, 512, 0, stream>>>(cand, unary, hproj, anchor, pred, succ, steps, k, rank, out);
  return cudaGetLastError();
}

extern "C" cudaError_t blz_rmsnorm_ld(const uint16_t* x, int64_t ldx, const uint16_t* w, float eps, int rows, int dim,
                                      uint16_t* out, int64_t ldo, cudaStream_t stream) {
  if (rows == 0) return cudaSuccess;
  rmsnorm_ld_kernel<<<rows, kThreads, 0, stream>>>(x, ldx, w, eps, dim, out, ldo);
  return cudaGetLastError();
}

// one block per row: the best of c candidate logits as a (value, id + col0) pair (ties: the lower id); ids < 0 are padding
__global__ void __launch_bounds__(256) cand_argmax_kernel(const float* __restrict__ logits, const int32_t* __restrict__ ids, int c,
                                                          int col0, float* __restrict__ pairs) {
  const int64_t r = blockIdx.x;
  float best = -FLT_MAX;
  int best_id = 0x7fffffff;
  for (int j = threadIdx.x; j < c; j += blockDim.x) {
    const int id = ids[r * c + j];
    if (id < 0) continue;
    const float v = logits[r * c + j];
    if (v > best || (v == best && id < best_id)) best = v, best_id = id;
  }
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, best, o);
    const int oi = __shfl_xor_sync(0xffffffffu, best_id, o);
    if (ov > best || (ov == best && oi < best_id)) best = ov, best_id = oi;
  }
  __shared__ float sv[8];
  __shared__ int si[8];
  if (threadIdx.x % 32 == 0) sv[threadIdx.x / 32] = best, si[threadIdx.x / 32] = best_id;
  __syncthreads();
  if (threadIdx.x == 0) {
    float b = sv[0];
    int bi = si[0];
    for (int w = 1; w < int(blockDim.x) / 32; ++w)
      if (sv[w] > b || (sv[w] == b && si[w] < bi)) b = sv[w], bi = si[w];
    // no candidate on this rank: a pair no pick can beat
    pairs[r * 2] = bi == 0x7fffffff ? -3.0e38f : b;
    pairs[r * 2 + 1] = bi == 0x7fffffff ? 0.0f : float(bi + col0);
  }
}

__global__ void widen_i32_kernel(const int32_t* __restrict__ src, int64_t* __restrict__ a, int64_t* __restrict__ b, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) a[i] = b[i] = int64_t(src[i]);
}

extern "C" cudaError_t blz_cand_argmax(const float* logits, const int32_t* ids, int rows, int c, int col0, float* pairs,
                                       cudaStream_t stream) {
  if (rows == 0) return cudaSuccess;
  cand_argmax_kernel<<<rows, 256, 0, stream>>>(logits, ids, c, col0, pairs);
  return cudaGetLastError();
}

extern "C" cudaError_t blz_widen_i32(const int32_t* src, int64_t* a, int64_t* b, int n, cudaStream_t stream) {
  if (n <= 0) return cudaSuccess;
  widen_i32_kernel<<<(n + 127) / 128, 128, 0, stream>>>(src, a, b, n);
  return cudaGetLastError();
}

extern "C" cudaError_t blz_rmsnorm_ld_zc(const uint16_t* x, int64_t ldx, const uint16_t* w, float eps, int rows, int dim,
                                         uint16_t* out, int64_t ldo, cudaStream_t stream) {
  if (rows == 0) return cudaSuccess;
  rmsnorm_ld_zc_kernel<<<rows, kThreads, 0, stream>>>(x, ldx, w, eps, dim, out, ldo);
  return cudaGetLastError();
}

extern "C" cudaError_t blz_rope_neox(uint16_t* x, int64_t ld, int tokens, int heads, int head_dim,
                                     const int64_t* positions, const float* inv_freq, cudaStream_t stream) {
  const int64_t n = int64_t(tokens) * heads * (head_dim / 2);
  if (n == 0) return cudaSuccess;
  if (head_dim % 2) return cudaErrorInvalidValue;
  rope_neox_kernel<<<unsigned((n + 255) / 256), 256, 0, stream>>>(x, ld, tokens, heads, head_dim, positions, inv_freq);
  return cudaGetLastError();
}

extern "C" cudaError_t blz_candidate_logits(const uint16_t* hidden, int64_t ld_hidden, int rows, int dim,
                                            const uint16_t* table, const int32_t* ids, int c, float* out,
                                            cudaStream_t stream) {
  const int64_t warps = int64_t(rows) * c;
  if (warps == 0) return cudaSuccess;
  if (dim % 8 || ld_hidden % 8) return cudaErrorInvalidValue;
  candidate_logits_kernel<<<unsigned((warps * 32 + 255) / 256), 256, 0, stream>>>(hidden, ld_hidden, rows, dim, table,
                                                                                   ids, c, out);
  return cudaGetLastError();
}

extern "C" cudaError_t blz_candidate_argmax(const uint16_t* hidden, int64_t ld_hidden, int rows, int dim,
                                            const uint16_t* table, const int32_t* ids, int c, int col0, float* scratch,
                                            float* pairs, int64_t* tok_out, int64_t* record_out, cudaStream_t stream) {
  if (rows == 0 || c <= 0) return cudaSuccess;
  if (dim % 8 || ld_hidden % 8 || !scratch) return cudaErrorInvalidValue;
  const int g = (c + 7) / 8 < kCandMaxBlocks ? ((c + 7) / 8 > 0 ? (c + 7) / 8 : 1) : kCandMaxBlocks;
  candidate_argmax_part_kernel<<<dim3(unsigned(g), unsigned(rows)), 256, 0, stream>>>(hidden, ld_hidden, dim, table,
                                                                                      ids, c, scratch);
  candidate_argmax_reduce_kernel<<<unsigned(rows), 256, 0, stream>>>(scratch, g, col0, pairs, tok_out, record_out);
  return cudaGetLastError();
}

extern "C" cudaError_t blz_binary_lm_head_pack(const uint16_t* table, int vocab, int dim, uint32_t* bits_out,
                                               float* scales_out, cudaStream_t stream) {
  if (vocab <= 0 || dim <= 0 || (dim % 32) != 0 || dim > 4096) return cudaErrorInvalidValue;
  const int n_tiles = (vocab + 31) >> 5;
  const int padded_rows = n_tiles * 32;
  const unsigned blocks = unsigned((padded_rows + 3) / 4);
  const int fwht_blk = ((dim & (dim - 1)) == 0 && dim <= 2048) ? dim : ((dim > 2048 && (dim % 1024) == 0) ? 1024 : 0);
  const size_t smem = fwht_blk > 0 ? size_t(4) * fwht_blk * sizeof(float) : 0;
  binary_lm_head_pack_kernel<<<blocks, 128, smem, stream>>>(table, vocab, dim, bits_out, scales_out);
  return cudaGetLastError();
}

extern "C" int blz_binary_lm_head_cand_stride(int vocab) {
  if (vocab <= 0) return 0;
  const int n_tiles = (vocab + 31) >> 5;
  const int g = (n_tiles + kBinWarps - 1) / kBinWarps;
  const int g_blocks = g < kBinMaxBlocks ? (g > 0 ? g : 1) : kBinMaxBlocks;
  return g_blocks * kBinWarps * kBinPerWarp;
}

extern "C" cudaError_t blz_binary_lm_head_argmax(const uint16_t* hidden, int64_t ld_hidden, int rows, int vocab,
                                                 int dim, const uint32_t* bits, const float* scales,
                                                 const uint16_t* table, int col0, int32_t* cand_buf, float* scratch,
                                                 float* pairs, int64_t* tok_out, int64_t* record_out,
                                                 cudaStream_t stream) {
  if (rows <= 0 || vocab <= 0) return cudaSuccess;
  if ((dim % 32) != 0 || (ld_hidden % 8) != 0 || dim > 4096 || !bits || !scales || !table || !cand_buf || !scratch) {
    return cudaErrorInvalidValue;
  }
  const int n_tiles = (vocab + 31) >> 5;
  const int g = (n_tiles + kBinWarps - 1) / kBinWarps;
  const int g_blocks = g < kBinMaxBlocks ? (g > 0 ? g : 1) : kBinMaxBlocks;
  const int out_c = g_blocks * kBinWarps * kBinPerWarp;
  const cudaError_t serr =
      launch_binary_lm_head_screen(hidden, ld_hidden, rows, vocab, dim, bits, scales, cand_buf, g_blocks, stream);
  if (serr != cudaSuccess) return serr;
  return blz_candidate_argmax(hidden, ld_hidden, rows, dim, table, cand_buf, out_c, col0, scratch, pairs, tok_out,
                              record_out, stream);
}

extern "C" cudaError_t blz_candidate_pick(const float* logits, const int32_t* ids, int rows, int c, int64_t* token,
                                          int64_t* record, cudaStream_t stream) {
  if (rows == 0) return cudaSuccess;
  candidate_pick_kernel<<<unsigned((rows * 32 + 255) / 256), 256, 0, stream>>>(logits, ids, rows, c, token, record);
  return cudaGetLastError();
}

namespace {

constexpr int kTopkLargeMaxK = 16;

__device__ __forceinline__ void block_reduce_max_id(float val, int id, int j_idx, float& out_v, int& out_id,
                                                    int& out_j) {
  __shared__ float sv[8];
  __shared__ int sid[8], sj[8];
  for (int o = 16; o > 0; o >>= 1) {
    const float ov = __shfl_xor_sync(0xffffffffu, val, o);
    const int oid = __shfl_xor_sync(0xffffffffu, id, o);
    const int oj = __shfl_xor_sync(0xffffffffu, j_idx, o);
    if (ov > val || (ov == val && oid < id)) val = ov, id = oid, j_idx = oj;
  }
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (lane == 0) sv[warp] = val, sid[warp] = id, sj[warp] = j_idx;
  __syncthreads();
  if (threadIdx.x == 0) {
    float bv = sv[0];
    int bid = sid[0], bj = sj[0];
    for (int w = 1; w < 8; ++w) {
      if (sv[w] > bv || (sv[w] == bv && sid[w] < bid)) bv = sv[w], bid = sid[w], bj = sj[w];
    }
    sv[0] = bv, sid[0] = bid, sj[0] = bj;
  }
  __syncthreads();
  out_v = sv[0], out_id = sid[0], out_j = sj[0];
}

__device__ __forceinline__ float block_reduce_sum(float v) {
  __shared__ float sv[8];
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (lane == 0) sv[warp] = v;
  __syncthreads();
  if (threadIdx.x == 0) {
    float s = 0.0f;
    for (int w = 0; w < 8; ++w) s += sv[w];
    sv[0] = s;
  }
  __syncthreads();
  return sv[0];
}

__device__ __forceinline__ float block_reduce_max(float v) {
  __shared__ float sv[8];
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (lane == 0) sv[warp] = v;
  __syncthreads();
  if (threadIdx.x == 0) {
    float m = sv[0];
    for (int w = 1; w < 8; ++w) m = fmaxf(m, sv[w]);
    sv[0] = m;
  }
  __syncthreads();
  return sv[0];
}

// 1 block (256 threads) per row: exact softmax + top-k over arbitrary `c` candidate logits (no SMEM cap on c).
__global__ void __launch_bounds__(256) candidate_topk_large_kernel(const float* __restrict__ logits,
                                                                   const int32_t* __restrict__ ids, int col0, int c,
                                                                   int k, float* __restrict__ probs,
                                                                   int64_t* __restrict__ tokens) {
  const int64_t r = blockIdx.x;
  const float* lr = logits + r * c;
  const int32_t* ir = ids + r * c;
  float lmax = -FLT_MAX;
  for (int j = threadIdx.x; j < c; j += 256) {
    if (ir[j] >= 0) lmax = fmaxf(lmax, lr[j]);
  }
  const float mx = block_reduce_max(lmax);
  float lsum = 0.0f;
  for (int j = threadIdx.x; j < c; j += 256) {
    if (ir[j] >= 0) {
      const float v = lr[j];
      if (v > -FLT_MAX) lsum += __expf(v - mx);
    }
  }
  const float sum = block_reduce_sum(lsum);
  __shared__ int picked_j[kTopkLargeMaxK];
  for (int p = 0; p < k; ++p) {
    float best = -INFINITY;
    int best_id = 0x7fffffff, best_j = -1;
    for (int j = threadIdx.x; j < c; j += 256) {
      const int id = ir[j];
      if (id < 0) continue;
      bool skip = false;
      for (int q = 0; q < p; ++q) skip |= (picked_j[q] == j);
      if (skip) continue;
      const float v = lr[j];
      if (v > best || (v == best && id < best_id)) best = v, best_id = id, best_j = j;
    }
    float gv;
    int gid, gj;
    block_reduce_max_id(best, best_id, best_j, gv, gid, gj);
    if (threadIdx.x == 0) {
      picked_j[p] = gj;
      const bool ok = gj >= 0 && gv > -FLT_MAX && sum > 0.0f;
      probs[r * k + p] = ok ? __expf(gv - mx) / sum : 0.0f;
      tokens[r * k + p] = ok ? int64_t(gid + col0) : 0;
    }
    __syncthreads();
  }
}

// 1 block (256 threads) per row: exact softmax + top-k over dense BF16 vocabulary logits [rows, cols].
__global__ void __launch_bounds__(256) bf16_softmax_topk_kernel(const uint16_t* __restrict__ logits, int64_t ld,
                                                                int cols, int col0, int k, float* __restrict__ probs,
                                                                int64_t* __restrict__ tokens) {
  const int64_t r = blockIdx.x;
  const uint16_t* lr = logits + r * ld;
  float lmax = -FLT_MAX;
  for (int j = threadIdx.x; j < cols; j += 256) {
    lmax = fmaxf(lmax, __uint_as_float(uint32_t(lr[j]) << 16));
  }
  const float mx = block_reduce_max(lmax);
  float lsum = 0.0f;
  for (int j = threadIdx.x; j < cols; j += 256) {
    const float v = __uint_as_float(uint32_t(lr[j]) << 16);
    if (v > -FLT_MAX) lsum += __expf(v - mx);
  }
  const float sum = block_reduce_sum(lsum);
  __shared__ int picked_j[kTopkLargeMaxK];
  for (int p = 0; p < k; ++p) {
    float best = -INFINITY;
    int best_j = 0x7fffffff;
    for (int j = threadIdx.x; j < cols; j += 256) {
      bool skip = false;
      for (int q = 0; q < p; ++q) skip |= (picked_j[q] == j);
      if (skip) continue;
      const float v = __uint_as_float(uint32_t(lr[j]) << 16);
      if (v > best || (v == best && j < best_j)) best = v, best_j = j;
    }
    float gv;
    int gid, gj;
    block_reduce_max_id(best, best_j, best_j, gv, gid, gj);
    if (threadIdx.x == 0) {
      picked_j[p] = gj;
      const bool ok = gj < cols && gv > -FLT_MAX && sum > 0.0f;
      probs[r * k + p] = ok ? __expf(gv - mx) / sum : 0.0f;
      tokens[r * k + p] = ok ? int64_t(col0 + gj) : 0;
    }
    __syncthreads();
  }
}

}  // namespace

extern "C" cudaError_t blz_candidate_topk_large(const float* logits, const int32_t* ids, int col0, int rows, int c,
                                                int k, float* probs, int64_t* tokens, cudaStream_t stream) {
  if (rows <= 0) return cudaSuccess;
  if (c <= 0 || k <= 0 || k > kTopkLargeMaxK || !logits || !ids || !probs || !tokens) return cudaErrorInvalidValue;
  candidate_topk_large_kernel<<<unsigned(rows), 256, 0, stream>>>(logits, ids, col0, c, k, probs, tokens);
  return cudaGetLastError();
}

extern "C" cudaError_t blz_binary_lm_head_topk(const uint16_t* hidden, int64_t ld_hidden, int rows, int vocab, int dim,
                                               const uint32_t* bits, const float* scales, const uint16_t* table,
                                               int col0, int32_t* cand_buf, float* logits_buf, int k, float* probs_out,
                                               int64_t* tokens_out, cudaStream_t stream) {
  if (rows <= 0 || vocab <= 0) return cudaSuccess;
  if ((dim % 32) != 0 || (ld_hidden % 8) != 0 || dim > 4096 || k <= 0 || k > kTopkLargeMaxK || !bits || !scales ||
      !table || !cand_buf || !logits_buf || !probs_out || !tokens_out) {
    return cudaErrorInvalidValue;
  }
  const int n_tiles = (vocab + 31) >> 5;
  const int g = (n_tiles + kBinWarps - 1) / kBinWarps;
  const int g_blocks = g < kBinMaxBlocks ? (g > 0 ? g : 1) : kBinMaxBlocks;
  const int out_c = g_blocks * kBinWarps * kBinPerWarp;
  const cudaError_t serr =
      launch_binary_lm_head_screen(hidden, ld_hidden, rows, vocab, dim, bits, scales, cand_buf, g_blocks, stream);
  if (serr != cudaSuccess) return serr;
  const cudaError_t err = blz_candidate_logits(hidden, ld_hidden, rows, dim, table, cand_buf, out_c, logits_buf, stream);
  if (err != cudaSuccess) return err;
  return blz_candidate_topk_large(logits_buf, cand_buf, col0, rows, out_c, k, probs_out, tokens_out, stream);
}

extern "C" cudaError_t blz_bf16_softmax_topk(const uint16_t* logits, int64_t ld, int rows, int cols, int col0, int k,
                                             float* probs_out, int64_t* tokens_out, cudaStream_t stream) {
  if (rows <= 0 || cols <= 0) return cudaSuccess;
  if (k <= 0 || k > kTopkLargeMaxK || ld < cols || !logits || !probs_out || !tokens_out) return cudaErrorInvalidValue;
  bf16_softmax_topk_kernel<<<unsigned(rows), 256, 0, stream>>>(logits, ld, cols, col0, k, probs_out, tokens_out);
  return cudaGetLastError();
}
