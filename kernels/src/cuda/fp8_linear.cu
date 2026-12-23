// FP8 W8A16 linear layers (blaze/fp8_linear.h), the tensor-core route of nvfp4_linear.cu for E4M3 codes.
//
// mma.m16n8k16 with A = the input rows (zero-padded to 16) and B = 8 weight rows; over a 128-wide chunk thread (g, t)
// holds the 32 codes [32t, 32t + 32) of weight row g (two 16-byte loads) and mma step s takes codes 4s .. 4s + 3 as its
// k slots (2t, 2t+1, 2t+8, 2t+9); the input fragments follow the same permutation. Codes become BF16 through a
// 256-entry table (every E4M3 value is exact in BF16). Warps split K; partial sums meet in shared memory.

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <atomic>
#include <cstdlib>

#include "blaze/fp8_linear.h"
#include "blaze/smem_attr.cuh"

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1200 && defined(__CUDA_ARCH_FEAT_SM120_ALL)
#define BLZ_MXFP8_MMA 1
#endif

namespace {

__device__ __forceinline__ uint4 ldg_stream(const void* p) {
  uint4 v;
  asm("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(p));
  return v;
}

__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint16_t e4m3_bf16(int code) {
  __nv_fp8_e4m3 f;
  f.__x = uint8_t(code);
  return __bfloat16_as_ushort(__float2bfloat16(float(f)));
}

template <int kSplit, bool kHi, bool kBlock>
__global__ void __launch_bounds__(kSplit * 32) fp8_mma_kernel(const uint16_t* __restrict__ x, int64_t ldx,
                                                             const uint8_t* __restrict__ w,
                                                             const float* __restrict__ block_scale, int block_n,
                                                             const float* __restrict__ alpha,
                                                             uint16_t* __restrict__ y, int64_t ldy, int m, int n,
                                                             int k) {
  __shared__ uint16_t lut[256];
  __shared__ float red[kSplit][8][17];
  for (int i = threadIdx.x; i < 256; i += blockDim.x) lut[i] = e4m3_bf16(i);
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int f0 = blockIdx.x * 8;
  const int f = min(f0 + g, n - 1);
  const uint8_t* wp = w + int64_t(f) * k + 32 * t;
  const int chunks = k >> 7;
  const float* bs = kBlock ? block_scale + int64_t(f / block_n) * chunks : nullptr;
  const bool lo_ok = g < m, hi_ok = kHi && g + 8 < m;
  const uint16_t* xlo = x + int64_t(lo_ok ? g : 0) * ldx + 32 * t;
  const uint16_t* xhi = x + int64_t(hi_ok ? g + 8 : 0) * ldx + 32 * t;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  uint4 wq[2];
  if (warp < chunks) {
    wq[0] = ldg_stream(wp + warp * 128);
    wq[1] = ldg_stream(wp + warp * 128 + 16);
  }
  for (int c = warp; c < chunks; c += kSplit) {
    uint4 nw[2];
    if (c + kSplit < chunks) {
      nw[0] = ldg_stream(wp + (c + kSplit) * 128);
      nw[1] = ldg_stream(wp + (c + kSplit) * 128 + 16);
    }
    uint32_t xa[16], xb[16];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const uint4 v = lo_ok ? __ldg(reinterpret_cast<const uint4*>(xlo + c * 128) + q) : make_uint4(0, 0, 0, 0);
      xa[4 * q] = v.x, xa[4 * q + 1] = v.y, xa[4 * q + 2] = v.z, xa[4 * q + 3] = v.w;
      if (kHi) {
        const uint4 u = hi_ok ? __ldg(reinterpret_cast<const uint4*>(xhi + c * 128) + q) : make_uint4(0, 0, 0, 0);
        xb[4 * q] = u.x, xb[4 * q + 1] = u.y, xb[4 * q + 2] = u.z, xb[4 * q + 3] = u.w;
      } else {
        xb[4 * q] = xb[4 * q + 1] = xb[4 * q + 2] = xb[4 * q + 3] = 0;
      }
    }
    const uint32_t codes[8] = {wq[0].x, wq[0].y, wq[0].z, wq[0].w, wq[1].x, wq[1].y, wq[1].z, wq[1].w};
    float part[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float* tgt = kBlock ? part : acc;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const uint32_t q = codes[s];
      const uint32_t b0 = uint32_t(lut[q & 0xff]) | (uint32_t(lut[(q >> 8) & 0xff]) << 16);
      const uint32_t b1 = uint32_t(lut[(q >> 16) & 0xff]) | (uint32_t(lut[q >> 24]) << 16);
      mma_bf16(tgt, xa[2 * s], xb[2 * s], xa[2 * s + 1], xb[2 * s + 1], b0, b1);
    }
    if (kBlock) {
      // c0, c1 belong to rows 2t, 2t + 1 of the tile; their block scales (same block for the whole 8-row tile)
      const float sc = bs[c];
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[i] = fmaf(part[i], sc, acc[i]);
    }
    wq[0] = nw[0];
    wq[1] = nw[1];
  }
  red[warp][2 * t][g] = acc[0];
  red[warp][2 * t + 1][g] = acc[1];
  red[warp][2 * t][g + 8] = acc[2];
  red[warp][2 * t + 1][g + 8] = acc[3];
  __syncthreads();
  for (int i = threadIdx.x; i < 8 * 16; i += blockDim.x) {
    const int r = i >> 4, tok = i & 15, row = f0 + r;
    if (tok >= m || row >= n) continue;
    float v = 0.0f;
#pragma unroll
    for (int q = 0; q < kSplit; ++q) v += red[q][r][tok];
    y[tok * ldy + row] = __bfloat16_as_ushort(__float2bfloat16(v * alpha[row]));
  }
}

__global__ void fp8_dequant_kernel(const uint8_t* __restrict__ w, const float* __restrict__ block_scale, int block_n,
                                   const float* __restrict__ alpha, int n, int k, uint16_t* __restrict__ out) {
  const int64_t vecs = int64_t(n) * (k >> 4);
  const int chunks = k >> 7;
  for (int64_t v = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; v < vecs; v += int64_t(gridDim.x) * blockDim.x) {
    const int64_t row = v / (k >> 4), col = (v % (k >> 4)) * 16;
    const uint4 q = *reinterpret_cast<const uint4*>(w + row * k + col);
    float s = alpha[row];
    if (block_scale) s *= block_scale[(row / block_n) * chunks + col / 128];
    const uint32_t words[4] = {q.x, q.y, q.z, q.w};
    uint32_t o[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t wd = words[i >> 1] >> (16 * (i & 1));
      __nv_fp8_e4m3 a, b;
      a.__x = uint8_t(wd & 0xff);
      b.__x = uint8_t((wd >> 8) & 0xff);
      o[i] = uint32_t(__bfloat16_as_ushort(__float2bfloat16(float(a) * s))) |
             (uint32_t(__bfloat16_as_ushort(__float2bfloat16(float(b) * s))) << 16);
    }
    uint4* dst = reinterpret_cast<uint4*>(out + row * k + col);
    dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
    dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
  }
}

// MXFP8 (OCP microscaling): E4M3 codes with an E8M0 scale per 32 values of a row. Over a 128-wide chunk thread (g, t)
// holds exactly one scale block of row g, so its widened BF16 codes take the block's power of two (exact); kMT 16-row
// tiles of tokens share the widened fragments, as in nvfp4_linear.cu.
__device__ __forceinline__ uint32_t e8m0_bf16x2(uint32_t e) {
  const uint32_t h = e == 0 ? 0x0040u : (e << 7);  // 2^(e - 127); e = 0: the BF16 subnormal 2^-127
  return h | (h << 16);
}

__device__ __forceinline__ uint32_t bf16x2_mul(uint32_t a, uint32_t b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
  return *reinterpret_cast<uint32_t*>(&r);
}

template <int kTiles, int kSplit, bool kHi, int kMT>
__global__ void __launch_bounds__(kSplit * 32) mxfp8_mma_kernel(const uint16_t* __restrict__ x, int64_t ldx,
                                                               const uint8_t* __restrict__ w,
                                                               const uint8_t* __restrict__ scale,
                                                               uint16_t* __restrict__ y, int64_t ldy, int m, int n,
                                                               int k) {
  constexpr int kTok = 16 * kMT;
  __shared__ uint16_t lut[256];
  __shared__ float red[kSplit][kTiles * 8][kTok + 1];
  for (int i = threadIdx.x; i < 256; i += blockDim.x) lut[i] = e4m3_bf16(i);
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int f0 = blockIdx.x * kTiles * 8;
  const uint8_t* wp[kTiles];
  const uint8_t* sp[kTiles];
#pragma unroll
  for (int j = 0; j < kTiles; ++j) {
    const int f = min(f0 + 8 * j + g, n - 1);
    wp[j] = w + int64_t(f) * k + 32 * t;
    sp[j] = scale + int64_t(f) * (k >> 5) + t;
  }
  const int chunks = k >> 7;
  float acc[kTiles][kMT][4];
#pragma unroll
  for (int j = 0; j < kTiles; ++j)
#pragma unroll
    for (int mt = 0; mt < kMT; ++mt) acc[j][mt][0] = acc[j][mt][1] = acc[j][mt][2] = acc[j][mt][3] = 0.0f;

  uint4 wq[kTiles][2];
  uint32_t sq[kTiles];
  auto load = [&](int c, uint4 (*dw)[2], uint32_t* ds) {
#pragma unroll
    for (int j = 0; j < kTiles; ++j) {
      dw[j][0] = ldg_stream(wp[j] + c * 128);
      dw[j][1] = ldg_stream(wp[j] + c * 128 + 16);
      ds[j] = __ldg(sp[j] + c * 4);
    }
  };
  if (warp < chunks) load(warp, wq, sq);
  for (int c = warp; c < chunks; c += kSplit) {
    uint4 nw[kTiles][2];
    uint32_t ns[kTiles];
    if (c + kSplit < chunks) load(c + kSplit, nw, ns);
    uint32_t bq[kTiles][8][2];
#pragma unroll
    for (int j = 0; j < kTiles; ++j) {
      const uint32_t codes[8] = {wq[j][0].x, wq[j][0].y, wq[j][0].z, wq[j][0].w, wq[j][1].x, wq[j][1].y, wq[j][1].z, wq[j][1].w};
      const uint32_t sc = e8m0_bf16x2(sq[j]);
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const uint32_t q = codes[s];
        bq[j][s][0] = bf16x2_mul(uint32_t(lut[q & 0xff]) | (uint32_t(lut[(q >> 8) & 0xff]) << 16), sc);
        bq[j][s][1] = bf16x2_mul(uint32_t(lut[(q >> 16) & 0xff]) | (uint32_t(lut[q >> 24]) << 16), sc);
      }
      wq[j][0] = nw[j][0];
      wq[j][1] = nw[j][1];
      sq[j] = ns[j];
    }
#pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
      const int rlo = 16 * mt + g, rhi = rlo + 8;
      const bool lo_ok = rlo < m, hi_ok = kHi && rhi < m;
      const uint16_t* xlo = x + int64_t(lo_ok ? rlo : 0) * ldx + 32 * t;
      const uint16_t* xhi = x + int64_t(hi_ok ? rhi : 0) * ldx + 32 * t;
      uint32_t xa[16], xb[16];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint4 v = lo_ok ? __ldg(reinterpret_cast<const uint4*>(xlo + c * 128) + q) : make_uint4(0, 0, 0, 0);
        xa[4 * q] = v.x, xa[4 * q + 1] = v.y, xa[4 * q + 2] = v.z, xa[4 * q + 3] = v.w;
        if (kHi) {
          const uint4 u = hi_ok ? __ldg(reinterpret_cast<const uint4*>(xhi + c * 128) + q) : make_uint4(0, 0, 0, 0);
          xb[4 * q] = u.x, xb[4 * q + 1] = u.y, xb[4 * q + 2] = u.z, xb[4 * q + 3] = u.w;
        } else {
          xb[4 * q] = xb[4 * q + 1] = xb[4 * q + 2] = xb[4 * q + 3] = 0;
        }
      }
#pragma unroll
      for (int j = 0; j < kTiles; ++j)
#pragma unroll
        for (int s = 0; s < 8; ++s)
          mma_bf16(acc[j][mt], xa[2 * s], xb[2 * s], xa[2 * s + 1], xb[2 * s + 1], bq[j][s][0], bq[j][s][1]);
    }
  }
#pragma unroll
  for (int j = 0; j < kTiles; ++j)
#pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
      red[warp][8 * j + 2 * t][16 * mt + g] = acc[j][mt][0];
      red[warp][8 * j + 2 * t + 1][16 * mt + g] = acc[j][mt][1];
      red[warp][8 * j + 2 * t][16 * mt + g + 8] = acc[j][mt][2];
      red[warp][8 * j + 2 * t + 1][16 * mt + g + 8] = acc[j][mt][3];
    }
  __syncthreads();
  for (int i = threadIdx.x; i < kTiles * 8 * kTok; i += blockDim.x) {
    const int r = i / kTok, tok = i % kTok, row = f0 + r;
    if (tok >= m || row >= n) continue;
    float v = 0.0f;
#pragma unroll
    for (int q = 0; q < kSplit; ++q) v += red[q][r][tok];
    y[tok * ldy + row] = __bfloat16_as_ushort(__float2bfloat16(v));
  }
}

constexpr bool mx_cfg_fits(int tiles, int split, int mt) {
  return split * tiles * 8 * (16 * mt + 1) * 4 + 512 <= 48 * 1024;
}

// BF16 weights through the same tensor-core GEMV: thread (g, t) loads its 32 values of a 128-wide chunk (64 bytes) of
// weight row g, already the B fragments of the 8 k-steps; the rest as mxfp8_mma_kernel (K over kSplit warps, kTiles
// 8-row weight tiles per block, kMT 16-row tiles of tokens sharing them).
template <int kTiles, int kSplit, bool kHi, int kMT>
__global__ void __launch_bounds__(kSplit * 32) bf16_mma_kernel(const uint16_t* __restrict__ x, int64_t ldx,
                                                              const uint16_t* __restrict__ w, uint16_t* __restrict__ y,
                                                              int64_t ldy, int m, int n, int k) {
  constexpr int kTok = 16 * kMT;
  __shared__ float red[kSplit][kTiles * 8][kTok + 1];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int f0 = blockIdx.x * kTiles * 8;
  const uint16_t* wp[kTiles];
#pragma unroll
  for (int j = 0; j < kTiles; ++j) wp[j] = w + int64_t(min(f0 + 8 * j + g, n - 1)) * k + 32 * t;
  const int chunks = k >> 7;
  float acc[kTiles][kMT][4];
#pragma unroll
  for (int j = 0; j < kTiles; ++j)
#pragma unroll
    for (int mt = 0; mt < kMT; ++mt) acc[j][mt][0] = acc[j][mt][1] = acc[j][mt][2] = acc[j][mt][3] = 0.0f;
  uint4 wq[kTiles][4];
  auto load = [&](int c, uint4 (*dw)[4]) {
#pragma unroll
    for (int j = 0; j < kTiles; ++j)
#pragma unroll
      for (int q = 0; q < 4; ++q) dw[j][q] = ldg_stream(wp[j] + c * 128 + 8 * q);
  };
  if (warp < chunks) load(warp, wq);
  for (int c = warp; c < chunks; c += kSplit) {
    uint4 nw[kTiles][4];
    if (c + kSplit < chunks) load(c + kSplit, nw);
    uint32_t bq[kTiles][16];
#pragma unroll
    for (int j = 0; j < kTiles; ++j) {
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        bq[j][4 * q] = wq[j][q].x, bq[j][4 * q + 1] = wq[j][q].y, bq[j][4 * q + 2] = wq[j][q].z, bq[j][4 * q + 3] = wq[j][q].w;
        wq[j][q] = nw[j][q];
      }
    }
#pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
      const int rlo = 16 * mt + g, rhi = rlo + 8;
      const bool lo_ok = rlo < m, hi_ok = kHi && rhi < m;
      const uint16_t* xlo = x + int64_t(lo_ok ? rlo : 0) * ldx + 32 * t;
      const uint16_t* xhi = x + int64_t(hi_ok ? rhi : 0) * ldx + 32 * t;
      uint32_t xa[16], xb[16];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint4 v = lo_ok ? __ldg(reinterpret_cast<const uint4*>(xlo + c * 128) + q) : make_uint4(0, 0, 0, 0);
        xa[4 * q] = v.x, xa[4 * q + 1] = v.y, xa[4 * q + 2] = v.z, xa[4 * q + 3] = v.w;
        if (kHi) {
          const uint4 u = hi_ok ? __ldg(reinterpret_cast<const uint4*>(xhi + c * 128) + q) : make_uint4(0, 0, 0, 0);
          xb[4 * q] = u.x, xb[4 * q + 1] = u.y, xb[4 * q + 2] = u.z, xb[4 * q + 3] = u.w;
        } else {
          xb[4 * q] = xb[4 * q + 1] = xb[4 * q + 2] = xb[4 * q + 3] = 0;
        }
      }
#pragma unroll
      for (int j = 0; j < kTiles; ++j)
#pragma unroll
        for (int s = 0; s < 8; ++s)
          mma_bf16(acc[j][mt], xa[2 * s], xb[2 * s], xa[2 * s + 1], xb[2 * s + 1], bq[j][2 * s], bq[j][2 * s + 1]);
    }
  }
#pragma unroll
  for (int j = 0; j < kTiles; ++j)
#pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
      red[warp][8 * j + 2 * t][16 * mt + g] = acc[j][mt][0];
      red[warp][8 * j + 2 * t + 1][16 * mt + g] = acc[j][mt][1];
      red[warp][8 * j + 2 * t][16 * mt + g + 8] = acc[j][mt][2];
      red[warp][8 * j + 2 * t + 1][16 * mt + g + 8] = acc[j][mt][3];
    }
  __syncthreads();
  for (int i = threadIdx.x; i < kTiles * 8 * kTok; i += blockDim.x) {
    const int r = i / kTok, tok = i % kTok, row = f0 + r;
    if (tok >= m || row >= n) continue;
    float v = 0.0f;
#pragma unroll
    for (int q = 0; q < kSplit; ++q) v += red[q][r][tok];
    y[tok * ldy + row] = __bfloat16_as_ushort(__float2bfloat16(v));
  }
}

template <int T, int S>
cudaError_t launch_bf16(const uint16_t* x, int64_t ldx, const uint16_t* w, uint16_t* y, int64_t ldy, int rows, int n,
                        int k, cudaStream_t stream) {
  const int blocks = (n + 8 * T - 1) / (8 * T), mt = (rows + 15) / 16;
  if (mt == 1 && rows <= 8)
    bf16_mma_kernel<T, S, false, 1><<<blocks, S * 32, 0, stream>>>(x, ldx, w, y, ldy, rows, n, k);
  else if (mt == 1)
    bf16_mma_kernel<T, S, true, 1><<<blocks, S * 32, 0, stream>>>(x, ldx, w, y, ldy, rows, n, k);
  else if (mt == 2)
    bf16_mma_kernel<T, S, true, 2><<<blocks, S * 32, 0, stream>>>(x, ldx, w, y, ldy, rows, n, k);
  else if constexpr (mx_cfg_fits(T, S, 4)) {
    if (mt == 3)
      bf16_mma_kernel<T, S, true, 3><<<blocks, S * 32, 0, stream>>>(x, ldx, w, y, ldy, rows, n, k);
    else
      bf16_mma_kernel<T, S, true, 4><<<blocks, S * 32, 0, stream>>>(x, ldx, w, y, ldy, rows, n, k);
  } else {
    return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

template <int T, int S>
cudaError_t launch_mx(const uint16_t* x, int64_t ldx, const uint8_t* w, const uint8_t* scale, uint16_t* y, int64_t ldy,
                      int rows, int n, int k, cudaStream_t stream) {
  const int blocks = (n + 8 * T - 1) / (8 * T), mt = (rows + 15) / 16;
  if (mt == 1 && rows <= 8)
    mxfp8_mma_kernel<T, S, false, 1><<<blocks, S * 32, 0, stream>>>(x, ldx, w, scale, y, ldy, rows, n, k);
  else if (mt == 1)
    mxfp8_mma_kernel<T, S, true, 1><<<blocks, S * 32, 0, stream>>>(x, ldx, w, scale, y, ldy, rows, n, k);
  else if (mt == 2)
    mxfp8_mma_kernel<T, S, true, 2><<<blocks, S * 32, 0, stream>>>(x, ldx, w, scale, y, ldy, rows, n, k);
  else if constexpr (mx_cfg_fits(T, S, 4)) {
    if (mt == 3)
      mxfp8_mma_kernel<T, S, true, 3><<<blocks, S * 32, 0, stream>>>(x, ldx, w, scale, y, ldy, rows, n, k);
    else
      mxfp8_mma_kernel<T, S, true, 4><<<blocks, S * 32, 0, stream>>>(x, ldx, w, scale, y, ldy, rows, n, k);
  } else {
    return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

__global__ void mxfp8_dequant_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ scale, int n, int k,
                                     uint16_t* __restrict__ out) {
  const int64_t vecs = int64_t(n) * (k >> 4);
  for (int64_t v = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; v < vecs; v += int64_t(gridDim.x) * blockDim.x) {
    const int64_t row = v / (k >> 4), col = (v % (k >> 4)) * 16;
    const uint4 q = *reinterpret_cast<const uint4*>(w + row * k + col);
    const uint32_t e = scale[row * (k >> 5) + col / 32];
    const float s = e == 0 ? exp2f(-127.0f) : __uint_as_float(e << 23);
    const uint32_t words[4] = {q.x, q.y, q.z, q.w};
    uint32_t o[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t wd = words[i >> 1] >> (16 * (i & 1));
      __nv_fp8_e4m3 a, b;
      a.__x = uint8_t(wd & 0xff);
      b.__x = uint8_t((wd >> 8) & 0xff);
      o[i] = uint32_t(__bfloat16_as_ushort(__float2bfloat16(float(a) * s))) |
             (uint32_t(__bfloat16_as_ushort(__float2bfloat16(float(b) * s))) << 16);
    }
    uint4* dst = reinterpret_cast<uint4*>(out + row * k + col);
    dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
    dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
  }
}

}  // namespace

extern "C" int blz_mxfp8_mma_default_cfg(int rows, int k, int* split, int* tiles) {
  const int mt = (rows + 15) / 16;
  *split = mt == 1 ? (rows <= 8 && k >= 5120 ? 8 : (k >= 2048 ? 4 : 2)) : 2;
  *tiles = mt == 1 ? 1 : (mt == 2 ? 2 : 4);
  return 0;
}

extern "C" int blz_mxfp8_mma_cfg_valid(int rows, int split, int tiles) {
  const int mt = (rows + 15) / 16;
  return (split == 2 || split == 4 || split == 8) && (tiles == 1 || tiles == 2 || tiles == 4) && mt >= 1 && mt <= 4 &&
         mx_cfg_fits(tiles, split, mt) && !(tiles == 4 && split == 8);
}

extern "C" cudaError_t blz_mxfp8_gemv_mma_cfg(const uint16_t* x, int64_t ldx, const uint8_t* w, const uint8_t* scale,
                                              uint16_t* y, int64_t ldy, int rows, int n, int k, int split, int tiles,
                                              cudaStream_t stream) {
  if (rows <= 0 || n <= 0) return cudaSuccess;
  if (k % 128 != 0 || rows > BLZ_MXFP8_MMA_MAX_ROWS) return cudaErrorInvalidValue;
  if (split == 0 || tiles == 0) blz_mxfp8_mma_default_cfg(rows, k, &split, &tiles);
  if (!blz_mxfp8_mma_cfg_valid(rows, split, tiles)) return cudaErrorInvalidValue;
#define BLZ_MX_S(T)                                                                          \
  switch (split) {                                                                           \
    case 2: return launch_mx<T, 2>(x, ldx, w, scale, y, ldy, rows, n, k, stream);            \
    case 4: return launch_mx<T, 4>(x, ldx, w, scale, y, ldy, rows, n, k, stream);            \
    default: return launch_mx<T, 8>(x, ldx, w, scale, y, ldy, rows, n, k, stream);           \
  }
  switch (tiles) {
    case 1: BLZ_MX_S(1)
    case 2: BLZ_MX_S(2)
    default:
      if (split == 2) return launch_mx<4, 2>(x, ldx, w, scale, y, ldy, rows, n, k, stream);
      return launch_mx<4, 4>(x, ldx, w, scale, y, ldy, rows, n, k, stream);
  }
#undef BLZ_MX_S
}

extern "C" cudaError_t blz_mxfp8_gemv_mma(const uint16_t* x, int64_t ldx, const uint8_t* w, const uint8_t* scale,
                                          uint16_t* y, int64_t ldy, int rows, int n, int k, cudaStream_t stream) {
  return blz_mxfp8_gemv_mma_cfg(x, ldx, w, scale, y, ldy, rows, n, k, 0, 0, stream);
}

extern "C" cudaError_t blz_bf16_gemv_mma_cfg(const uint16_t* x, int64_t ldx, const uint16_t* w, uint16_t* y,
                                             int64_t ldy, int rows, int n, int k, int split, int tiles,
                                             cudaStream_t stream) {
  if (rows <= 0 || n <= 0) return cudaSuccess;
  if (k % 128 != 0 || rows > BLZ_MXFP8_MMA_MAX_ROWS || ldx % 8 != 0 || reinterpret_cast<uintptr_t>(x) % 16 != 0 ||
      reinterpret_cast<uintptr_t>(w) % 16 != 0)
    return cudaErrorInvalidValue;
  if (split == 0 || tiles == 0) blz_mxfp8_mma_default_cfg(rows, k, &split, &tiles);
  if (!blz_mxfp8_mma_cfg_valid(rows, split, tiles)) return cudaErrorInvalidValue;
#define BLZ_BF_S(T)                                                                 \
  switch (split) {                                                                  \
    case 2: return launch_bf16<T, 2>(x, ldx, w, y, ldy, rows, n, k, stream);        \
    case 4: return launch_bf16<T, 4>(x, ldx, w, y, ldy, rows, n, k, stream);        \
    default: return launch_bf16<T, 8>(x, ldx, w, y, ldy, rows, n, k, stream);       \
  }
  switch (tiles) {
    case 1: BLZ_BF_S(1)
    case 2: BLZ_BF_S(2)
    default:
      if (split == 2) return launch_bf16<4, 2>(x, ldx, w, y, ldy, rows, n, k, stream);
      return launch_bf16<4, 4>(x, ldx, w, y, ldy, rows, n, k, stream);
  }
#undef BLZ_BF_S
}

extern "C" cudaError_t blz_mxfp8_weight_dequant(const uint8_t* w, const uint8_t* scale, int n, int k, uint16_t* out,
                                                cudaStream_t stream) {
  if (n <= 0) return cudaSuccess;
  if (k % 32 != 0) return cudaErrorInvalidValue;
  const int64_t vecs = int64_t(n) * (k >> 4);
  const int blocks = int((vecs + 255) / 256 < 65535 * 8 ? (vecs + 255) / 256 : 65535 * 8);
  mxfp8_dequant_kernel<<<blocks, 256, 0, stream>>>(w, scale, n, k, out);
  return cudaGetLastError();
}

extern "C" cudaError_t blz_fp8_gemv_mma(const uint16_t* x, int64_t ldx, const uint8_t* w, const float* block_scale,
                                        int block_n, const float* alpha, uint16_t* y, int64_t ldy, int rows, int n,
                                        int k, cudaStream_t stream) {
  if (rows <= 0 || n <= 0) return cudaSuccess;
  if (k % 128 != 0 || rows > BLZ_FP8_MMA_MAX_ROWS || (block_scale && (block_n <= 0 || block_n % 8 != 0)))
    return cudaErrorInvalidValue;
  static const int forced = [] {
    const char* e = getenv("BLZ_MMA_SPLIT");
    return e ? atoi(e) : 0;
  }();
  const int split = forced ? forced : (rows <= 8 && k >= 5120 ? 8 : (k >= 2048 ? 4 : 2));
  const int blocks = (n + 7) / 8;
#define BLZ_FP8_LAUNCH(S)                                                                                         \
  {                                                                                                               \
    if (block_scale) {                                                                                            \
      if (rows > 8)                                                                                               \
        fp8_mma_kernel<S, true, true><<<blocks, S * 32, 0, stream>>>(x, ldx, w, block_scale, block_n, alpha, y,  \
                                                                     ldy, rows, n, k);                            \
      else                                                                                                        \
        fp8_mma_kernel<S, false, true><<<blocks, S * 32, 0, stream>>>(x, ldx, w, block_scale, block_n, alpha, y, \
                                                                      ldy, rows, n, k);                           \
    } else {                                                                                                      \
      if (rows > 8)                                                                                               \
        fp8_mma_kernel<S, true, false><<<blocks, S * 32, 0, stream>>>(x, ldx, w, nullptr, 1, alpha, y, ldy,      \
                                                                      rows, n, k);                                \
      else                                                                                                        \
        fp8_mma_kernel<S, false, false><<<blocks, S * 32, 0, stream>>>(x, ldx, w, nullptr, 1, alpha, y, ldy,     \
                                                                       rows, n, k);                               \
    }                                                                                                             \
  }
  switch (split) {
    case 2: BLZ_FP8_LAUNCH(2) break;
    case 8: BLZ_FP8_LAUNCH(8) break;
    default: BLZ_FP8_LAUNCH(4) break;
  }
#undef BLZ_FP8_LAUNCH
  return cudaGetLastError();
}

extern "C" cudaError_t blz_fp8_weight_dequant(const uint8_t* w, const float* block_scale, int block_n,
                                              const float* alpha, int n, int k, uint16_t* out, cudaStream_t stream) {
  if (n <= 0) return cudaSuccess;
  if (k % 128 != 0) return cudaErrorInvalidValue;
  const int64_t vecs = int64_t(n) * (k >> 4);
  const int blocks = int((vecs + 255) / 256 < 65535 * 8 ? (vecs + 255) / 256 : 65535 * 8);
  fp8_dequant_kernel<<<blocks, 256, 0, stream>>>(w, block_scale, block_n, alpha, n, k, out);
  return cudaGetLastError();
}

namespace {

__global__ void mxfp8_probe_kernel(int* out) {
#ifdef BLZ_MXFP8_MMA
  *out = 1;
#else
  *out = 0;
#endif
}

// Vectorized 4-threads-per-32-element-block OCP MXFP8 quantizer (uint4 16B BF16 load + uint2 8B E4M3 store).
__global__ void __launch_bounds__(256) mxfp8_quant_rows_vec8_kernel(const uint16_t* __restrict__ x, int64_t ldx, int m,
                                                                    int k, uint8_t* __restrict__ codes,
                                                                    uint8_t* __restrict__ scales) {
  const int ks = k >> 5;
  const int64_t total_blks = int64_t(m) * ks;
  const int sub = threadIdx.x & 3;         // 0..3 -> 8 elements each inside the 32-element block
  const int blk_in_cta = threadIdx.x >> 2; // 0..63 blocks per CTA
  const int64_t stride = int64_t(gridDim.x) * 64;
  for (int64_t b = int64_t(blockIdx.x) * 64 + blk_in_cta; b < total_blks; b += stride) {
    const int64_t r = b / ks;
    const int blk = int(b % ks);
    const int col = (blk << 5) + (sub << 3);
    const uint4 u = *reinterpret_cast<const uint4*>(x + r * ldx + col);
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
    float v[8];
    float peak = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[2 * i] = __uint_as_float(w[i] << 16);
      v[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
      peak = fmaxf(peak, fmaxf(fabsf(v[2 * i]), fabsf(v[2 * i + 1])));
    }
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 1));
    peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 2));
    const unsigned bits = __float_as_uint(peak * (1.0f / 448.0f));
    unsigned e = bits >> 23;
    const unsigned mant = bits & 0x7fffffu;
    e = min(254u, e + unsigned(mant && (e || mant > 0x400000u)));
    const float inv = peak == 0.0f ? 0.0f : (e == 254u ? exp2f(-127.0f) : __uint_as_float((254u - e) << 23));
    uint32_t lo = 0, hi = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      lo |= uint32_t(__nv_fp8_e4m3(v[i] * inv).__x) << (8 * i);
      hi |= uint32_t(__nv_fp8_e4m3(v[i + 4] * inv).__x) << (8 * i);
    }
    *reinterpret_cast<uint2*>(codes + r * k + col) = make_uint2(lo, hi);
    if (sub == 0) scales[b] = uint8_t(e);
  }
}

__global__ void __launch_bounds__(256) mxfp8_quant_rows_kernel(const uint16_t* __restrict__ x, int64_t ldx, int m,
                                                               int k, uint8_t* __restrict__ codes,
                                                               uint8_t* __restrict__ scales) {
  const int ks = k >> 5;
  const int64_t total_blks = int64_t(m) * ks;
  const int lane = threadIdx.x & 31;
  const int warp_in_cta = threadIdx.x >> 5;
  const int64_t stride = int64_t(gridDim.x) * 8;
  for (int64_t b = int64_t(blockIdx.x) * 8 + warp_in_cta; b < total_blks; b += stride) {
    const int64_t r = b / ks;
    const int blk = int(b % ks);
    const int col = (blk << 5) + lane;
    const float v = __bfloat162float(__ushort_as_bfloat16(x[r * ldx + col]));
    float peak = fabsf(v);
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
    const unsigned bits = __float_as_uint(peak * (1.0f / 448.0f));
    unsigned e = bits >> 23;
    const unsigned mant = bits & 0x7fffffu;
    e = min(254u, e + unsigned(mant && (e || mant > 0x400000u)));
    const float inv = peak == 0.0f ? 0.0f : (e == 254u ? exp2f(-127.0f) : __uint_as_float((254u - e) << 23));
    codes[r * k + col] = __nv_fp8_e4m3(v * inv).__x;
    if (lane == 0) scales[b] = uint8_t(e);
  }
}

#ifdef BLZ_MXFP8_MMA
__device__ __forceinline__ void mxfp8_mma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                          uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, {%10}, {%11, %12}, {%13}, {%14, %15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "h"(uint16_t(0)), "h"(uint16_t(0)),
        "r"(sfb), "h"(uint16_t(0)), "h"(uint16_t(0)));
}

__device__ __forceinline__ void mx_cp_async16(void* dst, const void* src, bool valid) {
  const uint32_t d = uint32_t(__cvta_generic_to_shared(dst));
  const int n = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(n));
}
#endif

constexpr int kMxBM = 128, kMxBN = 128, kMxBK = 64, kMxStages = 3, kMxRow = 80, kMxThreads = 256;
constexpr int kMxTileBytes = (kMxBM + kMxBN) * kMxRow + (kMxBM + kMxBN) * 4;
constexpr int kMxSmem = kMxStages * kMxTileBytes;

__global__ void __launch_bounds__(kMxThreads) mxfp8_gemm_kernel(const uint8_t* __restrict__ xc,
                                                                const uint8_t* __restrict__ xs,
                                                                const uint8_t* __restrict__ wc,
                                                                const uint8_t* __restrict__ ws,
                                                                uint16_t* __restrict__ y, int64_t ldy, int m, int n,
                                                                int k) {
#ifdef BLZ_MXFP8_MMA
  extern __shared__ __align__(16) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp >> 2, wn = warp & 3, g = lane >> 2, t = lane & 3;
  // 2D L2-friendly tile swizzling in 8-row M-groups to reuse both A and B tiles across neighboring CTAs.
  const int grid_n = gridDim.x, grid_m = gridDim.y;
  const int linear = blockIdx.y * grid_n + blockIdx.x;
  constexpr int kGroupM = 8;
  const int group_tiles = kGroupM * grid_n;
  const int grp = linear / group_tiles;
  const int first_m = grp * kGroupM;
  const int gm = min(grid_m - first_m, kGroupM);
  const int in_grp = linear % group_tiles;
  const int bm = first_m + (in_grp % gm);
  const int bn = in_grp / gm;
  const int m0 = bm * kMxBM, n0 = bn * kMxBN;
  const int ks = k >> 5, tiles = k / kMxBK;
  auto stage = [&](int s) { return smem + s * kMxTileBytes; };
  auto load = [&](int kt, int s) {
    uint8_t* A = stage(s);
    uint8_t* B = A + kMxBM * kMxRow;
    uint8_t* SA = B + kMxBN * kMxRow;
    uint8_t* SB = SA + kMxBM * 4;
#pragma unroll
    for (int c = tid; c < kMxBM * 4; c += kMxThreads) {
      const int r = c >> 2, ch = c & 3;
      const bool va = m0 + r < m, vb = n0 + r < n;
      mx_cp_async16(A + r * kMxRow + ch * 16, xc + int64_t(va ? m0 + r : 0) * k + kt * 64 + ch * 16, va);
      mx_cp_async16(B + r * kMxRow + ch * 16, wc + int64_t(vb ? n0 + r : 0) * k + kt * 64 + ch * 16, vb);
    }
    if (tid < kMxBM) {
      const bool v = m0 + tid < m;
      const uint8_t* sp = xs + int64_t(v ? m0 + tid : 0) * ks + kt * 2;
      SA[tid * 4] = v ? sp[0] : 0;
      SA[tid * 4 + 1] = v ? sp[1] : 0;
    } else {
      const int r = tid - kMxBM;
      const bool v = n0 + r < n;
      const uint8_t* sp = ws + int64_t(v ? n0 + r : 0) * ks + kt * 2;
      SB[r * 4] = v ? sp[0] : 0;
      SB[r * 4 + 1] = v ? sp[1] : 0;
    }
  };
  float acc[4][4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;
#pragma unroll
  for (int s = 0; s < kMxStages - 1; ++s) {
    if (s < tiles) load(s, s);
    asm volatile("cp.async.commit_group;\n");
  }
  for (int kt = 0; kt < tiles; ++kt) {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(kMxStages - 2));
    __syncthreads();
    const uint8_t* A = stage(kt % kMxStages);
    const uint8_t* B = A + kMxBM * kMxRow;
    const uint8_t* SA = B + kMxBN * kMxRow;
    const uint8_t* SB = SA + kMxBM * 4;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t b[4][2], sfb[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int c = wn * 32 + j * 8 + g;
        b[j][0] = *reinterpret_cast<const uint32_t*>(B + c * kMxRow + h * 32 + t * 4);
        b[j][1] = *reinterpret_cast<const uint32_t*>(B + c * kMxRow + h * 32 + 16 + t * 4);
        sfb[j] = uint32_t(SB[c * 4 + h]);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = wm * 64 + i * 16 + g;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(A + r * kMxRow + h * 32 + t * 4);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(A + (r + 8) * kMxRow + h * 32 + t * 4);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(A + r * kMxRow + h * 32 + 16 + t * 4);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(A + (r + 8) * kMxRow + h * 32 + 16 + t * 4);
        const uint32_t sfa = uint32_t(SA[(r + (lane & 1) * 8) * 4 + h]);
#pragma unroll
        for (int j = 0; j < 4; ++j) mxfp8_mma(acc[i][j], a0, a1, a2, a3, b[j][0], b[j][1], sfa, sfb[j]);
      }
    }
    const int next = kt + kMxStages - 1;
    if (next < tiles) load(next, next % kMxStages);
    asm volatile("cp.async.commit_group;\n");
  }
  asm volatile("cp.async.wait_group 0;\n");
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r0 = m0 + wm * 64 + i * 16 + g;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c = n0 + wn * 32 + j * 8 + 2 * t;
      if (c >= n) continue;
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const int r = r0 + half * 8;
        if (r >= m) continue;
        const float v0 = acc[i][j][2 * half], v1 = acc[i][j][2 * half + 1];
        uint16_t* out = y + int64_t(r) * ldy + c;
        if (c + 1 < n && (ldy & 1) == 0) {
          *reinterpret_cast<__nv_bfloat162*>(out) = __floats2bfloat162_rn(v0, v1);
        } else {
          out[0] = __bfloat16_as_ushort(__float2bfloat16(v0));
          if (c + 1 < n) out[1] = __bfloat16_as_ushort(__float2bfloat16(v1));
        }
      }
    }
  }
#endif
}

}  // namespace

extern "C" int blz_mxfp8_gemm_supported(void) {
  constexpr int kMaxDevs = 64;
  static std::atomic<int> known[kMaxDevs] = {};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return 0;
  if (dev >= 0 && dev < kMaxDevs) {
    const int cached = known[dev].load(std::memory_order_acquire);
    if (cached != 0) return cached == 2;
  }
  int* d = nullptr;
  int v = 0;
  if (cudaMalloc(&d, 4) == cudaSuccess) {
    mxfp8_probe_kernel<<<1, 1>>>(d);
    if (cudaMemcpy(&v, d, 4, cudaMemcpyDeviceToHost) != cudaSuccess) v = 0;
    cudaFree(d);
  }
  cudaGetLastError();
  if (dev >= 0 && dev < kMaxDevs) known[dev].store(v ? 2 : 1, std::memory_order_release);
  return v;
}

extern "C" cudaError_t blz_mxfp8_quant_rows(const uint16_t* x, int64_t ldx, int m, int k, uint8_t* codes,
                                            uint8_t* scales, cudaStream_t stream) {
  if (m <= 0) return cudaSuccess;
  if (k <= 0 || (k & 31) != 0) return cudaErrorInvalidValue;
  const int64_t blks = int64_t(m) * (k >> 5);
  if ((ldx & 7) == 0 && (reinterpret_cast<uintptr_t>(x) & 15) == 0 && (reinterpret_cast<uintptr_t>(codes) & 7) == 0) {
    const int64_t ctas = (blks + 63) / 64;
    const int grid = int(ctas < 65535 * 8 ? ctas : 65535 * 8);
    mxfp8_quant_rows_vec8_kernel<<<grid, 256, 0, stream>>>(x, ldx, m, k, codes, scales);
    return cudaGetLastError();
  }
  const int64_t ctas = (blks + 7) / 8;
  const int grid = int(ctas < 65535 * 8 ? ctas : 65535 * 8);
  mxfp8_quant_rows_kernel<<<grid, 256, 0, stream>>>(x, ldx, m, k, codes, scales);
  return cudaGetLastError();
}

extern "C" cudaError_t blz_mxfp8_gemm(const uint8_t* xc, const uint8_t* xs, const uint8_t* wc, const uint8_t* ws,
                                      uint16_t* y, int64_t ldy, int m, int n, int k, cudaStream_t stream) {
  if (m <= 0 || n <= 0) return cudaSuccess;
  if (k % kMxBK != 0 || !blz_mxfp8_gemm_supported()) return cudaErrorNotSupported;
  const cudaError_t attr_err = BLZ_ENSURE_MAX_DYNAMIC_SMEM(mxfp8_gemm_kernel, kMxSmem);
  if (attr_err != cudaSuccess) return attr_err;
  const dim3 grid((n + kMxBN - 1) / kMxBN, (m + kMxBM - 1) / kMxBM);
  mxfp8_gemm_kernel<<<grid, kMxThreads, kMxSmem, stream>>>(xc, xs, wc, ws, y, ldy, m, n, k);
  return cudaGetLastError();
}
