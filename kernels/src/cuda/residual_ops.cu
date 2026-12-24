#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include "blaze/canon.h"

namespace {
using B = __nv_bfloat16;

__device__ __forceinline__ void load_bf16x8(const B* ptr, float (&v)[8]) {
  const uint4 u = *reinterpret_cast<const uint4*>(ptr);
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[2 * i] = __uint_as_float(w[i] << 16);
    v[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
  }
}

__device__ __forceinline__ uint4 pack_bf16x8(const float (&v)[8]) {
  uint32_t w[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const __nv_bfloat162 p = __floats2bfloat162_rn(v[2 * i], v[2 * i + 1]);
    w[i] = *reinterpret_cast<const uint32_t*>(&p);
  }
  return make_uint4(w[0], w[1], w[2], w[3]);
}

// Quantize 8 floats per thread (4 adjacent threads = 1 contiguous 32-element OCP MXFP8 block) in registers.
// All 32 lanes of every warp must participate in the shuffles (inactive 4-thread groups pass peak=0).
__device__ __forceinline__ void mx_quant8_group4(const float (&v)[8], float peak, uint2& out_codes, uint8_t& out_e) {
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
  out_codes = make_uint2(lo, hi);
  out_e = uint8_t(e);
}

// Round 8 floats per thread (4 threads = 32-element MXFP8 block) to BF16-widened MXFP8 values (bit-exact with mx_round).
__device__ __forceinline__ uint4 mx_round8_group4(const float (&v)[8], float peak) {
  peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 1));
  peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 2));
  const unsigned bits = __float_as_uint(peak * (1.0f / 448.0f));
  unsigned e = bits >> 23;
  const unsigned mant = bits & 0x7fffffu;
  e = min(254u, e + unsigned(mant && (e || mant > 0x400000u)));
  const float inv = peak == 0.0f ? 0.0f : (e == 254u ? exp2f(-127.0f) : __uint_as_float((254u - e) << 23));
  const float sc = e == 0u ? exp2f(-127.0f) : __uint_as_float(e << 23);
  float q[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    q[i] = float(__nv_fp8_e4m3(v[i] * inv)) * sc;
  }
  return pack_bf16x8(q);
}

__device__ __forceinline__ float block_reduce_sum8(float v, float* red) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (lane == 0) red[warp] = v;
  __syncthreads();
  float t = lane < 8 ? red[lane] : 0.0f;
#pragma unroll
  for (int o = 4; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
  t = __shfl_sync(0xffffffffu, t, 0);
  __syncthreads();
  return t;
}

__global__ void read_streams(const B* streams, const float* factors, int count, int width, B* out) {
  int64_t row = blockIdx.x;
  for (int j = threadIdx.x; j < width; j += blockDim.x) {
    float x = 0;
    for (int s = 0; s < count; ++s) x = fmaf(float(streams[(row * count + s) * width + j]), factors[s], x);
    out[row * width + j] = B(x);
  }
}

__global__ void write_streams(B* streams, const B* update, const float* coeff, int count, int width) {
  int64_t row = blockIdx.x;
  int s = blockIdx.y;
  for (int j = threadIdx.x; j < width; j += blockDim.x) {
    auto& x = streams[(row * count + s) * width + j];
    x = B(fmaf(float(update[row * width + j]), coeff[s], float(x) * coeff[count + s]));
  }
}

// Vectorized (uint4 = 8 BF16/thread, 4 threads = 32-element MXFP8 block) fused wide-residual seam:
// optional stream_write + stream_read + RMSNorm + optional MXFP8 rounding or direct MXFP8 (codes, scales) output.
template <bool DoWrite, bool UseReg, bool OutMx>
__global__ void __launch_bounds__(256) stream_seam_rmsnorm_kernel(
    B* __restrict__ streams, const B* __restrict__ update, const float* __restrict__ w_coeff,
    const float* __restrict__ r_coeff, const B* __restrict__ norm_w, float eps, int count, int width, int round_mx,
    B* __restrict__ out, uint8_t* __restrict__ mx_codes, uint8_t* __restrict__ mx_scales) {
  __shared__ float red[8];
  extern __shared__ float sm[];
  const int64_t row = blockIdx.x;
  const int sub = threadIdx.x & 3;
  const int blk_in_cta = threadIdx.x >> 2;  // 0..63 blocks of 32 elements = 2048 elements per pass
  const int nblk = width >> 5;
  float reg[UseReg ? 4 : 1][8];
  float ss = 0.0f;
  int it = 0;
  for (int base_blk = 0; base_blk < nblk; base_blk += 64, ++it) {
    const int blk = base_blk + blk_in_cta;
    if (blk < nblk) {
      const int col = (blk << 5) + (sub << 3);
      float u[8];
      if constexpr (DoWrite) load_bf16x8(update + row * width + col, u);
      float acc[8] = {};
      for (int s = 0; s < count; ++s) {
        B* sp = streams + (row * count + s) * width + col;
        float sv[8];
        load_bf16x8(sp, sv);
        const float rc = r_coeff[s];
        if constexpr (DoWrite) {
          const float wc = w_coeff[s], dc = w_coeff[count + s];
          float nw[8];
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const B bsv = __float2bfloat16_rn(fmaf(u[e], wc, sv[e] * dc));
            nw[e] = float(bsv);
            acc[e] = fmaf(nw[e], rc, acc[e]);
          }
          *reinterpret_cast<uint4*>(sp) = pack_bf16x8(nw);
        } else {
#pragma unroll
          for (int e = 0; e < 8; ++e) acc[e] = fmaf(sv[e], rc, acc[e]);
        }
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float v = float(__float2bfloat16_rn(acc[e]));
        if constexpr (UseReg) reg[it][e] = v;
        else sm[col + e] = v;
        ss = fmaf(v, v, ss);
      }
    }
  }
  const float inv = rsqrtf(block_reduce_sum8(ss, red) / float(width) + eps);
  it = 0;
  for (int base_blk = 0; base_blk < nblk; base_blk += 64, ++it) {
    const int blk = base_blk + blk_in_cta;
    const bool active = blk < nblk;
    const int col = (blk << 5) + (sub << 3);
    float y[8] = {};
    float peak = 0.0f;
    if (active) {
      float nw[8];
      load_bf16x8(norm_w + col, nw);
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float v = UseReg ? reg[it][e] : sm[col + e];
        const float yf = float(__float2bfloat16_rn(v * inv * nw[e]));
        y[e] = yf;
        peak = fmaxf(peak, fabsf(yf));
      }
    }
    if constexpr (OutMx) {
      uint2 codes;
      uint8_t sc;
      mx_quant8_group4(y, peak, codes, sc);
      if (active) {
        *reinterpret_cast<uint2*>(mx_codes + row * width + col) = codes;
        if (sub == 0) mx_scales[row * nblk + blk] = sc;
      }
    } else if (round_mx) {
      const uint4 packed = mx_round8_group4(y, peak);
      if (active) *reinterpret_cast<uint4*>(out + row * width + col) = packed;
    } else if (active) {
      *reinterpret_cast<uint4*>(out + row * width + col) = pack_bf16x8(y);
    }
  }
}

// Vectorized (uint4 = 8 BF16/thread) fused cross-layer wide-residual seam: optional stream_write + dual read + dual RMSNorm.
template <bool DoWrite, bool UseReg>
__global__ void __launch_bounds__(256) stream_seam_rmsnorm2_kernel(
    B* __restrict__ streams, const B* __restrict__ update, const float* __restrict__ w_coeff,
    const float* __restrict__ r1_coeff, const B* __restrict__ norm1_w, const float* __restrict__ r2_coeff,
    const B* __restrict__ norm2_w, float eps, int count, int width, B* __restrict__ out1, B* __restrict__ out2) {
  __shared__ float red[2][8];
  extern __shared__ float sm[];
  const int64_t row = blockIdx.x;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int sub = threadIdx.x & 3, blk_in_cta = threadIdx.x >> 2;
  const int nblk = width >> 5;
  float reg1[UseReg ? 2 : 1][8];
  float reg2[UseReg ? 2 : 1][8];
  float ss1 = 0.0f, ss2 = 0.0f;
  int it = 0;
  for (int base_blk = 0; base_blk < nblk; base_blk += 64, ++it) {
    const int blk = base_blk + blk_in_cta;
    if (blk < nblk) {
      const int col = (blk << 5) + (sub << 3);
      float u[8];
      if constexpr (DoWrite) load_bf16x8(update + row * width + col, u);
      float acc1[8] = {}, acc2[8] = {};
      for (int s = 0; s < count; ++s) {
        B* sp = streams + (row * count + s) * width + col;
        float sv[8];
        load_bf16x8(sp, sv);
        const float r1 = r1_coeff[s], r2 = r2_coeff[s];
        if constexpr (DoWrite) {
          const float wc = w_coeff[s], dc = w_coeff[count + s];
          float nw[8];
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const float sf = float(__float2bfloat16_rn(fmaf(u[e], wc, sv[e] * dc)));
            nw[e] = sf;
            acc1[e] = fmaf(sf, r1, acc1[e]);
            acc2[e] = fmaf(sf, r2, acc2[e]);
          }
          *reinterpret_cast<uint4*>(sp) = pack_bf16x8(nw);
        } else {
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            acc1[e] = fmaf(sv[e], r1, acc1[e]);
            acc2[e] = fmaf(sv[e], r2, acc2[e]);
          }
        }
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float v1 = float(__float2bfloat16_rn(acc1[e]));
        const float v2 = float(__float2bfloat16_rn(acc2[e]));
        if constexpr (UseReg) {
          reg1[it][e] = v1;
          reg2[it][e] = v2;
        } else {
          sm[col + e] = v1;
          sm[width + col + e] = v2;
        }
        ss1 = fmaf(v1, v1, ss1);
        ss2 = fmaf(v2, v2, ss2);
      }
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    ss1 += __shfl_xor_sync(0xffffffffu, ss1, o);
    ss2 += __shfl_xor_sync(0xffffffffu, ss2, o);
  }
  if (lane == 0) {
    red[0][warp] = ss1;
    red[1][warp] = ss2;
  }
  __syncthreads();
  float t1 = lane < 8 ? red[0][lane] : 0.0f;
  float t2 = lane < 8 ? red[1][lane] : 0.0f;
#pragma unroll
  for (int o = 4; o > 0; o >>= 1) {
    t1 += __shfl_xor_sync(0xffffffffu, t1, o);
    t2 += __shfl_xor_sync(0xffffffffu, t2, o);
  }
  const float inv1 = rsqrtf(__shfl_sync(0xffffffffu, t1, 0) / float(width) + eps);
  const float inv2 = rsqrtf(__shfl_sync(0xffffffffu, t2, 0) / float(width) + eps);
  it = 0;
  for (int base_blk = 0; base_blk < nblk; base_blk += 64, ++it) {
    const int blk = base_blk + blk_in_cta;
    if (blk < nblk) {
      const int col = (blk << 5) + (sub << 3);
      float nw1[8], nw2[8], y1[8], y2[8];
      load_bf16x8(norm1_w + col, nw1);
      load_bf16x8(norm2_w + col, nw2);
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float v1 = UseReg ? reg1[it][e] : sm[col + e];
        const float v2 = UseReg ? reg2[it][e] : sm[width + col + e];
        y1[e] = v1 * inv1 * nw1[e];
        y2[e] = v2 * inv2 * nw2[e];
      }
      *reinterpret_cast<uint4*>(out1 + row * width + col) = pack_bf16x8(y1);
      *reinterpret_cast<uint4*>(out2 + row * width + col) = pack_bf16x8(y2);
    }
  }
}

__global__ void project_gates(const B* in, int stride, const B* a, const B* bias, int heads, int steps,
                              float* decay, float* beta) {
  int64_t row = blockIdx.x;
  for (int h = threadIdx.x; h < heads; h += blockDim.x) {
    const auto* x = in + row * stride;
    float z = float(x[h]) + float(bias[h]);
    int64_t i = row * heads + h;
    decay[i] = -expf(float(a[h])) * (fmaxf(z, 0.f) + log1pf(expf(-fabsf(z))));
    for (int j = 0; j < steps; ++j) beta[i * steps + j] = 1.f / (1.f + expf(-float(x[heads + h * steps + j])));
  }
}

template <bool Gated>
__global__ void activate(uint16_t* x, const B* gate, int stride, int cols, float cap) {
  const int64_t i = int64_t(blockIdx.x) * cols;
  for (int j = threadIdx.x; j < cols; j += blockDim.x) {
    if constexpr (Gated) {
      float z = float(gate[int64_t(blockIdx.x) * stride + j]);
      x[i + j] = blaze::canon::bf16_rn(blaze::canon::bf16_to_f32(x[i + j]) * (z / (1.f + expf(-z))));
    } else {
      x[i + j] = blaze::canon::clamped_relu2_bf16(x[i + j], cap);
    }
  }
}

// Vectorized 4-threads-per-32-element-block fused clamped_relu2 + MXFP8 (either BF16 in-place or direct MXFP8 codes+scales).
template <bool OutMx>
__global__ void __launch_bounds__(256) clamped_relu2_mx_vec8_kernel(uint16_t* __restrict__ x, int64_t nblks, float cap,
                                                                    uint8_t* __restrict__ codes,
                                                                    uint8_t* __restrict__ scales) {
  const int sub = threadIdx.x & 3;
  const int blk_in_cta = threadIdx.x >> 2;
  const int64_t stride = int64_t(gridDim.x) * 64;
  for (int64_t base = int64_t(blockIdx.x) * 64; base < nblks; base += stride) {
    const int64_t b = base + blk_in_cta;
    const bool active = b < nblks;
    const int64_t off = (b << 5) + (sub << 3);
    float v[8] = {};
    float peak = 0.0f;
    if (active) {
      const uint4 u = *reinterpret_cast<const uint4*>(x + off);
      const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint16_t r0 = blaze::canon::clamped_relu2_bf16(uint16_t(w[i] & 0xffffu), cap);
        const uint16_t r1 = blaze::canon::clamped_relu2_bf16(uint16_t(w[i] >> 16), cap);
        v[2 * i] = blaze::canon::bf16_to_f32(r0);
        v[2 * i + 1] = blaze::canon::bf16_to_f32(r1);
        peak = fmaxf(peak, fmaxf(v[2 * i], v[2 * i + 1]));  // ReLU^2 >= 0
      }
    }
    if constexpr (OutMx) {
      uint2 q;
      uint8_t sc;
      mx_quant8_group4(v, peak, q, sc);
      if (active) {
        *reinterpret_cast<uint2*>(codes + off) = q;
        if (sub == 0) scales[b] = sc;
      }
    } else {
      const uint4 packed = mx_round8_group4(v, peak);
      if (active) *reinterpret_cast<uint4*>(x + off) = packed;
    }
  }
}

// Vectorized 4-threads-per-32-element-block in-place MXFP8 activation rounding.
__global__ void __launch_bounds__(256) mx_round_vec8(B* __restrict__ data, int64_t blocks) {
  const int sub = threadIdx.x & 3;
  const int blk_in_cta = threadIdx.x >> 2;
  const int64_t stride = int64_t(gridDim.x) * 64;
  for (int64_t base = int64_t(blockIdx.x) * 64; base < blocks; base += stride) {
    const int64_t b = base + blk_in_cta;
    const bool active = b < blocks;
    const int64_t off = (b << 5) + (sub << 3);
    float v[8] = {};
    float peak = 0.0f;
    if (active) {
      load_bf16x8(data + off, v);
#pragma unroll
      for (int i = 0; i < 8; ++i) peak = fmaxf(peak, fabsf(v[i]));
    }
    const uint4 packed = mx_round8_group4(v, peak);
    if (active) *reinterpret_cast<uint4*>(data + off) = packed;
  }
}
}

extern "C" cudaError_t blz_stream_read(const B* in, const float* coeff, int t, int c, int h, B* out, cudaStream_t s) {
  if (t <= 0) return cudaSuccess;
  read_streams<<<unsigned(t), 256, 0, s>>>(in, coeff, c, h, out);
  return cudaGetLastError();
}
extern "C" cudaError_t blz_stream_write(B* in, const B* update, const float* coeff, int t, int c, int h, cudaStream_t s) {
  if (t <= 0) return cudaSuccess;
  write_streams<<<dim3(unsigned(t), unsigned(c)), 256, 0, s>>>(in, update, coeff, c, h);
  return cudaGetLastError();
}
extern "C" cudaError_t blz_stream_read_rmsnorm(const B* streams, const float* r_coeff, const B* norm_w, float eps,
                                               int t, int c, int h, int round_mx, B* out, cudaStream_t s) {
  if (t <= 0) return cudaSuccess;
  if (h <= 0 || h % 32 != 0 || c <= 0) return cudaErrorInvalidValue;
  if (h <= 8192) {
    stream_seam_rmsnorm_kernel<false, true, false><<<unsigned(t), 256, 0, s>>>(
        const_cast<B*>(streams), nullptr, nullptr, r_coeff, norm_w, eps, c, h, round_mx, out, nullptr, nullptr);
  } else {
    stream_seam_rmsnorm_kernel<false, false, false><<<unsigned(t), 256, size_t(h) * sizeof(float), s>>>(
        const_cast<B*>(streams), nullptr, nullptr, r_coeff, norm_w, eps, c, h, round_mx, out, nullptr, nullptr);
  }
  return cudaGetLastError();
}
extern "C" cudaError_t blz_stream_write_read_rmsnorm(B* streams, const B* update, const float* w_coeff,
                                                     const float* r_coeff, const B* norm_w, float eps,
                                                     int t, int c, int h, int round_mx, B* out, cudaStream_t s) {
  if (t <= 0) return cudaSuccess;
  if (h <= 0 || h % 32 != 0 || c <= 0) return cudaErrorInvalidValue;
  if (h <= 8192) {
    stream_seam_rmsnorm_kernel<true, true, false><<<unsigned(t), 256, 0, s>>>(
        streams, update, w_coeff, r_coeff, norm_w, eps, c, h, round_mx, out, nullptr, nullptr);
  } else {
    stream_seam_rmsnorm_kernel<true, false, false><<<unsigned(t), 256, size_t(h) * sizeof(float), s>>>(
        streams, update, w_coeff, r_coeff, norm_w, eps, c, h, round_mx, out, nullptr, nullptr);
  }
  return cudaGetLastError();
}
extern "C" cudaError_t blz_stream_write_read_rmsnorm_mxfp8(B* streams, const B* update, const float* w_coeff,
                                                           const float* r_coeff, const B* norm_w, float eps,
                                                           int t, int c, int h, uint8_t* codes, uint8_t* scales,
                                                           cudaStream_t s) {
  if (t <= 0) return cudaSuccess;
  if (h <= 0 || h % 32 != 0 || c <= 0) return cudaErrorInvalidValue;
  if (h <= 8192) {
    stream_seam_rmsnorm_kernel<true, true, true><<<unsigned(t), 256, 0, s>>>(
        streams, update, w_coeff, r_coeff, norm_w, eps, c, h, 1, nullptr, codes, scales);
  } else {
    stream_seam_rmsnorm_kernel<true, false, true><<<unsigned(t), 256, size_t(h) * sizeof(float), s>>>(
        streams, update, w_coeff, r_coeff, norm_w, eps, c, h, 1, nullptr, codes, scales);
  }
  return cudaGetLastError();
}
extern "C" cudaError_t blz_stream_read2_rmsnorm(const B* streams, const float* r1_coeff, const B* norm1_w,
                                                const float* r2_coeff, const B* norm2_w, float eps, int t, int c, int h,
                                                B* out1, B* out2, cudaStream_t s) {
  if (t <= 0) return cudaSuccess;
  if (h <= 0 || h % 32 != 0 || c <= 0) return cudaErrorInvalidValue;
  if (h <= 4096) {
    stream_seam_rmsnorm2_kernel<false, true><<<unsigned(t), 256, 0, s>>>(
        const_cast<B*>(streams), nullptr, nullptr, r1_coeff, norm1_w, r2_coeff, norm2_w, eps, c, h, out1, out2);
  } else {
    stream_seam_rmsnorm2_kernel<false, false><<<unsigned(t), 256, size_t(2) * h * sizeof(float), s>>>(
        const_cast<B*>(streams), nullptr, nullptr, r1_coeff, norm1_w, r2_coeff, norm2_w, eps, c, h, out1, out2);
  }
  return cudaGetLastError();
}
extern "C" cudaError_t blz_stream_write_read2_rmsnorm(B* streams, const B* update, const float* w_coeff,
                                                      const float* r1_coeff, const B* norm1_w, const float* r2_coeff,
                                                      const B* norm2_w, float eps, int t, int c, int h, B* out1,
                                                      B* out2, cudaStream_t s) {
  if (t <= 0) return cudaSuccess;
  if (h <= 0 || h % 32 != 0 || c <= 0) return cudaErrorInvalidValue;
  if (h <= 4096) {
    stream_seam_rmsnorm2_kernel<true, true><<<unsigned(t), 256, 0, s>>>(
        streams, update, w_coeff, r1_coeff, norm1_w, r2_coeff, norm2_w, eps, c, h, out1, out2);
  } else {
    stream_seam_rmsnorm2_kernel<true, false><<<unsigned(t), 256, size_t(2) * h * sizeof(float), s>>>(
        streams, update, w_coeff, r1_coeff, norm1_w, r2_coeff, norm2_w, eps, c, h, out1, out2);
  }
  return cudaGetLastError();
}
extern "C" cudaError_t blz_delta_gates(const B* in, int ld, const B* a, const B* bias, int t, int h, int u,
                                       float* g, float* beta, cudaStream_t s) {
  if (t <= 0) return cudaSuccess;
  project_gates<<<unsigned(t), 64, 0, s>>>(in, ld, a, bias, h, u, g, beta);
  return cudaGetLastError();
}
extern "C" cudaError_t blz_clamped_relu2(uint16_t* x, int t, int h, float cap, cudaStream_t s) {
  if (t <= 0) return cudaSuccess;
  activate<false><<<unsigned(t), 256, 0, s>>>(x, nullptr, 0, h, cap);
  return cudaGetLastError();
}
extern "C" cudaError_t blz_clamped_relu2_mx(uint16_t* x, int t, int h, float cap, cudaStream_t s) {
  if (t <= 0) return cudaSuccess;
  if (h <= 0 || h % 32 != 0) return cudaErrorInvalidValue;
  const int64_t nblks = int64_t(t) * (h >> 5);
  const int64_t ctas = (nblks + 63) / 64;
  const int grid = int(ctas < 65535 * 8 ? ctas : 65535 * 8);
  clamped_relu2_mx_vec8_kernel<false><<<grid, 256, 0, s>>>(x, nblks, cap, nullptr, nullptr);
  return cudaGetLastError();
}
extern "C" cudaError_t blz_clamped_relu2_to_mxfp8(const uint16_t* x, int t, int h, float cap, uint8_t* codes,
                                                  uint8_t* scales, cudaStream_t s) {
  if (t <= 0) return cudaSuccess;
  if (h <= 0 || h % 32 != 0) return cudaErrorInvalidValue;
  const int64_t nblks = int64_t(t) * (h >> 5);
  const int64_t ctas = (nblks + 63) / 64;
  const int grid = int(ctas < 65535 * 8 ? ctas : 65535 * 8);
  clamped_relu2_mx_vec8_kernel<true><<<grid, 256, 0, s>>>(const_cast<uint16_t*>(x), nblks, cap, codes, scales);
  return cudaGetLastError();
}
extern "C" cudaError_t blz_gate_silu(uint16_t* x, const B* gate, int ld, int t, int h, cudaStream_t s) {
  if (t <= 0) return cudaSuccess;
  activate<true><<<unsigned(t), 256, 0, s>>>(x, gate, ld, h, 0.f);
  return cudaGetLastError();
}
extern "C" cudaError_t blz_round_mxfp8(B* x, int n, cudaStream_t s) {
  if (n <= 0 || n % 32) return cudaErrorInvalidValue;
  const int64_t nblks = int64_t(n) >> 5;
  const int64_t ctas = (nblks + 63) / 64;
  const int grid = int(ctas < 65535 * 8 ? ctas : 65535 * 8);
  mx_round_vec8<<<grid, 256, 0, s>>>(x, nblks);
  return cudaGetLastError();
}
