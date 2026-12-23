#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include "blaze/canon.h"

namespace {
using B = __nv_bfloat16;

__device__ __forceinline__ B mx_round_warp(float x) {
  float peak = fabsf(x);
#pragma unroll
  for (int d = 16; d > 0; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
  unsigned bits = __float_as_uint(peak * (1.f / 448.f));
  unsigned e = bits >> 23, mant = bits & 0x7fffff;
  e = min(254u, e + unsigned(mant && (e || mant > 0x400000)));
  float inv = e ? __uint_as_float((254 - e) << 23) : 0.f;
  return B(float(__nv_fp8_e4m3(x * inv)) * __uint_as_float(e << 23));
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

// Fused wide-residual seam: optional stream_write + stream_read + RMSNorm + optional warp MXFP8 rounding.
// Each warp processes contiguous 32-element blocks so MXFP8 block rounding stays in registers with zero extra HBM traffic.
template <bool DoWrite, bool UseReg>
__global__ void __launch_bounds__(256) stream_seam_rmsnorm_kernel(
    B* __restrict__ streams, const B* __restrict__ update, const float* __restrict__ w_coeff,
    const float* __restrict__ r_coeff, const B* __restrict__ norm_w, float eps, int count, int width, int round_mx,
    B* __restrict__ out) {
  __shared__ float red[8];
  extern __shared__ float sm[];
  const int64_t row = blockIdx.x;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int nblk = width >> 5;
  float reg[UseReg ? 16 : 1];
  float ss = 0.0f;
  int it = 0;
  for (int blk = warp; blk < nblk; blk += 8, ++it) {
    const int j = (blk << 5) + lane;
    const float u = DoWrite ? float(update[row * width + j]) : 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < count; ++s) {
      B* sp = streams + (row * count + s) * width + j;
      B sv = *sp;
      if constexpr (DoWrite) {
        sv = B(fmaf(u, w_coeff[s], float(sv) * w_coeff[count + s]));
        *sp = sv;
      }
      acc = fmaf(float(sv), r_coeff[s], acc);
    }
    const float v = float(B(acc));
    if constexpr (UseReg) {
      reg[it] = v;
    } else {
      sm[j] = v;
    }
    ss += v * v;
  }
  const float inv = rsqrtf(block_reduce_sum8(ss, red) / float(width) + eps);
  it = 0;
  for (int blk = warp; blk < nblk; blk += 8, ++it) {
    const int j = (blk << 5) + lane;
    const float v = UseReg ? reg[it] : sm[j];
    B y = __float2bfloat16_rn(v * inv * float(norm_w[j]));
    if (round_mx) y = mx_round_warp(float(y));
    out[row * width + j] = y;
  }
}

// Fused cross-layer wide-residual seam: optional stream_write + dual stream_read + dual RMSNorm in one HBM pass.
template <bool DoWrite, bool UseReg>
__global__ void __launch_bounds__(256) stream_seam_rmsnorm2_kernel(
    B* __restrict__ streams, const B* __restrict__ update, const float* __restrict__ w_coeff,
    const float* __restrict__ r1_coeff, const B* __restrict__ norm1_w, const float* __restrict__ r2_coeff,
    const B* __restrict__ norm2_w, float eps, int count, int width, B* __restrict__ out1, B* __restrict__ out2) {
  __shared__ float red[2][8];
  extern __shared__ float sm[];
  const int64_t row = blockIdx.x;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int nblk = width >> 5;
  float reg1[UseReg ? 16 : 1];
  float reg2[UseReg ? 16 : 1];
  float ss1 = 0.0f, ss2 = 0.0f;
  int it = 0;
  for (int blk = warp; blk < nblk; blk += 8, ++it) {
    const int j = (blk << 5) + lane;
    const float u = DoWrite ? float(update[row * width + j]) : 0.0f;
    float acc1 = 0.0f, acc2 = 0.0f;
    for (int s = 0; s < count; ++s) {
      B* sp = streams + (row * count + s) * width + j;
      B sv = *sp;
      if constexpr (DoWrite) {
        sv = B(fmaf(u, w_coeff[s], float(sv) * w_coeff[count + s]));
        *sp = sv;
      }
      const float sf = float(sv);
      acc1 = fmaf(sf, r1_coeff[s], acc1);
      acc2 = fmaf(sf, r2_coeff[s], acc2);
    }
    const float v1 = float(B(acc1));
    const float v2 = float(B(acc2));
    if constexpr (UseReg) {
      reg1[it] = v1;
      reg2[it] = v2;
    } else {
      sm[j] = v1;
      sm[width + j] = v2;
    }
    ss1 += v1 * v1;
    ss2 += v2 * v2;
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
  for (int blk = warp; blk < nblk; blk += 8, ++it) {
    const int j = (blk << 5) + lane;
    const float v1 = UseReg ? reg1[it] : sm[j];
    const float v2 = UseReg ? reg2[it] : sm[width + j];
    out1[row * width + j] = __float2bfloat16_rn(v1 * inv1 * float(norm1_w[j]));
    out2[row * width + j] = __float2bfloat16_rn(v2 * inv2 * float(norm2_w[j]));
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

// Fused clamped_relu2 + warp-level MXFP8 activation rounding in one HBM pass.
__global__ void clamped_relu2_mx_kernel(uint16_t* __restrict__ x, int64_t total, float cap) {
  const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const uint16_t r = blaze::canon::clamped_relu2_bf16(x[idx], cap);
  const B q = mx_round_warp(blaze::canon::bf16_to_f32(r));
  x[idx] = *reinterpret_cast<const uint16_t*>(&q);
}

// Round one activation block per warp, then widen for the shared A16 matmul path.
__global__ void mx_round(B* data, int64_t blocks) {
  int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if ((idx >> 5) >= blocks) return;
  data[idx] = mx_round_warp(float(data[idx]));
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
  if (h <= 4096) {
    stream_seam_rmsnorm_kernel<false, true><<<unsigned(t), 256, 0, s>>>(
        const_cast<B*>(streams), nullptr, nullptr, r_coeff, norm_w, eps, c, h, round_mx, out);
  } else {
    stream_seam_rmsnorm_kernel<false, false><<<unsigned(t), 256, size_t(h) * sizeof(float), s>>>(
        const_cast<B*>(streams), nullptr, nullptr, r_coeff, norm_w, eps, c, h, round_mx, out);
  }
  return cudaGetLastError();
}
extern "C" cudaError_t blz_stream_write_read_rmsnorm(B* streams, const B* update, const float* w_coeff,
                                                     const float* r_coeff, const B* norm_w, float eps,
                                                     int t, int c, int h, int round_mx, B* out, cudaStream_t s) {
  if (t <= 0) return cudaSuccess;
  if (h <= 0 || h % 32 != 0 || c <= 0) return cudaErrorInvalidValue;
  if (h <= 4096) {
    stream_seam_rmsnorm_kernel<true, true><<<unsigned(t), 256, 0, s>>>(
        streams, update, w_coeff, r_coeff, norm_w, eps, c, h, round_mx, out);
  } else {
    stream_seam_rmsnorm_kernel<true, false><<<unsigned(t), 256, size_t(h) * sizeof(float), s>>>(
        streams, update, w_coeff, r_coeff, norm_w, eps, c, h, round_mx, out);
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
  const int64_t total = int64_t(t) * h;
  clamped_relu2_mx_kernel<<<unsigned((total + 255) / 256), 256, 0, s>>>(x, total, cap);
  return cudaGetLastError();
}
extern "C" cudaError_t blz_gate_silu(uint16_t* x, const B* gate, int ld, int t, int h, cudaStream_t s) {
  if (t <= 0) return cudaSuccess;
  activate<true><<<unsigned(t), 256, 0, s>>>(x, gate, ld, h, 0.f);
  return cudaGetLastError();
}
extern "C" cudaError_t blz_round_mxfp8(B* x, int n, cudaStream_t s) {
  if (n <= 0 || n % 32) return cudaErrorInvalidValue;
  mx_round<<<unsigned((int64_t(n) + 255) / 256), 256, 0, s>>>(x, int64_t(n) / 32);
  return cudaGetLastError();
}
