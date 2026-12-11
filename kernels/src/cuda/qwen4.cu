// Qwen4-Exp layer-structure kernels (blaze/qwen4.h).

#include <cuda_bf16.h>

#include "blaze/qwen4.h"

namespace {

__global__ void ngram_commit_kernel(int64_t* hist, int64_t previous, int64_t last, bool single) {
  hist[0] = single ? hist[1] : previous;
  hist[1] = last;
}

constexpr int kThreads = 256;

__device__ __forceinline__ float bf(uint16_t v) { return __uint_as_float(uint32_t(v) << 16); }
__device__ __forceinline__ uint16_t to_bf(float v) { return __bfloat16_as_ushort(__float2bfloat16(v)); }

__device__ __forceinline__ void unpack8(const uint4& v, float f[8]) {
  const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    f[2 * i] = __uint_as_float(w[i] << 16);
    f[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
  }
}

__device__ __forceinline__ uint4 pack8(const float f[8]) {
  uint32_t w[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(f[2 * i], f[2 * i + 1]);
    w[i] = *reinterpret_cast<const uint32_t*>(&h);
  }
  return make_uint4(w[0], w[1], w[2], w[3]);
}

template <int N, int Threads = kThreads>
__device__ __forceinline__ void block_sum(float (&v)[N], float (*red)[Threads / 32]) {
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
#pragma unroll
  for (int i = 0; i < N; ++i) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v[i] += __shfl_xor_sync(0xffffffffu, v[i], o);
    if (lane == 0) red[i][warp] = v[i];
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < N; ++i) {
    float t = 0.0f;
#pragma unroll
    for (int w = 0; w < Threads / 32; ++w) t += red[i][w];
    v[i] = t;
  }
}

// One block per (row, group).
__global__ void __launch_bounds__(kThreads) grouped_rmsnorm_kernel(const uint16_t* __restrict__ x,
                                                                   const uint16_t* __restrict__ w, float eps,
                                                                   int groups, int dim, uint16_t* __restrict__ out) {
  __shared__ float red[1][kThreads / 32];
  const int64_t row = blockIdx.x / groups;
  const int g = blockIdx.x % groups;
  const uint16_t* xr = x + (row * groups + g) * dim;
  const uint16_t* wr = w + int64_t(g) * dim;
  float ss[1] = {0.0f};
  if ((dim & 7) == 0) {
    const int vecs = dim >> 3;
    const uint4* xv = reinterpret_cast<const uint4*>(xr);
    const uint4* wv = reinterpret_cast<const uint4*>(wr);
    uint4* ov = reinterpret_cast<uint4*>(out + (row * groups + g) * dim);
    if (vecs <= kThreads) {
      float vf[8];
      if (threadIdx.x < vecs) {
        unpack8(xv[threadIdx.x], vf);
#pragma unroll
        for (int k = 0; k < 8; ++k) ss[0] = fmaf(vf[k], vf[k], ss[0]);
      }
      block_sum(ss, red);
      const float inv = rsqrtf(ss[0] / float(dim) + eps);
      if (threadIdx.x < vecs) {
        float wf[8], outf[8];
        unpack8(wv[threadIdx.x], wf);
#pragma unroll
        for (int k = 0; k < 8; ++k) outf[k] = vf[k] * inv * (1.0f + wf[k]);
        ov[threadIdx.x] = pack8(outf);
      }
    } else {
      for (int i = threadIdx.x; i < vecs; i += kThreads) {
        float vf[8];
        unpack8(xv[i], vf);
#pragma unroll
        for (int k = 0; k < 8; ++k) ss[0] += vf[k] * vf[k];
      }
      block_sum(ss, red);
      const float inv = rsqrtf(ss[0] / float(dim) + eps);
      for (int i = threadIdx.x; i < vecs; i += kThreads) {
        float vf[8], wf[8], outf[8];
        unpack8(xv[i], vf);
        unpack8(wv[i], wf);
#pragma unroll
        for (int k = 0; k < 8; ++k) outf[k] = vf[k] * inv * (1.0f + wf[k]);
        ov[i] = pack8(outf);
      }
    }
  } else {
    for (int i = threadIdx.x; i < dim; i += kThreads) {
      const float v = bf(xr[i]);
      ss[0] += v * v;
    }
    block_sum(ss, red);
    const float inv = rsqrtf(ss[0] / float(dim) + eps);
    uint16_t* o = out + (row * groups + g) * dim;
    for (int i = threadIdx.x; i < dim; i += kThreads) o[i] = to_bf(bf(xr[i]) * inv * (1.0f + bf(wr[i])));
  }
}

template <int HC>
__global__ void __launch_bounds__(kThreads) hc_combine_kernel(uint16_t* __restrict__ streams,
                                                              const uint16_t* __restrict__ normed,
                                                              const uint16_t* __restrict__ inject,
                                                              const uint16_t* __restrict__ y, int64_t ld_y, int dim) {
  __shared__ float red[HC][kThreads / 32];
  const int64_t row = blockIdx.x;
  const int width = HC * dim;
  const uint16_t* nr = normed + row * width;
  float acc[HC];
#pragma unroll
  for (int c = 0; c < HC; ++c) acc[c] = 0.0f;
  if ((dim & 7) == 0 && (ld_y & 7) == 0) {
    const int vec_w = width >> 3, vec_d = dim >> 3;
    const uint4* nrv = reinterpret_cast<const uint4*>(nr);
    for (int i = threadIdx.x; i < vec_w; i += kThreads) {
      float vf[8];
      unpack8(nrv[i], vf);
#pragma unroll
      for (int c = 0; c < HC; ++c) {
        float inf[8];
        unpack8(reinterpret_cast<const uint4*>(inject + int64_t(c) * width)[i], inf);
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[c] = fmaf(vf[k], inf[k], acc[c]);
      }
    }
    block_sum(acc, red);
    float a[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) a[c] = 2.0f / (1.0f + __expf(-acc[c] / float(HC)));
    uint4* srv = reinterpret_cast<uint4*>(streams + row * width);
    const uint4* yrv = reinterpret_cast<const uint4*>(y + row * ld_y);
    for (int i = threadIdx.x; i < vec_w; i += kThreads) {
      const int c = i / vec_d;
      const float ac = a[c];
      float sf[8], yf[8], outf[8];
      unpack8(srv[i], sf);
      unpack8(yrv[i - c * vec_d], yf);
#pragma unroll
      for (int k = 0; k < 8; ++k) outf[k] = sf[k] + ac * yf[k];
      srv[i] = pack8(outf);
    }
  } else {
    for (int i = threadIdx.x; i < width; i += kThreads) {
      const float v = bf(nr[i]);
#pragma unroll
      for (int c = 0; c < HC; ++c) acc[c] = fmaf(v, bf(inject[int64_t(c) * width + i]), acc[c]);
    }
    block_sum(acc, red);
    float a[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) a[c] = 2.0f / (1.0f + __expf(-acc[c] / float(HC)));
    uint16_t* sr = streams + row * width;
    const uint16_t* yr = y + row * ld_y;
    for (int i = threadIdx.x; i < width; i += kThreads) {
      const int c = i / dim;
      sr[i] = to_bf(bf(sr[i]) + a[c] * bf(yr[i - c * dim]));
    }
  }
}

// Split combine for few rows (decode): partial gate dot products over kGateChunk columns per block, then every
// block of the apply sums the partials (fixed order, deterministic) and updates its columns.
// kGateChunk = 1024 BF16 = 128 uint4 vectors -> kSplitThreads = 128 keeps 100% of lanes active (zero idle warps!).
constexpr int kGateChunk = 1024;
constexpr int kSplitThreads = 128;

template <int HC>
__global__ void __launch_bounds__(kSplitThreads) hc_gate_partial_kernel(const uint16_t* __restrict__ normed,
                                                                        const uint16_t* __restrict__ inject, int width,
                                                                        float* __restrict__ partial) {
  __shared__ float red[HC][kSplitThreads / 32];
  const int row = blockIdx.y, chunk = blockIdx.x;
  const uint16_t* nr = normed + int64_t(row) * width;
  float acc[HC];
#pragma unroll
  for (int c = 0; c < HC; ++c) acc[c] = 0.0f;
  const int i0 = chunk * kGateChunk, i1 = min(width, i0 + kGateChunk);
  if ((width & 7) == 0) {
    const int v0 = i0 >> 3, v1 = i1 >> 3;
    const uint4* nrv = reinterpret_cast<const uint4*>(nr);
    for (int i = v0 + threadIdx.x; i < v1; i += kSplitThreads) {
      float vf[8];
      unpack8(nrv[i], vf);
#pragma unroll
      for (int c = 0; c < HC; ++c) {
        float inf[8];
        unpack8(reinterpret_cast<const uint4*>(inject + int64_t(c) * width)[i], inf);
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[c] = fmaf(vf[k], inf[k], acc[c]);
      }
    }
  } else {
    for (int i = i0 + threadIdx.x; i < i1; i += kSplitThreads) {
      const float v = bf(nr[i]);
#pragma unroll
      for (int c = 0; c < HC; ++c) acc[c] = fmaf(v, bf(inject[int64_t(c) * width + i]), acc[c]);
    }
  }
  block_sum<HC, kSplitThreads>(acc, red);
  if (threadIdx.x < HC) partial[(int64_t(row) * gridDim.x + chunk) * HC + threadIdx.x] = acc[threadIdx.x];
}

template <int HC>
__global__ void __launch_bounds__(kSplitThreads) hc_apply_kernel(uint16_t* __restrict__ streams,
                                                                 const float* __restrict__ partial, int chunks,
                                                                 const uint16_t* __restrict__ y, int64_t ld_y,
                                                                 int dim) {
  __shared__ float a[HC];
  const int row = blockIdx.y;
  if (threadIdx.x < HC) {
    float t = 0.0f;
    for (int k = 0; k < chunks; ++k) t += partial[(int64_t(row) * chunks + k) * HC + threadIdx.x];
    a[threadIdx.x] = 2.0f / (1.0f + __expf(-t / float(HC)));
  }
  __syncthreads();
  const int width = HC * dim;
  if ((dim & 7) == 0 && (ld_y & 7) == 0) {
    const int vec_w = width >> 3, vec_d = dim >> 3;
    uint4* srv = reinterpret_cast<uint4*>(streams + int64_t(row) * width);
    const uint4* yrv = reinterpret_cast<const uint4*>(y + int64_t(row) * ld_y);
    for (int i = blockIdx.x * kSplitThreads + threadIdx.x; i < vec_w; i += gridDim.x * kSplitThreads) {
      const int c = i / vec_d;
      const float ac = a[c];
      float sf[8], yf[8], outf[8];
      unpack8(srv[i], sf);
      unpack8(yrv[i - c * vec_d], yf);
#pragma unroll
      for (int k = 0; k < 8; ++k) outf[k] = sf[k] + ac * yf[k];
      srv[i] = pack8(outf);
    }
  } else {
    uint16_t* sr = streams + int64_t(row) * width;
    const uint16_t* yr = y + int64_t(row) * ld_y;
    for (int i = blockIdx.x * kSplitThreads + threadIdx.x; i < width; i += gridDim.x * kSplitThreads) {
      const int c = i / dim;
      sr[i] = to_bf(bf(sr[i]) + a[c] * bf(yr[i - c * dim]));
    }
  }
}

// Fused apply + grouped RMSNorm for split-gate decode: grid (HC, rows), block kThreads.
// Keeps the rounded BF16 stream row in registers when dim <= 8 * kThreads (2048), eliminating DRAM re-reads of streams.
template <int HC>
__global__ void __launch_bounds__(kThreads) hc_apply_norm_kernel(uint16_t* __restrict__ streams,
                                                                 const float* __restrict__ partial, int chunks,
                                                                 const uint16_t* __restrict__ y, int64_t ld_y,
                                                                 const uint16_t* __restrict__ next_w, float eps,
                                                                 int dim, uint16_t* __restrict__ next_normed) {
  __shared__ float s_a;
  __shared__ float red[1][kThreads / 32];
  const int c = blockIdx.x, row = blockIdx.y;
  if (threadIdx.x == 0) {
    float t = 0.0f;
    for (int k = 0; k < chunks; ++k) t += partial[(int64_t(row) * chunks + k) * HC + c];
    s_a = 2.0f / (1.0f + __expf(-t / float(HC)));
  }
  __syncthreads();
  const float ac = s_a;
  const int vec_d = dim >> 3;
  uint4* srv = reinterpret_cast<uint4*>(streams + (int64_t(row) * HC + c) * dim);
  const uint4* yrv = reinterpret_cast<const uint4*>(y + int64_t(row) * ld_y);
  const uint4* wv = reinterpret_cast<const uint4*>(next_w + int64_t(c) * dim);
  uint4* ov = reinterpret_cast<uint4*>(next_normed + (int64_t(row) * HC + c) * dim);
  float ss[1] = {0.0f};
  if (vec_d <= kThreads) {
    float nf[8];
    if (threadIdx.x < vec_d) {
      float sf[8], yf[8], outf[8];
      unpack8(srv[threadIdx.x], sf);
      unpack8(yrv[threadIdx.x], yf);
#pragma unroll
      for (int k = 0; k < 8; ++k) outf[k] = sf[k] + ac * yf[k];
      const uint4 packed = pack8(outf);
      srv[threadIdx.x] = packed;
      unpack8(packed, nf);
#pragma unroll
      for (int k = 0; k < 8; ++k) ss[0] += nf[k] * nf[k];
    }
    block_sum<1, kThreads>(ss, red);
    if (threadIdx.x < vec_d) {
      const float inv = rsqrtf(ss[0] / float(dim) + eps);
      float wf[8], outf[8];
      unpack8(wv[threadIdx.x], wf);
#pragma unroll
      for (int k = 0; k < 8; ++k) outf[k] = nf[k] * inv * (1.0f + wf[k]);
      ov[threadIdx.x] = pack8(outf);
    }
    return;
  }
  for (int i = threadIdx.x; i < vec_d; i += kThreads) {
    float sf[8], yf[8], outf[8], nf[8];
    unpack8(srv[i], sf);
    unpack8(yrv[i], yf);
#pragma unroll
    for (int k = 0; k < 8; ++k) outf[k] = sf[k] + ac * yf[k];
    const uint4 packed = pack8(outf);
    srv[i] = packed;
    unpack8(packed, nf);
#pragma unroll
    for (int k = 0; k < 8; ++k) ss[0] += nf[k] * nf[k];
  }
  block_sum<1, kThreads>(ss, red);
  const float inv = rsqrtf(ss[0] / float(dim) + eps);
  for (int i = threadIdx.x; i < vec_d; i += kThreads) {
    float nf[8], wf[8], outf[8];
    unpack8(srv[i], nf);
    unpack8(wv[i], wf);
#pragma unroll
    for (int k = 0; k < 8; ++k) outf[k] = nf[k] * inv * (1.0f + wf[k]);
    ov[i] = pack8(outf);
  }
}

// Fused HC combine + next grouped RMSNorm for prefill rows when dim <= 8 * kThreads: grid (rows), block kThreads.
// All reads of `normed` finish prior to the first block_sum barrier, so `next_normed` may alias `normed`.
template <int HC>
__global__ void __launch_bounds__(kThreads) hc_combine_norm_kernel(uint16_t* __restrict__ streams,
                                                                   const uint16_t* __restrict__ normed,
                                                                   const uint16_t* __restrict__ inject,
                                                                   const uint16_t* __restrict__ y, int64_t ld_y,
                                                                   const uint16_t* __restrict__ next_w, float eps,
                                                                   int dim, uint16_t* __restrict__ next_normed) {
  __shared__ float red[HC][kThreads / 32];
  const int64_t row = blockIdx.x;
  const int width = HC * dim;
  const int vec_w = width >> 3, vec_d = dim >> 3;
  const uint4* nrv = reinterpret_cast<const uint4*>(normed + row * width);
  float acc[HC];
#pragma unroll
  for (int c = 0; c < HC; ++c) acc[c] = 0.0f;
  for (int i = threadIdx.x; i < vec_w; i += kThreads) {
    float vf[8];
    unpack8(nrv[i], vf);
#pragma unroll
    for (int c = 0; c < HC; ++c) {
      float inf[8];
      unpack8(reinterpret_cast<const uint4*>(inject + int64_t(c) * width)[i], inf);
#pragma unroll
      for (int k = 0; k < 8; ++k) acc[c] = fmaf(vf[k], inf[k], acc[c]);
    }
  }
  block_sum<HC>(acc, red);
  float a[HC], ss[HC];
  uint4 saved[HC];
#pragma unroll
  for (int c = 0; c < HC; ++c) {
    a[c] = 2.0f / (1.0f + __expf(-acc[c] / float(HC)));
    ss[c] = 0.0f;
  }
  uint4* srv = reinterpret_cast<uint4*>(streams + row * width);
  const uint4* yrv = reinterpret_cast<const uint4*>(y + row * ld_y);
  if (threadIdx.x < vec_d) {
    float yf[8];
    unpack8(yrv[threadIdx.x], yf);
#pragma unroll
    for (int c = 0; c < HC; ++c) {
      float sf[8], outf[8], nf[8];
      unpack8(srv[c * vec_d + threadIdx.x], sf);
      const float ac = a[c];
#pragma unroll
      for (int k = 0; k < 8; ++k) outf[k] = sf[k] + ac * yf[k];
      const uint4 packed = pack8(outf);
      srv[c * vec_d + threadIdx.x] = packed;
      saved[c] = packed;
      unpack8(packed, nf);
#pragma unroll
      for (int k = 0; k < 8; ++k) ss[c] += nf[k] * nf[k];
    }
  }
  block_sum<HC>(ss, red);
  if (threadIdx.x < vec_d) {
    uint4* ov = reinterpret_cast<uint4*>(next_normed + row * width);
#pragma unroll
    for (int c = 0; c < HC; ++c) {
      const float inv = rsqrtf(ss[c] / float(dim) + eps);
      float nf[8], wf[8], outf[8];
      unpack8(saved[c], nf);
      unpack8(reinterpret_cast<const uint4*>(next_w + int64_t(c) * dim)[threadIdx.x], wf);
#pragma unroll
      for (int k = 0; k < 8; ++k) outf[k] = nf[k] * inv * (1.0f + wf[k]);
      ov[c * vec_d + threadIdx.x] = pack8(outf);
    }
  }
}

__global__ void hc_widen_kernel(const uint16_t* __restrict__ x, int rows, int hc, int dim,
                                uint16_t* __restrict__ streams) {
  const int64_t total = int64_t(rows) * hc * dim;
  for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += int64_t(gridDim.x) * blockDim.x) {
    const int64_t row = i / (int64_t(hc) * dim), col = i % dim;
    streams[i] = x[row * dim + col];
  }
}

__device__ __forceinline__ int64_t window_token(const int64_t* tokens, const int64_t* h, int start, int k) {
  return k < 2 ? h[k] : tokens[start + k - 2];
}

__global__ void ngram_hash_kernel(const int64_t* __restrict__ tokens, const int32_t* __restrict__ seq_start,
                                  const int32_t* __restrict__ slots, int seqs, const int64_t* __restrict__ hist,
                                  const int64_t* __restrict__ mult, const int64_t* __restrict__ sizes,
                                  const int64_t* __restrict__ offsets, int heads_per_ngram, int64_t eos,
                                  int64_t* __restrict__ ids) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= seq_start[seqs]) return;
  int s = 0;
  while (seq_start[s + 1] <= j) ++s;
  const int start = seq_start[s], i = j - start;
  const int64_t* h = hist + int64_t(slots[s]) * 2;
  const int64_t w0 = window_token(tokens, h, start, i), w1 = window_token(tokens, h, start, i + 1),
                w2 = window_token(tokens, h, start, i + 2);
  // An n-gram stops at an EOS before the current token: SGLang's _shift_right_ignore_eos on the last window column.
  const int reach = w1 == eos ? 0 : (w0 == eos ? 1 : 2);
  const uint64_t t0 = uint64_t(w2), t1 = uint64_t(reach >= 1 ? w1 : eos), t2 = uint64_t(reach >= 2 ? w0 : eos);
  const uint64_t mix2 = (t0 * uint64_t(mult[0])) ^ (t1 * uint64_t(mult[1]));
  const uint64_t mix3 = mix2 ^ (t2 * uint64_t(mult[2]));
  int64_t* out = ids + int64_t(j) * 2 * heads_per_ngram;
  for (int hh = 0; hh < 2 * heads_per_ngram; ++hh) {
    const int64_t mix = int64_t(hh < heads_per_ngram ? mix2 : mix3);
    int64_t r = mix % sizes[hh];
    if (r < 0) r += sizes[hh];
    out[hh] = r + offsets[hh];
  }
}

__global__ void ngram_hist_kernel(const int64_t* __restrict__ tokens, const int32_t* __restrict__ seq_start,
                                  const int32_t* __restrict__ slots, int seqs, int64_t* __restrict__ hist) {
  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= seqs) return;
  const int start = seq_start[s], n = seq_start[s + 1] - start;
  int64_t* h = hist + int64_t(slots[s]) * 2;
  const int64_t a = window_token(tokens, h, start, n), b = window_token(tokens, h, start, n + 1);
  h[0] = a;
  h[1] = b;
}

// One block per (row, stream).
__global__ void __launch_bounds__(kThreads) ple_gate_kernel(const uint16_t* __restrict__ key_n,
                                                            const uint16_t* __restrict__ query_n,
                                                            const uint16_t* __restrict__ value, int hc, int dim,
                                                            uint16_t* __restrict__ gated) {
  __shared__ float red[1][kThreads / 32];
  const int64_t row = blockIdx.x / hc;
  const int c = blockIdx.x % hc;
  const int64_t base = (row * hc + c) * dim;
  float d[1] = {0.0f};
  if ((dim & 7) == 0) {
    const int vecs = dim >> 3;
    const uint4* kv = reinterpret_cast<const uint4*>(key_n + base);
    const uint4* qv = reinterpret_cast<const uint4*>(query_n + base);
    for (int i = threadIdx.x; i < vecs; i += kThreads) {
      float kf[8], qf[8];
      unpack8(kv[i], kf);
      unpack8(qv[i], qf);
#pragma unroll
      for (int k = 0; k < 8; ++k) d[0] = fmaf(kf[k], qf[k], d[0]);
    }
    block_sum(d, red);
    const float x = d[0] * rsqrtf(float(dim));
    const float sq = copysignf(sqrtf(fmaxf(fabsf(x), 1e-6f)), x);
    const float g = 1.0f / (1.0f + __expf(-sq));
    const uint4* vv = reinterpret_cast<const uint4*>(value + row * dim);
    uint4* gv = reinterpret_cast<uint4*>(gated + base);
    for (int i = threadIdx.x; i < vecs; i += kThreads) {
      float vf[8], outf[8];
      unpack8(vv[i], vf);
#pragma unroll
      for (int k = 0; k < 8; ++k) outf[k] = g * vf[k];
      gv[i] = pack8(outf);
    }
  } else {
    for (int i = threadIdx.x; i < dim; i += kThreads) d[0] = fmaf(bf(key_n[base + i]), bf(query_n[base + i]), d[0]);
    block_sum(d, red);
    const float x = d[0] * rsqrtf(float(dim));
    const float sq = copysignf(sqrtf(fmaxf(fabsf(x), 1e-6f)), x);
    const float g = 1.0f / (1.0f + __expf(-sq));
    const uint16_t* vr = value + row * dim;
    for (int i = threadIdx.x; i < dim; i += kThreads) gated[base + i] = to_bf(g * bf(vr[i]));
  }
}

// Fused PLE gate + conv grouped RMSNorm (one block per (row, stream); dim % 8 == 0, dim <= 4096).
// Keeps the rounded BF16 gated row in dynamic shared memory (dim * 2 bytes = 4 KiB for dim=2048) to eliminate
// reading `gated` back from global memory for `norm_conv`.
__global__ void __launch_bounds__(kThreads) ple_gate_norm_kernel(const uint16_t* __restrict__ key_n,
                                                                 const uint16_t* __restrict__ query_n,
                                                                 const uint16_t* __restrict__ value,
                                                                 const uint16_t* __restrict__ norm_conv, float eps,
                                                                 int hc, int dim, uint16_t* __restrict__ gated,
                                                                 uint16_t* __restrict__ gated_n) {
  extern __shared__ __align__(16) uint4 sm_gated[];
  __shared__ float red[1][kThreads / 32];
  const int64_t row = blockIdx.x / hc;
  const int c = blockIdx.x % hc;
  const int64_t base = (row * hc + c) * dim;
  const int vecs = dim >> 3;
  const uint4* kv = reinterpret_cast<const uint4*>(key_n + base);
  const uint4* qv = reinterpret_cast<const uint4*>(query_n + base);
  float d[1] = {0.0f};
  for (int i = threadIdx.x; i < vecs; i += kThreads) {
    float kf[8], qf[8];
    unpack8(kv[i], kf);
    unpack8(qv[i], qf);
#pragma unroll
    for (int k = 0; k < 8; ++k) d[0] = fmaf(kf[k], qf[k], d[0]);
  }
  block_sum(d, red);
  const float x = d[0] * rsqrtf(float(dim));
  const float sq = copysignf(sqrtf(fmaxf(fabsf(x), 1e-6f)), x);
  const float g = 1.0f / (1.0f + __expf(-sq));

  const uint4* vv = reinterpret_cast<const uint4*>(value + row * dim);
  uint4* gv = reinterpret_cast<uint4*>(gated + base);
  float ss[1] = {0.0f};
  for (int i = threadIdx.x; i < vecs; i += kThreads) {
    float vf[8], outf[8], rf[8];
    unpack8(vv[i], vf);
#pragma unroll
    for (int k = 0; k < 8; ++k) outf[k] = g * vf[k];
    const uint4 packed = pack8(outf);
    gv[i] = packed;
    sm_gated[i] = packed;
    unpack8(packed, rf);
#pragma unroll
    for (int k = 0; k < 8; ++k) ss[0] = fmaf(rf[k], rf[k], ss[0]);
  }
  block_sum(ss, red);
  const float inv = rsqrtf(ss[0] / float(dim) + eps);
  const uint4* wv = reinterpret_cast<const uint4*>(norm_conv + int64_t(c) * dim);
  uint4* gnv = reinterpret_cast<uint4*>(gated_n + base);
  for (int i = threadIdx.x; i < vecs; i += kThreads) {
    float rf[8], wf[8], nf[8];
    unpack8(sm_gated[i], rf);
    unpack8(wv[i], wf);
#pragma unroll
    for (int k = 0; k < 8; ++k) nf[k] = rf[k] * inv * (1.0f + wf[k]);
    gnv[i] = pack8(nf);
  }
}

// One thread per (sequence, channel); kernel 4, dilation 3: 9 earlier inputs.
constexpr int kConvTaps = 4, kConvDil = 3, kConvState = (kConvTaps - 1) * kConvDil;

__global__ void ple_conv_kernel(const uint16_t* __restrict__ gated_n, const uint16_t* __restrict__ gated,
                                const int32_t* __restrict__ seq_start, const int32_t* __restrict__ slots,
                                int channels, const uint16_t* __restrict__ weight, uint16_t* __restrict__ state,
                                int write_state, uint16_t* __restrict__ streams) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int s = blockIdx.y;
  if (c >= channels) return;
  uint16_t* st = state + (int64_t(slots[s]) * channels + c) * kConvState;
  float h[kConvState], w[kConvTaps];
#pragma unroll
  for (int j = 0; j < kConvState; ++j) h[j] = bf(st[j]);
#pragma unroll
  for (int j = 0; j < kConvTaps; ++j) w[j] = bf(weight[int64_t(c) * kConvTaps + j]);
  for (int t = seq_start[s]; t < seq_start[s + 1]; ++t) {
    const int64_t idx = int64_t(t) * channels + c;
    const float x = bf(gated_n[idx]);
    float acc = w[kConvTaps - 1] * x;
#pragma unroll
    for (int j = 0; j < kConvTaps - 1; ++j) acc = fmaf(w[j], h[j * kConvDil], acc);
    const float cv = bf(to_bf(acc));
    const float sl = bf(to_bf(cv / (1.0f + __expf(-cv))));
    const float o = bf(to_bf(bf(gated[idx]) + sl));
    streams[idx] = to_bf(bf(streams[idx]) + o);
#pragma unroll
    for (int j = 0; j < kConvState - 1; ++j) h[j] = h[j + 1];
    h[kConvState - 1] = x;
  }
  if (write_state)
#pragma unroll
    for (int j = 0; j < kConvState; ++j) st[j] = to_bf(h[j]);
}

int grid_for(int64_t n, int threads) {
  const int64_t b = (n + threads - 1) / threads;
  return int(b < 65535 * 32 ? b : 65535 * 32);
}

}  // namespace

extern "C" cudaError_t blz_grouped_rmsnorm(const uint16_t* x, const uint16_t* w, float eps, int rows, int groups,
                                           int dim, uint16_t* out, cudaStream_t stream) {
  if (rows == 0) return cudaSuccess;
  grouped_rmsnorm_kernel<<<rows * groups, kThreads, 0, stream>>>(x, w, eps, groups, dim, out);
  return cudaGetLastError();
}

extern "C" cudaError_t blz_hc_combine_split(uint16_t* streams, const uint16_t* normed, const uint16_t* inject,
                                            const uint16_t* y, int64_t ld_y, int rows, int hc, int dim, float* partial,
                                            cudaStream_t stream) {
  if (rows == 0) return cudaSuccess;
  const int width = hc * dim, chunks = (width + kGateChunk - 1) / kGateChunk;
  const int vec_w = (dim & 7) == 0 && (ld_y & 7) == 0 ? (width >> 3) : width;
  const dim3 g1{unsigned(chunks), unsigned(rows)};
  const dim3 g2{unsigned((vec_w + kSplitThreads - 1) / kSplitThreads), unsigned(rows)};
  switch (hc) {
    case 4:
      hc_gate_partial_kernel<4><<<g1, kSplitThreads, 0, stream>>>(normed, inject, width, partial);
      hc_apply_kernel<4><<<g2, kSplitThreads, 0, stream>>>(streams, partial, chunks, y, ld_y, dim);
      break;
    case 2:
      hc_gate_partial_kernel<2><<<g1, kSplitThreads, 0, stream>>>(normed, inject, width, partial);
      hc_apply_kernel<2><<<g2, kSplitThreads, 0, stream>>>(streams, partial, chunks, y, ld_y, dim);
      break;
    default:
      return blz_hc_combine(streams, normed, inject, y, ld_y, rows, hc, dim, stream);
  }
  return cudaGetLastError();
}

// Multi-row HC combine for prefill: loads each inject[c][i] vector once and reuses it across kRows rows,
// cutting inject L2 bandwidth 4x while keeping all normed/streams/y accesses coalesced uint4.
template <int HC, int kRows = 4>
__global__ void __launch_bounds__(kThreads) hc_combine_multi_kernel(uint16_t* __restrict__ streams,
                                                                    const uint16_t* __restrict__ normed,
                                                                    const uint16_t* __restrict__ inject,
                                                                    const uint16_t* __restrict__ y, int64_t ld_y,
                                                                    int rows, int dim) {
  __shared__ float red[kRows * HC][kThreads / 32];
  const int64_t row0 = int64_t(blockIdx.x) * kRows;
  const int width = HC * dim;
  const int vec_w = width >> 3, vec_d = dim >> 3;
  float acc[kRows * HC];
#pragma unroll
  for (int idx = 0; idx < kRows * HC; ++idx) acc[idx] = 0.0f;

  for (int i = threadIdx.x; i < vec_w; i += kThreads) {
    float vf[kRows][8];
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      if (row0 + r < rows) {
        unpack8(reinterpret_cast<const uint4*>(normed + (row0 + r) * width)[i], vf[r]);
      }
    }
#pragma unroll
    for (int c = 0; c < HC; ++c) {
      float inf[8];
      unpack8(reinterpret_cast<const uint4*>(inject + int64_t(c) * width)[i], inf);
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        if (row0 + r < rows) {
          float s = acc[r * HC + c];
#pragma unroll
          for (int k = 0; k < 8; ++k) s = fmaf(vf[r][k], inf[k], s);
          acc[r * HC + c] = s;
        }
      }
    }
  }
  block_sum<kRows * HC>(acc, red);

  float a[kRows][HC];
#pragma unroll
  for (int r = 0; r < kRows; ++r)
#pragma unroll
    for (int c = 0; c < HC; ++c) a[r][c] = 2.0f / (1.0f + __expf(-acc[r * HC + c] / float(HC)));

#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    if (row0 + r >= rows) break;
    uint4* srv = reinterpret_cast<uint4*>(streams + (row0 + r) * width);
    const uint4* yrv = reinterpret_cast<const uint4*>(y + (row0 + r) * ld_y);
    for (int i = threadIdx.x; i < vec_w; i += kThreads) {
      const int c = i / vec_d;
      const float ac = a[r][c];
      float sf[8], yf[8], outf[8];
      unpack8(srv[i], sf);
      unpack8(yrv[i - c * vec_d], yf);
#pragma unroll
      for (int k = 0; k < 8; ++k) outf[k] = sf[k] + ac * yf[k];
      srv[i] = pack8(outf);
    }
  }
}

extern "C" cudaError_t blz_hc_combine(uint16_t* streams, const uint16_t* normed, const uint16_t* inject,
                                      const uint16_t* y, int64_t ld_y, int rows, int hc, int dim,
                                      cudaStream_t stream) {
  if (rows == 0) return cudaSuccess;
  if (rows >= 64 && (dim & 7) == 0 && (ld_y & 7) == 0) {
    const int blocks = (rows + 3) / 4;
    switch (hc) {
      case 2: hc_combine_multi_kernel<2, 4><<<blocks, kThreads, 0, stream>>>(streams, normed, inject, y, ld_y, rows, dim); return cudaGetLastError();
      case 4: hc_combine_multi_kernel<4, 4><<<blocks, kThreads, 0, stream>>>(streams, normed, inject, y, ld_y, rows, dim); return cudaGetLastError();
      default: break;
    }
  }
  switch (hc) {
    case 2: hc_combine_kernel<2><<<rows, kThreads, 0, stream>>>(streams, normed, inject, y, ld_y, dim); break;
    case 4: hc_combine_kernel<4><<<rows, kThreads, 0, stream>>>(streams, normed, inject, y, ld_y, dim); break;
    case 8: hc_combine_kernel<8><<<rows, kThreads, 0, stream>>>(streams, normed, inject, y, ld_y, dim); break;
    default: return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

extern "C" cudaError_t blz_hc_combine_norm(uint16_t* streams, const uint16_t* normed, const uint16_t* inject,
                                           const uint16_t* y, int64_t ld_y, const uint16_t* next_w, float eps, int rows,
                                           int hc, int dim, uint16_t* next_normed, cudaStream_t stream) {
  if (rows == 0) return cudaSuccess;
  if ((dim & 7) == 0 && (ld_y & 7) == 0 && (dim >> 3) <= kThreads) {
    switch (hc) {
      case 2:
        hc_combine_norm_kernel<2><<<rows, kThreads, 0, stream>>>(streams, normed, inject, y, ld_y, next_w, eps, dim,
                                                                 next_normed);
        return cudaGetLastError();
      case 4:
        hc_combine_norm_kernel<4><<<rows, kThreads, 0, stream>>>(streams, normed, inject, y, ld_y, next_w, eps, dim,
                                                                 next_normed);
        return cudaGetLastError();
      default: break;
    }
  }
  const cudaError_t e = blz_hc_combine(streams, normed, inject, y, ld_y, rows, hc, dim, stream);
  if (e != cudaSuccess) return e;
  return blz_grouped_rmsnorm(streams, next_w, eps, rows, hc, dim, next_normed, stream);
}

extern "C" cudaError_t blz_hc_combine_split_norm(uint16_t* streams, const uint16_t* normed, const uint16_t* inject,
                                                 const uint16_t* y, int64_t ld_y, const uint16_t* next_w, float eps,
                                                 int rows, int hc, int dim, float* partial, uint16_t* next_normed,
                                                 cudaStream_t stream) {
  if (rows == 0) return cudaSuccess;
  if ((dim & 7) == 0 && (ld_y & 7) == 0 && (hc == 4 || hc == 2)) {
    const int width = hc * dim, chunks = (width + kGateChunk - 1) / kGateChunk;
    const dim3 g1{unsigned(chunks), unsigned(rows)};
    const dim3 g2{unsigned(hc), unsigned(rows)};
    if (hc == 4) {
      hc_gate_partial_kernel<4><<<g1, kSplitThreads, 0, stream>>>(normed, inject, width, partial);
      hc_apply_norm_kernel<4><<<g2, kThreads, 0, stream>>>(streams, partial, chunks, y, ld_y, next_w, eps, dim,
                                                           next_normed);
    } else {
      hc_gate_partial_kernel<2><<<g1, kSplitThreads, 0, stream>>>(normed, inject, width, partial);
      hc_apply_norm_kernel<2><<<g2, kThreads, 0, stream>>>(streams, partial, chunks, y, ld_y, next_w, eps, dim,
                                                           next_normed);
    }
    return cudaGetLastError();
  }
  return blz_hc_combine_norm(streams, normed, inject, y, ld_y, next_w, eps, rows, hc, dim, next_normed, stream);
}

extern "C" cudaError_t blz_hc_widen(const uint16_t* x, int rows, int hc, int dim, uint16_t* streams,
                                    cudaStream_t stream) {
  if (rows == 0) return cudaSuccess;
  hc_widen_kernel<<<grid_for(int64_t(rows) * hc * dim, 256), 256, 0, stream>>>(x, rows, hc, dim, streams);
  return cudaGetLastError();
}

extern "C" cudaError_t blz_ngram_hash(const int64_t* tokens, const int32_t* seq_start, const int32_t* slots, int seqs,
                                      int max_tokens, int64_t* hist, int update_hist, const int64_t* multipliers,
                                      const int64_t* sizes, const int64_t* offsets, int heads_per_ngram, int64_t eos,
                                      int64_t* ids, cudaStream_t stream) {
  if (seqs == 0 || max_tokens == 0) return cudaSuccess;
  // The token count lives on the device (graph replays): the grid covers max_tokens, extra threads return.
  ngram_hash_kernel<<<(max_tokens + 127) / 128, 128, 0, stream>>>(tokens, seq_start, slots, seqs, hist, multipliers, sizes, offsets,
                                             heads_per_ngram, eos, ids);
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess || !update_hist) return e;
  ngram_hist_kernel<<<(seqs + 127) / 128, 128, 0, stream>>>(tokens, seq_start, slots, seqs, hist);
  return cudaGetLastError();
}

extern "C" cudaError_t blz_ple_gate(const uint16_t* key_n, const uint16_t* query_n, const uint16_t* value, int rows,
                                    int hc, int dim, uint16_t* gated, cudaStream_t stream) {
  if (rows == 0) return cudaSuccess;
  ple_gate_kernel<<<rows * hc, kThreads, 0, stream>>>(key_n, query_n, value, hc, dim, gated);
  return cudaGetLastError();
}

extern "C" cudaError_t blz_ple_gate_norm(const uint16_t* key_n, const uint16_t* query_n, const uint16_t* value,
                                         const uint16_t* norm_conv, float eps, int rows, int hc, int dim,
                                         uint16_t* gated, uint16_t* gated_n, cudaStream_t stream) {
  if (rows == 0) return cudaSuccess;
  if ((dim & 7) == 0 && dim <= 4096) {
    const size_t smem = size_t(dim) * sizeof(uint16_t);
    ple_gate_norm_kernel<<<rows * hc, kThreads, smem, stream>>>(key_n, query_n, value, norm_conv, eps, hc, dim, gated,
                                                                gated_n);
    return cudaGetLastError();
  }
  cudaError_t e = blz_ple_gate(key_n, query_n, value, rows, hc, dim, gated, stream);
  if (e != cudaSuccess) return e;
  return blz_grouped_rmsnorm(gated, norm_conv, eps, rows, hc, dim, gated_n, stream);
}

extern "C" cudaError_t blz_ple_conv(const uint16_t* gated_n, const uint16_t* gated, const int32_t* seq_start,
                                    const int32_t* slots, int seqs, int channels, int kernel, int dilation,
                                    const uint16_t* weight, uint16_t* state, int write_state, uint16_t* streams,
                                    cudaStream_t stream) {
  if (seqs == 0) return cudaSuccess;
  if (kernel != kConvTaps || dilation != kConvDil) return cudaErrorNotSupported;
  const dim3 grid(unsigned((channels + 127) / 128), unsigned(seqs));
  ple_conv_kernel<<<grid, 128, 0, stream>>>(gated_n, gated, seq_start, slots, channels, weight, state, write_state,
                                            streams);
  return cudaGetLastError();
}


extern "C" cudaError_t blz_ngram_commit(int64_t* hist, int64_t previous, int64_t last, int single, cudaStream_t stream) {
  ngram_commit_kernel<<<1, 1, 0, stream>>>(hist, previous, last, single);
  return cudaGetLastError();
}
