// FP8 token index. Each query owns a causal prefix of its request's physical page table.
#include "blaze/dsa.h"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cub/block/block_scan.cuh>
#include <climits>
#include <cstdint>
#include <cstring>

namespace {
using B = __nv_bfloat16;
using F = __nv_fp8_e4m3;
constexpr int D = 128;

__device__ float scale(float peak) {
  for (int i=16; i; i/=2) peak=fmaxf(peak,__shfl_xor_sync(~0u,peak,i));
  return __uint_as_float((__float_as_uint(fmaxf(peak,1.e-10f)/448.f)+0x7fffff)&0x7f800000);
}

// One warp per vector. Query values are rounded and widened in place.
__global__ void quantize(B* x, F* keys, float* scales, const int64_t* slots) {
  int64_t row=blockIdx.x;
  int lane=threadIdx.x;
  float v[4], peak=0;
  for (int i=0;i<4;i++) {
    v[i]=float(x[row*D+i*32+lane]);
    peak=fmaxf(peak,fabsf(v[i]));
  }
  float s=scale(peak);
  int64_t dst=slots ? slots[row] : row;
  if (dst<0) return;
  if (slots && !lane) scales[dst]=s;
  for (int i=0;i<4;i++) {
    F b(v[i]/s);
    if (slots) keys[dst*D+i*32+lane]=b;
    else x[row*D+i*32+lane]=B(float(b)*s);
  }
}

__global__ void scores(const B* __restrict__ q,const B* __restrict__ weights,int heads,const F* __restrict__ keys,
                       const float* __restrict__ scales,const int* __restrict__ table,int stride,
                       const int* __restrict__ owners,const int64_t* __restrict__ pos,int budget,
                       int window,int scratch_stride,unsigned* __restrict__ out) {
  extern __shared__ float sm[];
  int64_t row=blockIdx.y;
  int end=int(pos[row])+1;
  int j0=(window>0 && end>window) ? (end-window) : 0;
  int n=end-j0;
  if (n<=budget) return;
  float* sq=sm;
  float* sw=sm+heads*D;
  const int tid=threadIdx.x;
  for (int idx=tid; idx<heads*D; idx+=blockDim.x) sq[idx]=float(q[row*heads*D+idx]);
  for (int h=tid; h<heads; h+=blockDim.x) sw[h]=float(weights[row*heads+h]);
  __syncthreads();
  const int lane=tid&31, warp=tid>>5;
  const float inv_norm=rsqrtf(float(heads*D));
  const int* map=table+int64_t(owners[row])*stride+j0;
  for (int j=blockIdx.x*8+warp;j<n;j+=gridDim.x*8) {
    int64_t k=map[j];
    uint32_t raw=*reinterpret_cast<const uint32_t*>(keys+k*D+lane*4);
    F kb[4];
    std::memcpy(kb,&raw,4);
    const float v0=float(kb[0]), v1=float(kb[1]), v2=float(kb[2]), v3=float(kb[3]);
    float sum=0.f;
    for (int h=0;h<heads;h++) {
      const float4 qv=*reinterpret_cast<const float4*>(sq+h*D+lane*4);
      float dot=fmaf(v0,qv.x,fmaf(v1,qv.y,fmaf(v2,qv.z,v3*qv.w)));
      for (int i=16;i;i>>=1) dot+=__shfl_xor_sync(~0u,dot,i);
      sum=fmaf(fmaxf(dot,0.f),sw[h],sum);
    }
    if (!lane) {
      float score=sum*scales[k]*inv_norm;
      unsigned bits=score==0.f ? 0u : __float_as_uint(score);
      out[row*scratch_stride+j]=bits ^ (bits>>31 ? ~0u : 0x80000000u);
    }
  }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__device__ __forceinline__ void mma_e4m3(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

__device__ __forceinline__ unsigned float_to_sortable(float score) {
  unsigned bits = score == 0.f ? 0u : __float_as_uint(score);
  return bits ^ (bits >> 31 ? ~0u : 0x80000000u);
}

// Tiled FP8 Tensor-Core prefill indexer: 16 query rows x 64 key positions per block.
// Shares every 64-key HBM load across all 16 query rows and all indexer heads (up to 16).
__global__ void __launch_bounds__(256) scores_prefill_tc(
    const B* __restrict__ q, const B* __restrict__ weights, int heads, const F* __restrict__ keys,
    const float* __restrict__ scales, const int* __restrict__ table, int stride, const int* __restrict__ owners,
    const int64_t* __restrict__ pos, int budget, int window, int scratch_stride, int rows, unsigned* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  constexpr int kBM = 16;
  constexpr int kBN = 64;
  constexpr int kStr = D + 4;  // 132B (33 banks): bank-conflict-free 32-bit loads
  extern __shared__ uint8_t smem[];
  __shared__ int s_j0[kBM], s_n[kBM], s_owner0, s_same, s_any, s_pmin, s_pmax;

  const int row0 = int(blockIdx.y) * kBM;
  const int valid_m = min(kBM, rows - row0);
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;

  if (tid < kBM) {
    if (tid < valid_m) {
      const int end = int(pos[row0 + tid]) + 1;
      const int j0 = (window > 0 && end > window) ? (end - window) : 0;
      s_j0[tid] = j0;
      s_n[tid] = end - j0;
    } else {
      s_j0[tid] = 0;
      s_n[tid] = 0;
    }
  }
  __syncthreads();
  if (tid == 0) {
    s_owner0 = owners[row0];
    s_same = 1;
    s_any = 0;
    s_pmin = INT_MAX;
    s_pmax = 0;
    for (int m = 0; m < valid_m; ++m) {
      if (owners[row0 + m] != s_owner0) s_same = 0;
      if (s_n[m] > budget) {
        s_any = 1;
        s_pmin = min(s_pmin, s_j0[m]);
        s_pmax = max(s_pmax, s_j0[m] + s_n[m]);
      }
    }
  }
  __syncthreads();
  if (!s_any) return;

  const float inv_norm = rsqrtf(float(heads * D));
  uint8_t* sQ = smem;
  uint8_t* sK = sQ + size_t(heads) * kBM * kStr;
  float* sQW = reinterpret_cast<float*>(sK + size_t(kBN) * kStr);
  float* sKS = sQW + size_t(heads) * kBM;

  // Quantize all (valid_m * heads) query rows directly to FP8 E4M3 in shared memory.
  const int total_qh = valid_m * heads;
  for (int idx = warp; idx < total_qh; idx += 8) {
    const int m = idx / heads, h = idx % heads;
    const int64_t r = row0 + m;
    const B* qp = q + (r * heads + h) * D + lane * 4;
    float v[4], peak = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      v[i] = float(qp[i]);
      peak = fmaxf(peak, fabsf(v[i]));
    }
    const float sc = scale(peak);
    const float inv_sc = 1.0f / sc;
    uint8_t qb[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      F fb(v[i] * inv_sc);
      std::memcpy(&qb[i], &fb, 1);
    }
    uint32_t packed;
    std::memcpy(&packed, qb, 4);
    *reinterpret_cast<uint32_t*>(sQ + (h * kBM + m) * kStr + lane * 4) = packed;
    if (!lane) sQW[h * kBM + m] = sc * float(weights[r * heads + h]);
  }
  for (int m = valid_m + warp; m < kBM; m += 8) {
    for (int h = 0; h < heads; ++h) {
      *reinterpret_cast<uint32_t*>(sQ + (h * kBM + m) * kStr + lane * 4) = 0u;
      if (!lane) sQW[h * kBM + m] = 0.f;
    }
  }
  __syncthreads();

  if (!s_same) {
    // Mixed-owner multi-request tile fallback: exact per-row scoring using cached FP8 sQ.
    for (int m = 0; m < valid_m; ++m) {
      const int n = s_n[m];
      if (n <= budget) continue;
      const int64_t r = row0 + m;
      const int* map = table + int64_t(owners[r]) * stride + s_j0[m];
      for (int j = int(blockIdx.x) * 8 + warp; j < n; j += int(gridDim.x) * 8) {
        const int64_t k = map[j];
        const uint32_t raw = *reinterpret_cast<const uint32_t*>(keys + k * D + lane * 4);
        F kb[4];
        std::memcpy(kb, &raw, 4);
        const float v0 = float(kb[0]), v1 = float(kb[1]), v2 = float(kb[2]), v3 = float(kb[3]);
        float sum = 0.f;
        for (int h = 0; h < heads; ++h) {
          const uint32_t qraw = *reinterpret_cast<const uint32_t*>(sQ + (h * kBM + m) * kStr + lane * 4);
          F qb[4];
          std::memcpy(qb, &qraw, 4);
          float dot = fmaf(v0, float(qb[0]), fmaf(v1, float(qb[1]), fmaf(v2, float(qb[2]), v3 * float(qb[3]))));
          for (int i = 16; i; i >>= 1) dot += __shfl_xor_sync(~0u, dot, i);
          sum = fmaf(fmaxf(dot, 0.f), sQW[h * kBM + m], sum);
        }
        if (!lane) out[r * scratch_stride + j] = float_to_sortable(sum * scales[k] * inv_norm);
      }
    }
    return;
  }

  const int* map = table + int64_t(s_owner0) * stride;
  const int g = lane >> 2, t = lane & 3;
  const int kn_base = warp * 8;
  const int c0 = kn_base + 2 * t, c1 = c0 + 1;
  const int m0 = g, m1 = g + 8;

  for (int p0 = s_pmin + int(blockIdx.x) * kBN; p0 < s_pmax; p0 += int(gridDim.x) * kBN) {
    const int n_k = min(kBN, s_pmax - p0);
    for (int i = tid; i < kBN * 32; i += 256) {
      const int ki = i >> 5, wi = i & 31;
      uint32_t word = 0u;
      if (ki < n_k) {
        const int64_t phys = map[p0 + ki];
        word = *reinterpret_cast<const uint32_t*>(keys + phys * D + wi * 4);
        if (wi == 0) sKS[ki] = scales[phys];
      } else if (wi == 0) {
        sKS[ki] = 0.f;
      }
      *reinterpret_cast<uint32_t*>(sK + ki * kStr + wi * 4) = word;
    }
    __syncthreads();

    float sum[4] = {0.f, 0.f, 0.f, 0.f};
    for (int h = 0; h < heads; ++h) {
      float d[4] = {0.f, 0.f, 0.f, 0.f};
      const uint8_t* qh = sQ + h * kBM * kStr;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int col0 = ks * 32 + 4 * t;
        const int col1 = col0 + 16;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(qh + m0 * kStr + col0);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(qh + m1 * kStr + col0);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(qh + m0 * kStr + col1);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(qh + m1 * kStr + col1);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sK + (kn_base + g) * kStr + col0);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sK + (kn_base + g) * kStr + col1);
        mma_e4m3(d, a0, a1, a2, a3, b0, b1);
      }
      const float w0 = sQW[h * kBM + m0];
      const float w1 = sQW[h * kBM + m1];
      sum[0] = fmaf(fmaxf(d[0], 0.f), w0, sum[0]);
      sum[1] = fmaf(fmaxf(d[1], 0.f), w0, sum[1]);
      sum[2] = fmaf(fmaxf(d[2], 0.f), w1, sum[2]);
      sum[3] = fmaf(fmaxf(d[3], 0.f), w1, sum[3]);
    }
    const float ks0 = sKS[c0] * inv_norm;
    const float ks1 = sKS[c1] * inv_norm;
    const int p_c0 = p0 + c0, p_c1 = p0 + c1;
    if (m0 < valid_m && s_n[m0] > budget) {
      const int j0 = s_j0[m0], n = s_n[m0];
      const int64_t dst_row = int64_t(row0 + m0) * scratch_stride;
      if (p_c0 >= j0 && p_c0 < j0 + n) out[dst_row + (p_c0 - j0)] = float_to_sortable(sum[0] * ks0);
      if (p_c1 >= j0 && p_c1 < j0 + n) out[dst_row + (p_c1 - j0)] = float_to_sortable(sum[1] * ks1);
    }
    if (m1 < valid_m && s_n[m1] > budget) {
      const int j0 = s_j0[m1], n = s_n[m1];
      const int64_t dst_row = int64_t(row0 + m1) * scratch_stride;
      if (p_c0 >= j0 && p_c0 < j0 + n) out[dst_row + (p_c0 - j0)] = float_to_sortable(sum[2] * ks0);
      if (p_c1 >= j0 && p_c1 < j0 + n) out[dst_row + (p_c1 - j0)] = float_to_sortable(sum[3] * ks1);
    }
    __syncthreads();
  }
#endif
}

// 4-pass 8-bit radix selection of the kth largest score with early exit on exact bucket match.
// Ties take the earliest logical positions. Stable compaction returns physical addresses in causal order.
__global__ void select_tokens(const unsigned* __restrict__ all, int budget, const int* __restrict__ table, int stride,
                              const int* __restrict__ owners, const int64_t* __restrict__ pos, int window,
                              int scratch_stride, int* __restrict__ output, int ld, int* __restrict__ counts) {
  using Scan = cub::BlockScan<int, 256>;
  __shared__ typename Scan::TempStorage tmp;
  __shared__ unsigned hist[256], prefix, remaining, active_mask;
  __shared__ int done;
  const int64_t row = blockIdx.x;
  const int tid = threadIdx.x;
  const int end = int(pos[row]) + 1;
  const int j0 = (window > 0 && end > window) ? (end - window) : 0;
  const int n = end - j0;
  const int* map = table + int64_t(owners[row]) * stride + j0;
  const unsigned* a = all + row * scratch_stride;
  int* dst = output + row * ld;
  if (!tid) {
    counts[row] = min(n, budget);
    remaining = budget;
    prefix = 0;
    active_mask = 0;
    done = 0;
  }
  if (n <= budget) {
    for (int j = tid; j < n; j += 256) dst[j] = map[j];
    return;
  }
  __syncthreads();
  for (int shift = 24; shift >= 0; shift -= 8) {
    hist[tid] = 0u;
    __syncthreads();
    const unsigned m = active_mask, p = prefix;
    for (int j = tid; j < n; j += 256) {
      const unsigned x = a[j];
      if ((x & m) == p) atomicAdd(&hist[(x >> shift) & 255u], 1u);
    }
    __syncthreads();
    if (!tid) {
      for (int i = 255; i >= 0; --i) {
        if (hist[i] >= remaining) {
          prefix |= unsigned(i) << shift;
          active_mask |= 255u << shift;
          if (hist[i] == remaining) done = 1;
          break;
        }
        remaining -= hist[i];
      }
    }
    __syncthreads();
    if (done) break;
  }
  const unsigned fm = active_mask, fp = prefix;
  const int rem = int(remaining);
  int ties = 0, offset = 0;
  for (int j = tid; j < n + tid; j += 256) {
    const unsigned x = j < n ? (a[j] & fm) : 0u;
    int before, total;
    Scan(tmp).ExclusiveSum(int(j < n && x == fp), before, total);
    const bool keep = j < n && (x > fp || (x == fp && ties + before < rem));
    ties += total;
    __syncthreads();
    Scan(tmp).ExclusiveSum(int(keep), before, total);
    if (keep) dst[offset + before] = map[j];
    offset += total;
    __syncthreads();
  }
}
}

extern "C" cudaError_t blz_dsa_store(B* x,void* keys,float* scales,const int64_t* slots,int rows,cudaStream_t s) {
  if (!slots || rows<=0) return cudaErrorInvalidValue;
  quantize<<<rows,32,0,s>>>(x,static_cast<F*>(keys),scales,slots);
  return cudaGetLastError();
}
extern "C" cudaError_t blz_dsa_select_window(B* q,const B* weights,int heads,const void* keys,const float* scales,
  const int* table,int stride,const int* owners,const int64_t* pos,int budget,int window,int scratch_stride,
  unsigned* scratch,int* out,int ld,int* counts,int rows,cudaStream_t s) {
  if (rows<=0 || budget<=0 || ld<budget || heads<=0 || stride<=0 || scratch_stride<=0 || window<0) return cudaErrorInvalidValue;
  const int span = window>0 ? min(stride,window) : min(stride,scratch_stride);
  if (window>0 && scratch_stride < span) return cudaErrorInvalidValue;
  static int sm_of[16] = {};
  int dev = 0;
  cudaGetDevice(&dev);
  int& sm = sm_of[dev & 15];
  if (!sm) {
    int maj = 0, mino = 0;
    cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&mino, cudaDevAttrComputeCapabilityMinor, dev);
    sm = maj * 10 + mino;
  }
  const size_t tc_smem = (size_t(heads) * 16 + 64) * (D + 4) + (size_t(heads) * 16 + 64) * sizeof(float);
  if (rows >= 16 && heads <= 16 && sm >= 89 && tc_smem <= 48u * 1024u) {
    const int row_tiles = (rows + 15) / 16;
    const int max_bx = max(1, (span + 63) / 64);
    const int blocks_x = min(max_bx, max(1, min(64, (560 + row_tiles - 1) / row_tiles)));
    scores_prefill_tc<<<dim3(blocks_x, row_tiles), 256, tc_smem, s>>>(
        q, weights, heads, static_cast<const F*>(keys), scales, table, stride, owners, pos, budget, window,
        scratch_stride, rows, scratch);
  } else {
    quantize<<<rows*heads,32,0,s>>>(q,nullptr,nullptr,nullptr);
    const size_t smem=size_t(heads)*(D+1)*sizeof(float);
    if (smem > 48u*1024u) return cudaErrorInvalidValue;
    int blocks_x=min(512,(span+7)/8);
    if (rows>1) blocks_x=min(blocks_x,max(1,(560+rows-1)/rows));
    scores<<<dim3(blocks_x,rows),256,smem,s>>>(q,weights,heads,static_cast<const F*>(keys),scales,
      table,stride,owners,pos,budget,window,scratch_stride,scratch);
  }
  select_tokens<<<rows,256,0,s>>>(scratch,budget,table,stride,owners,pos,window,scratch_stride,out,ld,counts);
  return cudaGetLastError();
}
extern "C" cudaError_t blz_dsa_select(B* q,const B* weights,int heads,const void* keys,const float* scales,
  const int* table,int stride,const int* owners,const int64_t* pos,int budget,unsigned* scratch,
  int* out,int ld,int* counts,int rows,cudaStream_t s) {
  return blz_dsa_select_window(q,weights,heads,keys,scales,table,stride,owners,pos,budget,0,stride,scratch,out,ld,counts,rows,s);
}
