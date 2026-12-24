// FP8 token index. Each query owns a causal prefix of its request's physical page table.
#include "blaze/dsa.h"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <unordered_map>

struct blz_dsa_workspace {
  int dev = 0;
  uint8_t* base = nullptr;
  unsigned* hist = nullptr;       // [kMaxRowsMb * kHistBins]
  void* state = nullptr;          // DsaRowState[kMaxRowsMb]
  int* chunk_gt = nullptr;        // [kMaxRowsMb * kMaxBlocksPerRow]
  int* chunk_eq = nullptr;        // [kMaxRowsMb * kMaxBlocksPerRow]
  int* chunk_out_off = nullptr;   // [kMaxRowsMb * kMaxBlocksPerRow]
  int* chunk_eq_keep = nullptr;   // [kMaxRowsMb * kMaxBlocksPerRow]
};

namespace {
using B = __nv_bfloat16;
using F = __nv_fp8_e4m3;
constexpr int D = 128;
constexpr int kHistBins = 2048;        // 11-bit radix pass (11 + 11 + 10 = 32 bits)
constexpr int kMaxRowsMb = 64;         // multi-block top-k handles up to 64 query rows
constexpr int kMaxBlocksPerRow = 128;  // up to 128 blocks per query row across all SMs

struct DevProps {
  int sm = 0;
  int sms = 0;
};

static std::mutex g_dev_mu;
static std::unordered_map<int, DevProps> g_props;

DevProps get_dev_props(int dev) {
  static constexpr int kFastDevs = 32;
  static std::atomic<int> fast_sm[kFastDevs];
  static std::atomic<int> fast_sms[kFastDevs];
  if (dev >= 0 && dev < kFastDevs) {
    const int sm = fast_sm[dev].load(std::memory_order_acquire);
    if (sm > 0) return {sm, fast_sms[dev].load(std::memory_order_relaxed)};
  }
  std::lock_guard<std::mutex> lk(g_dev_mu);
  auto it = g_props.find(dev);
  if (it != g_props.end()) return it->second;
  int maj = 0, mino = 0, sms = 0;
  cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
  cudaDeviceGetAttribute(&mino, cudaDevAttrComputeCapabilityMinor, dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  DevProps p{maj * 10 + mino, sms > 0 ? sms : 1};
  g_props[dev] = p;
  if (dev >= 0 && dev < kFastDevs) {
    fast_sms[dev].store(p.sms, std::memory_order_relaxed);
    fast_sm[dev].store(p.sm, std::memory_order_release);
  }
  return p;
}

struct DsaRowState {
  unsigned prefix;
  unsigned active_mask;
  unsigned remaining;
  unsigned done;
};

static std::mutex g_ws_mu;
static std::unordered_map<int, blz_dsa_workspace*> g_ws_map;

blz_dsa_workspace* alloc_workspace(int dev) {
  const auto align256 = [](size_t n) { return (n + 255u) & ~size_t(255u); };
  const size_t hist_bytes = align256(size_t(kMaxRowsMb) * kHistBins * sizeof(unsigned));
  const size_t state_bytes = align256(size_t(kMaxRowsMb) * sizeof(DsaRowState));
  const size_t chunk_bytes = align256(size_t(kMaxRowsMb) * kMaxBlocksPerRow * sizeof(int));
  const size_t total = hist_bytes + state_bytes + 4 * chunk_bytes;
  uint8_t* base = nullptr;
  if (cudaMalloc(&base, total) != cudaSuccess || !base) return nullptr;
  auto* ws = new blz_dsa_workspace();
  ws->dev = dev;
  ws->base = base;
  size_t off = 0;
  ws->hist = reinterpret_cast<unsigned*>(base + off); off += hist_bytes;
  ws->state = base + off; off += state_bytes;
  ws->chunk_gt = reinterpret_cast<int*>(base + off); off += chunk_bytes;
  ws->chunk_eq = reinterpret_cast<int*>(base + off); off += chunk_bytes;
  ws->chunk_out_off = reinterpret_cast<int*>(base + off); off += chunk_bytes;
  ws->chunk_eq_keep = reinterpret_cast<int*>(base + off);
  return ws;
}

blz_dsa_workspace* ensure_fallback_workspace(int dev, cudaStream_t s) {
  static constexpr int kFastDevs = 32;
  static std::atomic<blz_dsa_workspace*> fast_ws[kFastDevs];
  if (dev >= 0 && dev < kFastDevs) {
    if (blz_dsa_workspace* p = fast_ws[dev].load(std::memory_order_acquire)) return p;
  }
  if (s) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) return nullptr;
  }
  std::lock_guard<std::mutex> lk(g_ws_mu);
  auto it = g_ws_map.find(dev);
  if (it != g_ws_map.end()) return it->second;
  blz_dsa_workspace* ws = alloc_workspace(dev);
  if (!ws) return nullptr;
  g_ws_map[dev] = ws;
  if (dev >= 0 && dev < kFastDevs) fast_ws[dev].store(ws, std::memory_order_release);
  return ws;
}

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

__device__ __forceinline__ unsigned float_to_sortable(float score) {
  unsigned bits = score == 0.f ? 0u : __float_as_uint(score);
  return bits ^ (bits >> 31 ? ~0u : 0x80000000u);
}

struct DsaRowBounds {
  int j0;
  int end;
  int base;
  int n;
  int valid_n;
  uint64_t mask;
};

__device__ __forceinline__ DsaRowBounds dsa_row_bounds(int row, const int64_t* pos, const int* seq_start,
                                                       const int* kv_lens, int seqs, const uint64_t* tree_mask,
                                                       int row_offset, int window) {
  DsaRowBounds b{};
  if (tree_mask == nullptr) {
    b.end = int(pos[row]) + 1;
    b.j0 = (window > 0 && b.end > window) ? (b.end - window) : 0;
    b.base = b.end;
    b.n = max(0, b.end - b.j0);
    b.valid_n = b.n;
    b.mask = ~0ULL;
    return b;
  }
  const int abs_row = row_offset + row;
  int si = 0;
  for (; si + 1 < seqs; ++si) {
    if (abs_row < seq_start[si + 1]) break;
  }
  const int span_len = seq_start[si + 1] - seq_start[si];
  b.end = kv_lens[si];
  b.base = b.end - span_len;
  b.j0 = (window > 0 && b.end > window) ? (b.end - window) : 0;
  b.n = max(0, b.end - b.j0);
  b.mask = tree_mask[abs_row];
  const int prefix_n = max(0, b.base - b.j0);
  const int tree_lo = max(0, b.j0 - b.base);
  const uint64_t span_mask = span_len >= 64 ? ~0ULL : ((1ULL << span_len) - 1ULL);
  const uint64_t win_mask = tree_lo >= 64 ? 0ULL : ((b.mask & span_mask) >> tree_lo);
  b.valid_n = prefix_n + __popcll(win_mask);
  return b;
}

__device__ __forceinline__ void fill_row_bounds(const int* __restrict__ map_owner, const DsaRowBounds& b, int budget,
                                                int* __restrict__ dst, int* __restrict__ count_out) {
  const int prefix_n = min(max(0, b.base - b.j0), budget);
  for (int j = threadIdx.x; j < prefix_n; j += blockDim.x) dst[j] = map_owner[b.j0 + j];
  if (threadIdx.x == 0) {
    int cnt = prefix_n;
    const int span_len = b.end - b.base;
    const int j_start = max(0, b.j0 - b.base);
    for (int j = j_start; j < span_len && cnt < budget; ++j) {
      if ((b.mask >> j) & 1ULL) dst[cnt++] = map_owner[b.base + j];
    }
    if (count_out) *count_out = cnt;
  }
}

__global__ void scores(const B* __restrict__ q,const B* __restrict__ weights,int heads,const F* __restrict__ keys,
                       const float* __restrict__ scales,const int* __restrict__ table,int stride,
                       const int* __restrict__ owners,const int64_t* __restrict__ pos,const int* __restrict__ seq_start,
                       const int* __restrict__ kv_lens,int seqs,const uint64_t* __restrict__ tree_mask,int row_offset,
                       int budget,int window,int scratch_stride,unsigned* __restrict__ out) {
  extern __shared__ float sm[];
  const int row = int(blockIdx.y);
  const DsaRowBounds b = dsa_row_bounds(row, pos, seq_start, kv_lens, seqs, tree_mask, row_offset, window);
  if (b.valid_n <= budget) return;
  float* sq=sm;
  float* sw=sm+heads*D;
  const int tid=threadIdx.x;
  for (int idx=tid; idx<heads*D; idx+=blockDim.x) sq[idx]=float(q[int64_t(row)*heads*D+idx]);
  for (int h=tid; h<heads; h+=blockDim.x) sw[h]=float(weights[int64_t(row)*heads+h]);
  __syncthreads();
  const int lane=tid&31, warp=tid>>5;
  const float inv_norm=rsqrtf(float(heads*D));
  const int* map=table+int64_t(owners[row])*stride+b.j0;
  for (int j=blockIdx.x*8+warp;j<b.n;j+=gridDim.x*8) {
    const int p = b.j0 + j;
    if (p >= b.base && ((b.mask >> (p - b.base)) & 1ULL) == 0ULL) {
      if (!lane) out[int64_t(row)*scratch_stride+j] = 0u;
      continue;
    }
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
      out[int64_t(row)*scratch_stride+j] = float_to_sortable(sum*scales[k]*inv_norm);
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

// Tiled FP8 Tensor-Core indexer for all row counts (rows >= 1) and both single-owner and multi-owner tiles:
// up to 16 query rows x 64 key positions per block, grouping distinct owners inside the tile so multi-request
// concurrent decode/verify shares LDG.128 key gathers and mma.m16n8k32 FP8 Tensor Cores instead of scalar FMA.
__global__ void __launch_bounds__(256) scores_prefill_tc(
    const B* __restrict__ q, const B* __restrict__ weights, int heads, const F* __restrict__ keys,
    const float* __restrict__ scales, const int* __restrict__ table, int stride, const int* __restrict__ owners,
    const int64_t* __restrict__ pos, const int* __restrict__ seq_start, const int* __restrict__ kv_lens, int seqs,
    const uint64_t* __restrict__ tree_mask, int row_offset, int budget, int window, int scratch_stride, int rows,
    unsigned* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
  constexpr int kBM = 16;
  constexpr int kBN = 64;
  constexpr int kStr = D + 4;  // 132B (33 banks): bank-conflict-free 32-bit loads
  extern __shared__ uint8_t smem[];
  __shared__ int s_j0[kBM], s_n[kBM], s_base[kBM], s_valid_n[kBM], s_phys[kBN];
  __shared__ uint64_t s_tmask[kBM];
  __shared__ int s_n_owners, s_owner_id[kBM], s_owner_pmin[kBM], s_owner_pmax[kBM];
  __shared__ uint16_t s_owner_mask[kBM];

  const int row0 = int(blockIdx.y) * kBM;
  const int valid_m = min(kBM, rows - row0);
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;

  if (tid < kBM) {
    if (tid < valid_m) {
      const DsaRowBounds b = dsa_row_bounds(row0 + tid, pos, seq_start, kv_lens, seqs, tree_mask, row_offset, window);
      s_j0[tid] = b.j0;
      s_n[tid] = b.n;
      s_base[tid] = b.base;
      s_valid_n[tid] = b.valid_n;
      s_tmask[tid] = b.mask;
    } else {
      s_j0[tid] = 0;
      s_n[tid] = 0;
      s_base[tid] = 0;
      s_valid_n[tid] = 0;
      s_tmask[tid] = ~0ULL;
    }
  }
  __syncthreads();
  if (tid == 0) {
    int nu = 0;
    for (int m = 0; m < valid_m; ++m) {
      if (s_valid_n[m] <= budget) continue;
      const int ow = owners[row0 + m];
      int u = -1;
      for (int i = 0; i < nu; ++i) {
        if (s_owner_id[i] == ow) {
          u = i;
          break;
        }
      }
      if (u < 0) {
        u = nu++;
        s_owner_id[u] = ow;
        s_owner_mask[u] = 0u;
        s_owner_pmin[u] = INT_MAX;
        s_owner_pmax[u] = 0;
      }
      s_owner_mask[u] |= uint16_t(1u << m);
      s_owner_pmin[u] = min(s_owner_pmin[u], s_j0[m]);
      s_owner_pmax[u] = max(s_owner_pmax[u], s_j0[m] + s_n[m]);
    }
    s_n_owners = nu;
  }
  __syncthreads();
  const int n_owners = s_n_owners;
  if (n_owners == 0) return;
  if (n_owners == 1 && s_owner_pmin[0] + int(blockIdx.x) * kBN >= s_owner_pmax[0]) return;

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

  const int g = lane >> 2, t = lane & 3;
  const int kn_base = warp * 8;

  for (int u = 0; u < n_owners; ++u) {
    const int pmin = s_owner_pmin[u];
    const int pmax = s_owner_pmax[u];
    if (pmin + int(blockIdx.x) * kBN >= pmax) continue;
    const int* map = table + int64_t(s_owner_id[u]) * stride;

    for (int p0 = pmin + int(blockIdx.x) * kBN; p0 < pmax; p0 += int(gridDim.x) * kBN) {
      const int n_k = min(kBN, pmax - p0);
      if (tid < kBN) {
        if (tid < n_k) {
          const int phys = map[p0 + tid];
          s_phys[tid] = phys;
          sKS[tid] = scales[phys];
        } else {
          s_phys[tid] = -1;
          sKS[tid] = 0.f;
        }
      }
      __syncthreads();
      // 256 threads x 16B = 4096B per iter -> 2 LDG.128 passes load all 64 x 128B keys (8 KiB).
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = it * 256 + tid;
        const int ki = idx >> 3;
        const int qi = idx & 7;
        const int phys = s_phys[ki];
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (phys >= 0) {
          v = *reinterpret_cast<const uint4*>(keys + int64_t(phys) * D + qi * 16);
        }
        uint32_t* dst = reinterpret_cast<uint32_t*>(sK + ki * kStr + qi * 16);
        dst[0] = v.x;
        dst[1] = v.y;
        dst[2] = v.z;
        dst[3] = v.w;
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
          const uint32_t a0 = *reinterpret_cast<const uint32_t*>(qh + g * kStr + col0);
          const uint32_t a1 = *reinterpret_cast<const uint32_t*>(qh + (g + 8) * kStr + col0);
          const uint32_t a2 = *reinterpret_cast<const uint32_t*>(qh + g * kStr + col1);
          const uint32_t a3 = *reinterpret_cast<const uint32_t*>(qh + (g + 8) * kStr + col1);
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(sK + (kn_base + g) * kStr + col0);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(sK + (kn_base + g) * kStr + col1);
          mma_e4m3(d, a0, a1, a2, a3, b0, b1);
        }
        const float w0 = sQW[h * kBM + g];
        const float w1 = sQW[h * kBM + g + 8];
        sum[0] = fmaf(fmaxf(d[0], 0.f), w0, sum[0]);
        sum[1] = fmaf(fmaxf(d[1], 0.f), w0, sum[1]);
        sum[2] = fmaf(fmaxf(d[2], 0.f), w1, sum[2]);
        sum[3] = fmaf(fmaxf(d[3], 0.f), w1, sum[3]);
      }
      const int c0 = kn_base + 2 * t, c1 = c0 + 1;
      const float ks0 = sKS[c0] * inv_norm;
      const float ks1 = sKS[c1] * inv_norm;
      const int p_c0 = p0 + c0, p_c1 = p0 + c1;
      const uint16_t mask = s_owner_mask[u];
      auto store_score = [&](int m_row, float v0, float v1) {
        const int j0 = s_j0[m_row], n = s_n[m_row], base = s_base[m_row];
        const uint64_t tmask = s_tmask[m_row];
        const int64_t dst_row = int64_t(row0 + m_row) * scratch_stride;
        if (p_c0 >= j0 && p_c0 < j0 + n) {
          const bool masked = p_c0 >= base && (((tmask >> (p_c0 - base)) & 1ULL) == 0ULL);
          out[dst_row + (p_c0 - j0)] = masked ? 0u : float_to_sortable(v0);
        }
        if (p_c1 >= j0 && p_c1 < j0 + n) {
          const bool masked = p_c1 >= base && (((tmask >> (p_c1 - base)) & 1ULL) == 0ULL);
          out[dst_row + (p_c1 - j0)] = masked ? 0u : float_to_sortable(v1);
        }
      };
      if ((mask & (1u << g)) != 0u) store_score(g, sum[0] * ks0, sum[1] * ks1);
      if ((mask & (1u << (g + 8))) != 0u) store_score(g + 8, sum[2] * ks0, sum[3] * ks1);
      __syncthreads();
    }
  }
#endif
}

__global__ void fill_causal_kernel(const int* __restrict__ table, int stride, const int* __restrict__ owners,
                                   const int64_t* __restrict__ pos, int budget, int window, int* __restrict__ out,
                                   int ld, int* __restrict__ counts) {
  const int row = blockIdx.x;
  const int end = int(pos[row]) + 1;
  const int j0 = (window > 0 && end > window) ? (end - window) : 0;
  const int n = min(max(end - j0, 0), budget);
  if (threadIdx.x == 0) counts[row] = n;
  const int* src = table + int64_t(owners[row]) * stride + j0;
  int* dst = out + int64_t(row) * ld;
  for (int j = threadIdx.x; j < n; j += blockDim.x) dst[j] = src[j];
}

__global__ void fill_tree_kernel(const int* __restrict__ table, int stride, const int* __restrict__ owners,
                                 const int* __restrict__ seq_start, const int* __restrict__ kv_lens, int seqs,
                                 const uint64_t* __restrict__ tree_mask, int budget, int window, int* __restrict__ out,
                                 int ld, int* __restrict__ counts) {
  const int row = blockIdx.x;
  const DsaRowBounds b = dsa_row_bounds(row, nullptr, seq_start, kv_lens, seqs, tree_mask, 0, window);
  const int* map_owner = table + int64_t(owners[row]) * stride;
  fill_row_bounds(map_owner, b, budget, out + int64_t(row) * ld, counts + row);
}

__global__ void append_tail_kernel(int* __restrict__ out, int ld, int* __restrict__ counts,
                                   const int32_t* __restrict__ tail, int tail_len, int tail_stride, int rows) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  const int base = counts[r];
  const int take = min(tail_len, max(0, ld - base));
  int* dst = out + int64_t(r) * ld + base;
  const int32_t* src = tail + int64_t(r) * tail_stride;
  for (int j = 0; j < take; ++j) dst[j] = src[j];
  counts[r] = base + take;
}

// Single-block-per-row 4-pass 8-bit radix selection (optimal for small spans <= 8K or huge batches rows >= 2*SMs).
// Ties take the earliest logical positions. Stable compaction returns physical addresses in causal order.
__global__ void select_tokens(const unsigned* __restrict__ all, int budget, const int* __restrict__ table, int stride,
                              const int* __restrict__ owners, const int64_t* __restrict__ pos,
                              const int* __restrict__ seq_start, const int* __restrict__ kv_lens, int seqs,
                              const uint64_t* __restrict__ tree_mask, int row_offset, int window, int scratch_stride,
                              int* __restrict__ output, int ld, int* __restrict__ counts) {
  using Scan = cub::BlockScan<int, 256>;
  __shared__ typename Scan::TempStorage tmp;
  __shared__ unsigned hist[256], prefix, remaining, active_mask;
  __shared__ int done;
  const int row = int(blockIdx.x);
  const int tid = threadIdx.x;
  const DsaRowBounds b = dsa_row_bounds(row, pos, seq_start, kv_lens, seqs, tree_mask, row_offset, window);
  const int n = b.n;
  const int* map_owner = table + int64_t(owners[row]) * stride;
  const int* map = map_owner + b.j0;
  const unsigned* a = all + int64_t(row) * scratch_stride;
  int* dst = output + int64_t(row) * ld;
  if (b.valid_n <= budget) {
    fill_row_bounds(map_owner, b, budget, dst, counts + row);
    return;
  }
  if (!tid) {
    counts[row] = budget;
    remaining = budget;
    prefix = 0;
    active_mask = 0;
    done = 0;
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

// =================================================================================================
// Multi-block exact parallel radix top-k (11+11+10 bit passes + contiguous block compaction).
// Bit-identical to select_tokens (earliest-position tie-breaking, causal order), CUDA-graph safe,
// and spreads long-context selection (e.g. 730K-1M tokens) across all SMs of the GPU.
// =================================================================================================

__device__ __forceinline__ void block_slice(int n, int g, int bid, int& start_b, int& end_b) {
  int per = (n + g - 1) / g;
  per = (per + 255) & ~255;
  if (per < 256) per = 256;
  const int64_t s = int64_t(bid) * per;
  start_b = s < n ? int(s) : n;
  const int64_t e = s + per;
  end_b = e < n ? int(e) : n;
}

__device__ __forceinline__ void warp_hist_add(unsigned* s_hist, unsigned bin) {
  const unsigned amask = __activemask();
  const unsigned eq = __match_any_sync(amask, bin);
  const int leader = __ffs(eq) - 1;
  if ((threadIdx.x & 31) == leader) atomicAdd(&s_hist[bin], __popc(eq));
}

__global__ void select_mb_init(const int64_t* __restrict__ pos, const int* __restrict__ seq_start,
                               const int* __restrict__ kv_lens, int seqs, const uint64_t* __restrict__ tree_mask,
                               int row_offset, int budget, int window, int* __restrict__ counts,
                               DsaRowState* __restrict__ states, unsigned* __restrict__ g_hist) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  unsigned* hrow = g_hist + size_t(row) * kHistBins;
  for (int i = tid; i < kHistBins; i += 256) hrow[i] = 0u;
  if (tid == 0) {
    const DsaRowBounds b = dsa_row_bounds(row, pos, seq_start, kv_lens, seqs, tree_mask, row_offset, window);
    counts[row] = min(b.valid_n, budget);
    states[row] = {0u, 0u, unsigned(budget), b.valid_n <= budget ? 1u : 0u};
  }
}

template <int Shift, int NBits, bool FirstPass>
__global__ void __launch_bounds__(256) select_mb_hist(
    const unsigned* __restrict__ all, const int64_t* __restrict__ pos, const int* __restrict__ seq_start,
    const int* __restrict__ kv_lens, int seqs, const uint64_t* __restrict__ tree_mask, int row_offset, int window,
    int scratch_stride, const DsaRowState* __restrict__ states, unsigned* __restrict__ g_hist) {
  constexpr int kBins = 1 << NBits;
  constexpr unsigned kMask = unsigned(kBins - 1);
  const int row = blockIdx.y;
  const DsaRowState st = states[row];
  if (st.done) return;

  const DsaRowBounds b = dsa_row_bounds(row, pos, seq_start, kv_lens, seqs, tree_mask, row_offset, window);
  const int n = b.n;
  int start_b, end_b;
  block_slice(n, gridDim.x, blockIdx.x, start_b, end_b);
  if (start_b >= end_b) return;

  __shared__ unsigned s_hist[kBins];
  const int tid = threadIdx.x;
  for (int i = tid; i < kBins; i += 256) s_hist[i] = 0u;
  __syncthreads();

  const unsigned* a = all + int64_t(row) * scratch_stride;
  const unsigned fm = st.active_mask;
  const unsigned fp = st.prefix;

  // Align to 16 bytes for coalesced uint4 loads even when scratch_stride is odd (e.g. 8193 or 730479).
  const uintptr_t addr0 = reinterpret_cast<uintptr_t>(a + start_b);
  const int mis = int((16u - (addr0 & 15u)) & 15u) >> 2;
  const int vec_start = min(end_b, start_b + mis);
  const int vec_end = vec_start + ((end_b - vec_start) & ~3);

  auto add_scalar = [&](unsigned x) {
    if constexpr (FirstPass) {
      atomicAdd(&s_hist[(x >> Shift) & kMask], 1u);
    } else {
      if ((x & fm) == fp) atomicAdd(&s_hist[(x >> Shift) & kMask], 1u);
    }
  };
  if (start_b + tid < vec_start) add_scalar(a[start_b + tid]);

  const int n_vec = (vec_end - vec_start) >> 2;
  const uint4* av = reinterpret_cast<const uint4*>(a + vec_start);
  for (int vi = tid; vi < n_vec; vi += 256) {
    const uint4 v = av[vi];
    if constexpr (FirstPass) {
      warp_hist_add(s_hist, (v.x >> Shift) & kMask);
      warp_hist_add(s_hist, (v.y >> Shift) & kMask);
      warp_hist_add(s_hist, (v.z >> Shift) & kMask);
      warp_hist_add(s_hist, (v.w >> Shift) & kMask);
    } else {
      if ((v.x & fm) == fp) atomicAdd(&s_hist[(v.x >> Shift) & kMask], 1u);
      if ((v.y & fm) == fp) atomicAdd(&s_hist[(v.y >> Shift) & kMask], 1u);
      if ((v.z & fm) == fp) atomicAdd(&s_hist[(v.z >> Shift) & kMask], 1u);
      if ((v.w & fm) == fp) atomicAdd(&s_hist[(v.w >> Shift) & kMask], 1u);
    }
  }
  if (vec_end + tid < end_b) add_scalar(a[vec_end + tid]);
  __syncthreads();

  unsigned* hrow = g_hist + size_t(row) * kHistBins;
  for (int i = tid; i < kBins; i += 256) {
    const unsigned c = s_hist[i];
    if (c) atomicAdd(&hrow[i], c);
  }
}

template <int Shift, int NBits, bool ClearNext>
__global__ void select_mb_find_bucket(DsaRowState* __restrict__ states, unsigned* __restrict__ g_hist) {
  constexpr int kBins = 1 << NBits;
  constexpr int kStep = kBins >> 8;  // 8 for 2048 bins, 4 for 1024 bins
  using Scan = cub::BlockScan<unsigned, 256>;
  __shared__ typename Scan::TempStorage tmp;

  const int row = blockIdx.x;
  DsaRowState* st = &states[row];
  if (st->done) return;

  const int tid = threadIdx.x;
  unsigned* hrow = g_hist + size_t(row) * kHistBins;
  const int hi = kBins - 1 - tid * kStep;
  const int lo = hi - kStep + 1;

  unsigned my_sum = 0u;
#pragma unroll
  for (int b = hi; b >= lo; --b) my_sum += hrow[b];

  unsigned before = 0u;
  Scan(tmp).ExclusiveSum(my_sum, before);
  const unsigned rem = st->remaining;
  if (before < rem && before + my_sum >= rem) {
    unsigned cur = before;
    for (int b = hi; b >= lo; --b) {
      const unsigned c = hrow[b];
      if (cur + c >= rem) {
        st->prefix |= unsigned(b) << Shift;
        st->active_mask |= unsigned(kBins - 1) << Shift;
        const unsigned new_rem = rem - cur;
        st->remaining = new_rem;
        if (c == new_rem) st->done = 1u;
        break;
      }
      cur += c;
    }
  }
  if constexpr (ClearNext) {
    __syncthreads();
    for (int i = tid; i < kHistBins; i += 256) hrow[i] = 0u;
  }
}

__global__ void __launch_bounds__(256) select_mb_compact_count(
    const unsigned* __restrict__ all, int budget, const int64_t* __restrict__ pos, const int* __restrict__ seq_start,
    const int* __restrict__ kv_lens, int seqs, const uint64_t* __restrict__ tree_mask, int row_offset, int window,
    int scratch_stride, const DsaRowState* __restrict__ states, int* __restrict__ chunk_gt,
    int* __restrict__ chunk_eq) {
  using Reduce = cub::BlockReduce<int, 256>;
  __shared__ typename Reduce::TempStorage tmp_gt, tmp_eq;

  const int row = blockIdx.y;
  const DsaRowBounds b = dsa_row_bounds(row, pos, seq_start, kv_lens, seqs, tree_mask, row_offset, window);
  const int n = b.n;
  if (b.valid_n <= budget) return;

  int start_b, end_b;
  block_slice(n, gridDim.x, blockIdx.x, start_b, end_b);
  const int tid = threadIdx.x;
  int gt = 0, eq = 0;

  if (start_b < end_b) {
    const DsaRowState st = states[row];
    const unsigned fm = st.active_mask;
    const unsigned fp = st.prefix;
    const unsigned* a = all + int64_t(row) * scratch_stride;

    const uintptr_t addr0 = reinterpret_cast<uintptr_t>(a + start_b);
    const int mis = int((16u - (addr0 & 15u)) & 15u) >> 2;
    const int vec_start = min(end_b, start_b + mis);
    const int vec_end = vec_start + ((end_b - vec_start) & ~3);

    auto tally = [&](unsigned raw) {
      const unsigned x = raw & fm;
      gt += int(x > fp);
      eq += int(x == fp);
    };
    if (start_b + tid < vec_start) tally(a[start_b + tid]);
    const int n_vec = (vec_end - vec_start) >> 2;
    const uint4* av = reinterpret_cast<const uint4*>(a + vec_start);
    for (int vi = tid; vi < n_vec; vi += 256) {
      const uint4 v = av[vi];
      tally(v.x);
      tally(v.y);
      tally(v.z);
      tally(v.w);
    }
    if (vec_end + tid < end_b) tally(a[vec_end + tid]);
  }

  const int tot_gt = Reduce(tmp_gt).Sum(gt);
  const int tot_eq = Reduce(tmp_eq).Sum(eq);
  if (tid == 0) {
    const size_t idx = size_t(row) * kMaxBlocksPerRow + blockIdx.x;
    chunk_gt[idx] = tot_gt;
    chunk_eq[idx] = tot_eq;
  }
}

__global__ void select_mb_compact_scan(int budget, const int64_t* __restrict__ pos, const int* __restrict__ seq_start,
                                       const int* __restrict__ kv_lens, int seqs,
                                       const uint64_t* __restrict__ tree_mask, int row_offset, int window, int g,
                                       const DsaRowState* __restrict__ states, const int* __restrict__ chunk_gt,
                                       const int* __restrict__ chunk_eq, int* __restrict__ chunk_out_off,
                                       int* __restrict__ chunk_eq_keep) {
  using Scan = cub::BlockScan<int, kMaxBlocksPerRow>;
  __shared__ typename Scan::TempStorage tmp;

  const int row = blockIdx.x;
  const DsaRowBounds b = dsa_row_bounds(row, pos, seq_start, kv_lens, seqs, tree_mask, row_offset, window);
  if (b.valid_n <= budget) return;

  const int tid = threadIdx.x;
  const size_t idx = size_t(row) * kMaxBlocksPerRow + tid;
  const int gt = tid < g ? chunk_gt[idx] : 0;
  const int eq = tid < g ? chunk_eq[idx] : 0;

  int eq_before = 0;
  Scan(tmp).ExclusiveSum(eq, eq_before);
  __syncthreads();

  const int rem = int(states[row].remaining);
  const int eq_keep = (tid < g) ? max(0, min(eq, rem - eq_before)) : 0;
  const int keep = gt + eq_keep;

  int out_off = 0;
  Scan(tmp).ExclusiveSum(keep, out_off);
  if (tid < g) {
    chunk_out_off[idx] = out_off;
    chunk_eq_keep[idx] = eq_keep;
  }
}

__global__ void __launch_bounds__(256) select_mb_compact_write(
    const unsigned* __restrict__ all, int budget, const int* __restrict__ table, int stride,
    const int* __restrict__ owners, const int64_t* __restrict__ pos, const int* __restrict__ seq_start,
    const int* __restrict__ kv_lens, int seqs, const uint64_t* __restrict__ tree_mask, int row_offset, int window,
    int scratch_stride, const DsaRowState* __restrict__ states, const int* __restrict__ chunk_gt,
    const int* __restrict__ chunk_out_off, const int* __restrict__ chunk_eq_keep, int* __restrict__ output, int ld) {
  using Scan = cub::BlockScan<int, 256>;
  __shared__ typename Scan::TempStorage tmp;

  const int row = blockIdx.y;
  const DsaRowBounds b = dsa_row_bounds(row, pos, seq_start, kv_lens, seqs, tree_mask, row_offset, window);
  const int n = b.n;
  const int* map_owner = table + int64_t(owners[row]) * stride;
  int* dst = output + int64_t(row) * ld;

  if (b.valid_n <= budget) {
    if (blockIdx.x == 0) fill_row_bounds(map_owner, b, budget, dst, nullptr);
    return;
  }

  int start_b, end_b;
  block_slice(n, gridDim.x, blockIdx.x, start_b, end_b);
  if (start_b >= end_b) return;

  const int tid = threadIdx.x;
  const int* map = map_owner + b.j0;

  const size_t cidx = size_t(row) * kMaxBlocksPerRow + blockIdx.x;
  const int gt_cnt = chunk_gt[cidx];
  const int eq_keep = chunk_eq_keep[cidx];
  if (gt_cnt + eq_keep == 0) return;

  const DsaRowState st = states[row];
  const unsigned fm = st.active_mask;
  const unsigned fp = st.prefix;
  const unsigned* a = all + int64_t(row) * scratch_stride;
  int out_off = chunk_out_off[cidx];
  int ties = 0;

  for (int base = start_b; base < end_b; base += 256) {
    const int j = base + tid;
    const bool valid = j < end_b;
    const unsigned x = valid ? (a[j] & fm) : 0u;
    const bool is_gt = valid && (x > fp);
    const bool is_eq = valid && (ties < eq_keep) && (x == fp);
    if (!__syncthreads_or(is_gt || is_eq)) continue;

    bool keep_eq = false;
    if (ties < eq_keep && __syncthreads_or(is_eq)) {
      int eq_before = 0, eq_tot = 0;
      Scan(tmp).ExclusiveSum(int(is_eq), eq_before, eq_tot);
      keep_eq = is_eq && (ties + eq_before < eq_keep);
      ties += eq_tot;
      __syncthreads();
    }
    const bool keep = is_gt || keep_eq;
    int k_before = 0, k_tot = 0;
    Scan(tmp).ExclusiveSum(int(keep), k_before, k_tot);
    if (keep) dst[out_off + k_before] = map[j];
    out_off += k_tot;
    __syncthreads();
  }
}

void launch_select_mb(const unsigned* scratch, int budget, const int* table, int stride, const int* owners,
                      const int64_t* pos, const int* seq_start, const int* kv_lens, int seqs,
                      const uint64_t* tree_mask, int row_offset, int window, int scratch_stride, int* out, int ld,
                      int* counts, int rows, int g, blz_dsa_workspace* ws, cudaStream_t s) {
  auto* state = reinterpret_cast<DsaRowState*>(ws->state);
  const dim3 grid_mb(g, rows);
  select_mb_init<<<rows, 256, 0, s>>>(pos, seq_start, kv_lens, seqs, tree_mask, row_offset, budget, window, counts,
                                      state, ws->hist);
  select_mb_hist<21, 11, true><<<grid_mb, 256, 0, s>>>(scratch, pos, seq_start, kv_lens, seqs, tree_mask, row_offset,
                                                       window, scratch_stride, state, ws->hist);
  select_mb_find_bucket<21, 11, true><<<rows, 256, 0, s>>>(state, ws->hist);
  select_mb_hist<10, 11, false><<<grid_mb, 256, 0, s>>>(scratch, pos, seq_start, kv_lens, seqs, tree_mask, row_offset,
                                                        window, scratch_stride, state, ws->hist);
  select_mb_find_bucket<10, 11, true><<<rows, 256, 0, s>>>(state, ws->hist);
  select_mb_hist<0, 10, false><<<grid_mb, 256, 0, s>>>(scratch, pos, seq_start, kv_lens, seqs, tree_mask, row_offset,
                                                       window, scratch_stride, state, ws->hist);
  select_mb_find_bucket<0, 10, false><<<rows, 256, 0, s>>>(state, ws->hist);
  select_mb_compact_count<<<grid_mb, 256, 0, s>>>(scratch, budget, pos, seq_start, kv_lens, seqs, tree_mask, row_offset,
                                                  window, scratch_stride, state, ws->chunk_gt, ws->chunk_eq);
  select_mb_compact_scan<<<rows, kMaxBlocksPerRow, 0, s>>>(budget, pos, seq_start, kv_lens, seqs, tree_mask, row_offset,
                                                           window, g, state, ws->chunk_gt, ws->chunk_eq,
                                                           ws->chunk_out_off, ws->chunk_eq_keep);
  select_mb_compact_write<<<grid_mb, 256, 0, s>>>(scratch, budget, table, stride, owners, pos, seq_start, kv_lens, seqs,
                                                  tree_mask, row_offset, window, scratch_stride, state, ws->chunk_gt,
                                                  ws->chunk_out_off, ws->chunk_eq_keep, out, ld);
}

cudaError_t dsa_select_impl(B* q, const B* weights, int heads, const void* keys, const float* scales, const int* table,
                            int stride, const int* owners, const int64_t* pos, const int* seq_start,
                            const int* kv_lens, int seqs, const uint64_t* tree_mask, int row_offset, int budget,
                            int window, int scratch_stride, unsigned* scratch, int* out, int ld, int* counts, int rows,
                            blz_dsa_workspace* caller_ws, cudaStream_t s) {
  if (rows <= 0 || budget <= 0 || ld < budget || heads <= 0 || stride <= 0 || scratch_stride <= 0 || window < 0)
    return cudaErrorInvalidValue;
  if (tree_mask != nullptr && (!seq_start || !kv_lens || seqs <= 0 || row_offset < 0)) return cudaErrorInvalidValue;
  const int span = window > 0 ? min(stride, window) : min(stride, scratch_stride);
  if (window > 0 && scratch_stride < span) return cudaErrorInvalidValue;
  int dev = 0;
  cudaGetDevice(&dev);
  const DevProps props = get_dev_props(dev);
  const size_t tc_smem = (size_t(heads) * 16 + 64) * (D + 4) + (size_t(heads) * 16 + 64) * sizeof(float);
  if (rows >= 1 && heads <= 16 && props.sm >= 89 && tc_smem <= 48u * 1024u) {
    const int row_tiles = (rows + 15) / 16;
    const int max_bx = max(1, (span + 63) / 64);
    const int target_blocks = props.sms * 4;
    const int blocks_x = min(max_bx, min(512, max(1, (target_blocks + row_tiles - 1) / row_tiles)));
    scores_prefill_tc<<<dim3(blocks_x, row_tiles), 256, tc_smem, s>>>(
        q, weights, heads, static_cast<const F*>(keys), scales, table, stride, owners, pos, seq_start, kv_lens, seqs,
        tree_mask, row_offset, budget, window, scratch_stride, rows, scratch);
  } else {
    quantize<<<rows * heads, 32, 0, s>>>(q, nullptr, nullptr, nullptr);
    const size_t smem = size_t(heads) * (D + 1) * sizeof(float);
    if (smem > 48u * 1024u) return cudaErrorInvalidValue;
    int blocks_x = min(512, (span + 7) / 8);
    if (rows > 1) blocks_x = min(blocks_x, max(1, (props.sms * 8 + rows - 1) / rows));
    scores<<<dim3(blocks_x, rows), 256, smem, s>>>(q, weights, heads, static_cast<const F*>(keys), scales, table,
                                                   stride, owners, pos, seq_start, kv_lens, seqs, tree_mask, row_offset,
                                                   budget, window, scratch_stride, scratch);
  }
  blz_dsa_workspace* ws = caller_ws ? caller_ws : ensure_fallback_workspace(dev, s);
  if (ws && span > 8192 && rows <= kMaxRowsMb && rows < props.sms * 2) {
    const int g = min(kMaxBlocksPerRow, max(2, (props.sms * 2) / rows));
    launch_select_mb(scratch, budget, table, stride, owners, pos, seq_start, kv_lens, seqs, tree_mask, row_offset,
                     window, scratch_stride, out, ld, counts, rows, g, ws, s);
  } else {
    select_tokens<<<rows, 256, 0, s>>>(scratch, budget, table, stride, owners, pos, seq_start, kv_lens, seqs, tree_mask,
                                       row_offset, window, scratch_stride, out, ld, counts);
  }
  return cudaGetLastError();
}
}

extern "C" cudaError_t blz_dsa_workspace_create(blz_dsa_workspace** out) {
  if (!out) return cudaErrorInvalidValue;
  *out = nullptr;
  int dev = 0;
  cudaError_t err = cudaGetDevice(&dev);
  if (err != cudaSuccess) return err;
  blz_dsa_workspace* ws = alloc_workspace(dev);
  if (!ws) return cudaErrorMemoryAllocation;
  *out = ws;
  return cudaSuccess;
}

extern "C" void blz_dsa_workspace_destroy(blz_dsa_workspace* ws) {
  if (!ws) return;
  if (ws->base) cudaFree(ws->base);
  delete ws;
}

extern "C" cudaError_t blz_dsa_prepare(void) {
  int dev = 0;
  cudaError_t err = cudaGetDevice(&dev);
  if (err != cudaSuccess) return err;
  return ensure_fallback_workspace(dev, nullptr) ? cudaSuccess : cudaErrorMemoryAllocation;
}

extern "C" cudaError_t blz_dsa_store(B* x,void* keys,float* scales,const int64_t* slots,int rows,cudaStream_t s) {
  if (!slots || rows<=0) return cudaErrorInvalidValue;
  quantize<<<rows,32,0,s>>>(x,static_cast<F*>(keys),scales,slots);
  return cudaGetLastError();
}

extern "C" cudaError_t blz_dsa_fill_causal(const int* table, int stride, const int* owners, const int64_t* pos,
                                           int budget, int window, int* out, int ld, int* counts, int rows,
                                           cudaStream_t s) {
  if (rows <= 0 || budget <= 0 || ld < budget || stride <= 0 || window < 0) return cudaErrorInvalidValue;
  fill_causal_kernel<<<rows, 256, 0, s>>>(table, stride, owners, pos, budget, window, out, ld, counts);
  return cudaGetLastError();
}

extern "C" cudaError_t blz_dsa_fill_tree(const int* table, int stride, const int* owners, const int* seq_start,
                                         const int* kv_lens, int seqs, const uint64_t* tree_mask, int budget,
                                         int window, int* out, int ld, int* counts, int rows, cudaStream_t s) {
  if (rows <= 0 || budget <= 0 || ld < budget || stride <= 0 || window < 0 || !seq_start || !kv_lens || seqs <= 0 ||
      !tree_mask)
    return cudaErrorInvalidValue;
  fill_tree_kernel<<<rows, 256, 0, s>>>(table, stride, owners, seq_start, kv_lens, seqs, tree_mask, budget, window,
                                        out, ld, counts);
  return cudaGetLastError();
}

extern "C" cudaError_t blz_dsa_append_tail(int* out, int ld, int* counts, const int32_t* tail, int tail_len,
                                           int tail_stride, int rows, cudaStream_t s) {
  if (rows <= 0 || tail_len <= 0) return cudaSuccess;
  if (!out || !counts || !tail || ld <= 0 || tail_stride < tail_len) return cudaErrorInvalidValue;
  append_tail_kernel<<<unsigned((rows + 63) / 64), 64, 0, s>>>(out, ld, counts, tail, tail_len, tail_stride, rows);
  return cudaGetLastError();
}

extern "C" cudaError_t blz_dsa_select_window_ws(B* q, const B* weights, int heads, const void* keys,
                                                const float* scales, const int* table, int stride, const int* owners,
                                                const int64_t* pos, int budget, int window, int scratch_stride,
                                                unsigned* scratch, int* out, int ld, int* counts, int rows,
                                                blz_dsa_workspace* caller_ws, cudaStream_t s) {
  return dsa_select_impl(q, weights, heads, keys, scales, table, stride, owners, pos, nullptr, nullptr, 0, nullptr, 0,
                         budget, window, scratch_stride, scratch, out, ld, counts, rows, caller_ws, s);
}

extern "C" cudaError_t blz_dsa_select_tree_ws(B* q, const B* weights, int heads, const void* keys, const float* scales,
                                              const int* table, int stride, const int* owners, const int* seq_start,
                                              const int* kv_lens, int seqs, const uint64_t* tree_mask, int row_offset,
                                              int budget, int window, int scratch_stride, unsigned* scratch, int* out,
                                              int ld, int* counts, int rows, blz_dsa_workspace* caller_ws,
                                              cudaStream_t s) {
  return dsa_select_impl(q, weights, heads, keys, scales, table, stride, owners, nullptr, seq_start, kv_lens, seqs,
                         tree_mask, row_offset, budget, window, scratch_stride, scratch, out, ld, counts, rows,
                         caller_ws, s);
}

extern "C" cudaError_t blz_dsa_select_window(B* q,const B* weights,int heads,const void* keys,const float* scales,
  const int* table,int stride,const int* owners,const int64_t* pos,int budget,int window,int scratch_stride,
  unsigned* scratch,int* out,int ld,int* counts,int rows,cudaStream_t s) {
  return blz_dsa_select_window_ws(q,weights,heads,keys,scales,table,stride,owners,pos,budget,window,scratch_stride,
                                  scratch,out,ld,counts,rows,nullptr,s);
}

extern "C" cudaError_t blz_dsa_select(B* q,const B* weights,int heads,const void* keys,const float* scales,
  const int* table,int stride,const int* owners,const int64_t* pos,int budget,unsigned* scratch,
  int* out,int ld,int* counts,int rows,cudaStream_t s) {
  return blz_dsa_select_window(q,weights,heads,keys,scales,table,stride,owners,pos,budget,0,stride,scratch,out,ld,counts,rows,s);
}
