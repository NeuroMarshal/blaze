#include "blaze/sampling.h"
#include <cuda_bf16.h>
#include <cub/block/block_scan.cuh>
#include <cub/device/device_segmented_radix_sort.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <cmath>
#include <cstdint>
#include <climits>

namespace {
constexpr int Threads = 256, K = BLZ_TOPK_MAX;
struct Offset {
  int width;
  __host__ __device__ int operator()(int i) const { return i * width; }
};
using Offsets = thrust::transform_iterator<Offset, thrust::counting_iterator<int>>;
Offsets offsets(int width, int start = 0) { return Offsets(thrust::counting_iterator<int>(start), Offset{width}); }
size_t aligned(size_t n) { return (n + 255) & ~size_t(255); }
struct Work {
  float *values, *canonical, *sorted, *thresh;
  int *ids, *sorted_ids, *counts, *status, *last_id;
  void* sort_space;
  size_t sort_bytes;
  Work(void* ptr, size_t bytes, int rows, int vocab) {
    auto* p = static_cast<char*>(ptr);
    auto take = [&](size_t n) { char* out = p; p += aligned(n); return out; };
    size_t n = size_t(rows) * vocab;
    values = reinterpret_cast<float*>(take(n * 4));
    canonical = reinterpret_cast<float*>(take(n * 4));
    sorted = reinterpret_cast<float*>(take(n * 4));
    ids = reinterpret_cast<int*>(take(n * 4));
    sorted_ids = reinterpret_cast<int*>(take(n * 4));
    counts = reinterpret_cast<int*>(take(rows * 4));
    status = reinterpret_cast<int*>(take(rows * 4));
    thresh = reinterpret_cast<float*>(take(rows * 4));
    last_id = reinterpret_cast<int*>(take(rows * 4));
    sort_space = p; sort_bytes = bytes - size_t(p - static_cast<char*>(ptr));
  }
};

__device__ float reduce_sum(float x) {
  __shared__ float scratch[Threads];
  scratch[threadIdx.x] = x; __syncthreads();
  for (int d = Threads / 2; d; d >>= 1) { if (threadIdx.x < d) scratch[threadIdx.x] += scratch[threadIdx.x + d]; __syncthreads(); }
  float result = scratch[0]; __syncthreads();
  return result;
}
__device__ double reduce_double(double x) {
  __shared__ double scratch[Threads];
  scratch[threadIdx.x] = x; __syncthreads();
  for (int d = Threads / 2; d; d >>= 1) { if (threadIdx.x < d) scratch[threadIdx.x] += scratch[threadIdx.x + d]; __syncthreads(); }
  double result = scratch[0]; __syncthreads();
  return result;
}
__device__ float reduce_max(float x) {
  __shared__ float scratch[Threads];
  scratch[threadIdx.x] = x; __syncthreads();
  for (int d = Threads / 2; d; d >>= 1) { if (threadIdx.x < d) scratch[threadIdx.x] = fmaxf(scratch[threadIdx.x], scratch[threadIdx.x + d]); __syncthreads(); }
  float result = scratch[0]; __syncthreads();
  return result;
}
__device__ int reduce_min(int x) {
  __shared__ int scratch[Threads];
  scratch[threadIdx.x] = x; __syncthreads();
  for (int d = Threads / 2; d; d >>= 1) { if (threadIdx.x < d) scratch[threadIdx.x] = min(scratch[threadIdx.x], scratch[threadIdx.x + d]); __syncthreads(); }
  int result = scratch[0]; __syncthreads();
  return result;
}
__device__ int op(const blz_sampling_row* p, int slot) { return slot < p->len ? p->stages[slot] : 0; }

template <bool Softcap>
__global__ void pack(const uint16_t* x, int local, int vocab, int rank, int rows, float cap, float* full) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * local) return;
  const float logit = __uint_as_float(uint32_t(x[i]) << 16);
  full[size_t(i / local) * vocab + rank * local + i % local] = Softcap ? cap * tanhf(logit / cap) : logit;
}
__device__ __forceinline__ int reduce_int_sum(int x) {
  for (int d = 16; d > 0; d >>= 1) x += __shfl_down_sync(0xffffffffu, x, d);
  __shared__ int ws[Threads / 32];
  if ((threadIdx.x & 31) == 0) ws[threadIdx.x >> 5] = x;
  __syncthreads();
  int out = 0;
  if (threadIdx.x == 0) {
    for (int w = 0; w < Threads / 32; ++w) out += ws[w];
  }
  return out;
}

__global__ void init_reset(int rows, Work w) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r < rows) {
    w.status[r] = 0;
    w.counts[r] = 0;
  }
}

__global__ void init_fill(const float* __restrict__ raw, int vocab, int true_vocab,
                          const uint32_t* __restrict__ valid_ids, const uint32_t* __restrict__ masks,
                          const int* __restrict__ mask_rows, int words, Work w) {
  const int row = blockIdx.y, tid = threadIdx.x;
  const int tiles = gridDim.x, bx = blockIdx.x;
  const int begin = int((int64_t(vocab) * bx) / tiles);
  const int end = int((int64_t(vocab) * (bx + 1)) / tiles);
  const int mrow = mask_rows[row];
  const uint32_t* row_mask = mrow < 0 ? nullptr : (masks + size_t(mrow) * words);
  const size_t row_off = size_t(row) * vocab;
  int count = 0;
  bool bad = false;
  for (int i = begin + tid; i < end; i += Threads) {
    const size_t at = row_off + i;
    float x = raw[at];
    const bool allowed = i < true_vocab && (!valid_ids || ((valid_ids[i >> 5] >> (i & 31)) & 1u)) &&
                         (!row_mask || ((row_mask[i >> 5] >> (i & 31)) & 1u));
    if (allowed && (isnan(x) || x == INFINITY)) bad = true;
    if (!allowed || !isfinite(x)) x = -INFINITY;
    if (x == 0.0f) x = 0.0f;
    w.values[at] = x;
    w.canonical[at] = x;
    w.ids[at] = i;
    count += isfinite(x);
  }
  const int block_count = reduce_int_sum(count);
  const bool block_bad = __syncthreads_or(bad);
  if (tid == 0) {
    if (block_count) atomicAdd(w.counts + row, block_count);
    if (block_bad) atomicExch(w.status + row, -2);
  }
}

__global__ void init_edits_finalize(int vocab, const int* __restrict__ ids, const float* __restrict__ edits,
                                    const int* __restrict__ off, Work w) {
  const int row = blockIdx.x, tid = threadIdx.x;
  const int e0 = off[row], e1 = off[row + 1];
  int removed = 0;
  for (int e = e0 + tid; e < e1; e += Threads) {
    const int id = ids[e];
    if (id < 0 || id >= vocab) continue;
    const size_t at = size_t(row) * vocab + id;
    const float* c = edits + 5 * e;
    if (c[4] != 0.0f) {
      const uint32_t old = atomicExch(reinterpret_cast<unsigned int*>(w.values + at), 0xFF800000u);
      w.canonical[at] = -INFINITY;
      if (isfinite(__uint_as_float(old))) ++removed;
    } else if (isfinite(w.values[at])) {
      const float x = w.values[at];
      const float cv = (x > 0.0f ? x * c[0] : x * c[1]) + (c[2] + c[3]);
      w.canonical[at] = cv;
      if (!isfinite(cv)) atomicExch(w.status + row, -2);
    }
  }
  const int total_removed = reduce_int_sum(removed);
  if (tid == 0) {
    const int n = w.counts[row] - total_removed;
    w.counts[row] = n;
    if (!n && !w.status[row]) w.status[row] = -1;
  }
}

__global__ void transform(int vocab, int slot, const blz_sampling_row* programs,
                          const int* ids, const float* edits, const int* off, Work w) {
  const int row = blockIdx.y, bx = blockIdx.x, tiles = gridDim.x, tid = threadIdx.x;
  const auto& p = programs[row];
  const int kind = op(&p, slot);
  float* z = w.values + size_t(row) * vocab;
  if (kind == 1 || kind == 2) {
    if (bx != 0) return;
    for (int e = off[row] + tid; e < off[row + 1]; e += Threads) {
      int id = ids[e]; if (id < 0 || id >= vocab || !isfinite(z[id])) continue;
      const float* c = edits + e * 5;
      float x = kind == 1 ? (z[id] > 0.0f ? z[id] * c[0] : z[id] * c[1]) + c[2] : z[id] + c[3];
      if (!isfinite(x)) { atomicExch(w.status + row, -2); x = -INFINITY; }
      z[id] = x == 0.0f ? 0.0f : x;
    }
  } else if (kind == 3) {
    if (p.temperature == 0.0f) {
      if (bx != 0) return;
      float mx = -INFINITY; for (int i = tid; i < vocab; i += Threads) mx = fmaxf(mx, z[i]);
      mx = reduce_max(mx);
      int id = INT_MAX; for (int i = tid; i < vocab; i += Threads) if (z[i] == mx) id = min(id, i);
      id = reduce_min(id);
      for (int i = tid; i < vocab; i += Threads) if (i != id) z[i] = -INFINITY;
      if (!tid) w.counts[row] = isfinite(mx) ? 1 : 0;
    } else {
      const int begin = int((int64_t(vocab) * bx) / tiles);
      const int end = int((int64_t(vocab) * (bx + 1)) / tiles);
      const float temp = p.temperature;
      bool bad = false;
      for (int i = begin + tid; i < end; i += Threads) {
        if (isfinite(z[i])) {
          float x = z[i] / temp;
          if (!isfinite(x)) { bad = true; x = -INFINITY; }
          z[i] = x == 0.0f ? 0.0f : x;
        }
      }
      if (__syncthreads_or(bad) && tid == 0) atomicExch(w.status + row, -2);
    }
  }
}

__device__ __forceinline__ uint32_t f32_to_ordered_key(float v) {
  const uint32_t bits = __float_as_uint(v);
  return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

constexpr int kTopG = 64;
constexpr int kTopRegMax = 16;  // kTopG * Threads * kTopRegMax = 262,144

// Stage 1 of 2-stage register-resident bit-exact top-64: each of kTopG blocks owns a contiguous slice of vocab.
__global__ void __launch_bounds__(Threads) top64_stage1_reg(int vocab, Work w) {
  __shared__ int hist[256], prefix, need, gt, taken, warp_n[Threads / 32];
  __shared__ float vals[K];
  __shared__ int ids[K];
  const int row = blockIdx.y, bx = blockIdx.x, tid = threadIdx.x;
  const int s_begin = int((int64_t(vocab) * bx) / kTopG);
  const int s_end = int((int64_t(vocab) * (bx + 1)) / kTopG);
  const int len = s_end - s_begin;
  const int steps = (len + Threads - 1) / Threads;
  const float* z = w.values + size_t(row) * vocab + s_begin;

  float rv[kTopRegMax];
  uint32_t rk[kTopRegMax];
#pragma unroll
  for (int s = 0; s < kTopRegMax; ++s) {
    const int idx = s * Threads + tid;
    if (idx < len) {
      const float v = z[idx];
      rv[s] = v;
      rk[s] = f32_to_ordered_key(v);
    }
  }

  if (!tid) { prefix = 0; need = K; }
  __syncthreads();
  for (int shift = 24; shift >= 0; shift -= 8) {
    hist[tid] = 0;
    __syncthreads();
    const uint32_t highmask = shift == 24 ? 0u : (~0u << (shift + 8));
    const uint32_t pref = uint32_t(prefix);
    for (int s = 0; s < steps; ++s) {
      const int idx = s * Threads + tid;
      if (idx < len && (rk[s] & highmask) == pref) atomicAdd(hist + ((rk[s] >> shift) & 255u), 1);
    }
    __syncthreads();
    if (!tid) {
      int bin = 255, n = 0;
      while (bin && n + hist[bin] < need) n += hist[bin--];
      prefix |= int(uint32_t(bin) << shift);
      need -= n;
    }
    __syncthreads();
  }
  if (!tid) { gt = 0; taken = 0; }
  if (tid < K) { vals[tid] = -INFINITY; ids[tid] = INT_MAX; }
  __syncthreads();
  const uint32_t pref = uint32_t(prefix);
  for (int s = 0; s < steps; ++s) {
    const int idx = s * Threads + tid;
    if (idx < len && rk[s] > pref) {
      const int at = atomicAdd(&gt, 1);
      if (at < K) { vals[at] = rv[s]; ids[at] = s_begin + idx; }
    }
  }
  __syncthreads();
  for (int s = 0; s < steps; ++s) {
    const int idx = s * Threads + tid;
    const bool tie = (idx < len) && (rk[s] == pref);
    const unsigned ballot = __ballot_sync(0xffffffffu, tie);
    if ((tid & 31) == 0) warp_n[tid >> 5] = __popc(ballot);
    __syncthreads();
    int at = taken + __popc(ballot & ((1u << (tid & 31)) - 1));
    for (int j = 0; j < (tid >> 5); ++j) at += warp_n[j];
    if (tie && gt + at < K) { vals[gt + at] = rv[s]; ids[gt + at] = s_begin + idx; }
    __syncthreads();
    if (!tid) for (int j = 0; j < Threads / 32; ++j) taken += warp_n[j];
    __syncthreads();
    if (taken >= need) break;
  }
  for (int span = 2; span <= K; span <<= 1) {
    for (int dist = span >> 1; dist; dist >>= 1) {
      if (tid < K) {
        const int j = tid ^ dist;
        if (j > tid) {
          const bool better = vals[j] > vals[tid] || (vals[j] == vals[tid] && ids[j] < ids[tid]);
          if (better == ((tid & span) == 0)) {
            const float x = vals[tid]; vals[tid] = vals[j]; vals[j] = x;
            const int id = ids[tid]; ids[tid] = ids[j]; ids[j] = id;
          }
        }
      }
      __syncthreads();
    }
  }
  if (tid < K) {
    const size_t at = size_t(row) * vocab + size_t(bx) * K + tid;
    w.sorted[at] = vals[tid];
    w.sorted_ids[at] = ids[tid];
  }
}

// Stage 2: merge kTopG * K = 4096 candidates per row in registers (100% bit-exact tie-breaking).
__global__ void __launch_bounds__(Threads) top64_stage2_reg(int vocab, Work w) {
  __shared__ int hist[256], prefix, need, gt, taken, warp_n[Threads / 32];
  __shared__ float vals[K];
  __shared__ int ids[K];
  constexpr int N = kTopG * K;
  constexpr int steps = N / Threads;  // 16
  const int row = blockIdx.x, tid = threadIdx.x;
  const size_t base = size_t(row) * vocab;

  float rv[steps];
  int ri[steps];
  uint32_t rk[steps];
#pragma unroll
  for (int s = 0; s < steps; ++s) {
    const int idx = s * Threads + tid;
    const float v = w.sorted[base + idx];
    rv[s] = v;
    ri[s] = w.sorted_ids[base + idx];
    rk[s] = f32_to_ordered_key(v);
  }

  if (!tid) { prefix = 0; need = K; }
  __syncthreads();
  for (int shift = 24; shift >= 0; shift -= 8) {
    hist[tid] = 0;
    __syncthreads();
    const uint32_t highmask = shift == 24 ? 0u : (~0u << (shift + 8));
    const uint32_t pref = uint32_t(prefix);
#pragma unroll
    for (int s = 0; s < steps; ++s) {
      if ((rk[s] & highmask) == pref) atomicAdd(hist + ((rk[s] >> shift) & 255u), 1);
    }
    __syncthreads();
    if (!tid) {
      int bin = 255, n = 0;
      while (bin && n + hist[bin] < need) n += hist[bin--];
      prefix |= int(uint32_t(bin) << shift);
      need -= n;
    }
    __syncthreads();
  }
  if (!tid) { gt = 0; taken = 0; }
  if (tid < K) { vals[tid] = -INFINITY; ids[tid] = INT_MAX; }
  __syncthreads();
  const uint32_t pref = uint32_t(prefix);
#pragma unroll
  for (int s = 0; s < steps; ++s) {
    if (rk[s] > pref) {
      const int at = atomicAdd(&gt, 1);
      if (at < K) { vals[at] = rv[s]; ids[at] = ri[s]; }
    }
  }
  __syncthreads();
  for (int s = 0; s < steps; ++s) {
    const bool tie = (rk[s] == pref);
    const unsigned ballot = __ballot_sync(0xffffffffu, tie);
    if ((tid & 31) == 0) warp_n[tid >> 5] = __popc(ballot);
    __syncthreads();
    int at = taken + __popc(ballot & ((1u << (tid & 31)) - 1));
    for (int j = 0; j < (tid >> 5); ++j) at += warp_n[j];
    if (tie && gt + at < K) { vals[gt + at] = rv[s]; ids[gt + at] = ri[s]; }
    __syncthreads();
    if (!tid) for (int j = 0; j < Threads / 32; ++j) taken += warp_n[j];
    __syncthreads();
    if (taken >= need) break;
  }
  for (int span = 2; span <= K; span <<= 1) {
    for (int dist = span >> 1; dist; dist >>= 1) {
      if (tid < K) {
        const int j = tid ^ dist;
        if (j > tid) {
          const bool better = vals[j] > vals[tid] || (vals[j] == vals[tid] && ids[j] < ids[tid]);
          if (better == ((tid & span) == 0)) {
            const float x = vals[tid]; vals[tid] = vals[j]; vals[j] = x;
            const int id = ids[tid]; ids[tid] = ids[j]; ids[j] = id;
          }
        }
      }
      __syncthreads();
    }
  }
  if (tid < K) {
    w.sorted[base + tid] = vals[tid];
    w.sorted_ids[base + tid] = ids[tid];
  }
}

// Radix-select a bounded prefix in FP32; ties are collected in token order.
__global__ void top64(int vocab, Work w) {
  __shared__ int hist[256], prefix, need, above, gt, taken;
  __shared__ float vals[K]; __shared__ int ids[K];
  int row = blockIdx.x, tid = threadIdx.x, k = min(K, vocab); const float* z = w.values + size_t(row) * vocab;
  if (!tid) { prefix = 0; need = k; above = 0; }
  __syncthreads();
  for (int shift = 24; shift >= 0; shift -= 8) {
    hist[tid] = 0; __syncthreads();
    for (int i = tid; i < vocab; i += Threads) {
      uint32_t bits = __float_as_uint(z[i]); uint32_t key = bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
      uint32_t highmask = shift == 24 ? 0u : ~0u << (shift + 8);
      if ((key & highmask) == uint32_t(prefix)) atomicAdd(hist + ((key >> shift) & 255), 1);
    }
    __syncthreads();
    if (!tid) {
      int bin = 255, n = 0; while (bin && n + hist[bin] < need) n += hist[bin--];
      prefix |= int(uint32_t(bin) << shift); need -= n; above += n;
    }
    __syncthreads();
  }
  if (!tid) { gt = 0; taken = 0; }
  for (int i = tid; i < K; i += Threads) { vals[i] = -INFINITY; ids[i] = INT_MAX; }
  __syncthreads();
  for (int i = tid; i < vocab; i += Threads) {
    uint32_t bits = __float_as_uint(z[i]); uint32_t key = bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
    if (key > uint32_t(prefix)) { int at = atomicAdd(&gt, 1); if (at < K) vals[at] = z[i], ids[at] = i; }
  }
  __syncthreads();
  __shared__ int warp_n[Threads / 32];
  for (int base = 0; base < vocab; base += Threads) {
    int i = base + tid; uint32_t bits = i < vocab ? __float_as_uint(z[i]) : 0;
    uint32_t key = bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
    bool tie = i < vocab && key == uint32_t(prefix);
    unsigned ballot = __ballot_sync(0xffffffffu, tie);
    if ((tid & 31) == 0) warp_n[tid >> 5] = __popc(ballot);
    __syncthreads();
    int at = taken + __popc(ballot & ((1u << (tid & 31)) - 1));
    for (int j = 0; j < (tid >> 5); ++j) at += warp_n[j];
    if (tie && gt + at < k) vals[gt + at] = z[i], ids[gt + at] = i;
    __syncthreads();
    if (!tid) for (int j = 0; j < Threads / 32; ++j) taken += warp_n[j];
    __syncthreads(); if (taken >= need) break;
  }
  for (int span = 2; span <= K; span <<= 1) for (int dist = span >> 1; dist; dist >>= 1) {
    if (tid < K) {
      int j = tid ^ dist;
      if (j > tid) {
        bool better = vals[j] > vals[tid] || (vals[j] == vals[tid] && ids[j] < ids[tid]);
        if (better == ((tid & span) == 0)) { float x = vals[tid]; vals[tid] = vals[j]; vals[j] = x; int id = ids[tid]; ids[tid] = ids[j]; ids[j] = id; }
      }
    }
    __syncthreads();
  }
  if (tid < k) { size_t at = size_t(row) * vocab + tid; w.sorted[at] = vals[tid]; w.sorted_ids[at] = ids[tid]; }
}

__global__ void filter_decide(int vocab, int slot, const blz_sampling_row* programs, Work w) {
  int row = blockIdx.x, tid = threadIdx.x; const auto& p = programs[row]; int kind = op(&p, slot);
  if (kind < 4 || kind > 8) {
    if (!tid) w.last_id[row] = -2;
    return;
  }
  float* z = w.values + size_t(row) * vocab;
  if (kind == 7) {
    double sum = 0; int n = 0; float mx = -INFINITY;
    for (int i = tid; i < vocab; i += Threads) if (isfinite(z[i])) { sum += z[i]; ++n; mx = fmaxf(mx, z[i]); }
    sum = reduce_double(sum); n = int(reduce_sum(float(n))); mx = reduce_max(mx);
    double mean = n ? sum / n : 0, var = 0;
    for (int i = tid; i < vocab; i += Threads) if (isfinite(z[i])) { double d = z[i] - mean; var += d * d; }
    var = reduce_double(var);
    double cutoff = double(mx) - double(p.top_nsigma) * sqrt(n ? var / n : 0);
    int count = 0;
    for (int i = tid; i < vocab; i += Threads) { if (isfinite(z[i]) && double(z[i]) < cutoff) z[i] = -INFINITY; count += isfinite(z[i]); }
    count = int(reduce_sum(float(count)));
    if (!tid) { w.counts[row] = count; w.last_id[row] = -2; }
    return;
  }
  const int count = w.counts[row];
  const float* ranked = w.sorted + size_t(row) * vocab;
  int parallel_keep = count;
  const bool wide_nucleus = kind == 5 && p.top_p < 1 && count > Threads;
  if (wide_nucleus) {
    using Scan = cub::BlockScan<double, Threads>;
    __shared__ Scan::TempStorage scan;
    const int begin = int(int64_t(count) * tid / Threads);
    const int end = int(int64_t(count) * (tid + 1) / Threads);
    const double max_logit = ranked[0];
    double mass = 0, prefix = 0, total = 0;
    for (int i = begin; i < end; ++i) mass += exp(double(ranked[i]) - max_logit);
    Scan(scan).ExclusiveSum(mass, prefix, total);
    const double cut = double(p.top_p) * total;
    if (cut >= prefix && cut <= prefix + mass) {
      for (int i = begin; i < end; ++i) {
        prefix += exp(double(ranked[i]) - max_logit);
        if (prefix >= cut) {
          parallel_keep = i + 1;
          break;
        }
      }
    }
    parallel_keep = reduce_min(parallel_keep);
  }
  double total = 0, weighted_total = 0;
  if (!wide_nucleus && ((kind == 5 && p.top_p < 1) || (kind == 8 && p.top_h < 1))) {
    for (int i = tid; i < count; i += Threads) {
      double d = double(ranked[i]) - double(ranked[0]);
      double x = exp(d); total += x; weighted_total += x * d;
    }
    total = reduce_double(total);
    weighted_total = reduce_double(weighted_total);
  }
  if (!tid) {
    int n = count; int keep = parallel_keep;
    const float* sorted = w.sorted + size_t(row) * vocab;
    if (kind == 4 && p.top_k > 0) keep = min(n, p.top_k);
    if (!wide_nucleus && ((kind == 5 && p.top_p < 1) || (kind == 6 && p.min_p > 0) || (kind == 8 && p.top_h < 1))) {
      double sum = total, weighted = weighted_total; float mx = sorted[0];
      double h = sum > 0 ? log(sum) - weighted / sum : 0;
      double mass = 0, wz = 0; keep = 0;
      for (int i = 0; i < n; ++i) {
        double x = exp((double(sorted[i]) - double(mx)));
        if (kind == 6 && x < double(p.min_p)) break;
        mass += x; wz += x * (double(sorted[i]) - double(mx));
        if (kind == 8 && log(mass) - wz / mass > double(p.top_h) * h + 1e-12) break;
        ++keep;
        if (kind == 5 && mass >= double(p.top_p) * sum) break;
      }
      if (n) keep = max(1, keep);
    }
    if (keep) {
      w.thresh[row] = sorted[keep - 1];
      w.last_id[row] = w.sorted_ids[size_t(row) * vocab + keep - 1];
    } else {
      w.thresh[row] = INFINITY;
      w.last_id[row] = -1;
    }
    w.counts[row] = keep;
  }
}

__global__ void filter_mask(int vocab, Work w) {
  const int row = blockIdx.y, bx = blockIdx.x, tiles = gridDim.x, tid = threadIdx.x;
  const int last_id = w.last_id[row];
  if (last_id == -2) return;
  const float threshold = w.thresh[row];
  float* z = w.values + size_t(row) * vocab;
  const int begin = int((int64_t(vocab) * bx) / tiles);
  const int end = int((int64_t(vocab) * (bx + 1)) / tiles);
  for (int i = begin + tid; i < end; i += Threads) {
    const float v = z[i];
    if (v < threshold || (v == threshold && i > last_id)) z[i] = -INFINITY;
  }
}

__global__ void draw(int vocab, const blz_sampling_row* p, Work w, float* out) {
  int r = blockIdx.x, tid = threadIdx.x;
  const float* z = w.sorted + size_t(r) * vocab; const int* ids = w.sorted_ids + size_t(r) * vocab;
  int n = w.counts[r];
  __shared__ double masses[Threads];
  int begin = int(int64_t(n) * tid / Threads), end = int(int64_t(n) * (tid + 1) / Threads);
  double mass = 0;
  if (!w.status[r] && n) for (int i = begin; i < end; ++i) mass += exp(double(z[i]) - double(z[0]));
  masses[tid] = mass; __syncthreads();
  double total = reduce_double(mass), prefix = 0;
  for (int t = 0; t < tid; ++t) prefix += masses[t];
  double target = double(p[r].draw) * total;
  int choice = INT_MAX;
  if (mass && target >= prefix && (target < prefix + mass || tid == Threads - 1)) {
    double acc = prefix; choice = ids[end - 1];
    for (int i = begin; i < end; ++i) { acc += exp(double(z[i]) - double(z[0])); if (target < acc) { choice = ids[i]; break; } }
  }
  choice = reduce_min(choice);
  if (!tid) {
    int id = w.status[r] ? w.status[r] : choice == INT_MAX ? -1 : choice;
    out[(size_t(r) * (K + 2) + K + 1) * 2 + 1] = float(id);
    out[(size_t(r) * (K + 2) + K + 1) * 2] = id >= 0 ? w.canonical[size_t(r) * vocab + id] : -INFINITY;
  }
}
__global__ void export_results(int vocab, bool logprobs, Work w, float* out) {
  int r = blockIdx.x, tid = threadIdx.x; size_t base = size_t(r) * (K + 2) * 2;
  for (int j = tid; j < K; j += Threads) {
    out[base + 2 * j] = j < vocab ? w.sorted[size_t(r) * vocab + j] : -INFINITY;
    out[base + 2 * j + 1] = j < vocab ? float(w.sorted_ids[size_t(r) * vocab + j]) : -1;
  }
  double sum = 0; float mx = -INFINITY;
  const float* z = w.canonical + size_t(r) * vocab;
  if (logprobs) for (int i = tid; i < vocab; i += Threads) mx = fmaxf(mx, z[i]);
  mx = reduce_max(mx);
  if (logprobs && isfinite(mx)) for (int i = tid; i < vocab; i += Threads) sum += exp((double(z[i]) - double(mx)));
  sum = reduce_double(sum);
  if (!tid) { out[base + K * 2] = sum > 0 ? float(double(mx) + log(sum)) : 0; out[base + K * 2 + 1] = -2; }
}
} // namespace

extern "C" size_t blz_sampling_workspace_bytes(int rows, int vocab) {
  size_t bytes = 0;
  cub::DeviceSegmentedRadixSort::SortPairsDescending(nullptr, bytes, static_cast<float*>(nullptr), static_cast<float*>(nullptr),
      static_cast<int*>(nullptr), static_cast<int*>(nullptr), rows * vocab, rows, offsets(vocab), offsets(vocab, 1));
  return 5 * aligned(size_t(rows) * vocab * 4) + 4 * aligned(size_t(rows) * 4) + bytes;
}
extern "C" cudaError_t blz_sampling_pack(const uint16_t* local, int local_vocab, int vocab, int rank, int rows, float* full, cudaStream_t stream) {
  pack<false><<<(rows * local_vocab + 255) / 256, 256, 0, stream>>>(local, local_vocab, vocab, rank, rows, 0.0f, full);
  return cudaGetLastError();
}
extern "C" cudaError_t blz_sampling_pack_softcap(const uint16_t* logits, int vocab, int rows, float cap, float* out,
                                                  cudaStream_t stream) {
  if (vocab < 1 || rows < 1) return cudaErrorInvalidValue;
  if (!(cap > 0.0f)) return blz_sampling_pack(logits, vocab, vocab, 0, rows, out, stream);
  pack<true><<<(rows * vocab + 255) / 256, 256, 0, stream>>>(logits, vocab, vocab, 0, rows, cap, out);
  return cudaGetLastError();
}
extern "C" cudaError_t blz_sampling_run(const float* raw, int rows, int vocab, int true_vocab, const uint32_t* valid_ids,
    const blz_sampling_row* programs, const int32_t* edit_ids, const float* edits, const int32_t* off,
    const uint32_t* masks, const int32_t* mask_rows, int words, uint32_t execution,
    bool logprobs, void* workspace, size_t bytes, float* out, cudaStream_t stream) {
  if (!rows) return cudaSuccess;
  Work w(workspace, bytes, rows, vocab);
  const int tiles = std::max(1, std::min(64, (vocab + 4095) / 4096));
  const bool fast_top64 = (vocab >= kTopG * K) && (vocab <= kTopG * Threads * kTopRegMax);
  init_reset<<<(rows + 255) / 256, 256, 0, stream>>>(rows, w);
  init_fill<<<dim3(tiles, rows), Threads, 0, stream>>>(raw, vocab, true_vocab, valid_ids, masks, mask_rows, words, w);
  init_edits_finalize<<<rows, Threads, 0, stream>>>(vocab, edit_ids, edits, off, w);
  auto sort = [&](const float* values) {
    return cub::DeviceSegmentedRadixSort::SortPairsDescending(w.sort_space, w.sort_bytes, values, w.sorted, w.ids, w.sorted_ids,
        rows * vocab, rows, offsets(vocab), offsets(vocab, 1), 0, 32, stream);
  };
  auto run_top64 = [&]() {
    if (fast_top64) {
      top64_stage1_reg<<<dim3(kTopG, rows), Threads, 0, stream>>>(vocab, w);
      top64_stage2_reg<<<rows, Threads, 0, stream>>>(vocab, w);
    } else {
      top64<<<rows, Threads, 0, stream>>>(vocab, w);
    }
  };
  bool ordered = false, bounded = execution & (1u << 24);
  for (int slot = 0; slot < 8; ++slot) {
    if (!(execution & (1u << slot))) continue;
    if (execution & (1u << (slot + 16))) {
      transform<<<dim3(tiles, rows), Threads, 0, stream>>>(vocab, slot, programs, edit_ids, edits, off, w);
      ordered = false;
    }
    if (!ordered && (execution & (1u << (slot + 8)))) {
      if (bounded) run_top64();
      else { cudaError_t e = sort(w.values); if (e != cudaSuccess) return e; }
      ordered = true;
    }
    filter_decide<<<rows, Threads, 0, stream>>>(vocab, slot, programs, w);
    filter_mask<<<dim3(tiles, rows), Threads, 0, stream>>>(vocab, w);
  }
  if (!ordered) {
    if (bounded) run_top64();
    else { cudaError_t e = sort(w.values); if (e != cudaSuccess) return e; }
  }
  draw<<<rows, Threads, 0, stream>>>(vocab, programs, w, out);
  if (logprobs) { cudaError_t e = sort(w.canonical); if (e != cudaSuccess) return e; }
  export_results<<<rows, Threads, 0, stream>>>(vocab, logprobs, w, out);
  return cudaGetLastError();
}
