// KV pools in pinned host memory: gathers through a device row cache (see blaze/kv_host.h).

#include "blaze/kv_host.h"

namespace blaze {
namespace {

constexpr int kWarps = 8;

// Words of one row: data heads * dim / 2 bytes, scales heads * dim / 16 bytes (NVFP4), copied as 32-bit words.
struct RowWords {
  int data, scale;
};

__device__ __forceinline__ RowWords row_words(const blz_nvfp4_pool& p) {
  return {p.heads * p.dim / 8, p.heads * p.dim / 64};
}

template <typename W>
__device__ __forceinline__ void copy_words(const uint8_t* a, int64_t src, uint8_t* b, int64_t dst, int bytes, int lane) {
  const int n = bytes / int(sizeof(W));
  const W* s = reinterpret_cast<const W*>(a + src * bytes);
  W* d = reinterpret_cast<W*>(b + dst * bytes);
  for (int i = lane; i < n; i += 32) d[i] = s[i];
}

// Copy row `src` of pool `a` to row `dst` of pool `b` (K and V, data and scales) with one warp: 16-byte words when the
// row sizes allow (a host pool is read over PCIe: 512-byte requests per warp instruction instead of 128), else 4-byte.
__device__ __forceinline__ void copy_row(const uint8_t* ak, const uint8_t* av, const uint8_t* aks, const uint8_t* avs,
                                         int64_t src, uint8_t* bk, uint8_t* bv, uint8_t* bks, uint8_t* bvs, int64_t dst,
                                         RowWords rw, int lane) {
  const int db = rw.data * 4, sb = rw.scale * 4;
  // Plain MQA NVFP4 geometry (1 KV head * dim 256): copy K (lanes 0..7), V (lanes 8..15),
  // K scale (lane 16), and V scale (lane 17) in parallel in a single warp pass.
  if (db == 128 && sb == 16) {
    if (lane < 16) {
      const bool is_v = lane >= 8;
      const int col = lane & 7;
      reinterpret_cast<uint4*>((is_v ? bv : bk) + dst * 128)[col] =
          reinterpret_cast<const uint4*>((is_v ? av : ak) + src * 128)[col];
    } else if (lane < 18) {
      const bool sv = lane == 17;
      *reinterpret_cast<uint4*>((sv ? bvs : bks) + dst * 16) =
          *reinterpret_cast<const uint4*>((sv ? avs : aks) + src * 16);
    }
    return;
  }
  // Common NVFP4 geometry (2 KV heads * dim 256): copy K (lanes 0..15) and V (lanes 16..31) side-by-side.
  if (db == 256 && sb == 32) {
    const bool is_v = lane >= 16;
    const int col = lane & 15;
    reinterpret_cast<uint4*>((is_v ? bv : bk) + dst * 256)[col] =
        reinterpret_cast<const uint4*>((is_v ? av : ak) + src * 256)[col];
    if (lane < 4) {
      const bool sv = lane >= 2;
      const int scol = lane & 1;
      reinterpret_cast<uint4*>((sv ? bvs : bks) + dst * 32)[scol] =
          reinterpret_cast<const uint4*>((sv ? avs : aks) + src * 32)[scol];
    }
    return;
  }
  if (db % 16 == 0 && sb % 16 == 0) {
    copy_words<uint4>(ak, src, bk, dst, db, lane);
    copy_words<uint4>(av, src, bv, dst, db, lane);
    if (sb > 0) {
      copy_words<uint4>(aks, src, bks, dst, sb, lane);
      copy_words<uint4>(avs, src, bvs, dst, sb, lane);
    }
    return;
  }
  const uint32_t* sk = reinterpret_cast<const uint32_t*>(ak) + src * rw.data;
  const uint32_t* sv = reinterpret_cast<const uint32_t*>(av) + src * rw.data;
  uint32_t* dk = reinterpret_cast<uint32_t*>(bk) + dst * rw.data;
  uint32_t* dv = reinterpret_cast<uint32_t*>(bv) + dst * rw.data;
  for (int i = lane; i < rw.data; i += 32) dk[i] = sk[i], dv[i] = sv[i];
  if (rw.scale > 0) {
    const uint32_t* ss = reinterpret_cast<const uint32_t*>(aks) + src * rw.scale;
    const uint32_t* sw = reinterpret_cast<const uint32_t*>(avs) + src * rw.scale;
    uint32_t* ds = reinterpret_cast<uint32_t*>(bks) + dst * rw.scale;
    uint32_t* dw = reinterpret_cast<uint32_t*>(bvs) + dst * rw.scale;
    for (int i = lane; i < rw.scale; i += 32) ds[i] = ss[i], dw[i] = sw[i];
  }
}

__global__ void kv_host_tag_writes(blz_nvfp4_row_cache cache, const int64_t* slots, int rows) {
  const int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r < rows && slots[r] >= 0) {
    const int slot = int(slots[r]);
    atomicExch(cache.tag + slot % cache.lines, slot);
  }
}

__global__ void kv_host_publish(blz_nvfp4_pool packed, blz_nvfp4_pool host, blz_nvfp4_row_cache cache,
                                const int64_t* slots, int rows) {
  const int r = blockIdx.x * kWarps + (threadIdx.x >> 5);
  if (r >= rows || slots[r] < 0) return;
  const int slot = int(slots[r]), lane = threadIdx.x & 31;
  const RowWords rw = row_words(packed);
  copy_row(packed.k_data, packed.v_data, packed.k_scale, packed.v_scale, r,
           const_cast<uint8_t*>(host.k_data), const_cast<uint8_t*>(host.v_data),
           const_cast<uint8_t*>(host.k_scale), const_cast<uint8_t*>(host.v_scale), slot, rw, lane);
  const int line = slot % cache.lines;
  if (cache.tag[line] == slot)
    copy_row(packed.k_data, packed.v_data, packed.k_scale, packed.v_scale, r,
             cache.k_data, cache.v_data, cache.k_scale, cache.v_scale, line, rw, lane);
}

__global__ void kv_host_publish_one(blz_nvfp4_pool packed, blz_nvfp4_pool host, blz_nvfp4_row_cache cache,
                                    const int64_t* slots) {
  const int64_t raw = slots[0];
  if (raw < 0) return;
  const int slot = int(raw), lane = threadIdx.x & 31;
  const int line = slot % cache.lines;
  if (lane == 0) cache.tag[line] = slot;
  __syncwarp();
  const RowWords rw = row_words(packed);
  copy_row(packed.k_data, packed.v_data, packed.k_scale, packed.v_scale, 0,
           const_cast<uint8_t*>(host.k_data), const_cast<uint8_t*>(host.v_data),
           const_cast<uint8_t*>(host.k_scale), const_cast<uint8_t*>(host.v_scale), slot, rw, lane);
  copy_row(packed.k_data, packed.v_data, packed.k_scale, packed.v_scale, 0,
           cache.k_data, cache.v_data, cache.k_scale, cache.v_scale, line, rw, lane);
}

// grid: (ceil(max_count / kWarps), rows), block: 32 * kWarps; a warp per (row, selected slot)
__global__ void kv_host_gather_kernel(blz_nvfp4_pool pool, blz_nvfp4_row_cache cache, const int32_t* __restrict__ table,
                                      int64_t ldt, const int32_t* __restrict__ counts, blz_nvfp4_pool out,
                                      int64_t out_stride, int32_t* __restrict__ fills, int32_t* __restrict__ fill_n,
                                      int fill_cap) {
  const int r = blockIdx.y, lane = threadIdx.x & 31;
  const int j = blockIdx.x * kWarps + (threadIdx.x >> 5);
  if (j >= counts[r]) return;
  const int32_t slot = table[int64_t(r) * ldt + j];
  if (slot < 0) return;
  const int64_t dst = int64_t(r) * out_stride + j;
  const RowWords rw = row_words(pool);
  uint8_t* ok = const_cast<uint8_t*>(out.k_data);
  uint8_t* ov = const_cast<uint8_t*>(out.v_data);
  uint8_t* oks = const_cast<uint8_t*>(out.k_scale);
  uint8_t* ovs = const_cast<uint8_t*>(out.v_scale);
  const int line = cache.lines > 0 ? slot % cache.lines : 0;
  if (cache.lines > 0 && cache.tag[line] == slot) {
    copy_row(cache.k_data, cache.v_data, cache.k_scale, cache.v_scale, line, ok, ov, oks, ovs, dst, rw, lane);
    return;
  }
  copy_row(pool.k_data, pool.v_data, pool.k_scale, pool.v_scale, slot, ok, ov, oks, ovs, dst, rw, lane);
  if (cache.lines > 0 && lane == 0) {
    const int i = atomicAdd(fill_n, 1);
    if (i < fill_cap) fills[3 * i] = line, fills[3 * i + 1] = slot, fills[3 * i + 2] = int32_t(dst);
  }
}

__global__ void kv_host_clear_kernel(blz_nvfp4_row_cache cache, const int32_t* __restrict__ fills,
                                     const int32_t* __restrict__ fill_n, int fill_cap) {
  const int n = min(*fill_n, fill_cap);
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) cache.tag[fills[3 * i]] = -1;
}

// a warp per listed row: the first claimant of a cleared line writes it
__global__ void kv_host_claim_kernel(blz_nvfp4_row_cache cache, blz_nvfp4_pool out, const int32_t* __restrict__ fills,
                                     const int32_t* __restrict__ fill_n, int fill_cap) {
  const int n = min(*fill_n, fill_cap), lane = threadIdx.x & 31;
  const RowWords rw = row_words(out);
  for (int i = blockIdx.x * kWarps + (threadIdx.x >> 5); i < n; i += gridDim.x * kWarps) {
    const int line = fills[3 * i], slot = fills[3 * i + 1], src = fills[3 * i + 2];
    int won = 0;
    if (lane == 0) won = atomicCAS(&cache.tag[line], -1, slot) == -1;
    won = __shfl_sync(0xffffffffu, won, 0);
    if (!won) continue;
    copy_row(out.k_data, out.v_data, out.k_scale, out.v_scale, src, cache.k_data, cache.v_data, cache.k_scale,
             cache.v_scale, line, rw, lane);
  }
}

__device__ __forceinline__ uint32_t slot_hash(int32_t slot, uint32_t mask) {
  return (uint32_t(slot) * 0x9e3779b1u) & mask;
}

__global__ void kv_host_dedup_insert_kernel(const int32_t* __restrict__ table, int64_t ldt,
                                            const int32_t* __restrict__ counts, int rows, int max_count,
                                            int32_t* __restrict__ ht_key, int32_t* __restrict__ ht_val, uint32_t mask,
                                            int32_t* __restrict__ unique_slots, int32_t* __restrict__ unique_n,
                                            int unique_cap) {
  const int64_t total = int64_t(rows) * max_count;
  const int64_t step = int64_t(gridDim.x) * blockDim.x;
  for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += step) {
    const int r = int(idx / max_count);
    const int j = int(idx % max_count);
    if (j >= counts[r]) continue;
    const int32_t slot = table[int64_t(r) * ldt + j];
    if (slot < 0) continue;
    uint32_t h = slot_hash(slot, mask);
    for (;;) {
      const int32_t cur = ht_key[h];
      if (cur == slot) break;
      if (cur == -1) {
        const int32_t prev = atomicCAS(&ht_key[h], -1, slot);
        if (prev == -1) {
          const int32_t u = atomicAdd(unique_n, 1);
          if (u < unique_cap) {
            ht_val[h] = u;
            unique_slots[u] = slot;
          }
          break;
        }
        if (prev == slot) break;
      }
      h = (h + 1) & mask;
    }
  }
}

__global__ void kv_host_dedup_remap_kernel(const int32_t* __restrict__ table, int64_t ldt,
                                           const int32_t* __restrict__ counts, int rows, int max_count,
                                           const int32_t* __restrict__ ht_key, const int32_t* __restrict__ ht_val,
                                           uint32_t mask, int32_t* __restrict__ remapped, int64_t remap_stride) {
  const int64_t total = int64_t(rows) * max_count;
  const int64_t step = int64_t(gridDim.x) * blockDim.x;
  for (int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += step) {
    const int r = int(idx / max_count);
    const int j = int(idx % max_count);
    if (j >= counts[r]) continue;
    const int32_t slot = table[int64_t(r) * ldt + j];
    if (slot < 0) {
      remapped[int64_t(r) * remap_stride + j] = -1;
      continue;
    }
    uint32_t h = slot_hash(slot, mask);
    while (ht_key[h] != slot) h = (h + 1) & mask;
    remapped[int64_t(r) * remap_stride + j] = ht_val[h];
  }
}

__global__ void kv_host_gather_unique_kernel(blz_nvfp4_pool pool, blz_nvfp4_row_cache cache,
                                             const int32_t* __restrict__ unique_slots,
                                             const int32_t* __restrict__ unique_n, int unique_cap, blz_nvfp4_pool out,
                                             int32_t* __restrict__ fills, int32_t* __restrict__ fill_n, int fill_cap) {
  const int n = min(*unique_n, unique_cap);
  const int lane = threadIdx.x & 31;
  const int warp_id = blockIdx.x * kWarps + (threadIdx.x >> 5);
  const int warp_step = gridDim.x * kWarps;
  const RowWords rw = row_words(pool);
  uint8_t* ok = const_cast<uint8_t*>(out.k_data);
  uint8_t* ov = const_cast<uint8_t*>(out.v_data);
  uint8_t* oks = const_cast<uint8_t*>(out.k_scale);
  uint8_t* ovs = const_cast<uint8_t*>(out.v_scale);
  for (int u = warp_id; u < n; u += warp_step) {
    const int32_t slot = unique_slots[u];
    if (slot < 0) continue;
    const int line = cache.lines > 0 ? slot % cache.lines : 0;
    if (cache.lines > 0 && cache.tag[line] == slot) {
      copy_row(cache.k_data, cache.v_data, cache.k_scale, cache.v_scale, line, ok, ov, oks, ovs, u, rw, lane);
      continue;
    }
    copy_row(pool.k_data, pool.v_data, pool.k_scale, pool.v_scale, slot, ok, ov, oks, ovs, u, rw, lane);
    if (cache.lines > 0 && fill_n != nullptr && lane == 0) {
      const int i = atomicAdd(fill_n, 1);
      if (i < fill_cap) fills[3 * i] = line, fills[3 * i + 1] = slot, fills[3 * i + 2] = u;
    }
  }
}

}  // namespace
}  // namespace blaze

extern "C" cudaError_t blz_kv_host_gather(blz_nvfp4_pool pool, blz_nvfp4_row_cache cache, const int32_t* table,
                                          int64_t ldt, const int32_t* counts, int rows, int max_count,
                                          blz_nvfp4_pool out, int64_t out_stride, int32_t* fills, int32_t* fill_n,
                                          int fill_cap, cudaStream_t stream) {
  if (rows <= 0 || max_count <= 0) return cudaSuccess;
  // rows are sized as NVFP4 (data and scales): FP8 / BF16 pools are not read here
  if (pool.format != BLZ_KV_NVFP4 || out.format != BLZ_KV_NVFP4) return cudaErrorNotSupported;
  if ((pool.heads * pool.dim) % 64 != 0) return cudaErrorInvalidValue;
  const dim3 grid((max_count + blaze::kWarps - 1) / blaze::kWarps, rows);
  blaze::kv_host_gather_kernel<<<grid, 32 * blaze::kWarps, 0, stream>>>(pool, cache, table, ldt, counts, out, out_stride,
                                                                        fills, fill_n, fill_cap);
  return cudaGetLastError();
}

extern "C" cudaError_t blz_kv_host_fill(blz_nvfp4_row_cache cache, blz_nvfp4_pool out, const int32_t* fills,
                                        const int32_t* fill_n, int fill_cap, cudaStream_t stream) {
  if (cache.lines <= 0 || fill_cap <= 0) return cudaSuccess;
  if (out.format != BLZ_KV_NVFP4) return cudaErrorNotSupported;
  const int blocks = (fill_cap + 255) / 256 < 1024 ? (fill_cap + 255) / 256 : 1024;
  blaze::kv_host_clear_kernel<<<blocks, 256, 0, stream>>>(cache, fills, fill_n, fill_cap);
  blaze::kv_host_claim_kernel<<<blocks * 4, 32 * blaze::kWarps, 0, stream>>>(cache, out, fills, fill_n, fill_cap);
  return cudaGetLastError();
}


extern "C" cudaError_t blz_kv_host_publish(blz_nvfp4_pool packed, blz_nvfp4_pool host, blz_nvfp4_row_cache cache,
                                           const int64_t* slots, int rows, cudaStream_t stream) {
  if (rows <= 0) return cudaSuccess;
  if (packed.format != BLZ_KV_NVFP4 || host.format != packed.format) return cudaErrorNotSupported;
  if (packed.heads != host.heads || packed.dim != host.dim || packed.heads * packed.dim % 64 || cache.lines <= 0)
    return cudaErrorInvalidValue;
  if (rows == 1) {
    blaze::kv_host_publish_one<<<1, 32, 0, stream>>>(packed, host, cache, slots);
    return cudaGetLastError();
  }
  blaze::kv_host_tag_writes<<<(rows + 255) / 256, 256, 0, stream>>>(cache, slots, rows);
  blaze::kv_host_publish<<<(rows + blaze::kWarps - 1) / blaze::kWarps, blaze::kWarps * 32, 0, stream>>>(
      packed, host, cache, slots, rows);
  return cudaGetLastError();
}

extern "C" cudaError_t blz_kv_host_dedup_gather(blz_nvfp4_pool pool, blz_nvfp4_row_cache cache, const int32_t* table,
                                                int64_t ldt, const int32_t* counts, int rows, int max_count,
                                                int32_t* ht_key, int32_t* ht_val, int ht_cap, int32_t* unique_slots,
                                                int32_t* unique_n, int unique_cap, int32_t* remapped,
                                                int64_t remap_stride, blz_nvfp4_pool out, int32_t* fills,
                                                int32_t* fill_n, int fill_cap, cudaStream_t stream) {
  if (rows <= 0 || max_count <= 0) return cudaSuccess;
  if (pool.format != BLZ_KV_NVFP4 || out.format != BLZ_KV_NVFP4) return cudaErrorNotSupported;
  if ((pool.heads * pool.dim) % 64 != 0) return cudaErrorInvalidValue;
  const int64_t total = int64_t(rows) * max_count;
  if (ht_cap <= 0 || (ht_cap & (ht_cap - 1)) != 0 || unique_cap <= 0 || int64_t(ht_cap) < 2 * int64_t(unique_cap)) {
    return cudaErrorInvalidValue;
  }
  cudaError_t err = cudaMemsetAsync(ht_key, 0xff, size_t(ht_cap) * sizeof(int32_t), stream);
  if (err != cudaSuccess) return err;
  err = cudaMemsetAsync(unique_n, 0, sizeof(int32_t), stream);
  if (err != cudaSuccess) return err;
  if (fill_n != nullptr) {
    err = cudaMemsetAsync(fill_n, 0, sizeof(int32_t), stream);
    if (err != cudaSuccess) return err;
  }
  const uint32_t mask = uint32_t(ht_cap - 1);
  const int tblocks = int((total + 255) / 256 < 1024 ? (total + 255) / 256 : 1024);
  blaze::kv_host_dedup_insert_kernel<<<tblocks, 256, 0, stream>>>(table, ldt, counts, rows, max_count, ht_key, ht_val,
                                                                  mask, unique_slots, unique_n, unique_cap);
  blaze::kv_host_dedup_remap_kernel<<<tblocks, 256, 0, stream>>>(table, ldt, counts, rows, max_count, ht_key, ht_val,
                                                                 mask, remapped, remap_stride);
  const int64_t ubound = total < unique_cap ? total : int64_t(unique_cap);
  const int wblocks = int((ubound + blaze::kWarps - 1) / blaze::kWarps < 2048 ? (ubound + blaze::kWarps - 1) / blaze::kWarps : 2048);
  blaze::kv_host_gather_unique_kernel<<<wblocks, 32 * blaze::kWarps, 0, stream>>>(
      pool, cache, unique_slots, unique_n, unique_cap, out, fills, fill_n, fill_cap);
  return cudaGetLastError();
}
