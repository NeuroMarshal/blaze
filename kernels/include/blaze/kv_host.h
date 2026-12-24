// KV pools in pinned host memory (--kv-host): the decode reads the slots QSA selected through a device row cache into
// a compact device pool, so the attention kernels read device memory and only missing rows cross PCIe. The cache is
// blz_nvfp4_row_cache (blaze/qsa.h): direct-mapped, row `slot` at line slot % lines when tag[line] == slot.
//
// A step's rows go through three kernels so that the cache is never read and written at once:
//   blz_kv_host_gather  copies every selected row into the compact pool (from its line when cached, else from host
//                       memory) and lists the missing ones (line, slot, compact row);
//   blz_kv_host_fill    clears the listed lines' tags, then one claimant per line (atomicCAS) writes its row and tag.
// Rows rewritten by the KV store are dropped with blz_nvfp4_row_cache_invalidate first.
// Raw device pointers (the host pool: its mapped device addresses), caller's stream.
#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

#include "blaze/qsa.h"

#ifdef __cplusplus
extern "C" {
#endif

// Publish consecutive packed device rows to distinct physical host slots and refresh their cache lines.
// Negative slots are padding. Cache line collisions retain one of the published rows.
cudaError_t blz_kv_host_publish(blz_nvfp4_pool packed, blz_nvfp4_pool host, blz_nvfp4_row_cache cache,
                                const int64_t* slots, int rows, cudaStream_t stream);

/// \brief Row r < rows reads the slots table[r * ldt + j], j < counts[r], of `pool` (host memory) into rows
/// r * out_stride + j of `out` (device; same heads / dim / format, contiguous rows). Missing rows are appended to
/// fills (int32 triples: line, slot, out row; at most fill_cap, the count in *fill_n, which the caller zeroes first).
cudaError_t blz_kv_host_gather(blz_nvfp4_pool pool, blz_nvfp4_row_cache cache, const int32_t* table, int64_t ldt,
                               const int32_t* counts, int rows, int max_count, blz_nvfp4_pool out, int64_t out_stride,
                               int32_t* fills, int32_t* fill_n, int fill_cap, cudaStream_t stream);

/// \brief Put the rows blz_kv_host_gather listed (now in `out`) into the cache. `fill_cap`: the grid bound (the count
/// is read on the device).
cudaError_t blz_kv_host_fill(blz_nvfp4_row_cache cache, blz_nvfp4_pool out, const int32_t* fills, const int32_t* fill_n,
                             int fill_cap, cudaStream_t stream);

/// \brief Deduplicate selected slots across `rows` rows (each up to `max_count`, length `counts[r]`) into compact rows
/// `[0, *unique_n)` of `out` through `cache`, remapping each `table[r * ldt + j]` to its compact index in
/// `remapped[r * remap_stride + j]`. The caller guarantees at most `unique_cap` distinct non-negative slots appear in
/// the window (e.g. `min(seq_kv_len, rows * max_count)`), and `ht_cap` must be a power of two >= 2 * unique_cap.
/// Resets `ht_key`, `unique_n`, and `fill_n` on `stream` before running (CUDA-graph capturable).
cudaError_t blz_kv_host_dedup_gather(blz_nvfp4_pool pool, blz_nvfp4_row_cache cache, const int32_t* table, int64_t ldt,
                                     const int32_t* counts, int rows, int max_count, int32_t* ht_key, int32_t* ht_val,
                                     int ht_cap, int32_t* unique_slots, int32_t* unique_n, int unique_cap,
                                     int32_t* remapped, int64_t remap_stride, blz_nvfp4_pool out, int32_t* fills,
                                     int32_t* fill_n, int fill_cap, cudaStream_t stream);

#ifdef __cplusplus
}
#endif
