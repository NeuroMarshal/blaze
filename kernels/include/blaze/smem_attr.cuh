// Thread-safe per-device opt-in for dynamic shared memory above the 48 KiB default.
#pragma once

#include <cuda_runtime.h>

#include <atomic>
#include <climits>
#include <cstddef>

namespace blaze {

template <typename Tag, typename Kernel>
inline cudaError_t ensure_max_dynamic_smem(Kernel kernel, size_t smem) {
  // Default 48 KiB limit covers static + dynamic SMEM combined; opt in above 44 KiB so static __shared__ vars fit.
  if (smem <= 44 * 1024) return cudaSuccess;
  if (smem > size_t(INT_MAX)) return cudaErrorInvalidValue;
  int dev = 0;
  cudaError_t err = cudaGetDevice(&dev);
  if (err != cudaSuccess) return err;
  constexpr int kMaxTrackedDevices = 64;
  static std::atomic<size_t> configured[kMaxTrackedDevices] = {};
  if (dev < 0 || dev >= kMaxTrackedDevices) {
    return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem));
  }
  size_t cur = configured[dev].load(std::memory_order_acquire);
  if (cur >= smem) return cudaSuccess;
  err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem));
  if (err != cudaSuccess) return err;
  while (cur < smem && !configured[dev].compare_exchange_weak(cur, smem, std::memory_order_release,
                                                              std::memory_order_relaxed)) {
  }
  return cudaSuccess;
}

}  // namespace blaze

#define BLZ_ENSURE_MAX_DYNAMIC_SMEM(kernel_fn, smem_bytes)                                      \
  ([&]() -> cudaError_t {                                                                       \
    struct BlzSmemTag {};                                                                       \
    return ::blaze::ensure_max_dynamic_smem<BlzSmemTag>((kernel_fn), (smem_bytes));             \
  }())
