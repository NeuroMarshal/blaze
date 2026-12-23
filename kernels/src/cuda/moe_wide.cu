// Wide route of the hybrid MoE (blaze/moe_wide.h): exact W4A16 on int8 tensor cores.
//
// Fragment mapping (mma.m16n8k16, row.col, int8): lane l holds A rows l/4 and l/4 + 8 at k = 4 (l % 4) .. + 3 and
// B column l/4 at the same k. In an rg16 unit, code word L (byte 4L) holds rows L % 8 (low nibbles) and L % 8 + 8
// (high nibbles) at k = 4 (L / 8) .. + 3, so lane l reads word (l % 4) * 8 + l / 4. D: c0, c1 = row l/4, columns
// 2 (l % 4) and +1; c2, c3 = row l/4 + 8, same columns.
#include <cuda_runtime.h>

#include "blaze/canon.h"
#include "blaze/expert.h"
#include "blaze/moe_wide.h"
#include "blaze/nvfp4_gemm.h"
#include "blaze/nvfp4_mma.cuh"

namespace blaze::wide {
namespace {

struct WideBatch : blz_wide_batch { float relu2_cap; };

constexpr int kWarps = 4;   // row groups per block
constexpr int kNTiles = BLZ_WIDE_TILE_COLS / 8;
constexpr int kUnroll = 4;  // units in flight per lane

__global__ void count_routes(const int32_t* ids, int routes, int experts, int32_t* counts) {
  const int route = blockIdx.x * blockDim.x + threadIdx.x;
  if (route >= routes) return;
  const int expert = ids[route];
  if (unsigned(expert) >= unsigned(experts)) {
    __trap();
    return;
  }
  atomicAdd(counts + expert, 1);
}

__global__ void resident_layout(int32_t* counts, const int32_t* slots, int experts, const uint8_t* pool,
                                 size_t stride, blz_wide_item* items, int2* tiles) {
  int route = 0, tile = 0;
  for (int expert = 0; expert < experts; ++expert) {
    const int n = counts[expert];
    counts[expert] = 0;
    if (n == 0) continue;
    items[expert] = {pool + size_t(slots[expert]) * stride, expert, route, n, 0};
    for (int first = 0; first < n; first += BLZ_WIDE_TILE_COLS) tiles[tile++] = make_int2(expert, first);
    route += n;
  }
}

__global__ void assign_routes(const int32_t* ids, int routes, int topk, int32_t* counts,
                               const blz_wide_item* items, int32_t* route_token, int32_t* route_of) {
  const int route = blockIdx.x * blockDim.x + threadIdx.x;
  if (route >= routes) return;
  const int expert = ids[route];
  const int dst = items[expert].route_begin + atomicAdd(counts + expert, 1);
  route_token[dst] = route / topk;
  route_of[route] = dst;
}

// Four 4-bit codes (one per byte, 0..15) -> four signed bytes c2(code) (same table as the narrow route).
__device__ __forceinline__ uint32_t c2x4(uint32_t codes) {
  const uint32_t idx = codes & 0x07070707u;
  const uint32_t t = idx | (idx >> 4);
  const uint32_t sel = (t & 0xFFu) | ((t >> 8) & 0xFF00u);
  const uint32_t mag = __byte_perm(0x03020100u, 0x0C080604u, sel);  // {0,1,2,3,4,6,8,12}
  const uint32_t neg = ((codes >> 3) & 0x01010101u) * 0xFFu;
  return (mag & ~neg) | (__vneg4(mag) & neg);
}

__device__ __forceinline__ uint32_t ld_u32(const uint8_t* p) { return __ldg(reinterpret_cast<const unsigned*>(p)); }

__device__ __forceinline__ void mma_su(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a0), "r"(a1), "r"(b), "r"(0));
}

__device__ __forceinline__ void mma_ss(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};"
      : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
      : "r"(a0), "r"(a1), "r"(b), "r"(0));
}

__device__ __forceinline__ int64_t shfl_xor_i64(int64_t v, int m) {
  const int lo = __shfl_xor_sync(0xffffffffu, int(v & 0xffffffff), m);
  const int hi = __shfl_xor_sync(0xffffffffu, int(v >> 32), m);
  return (int64_t(hi) << 32) | uint32_t(lo);
}

// int64 sums of one 16-row group of `matrix` (k_dim / 16 units) against up to 32 columns, whose limb planes start at
// col_planes[nt] (plane stride k_dim). acc[nt][j]: j = 0, 1 row l/4, columns 2 (l % 4) + j; j = 2, 3 row l/4 + 8.
template <bool kA8>
__device__ __forceinline__ void group_sums(const uint8_t* __restrict__ group, int blocks, int k_dim,
                                           const uint8_t* const (&col_planes)[kNTiles], int ntiles,
                                           int64_t (&acc)[kNTiles][4]) {
  const int lane = threadIdx.x & 31;
  const int word = (lane & 3) * 8 + (lane >> 2);
  const int r = lane >> 2;
  const int koff = (lane & 3) * 4;
  float facc[kNTiles][4];
#pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[nt][j] = 0, facc[nt][j] = 0.0f;
  for (int b0 = 0; b0 < blocks; b0 += kUnroll) {
    uint32_t w[kUnroll];
    int32_t s0[kUnroll], s1[kUnroll];
#pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
      if (b0 + u < blocks) {
        const uint8_t* un = group + size_t(b0 + u) * expert::kUnitBytes;
        w[u] = ld_u32(un + 4 * word);
        s0[u] = canon::s_hat(un[expert::kUnitCodeBytes + r]);
        s1[u] = canon::s_hat(un[expert::kUnitCodeBytes + r + 8]);
      }
    }
#pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
      if (b0 + u >= blocks) break;
      const uint32_t a0 = c2x4(w[u] & 0x0F0F0F0Fu), a1 = c2x4((w[u] >> 4) & 0x0F0F0F0Fu);
      const int k = 16 * (b0 + u) + koff;
#pragma unroll
      for (int nt = 0; nt < kNTiles; ++nt) {
        if (nt >= ntiles) break;
        const uint8_t* p = col_planes[nt] + k;
        if constexpr (kA8) {
          // D columns 2 (l % 4) + (j & 1); lane 4c holds column c's block shift. FP32 FMAs instead of int64 MACs
          // (the bottleneck of this loop): ~1e-7 relative rounding per term, far below the A8 input error.
          int32_t d[4];
          mma_ss(d, a0, a1, ld_u32(p));
          const int sh_own = col_planes[nt][k_dim + b0 + u];
          const float p0 = __int_as_float((127 + __shfl_sync(0xffffffffu, sh_own, 8 * (lane & 3))) << 23);
          const float p1 = __int_as_float((127 + __shfl_sync(0xffffffffu, sh_own, 8 * (lane & 3) + 4)) << 23);
          const float fs0 = float(s0[u]), fs1 = float(s1[u]);
          facc[nt][0] = fmaf(float(d[0]), fs0 * p0, facc[nt][0]);
          facc[nt][1] = fmaf(float(d[1]), fs0 * p1, facc[nt][1]);
          facc[nt][2] = fmaf(float(d[2]), fs1 * p0, facc[nt][2]);
          facc[nt][3] = fmaf(float(d[3]), fs1 * p1, facc[nt][3]);
          continue;
        }
        int32_t dl[4], dm[4], dh[4];
        mma_su(dl, a0, a1, ld_u32(p));
        mma_su(dm, a0, a1, ld_u32(p + k_dim));
        mma_ss(dh, a0, a1, ld_u32(p + 2 * k_dim));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          // Exact P in wrapping int32 (|P| < 2^31), as limb_dot in the narrow route.
          const int32_t pv = int32_t(uint32_t(dl[j]) + (uint32_t(dm[j]) << 8) + (uint32_t(dh[j]) << 16));
          acc[nt][j] += int64_t(pv) * (j < 2 ? s0[u] : s1[u]);
        }
      }
    }
  }
  if constexpr (kA8) {
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt)
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[nt][j] = __float2ll_rn(facc[nt][j]);
  }
}

template <int A8>
__device__ __forceinline__ void project_group(const uint8_t* weights, int blocks, int width,
        const uint8_t* const (&planes)[kNTiles], int tiles, int64_t (&acc)[kNTiles][4], bool dynamic_a8) {
  if constexpr (A8 == 1) {
    group_sums<true>(weights, blocks, width, planes, tiles, acc);
  } else if constexpr (A8 == 0) {
    group_sums<false>(weights, blocks, width, planes, tiles, acc);
  } else if (dynamic_a8) {
    group_sums<true>(weights, blocks, width, planes, tiles, acc);
  } else {
    group_sums<false>(weights, blocks, width, planes, tiles, acc);
  }
}

#ifdef BLZ_FP4_MMA
__device__ __forceinline__ uint32_t compact_nibbles(uint32_t v) {
  return (v & 0xfu) | ((v >> 4) & 0xf0u) | ((v >> 8) & 0xf00u) | ((v >> 12) & 0xf000u);
}

__device__ __forceinline__ uint32_t scale_word(const uint8_t* p, int stride) {
  return uint32_t(p[0]) | (uint32_t(p[stride]) << 8) | (uint32_t(p[2 * stride]) << 16) |
         (uint32_t(p[3 * stride]) << 24);
}

__device__ __forceinline__ void wide_cp_async16(void* dst, const void* src, bool valid) {
  const uint32_t d = uint32_t(__cvta_generic_to_shared(dst));
  const int n = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(src), "r"(n));
}

__device__ __forceinline__ void wide_cp_async4(void* dst, const void* src, bool valid) {
  const uint32_t d = uint32_t(__cvta_generic_to_shared(dst));
  const int n = valid ? 4 : 0;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(d), "l"(src), "r"(n));
}
#endif

// 8-warp (4 M-warps x 2 N-warps) SM120a native FP4 wide projection: 64 weight rows x up to 128 route columns per CTA.
// Cooperative 3-stage cp.async streams gathered activation blocks into bank-free shared memory once for all 4 M-warps,
// cutting HBM weight reads by up to 4x and eliminating redundant activation gathers across warps.
template <bool Down, bool Capped>
__global__ void __launch_bounds__(256) native_fp4_project(WideBatch bt) {
#ifdef BLZ_FP4_MMA
  const int2 tile = bt.tiles[blockIdx.y];
  if (tile.x < 0) return;
  const blz_wide_item it = bt.items[tile.x];
  const auto geo = expert::Geometry::from_cap(bt.hidden, bt.inter, bt.relu2_cap);
  const int max_groups = Down ? geo.d_groups() : geo.gu_groups();
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp >> 1, wn = warp & 1;
  const int group = blockIdx.x * kWarps + wm;
  const int row = lane >> 2, lane_k = lane & 3;
  const int inner = Down ? bt.inter : bt.hidden;
  const int blocks = inner >> 4;
  const int steps = blocks >> 2;
  const int tile_cols = bt.native_fp4 > 1 ? min(bt.native_fp4, BLZ_WIDE_FP4_TILE_COLS) : BLZ_WIDE_TILE_COLS;
  const int columns = min(tile_cols, it.ncols - tile.y);
  if (columns <= 0) return;
  const int col_base = wn * 64;
  const int w_cols = max(0, min(64, columns - col_base));
  const int w_ntiles = (w_cols + 7) >> 3;
  const bool active = group < max_groups && w_ntiles > 0;

  constexpr int kStages = 3;
  constexpr int kCols = BLZ_WIDE_FP4_TILE_COLS;  // 128
  constexpr int kBRow = 48;                      // 32B codes + 16B bank-conflict-free pad
  __shared__ __align__(16) uint8_t s_bc[kStages][kCols][kBRow];
  __shared__ __align__(16) uint32_t s_bs[kStages][kCols];
  __shared__ int s_input[kCols];

  if (tid < kCols) {
    const int c = min(tid, columns - 1);
    const int route = it.route_begin + tile.y + c;
    s_input[tid] = Down ? route - bt.route0 : bt.route_token[route];
  }
  __syncthreads();

  const uint8_t* x_codes = Down ? bt.h_planes : bt.x_planes;
  const uint8_t* x_scales = x_codes + size_t(Down ? bt.n_routes : bt.tokens) * (inner >> 1);
  const float* x_outer = reinterpret_cast<const float*>(Down ? bt.h_emax : bt.x_emax);
  const uint8_t* weights =
      active ? it.record + (Down ? geo.gu_bytes() : 0) + expert::unit_offset(group, 0, blocks) : nullptr;

  const int load_col = tid >> 1;
  const int load_half = tid & 1;
  const bool load_valid = load_col < columns;
  const int load_input = s_input[load_col];
  const uint8_t* load_c_base = x_codes + size_t(load_input) * (inner >> 1) + load_half * 16;
  const uint8_t* load_s_base = x_scales + size_t(load_input) * blocks;

  auto load_b = [&](int step, int stage) {
    const int block = step * 4;
    wide_cp_async16(&s_bc[stage][load_col][load_half * 16], load_c_base + block * 8, load_valid);
    if (load_half == 0) wide_cp_async4(&s_bs[stage][load_col], load_s_base + block, load_valid);
  };

  float acc[8][4] = {};
  load_b(0, 0);
  asm volatile("cp.async.commit_group;\n");
  if (steps > 1) {
    load_b(1, 1);
    asm volatile("cp.async.commit_group;\n");
  }

  for (int s = 0; s < steps; ++s) {
    if (s + 1 < steps) {
      asm volatile("cp.async.wait_group 1;\n");
    } else {
      asm volatile("cp.async.wait_group 0;\n");
    }
    __syncthreads();
    if (active) {
      const int cur = s % kStages;
      const uint8_t* weight = weights + size_t(s * 4) * expert::kUnitBytes;
      const uint8_t* word = weight + (lane_k >> 1) * expert::kUnitBytes + (lane_k & 1) * 64 + row * 4;
      const uint32_t lo0 = ld_u32(word), lo1 = ld_u32(word + 32);
      const uint32_t hi0 = ld_u32(word + 2 * expert::kUnitBytes), hi1 = ld_u32(word + 2 * expert::kUnitBytes + 32);
      const uint32_t a0 = compact_nibbles(lo0) | (compact_nibbles(lo1) << 16);
      const uint32_t a1 = compact_nibbles(lo0 >> 4) | (compact_nibbles(lo1 >> 4) << 16);
      const uint32_t a2 = compact_nibbles(hi0) | (compact_nibbles(hi1) << 16);
      const uint32_t a3 = compact_nibbles(hi0 >> 4) | (compact_nibbles(hi1 >> 4) << 16);
      const uint32_t sfa = scale_word(weight + expert::kUnitCodeBytes + row + (lane & 1) * 8, expert::kUnitBytes);
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        if (nt >= w_ntiles) break;
        const int sc = col_base + min(nt * 8 + row, w_cols - 1);
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_bc[cur][sc][lane_k * 4]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_bc[cur][sc][16 + lane_k * 4]);
        const uint32_t sfb = s_bs[cur][sc];
        blaze::nvfp4_mma(acc[nt], a0, a1, a2, a3, b0, b1, sfa, sfb);
      }
    }
    if (s + 2 < steps) {
      load_b(s + 2, (s + 2) % kStages);
      asm volatile("cp.async.commit_group;\n");
    }
  }
  if (!active) return;

  const float* mult = bt.mult + size_t(it.expert) * 3;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    if (nt >= w_ntiles) break;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float up = 0.0f;
      if constexpr (!Down) {
        up = geo.ungated() ? 0.f : __shfl_xor_sync(0xffffffffu, acc[nt][j], 4);
        if (!geo.ungated() && (row & 1)) continue;
      }
      const int c = col_base + nt * 8 + lane_k * 2 + (j & 1);
      if (c >= columns) continue;
      const int route = it.route_begin + tile.y + c;
      const int local = route - bt.route0;
      const int output_row = group * 16 + row + (j < 2 ? 0 : 8);
      if constexpr (Down) {
        bt.y[size_t(local) * bt.hidden + output_row] = canon::bf16_rn((acc[nt][j] * x_outer[local]) * mult[2]);
      } else {
        const float scale = x_outer[s_input[c]];
        const uint16_t g = canon::bf16_rn((acc[nt][j] * scale) * mult[0]);
        if (geo.ungated()) {
          bt.h[size_t(local) * bt.inter + output_row] = canon::clamped_relu2_bf16(g, bt.relu2_cap);
          continue;
        }
        const uint16_t u = canon::bf16_rn((up * scale) * mult[1]);
        bt.h[size_t(local) * bt.inter + output_row / 2] = Capped
            ? canon::capped_swiglu_bf16(g, u, bt.gate_cap, bt.up_cap)
            : canon::swiglu_bf16(g, u);
      }
    }
  }
#endif
}

// grid (gu_groups / kWarps, n_tiles); warp = one 16-row group of the gate/up matrix (rows 2p gate, 2p + 1 up).
template <bool Capped, int A8>
__global__ void __launch_bounds__(32 * kWarps) gate_up_kernel(WideBatch bt) {
  const int2 tile = bt.tiles[blockIdx.y];
  if (tile.x < 0) return;
  const blz_wide_item it = bt.items[tile.x];
  const auto geo = expert::Geometry::from_cap(bt.hidden, bt.inter, bt.relu2_cap);
  const int g = blockIdx.x * kWarps + threadIdx.x / 32;
  if (g >= geo.gu_groups()) return;
  const int lane = threadIdx.x & 31;
  const int H = bt.hidden, I = bt.inter;
  const int cols = min(BLZ_WIDE_TILE_COLS, it.ncols - tile.y);
  const int ntiles = (cols + 7) / 8;
  const uint8_t* col_planes[kNTiles];
#pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    const int c = min(nt * 8 + (lane >> 2), cols - 1);  // padding columns repeat the last one (not stored)
    const int token = bt.route_token[it.route_begin + tile.y + c];
    col_planes[nt] = bt.x_planes + size_t(token) * 3 * H;
  }
  int64_t acc[kNTiles][4];
  project_group<A8>(it.record + expert::unit_offset(g, 0, geo.gu_blocks()), geo.gu_blocks(), H, col_planes, ntiles, acc, bt.a8);
  const float mg = bt.mult[size_t(it.expert) * 3], mu = bt.mult[size_t(it.expert) * 3 + 1];
  const int r = lane >> 2;
#pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    if (nt >= ntiles) break;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int64_t partner = geo.ungated() ? 0 : shfl_xor_i64(acc[nt][j], 4);  // row r ^ 1: gate <-> up
      if (!geo.ungated() && (r & 1)) continue;
      const int c = nt * 8 + 2 * (lane & 3) + (j & 1);
      if (c >= cols) continue;
      const int route = it.route_begin + tile.y + c;
      const int x_e = bt.x_emax[bt.route_token[route]];
      const int row = 16 * g + r + (j < 2 ? 0 : 8);  // even: gate row of p = row / 2
      uint16_t v = canon::kCanonicalNaN;
      if (x_e >= 0) {
        const uint16_t gv = canon::a16_row_output(acc[nt][j], x_e, mg);
        const uint16_t uv = canon::a16_row_output(partner, x_e, mu);
        if (geo.ungated()) v = canon::clamped_relu2_bf16(gv, bt.relu2_cap);
        else if constexpr (Capped) v = canon::capped_swiglu_bf16(gv, uv, bt.gate_cap, bt.up_cap);
        else v = canon::swiglu_bf16(gv, uv);
      }
      bt.h[size_t(route - bt.route0) * I + (geo.ungated() ? row : row / 2)] = v;
    }
  }
}

// One block per route: exponent and A16 limb planes of h (as the narrow finalize).
__global__ void h_encode_kernel(blz_wide_batch bt) {
  const int lr = blockIdx.x;
  const int I = bt.inter;
  const uint16_t* h = bt.h + size_t(lr) * I;
  __shared__ int s_emax;
  int e = 1;
  bool nonfinite = false;
  for (int p = threadIdx.x; p < I; p += blockDim.x) {
    const uint16_t v = h[p];
    nonfinite |= canon::bf16_nonfinite(v);
    e = max(e, canon::a16_exp(v));
  }
  e = __reduce_max_sync(0xffffffffu, e);
  nonfinite = __any_sync(0xffffffffu, nonfinite);
  if (threadIdx.x == 0) s_emax = 0;
  __syncthreads();
  if ((threadIdx.x & 31) == 0) atomicMax(&s_emax, nonfinite ? 0x7fffffff : e);
  __syncthreads();
  const int emax = s_emax == 0x7fffffff ? -1 : s_emax;
  if (threadIdx.x == 0) bt.h_emax[lr] = emax;
  uint8_t* planes = bt.h_planes + size_t(lr) * 3 * I;
  for (int p = threadIdx.x; p < I; p += blockDim.x) {
    const int32_t v = emax < 0 ? 0 : canon::a16_encode(h[p], emax);
    planes[p] = uint8_t(v & 0xFF);
    planes[I + p] = uint8_t((v >> 8) & 0xFF);
    planes[2 * I + p] = uint8_t((v >> 16) & 0xFF);
  }
}

// grid (d_groups / kWarps, n_tiles); warp = one 16-row group of the down matrix.
template <int A8>
__global__ void __launch_bounds__(32 * kWarps) down_kernel(WideBatch bt) {
  const int2 tile = bt.tiles[blockIdx.y];
  if (tile.x < 0) return;
  const blz_wide_item it = bt.items[tile.x];
  const auto geo = expert::Geometry::from_cap(bt.hidden, bt.inter, bt.relu2_cap);
  const int g = blockIdx.x * kWarps + threadIdx.x / 32;
  if (g >= geo.d_groups()) return;
  const int lane = threadIdx.x & 31;
  const int H = bt.hidden, I = bt.inter;
  const int cols = min(BLZ_WIDE_TILE_COLS, it.ncols - tile.y);
  const int ntiles = (cols + 7) / 8;
  const uint8_t* col_planes[kNTiles];
#pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    const int c = min(nt * 8 + (lane >> 2), cols - 1);
    col_planes[nt] = bt.h_planes + size_t(it.route_begin + tile.y + c - bt.route0) * 3 * I;
  }
  int64_t acc[kNTiles][4];
  const uint8_t* down = it.record + geo.gu_bytes() + expert::unit_offset(g, 0, geo.d_blocks());
  project_group<A8>(down, geo.d_blocks(), I, col_planes, ntiles, acc, bt.a8);
  const float md = bt.mult[size_t(it.expert) * 3 + 2];
  const int r = lane >> 2;
#pragma unroll
  for (int nt = 0; nt < kNTiles; ++nt) {
    if (nt >= ntiles) break;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c = nt * 8 + 2 * (lane & 3) + (j & 1);
      if (c >= cols) continue;
      const int lr = it.route_begin + tile.y + c - bt.route0;
      const int he = bt.h_emax[lr];
      const int row = 16 * g + r + (j < 2 ? 0 : 8);
      bt.y[size_t(lr) * H + row] = he < 0 ? canon::kCanonicalNaN : canon::a16_row_output(acc[nt][j], he, md);
    }
  }
}

// One block per token: emax and limb planes (same encoding as the narrow plan kernel).
__global__ void encode_kernel(const uint16_t* __restrict__ x, int H, uint8_t* planes_out, int32_t* emax_out) {
  const int t = blockIdx.x, tid = threadIdx.x, chunks = H / 8;
  const uint4* xv = reinterpret_cast<const uint4*>(x + size_t(t) * H);
  __shared__ int s_emax;
  int e = 1;
  bool nonfinite = false;
  for (int c = tid; c < chunks; c += blockDim.x) {
    const uint4 v = xv[c];
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint16_t b = uint16_t(w[i / 2] >> (16 * (i % 2)));
      nonfinite |= canon::bf16_nonfinite(b);
      e = max(e, canon::a16_exp(b));
    }
  }
  e = __reduce_max_sync(0xffffffffu, e);
  nonfinite = __any_sync(0xffffffffu, nonfinite);
  if (tid == 0) s_emax = 0;
  __syncthreads();
  if ((tid & 31) == 0) atomicMax(&s_emax, nonfinite ? 0x7fffffff : e);
  __syncthreads();
  const int emax = s_emax;
  uint8_t* planes = planes_out + size_t(t) * 3 * H;
  for (int c = tid; c < chunks; c += blockDim.x) {
    const uint4 v = xv[c];
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    uint32_t lo[2] = {0, 0}, mid[2] = {0, 0}, hi[2] = {0, 0};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint16_t b = uint16_t(w[i / 2] >> (16 * (i % 2)));
      const int32_t q = emax == 0x7fffffff ? 0 : canon::a16_encode(b, emax);
      const int sh = 8 * (i % 4);
      lo[i / 4] |= uint32_t(q & 0xFF) << sh;
      mid[i / 4] |= uint32_t((q >> 8) & 0xFF) << sh;
      hi[i / 4] |= uint32_t((q >> 16) & 0xFF) << sh;
    }
    const size_t o = size_t(c) * 8;
    *reinterpret_cast<uint2*>(planes + o) = make_uint2(lo[0], lo[1]);
    *reinterpret_cast<uint2*>(planes + H + o) = make_uint2(mid[0], mid[1]);
    *reinterpret_cast<uint2*>(planes + 2 * H + o) = make_uint2(hi[0], hi[1]);
  }
  if (tid == 0) emax_out[t] = emax == 0x7fffffff ? -1 : emax;
}

// One block per row, one thread per 16-value block: all three limb planes are read before any byte is rewritten.
__global__ void to_a8_kernel(uint8_t* planes, int k_dim) {
  uint8_t* row = planes + size_t(blockIdx.x) * 3 * k_dim;
  const int b = threadIdx.x, blocks = k_dim / 16;
  int32_t x[16];
  int32_t amax = 0;
  if (b < blocks) {
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const int k = 16 * b + j;
      x[j] = int32_t(row[k]) | (int32_t(row[k_dim + k]) << 8) | (int32_t(int8_t(row[2 * k_dim + k])) * 65536);
      amax = max(amax, abs(x[j]));
    }
  }
  __syncthreads();
  if (b >= blocks) return;
  int sh = 0;
  while ((amax >> sh) > 127) ++sh;
  const int32_t half = sh ? 1 << (sh - 1) : 0;
#pragma unroll
  for (int j = 0; j < 16; ++j) row[16 * b + j] = uint8_t(int8_t(min(127, max(-127, (x[j] + half) >> sh))));
  row[k_dim + b] = uint8_t(sh);
}

// One thread per (token, 8 outputs): all K route outputs loaded, then summed in k order (as the narrow combine).
template <typename Output>
__global__ void combine_kernel(const int32_t* __restrict__ route_of, const float* __restrict__ w,
                               const uint16_t* __restrict__ y, int topk, int H, Output* __restrict__ out) {
  const int t = blockIdx.y;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= H / 8) return;
  constexpr int kMaxK = 16;
  uint4 yv[kMaxK];
#pragma unroll
  for (int k = 0; k < kMaxK; ++k) {
    if (k >= topk) break;
    const int route = route_of[size_t(t) * topk + k];
    if constexpr (sizeof(Output) == sizeof(float)) {
      if (route < 0) continue;
    }
    yv[k] = *reinterpret_cast<const uint4*>(y + size_t(route) * H + size_t(c) * 8);
  }
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int k = 0; k < kMaxK; ++k) {
    if (k >= topk) break;
    const size_t index = size_t(t) * topk + k;
    if constexpr (sizeof(Output) == sizeof(float)) {
      if (route_of[index] < 0) continue;
    }
    const float wk = w[index];
    const uint32_t yw[4] = {yv[k].x, yv[k].y, yv[k].z, yv[k].w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float value = canon::bf16_to_f32(uint16_t(yw[i / 2] >> (16 * (i % 2))));
      if constexpr (sizeof(Output) == sizeof(float)) acc[i] = fmaf(value, wk, acc[i]);
      else acc[i] = __fadd_rn(acc[i], __fmul_rn(wk, value));
    }
  }
  if constexpr (sizeof(Output) == sizeof(float)) {
    auto* dst = reinterpret_cast<float4*>(out + size_t(t) * H + size_t(c) * 8);
    dst[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    dst[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
  } else {
  uint32_t o[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    o[i] = uint32_t(canon::bf16_rn(acc[2 * i])) | (uint32_t(canon::bf16_rn(acc[2 * i + 1])) << 16);
    *reinterpret_cast<uint4*>(out + size_t(t) * H + size_t(c) * 8) = make_uint4(o[0], o[1], o[2], o[3]);
  }
}

__global__ void combine_accum_f32_kernel(const int32_t* __restrict__ route_of, const float* __restrict__ w,
                                         const uint16_t* __restrict__ y_batch, int route_begin, int route_end,
                                         int topk, int H, float* __restrict__ acc, int first_batch) {
  const int t = blockIdx.y;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= H / 8) return;
  float s[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  if (!first_batch) {
    const float4* src = reinterpret_cast<const float4*>(acc + size_t(t) * H + size_t(c) * 8);
    const float4 v0 = src[0], v1 = src[1];
    s[0] = v0.x, s[1] = v0.y, s[2] = v0.z, s[3] = v0.w;
    s[4] = v1.x, s[5] = v1.y, s[6] = v1.z, s[7] = v1.w;
  }
  for (int k = 0; k < topk; ++k) {
    const size_t index = size_t(t) * topk + k;
    const int route = route_of[index];
    if (route < route_begin || route >= route_end) continue;
    const float wk = w[index];
    const uint4 yv = *reinterpret_cast<const uint4*>(y_batch + size_t(route - route_begin) * H + size_t(c) * 8);
    const uint32_t yw[4] = {yv.x, yv.y, yv.z, yv.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float value = canon::bf16_to_f32(uint16_t(yw[i / 2] >> (16 * (i % 2))));
      s[i] = __fadd_rn(s[i], __fmul_rn(wk, value));
    }
  }
  auto* dst = reinterpret_cast<float4*>(acc + size_t(t) * H + size_t(c) * 8);
  dst[0] = make_float4(s[0], s[1], s[2], s[3]);
  dst[1] = make_float4(s[4], s[5], s[6], s[7]);
}

__global__ void combine_accum_bf16_final_kernel(const int32_t* __restrict__ route_of, const float* __restrict__ w,
                                                const uint16_t* __restrict__ y_batch, int route_begin, int route_end,
                                                int topk, int H, const float* __restrict__ acc, int first_batch,
                                                uint16_t* __restrict__ out_bf16) {
  const int t = blockIdx.y;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= H / 8) return;
  float s[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  if (!first_batch) {
    const float4* src = reinterpret_cast<const float4*>(acc + size_t(t) * H + size_t(c) * 8);
    const float4 v0 = src[0], v1 = src[1];
    s[0] = v0.x, s[1] = v0.y, s[2] = v0.z, s[3] = v0.w;
    s[4] = v1.x, s[5] = v1.y, s[6] = v1.z, s[7] = v1.w;
  }
  for (int k = 0; k < topk; ++k) {
    const size_t index = size_t(t) * topk + k;
    const int route = route_of[index];
    if (route < route_begin || route >= route_end) continue;
    const float wk = w[index];
    const uint4 yv = *reinterpret_cast<const uint4*>(y_batch + size_t(route - route_begin) * H + size_t(c) * 8);
    const uint32_t yw[4] = {yv.x, yv.y, yv.z, yv.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float value = canon::bf16_to_f32(uint16_t(yw[i / 2] >> (16 * (i % 2))));
      s[i] = __fadd_rn(s[i], __fmul_rn(wk, value));
    }
  }
  uint32_t o[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    o[i] = uint32_t(canon::bf16_rn(s[2 * i])) | (uint32_t(canon::bf16_rn(s[2 * i + 1])) << 16);
  *reinterpret_cast<uint4*>(out_bf16 + size_t(t) * H + size_t(c) * 8) = make_uint4(o[0], o[1], o[2], o[3]);
}

__global__ void combine_add_bf16_kernel(const int32_t* __restrict__ route_of, const float* __restrict__ w,
                                        const uint16_t* __restrict__ y0, const uint16_t* __restrict__ y1_bf16,
                                        int gpu0_routes, int topk, int H, uint16_t* __restrict__ out) {
  const int t = blockIdx.y;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= H / 8) return;
  const uint4 a = *reinterpret_cast<const uint4*>(y1_bf16 + size_t(t) * H + size_t(c) * 8);
  const uint32_t aw[4] = {a.x, a.y, a.z, a.w};
  float s[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) s[i] = canon::bf16_to_f32(uint16_t(aw[i / 2] >> (16 * (i % 2))));
  for (int k = 0; k < topk; ++k) {
    const size_t index = size_t(t) * topk + k;
    const int route = route_of[index];
    if (route < 0 || route >= gpu0_routes) continue;
    const float wk = w[index];
    const uint4 yv = *reinterpret_cast<const uint4*>(y0 + size_t(route) * H + size_t(c) * 8);
    const uint32_t yw[4] = {yv.x, yv.y, yv.z, yv.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float value = canon::bf16_to_f32(uint16_t(yw[i / 2] >> (16 * (i % 2))));
      s[i] = __fadd_rn(s[i], __fmul_rn(wk, value));
    }
  }
  uint32_t o[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    o[i] = uint32_t(canon::bf16_rn(s[2 * i])) | (uint32_t(canon::bf16_rn(s[2 * i + 1])) << 16);
  *reinterpret_cast<uint4*>(out + size_t(t) * H + size_t(c) * 8) = make_uint4(o[0], o[1], o[2], o[3]);
}

__global__ void combine_add_f32_kernel(const int32_t* __restrict__ route_of, const float* __restrict__ w,
                                       const uint16_t* __restrict__ y0, const float* __restrict__ y1_acc,
                                       int gpu0_routes, int topk, int H, uint16_t* __restrict__ out) {
  const int t = blockIdx.y;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= H / 8) return;
  const float4* y1p = reinterpret_cast<const float4*>(y1_acc + size_t(t) * H + size_t(c) * 8);
  const float4 a0 = y1p[0], a1 = y1p[1];
  float s[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
  for (int k = 0; k < topk; ++k) {
    const size_t index = size_t(t) * topk + k;
    const int route = route_of[index];
    if (route < 0 || route >= gpu0_routes) continue;
    const float wk = w[index];
    const uint4 yv = *reinterpret_cast<const uint4*>(y0 + size_t(route) * H + size_t(c) * 8);
    const uint32_t yw[4] = {yv.x, yv.y, yv.z, yv.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float value = canon::bf16_to_f32(uint16_t(yw[i / 2] >> (16 * (i % 2))));
      s[i] = __fadd_rn(s[i], __fmul_rn(wk, value));
    }
  }
  uint32_t o[4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    o[i] = uint32_t(canon::bf16_rn(s[2 * i])) | (uint32_t(canon::bf16_rn(s[2 * i + 1])) << 16);
  *reinterpret_cast<uint4*>(out + size_t(t) * H + size_t(c) * 8) = make_uint4(o[0], o[1], o[2], o[3]);
}

}  // namespace
}  // namespace blaze::wide

using namespace blaze::wide;

extern "C" cudaError_t blz_wide_plan_resident(const int32_t* ids, int routes, int topk, int experts,
    const int32_t* slots, const uint8_t* pool, size_t stride, int32_t* counts, blz_wide_item* items,
    int2* tiles, int tiles_cap, int32_t* route_token, int32_t* route_of, cudaStream_t stream) {
  if (routes <= 0 || topk <= 0 || experts <= 0 || tiles_cap < routes / BLZ_WIDE_TILE_COLS + experts)
    return cudaErrorInvalidValue;
  auto status = cudaMemsetAsync(counts, 0, size_t(experts) * sizeof(*counts), stream);
  if (status != cudaSuccess) return status;
  status = cudaMemsetAsync(tiles, -1, size_t(tiles_cap) * sizeof(*tiles), stream);
  if (status != cudaSuccess) return status;
  constexpr int threads = 256;
  const int grid = (routes + threads - 1) / threads;
  count_routes<<<grid, threads, 0, stream>>>(ids, routes, experts, counts);
  resident_layout<<<1, 1, 0, stream>>>(counts, slots, experts, pool, stride, items, tiles);
  assign_routes<<<grid, threads, 0, stream>>>(ids, routes, topk, counts, items, route_token, route_of);
  return cudaGetLastError();
}

extern "C" cudaError_t blz_wide_encode(const uint16_t* x, int tokens, int hidden, uint8_t* planes, int32_t* emax,
                                       cudaStream_t stream) {
  if (tokens <= 0) return cudaSuccess;
  if (hidden % 16 != 0) return cudaErrorInvalidValue;
  encode_kernel<<<tokens, 256, 0, stream>>>(x, hidden, planes, emax);
  return cudaGetLastError();
}

extern "C" cudaError_t blz_wide_to_a8(uint8_t* planes, int rows, int k_dim, cudaStream_t stream) {
  if (rows <= 0) return cudaSuccess;
  if (k_dim % 16 != 0 || k_dim / 16 > 1024) return cudaErrorInvalidValue;
  to_a8_kernel<<<rows, (k_dim / 16 + 31) / 32 * 32, 0, stream>>>(planes, k_dim);
  return cudaGetLastError();
}

extern "C" cudaError_t blz_wide_gate_up(const blz_wide_batch* bt, cudaStream_t stream) {
  return blz_wide_gate_up_v2(0, bt, stream);
}

extern "C" cudaError_t blz_wide_gate_up_v2(float cap, const blz_wide_batch* base, cudaStream_t stream) {
  const WideBatch desc{*base, cap};
  const auto* bt = &desc;
  if (bt->n_tiles <= 0) return cudaSuccess;
  const auto geo = blaze::expert::Geometry::from_cap(bt->hidden, bt->inter, cap);
  if (!geo.valid()) return cudaErrorInvalidValue;
  const dim3 grid((geo.gu_groups() + kWarps - 1) / kWarps, bt->n_tiles);
  if (bt->native_fp4) {
    if (!blz_nvfp4_gemm_w4a4_supported()) return cudaErrorNotSupported;
    if (bt->hidden % 64 != 0) return cudaErrorInvalidValue;
    if (bt->gate_cap > 0) native_fp4_project<false, true><<<grid, 256, 0, stream>>>(*bt);
    else native_fp4_project<false, false><<<grid, 256, 0, stream>>>(*bt);
  } else if (bt->gate_cap <= 0) gate_up_kernel<false, -1><<<grid, 32 * kWarps, 0, stream>>>(*bt);
  else if (bt->a8) gate_up_kernel<true, 1><<<grid, 32 * kWarps, 0, stream>>>(*bt);
  else gate_up_kernel<true, 0><<<grid, 32 * kWarps, 0, stream>>>(*bt);
  return cudaGetLastError();
}

extern "C" cudaError_t blz_wide_h_encode(const blz_wide_batch* bt, cudaStream_t stream) {
  if (bt->n_routes <= 0) return cudaSuccess;
  if (bt->native_fp4)
    return blz_nvfp4_quant_rows(bt->h, bt->inter, bt->n_routes, bt->inter, bt->h_planes,
                                bt->h_planes + size_t(bt->n_routes) * (bt->inter / 2),
                                reinterpret_cast<float*>(bt->h_emax), stream);
  h_encode_kernel<<<bt->n_routes, 128, 0, stream>>>(*bt);
  return cudaGetLastError();
}

extern "C" cudaError_t blz_wide_down(const blz_wide_batch* bt, cudaStream_t stream) {
  return blz_wide_down_v2(0, bt, stream);
}

extern "C" cudaError_t blz_wide_down_v2(float cap, const blz_wide_batch* base, cudaStream_t stream) {
  const WideBatch desc{*base, cap};
  const auto* bt = &desc;
  if (bt->n_tiles <= 0) return cudaSuccess;
  const auto geo = blaze::expert::Geometry::from_cap(bt->hidden, bt->inter, cap);
  if (!geo.valid()) return cudaErrorInvalidValue;
  const dim3 grid((geo.d_groups() + kWarps - 1) / kWarps, bt->n_tiles);
  if (bt->native_fp4) {
    if (!blz_nvfp4_gemm_w4a4_supported()) return cudaErrorNotSupported;
    if (bt->inter % 64 != 0) return cudaErrorInvalidValue;
    native_fp4_project<true, false><<<grid, 256, 0, stream>>>(*bt);
  } else if (bt->gate_cap <= 0) down_kernel<-1><<<grid, 32 * kWarps, 0, stream>>>(*bt);
  else if (bt->a8) down_kernel<1><<<grid, 32 * kWarps, 0, stream>>>(*bt);
  else down_kernel<0><<<grid, 32 * kWarps, 0, stream>>>(*bt);
  return cudaGetLastError();
}

template <typename Output>
static cudaError_t launch_combine(const int32_t* route_of, const float* w, const uint16_t* y, int tokens,
                                  int topk, int hidden, Output* out, cudaStream_t stream) {
  if (tokens <= 0) return cudaSuccess;
  if (hidden % 8 != 0 || topk > 16) return cudaErrorInvalidValue;
  constexpr int kBlock = 64;
  const dim3 grid((hidden / 8 + kBlock - 1) / kBlock, tokens);
  combine_kernel<<<grid, kBlock, 0, stream>>>(route_of, w, y, topk, hidden, out);
  return cudaGetLastError();
}

extern "C" cudaError_t blz_wide_combine(const int32_t* route_of, const float* w, const uint16_t* y, int tokens,
                                        int topk, int hidden, uint16_t* out, cudaStream_t stream) {
  return launch_combine(route_of, w, y, tokens, topk, hidden, out, stream);
}

extern "C" cudaError_t blz_wide_combine_f32(const int32_t* route_of, const float* w, const uint16_t* y, int tokens,
                                            int topk, int hidden, float* out, cudaStream_t stream) {
  return launch_combine(route_of, w, y, tokens, topk, hidden, out, stream);
}

extern "C" cudaError_t blz_wide_combine_accum_f32(const int32_t* route_of, const float* w, const uint16_t* y_batch,
                                                  int route_begin, int route_end, int tokens, int topk, int hidden,
                                                  float* acc, int first_batch, cudaStream_t stream) {
  if (tokens <= 0) return cudaSuccess;
  if (hidden % 8 != 0) return cudaErrorInvalidValue;
  constexpr int kBlock = 64;
  const dim3 grid{(unsigned)(hidden / 8 + kBlock - 1) / kBlock, (unsigned)tokens};
  blaze::wide::combine_accum_f32_kernel<<<grid, kBlock, 0, stream>>>(route_of, w, y_batch, route_begin, route_end,
                                                                     topk, hidden, acc, first_batch);
  return cudaGetLastError();
}

extern "C" cudaError_t blz_wide_combine_accum_bf16_final(const int32_t* route_of, const float* w,
                                                         const uint16_t* y_batch, int route_begin, int route_end,
                                                         int tokens, int topk, int hidden, const float* acc,
                                                         int first_batch, uint16_t* out_bf16, cudaStream_t stream) {
  if (tokens <= 0) return cudaSuccess;
  if (hidden % 8 != 0) return cudaErrorInvalidValue;
  constexpr int kBlock = 64;
  const dim3 grid{(unsigned)(hidden / 8 + kBlock - 1) / kBlock, (unsigned)tokens};
  blaze::wide::combine_accum_bf16_final_kernel<<<grid, kBlock, 0, stream>>>(
      route_of, w, y_batch, route_begin, route_end, topk, hidden, acc, first_batch, out_bf16);
  return cudaGetLastError();
}

extern "C" cudaError_t blz_wide_combine_add_f32(const int32_t* route_of, const float* w, const uint16_t* y0,
                                                const float* y1_acc, int gpu0_routes, int tokens, int topk, int hidden,
                                                uint16_t* out, cudaStream_t stream) {
  if (tokens <= 0) return cudaSuccess;
  if (hidden % 8 != 0) return cudaErrorInvalidValue;
  constexpr int kBlock = 64;
  const dim3 grid{(unsigned)(hidden / 8 + kBlock - 1) / kBlock, (unsigned)tokens};
  blaze::wide::combine_add_f32_kernel<<<grid, kBlock, 0, stream>>>(route_of, w, y0, y1_acc, gpu0_routes, topk, hidden,
                                                                   out);
  return cudaGetLastError();
}

extern "C" cudaError_t blz_wide_combine_add_bf16(const int32_t* route_of, const float* w, const uint16_t* y0,
                                                 const uint16_t* y1_bf16, int gpu0_routes, int tokens, int topk,
                                                 int hidden, uint16_t* out, cudaStream_t stream) {
  if (tokens <= 0) return cudaSuccess;
  if (hidden % 8 != 0) return cudaErrorInvalidValue;
  constexpr int kBlock = 64;
  const dim3 grid{(unsigned)(hidden / 8 + kBlock - 1) / kBlock, (unsigned)tokens};
  blaze::wide::combine_add_bf16_kernel<<<grid, kBlock, 0, stream>>>(route_of, w, y0, y1_bf16, gpu0_routes, topk,
                                                                    hidden, out);
  return cudaGetLastError();
}
