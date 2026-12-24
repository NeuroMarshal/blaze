// GPU narrow route of the hybrid MoE (see blaze/moe.h): planning, exact W4A16 gate/up and down, fixed-order combine.
//
// rg16 unit (16 rows x 16 k, 128 code bytes + 16 scales): the 32-bit code word at byte 4L holds k = 16b + 4q .. +3
// (q = L / 8) of row i = L % 8 (low nibbles) and of row i + 8 (high nibbles). The rows kernel computes each unit's
// exact dot products on int8 tensor cores and accumulates P * S^ in int64 (exact, so partial sums of K ranges can be
// added in any order).

#include <cuda_runtime.h>

#include <atomic>

#include "blaze/canon.h"
#include "blaze/expert.h"
#include "blaze/mailbox.h"
#include "blaze/moe.h"

namespace blaze::moe {
namespace {

struct NarrowLayer : blz_moe_layer { float relu2_cap; };

constexpr int kMaxItems = BLZ_MOE_MAX_TOKENS * BLZ_MOE_MAX_TOPK;
constexpr int kMaxCols = BLZ_MOE_MAX_TOKENS;
constexpr int kWarpsPerBlock = 4;

struct Sizes {
  int hidden, inter;
  size_t plan, x_planes, x_emax, gu_sums, h, h_emax, y, h_planes, defer, defer_acc;
  __host__ __device__ Sizes(int H, int I) : hidden(H), inter(I) {
    plan = sizeof(blz_moe_plan);
    x_planes = size_t(kMaxCols) * 3 * H;
    x_emax = kMaxCols * sizeof(int32_t);
    gu_sums = size_t(kMaxItems) * 2 * I * sizeof(int64_t);
    h = size_t(kMaxItems) * I * sizeof(uint16_t);
    h_emax = size_t(kMaxItems) * sizeof(int32_t);
    y = size_t(kMaxItems) * H * sizeof(uint16_t);
    h_planes = size_t(kMaxItems) * 3 * I;
    defer = sizeof(blz_moe_defer);
    defer_acc = size_t(kMaxCols) * H * sizeof(float);
  }
};

__host__ __device__ inline size_t align256(size_t n) { return (n + 255) & ~size_t(255); }
__device__ __forceinline__ int dp4a_su(int a, unsigned b, int c) {
  int d;
  asm("dp4a.s32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}

__device__ __forceinline__ int dp4a_ss(int a, int b, int c) { return __dp4a(a, b, c); }

// Four 4-bit codes (one per byte, 0..15) -> four signed bytes c2(code).
__device__ __forceinline__ uint32_t c2x4(uint32_t codes) {
  const uint32_t idx = codes & 0x07070707u;
  const uint32_t t = idx | (idx >> 4);
  const uint32_t sel = (t & 0xFFu) | ((t >> 8) & 0xFF00u);
  const uint32_t mag = __byte_perm(0x03020100u, 0x0C080604u, sel);  // {0,1,2,3,4,6,8,12}
  const uint32_t neg = ((codes >> 3) & 0x01010101u) * 0xFFu;
  return (mag & ~neg) | (__vneg4(mag) & neg);
}

// P = sum of 4 products c2 * X with X given as byte limbs (lo, mid unsigned; hi signed): exact in wrapping int32.
__device__ __forceinline__ int32_t limb_dot(uint32_t c, uint32_t lo, uint32_t mid, uint32_t hi) {
  const int pl = dp4a_su(int(c), lo, 0);
  const int pm = dp4a_su(int(c), mid, 0);
  const int ph = dp4a_ss(int(c), int(hi), 0);
  return int32_t(uint32_t(pl) + (uint32_t(pm) << 8) + (uint32_t(ph) << 16));
}

__device__ __forceinline__ int64_t shfl_xor_i64(int64_t v, int m) {
  const int lo = __shfl_xor_sync(0xffffffffu, int(v & 0xffffffff), m);
  const int hi = __shfl_xor_sync(0xffffffffu, int(v >> 32), m);
  return (int64_t(hi) << 32) | uint32_t(lo);
}

__device__ __forceinline__ uint32_t ld_nc_u32(const uint8_t* p) {
  return __ldg(reinterpret_cast<const unsigned int*>(p));
}

__device__ __forceinline__ uint32_t ld_cs_u32(const uint8_t* p) {
  uint32_t v;
  asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
}

__device__ __forceinline__ uint8_t ld_cs_u8(const uint8_t* p) {
  uint32_t v;
  asm volatile("ld.global.cs.u8 %0, [%1];" : "=r"(v) : "l"(p));
  return uint8_t(v);
}

// plan

// A16 limb planes of token column t: [3][H] bytes (lo, mid, hi) and its exponent (-1: non-finite column).
// A thread handles chunks of 8 values (16-byte load, 8-byte limb stores); with a mailbox it also writes the planes,
// the per-16 hi sums (chunk pairs, one shuffle) and the exponent there for the CPU engine.
__device__ void encode_token(const blz_moe_layer& layer, const uint16_t* __restrict__ x, int t,
                             const blz_moe_workspace& ws, int* s_emax, bool export_planes) {
  const int H = layer.hidden, tid = threadIdx.x, chunks = H / 8;
  const uint4* xv = reinterpret_cast<const uint4*>(x + size_t(t) * H);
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
  if (tid == 0) s_emax[0] = 0;
  __syncthreads();
  if ((tid & 31) == 0) atomicMax(&s_emax[0], nonfinite ? 0x7fffffff : e);
  __syncthreads();
  const int emax = s_emax[0];
  uint8_t* planes = ws.x_planes + size_t(t) * 3 * H;
  blz_mail_layout ml{};
  if (export_planes) ml = blz_mail_layout_for(H);
  uint8_t* mp = export_planes ? ws.mail + ml.planes + size_t(t) * 3 * H : nullptr;
  int32_t* hsum_out = export_planes ? reinterpret_cast<int32_t*>(ws.mail + ml.hi_sum) + size_t(t) * (H / 16) : nullptr;
  for (int c = tid; c < chunks; c += blockDim.x) {
    const uint4 v = xv[c];
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    uint32_t lo[2] = {0, 0}, mid[2] = {0, 0}, hi[2] = {0, 0};
    int32_t hsum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint16_t b = uint16_t(w[i / 2] >> (16 * (i % 2)));
      const int32_t q = emax == 0x7fffffff ? 0 : canon::a16_encode(b, emax);
      const int sh = 8 * (i % 4);
      lo[i / 4] |= uint32_t(q & 0xFF) << sh;
      mid[i / 4] |= uint32_t((q >> 8) & 0xFF) << sh;
      hi[i / 4] |= uint32_t((q >> 16) & 0xFF) << sh;
      hsum += int8_t((q >> 16) & 0xFF);
    }
    const size_t o = size_t(c) * 8;
    *reinterpret_cast<uint2*>(planes + o) = make_uint2(lo[0], lo[1]);
    *reinterpret_cast<uint2*>(planes + H + o) = make_uint2(mid[0], mid[1]);
    *reinterpret_cast<uint2*>(planes + 2 * H + o) = make_uint2(hi[0], hi[1]);
    if (mp != nullptr) {
      *reinterpret_cast<uint2*>(mp + o) = make_uint2(lo[0], lo[1]);
      *reinterpret_cast<uint2*>(mp + H + o) = make_uint2(mid[0], mid[1]);
      *reinterpret_cast<uint2*>(mp + 2 * H + o) = make_uint2(hi[0], hi[1]);
      // Chunks c and c ^ 1 (adjacent lanes) form one 16-value group.
      hsum += __shfl_xor_sync(__activemask(), hsum, 1);
      if ((c & 1) == 0) hsum_out[c / 2] = hsum;
    }
  }
  const int out_emax = emax == 0x7fffffff ? -1 : emax;
  if (tid == 0) {
    ws.x_emax[t] = out_emax;
    if (export_planes) reinterpret_cast<blz_mail_header*>(ws.mail)->x_emax[t] = out_emax;
  }
}

__device__ __forceinline__ void st_release_sys_u64(uint64_t* p, uint64_t v) {
  asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ void st_release_sys_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

// Single-thread in-stream table applier: drains any pending host swap updates strictly before plan_kernel so
// block 0 (plan) and blocks 1..T (token encode) always see an identical, atomic snapshot of slot0 and slot1.
__global__ void apply_slot_updates_kernel(blz_slot_queue* q, int32_t* slot0, int32_t* slot1) {
  const uint32_t head = ld_acquire_sys_u32(&q->head);
  uint32_t tail = q->tail;
  if (tail == head) return;
  const uint32_t mask = q->cap - 1u;
  while (tail != head) {
    const blz_slot_update u = q->entries[tail & mask];
    if (u.table == 0u) slot0[u.index] = u.value;
    else if (slot1 != nullptr) slot1[u.index] = u.value;
    ++tail;
  }
  q->tail = tail;
  __threadfence_system();
  st_release_sys_u32(&q->applied, tail);
}

// Last block of the plan kernel: publish the request to the CPU engine (all blocks' mailbox writes are fenced).
__device__ void plan_block_done(const blz_moe_workspace& ws, int nblocks) {
  if (ws.mail == nullptr) return;
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x != 0) return;
  if (atomicAdd(ws.blocks_done, 1u) != unsigned(nblocks - 1)) return;
  *ws.blocks_done = 0;
  __threadfence();
  const blz_moe_plan* plan = ws.plan;
  auto* hdr = reinterpret_cast<blz_mail_header*>(ws.mail);
  const uint64_t req = (uint64_t(*(volatile uint32_t*)&plan->seq) << 32) |
                       (uint64_t(*(volatile int32_t*)&plan->n_gpu1 & 0xFFFF) << 16) |
                       uint64_t(*(volatile int32_t*)&plan->n_cpu & 0xFFFF);
  st_release_sys_u64(&hdr->req, req);
}

__global__ void plan_kernel(blz_moe_layer layer, int layer_id, const uint16_t* __restrict__ x, int tokens,
                            const int32_t* __restrict__ topk_ids, blz_moe_workspace ws) {
  __shared__ int s_expert[kMaxItems];
  __shared__ int s_leader[kMaxItems];
  __shared__ int s_item[kMaxItems];
  __shared__ int s_tier[kMaxItems];
  __shared__ int s_slot[kMaxItems];
  __shared__ int s_col[kMaxItems];
  __shared__ int s_ncols[kMaxItems];
  __shared__ int s_imm[kMaxItems];
  __shared__ int s_ssd[kMaxItems];
  __shared__ int s_emax[kMaxCols];
  blz_moe_plan* plan = ws.plan;
  const int K = layer.topk;
  const int routes = tokens * K;
  const int tid = threadIdx.x;
  // Blocks 1..T encode token columns (block t+1 -> token t) while block 0 builds the routing plan.
  if (blockIdx.x > 0) {
    const int token = blockIdx.x - 1;
    __shared__ bool export_planes;
    if (ws.mail != nullptr && tid < 32) {
      bool remote = false;
      for (int k = tid; k < K; k += 32) {
        const int expert = topk_ids[token * K + k];
        remote |= unsigned(expert) < unsigned(layer.num_experts) && layer.slot_of[expert] < 0;
      }
      const bool any_remote = __any_sync(0xffffffffu, remote);
      if (tid == 0) export_planes = any_remote;
    }
    if (ws.mail != nullptr) __syncthreads();
    encode_token(layer, x, token, ws, s_emax, ws.mail != nullptr && export_planes);
    plan_block_done(ws, gridDim.x);
    return;
  }

  // Residency of every route's expert, loaded in parallel (the tables are usually out of L2 by now).
  for (int r = tid; r < routes; r += blockDim.x) {
    const int e = topk_ids[r];
    const bool valid = e >= 0 && e < layer.num_experts;
    const int slot = valid ? layer.slot_of[e] : -1;
    const int slot1 = (valid && slot < 0 && layer.slot1_of != nullptr) ? layer.slot1_of[e] : -1;
    const int tier = slot >= 0 ? 0 : (slot1 >= 0 ? 2 : 1);  // 0 this GPU, 1 CPU, 2 GPU1
    s_expert[r] = e;
    s_tier[r] = tier;
    s_imm[r] = 0;
    s_ssd[r] = slot == -2 && slot1 < 0;
    s_slot[r] = tier == 0 ? slot : (tier == 2 ? slot1 : -1);
  }
  __syncthreads();
  // Leader = first route of the same expert; column = number of earlier routes of the same expert.
  for (int r = tid; r < routes; r += blockDim.x) {
    int leader = r, col = 0, later = 0;
    for (int p = r - 1; p >= 0; --p) {
      if (s_expert[p] == s_expert[r]) {
        leader = p;
        ++col;
      }
    }
    for (int p = r + 1; p < routes; ++p) later += s_expert[p] == s_expert[r];
    s_leader[r] = leader;
    s_col[r] = col;
    s_ncols[r] = 1 + later;  // meaningful for leaders only
  }
  __syncthreads();
  // Immediate CPU items: deferral off, or some route of the expert ranks < defer_min_rank by weight in its token
  // (SSD tier: defer_ssd_rank).
  for (int r = tid; r < routes; r += blockDim.x) {
    if (s_tier[r] != 1) continue;
    bool imm = !layer.defer;
    if (!imm) {
      const int t = r / K, k = r % K;
      const float* w = layer.route_w + t * K;
      int rank = 0;
      for (int j = 0; j < K; ++j) rank += w[j] > w[k] || (w[j] == w[k] && j < k);
      imm = rank < (s_ssd[r] ? layer.defer_ssd_rank : layer.defer_min_rank);
    }
    if (imm) atomicOr(&s_imm[s_leader[r]], 1);
  }
  __syncthreads();
  // Utility heat: count 1 per unique expert call (leader only) symmetrically across all tiers so multi-column
  // batched verify calls (1 DRAM read) never over-weight experts over single-token critical-path stalls.
  if (layer.heat != nullptr) {
    for (int r = tid; r < routes; r += blockDim.x) {
      if (s_leader[r] != r) continue;
      const int e = s_expert[r];
      if (unsigned(e) >= unsigned(layer.num_experts)) continue;
      unsigned add = 1u;
      if (layer.imm_heat > 0 && s_imm[r] != 0) add += unsigned(layer.imm_heat);
      atomicAdd(&layer.heat[e], add);
    }
  }
  if (tid == 0) {
    // Deterministic item numbering in route order (routes <= 128: a short serial pass over shared memory).
    // Immediate CPU items are numbered before the deferred ones.
    int n[3] = {0, 0, 0}, r_off[3] = {0, 0, 0}, n_imm = 0;
    for (int pass = 0; pass < 2; ++pass) {
      for (int r = 0; r < routes; ++r) {
        if (s_leader[r] != r) continue;
        const int tier = s_tier[r];
        if ((pass == 0) != (tier != 1 || s_imm[r] != 0)) continue;
        blz_moe_item* it = tier == 0 ? &plan->gpu[n[0]] : (tier == 1 ? &plan->cpu[n[1]] : &plan->gpu1[n[2]]);
        s_item[r] = n[tier]++;
        it->expert = s_expert[r];
        it->slot = s_slot[r];
        it->ncols = s_ncols[r];
        it->route0 = r_off[tier];
        r_off[tier] += s_ncols[r];
      }
      if (pass == 0) n_imm = n[1];
    }
    plan->n_gpu = n[0];
    plan->n_cpu = n[1];
    plan->n_gpu1 = n[2];
    plan->n_imm = n_imm;
    plan->tokens = tokens;
    if (ws.mail != nullptr) plan->seq = atomicAdd(ws.seq, 1u) + 1u;
  }
  __syncthreads();
  for (int r = tid; r < routes; r += blockDim.x) {
    const int lead = s_leader[r];
    const int tier = s_tier[lead], item = s_item[lead];
    const int t = r / K, k = r % K;
    const int col = s_col[r];
    blz_moe_item* it = tier == 0 ? &plan->gpu[item] : (tier == 1 ? &plan->cpu[item] : &plan->gpu1[item]);
    it->cols[col] = t;
    plan->col[t][k] = int16_t(col);
    plan->src[t][k] = int16_t(tier);
    plan->item[t][k] = int16_t(item);
    plan->route[t][k] = int16_t(it->route0 + col);
  }
  if (ws.mail != nullptr) {
    __syncthreads();
    auto* hdr = reinterpret_cast<blz_mail_header*>(ws.mail);
    const int n_cpu = plan->n_cpu, n_gpu1 = plan->n_gpu1;
    if (tid == 0) {
      hdr->tokens = tokens;
      hdr->n_cpu = n_cpu;
      hdr->n_gpu1 = n_gpu1;
      hdr->n_imm = plan->n_imm;
      hdr->layer = layer_id;
    }
    // Item records are small: copy them word by word.
    const int words = n_cpu * int(sizeof(blz_moe_item) / 4);
    const auto* src = reinterpret_cast<const int32_t*>(plan->cpu);
    auto* dst = reinterpret_cast<int32_t*>(hdr->items);
    for (int i = tid; i < words; i += blockDim.x) dst[i] = src[i];
    const int words1 = n_gpu1 * int(sizeof(blz_moe_item) / 4);
    const auto* src1 = reinterpret_cast<const int32_t*>(plan->gpu1);
    auto* dst1 = reinterpret_cast<int32_t*>(hdr->items1);
    for (int i = tid; i < words1; i += blockDim.x) dst1[i] = src1[i];
  }
  plan_block_done(ws, gridDim.x);
}

__global__ void plan_resident_decode(blz_moe_layer layer, const uint16_t* x,
                                     const int32_t* ids, blz_moe_workspace ws) {
  __shared__ int emax[kMaxCols];
  const int route = threadIdx.x;
  auto* plan = ws.plan;
  if (route == 0) {
    plan->tokens = 1;
    plan->n_gpu = layer.topk;
    plan->n_cpu = 0;
    plan->n_gpu1 = 0;
    plan->n_imm = 0;
  }
  if (route < layer.topk) {
    const int expert = ids[route];
    if (unsigned(expert) >= unsigned(layer.num_experts) || layer.slot_of[expert] < 0) {
      __trap();
    } else {
      auto& item = plan->gpu[route];
      item.expert = expert;
      item.slot = layer.slot_of[expert];
      item.ncols = 1;
      item.cols[0] = 0;
      item.route0 = route;
      plan->src[0][route] = 0;
      plan->item[0][route] = int16_t(route);
      plan->col[0][route] = 0;
      plan->route[0][route] = int16_t(route);
    }
  }
  encode_token(layer, x, 0, ws, emax, false);
}

template <bool Capped>
__global__ void __launch_bounds__(128) finalize_kernel(NarrowLayer layer, blz_moe_workspace ws) {
  const blz_moe_plan* plan = ws.plan;
  const int item_idx = blockIdx.x;
  const int c = blockIdx.y;
  if (item_idx >= plan->n_gpu) return;
  const blz_moe_item& it = plan->gpu[item_idx];
  if (c >= it.ncols) return;
  const float* m = layer.mult + size_t(it.expert) * 3;
  const float mg = m[0], mu = m[1];
  const int I = layer.inter;
  const int tid = threadIdx.x;
  const int xe = ws.x_emax[it.cols[c]];
  const size_t rslot = size_t(it.route0) + c;
  const auto* sums = ws.gu_sums + rslot * (layer.relu2_cap > 0 ? I : 2 * I);
  constexpr int kMaxSharedInter = 4096;
  __shared__ uint16_t s_h[kMaxSharedInter];
  __shared__ int s_warp_emax[4];
  uint16_t* h_buf = I <= kMaxSharedInter ? s_h : ws.h + rslot * I;
  int e = 1;
  bool nonfinite = false;
  for (int p = tid; p < I; p += blockDim.x) {
    uint16_t v = canon::kCanonicalNaN;
    if (xe >= 0 && layer.relu2_cap > 0) {
      v = canon::clamped_relu2_bf16(canon::a16_row_output(sums[p], xe, mg), layer.relu2_cap);
    } else if (xe >= 0) {
      const longlong2 s = reinterpret_cast<const longlong2*>(sums)[p];
      const uint16_t gv = canon::a16_row_output(s.x, xe, mg);
      const uint16_t uv = canon::a16_row_output(s.y, xe, mu);
      if constexpr (Capped) v = canon::capped_swiglu_bf16(gv, uv, layer.gate_cap, layer.up_cap);
      else v = canon::swiglu_bf16(gv, uv);
    }
    h_buf[p] = v;
    nonfinite |= canon::bf16_nonfinite(v);
    e = max(e, canon::a16_exp(v));
  }
  e = __reduce_max_sync(0xffffffffu, e);
  nonfinite = __any_sync(0xffffffffu, nonfinite);
  if ((tid & 31) == 0) s_warp_emax[tid >> 5] = nonfinite ? 0x7fffffff : e;
  __syncthreads();
  const int raw_emax = max(max(s_warp_emax[0], s_warp_emax[1]), max(s_warp_emax[2], s_warp_emax[3]));
  const int emax = raw_emax == 0x7fffffff ? -1 : raw_emax;
  if (tid == 0) ws.h_emax[rslot] = emax;
  uint8_t* planes = ws.h_planes + rslot * 3 * I;
  const int chunks = I >> 3;
  const uint4* h4 = reinterpret_cast<const uint4*>(h_buf);
  for (int ch = tid; ch < chunks; ch += blockDim.x) {
    const uint4 hv = h4[ch];
    const uint32_t w[4] = {hv.x, hv.y, hv.z, hv.w};
    uint32_t lo[2] = {0, 0}, mid[2] = {0, 0}, hi[2] = {0, 0};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint16_t b = uint16_t(w[i / 2] >> (16 * (i % 2)));
      const int32_t q = emax < 0 ? 0 : canon::a16_encode(b, emax);
      const int sh = 8 * (i % 4);
      lo[i / 4] |= uint32_t(q & 0xFF) << sh;
      mid[i / 4] |= uint32_t((q >> 8) & 0xFF) << sh;
      hi[i / 4] |= uint32_t((q >> 16) & 0xFF) << sh;
    }
    const size_t o = size_t(ch) * 8;
    *reinterpret_cast<uint2*>(planes + o) = make_uint2(lo[0], lo[1]);
    *reinterpret_cast<uint2*>(planes + I + o) = make_uint2(mid[0], mid[1]);
    *reinterpret_cast<uint2*>(planes + 2 * I + o) = make_uint2(hi[0], hi[1]);
  }
}

// wait

__device__ __forceinline__ uint2 ld_volatile_v2(const void* p) {
  uint2 v;
  asm volatile("ld.volatile.global.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}

__device__ __forceinline__ uint4 ld_volatile_v4(const void* p) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}


__device__ __forceinline__ uint64_t globaltimer_ns() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

__device__ __forceinline__ void wait_tiers(blz_mail_header* hdr, uint32_t target, const uint32_t* cpu_done_ptr,
                                           bool need_cpu, bool need_gpu1) {
  if (!need_cpu && !need_gpu1) return;
  const int layer = hdr->layer;
  const int lidx = layer >= 0 ? (layer & (BLZ_MAIL_WAIT_LAYERS - 1)) : 0;
  hdr->wait_stats.layer_calls[lidx] += 1u;
  bool cpu_done = !need_cpu || (ld_acquire_sys_u32(cpu_done_ptr) == target);
  bool gpu1_done = !need_gpu1 || (ld_acquire_sys_u32(&hdr->done1) == target);
  if (cpu_done && gpu1_done) {
    hdr->wait_stats.hidden += 1u;
    return;
  }
  const uint64_t t0 = globaltimer_ns();
  uint64_t cpu_ns = 0, gpu1_ns = 0;
  const bool cpu_was_late = !cpu_done;
  const bool gpu1_was_late = !gpu1_done;
  while (!cpu_done || !gpu1_done) {
    if (!cpu_done && ld_acquire_sys_u32(cpu_done_ptr) == target) {
      cpu_done = true;
      cpu_ns = globaltimer_ns() - t0;
    }
    if (!gpu1_done && ld_acquire_sys_u32(&hdr->done1) == target) {
      gpu1_done = true;
      gpu1_ns = globaltimer_ns() - t0;
    }
    if (!cpu_done || !gpu1_done) __nanosleep(32);
  }
  const uint64_t total_ns = cpu_ns > gpu1_ns ? cpu_ns : gpu1_ns;
  hdr->wait_stats.waits += 1u;
  hdr->wait_stats.wait_total_ns += total_ns;
  if (cpu_was_late) {
    hdr->wait_stats.cpu_late += 1u;
    hdr->wait_stats.cpu_wait_ns += cpu_ns;
    hdr->wait_stats.layer_cpu_wait_ns[lidx] += cpu_ns;
  }
  if (gpu1_was_late) {
    hdr->wait_stats.gpu1_late += 1u;
    hdr->wait_stats.gpu1_wait_ns += gpu1_ns;
  }
}

__global__ void wait_kernel(blz_moe_workspace ws) {
  const blz_moe_plan* plan = ws.plan;
  auto* hdr = reinterpret_cast<blz_mail_header*>(ws.mail);
  wait_tiers(hdr, plan->seq, &hdr->done, plan->n_cpu > 0, plan->n_gpu1 > 0);
}

__global__ void wait_defer_kernel(blz_moe_workspace ws) {
  const blz_moe_plan* plan = ws.plan;
  auto* hdr = reinterpret_cast<blz_mail_header*>(ws.mail);
  const uint32_t* cpu_done = plan->n_imm == plan->n_cpu ? &hdr->done : &hdr->done_imm;
  wait_tiers(hdr, plan->seq, cpu_done, plan->n_imm > 0, plan->n_gpu1 > 0);
}

// grid (H / 8 / 64, T): one thread per (token, 8 outputs). Runs before the next plan, so ws.plan still describes the
// pending call and the CPU engine's y is still in the mailbox.
__global__ void defer_collect_kernel(int H, blz_moe_workspace ws, const uint16_t* y_cpu) {
  const uint32_t pending = ws.defer->pending_seq, cur = *reinterpret_cast<volatile uint32_t*>(ws.seq);
  if (pending == 0 || pending != cur) return;
  const auto* hdr = reinterpret_cast<const blz_mail_header*>(ws.mail);
  if (threadIdx.x == 0)
    while (ld_acquire_sys_u32(&hdr->done) != pending) __nanosleep(32);
  __syncthreads();
  const blz_moe_plan* plan = ws.plan;
  const int t = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
  if (blockIdx.x == 0 && t == 0 && threadIdx.x == 0) ws.defer->acc_seq = cur + 1;
  if (c >= H / 8) return;
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (int k = 0; k < BLZ_MOE_MAX_TOPK; ++k) {
    if (plan->src[t][k] != 1 || plan->item[t][k] < plan->n_imm) continue;
    const size_t off = size_t(plan->route[t][k]) * H + size_t(c) * 8;
    const uint4 v = ld_volatile_v4(y_cpu + off);
    const uint32_t yw[4] = {v.x, v.y, v.z, v.w};
    const float w = ws.defer->w[t][k];
#pragma unroll
    for (int i = 0; i < 8; ++i)
      acc[i] = __fadd_rn(acc[i], __fmul_rn(w, canon::bf16_to_f32(uint16_t(yw[i / 2] >> (16 * (i % 2))))));
  }
  float4* dst = reinterpret_cast<float4*>(ws.defer_acc + size_t(t) * H + size_t(c) * 8);
  dst[0] = make_float4(acc[0], acc[1], acc[2], acc[3]);
  dst[1] = make_float4(acc[4], acc[5], acc[6], acc[7]);
}

// GPU1 tier

// Copy the current request's GPU1 items and the token planes from the mailbox into this GPU's plan/workspace.
// When exact_tokens is true, blocks 1..N skip the dependent hdr->tokens PCIe load and stream x_planes in parallel
// with block 0 reading header metadata and items1.
__global__ void gpu1_import_kernel(int hidden, int num_experts, int max_tokens, bool exact_tokens,
                                   blz_moe_workspace ws, const uint8_t* mail) {
  static_assert(offsetof(blz_mail_header, tokens) % 16 == 0, "tokens alignment");
  static_assert(offsetof(blz_mail_header, x_emax) % 8 == 0, "x_emax alignment");
  static_assert(offsetof(blz_mail_header, items1) % 8 == 0, "items1 alignment");
  static_assert(offsetof(blz_moe_plan, gpu) % 8 == 0, "plan->gpu alignment");
  static_assert(sizeof(blz_moe_item) % 8 == 0, "item size alignment");
  const auto* hdr = reinterpret_cast<const blz_mail_header*>(mail);
  blz_moe_plan* plan = ws.plan;
  const int tid = threadIdx.x;
  __shared__ int s_tokens;
  if (blockIdx.x == 0) {
    __shared__ int s_n, s_layer;
    if (tid == 0) {
      const uint4 meta = ld_volatile_v4(&hdr->tokens);
      const int tokens = int(meta.x);
      const int n = int(meta.z);
      const int layer = int(meta.w);
      const uint2 req2 = ld_volatile_v2(&hdr->req);
      s_tokens = tokens;
      s_n = n;
      s_layer = layer;
      plan->n_gpu = n;
      plan->n_cpu = 0;
      plan->n_gpu1 = 0;
      plan->tokens = tokens;
      plan->seq = req2.y;  // high 32 bits of uint64_t req
    }
    if (tid < (BLZ_MOE_MAX_TOKENS / 2)) {
      reinterpret_cast<uint2*>(ws.x_emax)[tid] = ld_volatile_v2(&hdr->x_emax[tid * 2]);
    }
    __syncthreads();
    const int n = s_n;
    const int layer = s_layer;
    const int u2_count = n * int(sizeof(blz_moe_item) / 8);
    const auto* src_items = reinterpret_cast<const uint2*>(hdr->items1);
    auto* dst_items = reinterpret_cast<uint2*>(plan->gpu);
    for (int i = tid; i < u2_count; i += blockDim.x) {
      dst_items[i] = ld_volatile_v2(src_items + i);
    }
    __syncthreads();
    const int expert_off = layer * num_experts;
    for (int i = tid; i < n; i += blockDim.x) {
      plan->gpu[i].expert += expert_off;
    }
  } else if (!exact_tokens) {
    if (tid == 0) s_tokens = *reinterpret_cast<const volatile int32_t*>(&hdr->tokens);
    __syncthreads();
  }
  const int tokens = exact_tokens ? max_tokens : s_tokens;
  const blz_mail_layout ml = blz_mail_layout_for(hidden);
  const auto* src = reinterpret_cast<const uint4*>(mail + ml.planes);
  auto* dst = reinterpret_cast<uint4*>(ws.x_planes);
  const int vecs = tokens * 3 * hidden / 16;
  const int gid = blockIdx.x * blockDim.x + tid;
  const int stride = gridDim.x * blockDim.x;
  for (int i = gid; i < vecs; i += stride) {
    dst[i] = ld_volatile_v4(src + i);
  }
}

// combine

// One thread per (token, 8 consecutive outputs): the K expert outputs are loaded first (16 bytes each, so the
// mailbox reads over PCIe are all in flight together), then summed in the fixed k order.
__global__ void combine_kernel(blz_moe_layer layer, int tokens, const float* __restrict__ topk_w,
                               blz_moe_workspace ws, const uint16_t* y_cpu, const uint16_t* y_gpu1,
                               uint16_t* __restrict__ out) {
  __shared__ int s_route[BLZ_MOE_MAX_TOPK], s_src[BLZ_MOE_MAX_TOPK];
  __shared__ float s_w[BLZ_MOE_MAX_TOPK];
  const blz_moe_plan* plan = ws.plan;
  const int t = blockIdx.y;
  const int H = layer.hidden, K = layer.topk;
  const bool deferred = plan->n_cpu > plan->n_imm && ws.defer != nullptr;
  if (threadIdx.x < K) {
    s_route[threadIdx.x] = plan->route[t][threadIdx.x];
    // Deferred CPU routes are left out here and added by the next call (blz_moe_defer_collect).
    const int src = plan->src[t][threadIdx.x];
    s_src[threadIdx.x] = deferred && src == 1 && plan->item[t][threadIdx.x] >= plan->n_imm ? 4 : src;
    s_w[threadIdx.x] = topk_w[t * K + threadIdx.x];
    if (deferred && blockIdx.x == 0) ws.defer->w[t][threadIdx.x] = s_w[threadIdx.x];
  }
  if (deferred && blockIdx.x == 0 && t == 0 && threadIdx.x == 0) ws.defer->pending_seq = plan->seq;
  __syncthreads();
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= tokens || c >= H / 8) return;
  uint4 yv[BLZ_MOE_MAX_TOPK];
#pragma unroll
  for (int k = 0; k < BLZ_MOE_MAX_TOPK; ++k) {
    if (k >= K) break;
    const size_t off = size_t(s_route[k]) * H + size_t(c) * 8;
    const int src = s_src[k];
    yv[k] = src == 4   ? make_uint4(0, 0, 0, 0)
            : src == 0 ? *reinterpret_cast<const uint4*>(ws.y + off)
                       : ld_volatile_v4((src == 1 ? y_cpu : y_gpu1) + off);
  }
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int k = 0; k < BLZ_MOE_MAX_TOPK; ++k) {
    if (k >= K) break;
    if (s_src[k] == 4) continue;  // deferred route
    const float w = s_w[k];
    const uint32_t yw[4] = {yv[k].x, yv[k].y, yv[k].z, yv[k].w};
#pragma unroll
    for (int i = 0; i < 8; ++i)
      acc[i] = __fadd_rn(acc[i], __fmul_rn(w, canon::bf16_to_f32(uint16_t(yw[i / 2] >> (16 * (i % 2))))));
  }
  if (ws.defer != nullptr && ws.defer->acc_seq == plan->seq) {
    // The previous call's deferred CPU routes.
    const float4* d = reinterpret_cast<const float4*>(ws.defer_acc + size_t(t) * H + size_t(c) * 8);
    const float4 a = d[0], b = d[1];
    const float dv[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = __fadd_rn(acc[i], dv[i]);
  }
  uint32_t o[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) o[i] = uint32_t(canon::bf16_rn(acc[2 * i])) | (uint32_t(canon::bf16_rn(acc[2 * i + 1])) << 16);
  *reinterpret_cast<uint4*>(out + size_t(t) * H + size_t(c) * 8) = make_uint4(o[0], o[1], o[2], o[3]);
}

// Tensor-core rows: block = one 16-row group of one item, its 4 warps split K; three int8 mma.m16n8k16 per unit
// (lo / mid / hi limbs of up to 8 columns) give the exact P, P * s^ is summed in int64 (order-free), the warps'
// partial sums are added in shared memory. Same results as rows_kernel; more warps in flight per row group.
// Fragment mapping as in moe_wide.cu: lane l reads unit word (l % 4) * 8 + l / 4, column l / 4.
constexpr int kKSplit = 4;

__device__ __forceinline__ void mma_s8u8(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t b) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
               : "r"(a0), "r"(a1), "r"(b), "r"(0));
}

__device__ __forceinline__ void mma_s8s8(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t b) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
               : "r"(a0), "r"(a1), "r"(b), "r"(0));
}

template <bool kDown, bool kExtra = false, int kSplit = kKSplit, bool kMultiTile = false, bool kExport = false>
__global__ void __launch_bounds__(32 * kSplit) rows_mma_kernel(NarrowLayer layer, blz_moe_workspace ws,
                                                               uint16_t* __restrict__ y1_mail = nullptr,
                                                               uint8_t* __restrict__ mail_hdr = nullptr) {
  __shared__ int64_t red[kSplit - 1][32][4];
  __shared__ __align__(16) uint16_t s_out[kExport ? 8 : 1][kExport ? 16 : 1];
  const blz_moe_plan* plan = ws.plan;
  const int item_idx = blockIdx.y;
  if (item_idx >= plan->n_gpu) return;
  const blz_moe_item& it = plan->gpu[item_idx];
  const auto geo = expert::Geometry::from_cap(layer.hidden, layer.inter, layer.relu2_cap);
  const int g = blockIdx.x;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int ncols = it.ncols;
  const int blocks = kDown ? geo.d_blocks() : geo.gu_blocks();
  const int k_dim = kDown ? layer.inter : layer.hidden;
  const bool extra = kExtra && it.slot >= layer.base_slots;
  const auto* pool = extra ? layer.extra_pool : layer.pool;
  const int slot = extra ? it.slot - layer.base_slots : it.slot;
  const uint8_t* group = pool + int64_t(slot) * layer.slot_stride + (kDown ? geo.gu_bytes() : 0) +
                         expert::unit_offset(g, 0, blocks);
  const int word = (lane & 3) * 8 + (lane >> 2), r = lane >> 2, koff = (lane & 3) * 4;
  const int per = blocks / kSplit, b_begin = warp * per, b_end = warp == kSplit - 1 ? blocks : b_begin + per;
  const int tile_end = kMultiTile ? ncols : 1;
  for (int cbase = 0; cbase < tile_end; cbase += 8) {
    const int nsub = min(8, ncols - cbase);
    const int col = cbase + min(lane >> 2, nsub - 1);  // padding columns repeat the last one (not stored)
    const uint8_t* planes = kDown ? ws.h_planes + (size_t(it.route0) + col) * 3 * layer.inter
                                  : ws.x_planes + size_t(it.cols[col]) * 3 * layer.hidden;
    int64_t acc[4] = {0, 0, 0, 0};
    constexpr int kU = 4;
    int b0 = b_begin;
    for (; b0 + kU <= b_end; b0 += kU) {
      uint32_t w[kU], lo[kU], mid[kU], hi[kU];
      uint8_t s0b[kU], s1b[kU];
#pragma unroll
      for (int u = 0; u < kU; ++u) {
        const uint8_t* un = group + size_t(b0 + u) * expert::kUnitBytes;
        w[u] = ld_cs_u32(un + 4 * word);
        s0b[u] = ld_cs_u8(un + expert::kUnitCodeBytes + r);
        s1b[u] = ld_cs_u8(un + expert::kUnitCodeBytes + r + 8);
        const uint8_t* p = planes + 16 * (b0 + u) + koff;
        lo[u] = ld_nc_u32(p), mid[u] = ld_nc_u32(p + k_dim), hi[u] = ld_nc_u32(p + 2 * k_dim);
      }
#pragma unroll
      for (int u = 0; u < kU; ++u) {
        const uint32_t a0 = c2x4(w[u] & 0x0F0F0F0Fu), a1 = c2x4((w[u] >> 4) & 0x0F0F0F0Fu);
        const int32_t s0 = canon::s_hat(s0b[u]), s1 = canon::s_hat(s1b[u]);
        int32_t dl[4], dm[4], dh[4];
        mma_s8u8(dl, a0, a1, lo[u]);
        mma_s8u8(dm, a0, a1, mid[u]);
        mma_s8s8(dh, a0, a1, hi[u]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int32_t pv = int32_t(uint32_t(dl[j]) + (uint32_t(dm[j]) << 8) + (uint32_t(dh[j]) << 16));
          acc[j] += int64_t(pv) * (j < 2 ? s0 : s1);
        }
      }
    }
    for (; b0 < b_end; ++b0) {
      const uint8_t* un = group + size_t(b0) * expert::kUnitBytes;
      const uint32_t w = ld_cs_u32(un + 4 * word);
      const int32_t s0 = canon::s_hat(ld_cs_u8(un + expert::kUnitCodeBytes + r));
      const int32_t s1 = canon::s_hat(ld_cs_u8(un + expert::kUnitCodeBytes + r + 8));
      const uint8_t* p = planes + 16 * b0 + koff;
      const uint32_t lo = ld_nc_u32(p), mid = ld_nc_u32(p + k_dim), hi = ld_nc_u32(p + 2 * k_dim);
      const uint32_t a0 = c2x4(w & 0x0F0F0F0Fu), a1 = c2x4((w >> 4) & 0x0F0F0F0Fu);
      int32_t dl[4], dm[4], dh[4];
      mma_s8u8(dl, a0, a1, lo);
      mma_s8u8(dm, a0, a1, mid);
      mma_s8s8(dh, a0, a1, hi);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int32_t pv = int32_t(uint32_t(dl[j]) + (uint32_t(dm[j]) << 8) + (uint32_t(dh[j]) << 16));
        acc[j] += int64_t(pv) * (j < 2 ? s0 : s1);
      }
    }
    if (warp > 0) {
#pragma unroll
      for (int j = 0; j < 4; ++j) red[warp - 1][lane][j] = acc[j];
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
      for (int v = 0; v < kSplit - 1; ++v)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[j] += red[v][lane][j];
      const float md = kDown ? layer.mult[size_t(it.expert) * 3 + 2] : 0.0f;
      if constexpr (kDown && kExport) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int cc = 2 * (lane & 3) + (j & 1);
          const int c = cbase + cc;
          if (c >= ncols) continue;
          const size_t rslot = size_t(it.route0) + c;
          const int e = ws.h_emax[rslot];
          s_out[cc][r + (j < 2 ? 0 : 8)] = e < 0 ? canon::kCanonicalNaN : canon::a16_row_output(acc[j], e, md);
        }
        __syncwarp();
        // Coalesced 16-byte uint4 PCIe stores directly to mailbox y1 (overlaps with other groups' compute).
        if (lane < nsub * 2) {
          const int cc = lane >> 1;
          const int half = lane & 1;
          const size_t rslot = size_t(it.route0) + cbase + cc;
          reinterpret_cast<uint4*>(y1_mail + rslot * layer.hidden + 16 * g)[half] =
              reinterpret_cast<const uint4*>(s_out[cc])[half];
        }
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int c = cbase + 2 * (lane & 3) + (j & 1);
          if (c >= ncols) continue;
          const size_t rslot = size_t(it.route0) + c;
          const int row = 16 * g + r + (j < 2 ? 0 : 8);
          if constexpr (kDown) {
            const int e = ws.h_emax[rslot];
            ws.y[rslot * layer.hidden + row] =
                e < 0 ? canon::kCanonicalNaN : canon::a16_row_output(acc[j], e, md);
          } else {
            ws.gu_sums[rslot * geo.gu_rows() + row] = acc[j];
          }
        }
      }
    }
    if constexpr (kMultiTile) {
      if (cbase + 8 < tile_end) __syncthreads();
    }
  }
  if constexpr (kDown && kExport) {
    if (warp == 0) {
      __threadfence_system();
      if (lane == 0) {
        const uint32_t total_active = uint32_t(gridDim.x) * uint32_t(plan->n_gpu);
        if (atomicAdd(ws.blocks_done, 1u) == total_active - 1u) {
          *ws.blocks_done = 0u;
          auto* hdr = reinterpret_cast<blz_mail_header*>(mail_hdr);
          asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(&hdr->done1), "r"(plan->seq) : "memory");
        }
      }
    }
  }
}

int gpu_sm_count() {
  constexpr int kMaxDevs = 64;
  static std::atomic<int> cached[kMaxDevs] = {};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) return 64;
  const int v = cached[dev].load(std::memory_order_acquire);
  if (v > 0) return v;
  int sms = 64;
  if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) sms = 64;
  cached[dev].store(sms, std::memory_order_release);
  return sms;
}

// Adaptive K-split by hardware SM count and matrix geometry: when groups * items is small compared to SMs and K is
// deep (e.g. down projections with narrow hidden, wide inter), split K across 4 or 8 warps to saturate all SMs.
// Exact int64 accumulation makes all K-splits bit-for-bit identical.
template <bool kDown, bool kExport = false>
void launch_rows(int groups, int max_items, int tokens, const NarrowLayer& layer, const blz_moe_workspace& ws,
                 cudaStream_t stream, uint16_t* y1_mail = nullptr, uint8_t* mail_hdr = nullptr) {
  const auto geo = expert::Geometry::from_cap(layer.hidden, layer.inter, layer.relu2_cap);
  const int blocks = kDown ? geo.d_blocks() : geo.gu_blocks();
  const int sms = gpu_sm_count();
  if (tokens > 8) {
    if (layer.extra_pool)
      rows_mma_kernel<kDown, true, 2, true, kExport><<<dim3(groups, max_items), 32 * 2, 0, stream>>>(
          layer, ws, y1_mail, mail_hdr);
    else
      rows_mma_kernel<kDown, false, 2, true, kExport><<<dim3(groups, max_items), 32 * 2, 0, stream>>>(
          layer, ws, y1_mail, mail_hdr);
  } else if (tokens > 1) {
    int split = 2;
    if (blocks >= 128 && groups * max_items <= sms * 32) split = 8;
    else if (blocks >= 64 && groups * max_items <= sms * 64) split = 4;
#define BLZ_NARROW_LAUNCH(S)                                                                                     \
  if (layer.extra_pool)                                                                                          \
    rows_mma_kernel<kDown, true, S, false, kExport><<<dim3(groups, max_items), 32 * S, 0, stream>>>(             \
        layer, ws, y1_mail, mail_hdr);                                                                           \
  else                                                                                                           \
    rows_mma_kernel<kDown, false, S, false, kExport><<<dim3(groups, max_items), 32 * S, 0, stream>>>(            \
        layer, ws, y1_mail, mail_hdr)
    if (split == 8) { BLZ_NARROW_LAUNCH(8); }
    else if (split == 4) { BLZ_NARROW_LAUNCH(4); }
    else { BLZ_NARROW_LAUNCH(2); }
#undef BLZ_NARROW_LAUNCH
  } else {
    int split = kKSplit;
    if (blocks >= 128 && groups * max_items <= sms * 16) split = 8;
    if (split == 8) {
      if (layer.extra_pool)
        rows_mma_kernel<kDown, true, 8, false, kExport><<<dim3(groups, max_items), 32 * 8, 0, stream>>>(
            layer, ws, y1_mail, mail_hdr);
      else
        rows_mma_kernel<kDown, false, 8, false, kExport><<<dim3(groups, max_items), 32 * 8, 0, stream>>>(
            layer, ws, y1_mail, mail_hdr);
    } else if (layer.extra_pool) {
      rows_mma_kernel<kDown, true, kKSplit, false, kExport><<<dim3(groups, max_items), 32 * kKSplit, 0, stream>>>(
          layer, ws, y1_mail, mail_hdr);
    } else {
      rows_mma_kernel<kDown, false, kKSplit, false, kExport><<<dim3(groups, max_items), 32 * kKSplit, 0, stream>>>(
          layer, ws, y1_mail, mail_hdr);
    }
  }
}

}  // namespace
}  // namespace blaze::moe

using namespace blaze::moe;

extern "C" size_t blz_moe_workspace_bytes(int hidden, int inter) {
  const Sizes s(hidden, inter);
  return align256(s.plan) + align256(s.x_planes) + align256(s.x_emax) + align256(s.gu_sums) + align256(s.h) +
         align256(s.h_emax) + align256(s.y) + align256(s.h_planes) + align256(s.defer) + align256(s.defer_acc);
}

extern "C" void blz_moe_workspace_carve(void* base, int hidden, int inter, blz_moe_workspace* ws) {
  const Sizes s(hidden, inter);
  auto* p = static_cast<uint8_t*>(base);
  auto take = [&](size_t n) {
    uint8_t* r = p;
    p += align256(n);
    return r;
  };
  ws->plan = reinterpret_cast<blz_moe_plan*>(take(s.plan));
  ws->x_planes = take(s.x_planes);
  ws->x_emax = reinterpret_cast<int32_t*>(take(s.x_emax));
  ws->gu_sums = reinterpret_cast<int64_t*>(take(s.gu_sums));
  ws->h = reinterpret_cast<uint16_t*>(take(s.h));
  ws->h_emax = reinterpret_cast<int32_t*>(take(s.h_emax));
  ws->y = reinterpret_cast<uint16_t*>(take(s.y));
  ws->h_planes = take(s.h_planes);
  ws->defer = reinterpret_cast<blz_moe_defer*>(take(s.defer));
  ws->defer_acc = reinterpret_cast<float*>(take(s.defer_acc));
  ws->mail = nullptr;
  ws->seq = nullptr;
  ws->blocks_done = nullptr;
}

extern "C" cudaError_t blz_moe_apply_slot_updates(blz_slot_queue* queue, int32_t* slot0, int32_t* slot1,
                                                  cudaStream_t stream) {
  if (queue == nullptr || slot0 == nullptr) return cudaSuccess;
  apply_slot_updates_kernel<<<1, 1, 0, stream>>>(queue, slot0, slot1);
  return cudaGetLastError();
}

extern "C" cudaError_t blz_moe_defer_collect(int hidden, int tokens, const blz_moe_workspace* ws,
                                             cudaStream_t stream) {
  if (ws->mail == nullptr || ws->defer == nullptr || tokens < 1) return cudaSuccess;
  if (hidden % 8 != 0 || tokens > BLZ_MOE_MAX_TOKENS) return cudaErrorInvalidValue;
  constexpr int kBlock = 64;
  const blz_mail_layout ml = blz_mail_layout_for(hidden);
  defer_collect_kernel<<<dim3((hidden / 8 + kBlock - 1) / kBlock, tokens), kBlock, 0, stream>>>(
      hidden, *ws, reinterpret_cast<const uint16_t*>(ws->mail + ml.y));
  return cudaGetLastError();
}

extern "C" cudaError_t blz_moe_wait_defer(const blz_moe_workspace* ws, cudaStream_t stream) {
  if (ws->mail == nullptr) return cudaSuccess;
  wait_defer_kernel<<<1, 1, 0, stream>>>(*ws);
  return cudaGetLastError();
}

extern "C" cudaError_t blz_moe_wait_cpu(const blz_moe_workspace* ws, cudaStream_t stream) {
  if (ws->mail == nullptr) return cudaSuccess;
  wait_kernel<<<1, 1, 0, stream>>>(*ws);
  return cudaGetLastError();
}

static cudaError_t route_impl(const blz_moe_layer* base, int layer_id, const uint16_t* x, int tokens,
                              const int32_t* topk_ids, const blz_moe_workspace* ws, cudaStream_t stream,
                              float* kernel_ms, float cap = 0) {
  const NarrowLayer desc{*base, cap};
  const auto* layer = &desc;
  if (tokens < 1 || tokens > BLZ_MOE_MAX_TOKENS || layer->topk < 1 || layer->topk > BLZ_MOE_MAX_TOPK ||
      !blaze::expert::Geometry::from_cap(layer->hidden, layer->inter, cap).valid()) {
    return cudaErrorInvalidValue;
  }
  const auto geo = blaze::expert::Geometry::from_cap(layer->hidden, layer->inter, cap);
  cudaEvent_t ev[5];
  if (kernel_ms) {
    for (auto& e : ev) cudaEventCreate(&e);
    cudaEventRecord(ev[0], stream);
  }
  auto mark = [&](int i) {
    if (kernel_ms) cudaEventRecord(ev[i], stream);
  };
  if (tokens == 1 && layer->resident)
    plan_resident_decode<<<1, 256, 0, stream>>>(*layer, x, topk_ids, *ws);
  else
    plan_kernel<<<1 + tokens, 256, 0, stream>>>(*layer, layer_id, x, tokens, topk_ids, *ws);
  mark(1);
  const int max_items = tokens * layer->topk;
  launch_rows<false>(geo.gu_groups(), max_items, tokens, *layer, *ws, stream);
  mark(2);
  if (layer->gate_cap > 0) finalize_kernel<true><<<dim3(max_items, tokens), 128, 0, stream>>>(*layer, *ws);
  else finalize_kernel<false><<<dim3(max_items, tokens), 128, 0, stream>>>(*layer, *ws);
  mark(3);
  launch_rows<true>(geo.d_groups(), max_items, tokens, *layer, *ws, stream);
  mark(4);
  const cudaError_t err = cudaGetLastError();
  if (kernel_ms) {
    cudaEventSynchronize(ev[4]);
    for (int i = 0; i < 4; ++i) cudaEventElapsedTime(&kernel_ms[i], ev[i], ev[i + 1]);
    for (auto& e : ev) cudaEventDestroy(e);
  }
  return err;
}

extern "C" cudaError_t blz_moe_gpu_route(const blz_moe_layer* layer, const uint16_t* x, int tokens,
                                         const int32_t* topk_ids, const blz_moe_workspace* ws, cudaStream_t stream) {
  return route_impl(layer, 0, x, tokens, topk_ids, ws, stream, nullptr);
}

extern "C" cudaError_t blz_moe_gpu_route_layer(const blz_moe_layer* layer, int layer_id, const uint16_t* x, int tokens,
                                               const int32_t* topk_ids, const blz_moe_workspace* ws,
                                               cudaStream_t stream) {
  return route_impl(layer, layer_id, x, tokens, topk_ids, ws, stream, nullptr);
}

extern "C" cudaError_t blz_moe_gpu_route_layer_v2(float cap, const blz_moe_layer* layer, int layer_id,
    const uint16_t* x, int tokens, const int32_t* ids, const blz_moe_workspace* ws, cudaStream_t stream) {
  return route_impl(layer, layer_id, x, tokens, ids, ws, stream, nullptr, cap);
}

extern "C" cudaError_t blz_moe_gpu_route_timed(const blz_moe_layer* layer, const uint16_t* x, int tokens,
                                               const int32_t* topk_ids, const blz_moe_workspace* ws,
                                               cudaStream_t stream, float* kernel_ms) {
  return route_impl(layer, 0, x, tokens, topk_ids, ws, stream, kernel_ms);
}

extern "C" cudaError_t blz_moe_gpu1_route(const blz_moe_layer* layer, const blz_moe_workspace* ws, uint8_t* mail,
                                          int tokens, cudaStream_t stream) {
  return blz_moe_gpu1_route_v2(0, layer, ws, mail, tokens, stream);
}

extern "C" cudaError_t blz_moe_gpu1_route_v2(float cap, const blz_moe_layer* base, const blz_moe_workspace* ws,
                                             uint8_t* mail, int tokens, cudaStream_t stream) {
  const NarrowLayer desc{*base, cap};
  const auto* layer = &desc;
  const auto geo = blaze::expert::Geometry::from_cap(layer->hidden, layer->inter, cap);
  if (!geo.valid() || tokens < 1 || tokens > BLZ_MOE_MAX_TOKENS) return cudaErrorInvalidValue;
  const blz_mail_layout ml = blz_mail_layout_for(layer->hidden);
  const int max_items = tokens * layer->topk;
  const bool exact = tokens <= 5;
  const int vecs = tokens * 3 * layer->hidden / 16;
  const int raw_b = (vecs + 255) / 256;
  const int imp_blocks = raw_b < 2 ? 2 : (raw_b > 16 ? 16 : raw_b);
  gpu1_import_kernel<<<imp_blocks, 256, 0, stream>>>(layer->hidden, layer->num_experts, tokens, exact, *ws, mail);
  launch_rows<false>(geo.gu_groups(), max_items, tokens, *layer, *ws, stream);
  if (layer->gate_cap > 0) finalize_kernel<true><<<dim3(max_items, tokens), 128, 0, stream>>>(*layer, *ws);
  else finalize_kernel<false><<<dim3(max_items, tokens), 128, 0, stream>>>(*layer, *ws);
  // Fused down pass + coalesced PCIe export directly into mail + ml.y1 + done1 release (eliminates gpu1_export_kernel).
  launch_rows<true, true>(geo.d_groups(), max_items, tokens, *layer, *ws, stream,
                          reinterpret_cast<uint16_t*>(mail + ml.y1), mail);
  return cudaGetLastError();
}

extern "C" cudaError_t blz_moe_combine(const blz_moe_layer* layer, int tokens, const float* topk_w,
                                       const blz_moe_workspace* ws, const uint16_t* y_cpu, uint16_t* out,
                                       cudaStream_t stream) {
  if (layer->hidden % 8 != 0) return cudaErrorInvalidValue;
  constexpr int kBlock = 64;
  const dim3 grid((layer->hidden / 8 + kBlock - 1) / kBlock, tokens);
  const uint16_t* y1 = y_cpu;
  if (ws->mail != nullptr) {
    const blz_mail_layout ml = blz_mail_layout_for(layer->hidden);
    y_cpu = reinterpret_cast<const uint16_t*>(ws->mail + ml.y);
    y1 = reinterpret_cast<const uint16_t*>(ws->mail + ml.y1);
  }
  combine_kernel<<<grid, kBlock, 0, stream>>>(*layer, tokens, topk_w, *ws, y_cpu, y1, out);
  return cudaGetLastError();
}
