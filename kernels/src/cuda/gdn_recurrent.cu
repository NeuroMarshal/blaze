// Gated delta rule, token by token (blaze/ops.h: blz_gdn_recurrent).
//
// One CTA per (sequence, v head, 32-column slice of the value dim); the slice of the state, [dk = 128 rows][32
// columns], lives in registers: warp w holds columns 8w..8w+7, lane (c, g) = (lane % 8, lane / 8) rows 32g..32g+31 of
// column 8w + c. Column sums over the rows are two shuffles across the four row groups of a warp, so a token costs
// two barriers (staging q, k, v) and no cross-warp reduction. The L2 norms of q and k come out of the same
// shuffles.

#include <cuda_bf16.h>

#include <atomic>

#include "blaze/ops.h"

namespace blaze {
namespace {

constexpr int kDk = 128;
constexpr int kSlice = 32;
constexpr int kRows = kDk / 4;   // rows per thread
constexpr int kPad = kRows + 1;  // shared-memory stride of a row group (bank-conflict free)

__device__ __forceinline__ float bf(uint16_t b) { return __uint_as_float(uint32_t(b) << 16); }
__device__ __forceinline__ uint16_t to_bf(float f) {
  const __nv_bfloat16 h = __float2bfloat16_rn(f);
  return *reinterpret_cast<const uint16_t*>(&h);
}

template <bool Multi = false>
__global__ void __launch_bounds__(128) gdn_recurrent_kernel(const uint16_t* __restrict__ qkv,
                                                            const float* __restrict__ g,
                                                            const float* __restrict__ beta,
                                                            const int32_t* __restrict__ seq_start,
                                                            const int32_t* __restrict__ slots, int k_heads,
                                                            int v_heads, int dv, float* __restrict__ state,
                                                            uint16_t* __restrict__ out, int write_state, int updates = 1) {
  __shared__ float sq[4 * kPad], sk[4 * kPad], sv[kSlice], sgb[2];
  __shared__ float s_st[16][kSlice + 1];
  const int s = blockIdx.x, vh = blockIdx.y, slice = blockIdx.z;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int col = warp * 8 + (lane & 7), rg = lane >> 3;
  const int j = slice * kSlice + col;
  const int kh = vh / (v_heads / k_heads);
  const int steps = Multi ? updates : 1;
  const int64_t ld = int64_t(1 + steps) * k_heads * kDk + int64_t(steps) * v_heads * dv;
  float* st = state + (int64_t(slots[s]) * v_heads + vh) * kDk * dv;

  // Coalesced 128B warp-row loads into shared memory, then unpack into register slice S[kRows].
  float S[kRows];
  const int col_c = slice * kSlice + lane;
#pragma unroll
  for (int base = 0; base < kDk; base += 16) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int rl = i * 4 + warp;
      s_st[rl][lane] = st[int64_t(base + rl) * dv + col_c];
    }
    __syncthreads();
    if (rg == (base >> 5)) {
      const int r0 = base & 31;
#pragma unroll
      for (int r = 0; r < 16; ++r) S[r0 + r] = s_st[r][col];
    }
    __syncthreads();
  }

  const float q_scale = rsqrtf(float(kDk));
  const int t0 = seq_start[s], t1 = seq_start[s + 1];
  for (int t = t0; t < t1; ++t) {
    const uint16_t* row = qkv + int64_t(t) * ld;
    for (int step = 0; step < steps; ++step) {
      const bool emit = !Multi || (step + 1 == steps);
      __syncthreads();  // the previous token's reads are done
      if (emit) sq[(tid / kRows) * kPad + tid % kRows] = bf(row[kh * kDk + tid]);
      sk[(tid / kRows) * kPad + tid % kRows] = bf(row[k_heads * kDk + (kh * steps + step) * kDk + tid]);
      if (tid < kSlice) sv[tid] = bf(row[(steps + 1) * k_heads * kDk + (vh * steps + step) * dv + slice * kSlice + tid]);
      if (tid == 0) {
        sgb[0] = step == 0 ? __expf(g[int64_t(t) * v_heads + vh]) : 1.f;
        sgb[1] = beta[(int64_t(t) * v_heads + vh) * steps + step];
      }
      __syncthreads();

      const float* k = sk + rg * kPad;
      float kk = 0.0f;
#pragma unroll
      for (int r = 0; r < kRows; ++r) kk += k[r] * k[r];
      kk += __shfl_xor_sync(0xffffffffu, kk, 8);
      kk += __shfl_xor_sync(0xffffffffu, kk, 16);
      const float inv_k = rsqrtf(kk + 1e-6f);
      const float decay = sgb[0], b = sgb[1];

      float kv = 0.0f;
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        S[r] *= decay;
        kv += S[r] * k[r];
      }
      kv += __shfl_xor_sync(0xffffffffu, kv, 8);
      kv += __shfl_xor_sync(0xffffffffu, kv, 16);
      const float delta = (sv[col] - kv * inv_k) * b;
      const float dk_scaled = delta * inv_k;
      if (emit) {
        const float* q = sq + rg * kPad;
        float qq = 0.0f, o = 0.0f;
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
          qq += q[r] * q[r];
          S[r] += k[r] * dk_scaled;
          o += S[r] * q[r];
        }
        qq += __shfl_xor_sync(0xffffffffu, qq, 8);
        qq += __shfl_xor_sync(0xffffffffu, qq, 16);
        o += __shfl_xor_sync(0xffffffffu, o, 8);
        o += __shfl_xor_sync(0xffffffffu, o, 16);
        const float inv_q = rsqrtf(qq + 1e-6f) * q_scale;
        if (rg == 0) out[(int64_t(t) * v_heads + vh) * dv + j] = to_bf(o * inv_q);
      } else {
#pragma unroll
        for (int r = 0; r < kRows; ++r) S[r] += k[r] * dk_scaled;
      }
    }
  }
  if (write_state) {
#pragma unroll
    for (int base = 0; base < kDk; base += 16) {
      if (rg == (base >> 5)) {
        const int r0 = base & 31;
#pragma unroll
        for (int r = 0; r < 16; ++r) s_st[r][col] = S[r0 + r];
      }
      __syncthreads();
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int rl = i * 4 + warp;
        st[int64_t(base + rl) * dv + col_c] = s_st[rl][lane];
      }
      __syncthreads();
    }
  }
}

template <bool Multi = false>
__global__ void __launch_bounds__(128) gdn_recurrent_commit_batch_kernel(
    const uint16_t* const* __restrict__ qkv_ptrs, const float* const* __restrict__ g_ptrs,
    const float* const* __restrict__ beta_ptrs, float* const* __restrict__ state_ptrs,
    const int32_t* __restrict__ meta, int k_heads, int v_heads, int dv, int updates = 1) {
  __shared__ float sk[4 * kPad], sv[kSlice], sgb[2];
  __shared__ float s_st[16][kSlice + 1];
  const int l = blockIdx.x, vh = blockIdx.y, slice = blockIdx.z;
  const int t0 = meta[0], t1 = meta[1], slot = meta[2];
  if (t0 >= t1) return;
  const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  const int col = warp * 8 + (lane & 7), rg = lane >> 3;
  const int kh = vh / (v_heads / k_heads);
  const int steps = Multi ? updates : 1;
  const int64_t ld = int64_t(1 + steps) * k_heads * kDk + int64_t(steps) * v_heads * dv;
  const uint16_t* qkv = qkv_ptrs[l];
  const float* g = g_ptrs[l];
  const float* beta = beta_ptrs[l];
  float* st = state_ptrs[l] + (int64_t(slot) * v_heads + vh) * kDk * dv;

  float S[kRows];
  const int col_c = slice * kSlice + lane;
#pragma unroll
  for (int base = 0; base < kDk; base += 16) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int rl = i * 4 + warp;
      s_st[rl][lane] = st[int64_t(base + rl) * dv + col_c];
    }
    __syncthreads();
    if (rg == (base >> 5)) {
      const int r0 = base & 31;
#pragma unroll
      for (int r = 0; r < 16; ++r) S[r0 + r] = s_st[r][col];
    }
    __syncthreads();
  }

  for (int t = t0; t < t1; ++t) {
    const uint16_t* row = qkv + int64_t(t) * ld;
    for (int step = 0; step < steps; ++step) {
      __syncthreads();
      sk[(tid / kRows) * kPad + tid % kRows] = bf(row[k_heads * kDk + (kh * steps + step) * kDk + tid]);
      if (tid < kSlice) sv[tid] = bf(row[(steps + 1) * k_heads * kDk + (vh * steps + step) * dv + slice * kSlice + tid]);
      if (tid == 0) {
        sgb[0] = step == 0 ? __expf(g[int64_t(t) * v_heads + vh]) : 1.0f;
        sgb[1] = beta[(int64_t(t) * v_heads + vh) * steps + step];
      }
      __syncthreads();

      const float* k = sk + rg * kPad;
      float kk = 0.0f;
#pragma unroll
      for (int r = 0; r < kRows; ++r) kk += k[r] * k[r];
      kk += __shfl_xor_sync(0xffffffffu, kk, 8);
      kk += __shfl_xor_sync(0xffffffffu, kk, 16);
      const float inv_k = rsqrtf(kk + 1e-6f);
      const float decay = sgb[0], b = sgb[1];

      float kv = 0.0f;
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        S[r] *= decay;
        kv += S[r] * k[r];
      }
      kv += __shfl_xor_sync(0xffffffffu, kv, 8);
      kv += __shfl_xor_sync(0xffffffffu, kv, 16);
      const float delta = (sv[col] - kv * inv_k) * b;
      const float dk_scaled = delta * inv_k;
#pragma unroll
      for (int r = 0; r < kRows; ++r) S[r] += k[r] * dk_scaled;
    }
  }
#pragma unroll
  for (int base = 0; base < kDk; base += 16) {
    if (rg == (base >> 5)) {
      const int r0 = base & 31;
#pragma unroll
      for (int r = 0; r < 16; ++r) s_st[r][col] = S[r0 + r];
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int rl = i * 4 + warp;
      st[int64_t(base + rl) * dv + col_c] = s_st[rl][lane];
    }
    __syncthreads();
  }
}

// ============================================================================
// Chunked WY Tensor-Core GDN Prefill (chunk_size = 64, dk = 128, dv % 32 == 0)
// Strip length is chosen adaptively per GPU from its real L2 cache size and the per-chunk workspace footprint so the
// strip stays resident in L2 on any GPU (32 MiB laptop, 48 MiB workstation, 96+ MiB datacenter) and any head geometry.
// ============================================================================
constexpr int kChunk = 64;

int gpu_l2_bytes() {
  constexpr int kMaxDevs = 64;
  static std::atomic<int> cached[kMaxDevs] = {};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevs) return 32 * 1024 * 1024;
  const int v = cached[dev].load(std::memory_order_acquire);
  if (v > 0) return v;
  int l2 = 0;
  if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) != cudaSuccess || l2 <= 0) l2 = 32 * 1024 * 1024;
  cached[dev].store(l2, std::memory_order_release);
  return l2;
}

__device__ __forceinline__ void gdn_mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_bf2(float lo, float hi) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&v);
}

// Kernel 1: Per-chunk intra-chunk prep & WY transform.
// Grid: (strip_chunks, v_heads), Block: 128 (4 warps).
// Outputs (per chunk c in strip, head vh):
//   ws_W     : [strip_chunks, v_heads, 64, 128] bf16  = (I + A)^-1 @ (K_beta * exp(G))
//   ws_U     : [strip_chunks, v_heads, 64, dv]  bf16  = (I + A)^-1 @ V_beta
//   ws_Qdec  : [strip_chunks, v_heads, 64, 128] bf16  = Q * exp(G)
//   ws_Kdec  : [strip_chunks, v_heads, 64, 128] bf16  = K * exp(G[63] - G)
//   ws_Attn  : [strip_chunks, v_heads, 64, 64]  bf16  = tril(Q @ K^T * exp(G_i - G_j))
//   ws_Decay : [strip_chunks, v_heads]          f32   = exp(G[63])
template <bool Multi = false>
__global__ void __launch_bounds__(128) gdn_chunk_wy_kernel(
    const uint16_t* __restrict__ qkv, const float* __restrict__ g_in, const float* __restrict__ beta_in,
    const int32_t* __restrict__ seq_start, int chunk0, int k_heads, int v_heads, int dv,
    uint16_t* __restrict__ ws_W, uint16_t* __restrict__ ws_U, uint16_t* __restrict__ ws_Qdec,
    uint16_t* __restrict__ ws_Kdec, uint16_t* __restrict__ ws_Attn, float* __restrict__ ws_Decay,
    int updates = 1) {
  constexpr int kStrD = 136;   // 128 + 8 bf16 padding (16B aligned, bank-conflict free)
  constexpr int kStrC = 72;    // 64 + 8 bf16 padding
  constexpr int kStrL = 65;    // 64 + 1 f32 padding
  __shared__ union {
    uint16_t smQ[kChunk][kStrD];     // 17,408 B
    float smL[kChunk][kStrL];        // 16,640 B (FP32 A / L_inv)
    uint16_t smT[kDk][kStrC];        // 18,432 B (transposed [128][64] for W/U MMA)
  } u1;
  __shared__ uint16_t smK[kChunk][kStrD];   // 17,408 B
  __shared__ uint16_t smMat[kChunk][kStrC]; // 9,216 B (bf16 L_inv)
  __shared__ float sG[kChunk], sBeta[kChunk], sExpG[kChunk];

  const int c_loc = blockIdx.x;
  const int vh = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gq = lane >> 2;
  const int tq = lane & 3;
  const int kh = vh / (v_heads / k_heads);
  const int steps = Multi ? updates : 1;
  const int64_t ld = int64_t(1 + steps) * k_heads * kDk + int64_t(steps) * v_heads * dv;

  const int t_start = seq_start[0];
  const int t_end = seq_start[1];
  const int n_steps = Multi ? (t_end - t_start) * steps : (t_end - t_start);
  const int e_base = (chunk0 + c_loc) * kChunk;
  const int valid = max(0, min(kChunk, n_steps - e_base));
  const int64_t ch_idx = int64_t(c_loc) * v_heads + vh;

  // 1. Load g and beta, compute cumulative log-decay sG[0..63] via parallel 2-warp prefix scan and parallel expf.
  float g_val = 0.0f;
  if (tid < kChunk) {
    if (tid < valid) {
      const int e = e_base + tid;
      const int orig_t = Multi ? (t_start + e / steps) : (t_start + e);
      const int step = Multi ? (e % steps) : 0;
      const int64_t tg = int64_t(orig_t) * v_heads + vh;
      g_val = (!Multi || step == 0) ? g_in[tg] : 0.0f;
      sBeta[tid] = Multi ? beta_in[tg * steps + step] : beta_in[tg];
    } else {
      sBeta[tid] = 0.0f;
    }
    // Inclusive warp scan across 32 elements (warp 0: [0..31], warp 1: [32..63]).
    float scan = g_val;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const float other = __shfl_up_sync(0xffffffffu, scan, off);
      if (lane >= off) scan += other;
    }
    sG[tid] = scan;
  }
  __syncthreads();
  if (tid < kChunk) {
    float acc = sG[tid];
    if (tid >= 32) {
      acc += sG[31];
      sG[tid] = acc;
    }
    const float ex = expf(acc);
    sExpG[tid] = ex;
    if (tid == kChunk - 1) ws_Decay[ch_idx] = ex;
  }
  __syncthreads();

  // 2. Load & L2-normalize K into smK (all 64 rows), and Q into u1.smQ (compacted to <=32 active query rows
  // when Multi=true, updates>=2 — eliminating 2x wasted Q/Attn HBM and MMA work on GDP U=3).
  constexpr int kQRows = Multi ? 32 : kChunk;
  const int r_first = Multi ? ((steps - 1 - (e_base % steps) + steps) % steps) : 0;
  const int q_cnt = Multi ? (valid > r_first ? (1 + (valid - 1 - r_first) / steps) : 0) : valid;
  const float q_scale = rsqrtf(float(kDk));
  const float g_last = sG[kChunk - 1];
  uint16_t* qdec_out = ws_Qdec + ch_idx * kQRows * kDk;
  uint16_t* kdec_out = ws_Kdec + ch_idx * kChunk * kDk;
  for (int r = warp; r < kChunk; r += 4) {
    float kv[4] = {0, 0, 0, 0};
    if (r < valid) {
      const int e = e_base + r;
      const int orig_t = Multi ? (t_start + e / steps) : (t_start + e);
      const int step = Multi ? (e % steps) : 0;
      const uint16_t* row = qkv + int64_t(orig_t) * ld;
      const uint16_t* kp = Multi
          ? (row + k_heads * kDk + (kh * steps + step) * kDk + lane * 4)
          : (row + (k_heads + kh) * kDk + lane * 4);
      const uint2 kv2 = *reinterpret_cast<const uint2*>(kp);
      kv[0] = bf(uint16_t(kv2.x));
      kv[1] = bf(uint16_t(kv2.x >> 16));
      kv[2] = bf(uint16_t(kv2.y));
      kv[3] = bf(uint16_t(kv2.y >> 16));
      float kk = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) kk += kv[i] * kv[i];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) kk += __shfl_xor_sync(0xffffffffu, kk, o);
      const float ik = rsqrtf(kk + 1e-6f);
#pragma unroll
      for (int i = 0; i < 4; ++i) kv[i] *= ik;
    }
    const float ek = expf(g_last - sG[r]);
    *reinterpret_cast<uint2*>(&smK[r][lane * 4]) = make_uint2(pack_bf2(kv[0], kv[1]), pack_bf2(kv[2], kv[3]));
    *reinterpret_cast<uint2*>(kdec_out + r * kDk + lane * 4) =
        make_uint2(pack_bf2(kv[0] * ek, kv[1] * ek), pack_bf2(kv[2] * ek, kv[3] * ek));
  }
  for (int qr = warp; qr < kQRows; qr += 4) {
    float qv[4] = {0, 0, 0, 0};
    float eg = 0.0f;
    if (qr < q_cnt) {
      const int orig_r = Multi ? (r_first + qr * steps) : qr;
      const int e = e_base + orig_r;
      const int orig_t = Multi ? (t_start + e / steps) : (t_start + e);
      const uint16_t* qp = qkv + int64_t(orig_t) * ld + kh * kDk + lane * 4;
      const uint2 qv2 = *reinterpret_cast<const uint2*>(qp);
      qv[0] = bf(uint16_t(qv2.x));
      qv[1] = bf(uint16_t(qv2.x >> 16));
      qv[2] = bf(uint16_t(qv2.y));
      qv[3] = bf(uint16_t(qv2.y >> 16));
      float qq = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) qq += qv[i] * qv[i];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) qq += __shfl_xor_sync(0xffffffffu, qq, o);
      const float iq = rsqrtf(qq + 1e-6f) * q_scale;
#pragma unroll
      for (int i = 0; i < 4; ++i) qv[i] *= iq;
      eg = sExpG[orig_r];
    }
    *reinterpret_cast<uint2*>(&u1.smQ[qr][lane * 4]) = make_uint2(pack_bf2(qv[0], qv[1]), pack_bf2(qv[2], qv[3]));
    *reinterpret_cast<uint2*>(qdec_out + qr * kDk + lane * 4) =
        make_uint2(pack_bf2(qv[0] * eg, qv[1] * eg), pack_bf2(qv[2] * eg, qv[3] * eg));
  }
  __syncthreads();

  // 3. Intra-chunk Attn[kQRows, 64] = tril(Q @ K^T * exp(G[orig_r] - G[j])) -> ws_Attn (BF16).
  {
    uint16_t* attn_out = ws_Attn + ch_idx * kQRows * kChunk;
    if constexpr (Multi) {
      const int m0 = (warp >> 1) * 16;
      const int nt0 = (warp & 1) * 4;
      float acc[4][4];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const int k0 = ks * 16 + 2 * tq;
        const uint32_t a[4] = {
            *reinterpret_cast<const uint32_t*>(&u1.smQ[m0 + gq][k0]),
            *reinterpret_cast<const uint32_t*>(&u1.smQ[m0 + gq + 8][k0]),
            *reinterpret_cast<const uint32_t*>(&u1.smQ[m0 + gq][k0 + 8]),
            *reinterpret_cast<const uint32_t*>(&u1.smQ[m0 + gq + 8][k0 + 8]),
        };
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int nr = (nt0 + nt) * 8 + gq;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smK[nr][k0]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smK[nr][k0 + 8]);
          gdn_mma_bf16(acc[nt], a, b0, b1);
        }
      }
      const int r0 = m0 + gq, r1 = m0 + gq + 8;
      const int or0 = r0 < q_cnt ? (r_first + r0 * steps) : -1;
      const int or1 = r1 < q_cnt ? (r_first + r1 * steps) : -1;
      const float gr0 = or0 >= 0 ? sG[or0] : 0.0f;
      const float gr1 = or1 >= 0 ? sG[or1] : 0.0f;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int c0 = (nt0 + nt) * 8 + 2 * tq;
        const int c1 = c0 + 1;
        const float v00 = (or0 >= 0 && c0 <= or0) ? acc[nt][0] * expf(gr0 - sG[c0]) : 0.0f;
        const float v01 = (or0 >= 0 && c1 <= or0) ? acc[nt][1] * expf(gr0 - sG[c1]) : 0.0f;
        const float v10 = (or1 >= 0 && c0 <= or1) ? acc[nt][2] * expf(gr1 - sG[c0]) : 0.0f;
        const float v11 = (or1 >= 0 && c1 <= or1) ? acc[nt][3] * expf(gr1 - sG[c1]) : 0.0f;
        *reinterpret_cast<uint32_t*>(attn_out + r0 * kChunk + c0) = pack_bf2(v00, v01);
        *reinterpret_cast<uint32_t*>(attn_out + r1 * kChunk + c0) = pack_bf2(v10, v11);
      }
    } else {
      const int m0 = warp * 16;
      float acc[8][4];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const int k0 = ks * 16 + 2 * tq;
        const uint32_t a[4] = {
            *reinterpret_cast<const uint32_t*>(&u1.smQ[m0 + gq][k0]),
            *reinterpret_cast<const uint32_t*>(&u1.smQ[m0 + gq + 8][k0]),
            *reinterpret_cast<const uint32_t*>(&u1.smQ[m0 + gq][k0 + 8]),
            *reinterpret_cast<const uint32_t*>(&u1.smQ[m0 + gq + 8][k0 + 8]),
        };
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int nr = nt * 8 + gq;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smK[nr][k0]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smK[nr][k0 + 8]);
          gdn_mma_bf16(acc[nt], a, b0, b1);
        }
      }
      const int r0 = m0 + gq, r1 = m0 + gq + 8;
      const float gr0 = sG[r0], gr1 = sG[r1];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int c0 = nt * 8 + 2 * tq;
        const int c1 = c0 + 1;
        const float v00 = (c0 <= r0) ? acc[nt][0] * expf(gr0 - sG[c0]) : 0.0f;
        const float v01 = (c1 <= r0) ? acc[nt][1] * expf(gr0 - sG[c1]) : 0.0f;
        const float v10 = (c0 <= r1) ? acc[nt][2] * expf(gr1 - sG[c0]) : 0.0f;
        const float v11 = (c1 <= r1) ? acc[nt][3] * expf(gr1 - sG[c1]) : 0.0f;
        *reinterpret_cast<uint32_t*>(attn_out + r0 * kChunk + c0) = pack_bf2(v00, v01);
        *reinterpret_cast<uint32_t*>(attn_out + r1 * kChunk + c0) = pack_bf2(v10, v11);
      }
    }
  }
  __syncthreads();  // u1.smQ finished; reuse u1.smL for FP32 triangular system

  // 4. Strictly lower A[64, 64] = -tril(K @ K^T * beta[i] * exp(G[i] - G[j]), -1) into u1.smL (FP32).
  {
    const int m0 = warp * 16;
    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const int k0 = ks * 16 + 2 * tq;
      const uint32_t a[4] = {
          *reinterpret_cast<const uint32_t*>(&smK[m0 + gq][k0]),
          *reinterpret_cast<const uint32_t*>(&smK[m0 + gq + 8][k0]),
          *reinterpret_cast<const uint32_t*>(&smK[m0 + gq][k0 + 8]),
          *reinterpret_cast<const uint32_t*>(&smK[m0 + gq + 8][k0 + 8]),
      };
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int nr = nt * 8 + gq;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smK[nr][k0]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smK[nr][k0 + 8]);
        gdn_mma_bf16(acc[nt], a, b0, b1);
      }
    }
    const int r0 = m0 + gq, r1 = m0 + gq + 8;
    const float gr0 = sG[r0], gr1 = sG[r1];
    const float b0s = -sBeta[r0], b1s = -sBeta[r1];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int c0 = nt * 8 + 2 * tq;
      const int c1 = c0 + 1;
      u1.smL[r0][c0] = (c0 < r0) ? acc[nt][0] * b0s * expf(gr0 - sG[c0]) : (c0 == r0 ? 1.0f : 0.0f);
      u1.smL[r0][c1] = (c1 < r0) ? acc[nt][1] * b0s * expf(gr0 - sG[c1]) : (c1 == r0 ? 1.0f : 0.0f);
      u1.smL[r1][c0] = (c0 < r1) ? acc[nt][2] * b1s * expf(gr1 - sG[c0]) : (c0 == r1 ? 1.0f : 0.0f);
      u1.smL[r1][c1] = (c1 < r1) ? acc[nt][3] * b1s * expf(gr1 - sG[c1]) : (c1 == r1 ? 1.0f : 0.0f);
    }
  }
  __syncthreads();

  // 5. Invert unit lower-triangular M = (I - B_strict) in-place in u1.smL (FP32) using 2-level block-16/32
  // parallel inversion across all 4 warps (5 barriers instead of 126 serial barriers), then pack to smMat.
  // Level 1: each warp w=0..3 independently inverts its 16x16 diagonal block D_w in-place (zero block barriers).
  {
    const int b = warp * 16;
    for (int i = 1; i < 16; ++i) {
      float val = 0.0f;
      if (lane < i) {
        val = u1.smL[b + i][b + lane];
        for (int k = lane + 1; k < i; ++k) val = fmaf(u1.smL[b + i][b + k], u1.smL[b + k][b + lane], val);
      }
      __syncwarp();
      if (lane < i) u1.smL[b + i][b + lane] = val;
      __syncwarp();
    }
  }
  __syncthreads();

  // Level 2: off-diagonal 16x16 blocks X10 = D1 * B10 * D0 (warps 0,1) and X32 = D3 * B32 * D2 (warps 2,3).
  // Use unused upper-right quadrant u1.smL[0..15][32..47] and u1.smL[16..31][48..63] as temporary storage for B*D.
  {
    const int grp = warp >> 1;      // 0 => (1,0), 1 => (3,2)
    const int lt = tid & 63;        // 64 threads per 16x16 block (4 elements per thread)
    const int r0 = grp * 32 + 16;
    const int c0 = grp * 32;
    const int tr0 = grp * 16;
    const int tc0 = 32 + grp * 16;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int idx = p * 64 + lt;
      const int r = idx >> 4, c = idx & 15;
      float s = u1.smL[r0 + r][c0 + c];  // k = c (D0[c][c] == 1)
      for (int k = c + 1; k < 16; ++k) s = fmaf(u1.smL[r0 + r][c0 + k], u1.smL[c0 + k][c0 + c], s);
      u1.smL[tr0 + r][tc0 + c] = s;
    }
  }
  __syncthreads();
  {
    const int grp = warp >> 1;
    const int lt = tid & 63;
    const int r0 = grp * 32 + 16;
    const int c0 = grp * 32;
    const int tr0 = grp * 16;
    const int tc0 = 32 + grp * 16;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
      const int idx = p * 64 + lt;
      const int r = idx >> 4, c = idx & 15;
      float s = u1.smL[tr0 + r][tc0 + c];  // k = r (D1[r][r] == 1)
      for (int k = 0; k < r; ++k) s = fmaf(u1.smL[r0 + r][r0 + k], u1.smL[tr0 + k][tc0 + c], s);
      u1.smL[r0 + r][c0 + c] = s;
    }
  }
  __syncthreads();

  // Level 3: bottom-left 32x32 block X_bot = X_hi32 * B_bot * X_lo32 across all 128 threads (8 elems/thread).
  // Stage T_bot = B_bot * X_lo32 into unused upper-right quadrant u1.smL[0..31][32..63].
  for (int idx = tid; idx < 32 * 32; idx += 128) {
    const int r = idx >> 5, c = idx & 31;
    float s = u1.smL[32 + r][c];  // k = c (X_lo32[c][c] == 1)
    for (int k = c + 1; k < 32; ++k) s = fmaf(u1.smL[32 + r][k], u1.smL[k][c], s);
    u1.smL[r][32 + c] = s;
  }
  __syncthreads();
  for (int idx = tid; idx < 32 * 32; idx += 128) {
    const int r = idx >> 5, c = idx & 31;
    float s = u1.smL[r][32 + c];  // k = r (X_hi32[r][r] == 1)
    for (int k = 0; k < r; ++k) s = fmaf(u1.smL[32 + r][32 + k], u1.smL[k][32 + c], s);
    u1.smL[32 + r][c] = s;
  }
  __syncthreads();

  for (int idx = tid; idx < kChunk * kChunk; idx += 128) {
    const int r = idx >> 6, c = idx & 63;
    smMat[r][c] = (c <= r) ? to_bf(u1.smL[r][c]) : uint16_t(0);
  }
  __syncthreads();  // u1.smL finished; reuse u1.smT for transposed K_scaled and V_beta

  // 6. W[64, 128] = smMat[64, 64] @ (K * beta * exp(G))[64, 128] -> ws_W (BF16).
  // Transpose scaled K from smK[64][128] into u1.smT[128][64].
  for (int idx = tid; idx < kChunk * kDk; idx += 128) {
    const int r = idx >> 7, d = idx & 127;
    u1.smT[d][r] = to_bf(bf(smK[r][d]) * sBeta[r] * sExpG[r]);
  }
  __syncthreads();
  {
    const int m0 = warp * 16;
    uint16_t* w_out = ws_W + ch_idx * kChunk * kDk;
    for (int d_blk = 0; d_blk < kDk; d_blk += 64) {
      float acc[8][4];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int k0 = ks * 16 + 2 * tq;
        const uint32_t a[4] = {
            *reinterpret_cast<const uint32_t*>(&smMat[m0 + gq][k0]),
            *reinterpret_cast<const uint32_t*>(&smMat[m0 + gq + 8][k0]),
            *reinterpret_cast<const uint32_t*>(&smMat[m0 + gq][k0 + 8]),
            *reinterpret_cast<const uint32_t*>(&smMat[m0 + gq + 8][k0 + 8]),
        };
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int nr = d_blk + nt * 8 + gq;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&u1.smT[nr][k0]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&u1.smT[nr][k0 + 8]);
          gdn_mma_bf16(acc[nt], a, b0, b1);
        }
      }
      const int r0 = m0 + gq, r1 = m0 + gq + 8;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int c0 = d_blk + nt * 8 + 2 * tq;
        *reinterpret_cast<uint32_t*>(w_out + r0 * kDk + c0) = pack_bf2(acc[nt][0], acc[nt][1]);
        *reinterpret_cast<uint32_t*>(w_out + r1 * kDk + c0) = pack_bf2(acc[nt][2], acc[nt][3]);
      }
    }
  }
  __syncthreads();

  // 7. U[64, dv] = smMat[64, 64] @ (V * beta)[64, dv] -> ws_U (BF16).
  uint16_t* u_out = ws_U + ch_idx * kChunk * dv;
  for (int dv0 = 0; dv0 < dv; dv0 += 128) {
    const int d_len = min(128, dv - dv0);
    if ((d_len & 7) == 0 && (ld & 7) == 0) {
      const int v_vecs = d_len >> 3;  // 8 BF16 (uint4) per load
      const int total_vecs = kChunk * v_vecs;
      for (int vi = tid; vi < total_vecs; vi += 128) {
        const int r = vi / v_vecs;
        const int d = (vi % v_vecs) << 3;
        if (r < valid) {
          const int e = e_base + r;
          const int orig_t = Multi ? (t_start + e / steps) : (t_start + e);
          const int step = Multi ? (e % steps) : 0;
          const int64_t v_off = Multi
              ? (int64_t(steps + 1) * k_heads * kDk + int64_t(vh * steps + step) * dv + dv0 + d)
              : (int64_t(2) * k_heads * kDk + int64_t(vh) * dv + dv0 + d);
          const uint4 vv = *reinterpret_cast<const uint4*>(qkv + int64_t(orig_t) * ld + v_off);
          const float b = sBeta[r];
          const uint32_t w4[4] = {vv.x, vv.y, vv.z, vv.w};
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            u1.smT[d + 2 * i][r] = to_bf(bf(uint16_t(w4[i])) * b);
            u1.smT[d + 2 * i + 1][r] = to_bf(bf(uint16_t(w4[i] >> 16)) * b);
          }
        } else {
#pragma unroll
          for (int i = 0; i < 8; ++i) u1.smT[d + i][r] = uint16_t(0);
        }
      }
    } else {
      for (int idx = tid; idx < kChunk * d_len; idx += 128) {
        const int r = idx / d_len, d = idx % d_len;
        float v = 0.0f;
        if (r < valid) {
          const int e = e_base + r;
          const int orig_t = Multi ? (t_start + e / steps) : (t_start + e);
          const int step = Multi ? (e % steps) : 0;
          const int64_t v_off = Multi
              ? (int64_t(steps + 1) * k_heads * kDk + int64_t(vh * steps + step) * dv + dv0 + d)
              : (int64_t(2) * k_heads * kDk + int64_t(vh) * dv + dv0 + d);
          v = bf(qkv[int64_t(orig_t) * ld + v_off]) * sBeta[r];
        }
        u1.smT[d][r] = to_bf(v);
      }
    }
    __syncthreads();
    const int m0 = warp * 16;
    for (int d_blk = 0; d_blk < d_len; d_blk += 64) {
      const int n_tiles = min(8, (d_len - d_blk) / 8);
      float acc[8][4];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int k0 = ks * 16 + 2 * tq;
        const uint32_t a[4] = {
            *reinterpret_cast<const uint32_t*>(&smMat[m0 + gq][k0]),
            *reinterpret_cast<const uint32_t*>(&smMat[m0 + gq + 8][k0]),
            *reinterpret_cast<const uint32_t*>(&smMat[m0 + gq][k0 + 8]),
            *reinterpret_cast<const uint32_t*>(&smMat[m0 + gq + 8][k0 + 8]),
        };
        for (int nt = 0; nt < n_tiles; ++nt) {
          const int nr = d_blk + nt * 8 + gq;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&u1.smT[nr][k0]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&u1.smT[nr][k0 + 8]);
          gdn_mma_bf16(acc[nt], a, b0, b1);
        }
      }
      const int r0 = m0 + gq, r1 = m0 + gq + 8;
      for (int nt = 0; nt < n_tiles; ++nt) {
        const int c0 = dv0 + d_blk + nt * 8 + 2 * tq;
        *reinterpret_cast<uint32_t*>(u_out + r0 * dv + c0) = pack_bf2(acc[nt][0], acc[nt][1]);
        *reinterpret_cast<uint32_t*>(u_out + r1 * dv + c0) = pack_bf2(acc[nt][2], acc[nt][3]);
      }
    }
    __syncthreads();
  }
}

// Kernel 2: Inter-chunk recurrent state scan over a strip of chunks using BF16 Tensor-Core MMAs
// while holding S[128, 32] in FP32 registers (aligned directly with MMA output fragments!).
// Grid: (v_heads, dv / 32), Block: 128 (4 warps).
template <bool Multi = false>
__global__ void __launch_bounds__(128) gdn_chunk_scan_kernel(
    const int32_t* __restrict__ seq_start, const int32_t* __restrict__ slots, int chunk0, int strip_chunks,
    int v_heads, int dv, const uint16_t* __restrict__ ws_W, const uint16_t* __restrict__ ws_U,
    const uint16_t* __restrict__ ws_Qdec, const uint16_t* __restrict__ ws_Kdec, const uint16_t* __restrict__ ws_Attn,
    const float* __restrict__ ws_Decay, float* __restrict__ state, uint16_t* __restrict__ out, int updates = 1) {
  constexpr int kStrD = 136;
  constexpr int kStrC = 72;
  constexpr int kStrV = 40;
  __shared__ union {
    uint16_t smA[kChunk][kStrD];    // 17,408 B (W or Q_dec [64, 128])
    uint16_t smKT[kDk][kStrC];      // 18,432 B (K_dec^T [128, 64])
    float smSt[32][33];             //  4,224 B (coalesced state load/store)
  } uA;
  __shared__ union {
    uint16_t smST[kSlice][kStrD];   //  8,704 B (bf16(S)^T [32, 128])
    uint16_t smVT[kSlice][kStrC];   //  4,608 B (bf16(V_new)^T [32, 64])
  } uB;
  __shared__ uint16_t smAttn[kChunk][kStrC];  // 9,216 B
  __shared__ uint16_t smU[kChunk][kStrV];     // 5,120 B (U and V_new [64, 32])

  const int vh = blockIdx.x;
  const int slice = blockIdx.y;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gq = lane >> 2;
  const int tq = lane & 3;
  const int t_start = seq_start[0];
  const int t_end = seq_start[1];
  const int steps = Multi ? updates : 1;
  const int n_steps = Multi ? (t_end - t_start) * steps : (t_end - t_start);
  float* st = state + (int64_t(slots[0]) * v_heads + vh) * kDk * dv;

  // State S[128, 32] in FP32 registers, aligned to MMA output layout:
  // warp w owns rows 32*w .. 32*w+31 (2 m16 tiles: mt=0,1), all 4 n8 tiles (32 cols).
  float S[2][4][4];
  {
    const int col_c = slice * kSlice + lane;
#pragma unroll
    for (int w_blk = 0; w_blk < 4; ++w_blk) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int rl = i * 4 + warp;
        uA.smSt[rl][lane] = st[int64_t(w_blk * 32 + rl) * dv + col_c];
      }
      __syncthreads();
      if (warp == w_blk) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          const int r0 = mt * 16 + gq;
          const int r1 = r0 + 8;
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const int c0 = nt * 8 + 2 * tq;
            S[mt][nt][0] = uA.smSt[r0][c0];
            S[mt][nt][1] = uA.smSt[r0][c0 + 1];
            S[mt][nt][2] = uA.smSt[r1][c0];
            S[mt][nt][3] = uA.smSt[r1][c0 + 1];
          }
        }
      }
      __syncthreads();
    }
  }

  for (int c_loc = 0; c_loc < strip_chunks; ++c_loc) {
    const int64_t ch_idx = int64_t(c_loc) * v_heads + vh;
    const int e_base = (chunk0 + c_loc) * kChunk;
    const int valid = max(0, min(kChunk, n_steps - e_base));

    // 1. Pack FP32 S[128, 32] into uB.smST[32, 128] (BF16 transposed).
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const int r0 = warp * 32 + mt * 16 + gq;
      const int r1 = r0 + 8;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int c0 = nt * 8 + 2 * tq;
        uB.smST[c0][r0] = to_bf(S[mt][nt][0]);
        uB.smST[c0 + 1][r0] = to_bf(S[mt][nt][1]);
        uB.smST[c0][r1] = to_bf(S[mt][nt][2]);
        uB.smST[c0 + 1][r1] = to_bf(S[mt][nt][3]);
      }
    }

    // Load W[64, 128] into uA.smA and U[64, 32] into smU.
    const uint16_t* wp = ws_W + ch_idx * kChunk * kDk;
    for (int idx = tid; idx < kChunk * (kDk / 8); idx += 128) {
      const int r = idx >> 4, c8 = idx & 15;
      *reinterpret_cast<uint4*>(&uA.smA[r][c8 * 8]) = *reinterpret_cast<const uint4*>(wp + r * kDk + c8 * 8);
    }
    const uint16_t* up = ws_U + ch_idx * kChunk * dv + slice * kSlice;
    for (int idx = tid; idx < kChunk * 4; idx += 128) {
      const int r = idx >> 2, c8 = idx & 3;
      *reinterpret_cast<uint4*>(&smU[r][c8 * 8]) = *reinterpret_cast<const uint4*>(up + r * dv + c8 * 8);
    }
    __syncthreads();

    // 2. MMA #1: V_new[64, 32] = U - W @ S -> overwrite smU[64, 32] (BF16).
    const int m0 = warp * 16;
    {
      float ws_acc[4][4];
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) ws_acc[nt][0] = ws_acc[nt][1] = ws_acc[nt][2] = ws_acc[nt][3] = 0.0f;
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        const int k0 = ks * 16 + 2 * tq;
        const uint32_t a[4] = {
            *reinterpret_cast<const uint32_t*>(&uA.smA[m0 + gq][k0]),
            *reinterpret_cast<const uint32_t*>(&uA.smA[m0 + gq + 8][k0]),
            *reinterpret_cast<const uint32_t*>(&uA.smA[m0 + gq][k0 + 8]),
            *reinterpret_cast<const uint32_t*>(&uA.smA[m0 + gq + 8][k0 + 8]),
        };
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int nr = nt * 8 + gq;
          const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&uB.smST[nr][k0]);
          const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&uB.smST[nr][k0 + 8]);
          gdn_mma_bf16(ws_acc[nt], a, b0, b1);
        }
      }
      const int r0 = m0 + gq, r1 = m0 + gq + 8;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int c0 = nt * 8 + 2 * tq;
        const float u00 = bf(smU[r0][c0]), u01 = bf(smU[r0][c0 + 1]);
        const float u10 = bf(smU[r1][c0]), u11 = bf(smU[r1][c0 + 1]);
        *reinterpret_cast<uint32_t*>(&smU[r0][c0]) = pack_bf2(u00 - ws_acc[nt][0], u01 - ws_acc[nt][1]);
        *reinterpret_cast<uint32_t*>(&smU[r1][c0]) = pack_bf2(u10 - ws_acc[nt][2], u11 - ws_acc[nt][3]);
      }
    }
    __syncthreads();

    // 3. Load Q_dec[kQRows, 128] into uA.smA and Attn[kQRows, 64] into smAttn.
    constexpr int kQRows = Multi ? 32 : kChunk;
    const int r_first = Multi ? ((steps - 1 - (e_base % steps) + steps) % steps) : 0;
    const int q_cnt = Multi ? (valid > r_first ? (1 + (valid - 1 - r_first) / steps) : 0) : valid;
    const uint16_t* qp = ws_Qdec + ch_idx * kQRows * kDk;
    for (int idx = tid; idx < kQRows * (kDk / 8); idx += 128) {
      const int r = idx >> 4, c8 = idx & 15;
      *reinterpret_cast<uint4*>(&uA.smA[r][c8 * 8]) = *reinterpret_cast<const uint4*>(qp + r * kDk + c8 * 8);
    }
    const uint16_t* ap = ws_Attn + ch_idx * kQRows * kChunk;
    for (int idx = tid; idx < kQRows * 8; idx += 128) {
      const int r = idx >> 3, c8 = idx & 7;
      *reinterpret_cast<uint4*>(&smAttn[r][c8 * 8]) = *reinterpret_cast<const uint4*>(ap + r * kChunk + c8 * 8);
    }
    __syncthreads();

    // 4. MMA #2: O_inter[kQRows, 32] = Q_dec @ S -> kept in registers o_acc.
    constexpr int kQNt = Multi ? 2 : 4;
    const int q_m0 = Multi ? ((warp >> 1) * 16) : m0;
    const int q_nt0 = Multi ? ((warp & 1) * 2) : 0;
    float o_acc[kQNt][4];
#pragma unroll
    for (int nt = 0; nt < kQNt; ++nt) o_acc[nt][0] = o_acc[nt][1] = o_acc[nt][2] = o_acc[nt][3] = 0.0f;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const int k0 = ks * 16 + 2 * tq;
      const uint32_t a[4] = {
          *reinterpret_cast<const uint32_t*>(&uA.smA[q_m0 + gq][k0]),
          *reinterpret_cast<const uint32_t*>(&uA.smA[q_m0 + gq + 8][k0]),
          *reinterpret_cast<const uint32_t*>(&uA.smA[q_m0 + gq][k0 + 8]),
          *reinterpret_cast<const uint32_t*>(&uA.smA[q_m0 + gq + 8][k0 + 8]),
      };
#pragma unroll
      for (int nt = 0; nt < kQNt; ++nt) {
        const int nr = (q_nt0 + nt) * 8 + gq;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&uB.smST[nr][k0]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&uB.smST[nr][k0 + 8]);
        gdn_mma_bf16(o_acc[nt], a, b0, b1);
      }
    }
    __syncthreads();  // uB.smST and uA.smA done

    // 5. Transpose V_new from smU[64, 32] into uB.smVT[32, 64] & load K_dec transposed into uA.smKT[128, 64].
    for (int idx = tid; idx < kChunk * kSlice; idx += 128) {
      const int r = idx >> 5, c = idx & 31;
      uB.smVT[c][r] = smU[r][c];
    }
    const uint16_t* kp = ws_Kdec + ch_idx * kChunk * kDk;
    for (int idx = tid; idx < kChunk * (kDk / 2); idx += 128) {
      const int r = idx >> 6, d2 = (idx & 63) * 2;
      const uint32_t pair = *reinterpret_cast<const uint32_t*>(kp + r * kDk + d2);
      uA.smKT[d2][r] = uint16_t(pair);
      uA.smKT[d2 + 1][r] = uint16_t(pair >> 16);
    }
    __syncthreads();

    // 6. MMA #3: O += Attn[kQRows, 64] @ V_new[64, 32], then write out[t, vh, slice].
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int k0 = ks * 16 + 2 * tq;
      const uint32_t a[4] = {
          *reinterpret_cast<const uint32_t*>(&smAttn[q_m0 + gq][k0]),
          *reinterpret_cast<const uint32_t*>(&smAttn[q_m0 + gq + 8][k0]),
          *reinterpret_cast<const uint32_t*>(&smAttn[q_m0 + gq][k0 + 8]),
          *reinterpret_cast<const uint32_t*>(&smAttn[q_m0 + gq + 8][k0 + 8]),
      };
#pragma unroll
      for (int nt = 0; nt < kQNt; ++nt) {
        const int nr = (q_nt0 + nt) * 8 + gq;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&uB.smVT[nr][k0]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&uB.smVT[nr][k0 + 8]);
        gdn_mma_bf16(o_acc[nt], a, b0, b1);
      }
    }
    const int r0 = q_m0 + gq, r1 = q_m0 + gq + 8;
    const bool w0 = r0 < q_cnt;
    const bool w1 = r1 < q_cnt;
    const int ot0 = Multi ? (t_start + (e_base + r_first + r0 * steps) / steps) : (t_start + e_base + r0);
    const int ot1 = Multi ? (t_start + (e_base + r_first + r1 * steps) / steps) : (t_start + e_base + r1);
#pragma unroll
    for (int nt = 0; nt < kQNt; ++nt) {
      const int j = slice * kSlice + (q_nt0 + nt) * 8 + 2 * tq;
      if (w0) {
        *reinterpret_cast<uint32_t*>(out + (int64_t(ot0) * v_heads + vh) * dv + j) =
            pack_bf2(o_acc[nt][0], o_acc[nt][1]);
      }
      if (w1) {
        *reinterpret_cast<uint32_t*>(out + (int64_t(ot1) * v_heads + vh) * dv + j) =
            pack_bf2(o_acc[nt][2], o_acc[nt][3]);
      }
    }

    // 7. MMA #4: S[128, 32] = S * chunk_decay + K_dec^T[128, 64] @ V_new[64, 32] (FP32 directly in S registers!).
    const float dec = ws_Decay[ch_idx];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) S[mt][nt][e] *= dec;

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int k0 = ks * 16 + 2 * tq;
      uint32_t a[2][4];
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const int mr = warp * 32 + mt * 16;
        a[mt][0] = *reinterpret_cast<const uint32_t*>(&uA.smKT[mr + gq][k0]);
        a[mt][1] = *reinterpret_cast<const uint32_t*>(&uA.smKT[mr + gq + 8][k0]);
        a[mt][2] = *reinterpret_cast<const uint32_t*>(&uA.smKT[mr + gq][k0 + 8]);
        a[mt][3] = *reinterpret_cast<const uint32_t*>(&uA.smKT[mr + gq + 8][k0 + 8]);
      }
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int nr = nt * 8 + gq;
        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&uB.smVT[nr][k0]);
        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&uB.smVT[nr][k0 + 8]);
        gdn_mma_bf16(S[0][nt], a[0], b0, b1);
        gdn_mma_bf16(S[1][nt], a[1], b0, b1);
      }
    }
    __syncthreads();
  }

  // Write final FP32 state S[128, 32] coalesced back to global memory via uA.smSt.
  {
    const int col_c = slice * kSlice + lane;
#pragma unroll
    for (int w_blk = 0; w_blk < 4; ++w_blk) {
      if (warp == w_blk) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          const int r0 = mt * 16 + gq;
          const int r1 = r0 + 8;
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) {
            const int c0 = nt * 8 + 2 * tq;
            uA.smSt[r0][c0] = S[mt][nt][0];
            uA.smSt[r0][c0 + 1] = S[mt][nt][1];
            uA.smSt[r1][c0] = S[mt][nt][2];
            uA.smSt[r1][c0 + 1] = S[mt][nt][3];
          }
        }
      }
      __syncthreads();
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int rl = i * 4 + warp;
        st[int64_t(w_blk * 32 + rl) * dv + col_c] = uA.smSt[rl][lane];
      }
      __syncthreads();
    }
  }
}

struct ChunkWsSizes {
  size_t W, U, Q, K, A, D, total;
};

ChunkWsSizes chunk_ws_sizes(int strip, int v_heads, int dv, bool multi) {
  auto align256 = [](size_t b) { return (b + 255) & ~size_t(255); };
  const size_t nch = size_t(strip) * size_t(v_heads);
  const size_t q_rows = multi ? 32 : kChunk;
  ChunkWsSizes z{};
  z.W = align256(nch * kChunk * kDk * 2);
  z.U = align256(nch * kChunk * dv * 2);
  z.Q = align256(nch * q_rows * kDk * 2);
  z.K = align256(nch * kChunk * kDk * 2);
  z.A = align256(nch * q_rows * kChunk * 2);
  z.D = align256(nch * sizeof(float));
  z.total = z.W + z.U + z.Q + z.K + z.A + z.D;
  return z;
}

int strip_chunks_for(int n_steps, int v_heads, int dv, bool multi) {
  const int total_chunks = (n_steps + kChunk - 1) / kChunk;
  const size_t ws_per_chunk = chunk_ws_sizes(1, v_heads, dv, multi).total;
  // Include the live QKV + output working set touched alongside the strip workspace so the scan kernel stays L2-hot.
  const size_t io_per_chunk = size_t(v_heads) * size_t(dv) * kChunk * (multi ? 4 : 2);
  const size_t l2_per_chunk = ws_per_chunk + io_per_chunk;
  const size_t budget = max(size_t(16) << 20, size_t(gpu_l2_bytes()) * 3 / 4);
  int cap = int(budget / max(size_t(1), l2_per_chunk));
  if (cap >= 8) cap = (cap / 4) * 4;
  cap = max(4, min(64, cap));
  return total_chunks < cap ? total_chunks : cap;
}

template <bool Multi = false>
cudaError_t launch_gdn_chunked_prefill(const uint16_t* qkv, const float* g, const float* beta,
                                       const int32_t* seq_start, const int32_t* slots, int tokens, int k_heads,
                                       int v_heads, int dv, float* state, uint16_t* out, void* workspace,
                                       size_t workspace_bytes, cudaStream_t stream, int updates = 1) {
  const int n_steps = Multi ? tokens * updates : tokens;
  const int total_chunks = (n_steps + kChunk - 1) / kChunk;
  int strip = strip_chunks_for(n_steps, v_heads, dv, Multi);
  ChunkWsSizes z = chunk_ws_sizes(strip, v_heads, dv, Multi);
  while (strip > 1 && z.total > workspace_bytes) {
    strip /= 2;
    z = chunk_ws_sizes(strip, v_heads, dv, Multi);
  }
  if (workspace_bytes < z.total) return cudaErrorInvalidValue;
  auto* base = static_cast<uint8_t*>(workspace);
  auto* ws_W = reinterpret_cast<uint16_t*>(base);
  auto* ws_U = reinterpret_cast<uint16_t*>(base + z.W);
  auto* ws_Q = reinterpret_cast<uint16_t*>(base + z.W + z.U);
  auto* ws_K = reinterpret_cast<uint16_t*>(base + z.W + z.U + z.Q);
  auto* ws_A = reinterpret_cast<uint16_t*>(base + z.W + z.U + z.Q + z.K);
  auto* ws_D = reinterpret_cast<float*>(base + z.W + z.U + z.Q + z.K + z.A);

  for (int c0 = 0; c0 < total_chunks; c0 += strip) {
    const int n_cur = (total_chunks - c0) < strip ? (total_chunks - c0) : strip;
    gdn_chunk_wy_kernel<Multi><<<dim3(unsigned(n_cur), unsigned(v_heads)), 128, 0, stream>>>(
        qkv, g, beta, seq_start, c0, k_heads, v_heads, dv, ws_W, ws_U, ws_Q, ws_K, ws_A, ws_D, updates);
    gdn_chunk_scan_kernel<Multi><<<dim3(unsigned(v_heads), unsigned(dv / kSlice)), 128, 0, stream>>>(
        seq_start, slots, c0, n_cur, v_heads, dv, ws_W, ws_U, ws_Q, ws_K, ws_A, ws_D, state, out, updates);
  }
  return cudaGetLastError();
}

}  // namespace
}  // namespace blaze

extern "C" size_t blz_gdn_prefill_workspace_bytes_ex(int max_tokens, int v_heads, int dv, int updates) {
  if (updates < 1) updates = 1;
  const int64_t n_steps = int64_t(max_tokens) * updates;
  if (n_steps < blaze::kChunk || v_heads <= 0 || dv <= 0 || dv > 256 || dv % blaze::kSlice != 0) return 0;
  const bool multi = updates > 1;
  return blaze::chunk_ws_sizes(blaze::strip_chunks_for(int(n_steps), v_heads, dv, multi), v_heads, dv, multi).total;
}

extern "C" size_t blz_gdn_prefill_workspace_bytes(int max_tokens, int v_heads, int dv) {
  return blz_gdn_prefill_workspace_bytes_ex(max_tokens, v_heads, dv, 1);
}

extern "C" cudaError_t blz_gdn_recurrent_ws(const uint16_t* qkv, const float* g, const float* beta,
                                            const int32_t* seq_start, const int32_t* slots, int seqs, int tokens,
                                            int k_heads, int v_heads, int dk, int dv, float* state, uint16_t* out,
                                            int write_state, void* workspace, size_t workspace_bytes,
                                            cudaStream_t stream) {
  if (seqs == 0) return cudaSuccess;
  if (dk != blaze::kDk || dv % blaze::kSlice || v_heads % k_heads) return cudaErrorInvalidValue;
  if (write_state && seqs == 1 && tokens >= blaze::kChunk && dv <= 256 && workspace != nullptr) {
    return blaze::launch_gdn_chunked_prefill<false>(qkv, g, beta, seq_start, slots, tokens, k_heads, v_heads, dv, state, out,
                                                    workspace, workspace_bytes, stream, 1);
  }
  const dim3 grid(unsigned(seqs), unsigned(v_heads), unsigned(dv / blaze::kSlice));
  blaze::gdn_recurrent_kernel<false><<<grid, 128, 0, stream>>>(qkv, g, beta, seq_start, slots, k_heads, v_heads, dv, state,
                                                        out, write_state);
  return cudaGetLastError();
}

extern "C" cudaError_t blz_gdn_recurrent_ex(const uint16_t* qkv, const float* g, const float* beta,
                                            const int32_t* seq_start, const int32_t* slots, int seqs, int tokens,
                                            int k_heads, int v_heads, int dk, int dv, float* state, uint16_t* out,
                                            int write_state, cudaStream_t stream) {
  return blz_gdn_recurrent_ws(qkv, g, beta, seq_start, slots, seqs, tokens, k_heads, v_heads, dk, dv, state, out,
                              write_state, nullptr, 0, stream);
}

extern "C" cudaError_t blz_gdn_recurrent(const uint16_t* qkv, const float* g, const float* beta,
                                         const int32_t* seq_start, const int32_t* slots, int seqs, int tokens,
                                         int k_heads, int v_heads, int dk, int dv, float* state, uint16_t* out,
                                         cudaStream_t stream) {
  return blz_gdn_recurrent_ex(qkv, g, beta, seq_start, slots, seqs, tokens, k_heads, v_heads, dk, dv, state, out, 1,
                              stream);
}

extern "C" cudaError_t blz_gdn_recurrent_commit_batch_ex(const uint16_t* const* qkv_ptrs, const float* const* g_ptrs,
                                                         const float* const* beta_ptrs, float* const* state_ptrs,
                                                         int layers, const int32_t* meta, int k_heads, int v_heads,
                                                         int dk, int dv, int updates, cudaStream_t stream) {
  if (layers == 0) return cudaSuccess;
  if (dk != blaze::kDk || dv % blaze::kSlice || v_heads % k_heads || updates < 1) return cudaErrorInvalidValue;
  const dim3 grid(unsigned(layers), unsigned(v_heads), unsigned(dv / blaze::kSlice));
  if (updates == 1) {
    blaze::gdn_recurrent_commit_batch_kernel<false><<<grid, 128, 0, stream>>>(
        qkv_ptrs, g_ptrs, beta_ptrs, state_ptrs, meta, k_heads, v_heads, dv, 1);
  } else {
    blaze::gdn_recurrent_commit_batch_kernel<true><<<grid, 128, 0, stream>>>(
        qkv_ptrs, g_ptrs, beta_ptrs, state_ptrs, meta, k_heads, v_heads, dv, updates);
  }
  return cudaGetLastError();
}

extern "C" cudaError_t blz_gdn_recurrent_commit_batch(const uint16_t* const* qkv_ptrs, const float* const* g_ptrs,
                                                      const float* const* beta_ptrs, float* const* state_ptrs,
                                                      int layers, const int32_t* meta, int k_heads, int v_heads, int dk,
                                                      int dv, cudaStream_t stream) {
  return blz_gdn_recurrent_commit_batch_ex(qkv_ptrs, g_ptrs, beta_ptrs, state_ptrs, layers, meta, k_heads, v_heads, dk,
                                           dv, 1, stream);
}

extern "C" cudaError_t blz_gdn_multi_update_ws(const uint16_t* qkv, const float* g, const float* beta,
    const int32_t* starts, const int32_t* slots, int seqs, int tokens, int kh, int vh, int dk, int dv, int updates,
    float* state, uint16_t* out, int commit, void* workspace, size_t workspace_bytes, cudaStream_t stream) {
  if (seqs == 0) return cudaSuccess;
  if (dk != blaze::kDk || dv <= 0 || dv % blaze::kSlice || kh <= 0 || vh <= 0 || vh % kh || updates < 1)
    return cudaErrorInvalidValue;
  if (commit && seqs == 1 && tokens > 0 && int64_t(tokens) * updates >= blaze::kChunk && dv <= 256 &&
      workspace != nullptr) {
    return blaze::launch_gdn_chunked_prefill<true>(qkv, g, beta, starts, slots, tokens, kh, vh, dv, state, out,
                                                   workspace, workspace_bytes, stream, updates);
  }
  const dim3 grid(unsigned(seqs), unsigned(vh), unsigned(dv / blaze::kSlice));
  blaze::gdn_recurrent_kernel<true><<<grid, 128, 0, stream>>>(qkv, g, beta, starts, slots, kh, vh, dv,
                                                             state, out, commit, updates);
  return cudaGetLastError();
}

extern "C" cudaError_t blz_gdn_multi_update(const uint16_t* qkv, const float* g, const float* beta,
    const int32_t* starts, const int32_t* slots, int seqs, int kh, int vh, int dk, int dv, int updates,
    float* state, uint16_t* out, int commit, cudaStream_t stream) {
  return blz_gdn_multi_update_ws(qkv, g, beta, starts, slots, seqs, 0, kh, vh, dk, dv, updates, state, out, commit,
                                 nullptr, 0, stream);
}
