#pragma once

#include <math_constants.h>

#include "blaze/nvfp4.h"
#include "fa_tile.cuh"

namespace blaze::fa {

__device__ inline float warp_sum(float x) {
    for (int shift = 16; shift; shift /= 2) x += __shfl_xor_sync(0xffffffff, x, shift);
    return x;
}

constexpr int kPromptQueries = 32;
constexpr int kPromptKeys = 32;

template<int HeadDim, bool Packed, int Group, bool Indexed>
__global__ void window_prefill(const __nv_bfloat16* q, const uint8_t* keys, const uint8_t* values,
        const uint8_t* ks, const uint8_t* vs, const __nv_bfloat16* relative, float* scratch, int heads,
        int kv_heads, int capacity, int window, int start, int extent, int span, int rows, float scale,
        const int* slots) {
    static_assert(HeadDim == 128);
    constexpr int kLeading = HeadDim + 8;
    constexpr int kGroups = HeadDim / blaze::kNvfp4Block;
    constexpr int kRawBytes = HeadDim / 2;
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int q_warp = warp / Group;
    const int g_warp = Group == 1 ? 0 : warp % Group;
    const int head = Group == 1 ? blockIdx.x : blockIdx.x * Group + g_warp;
    const int kv_head = head / (heads / kv_heads);
    const int query_base = blockIdx.z * kPromptQueries;
    const int active = min(kPromptQueries, rows - query_base);
    const int first_pos = start + query_base;
    const int first = max(0, first_pos + 1 - window) + blockIdx.y * span;
    const int end = min(first + span, first_pos + active);

    __align__(32) __shared__ __half q_tile[Group][kPromptQueries][kLeading];
    __align__(32) __shared__ __half kv_tile[2][kPromptKeys][kLeading];
    __align__(16) __shared__ uint8_t raw[2][kPromptKeys][Packed ? kRawBytes : 1];
    __align__(8) __shared__ uint8_t scales[2][kPromptKeys][Packed ? kGroups : 1];

    const float q_inv_sqrt = rsqrtf(float(HeadDim));
    for (int i = lane; i < 16 * HeadDim; i += 32) {
        const int r = q_warp * 16 + i / HeadDim, col = i % HeadDim;
        q_tile[g_warp][r][col] = r < active
            ? __float2half(__bfloat162float(q[(size_t(query_base + r) * heads + head) * HeadDim + col]) * q_inv_sqrt)
            : __float2half(0.0f);
    }

    const auto queue_packed = [&](int base) {
        constexpr int kChunks = kRawBytes / 16;
        for (int i = threadIdx.x; i < 2 * kPromptKeys * kChunks; i += blockDim.x) {
            const int side = i / (kPromptKeys * kChunks);
            const int row = (i / kChunks) % kPromptKeys;
            const int off = (i % kChunks) * 16;
            const bool valid = base + row < end;
            const size_t slot = valid ? size_t(Indexed ? slots[base + row] : (base + row) % capacity) * kv_heads + kv_head : 0;
            cp16(&raw[side][row][off], (side ? values : keys) + slot * kRawBytes + off, valid);
            if (off == 0) {
                *reinterpret_cast<uint64_t*>(scales[side][row]) = valid
                    ? *reinterpret_cast<const uint64_t*>((side ? vs : ks) + slot * kGroups) : 0;
            }
        }
        cp_commit();
    };
    if constexpr (Packed) {
        if (first < end) queue_packed(first);
    }
    __syncthreads();

    const int row0 = lane / 4, row1 = row0 + 8, col2 = (lane % 4) * 2;
    const int q_off = q_warp * 16;
    const int max_win_start = max(0, first_pos + active - window);
    float maxima[2] = {-CUDART_INF_F, -CUDART_INF_F};
    float masses[2] = {};
    float numerators[HeadDim / 8][4] = {};
    for (int base = first; base < end; base += kPromptKeys) {
        if constexpr (Packed) {
            cp_wait<0>();
            __syncthreads();
            for (int i = threadIdx.x; i < 2 * kPromptKeys * kGroups; i += blockDim.x) {
                const int side = i / (kPromptKeys * kGroups);
                const int row = (i / kGroups) % kPromptKeys;
                const int group = i % kGroups;
                dequant_block(raw[side][row] + group * 8, scales[side][row][group],
                              &kv_tile[side][row][group * blaze::kNvfp4Block], scale);
            }
        } else {
            for (int i = threadIdx.x; i < 2 * kPromptKeys * HeadDim; i += blockDim.x) {
                const int side = i / (kPromptKeys * HeadDim);
                const int row = (i / HeadDim) % kPromptKeys;
                const int col = i % HeadDim;
                const auto* data = reinterpret_cast<const __nv_bfloat16*>(side ? values : keys);
                const bool valid = base + row < end;
                const size_t slot = valid ? size_t(Indexed ? slots[base + row] : (base + row) % capacity) * kv_heads + kv_head : 0;
                kv_tile[side][row][col] = __float2half(valid ? __bfloat162float(data[slot * HeadDim + col]) : 0.0f);
            }
        }
        __syncthreads();
        if constexpr (Packed) {
            if (base + kPromptKeys < end) queue_packed(base + kPromptKeys);
        }

        float scores[kPromptKeys / 8][4] = {};
        const auto* qt = &q_tile[g_warp][q_off][0];
        const auto* kt = &kv_tile[0][0][0];
#pragma unroll
        for (int k = 0; k < HeadDim; k += 16) {
            uint32_t a[4];
            ldsm4(a, qt + (lane & 15) * kLeading + k + (lane >> 4) * 8);
#pragma unroll
            for (int n = 0; n < kPromptKeys; n += 16) {
                uint32_t b[4];
                ldsm4(b, kt + (n + (lane & 7) + ((lane >> 4) << 3)) * kLeading + k + ((lane >> 3) & 1) * 8);
                mma_f16(scores[n / 8], a, b[0], b[1]);
                mma_f16(scores[n / 8 + 1], a, b[2], b[3]);
            }
        }

        const bool need_rel = relative != nullptr && (first_pos < base + kPromptKeys - 1 + extent);
        const bool need_mask = (base < max_win_start) || (base + kPromptKeys - 1 > first_pos) || (q_off + 16 > active);
        float peaks[2] = {-CUDART_INF_F, -CUDART_INF_F};
        if (!need_mask && !need_rel) {
#pragma unroll
            for (int tile = 0; tile < kPromptKeys / 8; ++tile) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    peaks[j / 2] = fmaxf(peaks[j / 2], scores[tile][j]);
                }
            }
        } else {
#pragma unroll
            for (int tile = 0; tile < kPromptKeys / 8; ++tile) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int row = q_off + (j < 2 ? row0 : row1);
                    const int key = base + tile * 8 + col2 + (j & 1);
                    const int distance = first_pos + row - key;
                    const bool visible = row < active && key < end && distance >= 0 && distance < window;
                    const float bias = visible && need_rel && distance < extent
                        ? __bfloat162float(relative[(size_t(query_base + row) * heads + head) * extent + distance]) : 0.0f;
                    const float score = visible ? scores[tile][j] + bias : -CUDART_INF_F;
                    scores[tile][j] = score;
                    peaks[j / 2] = fmaxf(peaks[j / 2], score);
                }
            }
        }
        float keep[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            peaks[r] = fmaxf(peaks[r], __shfl_xor_sync(0xffffffffu, peaks[r], 1));
            peaks[r] = fmaxf(peaks[r], __shfl_xor_sync(0xffffffffu, peaks[r], 2));
            const float next = fmaxf(maxima[r], peaks[r]);
            keep[r] = next == -CUDART_INF_F ? 0.0f : __expf(maxima[r] - next);
            maxima[r] = next;
        }
#pragma unroll
        for (int tile = 0; tile < HeadDim / 8; ++tile) {
            numerators[tile][0] *= keep[0], numerators[tile][1] *= keep[0];
            numerators[tile][2] *= keep[1], numerators[tile][3] *= keep[1];
        }
        float sums[2] = {};
        const auto* vt = &kv_tile[1][0][0];
#pragma unroll
        for (int k = 0; k < kPromptKeys / 16; ++k) {
            uint32_t p[4];
#pragma unroll
            for (int tile = 0; tile < 2; ++tile) {
                const auto& s = scores[2 * k + tile];
                const float ref0 = maxima[0] == -CUDART_INF_F ? 0.0f : maxima[0];
                const float ref1 = maxima[1] == -CUDART_INF_F ? 0.0f : maxima[1];
                const float p0 = __expf(s[0] - ref0), p1 = __expf(s[1] - ref0);
                const float p2 = __expf(s[2] - ref1), p3 = __expf(s[3] - ref1);
                p[2 * tile] = pack_f16(p0, p1);
                p[2 * tile + 1] = pack_f16(p2, p3);
                sums[0] += p0 + p1;
                sums[1] += p2 + p3;
            }
#pragma unroll
            for (int d = 0; d < HeadDim; d += 16) {
                uint32_t b[4];
                ldsm4t(b, vt + (16 * k + (lane & 7) + ((lane >> 3) & 1) * 8) * kLeading + d + (lane >> 4) * 8);
                mma_f16(numerators[d / 8], p, b[0], b[1]);
                mma_f16(numerators[d / 8 + 1], p, b[2], b[3]);
            }
        }
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            sums[r] += __shfl_xor_sync(0xffffffffu, sums[r], 1);
            sums[r] += __shfl_xor_sync(0xffffffffu, sums[r], 2);
            masses[r] = fmaf(masses[r], keep[r], sums[r]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int q_local = q_off + (r == 0 ? row0 : row1);
        if (q_local >= active) continue;
        auto* part = scratch + ((size_t(query_base + q_local) * heads + head) * gridDim.y + blockIdx.y) * (HeadDim + 2);
#pragma unroll
        for (int d = 0; d < HeadDim; d += 8) {
            part[d + col2] = numerators[d / 8][2 * r];
            part[d + col2 + 1] = numerators[d / 8][2 * r + 1];
        }
        if (col2 == 0) {
            part[HeadDim] = maxima[r];
            part[HeadDim + 1] = masses[r];
        }
    }
}

template<int HeadDim, bool Packed, bool Indexed>
cudaError_t launch_window_prefill(const __nv_bfloat16* q, const uint8_t* keys, const uint8_t* values,
        const uint8_t* ks, const uint8_t* vs, const __nv_bfloat16* relative, float* scratch, int heads,
        int kv_heads, int capacity, int window, int start, int extent, int span, int splits, int rows,
        float scale, const int* slots, cudaStream_t stream) {
    const int queries = (rows + kPromptQueries - 1) / kPromptQueries;
    if (heads / kv_heads == 3) {
        window_prefill<HeadDim, Packed, 3, Indexed><<<dim3(kv_heads, splits, queries), 192, 0, stream>>>(
            q, keys, values, ks, vs, relative, scratch, heads, kv_heads, capacity, window, start, extent, span, rows, scale, slots);
    } else {
        window_prefill<HeadDim, Packed, 1, Indexed><<<dim3(heads, splits, queries), 64, 0, stream>>>(
            q, keys, values, ks, vs, relative, scratch, heads, kv_heads, capacity, window, start, extent, span, rows, scale, slots);
    }
    return cudaGetLastError();
}

template<int HeadDim, int MT, bool Packed, bool Indexed>
__global__ void relative_verify_mma(
        const __nv_bfloat16* __restrict__ q, const uint8_t* __restrict__ keys, const uint8_t* __restrict__ values,
        const uint8_t* __restrict__ ks, const uint8_t* __restrict__ vs,
        const __nv_bfloat16* __restrict__ relative, float* __restrict__ scratch,
        int heads, int kv_heads, int capacity, int window, const int* __restrict__ step_position,
        int extent, int rows, int splits, float global_scale, const int* __restrict__ slots) {
    static_assert(HeadDim == 128);
    constexpr int kGqa = 3;
    constexpr int kLeading = HeadDim + 8;
    constexpr int kGroups = HeadDim / blaze::kNvfp4Block;
    constexpr int kRawBytes = HeadDim / 2;
    constexpr int kPosRaw = 2 * (kRawBytes + kGroups);
    constexpr int kStages = 4;
    constexpr int kThreads = 64 * MT;
    constexpr int kQRows = 16 * MT;
    constexpr int kUnits = kPromptKeys * kGroups;
    constexpr int kUnitSteps = (kUnits + kThreads - 1) / kThreads;

    extern __shared__ __align__(16) unsigned char smem[];
    __half* sq = reinterpret_cast<__half*>(smem);
    __half* sk = sq + size_t(kQRows) * kLeading;
    __half* sv = sk + size_t(kPromptKeys) * kLeading;
    uint8_t* ring = reinterpret_cast<uint8_t*>(sv + size_t(kPromptKeys) * kLeading);

    const int kv_head = blockIdx.x;
    const int head0 = kv_head * kGqa;
    const int split = blockIdx.y;
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int q_tile = warp >> 1;
    const int kw = warp & 1;

    const int position = *step_position;
    const int valid_rows = rows * kGqa;
    const int first_vis = max(0, position + 1 - window);
    const int vis_end = position + rows;
    const int all_tiles = max(0, (vis_end - first_vis + kPromptKeys - 1) / kPromptKeys);
    const int per_split = (all_tiles + splits - 1) / splits;
    const int t_begin = min(all_tiles, split * per_split);
    const int t_end = min(all_tiles, t_begin + per_split);

    const float q_scale = (Packed ? global_scale : 1.0f) * rsqrtf(float(HeadDim)) * kLog2e;
    for (int i = threadIdx.x; i < kQRows * HeadDim; i += kThreads) {
        const int r = i / HeadDim, col = i % HeadDim;
        float val = 0.0f;
        if (r < valid_rows) {
            const int tok = r / kGqa;
            const int head = head0 + (r % kGqa);
            val = __bfloat162float(q[(size_t(tok) * heads + head) * HeadDim + col]) * q_scale;
        }
        sq[r * kLeading + col] = __float2half(val);
    }

    const int row0 = lane / 4, row1 = row0 + 8, col2 = (lane % 4) * 2;
    float maxima[2] = {-CUDART_INF_F, -CUDART_INF_F};
    float lrow[2] = {0.0f, 0.0f};
    float numerators[HeadDim / 8][4] = {};

    const auto load_packed = [&](int t) {
        if (t < t_end) {
            constexpr int kChunks = kRawBytes / 16;
            uint8_t* st = ring + (t % kStages) * (kPromptKeys * kPosRaw);
            for (int i = threadIdx.x; i < 2 * kPromptKeys * kChunks; i += kThreads) {
                const int side = i / (kPromptKeys * kChunks);
                const int pos = (i / kChunks) % kPromptKeys;
                const int off = (i % kChunks) * 16;
                const int p = first_vis + t * kPromptKeys + pos;
                const bool ok = p < vis_end;
                const size_t slot = ok ? size_t(Indexed ? slots[p] : p % capacity) * kv_heads + kv_head : 0;
                cp16(st + side * (kPromptKeys * kRawBytes) + pos * kRawBytes + off,
                     (side ? values : keys) + slot * kRawBytes + off, ok);
                if (off == 0) {
                    *reinterpret_cast<uint64_t*>(st + 2 * kPromptKeys * kRawBytes + side * (kPromptKeys * kGroups) + pos * kGroups) =
                        ok ? *reinterpret_cast<const uint64_t*>((side ? vs : ks) + slot * kGroups) : 0;
                }
            }
        }
        cp_commit();
    };

    const auto dequant_unit = [&](int t, bool v_side, int step) {
        const int u = int(threadIdx.x) + kThreads * step;
        if (kUnits % kThreads != 0 && u >= kUnits) return;
        const int pos = u / kGroups;
        const int blk = u % kGroups;
        const uint8_t* st = ring + (t % kStages) * (kPromptKeys * kPosRaw);
        const uint8_t* codes = st + (v_side ? kPromptKeys * kRawBytes : 0) + pos * kRawBytes + blk * 8;
        const uint8_t sc = st[2 * kPromptKeys * kRawBytes + (v_side ? kPromptKeys * kGroups : 0) + pos * kGroups + blk];
        dequant_block(codes, sc, (v_side ? sv : sk) + pos * kLeading + blk * blaze::kNvfp4Block);
    };

    if constexpr (Packed) {
        for (int s = 0; s < kStages - 1; ++s) load_packed(t_begin + s);
        cp_wait<kStages - 2>();
        __syncthreads();
        if (t_begin < t_end) {
#pragma unroll
            for (int i = 0; i < kUnitSteps; ++i) dequant_unit(t_begin, false, i);
        }
    } else {
        __syncthreads();
    }
    __syncthreads();

    const int max_lo = max(0, vis_end - window);
    const int k_off = kw * 16;
    const __half* qt = sq + q_tile * 16 * kLeading;
    const __half* kt = sk + k_off * kLeading;
    const __half* vt = sv + k_off * kLeading;

    for (int t = t_begin; t < t_end; ++t) {
        const bool more = t + 1 < t_end;
        if constexpr (Packed) {
            load_packed(t + kStages - 1);
        } else {
            for (int i = threadIdx.x; i < 2 * kPromptKeys * HeadDim; i += kThreads) {
                const int side = i / (kPromptKeys * HeadDim);
                const int pos = (i / HeadDim) % kPromptKeys;
                const int col = i % HeadDim;
                const int p = first_vis + t * kPromptKeys + pos;
                const bool ok = p < vis_end;
                const size_t slot = ok ? size_t(Indexed ? slots[p] : p % capacity) * kv_heads + kv_head : 0;
                const auto* data = reinterpret_cast<const __nv_bfloat16*>(side ? values : keys);
                (side ? sv : sk)[pos * kLeading + col] = __float2half(ok ? __bfloat162float(data[slot * HeadDim + col]) : 0.0f);
            }
            __syncthreads();
        }

        float sc[2][4] = {};
#pragma unroll
        for (int ks_step = 0; ks_step < HeadDim / 16; ++ks_step) {
            if constexpr (Packed) {
#pragma unroll
                for (int i = 0; i < kUnitSteps; ++i) {
                    if (ks_step == (i * (HeadDim / 16)) / kUnitSteps) dequant_unit(t, true, i);
                }
            }
            uint32_t a[4], b[4];
            ldsm4(a, qt + (lane & 15) * kLeading + ks_step * 16 + (lane >> 4) * 8);
            ldsm4(b, kt + ((lane & 7) + ((lane >> 4) << 3)) * kLeading + ks_step * 16 + ((lane >> 3) & 1) * 8);
            mma_f16(sc[0], a, b[0], b[1]);
            mma_f16(sc[1], a, b[2], b[3]);
        }

        const int p_warp0 = first_vis + t * kPromptKeys + k_off;
        const bool need_mask = (p_warp0 < max_lo) || (p_warp0 + 15 > position) || (q_tile * 16 + 16 > valid_rows);
        const bool need_rel = (relative != nullptr) && (position < p_warp0 + 15 + extent);

        float cm[2] = {-CUDART_INF_F, -CUDART_INF_F};
        if (!need_mask && !need_rel) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                for (int j = 0; j < 4; ++j) cm[j >> 1] = fmaxf(cm[j >> 1], sc[nt][j]);
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int r = q_tile * 16 + (j < 2 ? row0 : row1);
                    const int key = p_warp0 + nt * 8 + col2 + (j & 1);
                    float val = -CUDART_INF_F;
                    if (r < valid_rows) {
                        const int tok = r / kGqa;
                        const int pos_tok = position + tok;
                        const int dist = pos_tok - key;
                        if (dist >= 0 && dist < window) {
                            val = sc[nt][j];
                            if (need_rel && dist < extent) {
                                const int head = head0 + (r % kGqa);
                                val += __bfloat162float(relative[(size_t(tok) * heads + head) * extent + dist]) * kLog2e;
                            }
                        }
                    }
                    sc[nt][j] = val;
                    cm[j >> 1] = fmaxf(cm[j >> 1], val);
                }
            }
        }

        float alpha[2];
        bool grow = false;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            cm[h] = fmaxf(cm[h], __shfl_xor_sync(0xffffffffu, cm[h], 1));
            cm[h] = fmaxf(cm[h], __shfl_xor_sync(0xffffffffu, cm[h], 2));
            alpha[h] = 1.0f;
            if (cm[h] > maxima[h] + kSlack || (maxima[h] == -CUDART_INF_F && cm[h] != -CUDART_INF_F)) {
                alpha[h] = maxima[h] == -CUDART_INF_F ? 0.0f : exp2f(maxima[h] - cm[h]);
                maxima[h] = cm[h];
                grow = true;
            }
        }
        if (__any_sync(0xffffffffu, grow)) {
#pragma unroll
            for (int d = 0; d < HeadDim / 8; ++d) {
                numerators[d][0] *= alpha[0], numerators[d][1] *= alpha[0];
                numerators[d][2] *= alpha[1], numerators[d][3] *= alpha[1];
            }
        }
        const float b0 = maxima[0] == -CUDART_INF_F ? 0.0f : maxima[0];
        const float b1 = maxima[1] == -CUDART_INF_F ? 0.0f : maxima[1];
        float sum[2] = {0.0f, 0.0f};
        uint32_t pa[4];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const float p00 = exp2f(sc[nt][0] - b0), p01 = exp2f(sc[nt][1] - b0);
            const float p10 = exp2f(sc[nt][2] - b1), p11 = exp2f(sc[nt][3] - b1);
            sum[0] += p00 + p01;
            sum[1] += p10 + p11;
            pa[2 * nt + 0] = pack_f16(p00, p01);
            pa[2 * nt + 1] = pack_f16(p10, p11);
        }
        lrow[0] = lrow[0] * alpha[0] + sum[0];
        lrow[1] = lrow[1] * alpha[1] + sum[1];

        if constexpr (Packed) {
            cp_wait<kStages - 2>();
        }
        __syncthreads();

#pragma unroll
        for (int dp = 0; dp < HeadDim / 16; ++dp) {
            if constexpr (Packed) {
                if (more) {
#pragma unroll
                    for (int i = 0; i < kUnitSteps; ++i) {
                        if (dp == (i * (HeadDim / 16)) / kUnitSteps) dequant_unit(t + 1, false, i);
                    }
                }
            }
            uint32_t bb[4];
            ldsm4t(bb, vt + ((lane & 7) + ((lane >> 3) & 1) * 8) * kLeading + dp * 16 + (lane >> 4) * 8);
            mma_f16(numerators[2 * dp], pa, bb[0], bb[1]);
            mma_f16(numerators[2 * dp + 1], pa, bb[2], bb[3]);
        }
        __syncthreads();
    }
    if constexpr (Packed) {
        cp_wait<0>();
    }
    __syncthreads();

#pragma unroll
    for (int h = 0; h < 2; ++h) {
        lrow[h] += __shfl_xor_sync(0xffffffffu, lrow[h], 1);
        lrow[h] += __shfl_xor_sync(0xffffffffu, lrow[h], 2);
    }

    float* mbuf = reinterpret_cast<float*>(sk);
    if (kw == 1) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = q_tile * 16 + (h == 0 ? row0 : row1);
            float* dst = mbuf + r * (HeadDim + 2);
#pragma unroll
            for (int d = 0; d < HeadDim / 8; ++d) {
                dst[d * 8 + col2 + 0] = numerators[d][2 * h + 0];
                dst[d * 8 + col2 + 1] = numerators[d][2 * h + 1];
            }
            if (col2 == 0) {
                dst[HeadDim] = maxima[h];
                dst[HeadDim + 1] = lrow[h];
            }
        }
    }
    __syncthreads();

    if (kw == 0) {
        const float out_scale = Packed ? global_scale : 1.0f;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = q_tile * 16 + (h == 0 ? row0 : row1);
            if (r >= valid_rows) continue;
            const float* src = mbuf + r * (HeadDim + 2);
            const float m0 = maxima[h], l0 = lrow[h];
            const float m1 = src[HeadDim], l1 = src[HeadDim + 1];
            const float m = fmaxf(m0, m1);
            const float f0 = (m == -CUDART_INF_F || m0 == -CUDART_INF_F) ? 0.0f : exp2f(m0 - m);
            const float f1 = (m == -CUDART_INF_F || m1 == -CUDART_INF_F) ? 0.0f : exp2f(m1 - m);
            const int tok = r / kGqa;
            const int head = head0 + (r % kGqa);
            float* out = scratch + ((size_t(tok) * heads + head) * splits + split) * (HeadDim + 2);
#pragma unroll
            for (int d = 0; d < HeadDim / 8; ++d) {
                out[d * 8 + col2 + 0] = (f0 * numerators[d][2 * h + 0] + f1 * src[d * 8 + col2 + 0]) * out_scale;
                out[d * 8 + col2 + 1] = (f0 * numerators[d][2 * h + 1] + f1 * src[d * 8 + col2 + 1]) * out_scale;
            }
            if (col2 == 0) {
                out[HeadDim] = (m == -CUDART_INF_F) ? -CUDART_INF_F : m * 0.6931471805599453f;
                out[HeadDim + 1] = f0 * l0 + f1 * l1;
            }
        }
    }
}

template<int HeadDim, int MT, bool Packed, bool Indexed>
cudaError_t launch_verify_mma_mt(
        const __nv_bfloat16* q, const uint8_t* keys, const uint8_t* values, const uint8_t* ks, const uint8_t* vs,
        const __nv_bfloat16* relative, float* scratch, int heads, int kv_heads, int capacity, int window,
        const int* step_position, int extent, int rows, int splits, float global_scale, const int* slots, cudaStream_t stream) {
    constexpr int kLeading = HeadDim + 8;
    constexpr int kGroups = HeadDim / blaze::kNvfp4Block;
    constexpr int kPosRaw = 2 * (HeadDim / 2 + kGroups);
    const size_t loop_smem = (size_t(16 * MT) + 2 * size_t(kPromptKeys)) * kLeading * sizeof(__half)
        + (Packed ? size_t(4) * kPromptKeys * kPosRaw : 0);
    const size_t merge_smem = size_t(16 * MT) * kLeading * sizeof(__half) + size_t(16 * MT) * (HeadDim + 2) * sizeof(float);
    const size_t smem = max(loop_smem, merge_smem);
    if (smem > 49152) {
        const cudaError_t attr_err = cudaFuncSetAttribute(
            relative_verify_mma<HeadDim, MT, Packed, Indexed>, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem));
        if (attr_err != cudaSuccess) return attr_err;
    }
    relative_verify_mma<HeadDim, MT, Packed, Indexed><<<dim3(kv_heads, splits), 64 * MT, smem, stream>>>(
        q, keys, values, ks, vs, relative, scratch, heads, kv_heads, capacity, window, step_position, extent, rows, splits, global_scale, slots);
    return cudaGetLastError();
}

template<int HeadDim, bool Packed, bool Indexed>
cudaError_t launch_relative_verify_mma(
        const __nv_bfloat16* q, const uint8_t* keys, const uint8_t* values, const uint8_t* ks, const uint8_t* vs,
        const __nv_bfloat16* relative, float* scratch, int heads, int kv_heads, int capacity, int window,
        const int* step_position, int extent, int rows, int splits, float global_scale, const int* slots, cudaStream_t stream) {
    if (rows <= 5) {
        return launch_verify_mma_mt<HeadDim, 1, Packed, Indexed>(
            q, keys, values, ks, vs, relative, scratch, heads, kv_heads, capacity, window, step_position, extent, rows, splits, global_scale, slots, stream);
    }
    if (rows <= 10) {
        return launch_verify_mma_mt<HeadDim, 2, Packed, Indexed>(
            q, keys, values, ks, vs, relative, scratch, heads, kv_heads, capacity, window, step_position, extent, rows, splits, global_scale, slots, stream);
    }
    return launch_verify_mma_mt<HeadDim, 3, Packed, Indexed>(
        q, keys, values, ks, vs, relative, scratch, heads, kv_heads, capacity, window, step_position, extent, rows, splits, global_scale, slots, stream);
}

}  // namespace blaze::fa
