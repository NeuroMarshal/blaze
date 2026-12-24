// Exact W4A16 expert kernels for x86 AVX2 (Zen 2 has no AVX-512 / VNNI), bit-identical to the GPU route.
//
// Per rg16 unit (16 rows x 16 k) and column: each 32-byte code quad q is one YMM whose dword d holds four k of row d
// (low nibbles) and of row 8 + d (high nibbles). vpshufb maps nibbles to c2 bytes; vpmaddubsw multiplies the
// unsigned activation limbs (lo, mid) by the signed c2 and the biased c2 + 12 (unsigned) by the signed hi limb, so
// every product is a byte product with no saturation (pairs stay below 2^13); the four quads are summed in int16
// (below 2^15), vpmaddwd folds pairs to int32, and P = lo + 256 mid + 65536 (hi - 12 sum(hi)) is exact in int32.
// P times the row's block scale S^ is accumulated in int64 with vpmuldq on even and odd dword lanes.

#include <immintrin.h>

#include <algorithm>

#include <cstdlib>
#include <cstring>
#include <new>

#include "blaze/cpu_expert.h"
#include "blaze/moe.h"

namespace blaze::cpu {

void encode_column(const uint16_t* v, int n, ColumnBuffer& buf) {
  buf.emax = expert::a16_emax(v, n);
  for (int b = 0; b < n / 16; ++b) {
    int32_t hs = 0;
    for (int j = 16 * b; j < 16 * b + 16; ++j) {
      const int32_t x = buf.emax < 0 ? 0 : canon::a16_encode(v[j], buf.emax);
      buf.lo[j] = uint8_t(x & 0xFF);
      buf.mid[j] = uint8_t((x >> 8) & 0xFF);
      buf.hi[j] = int8_t(x >> 16);
      hs += buf.hi[j];
    }
    buf.hi_sum[b] = hs;
  }
}

void row_sums_scalar(const uint8_t* matrix, int blocks, int g0, int g1, const Column* cols, int ncols,
                     int64_t* out) {
  for (int g = g0; g < g1; ++g) {
    for (int r = 0; r < 16; ++r) {
      const int row = 16 * g + r;
      for (int c = 0; c < ncols; ++c) {
        int64_t s = 0;
        for (int b = 0; b < blocks; ++b) {
          int32_t p = 0;
          for (int j = 0; j < 16; ++j) {
            const int k = 16 * b + j;
            const int32_t x = int32_t(cols[c].lo[k]) | (int32_t(cols[c].mid[k]) << 8) | (int32_t(cols[c].hi[k]) * 65536);
            p += canon::c2(expert::unit_code(matrix, blocks, row, k)) * x;
          }
          s += int64_t(p) * canon::s_hat(expert::unit_scale(matrix, blocks, row, b));
        }
        out[size_t(row) * ncols + c] = s;
      }
    }
  }
}

namespace {

__attribute__((target("avx2,fma"))) inline __m256i s_hat8(__m128i bytes8) {
  // S^(w) = (e == 0) ? m : (8 + m) << (e - 1), for the low 8 scale bytes.
  const __m256i w = _mm256_cvtepu8_epi32(bytes8);
  const __m256i m = _mm256_and_si256(w, _mm256_set1_epi32(7));
  const __m256i e = _mm256_and_si256(_mm256_srli_epi32(w, 3), _mm256_set1_epi32(15));
  const __m256i normal = _mm256_sllv_epi32(_mm256_add_epi32(m, _mm256_set1_epi32(8)),
                                           _mm256_sub_epi32(e, _mm256_set1_epi32(1)));
  const __m256i is_sub = _mm256_cmpeq_epi32(e, _mm256_setzero_si256());
  return _mm256_blendv_epi8(normal, m, is_sub);
}

// acc += P * S^ in int64: even dword lanes into acc_even (rows 0,2,4,6), odd lanes into acc_odd (rows 1,3,5,7).
__attribute__((target("avx2,fma"))) inline void mac64(__m256i p, __m256i s, __m256i& acc_even, __m256i& acc_odd) {
  acc_even = _mm256_add_epi64(acc_even, _mm256_mul_epi32(p, s));
  acc_odd = _mm256_add_epi64(acc_odd, _mm256_mul_epi32(_mm256_srli_epi64(p, 32), _mm256_srli_epi64(s, 32)));
}

__attribute__((target("avx2,fma"))) inline void store_rows(__m256i even, __m256i odd, int64_t* out, int ncols, int c,
                                                         int row0) {
  alignas(32) int64_t e[4], o[4];
  _mm256_store_si256(reinterpret_cast<__m256i*>(e), even);
  _mm256_store_si256(reinterpret_cast<__m256i*>(o), odd);
  for (int j = 0; j < 4; ++j) {
    out[size_t(row0 + 2 * j) * ncols + c] = e[j];
    out[size_t(row0 + 2 * j + 1) * ncols + c] = o[j];
  }
}

// One row group, all columns in one pass over its units: each unit's codes are decoded once (c2 and the biased
// c2 + 12 for both row halves) and every column's int64 accumulators live in a small L1 array, so a unit is read
// once whatever the column count. Sparse mode walks only precomputed live blocks/quads and prefetches only live
// 64-byte halves (eliminating dead DDR4 traffic and AVX2 work on ReLU^2 / sparse activations).
template <int FixedCols, bool Sparse>
__attribute__((target("avx2,fma"))) void group_sums(const uint8_t* unit0, int blocks, const Column* cols, int count,
                                                    int64_t* out, int row0, const LiveBlock* live, int n_live) {
  const int ncols = FixedCols ? FixedCols : count;
  const __m256i lut = _mm256_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,  //
                                       0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
  const __m256i nib = _mm256_set1_epi8(0x0F);
  const __m256i twelve = _mm256_set1_epi8(12);
  const __m256i ones16 = _mm256_set1_epi16(1);
  alignas(32) __m256i acc[FixedCols ? FixedCols : BLZ_MOE_MAX_TOKENS][4];
  for (int c = 0; c < ncols; ++c)
    for (auto& a : acc[c]) a = _mm256_setzero_si256();

  const int iter_end = Sparse ? n_live : blocks;
  for (int it = 0; it < iter_end; ++it) {
    const int b = Sparse ? int(live[it].b) : it;
    const uint8_t qmask = Sparse ? live[it].qmask : 0xFu;
    const uint8_t* unit = unit0 + size_t(b) * expert::kUnitBytes;
    const int k0 = 16 * b;
    if constexpr (Sparse) {
      if (it + 4 < n_live) {
        const LiveBlock nb = live[it + 4];
        const uint8_t* pf = unit0 + size_t(nb.b) * expert::kUnitBytes;
        if (nb.qmask & 0x3u) _mm_prefetch(reinterpret_cast<const char*>(pf), _MM_HINT_T0);
        if (nb.qmask & 0xCu) _mm_prefetch(reinterpret_cast<const char*>(pf + 64), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(pf + 128), _MM_HINT_T0);
      }
    } else {
      if (it + 8 < blocks) {
        const uint8_t* pf = unit + 8 * expert::kUnitBytes;
        _mm_prefetch(reinterpret_cast<const char*>(pf), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(pf + 64), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(pf + 128), _MM_HINT_T0);
      }
    }
    __m256i clo[4], chi[4], blo[4], bhi[4];
    for (int q = 0; q < 4; ++q) {
      if constexpr (Sparse) {
        if ((qmask & (1u << q)) == 0u) continue;
      }
      const __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(unit + 32 * q));
      clo[q] = _mm256_shuffle_epi8(lut, _mm256_and_si256(w, nib));
      chi[q] = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(w, 4), nib));
      blo[q] = _mm256_add_epi8(clo[q], twelve);
      bhi[q] = _mm256_add_epi8(chi[q], twelve);
    }
    const __m128i sb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(unit + expert::kUnitCodeBytes));
    const __m256i s_lo = s_hat8(sb), s_hi = s_hat8(_mm_srli_si128(sb, 8));
    for (int c = 0; c < ncols; ++c) {
      const Column& col = cols[c];
      __m256i l0 = _mm256_setzero_si256(), m0 = l0, h0 = l0, l1 = l0, m1 = l0, h1 = l0;
      for (int q = 0; q < 4; ++q) {
        if constexpr (Sparse) {
          if ((qmask & (1u << q)) == 0u) continue;
        }
        int32_t lw, mw, hw;
        std::memcpy(&lw, col.lo + k0 + 4 * q, 4);
        std::memcpy(&mw, col.mid + k0 + 4 * q, 4);
        std::memcpy(&hw, col.hi + k0 + 4 * q, 4);
        const __m256i al = _mm256_set1_epi32(lw), am = _mm256_set1_epi32(mw), ah = _mm256_set1_epi32(hw);
        l0 = _mm256_add_epi16(l0, _mm256_maddubs_epi16(al, clo[q]));
        m0 = _mm256_add_epi16(m0, _mm256_maddubs_epi16(am, clo[q]));
        h0 = _mm256_add_epi16(h0, _mm256_maddubs_epi16(blo[q], ah));
        l1 = _mm256_add_epi16(l1, _mm256_maddubs_epi16(al, chi[q]));
        m1 = _mm256_add_epi16(m1, _mm256_maddubs_epi16(am, chi[q]));
        h1 = _mm256_add_epi16(h1, _mm256_maddubs_epi16(bhi[q], ah));
      }
      const __m256i corr = _mm256_set1_epi32(12 * col.hi_sum[b]);
      auto fold = [&](__m256i l, __m256i m, __m256i h) {
        const __m256i pl = _mm256_madd_epi16(l, ones16), pm = _mm256_madd_epi16(m, ones16);
        const __m256i ph = _mm256_sub_epi32(_mm256_madd_epi16(h, ones16), corr);
        return _mm256_add_epi32(_mm256_add_epi32(pl, _mm256_slli_epi32(pm, 8)), _mm256_slli_epi32(ph, 16));
      };
      mac64(fold(l0, m0, h0), s_lo, acc[c][0], acc[c][1]);
      mac64(fold(l1, m1, h1), s_hi, acc[c][2], acc[c][3]);
    }
  }
  for (int c = 0; c < ncols; ++c) {
    store_rows(acc[c][0], acc[c][1], out, ncols, c, row0);
    store_rows(acc[c][2], acc[c][3], out, ncols, c, row0 + 8);
  }
}

bool live_all_dense(const LiveBlock* live, int n_live, int blocks) {
  if (n_live != blocks) return false;
  uint8_t all = 0xFu;
  for (int i = 0; i < n_live; ++i) all &= live[i].qmask;
  return all == 0xFu;
}

}  // namespace

int collect_live_blocks(const Column* cols, int ncols, int blocks, LiveBlock* live) {
  int n_live = 0;
  for (int b = 0; b < blocks; ++b) {
    const int k0 = 16 * b;
    uint32_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
    for (int c = 0; c < ncols; ++c) {
      const Column& col = cols[c];
      for (const uint8_t* p : {col.lo + k0, col.mid + k0, reinterpret_cast<const uint8_t*>(col.hi + k0)}) {
        uint32_t t0, t1, t2, t3;
        std::memcpy(&t0, p + 0, 4);
        std::memcpy(&t1, p + 4, 4);
        std::memcpy(&t2, p + 8, 4);
        std::memcpy(&t3, p + 12, 4);
        w0 |= t0;
        w1 |= t1;
        w2 |= t2;
        w3 |= t3;
      }
    }
    const uint8_t qmask = uint8_t((w0 != 0) | ((w1 != 0) << 1) | ((w2 != 0) << 2) | ((w3 != 0) << 3));
    if (qmask != 0) live[n_live++] = {uint16_t(b), qmask, 0};
  }
  return n_live;
}

int collect_live_blocks_q8(const QColumn* cols, int ncols, int blocks, LiveBlock* live) {
  int n_live = 0;
  for (int b = 0; b < blocks; ++b) {
    const int k0 = 16 * b;
    uint32_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
    for (int c = 0; c < ncols; ++c) {
      const int8_t* p = cols[c].q + k0;
      uint32_t t0, t1, t2, t3;
      std::memcpy(&t0, p + 0, 4);
      std::memcpy(&t1, p + 4, 4);
      std::memcpy(&t2, p + 8, 4);
      std::memcpy(&t3, p + 12, 4);
      w0 |= t0;
      w1 |= t1;
      w2 |= t2;
      w3 |= t3;
    }
    const uint8_t qmask = uint8_t((w0 != 0) | ((w1 != 0) << 1) | ((w2 != 0) << 2) | ((w3 != 0) << 3));
    if (qmask != 0) live[n_live++] = {uint16_t(b), qmask, 0};
  }
  return n_live;
}

void row_sums_avx2(const uint8_t* matrix, int blocks, int g0, int g1, const Column* cols, int ncols, int64_t* out,
                   const LiveBlock* live, int n_live) {
  LiveBlock stack_live[1024];
  std::vector<LiveBlock> heap_live;
  if (live == nullptr || n_live < 0) {
    LiveBlock* buf = blocks <= 1024 ? stack_live : (heap_live.resize(size_t(blocks)), heap_live.data());
    n_live = collect_live_blocks(cols, ncols, blocks, buf);
    live = buf;
  }
  if (n_live == 0) {
    std::memset(out + size_t(16 * g0) * ncols, 0, size_t(16 * (g1 - g0)) * ncols * sizeof(int64_t));
    return;
  }
  if (!live_all_dense(live, n_live, blocks)) {
    const auto group = ncols == 1 ? group_sums<1, true> : ncols == 2 ? group_sums<2, true> :
                       ncols == 3 ? group_sums<3, true> : ncols == 4 ? group_sums<4, true> : group_sums<0, true>;
    for (int g = g0; g < g1; ++g)
      group(matrix + expert::unit_offset(g, 0, blocks), blocks, cols, ncols, out, 16 * g, live, n_live);
  } else {
    const auto group = ncols == 1 ? group_sums<1, false> : ncols == 2 ? group_sums<2, false> :
                       ncols == 3 ? group_sums<3, false> : ncols == 4 ? group_sums<4, false> : group_sums<0, false>;
    for (int g = g0; g < g1; ++g)
      group(matrix + expert::unit_offset(g, 0, blocks), blocks, cols, ncols, out, 16 * g, nullptr, blocks);
  }
}

// approximate (Q8)

void quantize_column_q8(const Column& col, int n, int8_t* q, uint8_t* shift) {
  for (int b = 0; b < n / 16; ++b) {
    int32_t x[16], amax = 0;
    for (int j = 0; j < 16; ++j) {
      const int k = 16 * b + j;
      x[j] = int32_t(col.lo[k]) | (int32_t(col.mid[k]) << 8) | (int32_t(col.hi[k]) * 65536);
      amax = std::max(amax, x[j] < 0 ? -x[j] : x[j]);
    }
    const int sh = amax > 127 ? (25 - __builtin_clz(uint32_t(amax))) : 0;
    shift[b] = uint8_t(sh);
    const int32_t half = sh ? 1 << (sh - 1) : 0;
    for (int j = 0; j < 16; ++j) {
      int32_t v = (x[j] + half) >> sh;  // arithmetic shift: round half up
      q[16 * b + j] = int8_t(std::min(127, std::max(-127, v)));
    }
  }
}

__attribute__((target("avx2,fma"))) int quantize_bf16_q8(const uint16_t* v, int n, int8_t* q, uint8_t* shift) {
  const int emax = expert::a16_emax(v, n);
  const int blocks = n / 16;
  if (emax < 0) {
    std::memset(q, 0, size_t(n));
    std::memset(shift, 0, size_t(blocks));
    return emax;
  }
  const __m256i mag_mask = _mm256_set1_epi16(0x7FFF);
  const __m128i z128 = _mm_setzero_si128();
  for (int b = 0; b < blocks; ++b) {
    const uint16_t* vb = v + 16 * b;
    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(vb));
    // Fast skip for all-zero 16-wide blocks (common in clamped ReLU^2 intermediate activations).
    if (_mm256_testz_si256(raw, mag_mask)) {
      shift[b] = 0;
      _mm_storeu_si128(reinterpret_cast<__m128i*>(q + 16 * b), z128);
      continue;
    }
    int32_t x[16], amax = 0;
    for (int j = 0; j < 16; ++j) {
      x[j] = canon::a16_encode(vb[j], emax);
      amax = std::max(amax, x[j] < 0 ? -x[j] : x[j]);
    }
    const int sh = amax > 127 ? (25 - __builtin_clz(uint32_t(amax))) : 0;
    shift[b] = uint8_t(sh);
    const int32_t half = sh ? 1 << (sh - 1) : 0;
    for (int j = 0; j < 16; ++j) {
      const int32_t qv = (x[j] + half) >> sh;
      q[16 * b + j] = int8_t(std::min(127, std::max(-127, qv)));
    }
  }
  return emax;
}

namespace {

template <int FixedCols, bool Sparse>
__attribute__((target("avx2,fma"))) void group_sums_q8(const uint8_t* unit0, int blocks, const QColumn* cols,
                                                       int count, int64_t* out, int row0, const LiveBlock* live,
                                                       int n_live) {
  const int ncols = FixedCols ? FixedCols : count;
  const __m256i lut = _mm256_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,  //
                                       0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
  const __m256i nib = _mm256_set1_epi8(0x0F);
  const __m256i ones16 = _mm256_set1_epi16(1);
  const int iter_end = Sparse ? n_live : blocks;

  if constexpr (FixedCols == 1) {
    // Register-resident 1-column fast path (the common case on decode / cold RAM experts): zero stack
    // accumulator spills, single-quad decoding, and abs(xq) once instead of abs(c2) per half.
    __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
    const QColumn& col = cols[0];
    for (int it = 0; it < iter_end; ++it) {
      const int b = Sparse ? int(live[it].b) : it;
      const uint8_t qmask = Sparse ? live[it].qmask : 0xFu;
      const uint8_t* unit = unit0 + size_t(b) * expert::kUnitBytes;
      const int k0 = 16 * b;
      if constexpr (Sparse) {
        if (it + 4 < n_live) {
          const LiveBlock nb = live[it + 4];
          const uint8_t* pf = unit0 + size_t(nb.b) * expert::kUnitBytes;
          if (nb.qmask & 0x3u) _mm_prefetch(reinterpret_cast<const char*>(pf), _MM_HINT_T0);
          if (nb.qmask & 0xCu) _mm_prefetch(reinterpret_cast<const char*>(pf + 64), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(pf + 128), _MM_HINT_T0);
        }
      } else {
        if (it + 8 < blocks) {
          const uint8_t* pf = unit + 8 * expert::kUnitBytes;
          _mm_prefetch(reinterpret_cast<const char*>(pf), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(pf + 64), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(pf + 128), _MM_HINT_T0);
        }
      }
      __m256i p0 = _mm256_setzero_si256(), p1 = p0;
      for (int q = 0; q < 4; ++q) {
        if constexpr (Sparse) {
          if ((qmask & (1u << q)) == 0u) continue;
        }
        const __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(unit + 32 * q));
        const __m256i clo = _mm256_shuffle_epi8(lut, _mm256_and_si256(w, nib));
        const __m256i chi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(w, 4), nib));
        int32_t qw;
        std::memcpy(&qw, col.q + k0 + 4 * q, 4);
        const __m256i xq = _mm256_set1_epi32(qw);
        const __m256i axq = _mm256_abs_epi8(xq);  // |q| in [0, 127], exact since q in [-127, 127]
        p0 = _mm256_add_epi16(p0, _mm256_maddubs_epi16(axq, _mm256_sign_epi8(clo, xq)));
        p1 = _mm256_add_epi16(p1, _mm256_maddubs_epi16(axq, _mm256_sign_epi8(chi, xq)));
      }
      const __m128i sb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(unit + expert::kUnitCodeBytes));
      const __m128i sh = _mm_cvtsi32_si128(col.shift[b]);
      mac64(_mm256_sll_epi32(_mm256_madd_epi16(p0, ones16), sh), s_hat8(sb), a0, a1);
      mac64(_mm256_sll_epi32(_mm256_madd_epi16(p1, ones16), sh), s_hat8(_mm_srli_si128(sb, 8)), a2, a3);
    }
    store_rows(a0, a1, out, 1, 0, row0);
    store_rows(a2, a3, out, 1, 0, row0 + 8);
    return;
  }

  alignas(32) __m256i acc[FixedCols ? FixedCols : BLZ_MOE_MAX_TOKENS][4];
  for (int c = 0; c < ncols; ++c)
    for (auto& a : acc[c]) a = _mm256_setzero_si256();
  for (int it = 0; it < iter_end; ++it) {
    const int b = Sparse ? int(live[it].b) : it;
    const uint8_t qmask = Sparse ? live[it].qmask : 0xFu;
    const uint8_t* unit = unit0 + size_t(b) * expert::kUnitBytes;
    const int k0 = 16 * b;
    if constexpr (Sparse) {
      if (it + 4 < n_live) {
        const LiveBlock nb = live[it + 4];
        const uint8_t* pf = unit0 + size_t(nb.b) * expert::kUnitBytes;
        if (nb.qmask & 0x3u) _mm_prefetch(reinterpret_cast<const char*>(pf), _MM_HINT_T0);
        if (nb.qmask & 0xCu) _mm_prefetch(reinterpret_cast<const char*>(pf + 64), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(pf + 128), _MM_HINT_T0);
      }
    } else {
      if (it + 8 < blocks) {
        const uint8_t* pf = unit + 8 * expert::kUnitBytes;
        _mm_prefetch(reinterpret_cast<const char*>(pf), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(pf + 64), _MM_HINT_T0);
        _mm_prefetch(reinterpret_cast<const char*>(pf + 128), _MM_HINT_T0);
      }
    }
    __m256i clo[4], chi[4], alo[4], ahi[4];
    for (int q = 0; q < 4; ++q) {
      if constexpr (Sparse) {
        if ((qmask & (1u << q)) == 0u) continue;
      }
      const __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(unit + 32 * q));
      clo[q] = _mm256_shuffle_epi8(lut, _mm256_and_si256(w, nib));
      chi[q] = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(w, 4), nib));
      alo[q] = _mm256_abs_epi8(clo[q]);
      ahi[q] = _mm256_abs_epi8(chi[q]);
    }
    const __m128i sb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(unit + expert::kUnitCodeBytes));
    const __m256i s_lo = s_hat8(sb), s_hi = s_hat8(_mm_srli_si128(sb, 8));
    for (int c = 0; c < ncols; ++c) {
      const QColumn& col = cols[c];
      __m256i p0 = _mm256_setzero_si256(), p1 = p0;
      for (int q = 0; q < 4; ++q) {
        if constexpr (Sparse) {
          if ((qmask & (1u << q)) == 0u) continue;
        }
        int32_t qw;
        std::memcpy(&qw, col.q + k0 + 4 * q, 4);
        const __m256i xq = _mm256_set1_epi32(qw);
        // |c2| (unsigned) x q * sign(c2) (signed): every product is c2 * q.
        p0 = _mm256_add_epi16(p0, _mm256_maddubs_epi16(alo[q], _mm256_sign_epi8(xq, clo[q])));
        p1 = _mm256_add_epi16(p1, _mm256_maddubs_epi16(ahi[q], _mm256_sign_epi8(xq, chi[q])));
      }
      const __m128i sh = _mm_cvtsi32_si128(col.shift[b]);
      mac64(_mm256_sll_epi32(_mm256_madd_epi16(p0, ones16), sh), s_lo, acc[c][0], acc[c][1]);
      mac64(_mm256_sll_epi32(_mm256_madd_epi16(p1, ones16), sh), s_hi, acc[c][2], acc[c][3]);
    }
  }
  for (int c = 0; c < ncols; ++c) {
    store_rows(acc[c][0], acc[c][1], out, ncols, c, row0);
    store_rows(acc[c][2], acc[c][3], out, ncols, c, row0 + 8);
  }
}

}  // namespace

void row_sums_q8_avx2(const uint8_t* matrix, int blocks, int g0, int g1, const QColumn* cols, int ncols, int64_t* out,
                      const LiveBlock* live, int n_live) {
  LiveBlock stack_live[1024];
  std::vector<LiveBlock> heap_live;
  if (live == nullptr || n_live < 0) {
    LiveBlock* buf = blocks <= 1024 ? stack_live : (heap_live.resize(size_t(blocks)), heap_live.data());
    n_live = collect_live_blocks_q8(cols, ncols, blocks, buf);
    live = buf;
  }
  if (n_live == 0) {
    std::memset(out + size_t(16 * g0) * ncols, 0, size_t(16 * (g1 - g0)) * ncols * sizeof(int64_t));
    return;
  }
  if (!live_all_dense(live, n_live, blocks)) {
    const auto group = ncols == 1 ? group_sums_q8<1, true> : ncols == 2 ? group_sums_q8<2, true> :
                       ncols == 3 ? group_sums_q8<3, true> : ncols == 4 ? group_sums_q8<4, true> : group_sums_q8<0, true>;
    for (int g = g0; g < g1; ++g)
      group(matrix + expert::unit_offset(g, 0, blocks), blocks, cols, ncols, out, 16 * g, live, n_live);
  } else {
    const auto group = ncols == 1 ? group_sums_q8<1, false> : ncols == 2 ? group_sums_q8<2, false> :
                       ncols == 3 ? group_sums_q8<3, false> : ncols == 4 ? group_sums_q8<4, false> : group_sums_q8<0, false>;
    for (int g = g0; g < g1; ++g)
      group(matrix + expert::unit_offset(g, 0, blocks), blocks, cols, ncols, out, 16 * g, nullptr, blocks);
  }
}

// expert forward

Scratch::Scratch(const expert::Geometry& g) : geo(g) {
  const int H = g.hidden, I = g.inter;
  const size_t per_x = 3 * size_t(H) + 4 * size_t(H / 16) + 64, per_h = 3 * size_t(I) + 4 * size_t(I / 16) + 64;
  const size_t rows = size_t(std::max(2 * I, H));
  const size_t bytes = BLZ_MOE_MAX_TOKENS * per_x + BLZ_MOE_MAX_TOKENS * per_h + BLZ_MOE_MAX_TOKENS * size_t(I) * 2 + rows * BLZ_MOE_MAX_TOKENS * 8 + 4096;
  mem_ = std::aligned_alloc(64, (bytes + 63) / 64 * 64);
  if (!mem_) throw std::bad_alloc();
  auto* p = static_cast<uint8_t*>(mem_);
  auto take = [&](size_t n) {
    uint8_t* r = p;
    p += (n + 63) / 64 * 64;
    return r;
  };
  sums = reinterpret_cast<int64_t*>(take(rows * BLZ_MOE_MAX_TOKENS * 8));
  h_bits = reinterpret_cast<uint16_t*>(take(BLZ_MOE_MAX_TOKENS * size_t(I) * 2));
  for (int c = 0; c < BLZ_MOE_MAX_TOKENS; ++c) {
    x[c].lo = take(H), x[c].mid = take(H), x[c].hi = reinterpret_cast<int8_t*>(take(H));
    x[c].hi_sum = reinterpret_cast<int32_t*>(take(4 * size_t(H / 16)));
    h[c].lo = take(I), h[c].mid = take(I), h[c].hi = reinterpret_cast<int8_t*>(take(I));
    h[c].hi_sum = reinterpret_cast<int32_t*>(take(4 * size_t(I / 16)));
  }
}

Scratch::~Scratch() { std::free(mem_); }

void expert_forward(const uint8_t* record, const expert::Multipliers& m, const uint16_t* const* x, int ncols,
                    uint16_t* const* y, Scratch& s, bool use_avx2) {
  const expert::Geometry& geo = s.geo;
  const int H = geo.hidden, I = geo.inter;
  auto sums_fn = [&](const uint8_t* mat, int blocks, int g0, int g1, const Column* c, int nc, int64_t* out) {
    if (use_avx2) row_sums_avx2(mat, blocks, g0, g1, c, nc, out);
    else row_sums_scalar(mat, blocks, g0, g1, c, nc, out);
  };
  Column cols[BLZ_MOE_MAX_TOKENS] = {};
  for (int c = 0; c < ncols; ++c) {
    encode_column(x[c], H, s.x[c]);
    cols[c] = s.x[c].view();
  }
  sums_fn(record, geo.gu_blocks(), 0, geo.gu_groups(), cols, ncols, s.sums);
  for (int c = 0; c < ncols; ++c) {
    uint16_t* h = s.h_bits + size_t(c) * I;
    for (int i = 0; i < I; ++i) {
      if (cols[c].emax < 0) {
        h[i] = canon::kCanonicalNaN;
        continue;
      }
      if (geo.ungated()) {
        const auto x1 = canon::a16_row_output(s.sums[size_t(i) * ncols + c], cols[c].emax, m.gate);
        h[i] = canon::clamped_relu2_bf16(x1, geo.relu2_cap);
        continue;
      }
      const uint16_t gv = canon::a16_row_output(s.sums[size_t(2 * i) * ncols + c], cols[c].emax, m.gate);
      const uint16_t uv = canon::a16_row_output(s.sums[size_t(2 * i + 1) * ncols + c], cols[c].emax, m.up);
      h[i] = canon::swiglu_bf16(gv, uv);
    }
    encode_column(h, I, s.h[c]);
    cols[c] = s.h[c].view();
  }
  sums_fn(record + geo.gu_bytes(), geo.d_blocks(), 0, geo.d_groups(), cols, ncols, s.sums);
  for (int c = 0; c < ncols; ++c) {
    for (int r = 0; r < H; ++r) {
      y[c][r] = cols[c].emax < 0 ? canon::kCanonicalNaN
                                 : canon::a16_row_output(s.sums[size_t(r) * ncols + c], cols[c].emax, m.down);
    }
  }
}

}  // namespace blaze::cpu
