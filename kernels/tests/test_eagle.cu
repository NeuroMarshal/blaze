// EAGLE-4 draft kernels (blaze/eagle.h) against CPU references: strided RMSNorm, neox RoPE, candidate logits from a
// mapped host table, the greedy pick.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "blaze/eagle.h"

namespace {

void check(cudaError_t e, const char* w) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
    std::exit(1);
  }
}
uint16_t bf(float v) { return __bfloat16_as_ushort(__float2bfloat16_rn(v)); }
float fb(uint16_t v) { return __bfloat162float(__ushort_as_bfloat16(v)); }

template <typename T>
T* up(const std::vector<T>& h) {
  T* d;
  check(cudaMalloc(&d, h.size() * sizeof(T)), "malloc");
  check(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "copy");
  return d;
}
template <typename T>
std::vector<T> down(const T* d, size_t n) {
  std::vector<T> h(n);
  check(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "copy back");
  return h;
}

}  // namespace

int main() {
  std::mt19937 rng(7);
  std::normal_distribution<float> n01;
  int fails = 0;
  // strided RMSNorm: 5 rows of 5120 out of a [rows, 3 * 5120] buffer into column block 1 of another
  {
    const int rows = 5, dim = 5120, ldx = 3 * dim, ldo = 3 * dim;
    std::vector<uint16_t> x(size_t(rows) * ldx), w(dim), out(size_t(rows) * ldo, 0);
    for (auto& v : x) v = bf(n01(rng) * 3.0f);
    for (auto& v : w) v = bf(1.0f + 0.1f * n01(rng));
    uint16_t *dx = up(x), *dw = up(w), *dout = up(out);
    check(blz_rmsnorm_ld(dx + dim, ldx, dw, 1e-6f, rows, dim, dout + dim, ldo, 0), "rmsnorm_ld");
    const auto got = down(dout, out.size());
    double worst = 0;
    for (int r = 0; r < rows; ++r) {
      double ss = 0;
      for (int i = 0; i < dim; ++i) ss += double(fb(x[size_t(r) * ldx + dim + i])) * fb(x[size_t(r) * ldx + dim + i]);
      const double inv = 1.0 / std::sqrt(ss / dim + 1e-6);
      for (int i = 0; i < dim; ++i) {
        const double ref = fb(x[size_t(r) * ldx + dim + i]) * inv * fb(w[i]);
        worst = std::max(worst, std::fabs(fb(got[size_t(r) * ldo + dim + i]) - ref) / (std::fabs(ref) + 1e-2));
      }
      for (int i = 0; i < dim; ++i) fails += got[size_t(r) * ldo + i] != 0;  // block 0 untouched
    }
    std::printf("rmsnorm_ld: worst rel %.2e %s\n", worst, worst < 1e-2 ? "ok" : "FAIL");
    fails += worst >= 1e-2;
  }
  // zero-centered strided RMSNorm (the MTP head's norms): x / rms * (1 + w), and widening of the greedy picks
  {
    const int rows = 4, dim = 5120, ldx = 2 * dim, ldo = 2 * dim;
    std::vector<uint16_t> x(size_t(rows) * ldx), w(dim), out(size_t(rows) * ldo, 0);
    for (auto& v : x) v = bf(n01(rng) * 2.0f);
    for (auto& v : w) v = bf(0.3f * n01(rng));
    uint16_t *dx = up(x), *dw = up(w), *dout = up(out);
    check(blz_rmsnorm_ld_zc(dx, ldx, dw, 1e-6f, rows, dim, dout + dim, ldo, 0), "rmsnorm_ld_zc");
    const auto got = down(dout, out.size());
    double worst = 0;
    for (int r = 0; r < rows; ++r) {
      double ss = 0;
      for (int i = 0; i < dim; ++i) ss += double(fb(x[size_t(r) * ldx + i])) * fb(x[size_t(r) * ldx + i]);
      const double inv = 1.0 / std::sqrt(ss / dim + 1e-6);
      for (int i = 0; i < dim; ++i) {
        const double ref = fb(x[size_t(r) * ldx + i]) * inv * (1.0 + fb(w[i]));
        worst = std::max(worst, std::fabs(fb(got[size_t(r) * ldo + dim + i]) - ref) / (std::fabs(ref) + 1e-2));
      }
    }
    std::printf("rmsnorm_ld_zc: worst rel %.2e %s\n", worst, worst < 1e-2 ? "ok" : "FAIL");
    fails += worst >= 1e-2;
    std::vector<int32_t> src = {5, 248319, 0, 77};
    int32_t* ds = up(src);
    int64_t *da, *db;
    check(cudaMalloc(&da, 32), "malloc");
    check(cudaMalloc(&db, 32), "malloc");
    check(blz_widen_i32(ds, da, db, 4, 0), "widen");
    const auto ga = down(da, 4), gb = down(db, 4);
    int bad = 0;
    for (int i = 0; i < 4; ++i) bad += ga[i] != src[i] || gb[i] != src[i];
    std::printf("widen_i32: %s\n", bad ? "FAIL" : "ok");
    fails += bad;
  }
  // neox RoPE on q-like rows: 3 tokens, 40 heads of 128, row stride 15360
  {
    const int tokens = 3, heads = 40, hd = 128, ld = 15360;
    std::vector<uint16_t> x(size_t(tokens) * ld);
    for (auto& v : x) v = bf(n01(rng));
    std::vector<int64_t> pos = {0, 77, 300000};
    std::vector<float> inv(hd / 2);
    for (int i = 0; i < hd / 2; ++i) inv[i] = float(std::pow(1e7, -2.0 * i / hd));
    uint16_t* dx = up(x);
    int64_t* dp = up(pos);
    float* di = up(inv);
    check(blz_rope_neox(dx, ld, tokens, heads, hd, dp, di, 0), "rope");
    const auto got = down(dx, x.size());
    double worst = 0;
    for (int t = 0; t < tokens; ++t)
      for (int h = 0; h < heads; ++h)
        for (int j = 0; j < hd / 2; ++j) {
          const size_t o = size_t(t) * ld + size_t(h) * hd;
          const double ang = double(float(pos[t]) * inv[j]);
          const double a = fb(x[o + j]), b = fb(x[o + j + hd / 2]);
          const double ra = a * std::cos(ang) - b * std::sin(ang), rb = b * std::cos(ang) + a * std::sin(ang);
          worst = std::max({worst, std::fabs(fb(got[o + j]) - ra), std::fabs(fb(got[o + j + hd / 2]) - rb)});
        }
    // the untouched tail of each row (past 40 * 128 = 5120)
    for (int t = 0; t < tokens; ++t)
      for (int i = heads * hd; i < ld; ++i) fails += got[size_t(t) * ld + i] != x[size_t(t) * ld + i];
    std::printf("rope_neox: worst abs %.2e %s\n", worst, worst < 3e-2 ? "ok" : "FAIL");
    fails += worst >= 3e-2;
  }
  // candidate logits from a mapped host table + pick
  {
    const int vocab = 50000, dim = 5120, rows = 3, c = 128;
    uint16_t* table;
    check(cudaHostAlloc(reinterpret_cast<void**>(&table), size_t(vocab) * dim * 2, cudaHostAllocMapped), "host alloc");
    for (size_t i = 0; i < size_t(vocab) * dim; ++i) table[i] = bf(n01(rng) * 0.02f);
    uint16_t* dtable;
    check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&dtable), table, 0), "mapped");
    std::vector<uint16_t> h(size_t(rows) * dim);
    for (auto& v : h) v = bf(n01(rng));
    std::vector<int32_t> ids(size_t(rows) * c);
    for (auto& v : ids) v = int32_t(rng() % vocab);
    ids[5] = -1;
    uint16_t* dh = up(h);
    int32_t* dids = up(ids);
    float* dl;
    int64_t *dtok, *drec;
    check(cudaMalloc(&dl, ids.size() * 4), "malloc");
    check(cudaMalloc(&dtok, rows * 8), "malloc");
    check(cudaMalloc(&drec, rows * 8), "malloc");
    check(blz_candidate_logits(dh, dim, rows, dim, dtable, dids, c, dl, 0), "cand logits");
    check(blz_candidate_pick(dl, dids, rows, c, dtok, drec, 0), "pick");
    const auto lg = down(dl, ids.size());
    const auto tok = down(dtok, rows), rec = down(drec, rows);
    double worst = 0;
    for (int r = 0; r < rows; ++r) {
      double best = -1e300;
      int bid = -1;
      for (int j = 0; j < c; ++j) {
        const int id = ids[size_t(r) * c + j];
        if (id < 0) continue;
        double ref = 0;
        for (int i = 0; i < dim; ++i) ref += double(fb(table[size_t(id) * dim + i])) * fb(h[size_t(r) * dim + i]);
        worst = std::max(worst, std::fabs(lg[size_t(r) * c + j] - ref));
        if (lg[size_t(r) * c + j] > best || (lg[size_t(r) * c + j] == best && id < bid)) best = lg[size_t(r) * c + j], bid = id;
      }
      fails += tok[r] != bid || rec[r] != bid;
    }
    std::printf("candidate logits: worst abs %.2e, picks %s\n", worst, fails ? "FAIL" : "ok");
    fails += worst >= 1e-3;
    cudaEvent_t a, b;
    cudaEventCreate(&a), cudaEventCreate(&b);
    cudaEventRecord(a);
    for (int i = 0; i < 20; ++i) blz_candidate_logits(dh, dim, 1, dim, dtable, dids, c, dl, 0);
    cudaEventRecord(b);
    check(cudaEventSynchronize(b), "time");
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    std::printf("one row x %d candidates from host memory: %.1f us\n", c, ms * 1000.0f / 20);
  }
  // DFlash2: per-head RMSNorm in place (q rows of 32 heads inside a wider row)
  {
    const int tokens = 5, heads = 32, hd = 128, ld = 6144;
    std::vector<uint16_t> x(size_t(tokens) * ld), w(hd);
    for (auto& v : x) v = bf(n01(rng) * 2.0f);
    for (auto& v : w) v = bf(1.0f + 0.1f * n01(rng));
    uint16_t *dx = up(x), *dw = up(w);
    check(blz_head_rmsnorm(dx, ld, tokens, heads, hd, dw, 1e-6f, 0), "head norm");
    const auto got = down(dx, x.size());
    double worst = 0;
    int untouched = 0;
    for (int t = 0; t < tokens; ++t) {
      for (int h = 0; h < heads; ++h) {
        const size_t o = size_t(t) * ld + size_t(h) * hd;
        double ss = 0;
        for (int i = 0; i < hd; ++i) ss += double(fb(x[o + i])) * fb(x[o + i]);
        const double inv = 1.0 / std::sqrt(ss / hd + 1e-6);
        for (int i = 0; i < hd; ++i) {
          const double ref = fb(x[o + i]) * inv * fb(w[i]);
          worst = std::max(worst, std::fabs(fb(got[o + i]) - ref) / (std::fabs(ref) + 1e-2));
        }
      }
      for (int i = heads * hd; i < ld; ++i) untouched += got[size_t(t) * ld + i] != x[size_t(t) * ld + i];
    }
    std::printf("head_rmsnorm: worst rel %.2e %s\n", worst, worst < 1e-2 && !untouched ? "ok" : "FAIL");
    fails += worst >= 1e-2 || untouched;
  }
  // DFlash2 grouped convolution: 2 requests x block 8, 2 taps, groups of 16
  {
    const int block = 8, rows = 2 * block, ch = 512, group = 16, taps = 2, groups = ch / group;
    const int ld_delta = 2 * taps * groups;  // the kernel projection's output: [rows, side, tap, group]
    std::vector<uint16_t> x(size_t(rows) * ch), delta(size_t(rows) * ld_delta), base(size_t(taps) * ch);
    for (auto& v : x) v = bf(n01(rng));
    for (auto& v : delta) v = bf(0.3f * n01(rng));
    for (auto& v : base) v = bf(n01(rng));
    uint16_t *dx = up(x), *dd = up(delta), *db = up(base), *dout;
    check(cudaMalloc(&dout, x.size() * 2), "malloc");
    const int side = 1;  // the finish half: delta columns [taps * groups, 2 * taps * groups)
    check(blz_dflash_grouped_conv(dx, ch, dd + side * taps * groups, ld_delta, groups, db, dout, ch, rows, ch, block, group,
                                  taps, 0),
          "conv");
    const auto got = down(dout, x.size());
    double worst = 0;
    for (int r = 0; r < rows; ++r)
      for (int c = 0; c < ch; ++c) {
        double ref = 0;
        for (int t = 0; t < taps && t <= r % block; ++t)
          ref += (double(fb(base[size_t(t) * ch + c])) +
                  fb(delta[size_t(r) * ld_delta + side * taps * groups + t * groups + c / group])) *
                 fb(x[size_t(r - t) * ch + c]);
        worst = std::max(worst, std::fabs(fb(got[size_t(r) * ch + c]) - ref) / (std::fabs(ref) + 1e-1));
      }
    std::printf("dflash grouped conv: worst rel %.2e %s\n", worst, worst < 1e-2 ? "ok" : "FAIL");
    fails += worst >= 1e-2;
  }
  // DFlash2 candidate walk: 3 items x 7 steps x 16 candidates, rank 256, vocab 1000
  {
    const int items = 3, steps = 7, k = 16, rank = 256, vocab = 1000;
    std::vector<int32_t> cand(size_t(items) * steps * k);
    for (auto& v : cand) v = int32_t(rng() % vocab);
    std::vector<float> unary(cand.size());
    for (auto& v : unary) v = n01(rng) * 2.0f;
    std::vector<uint16_t> hproj(size_t(items) * steps * rank), pred(size_t(vocab) * rank), succ(pred.size());
    for (auto& v : hproj) v = bf(n01(rng));
    for (auto& v : pred) v = bf(n01(rng) * 0.2f);
    for (auto& v : succ) v = bf(n01(rng) * 0.2f);
    std::vector<int64_t> anchor = {5, 77, 999};
    int32_t* dc = up(cand);
    float* du = up(unary);
    uint16_t *dh = up(hproj), *dp = up(pred), *ds = up(succ);
    int64_t* da = up(anchor);
    int64_t* dout;
    check(cudaMalloc(&dout, size_t(items) * steps * 8), "malloc");
    check(blz_dflash_walk(dc, du, dh, da, dp, ds, items, steps, k, rank, dout, 0), "walk");
    const auto got = down(dout, size_t(items) * steps);
    int bad = 0;
    for (int it = 0; it < items; ++it) {
      int prev = 0;
      for (int st = 0; st < steps; ++st) {
        const size_t b = (size_t(it) * steps + st) * k;
        const int64_t ptok = st == 0 ? anchor[it] : cand[b - k + prev];
        int best = 0;
        double bs = -1e300;
        for (int c = 0; c < k; ++c) {
          double d = 0;
          for (int r = 0; r < rank; ++r)
            d += double(fb(pred[size_t(ptok) * rank + r])) * fb(hproj[(size_t(it) * steps + st) * rank + r]) *
                 fb(succ[size_t(cand[b + c]) * rank + r]);
          const double sc = unary[b + c] + d;
          if (sc > bs) bs = sc, best = c;
        }
        bad += got[size_t(it) * steps + st] != cand[b + best];
        prev = best;
      }
    }
    std::printf("dflash walk: %d mismatches %s\n", bad, bad ? "FAIL" : "ok");
    fails += bad;
  }
  // merge of two ranks' top-16 lists (with ties and an empty entry) into the best 16
  {
    const int world = 2, rows = 5, k = 16;
    std::vector<float> pairs(size_t(world) * rows * (k + 1) * 2, 0.0f);
    std::vector<std::vector<std::pair<float, int>>> all(rows);
    for (int w = 0; w < world; ++w)
      for (int r = 0; r < rows; ++r)
        for (int c = 0; c < k; ++c) {
          float v = float(int(n01(rng) * 4.0f));  // coarse values: ties
          int id = w * 1000 + int(rng() % 1000);
          if (r == 3 && c == 5) id = -1;
          float* p = &pairs[((size_t(w) * rows + r) * (k + 1) + c) * 2];
          p[0] = v, p[1] = float(id);
          if (id >= 0) all[r].push_back({v, id});
        }
    float* dp = up(pairs);
    int32_t* di;
    float* dv;
    check(cudaMalloc(&di, rows * k * 4), "malloc");
    check(cudaMalloc(&dv, rows * k * 4), "malloc");
    check(blz_cand_merge(dp, world, rows, k, di, dv, 0), "merge");
    const auto gi = down(di, size_t(rows) * k);
    const auto gv = down(dv, size_t(rows) * k);
    int bad = 0;
    for (int r = 0; r < rows; ++r) {
      auto& a = all[r];
      std::sort(a.begin(), a.end(), [](auto& x, auto& y) { return x.first > y.first || (x.first == y.first && x.second < y.second); });
      for (int j = 0; j < k; ++j) bad += gi[r * k + j] != a[j].second || gv[r * k + j] != a[j].first;
    }
    std::printf("candidate merge: %d mismatches %s\n", bad, bad ? "FAIL" : "ok");
    fails += bad;
  }
  // Invalid entries sort after valid candidates and fill every unused output deterministically.
  {
    const int world = 2, rows = 3, k = 4;
    std::vector<float> pairs(size_t(world) * rows * (k + 1) * 2, 0.0f);
    for (int w = 0; w < world; ++w)
      for (int r = 0; r < rows; ++r)
        for (int c = 0; c < k; ++c) {
          float* p = &pairs[((size_t(w) * rows + r) * (k + 1) + c) * 2];
          p[0] = -FLT_MAX, p[1] = -1.0f;
        }
    pairs[((size_t(0) * rows + 1) * (k + 1) + 0) * 2] = 1.0f;
    pairs[((size_t(0) * rows + 1) * (k + 1) + 0) * 2 + 1] = 12.0f;
    pairs[((size_t(1) * rows + 1) * (k + 1) + 2) * 2] = 3.0f;
    pairs[((size_t(1) * rows + 1) * (k + 1) + 2) * 2 + 1] = 4.0f;
    pairs[((size_t(0) * rows + 2) * (k + 1) + 0) * 2] = 2.0f;
    pairs[((size_t(0) * rows + 2) * (k + 1) + 0) * 2 + 1] = 42.0f;
    pairs[((size_t(1) * rows + 2) * (k + 1) + 0) * 2] = 2.0f;
    pairs[((size_t(1) * rows + 2) * (k + 1) + 0) * 2 + 1] = 42.0f;
    float* dp = up(pairs);
    int32_t* di;
    float* dv;
    check(cudaMalloc(&di, rows * k * sizeof(int32_t)), "malloc");
    check(cudaMalloc(&dv, rows * k * sizeof(float)), "malloc");
    std::vector<int32_t> init_ids(rows * k, -99);
    std::vector<float> init_vals(rows * k, 99.0f);
    check(cudaMemcpy(di, init_ids.data(), init_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "init ids");
    check(cudaMemcpy(dv, init_vals.data(), init_vals.size() * sizeof(float), cudaMemcpyHostToDevice), "init vals");
    check(blz_cand_merge(dp, world, rows, k, di, dv, 0), "merge invalid");
    const auto gi = down(di, size_t(rows) * k);
    const auto gv = down(dv, size_t(rows) * k);
    bool ok = true;
    for (int j = 0; j < k; ++j) {
      ok &= gi[j] == -1 && std::isinf(gv[j]) && gv[j] < 0.0f;
      const int want_id[] = {4, 12, -1, -1};
      const float want_val[] = {3.0f, 1.0f, -INFINITY, -INFINITY};
      ok &= gi[k + j] == want_id[j] && gv[k + j] == want_val[j];
      const int duplicate_ids[] = {42, 42, -1, -1};
      const float duplicate_vals[] = {2.0f, 2.0f, -INFINITY, -INFINITY};
      ok &= gi[2 * k + j] == duplicate_ids[j] && gv[2 * k + j] == duplicate_vals[j];
    }
    std::printf("candidate merge invalid: %s\n", ok ? "ok" : "FAIL");
    fails += !ok;
  }
  // 1-bit binary LM-head pack + 2-stage full-vocab argmax & topk (Qwen4 248320x2048 + Mistral5 262144x3072),
  // exercising single-row, R=2, partial R=3, R=4, and R=8 multi-row shared-weight screening paths.
  for (auto [vocab, dim] : std::vector<std::pair<int, int>>{{248320, 2048}, {262144, 3072}}) {
    const int rows = 8;
    std::vector<uint16_t> tbl(size_t(vocab) * dim);
    for (size_t i = 0; i < tbl.size(); ++i) tbl[i] = bf(n01(rng) * 0.02f);
    const int targets[8] = {17, 223456, 513, 100001, 42, 189999, 7777, 240123};
    std::vector<uint16_t> h(size_t(rows) * dim);
    for (int r = 0; r < rows; ++r) {
      for (int d = 0; d < dim; ++d) {
        const float w = fb(tbl[size_t(targets[r]) * dim + d]);
        h[size_t(r) * dim + d] = bf(w * 20.0f + n01(rng) * 0.10f);
      }
    }
    uint16_t *dtbl = up(tbl), *dh = up(h);
    const int n_tiles = (vocab + 31) / 32;
    uint32_t* dbits = nullptr;
    float *dscales = nullptr, *dscratch = nullptr, *dpairs = nullptr;
    int32_t* dcands = nullptr;
    int64_t *dtok = nullptr, *drec = nullptr;
    const int c_stride = blz_binary_lm_head_cand_stride(vocab);
    check(cudaMalloc(&dbits, size_t(n_tiles) * (dim / 32) * 32 * sizeof(uint32_t)), "malloc bits");
    check(cudaMalloc(&dscales, size_t(n_tiles) * 32 * sizeof(float)), "malloc scales");
    check(cudaMalloc(&dcands, size_t(rows) * c_stride * sizeof(int32_t)), "malloc cands");
    check(cudaMalloc(&dscratch, size_t(rows) * 280 * sizeof(float)), "malloc scratch");
    check(cudaMalloc(&dpairs, size_t(rows) * 2 * sizeof(float)), "malloc pairs");
    check(cudaMalloc(&dtok, size_t(rows) * sizeof(int64_t)), "malloc tok");
    check(cudaMalloc(&drec, size_t(rows) * sizeof(int64_t)), "malloc rec");

    check(blz_binary_lm_head_pack(dtbl, vocab, dim, dbits, dscales, 0), "binary pack");
    // Exact CPU reference for all 8 rows
    std::vector<int> ref_bid(rows, -1);
    for (int r = 0; r < rows; ++r) {
      double best = -1e300;
      int bid = -1;
      for (int v = 0; v < vocab; ++v) {
        double acc = 0.0;
        for (int d = 0; d < dim; ++d) acc += double(fb(h[size_t(r) * dim + d])) * fb(tbl[size_t(v) * dim + d]);
        if (acc > best) best = acc, bid = v;
      }
      ref_bid[r] = bid;
    }
    int bad = 0;
    for (int nr : {1, 2, 3, 4, 8}) {
      check(blz_binary_lm_head_argmax(dh, dim, nr, vocab, dim, dbits, dscales, dtbl, 0, dcands, dscratch, dpairs, dtok,
                                      drec, 0),
            "binary argmax");
      check(cudaDeviceSynchronize(), "sync");
      const auto gtok = down(dtok, nr);
      const auto grec = down(drec, nr);
      const auto gpairs = down(dpairs, nr * 2);
      for (int r = 0; r < nr; ++r)
        bad += (gtok[r] != ref_bid[r]) || (grec[r] != ref_bid[r]) || (int(gpairs[r * 2 + 1]) != ref_bid[r]);
    }
    // Benchmark 1, 2, 4, 8-row latencies
    cudaEvent_t e0, e1;
    check(cudaEventCreate(&e0), "e0");
    check(cudaEventCreate(&e1), "e1");
    float lat[4] = {};
    const int b_rows[4] = {1, 2, 4, 8};
    for (int bi = 0; bi < 4; ++bi) {
      const int nr = b_rows[bi];
      for (int i = 0; i < 8; ++i)
        check(blz_binary_lm_head_argmax(dh, dim, nr, vocab, dim, dbits, dscales, dtbl, 0, dcands, dscratch, nullptr, dtok,
                                        drec, 0),
              "warm");
      check(cudaEventRecord(e0), "rec0");
      for (int i = 0; i < 50; ++i)
        check(blz_binary_lm_head_argmax(dh, dim, nr, vocab, dim, dbits, dscales, dtbl, 0, dcands, dscratch, nullptr, dtok,
                                        drec, 0),
              "bench");
      check(cudaEventRecord(e1), "rec1");
      check(cudaEventSynchronize(e1), "sync1");
      float ms = 0.0f;
      check(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
      lat[bi] = ms * 20.0f;  // us per call (50 calls)
    }
    std::printf("binary_lm_head (%dx%d, cands=%d): %d mismatches, r1=%.1fus r2=%.1fus r4=%.1fus r8=%.1fus %s\n",
                vocab, dim, c_stride, bad, lat[0], lat[1], lat[2], lat[3], bad ? "FAIL" : "ok");
    fails += bad;
    // Verify blz_binary_lm_head_topk across rows = 8 (full multi-row path)
    {
      const int k = 4;
      float *dlog = nullptr, *dprobs = nullptr;
      int64_t* dtop = nullptr;
      check(cudaMalloc(&dlog, size_t(rows) * c_stride * sizeof(float)), "malloc dlog");
      check(cudaMalloc(&dprobs, size_t(rows) * k * sizeof(float)), "malloc dprobs");
      check(cudaMalloc(&dtop, size_t(rows) * k * sizeof(int64_t)), "malloc dtop");
      check(blz_binary_lm_head_topk(dh, dim, rows, vocab, dim, dbits, dscales, dtbl, 0, dcands, dlog, k, dprobs, dtop, 0),
            "binary topk");
      check(cudaDeviceSynchronize(), "sync topk");
      const auto gtop = down(dtop, size_t(rows) * k);
      const auto gprobs = down(dprobs, size_t(rows) * k);
      const auto gcands = down(dcands, size_t(rows) * c_stride);
      const auto glog = down(dlog, size_t(rows) * c_stride);
      int tbad = 0;
      for (int r = 0; r < rows; ++r) {
        tbad += (gtop[r * k] != ref_bid[r]);
        float mx = -FLT_MAX;
        for (int j = 0; j < c_stride; ++j)
          if (gcands[r * c_stride + j] >= 0) mx = std::max(mx, glog[r * c_stride + j]);
        double sum = 0.0;
        for (int j = 0; j < c_stride; ++j)
          if (gcands[r * c_stride + j] >= 0) sum += std::exp(double(glog[r * c_stride + j] - mx));
        for (int p = 0; p < k; ++p) {
          if (p > 0) tbad += !(gprobs[r * k + p - 1] >= gprobs[r * k + p]);
          float found = -FLT_MAX;
          for (int j = 0; j < c_stride; ++j)
            if (gcands[r * c_stride + j] == int(gtop[r * k + p])) found = std::max(found, glog[r * c_stride + j]);
          const float ref_p = float(std::exp(double(found - mx)) / sum);
          tbad += std::fabs(gprobs[r * k + p] - ref_p) > 1e-4f;
        }
      }
      std::printf("binary_lm_head_topk (%dx%d, rows=%d, k=%d): %d bad %s\n", vocab, dim, rows, k, tbad,
                  tbad ? "FAIL" : "ok");
      fails += tbad;
      cudaFree(dlog), cudaFree(dprobs), cudaFree(dtop);
    }
    cudaEventDestroy(e0), cudaEventDestroy(e1);
    cudaFree(dtbl), cudaFree(dh), cudaFree(dbits), cudaFree(dscales), cudaFree(dcands), cudaFree(dscratch);
    cudaFree(dpairs), cudaFree(dtok), cudaFree(drec);
  }
  // Verify blz_bf16_softmax_topk against host reference
  {
    const int rows = 3, cols = 4099, k = 4, col0 = 100;
    std::vector<uint16_t> hlog(size_t(rows) * cols);
    for (auto& x : hlog) x = bf(n01(rng) * 3.0f);
    uint16_t* dlog = up(hlog);
    float* dprobs = nullptr;
    int64_t* dtok = nullptr;
    check(cudaMalloc(&dprobs, size_t(rows) * k * sizeof(float)), "malloc bf16 probs");
    check(cudaMalloc(&dtok, size_t(rows) * k * sizeof(int64_t)), "malloc bf16 tok");
    check(blz_bf16_softmax_topk(dlog, cols, rows, cols, col0, k, dprobs, dtok, 0), "bf16 softmax topk");
    check(cudaDeviceSynchronize(), "sync bf16 topk");
    const auto gp = down(dprobs, size_t(rows) * k);
    const auto gt = down(dtok, size_t(rows) * k);
    int bad = 0;
    for (int r = 0; r < rows; ++r) {
      std::vector<std::pair<float, int>> v(cols);
      float mx = -FLT_MAX;
      for (int j = 0; j < cols; ++j) {
        const float f = fb(hlog[size_t(r) * cols + j]);
        v[j] = {f, j};
        mx = std::max(mx, f);
      }
      double sum = 0.0;
      for (int j = 0; j < cols; ++j) sum += std::exp(double(v[j].first - mx));
      std::partial_sort(v.begin(), v.begin() + k, v.end(),
                        [](auto a, auto b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
      for (int p = 0; p < k; ++p) {
        const float rp = float(std::exp(double(v[p].first - mx)) / sum);
        bad += (gt[r * k + p] != int64_t(col0 + v[p].second)) || (std::fabs(gp[r * k + p] - rp) > 1e-4f);
      }
    }
    std::printf("bf16_softmax_topk (%dx%d, k=%d): %d bad %s\n", rows, cols, k, bad, bad ? "FAIL" : "ok");
    fails += bad;
    cudaFree(dlog), cudaFree(dprobs), cudaFree(dtok);
  }
  std::printf("%s\n", fails ? "FAILED" : "PASS");
  return fails ? 1 : 0;
}
