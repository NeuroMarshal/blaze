// blaze/ops.h against fp64/fp32 CPU references written from the Hugging Face Qwen3.5 implementation.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#include "blaze/fp8_linear.h"
#include "blaze/ops.h"
#include "blaze/vision.h"

#define CHECK_CUDA(x)                                                                    \
  do {                                                                                   \
    cudaError_t e_ = (x);                                                                \
    if (e_ != cudaSuccess) {                                                             \
      std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
      std::exit(1);                                                                      \
    }                                                                                    \
  } while (0)

static int g_fail = 0;
#define EXPECT(cond, ...)               \
  do {                                  \
    if (!(cond)) {                      \
      std::printf("FAIL: " __VA_ARGS__); \
      std::printf("\n");                \
      ++g_fail;                         \
    }                                   \
  } while (0)

static float bf(uint16_t b) {
  uint32_t u = uint32_t(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
static uint16_t to_bf(float f) {
  __nv_bfloat16 h = __float2bfloat16_rn(f);
  uint16_t b;
  std::memcpy(&b, &h, 2);
  return b;
}
static float rbf(float f) { return bf(to_bf(f)); }
static float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
static float silu(float x) { return x * sigmoid(x); }

template <typename T>
struct Dev {
  T* p = nullptr;
  size_t n = 0;
  explicit Dev(size_t n_) : n(n_) { CHECK_CUDA(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T))); }
  Dev(const std::vector<T>& h) : Dev(h.size()) { up(h); }
  ~Dev() { cudaFree(p); }
  void up(const std::vector<T>& h) { CHECK_CUDA(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); }
  std::vector<T> down() const {
    std::vector<T> h(n);
    CHECK_CUDA(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
  }
};

static std::mt19937 rng(7);
static std::vector<uint16_t> rand_bf(size_t n, float scale) {
  std::normal_distribution<float> d(0.0f, scale);
  std::vector<uint16_t> v(n);
  for (auto& x : v) x = to_bf(d(rng));
  return v;
}

static double max_rel(const std::vector<uint16_t>& got, const std::vector<float>& ref) {
  double mx = 0, ma = 1e-30;
  for (size_t i = 0; i < ref.size(); ++i) mx = std::max(mx, double(std::fabs(bf(got[i]) - ref[i]))), ma = std::max(ma, double(std::fabs(ref[i])));
  return mx / ma;
}

static void test_rmsnorm() {
  const int rows = 5, dim = 2048;
  auto x = rand_bf(rows * dim, 3.0f), res = rand_bf(rows * dim, 3.0f), w = rand_bf(dim, 0.1f);
  Dev<uint16_t> dx(x), dres(res), dw(w), dout(rows * dim);
  CHECK_CUDA(blz_rmsnorm(dx.p, dres.p, dw.p, 1e-6f, rows, dim, 1, dout.p, 0));
  std::vector<float> ref(rows * dim);
  std::vector<float> resref(rows * dim);
  for (int r = 0; r < rows; ++r) {
    double ss = 0;
    std::vector<float> h(dim);
    for (int i = 0; i < dim; ++i) h[i] = rbf(bf(x[r * dim + i]) + bf(res[r * dim + i])), ss += double(h[i]) * h[i], resref[r * dim + i] = h[i];
    const double inv = 1.0 / std::sqrt(ss / dim + 1e-6);
    for (int i = 0; i < dim; ++i) ref[r * dim + i] = float(h[i] * inv * (1.0 + bf(w[i])));
  }
  const double e = max_rel(dout.down(), ref), er = max_rel(dres.down(), resref);
  EXPECT(e < 8e-3 && er == 0, "rmsnorm: rel err %.2e, residual %.2e", e, er);
  std::printf("rmsnorm (residual, zero-centered): rel err %.2e\n", e);
}

static void test_attn_prep() {
  const int T = 3, H = 4, KVH = 2, D = 256, RD = 64;
  auto qg = rand_bf(T * H * 2 * D, 2.0f), k = rand_bf(T * KVH * D, 2.0f), qn = rand_bf(D, 0.1f), kn = rand_bf(D, 0.1f);
  std::vector<int64_t> pos = {0, 7, 123456};
  std::vector<float> inv(RD / 2);
  for (int i = 0; i < RD / 2; ++i) inv[i] = float(1.0 / std::pow(1e7, 2.0 * i / RD));
  Dev<uint16_t> dqg(qg), dk(k), dqn(qn), dkn(kn), dq(T * H * D), dg(T * H * D);
  Dev<int64_t> dpos(pos);
  Dev<float> dinv(inv);
  CHECK_CUDA(blz_attn_prep(dqg.p, int64_t(H) * 2 * D, dk.p, int64_t(KVH) * D, dpos.p, dqn.p, dkn.p, 1e-6f, 1, T, H, KVH, D, RD, dinv.p, 1.0f, dq.p, dg.p, 0));
  auto ref_row = [&](const uint16_t* src, const std::vector<uint16_t>& nw, int64_t p, std::vector<float>& out) {
    double ss = 0;
    for (int i = 0; i < D; ++i) ss += double(bf(src[i])) * bf(src[i]);
    const double invn = 1.0 / std::sqrt(ss / D + 1e-6);
    std::vector<float> n(D);
    for (int i = 0; i < D; ++i) n[i] = rbf(float(bf(src[i]) * invn * (1.0 + bf(nw[i]))));
    out.assign(n.begin(), n.end());
    for (int i = 0; i < RD / 2; ++i) {
      const float f = float(p) * inv[i];
      const float c = std::cos(f), s = std::sin(f);
      out[i] = n[i] * c - n[i + RD / 2] * s;
      out[i + RD / 2] = n[i + RD / 2] * c + n[i] * s;
    }
  };
  const auto gq = dq.down(), gk = dk.down(), gg = dg.down();
  double eq = 0, ek = 0;
  int gate_bad = 0;
  for (int t = 0; t < T; ++t) {
    for (int h = 0; h < H; ++h) {
      std::vector<float> r;
      ref_row(&qg[(t * H + h) * 2 * D], qn, pos[t], r);
      for (int i = 0; i < D; ++i) eq = std::max(eq, double(std::fabs(bf(gq[(t * H + h) * D + i]) - r[i])));
      for (int i = 0; i < D; ++i) gate_bad += gg[(t * H + h) * D + i] != qg[(t * H + h) * 2 * D + D + i];
    }
    for (int h = 0; h < KVH; ++h) {
      std::vector<float> r;
      ref_row(&k[(t * KVH + h) * D], kn, pos[t], r);
      for (int i = 0; i < D; ++i) ek = std::max(ek, double(std::fabs(bf(gk[(t * KVH + h) * D + i]) - r[i])));
    }
  }
  EXPECT(eq < 0.05 && ek < 0.05 && gate_bad == 0, "attn_prep: q err %.3e, k err %.3e, gate mismatches %d", eq, ek, gate_bad);
  std::printf("attn_prep (qk norm, rope 64/256 incl. position 123456): max abs err q %.2e, k %.2e\n", eq, ek);
}

// M-RoPE: with the three position streams equal the kernel is the text kernel bit for bit; with different streams every
// frequency rotates by its own stream (interleaved t h w t h w ... with sections [11, 11, 10] of 32).
static void test_attn_prep_mrope() {
  const int T = 5, H = 4, KVH = 2, D = 256, RD = 64;
  auto qg = rand_bf(T * H * 2 * D, 2.0f), k = rand_bf(T * KVH * D, 2.0f), qn = rand_bf(D, 0.1f), kn = rand_bf(D, 0.1f);
  std::vector<int64_t> pos = {0, 7, 100, 101, 5000}, ph = {0, 7, 103, 105, 5000}, pw = {0, 7, 100, 108, 5003};
  std::vector<float> inv(RD / 2);
  std::vector<uint8_t> comp(RD / 2);
  const int sec[3] = {11, 11, 10};
  for (int i = 0; i < RD / 2; ++i) {
    inv[i] = float(1.0 / std::pow(1e7, 2.0 * i / RD));
    comp[i] = (i % 3 == 1 && i < 3 * sec[1]) ? 1 : (i % 3 == 2 && i < 3 * sec[2]) ? 2 : 0;
  }
  Dev<uint16_t> dqg(qg), dk(k), dk2(k), dqn(qn), dkn(kn), dq(T * H * D), dg(T * H * D), dq2(T * H * D), dg2(T * H * D);
  Dev<int64_t> dpos(pos), dph(ph), dpw(pw);
  Dev<float> dinv(inv);
  Dev<uint8_t> dcomp(comp);
  CHECK_CUDA(blz_attn_prep(dqg.p, int64_t(H) * 2 * D, dk.p, int64_t(KVH) * D, dpos.p, dqn.p, dkn.p, 1e-6f, 1, T, H, KVH, D, RD, dinv.p, 1.0f, dq.p, dg.p, 0));
  // equal streams
  CHECK_CUDA(blz_attn_prep_mrope(dqg.p, int64_t(H) * 2 * D, dk2.p, int64_t(KVH) * D, dpos.p, dpos.p, dpos.p, dcomp.p, dqn.p, dkn.p, 1e-6f, 1, T, H, KVH, D, RD, dinv.p, 1.0f, dq2.p, dg2.p, 0));
  const auto a = dq.down(), b = dq2.down(), ka = dk.down(), kb = dk2.down();
  int diff = 0;
  for (size_t i = 0; i < a.size(); ++i) diff += a[i] != b[i];
  for (size_t i = 0; i < ka.size(); ++i) diff += ka[i] != kb[i];
  EXPECT(diff == 0, "attn_prep_mrope with equal streams differs from attn_prep in %d values", diff);
  // different streams against the host reference
  Dev<uint16_t> dk3(k), dq3(T * H * D), dg3(T * H * D);
  CHECK_CUDA(blz_attn_prep_mrope(dqg.p, int64_t(H) * 2 * D, dk3.p, int64_t(KVH) * D, dpos.p, dph.p, dpw.p, dcomp.p, dqn.p, dkn.p, 1e-6f, 1, T, H, KVH, D, RD, dinv.p, 1.0f, dq3.p, dg3.p, 0));
  const auto gq = dq3.down();
  double eq = 0;
  for (int t = 0; t < T; ++t) {
    const int64_t p3[3] = {pos[t], ph[t], pw[t]};
    for (int h = 0; h < H; ++h) {
      const uint16_t* src = &qg[(t * H + h) * 2 * D];
      double ss = 0;
      for (int i = 0; i < D; ++i) ss += double(bf(src[i])) * bf(src[i]);
      const double invn = 1.0 / std::sqrt(ss / D + 1e-6);
      std::vector<float> n(D), out(D);
      for (int i = 0; i < D; ++i) n[i] = rbf(float(bf(src[i]) * invn * (1.0 + bf(qn[i]))));
      out = n;
      for (int i = 0; i < RD / 2; ++i) {
        const float f = float(p3[comp[i]]) * inv[i];
        const float c = std::cos(f), s = std::sin(f);
        out[i] = n[i] * c - n[i + RD / 2] * s;
        out[i + RD / 2] = n[i + RD / 2] * c + n[i] * s;
      }
      for (int i = 0; i < D; ++i) eq = std::max(eq, double(std::fabs(bf(gq[(t * H + h) * D + i]) - out[i])));
    }
  }
  EXPECT(eq < 0.05, "attn_prep_mrope: q err %.3e", eq);
  std::printf("attn_prep_mrope (streams t h w interleaved, 11/11/10): equal streams bit-identical, max abs err q %.2e\n", eq);
}

static void test_router() {
  const int T = 9, E = 256, K = 8;
  auto logits = rand_bf(T * E, 2.0f);
  Dev<uint16_t> dl(logits);
  Dev<int32_t> dids(T * K);
  Dev<float> dw(T * K);
  CHECK_CUDA(blz_router_topk(dl.p, E, T, E, K, 1, dids.p, dw.p, 0));
  const auto ids = dids.down();
  const auto w = dw.down();
  int bad = 0;
  double werr = 0;
  for (int t = 0; t < T; ++t) {
    std::vector<double> p(E);
    double mx = -1e30, sum = 0;
    for (int e = 0; e < E; ++e) mx = std::max(mx, double(bf(logits[t * E + e])));
    for (int e = 0; e < E; ++e) p[e] = std::exp(bf(logits[t * E + e]) - mx), sum += p[e];
    std::vector<int> order(E);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return p[a] > p[b]; });
    double top = 0;
    for (int r = 0; r < K; ++r) top += p[order[r]];
    for (int r = 0; r < K; ++r) {
      bad += ids[t * K + r] != order[r];
      werr = std::max(werr, std::fabs(w[t * K + r] - p[order[r]] / top));
    }
  }
  EXPECT(bad == 0 && werr < 1e-5, "router: %d wrong ids, weight err %.2e", bad, werr);
  std::printf("router softmax top-8 of 256: %d wrong ids, weight err %.2e\n", bad, werr);
}

// Reference GDN layer core: conv (with state) + gating + recurrent delta rule, per HF formulas.
static void test_gdn() {
  for (int k : {2, 4, 8}) {
    constexpr int rows = 97, channels = 131, ld = 143;
    auto initial = rand_bf(2 * channels * (k - 1), 1.0f);
    Dev<uint16_t> x(rand_bf(rows * ld, 1.0f)), weights(rand_bf(channels * k, 0.5f));
    Dev<uint16_t> serial(initial), tiled(initial), y(rows * channels), ref(rows * channels);
    Dev<int32_t> starts(std::vector<int32_t>{0, rows}), slots(std::vector<int32_t>{1});
    CHECK_CUDA(blz_gdn_conv(x.p, ld, starts.p, slots.p, 1, channels, k, weights.p, serial.p, ref.p, 0));
    CHECK_CUDA(blz_gdn_conv_prefill(x.p, ld, starts.p, slots.p, rows, channels, k, weights.p, tiled.p, y.p, 0));
    EXPECT(y.down() == ref.down() && tiled.down() == serial.down(), "tiled GDN conv, kernel %d", k);
  }

  const int KH = 2, VH = 4, DK = 128, DV = 64, KER = 4;
  const int C = 2 * KH * DK + VH * DV;
  const std::vector<int32_t> starts = {0, 5, 6, 13};  // three sequences: 5, 1, 7 tokens
  const std::vector<int32_t> slots = {2, 0, 1};
  const int S = 3, T = starts.back(), NSLOT = 3;
  auto x = rand_bf(T * C, 1.0f), wconv = rand_bf(C * KER, 0.5f);
  auto conv_state = rand_bf(NSLOT * C * (KER - 1), 1.0f);
  auto a = rand_bf(T * VH, 1.0f), b = rand_bf(T * VH, 1.0f), alog = rand_bf(VH, 0.5f), dtb = rand_bf(VH, 0.5f);
  std::normal_distribution<float> nd(0.0f, 0.05f);
  std::vector<float> state(NSLOT * VH * DK * DV);
  for (auto& v : state) v = nd(rng);

  Dev<uint16_t> dx(x), dw(wconv), dcs(conv_state), dconv(T * C), da(a), db(b), dal(alog), ddt(dtb), dout(T * VH * DV);
  Dev<int32_t> dst(starts), dsl(slots);
  Dev<float> dg(T * VH), dbeta(T * VH), dstate(state);
  CHECK_CUDA(blz_gdn_conv(dx.p, C, dst.p, dsl.p, S, C, KER, dw.p, dcs.p, dconv.p, 0));
  CHECK_CUDA(blz_gdn_gate(da.p, VH, db.p, VH, dal.p, ddt.p, T, VH, dg.p, dbeta.p, 0));
  CHECK_CUDA(blz_gdn_recurrent(dconv.p, dg.p, dbeta.p, dst.p, dsl.p, S, T, KH, VH, DK, DV, dstate.p, dout.p, 0));

  // reference
  std::vector<float> conv(T * C), cs(conv_state.size());
  for (size_t i = 0; i < cs.size(); ++i) cs[i] = bf(conv_state[i]);
  for (int s = 0; s < S; ++s) {
    for (int c = 0; c < C; ++c) {
      std::vector<float> hist(cs.begin() + (slots[s] * C + c) * (KER - 1), cs.begin() + (slots[s] * C + c + 1) * (KER - 1));
      for (int t = starts[s]; t < starts[s + 1]; ++t) {
        const float xt = bf(x[t * C + c]);
        float acc = bf(wconv[c * KER + KER - 1]) * xt;
        for (int j = 0; j < KER - 1; ++j) acc += bf(wconv[c * KER + j]) * hist[j];
        conv[t * C + c] = rbf(silu(rbf(acc)));
        hist.erase(hist.begin());
        hist.push_back(xt);
      }
    }
  }
  std::vector<float> ref(T * VH * DV);
  std::vector<double> st(state.begin(), state.end());
  for (int s = 0; s < S; ++s) {
    for (int t = starts[s]; t < starts[s + 1]; ++t) {
      for (int h = 0; h < VH; ++h) {
        const int kh = h / (VH / KH);
        const float* q = &conv[t * C + kh * DK];
        const float* k = &conv[t * C + KH * DK + kh * DK];
        const float* v = &conv[t * C + 2 * KH * DK + h * DV];
        double qq = 0, kk = 0;
        for (int i = 0; i < DK; ++i) qq += double(q[i]) * q[i], kk += double(k[i]) * k[i];
        const double iq = 1.0 / std::sqrt(qq + 1e-6) / std::sqrt(double(DK)), ik = 1.0 / std::sqrt(kk + 1e-6);
        const double xa = bf(a[t * VH + h]) + bf(dtb[h]);
        const double g = -std::exp(double(bf(alog[h]))) * std::log1p(std::exp(xa));
        const double beta = rbf(sigmoid(bf(b[t * VH + h])));
        double* S2 = &st[(size_t(slots[s]) * VH + h) * DK * DV];
        for (int i = 0; i < DK * DV; ++i) S2[i] *= std::exp(g);
        for (int j = 0; j < DV; ++j) {
          double kv = 0;
          for (int i = 0; i < DK; ++i) kv += S2[i * DV + j] * k[i] * ik;
          const double delta = (v[j] - kv) * beta;
          for (int i = 0; i < DK; ++i) S2[i * DV + j] += k[i] * ik * delta;
        }
        for (int j = 0; j < DV; ++j) {
          double o = 0;
          for (int i = 0; i < DK; ++i) o += S2[i * DV + j] * q[i] * iq;
          ref[(t * VH + h) * DV + j] = float(o);
        }
      }
    }
  }
  const double econv = max_rel(dconv.down(), conv), eout = max_rel(dout.down(), ref);
  const auto gstate = dstate.down();
  double es = 0, ms = 1e-30;
  for (size_t i = 0; i < st.size(); ++i) es = std::max(es, std::fabs(gstate[i] - st[i])), ms = std::max(ms, std::fabs(st[i]));
  EXPECT(econv < 1e-2 && eout < 2e-2 && es / ms < 1e-3, "gdn: conv %.2e, out %.2e, state %.2e", econv, eout, es / ms);
  std::printf("gdn conv + gate + recurrent (3 sequences, GQA 2): rel err conv %.2e, out %.2e, state %.2e\n", econv, eout, es / ms);

  // Batched state-only GDN commit: bit-exact parity vs sequential blz_gdn_conv_ex + blz_gdn_recurrent_ex
  {
    const int L = 4, bKH = 2, bVH = 4, bDK = 128, bDV = 64, bKER = 4;
    const int bC = 2 * bKH * bDK + bVH * bDV;
    const int rows = 12, offset = 3, accepted = 5, slot = 2, nslots = 4;
    std::vector<Dev<uint16_t>> ref_qkv, ref_w, ref_cs, bat_qkv, bat_w, bat_cs;
    std::vector<Dev<float>> ref_g, ref_b, ref_st, bat_g, bat_b, bat_st;
    ref_qkv.reserve(L); ref_w.reserve(L); ref_cs.reserve(L);
    bat_qkv.reserve(L); bat_w.reserve(L); bat_cs.reserve(L);
    ref_g.reserve(L); ref_b.reserve(L); ref_st.reserve(L);
    bat_g.reserve(L); bat_b.reserve(L); bat_st.reserve(L);
    std::vector<uint16_t*> p_qkv(L), p_cs(L);
    std::vector<const uint16_t*> p_qkv_c(L), p_w(L);
    std::vector<const float*> p_g(L), p_b(L);
    std::vector<float*> p_st(L);
    for (int l = 0; l < L; ++l) {
      auto v_qkv = rand_bf(rows * bC, 1.0f), v_w = rand_bf(bC * bKER, 0.5f);
      auto v_cs = rand_bf(nslots * bC * (bKER - 1), 1.0f);
      std::vector<float> v_g(rows * bVH), v_b(rows * bVH), v_st(nslots * bVH * bDK * bDV);
      for (auto& v : v_g) v = -0.05f - 0.1f * std::fabs(nd(rng));
      for (auto& v : v_b) v = 0.2f + 0.5f * std::fabs(nd(rng));
      for (auto& v : v_st) v = nd(rng);
      ref_qkv.emplace_back(v_qkv); ref_w.emplace_back(v_w); ref_cs.emplace_back(v_cs);
      bat_qkv.emplace_back(v_qkv); bat_w.emplace_back(v_w); bat_cs.emplace_back(v_cs);
      ref_g.emplace_back(v_g); ref_b.emplace_back(v_b); ref_st.emplace_back(v_st);
      bat_g.emplace_back(v_g); bat_b.emplace_back(v_b); bat_st.emplace_back(v_st);
      p_qkv[l] = bat_qkv[l].p; p_qkv_c[l] = bat_qkv[l].p; p_w[l] = bat_w[l].p; p_cs[l] = bat_cs[l].p;
      p_g[l] = bat_g[l].p; p_b[l] = bat_b[l].p; p_st[l] = bat_st[l].p;
    }
    Dev<int32_t> meta(std::vector<int32_t>{offset, offset + accepted, slot});
    Dev<int32_t> ref_starts(std::vector<int32_t>{offset, offset + accepted}), ref_slots(std::vector<int32_t>{slot});
    Dev<uint16_t> tmp_conv(rows * bC), tmp_out(rows * bVH * bDV);
    for (int l = 0; l < L; ++l) {
      CHECK_CUDA(blz_gdn_conv_ex(ref_qkv[l].p, bC, ref_starts.p, ref_slots.p, 1, bC, bKER, ref_w[l].p, ref_cs[l].p,
                                 tmp_conv.p, 1, 0));
      CHECK_CUDA(blz_gdn_recurrent_ex(tmp_conv.p, ref_g[l].p, ref_b[l].p, ref_starts.p, ref_slots.p, 1, 0, bKH, bVH,
                                      bDK, bDV, ref_st[l].p, tmp_out.p, 1, 0));
    }
    Dev<uint16_t*> d_qkv(p_qkv), d_cs(p_cs);
    Dev<const uint16_t*> d_qkv_c(p_qkv_c), d_w(p_w);
    Dev<const float*> d_g(p_g), d_b(p_b);
    Dev<float*> d_st(p_st);
    CHECK_CUDA(blz_gdn_conv_commit_batch(d_qkv.p, d_w.p, d_cs.p, L, meta.p, bC, bKER, 0));
    CHECK_CUDA(blz_gdn_recurrent_commit_batch(d_qkv_c.p, d_g.p, d_b.p, d_st.p, L, meta.p, bKH, bVH, bDK, bDV, 0));
    int bad_layers = 0;
    for (int l = 0; l < L; ++l) {
      bad_layers += ref_cs[l].down() != bat_cs[l].down();
      bad_layers += ref_st[l].down() != bat_st[l].down();
    }
    EXPECT(bad_layers == 0, "gdn commit batch: %d mismatched layers", bad_layers);
    std::printf("gdn commit batch (4 layers, offset=3, accepted=5): bit-exact (%d mismatched layers)\n", bad_layers);
  }

  // Chunked WY Tensor-Core GDN prefill parity & benchmark (T=197 partial chunk + T=4096 Qwen4 shape)
  for (int cT : {197, 4096}) {
    const int cKH = 16, cVH = 16, cDK = 128, cDV = 128;
    const int cLD = 2 * cKH * cDK + cVH * cDV;
    auto qkv_h = rand_bf(cT * cLD, 0.5f);
    std::uniform_real_distribution<float> gd(-0.4f, -0.01f), bd(0.05f, 0.9f);
    std::vector<float> g_h(cT * cVH), b_h(cT * cVH), st_h(cVH * cDK * cDV);
    for (auto& v : g_h) v = gd(rng);
    for (auto& v : b_h) v = bd(rng);
    for (auto& v : st_h) v = nd(rng);
    Dev<uint16_t> dqkv(qkv_h), dout_ref(cT * cVH * cDV), dout_wy(cT * cVH * cDV);
    Dev<float> dg_c(g_h), db_c(b_h), dst_ref(st_h), dst_wy(st_h);
    Dev<int32_t> dstarts(std::vector<int32_t>{0, cT}), dslots(std::vector<int32_t>{0});
    // nullptr forces exact scalar reference kernel; caller-owned workspace dispatches Chunked WY Tensor-Core prefill
    const size_t ws_bytes = blz_gdn_prefill_workspace_bytes(cT, cVH, cDV);
    Dev<uint8_t> dws(ws_bytes > 0 ? ws_bytes : 1);
    CHECK_CUDA(blz_gdn_recurrent_ex(dqkv.p, dg_c.p, db_c.p, dstarts.p, dslots.p, 1, 0, cKH, cVH, cDK, cDV, dst_ref.p,
                                    dout_ref.p, 1, 0));
    CHECK_CUDA(blz_gdn_recurrent_ws(dqkv.p, dg_c.p, db_c.p, dstarts.p, dslots.p, 1, cT, cKH, cVH, cDK, cDV, dst_wy.p,
                                    dout_wy.p, 1, dws.p, ws_bytes, 0));
    const auto oref = dout_ref.down(), owy = dout_wy.down();
    const auto sref = dst_ref.down(), swy = dst_wy.down();
    double oe = 0, om = 1e-30, se = 0, sm = 1e-30;
    for (size_t i = 0; i < oref.size(); ++i) {
      double a = bf(oref[i]), b = bf(owy[i]);
      oe = std::max(oe, std::fabs(a - b));
      om = std::max(om, std::fabs(a));
    }
    for (size_t i = 0; i < sref.size(); ++i) {
      se = std::max(se, std::fabs(double(sref[i]) - double(swy[i])));
      sm = std::max(sm, std::fabs(double(sref[i])));
    }
    EXPECT(oe / om < 2.5e-2 && se / sm < 2.5e-2, "gdn chunked WY T=%d: out rel %.2e, state rel %.2e", cT, oe / om,
           se / sm);
    if (cT == 4096) {
      cudaEvent_t e0, e1;
      cudaEventCreate(&e0);
      cudaEventCreate(&e1);
      const int iters = 10;
      cudaEventRecord(e0);
      for (int it = 0; it < iters; ++it)
        CHECK_CUDA(blz_gdn_recurrent_ex(dqkv.p, dg_c.p, db_c.p, dstarts.p, dslots.p, 1, 0, cKH, cVH, cDK, cDV,
                                        dst_ref.p, dout_ref.p, 1, 0));
      cudaEventRecord(e1);
      cudaEventSynchronize(e1);
      float ms_ref = 0;
      cudaEventElapsedTime(&ms_ref, e0, e1);
      cudaEventRecord(e0);
      for (int it = 0; it < iters; ++it)
        CHECK_CUDA(blz_gdn_recurrent_ws(dqkv.p, dg_c.p, db_c.p, dstarts.p, dslots.p, 1, cT, cKH, cVH, cDK, cDV,
                                        dst_wy.p, dout_wy.p, 1, dws.p, ws_bytes, 0));
      cudaEventRecord(e1);
      cudaEventSynchronize(e1);
      float ms_wy = 0;
      cudaEventElapsedTime(&ms_wy, e0, e1);
      cudaEventDestroy(e0);
      cudaEventDestroy(e1);
      std::printf("gdn chunked WY T=%d (16h x 128d): out rel %.2e, state rel %.2e | scalar %.2f ms -> WY %.2f ms (%.2fx)\n",
                  cT, oe / om, se / sm, ms_ref / iters, ms_wy / iters, ms_ref / ms_wy);
    } else {
      std::printf("gdn chunked WY T=%d (partial chunk): out rel %.2e, state rel %.2e\n", cT, oe / om, se / sm);
    }
  }

  // GDP multi-update (U=3) chunked WY prefill parity + batched commit parity (Mistral5 Nano shape: 24h x 128d)
  for (int cT : {21, 22, 65, 256, 2048}) {
    const int U = 3, cKH = 24, cVH = 24, cDK = 128, cDV = 128;
    const int cLD = (1 + U) * cKH * cDK + U * cVH * cDV;
    auto qkv_h = rand_bf(cT * cLD, 0.5f);
    std::uniform_real_distribution<float> gd(-0.4f, -0.01f), bd(0.05f, 0.9f);
    std::vector<float> g_h(cT * cVH), b_h(cT * cVH * U), st_h(cVH * cDK * cDV);
    for (auto& v : g_h) v = gd(rng);
    for (auto& v : b_h) v = bd(rng);
    for (auto& v : st_h) v = nd(rng);
    Dev<uint16_t> dqkv(qkv_h), dout_ref(cT * cVH * cDV), dout_wy(cT * cVH * cDV);
    Dev<float> dg_c(g_h), db_c(b_h), dst_ref(st_h), dst_wy(st_h);
    Dev<int32_t> dstarts(std::vector<int32_t>{0, cT}), dslots(std::vector<int32_t>{0});
    const size_t ws_bytes = blz_gdn_prefill_workspace_bytes(cT * U, cVH, cDV);
    Dev<uint8_t> dws(ws_bytes > 0 ? ws_bytes : 1);
    CHECK_CUDA(blz_gdn_multi_update(dqkv.p, dg_c.p, db_c.p, dstarts.p, dslots.p, 1, cKH, cVH, cDK, cDV, U,
                                    dst_ref.p, dout_ref.p, 1, 0));
    CHECK_CUDA(blz_gdn_multi_update_ws(dqkv.p, dg_c.p, db_c.p, dstarts.p, dslots.p, 1, cT, cKH, cVH, cDK, cDV, U,
                                       dst_wy.p, dout_wy.p, 1, dws.p, ws_bytes, 0));
    const auto oref = dout_ref.down(), owy = dout_wy.down();
    const auto sref = dst_ref.down(), swy = dst_wy.down();
    double oe = 0, om = 1e-30, se = 0, sm = 1e-30;
    for (size_t i = 0; i < oref.size(); ++i) {
      double a = bf(oref[i]), b = bf(owy[i]);
      oe = std::max(oe, std::fabs(a - b));
      om = std::max(om, std::fabs(a));
    }
    for (size_t i = 0; i < sref.size(); ++i) {
      se = std::max(se, std::fabs(double(sref[i]) - double(swy[i])));
      sm = std::max(sm, std::fabs(double(sref[i])));
    }
    EXPECT(oe / om < 2.5e-2 && se / sm < 2.5e-2, "gdp U=3 chunked WY T=%d: out rel %.2e, state rel %.2e", cT,
           oe / om, se / sm);
    if (cT == 2048) {
      cudaEvent_t e0, e1;
      cudaEventCreate(&e0);
      cudaEventCreate(&e1);
      const int iters = 5;
      cudaEventRecord(e0);
      for (int it = 0; it < iters; ++it)
        CHECK_CUDA(blz_gdn_multi_update(dqkv.p, dg_c.p, db_c.p, dstarts.p, dslots.p, 1, cKH, cVH, cDK, cDV, U,
                                        dst_ref.p, dout_ref.p, 1, 0));
      cudaEventRecord(e1);
      cudaEventSynchronize(e1);
      float ms_ref = 0;
      cudaEventElapsedTime(&ms_ref, e0, e1);
      cudaEventRecord(e0);
      for (int it = 0; it < iters; ++it)
        CHECK_CUDA(blz_gdn_multi_update_ws(dqkv.p, dg_c.p, db_c.p, dstarts.p, dslots.p, 1, cT, cKH, cVH, cDK, cDV, U,
                                           dst_wy.p, dout_wy.p, 1, dws.p, ws_bytes, 0));
      cudaEventRecord(e1);
      cudaEventSynchronize(e1);
      float ms_wy = 0;
      cudaEventElapsedTime(&ms_wy, e0, e1);
      cudaEventDestroy(e0);
      cudaEventDestroy(e1);
      std::printf("gdp U=3 chunked WY T=%d (24h x 128d): out rel %.2e, state rel %.2e | scalar %.2f ms -> WY %.2f ms (%.2fx)\n",
                  cT, oe / om, se / sm, ms_ref / iters, ms_wy / iters, ms_ref / ms_wy);
    } else {
      std::printf("gdp U=3 chunked WY T=%d: out rel %.2e, state rel %.2e\n", cT, oe / om, se / sm);
    }
  }

  // Batched GDP multi-update commit (U=3): bit-exact parity vs sequential blz_gdn_conv_ex + blz_gdn_multi_update
  {
    const int L = 3, U = 3, bKH = 2, bVH = 4, bDK = 128, bDV = 64, bKER = 4;
    const int bC = (1 + U) * bKH * bDK + U * bVH * bDV;
    const int rows = 10, offset = 2, accepted = 4, slot = 1, nslots = 3;
    std::vector<Dev<uint16_t>> ref_qkv, ref_w, ref_cs, bat_qkv, bat_w, bat_cs;
    std::vector<Dev<float>> ref_g, ref_b, ref_st, bat_g, bat_b, bat_st;
    ref_qkv.reserve(L); ref_w.reserve(L); ref_cs.reserve(L);
    bat_qkv.reserve(L); bat_w.reserve(L); bat_cs.reserve(L);
    ref_g.reserve(L); ref_b.reserve(L); ref_st.reserve(L);
    bat_g.reserve(L); bat_b.reserve(L); bat_st.reserve(L);
    std::vector<uint16_t*> p_qkv(L), p_cs(L);
    std::vector<const uint16_t*> p_qkv_c(L), p_w(L);
    std::vector<const float*> p_g(L), p_b(L);
    std::vector<float*> p_st(L);
    for (int l = 0; l < L; ++l) {
      auto v_qkv = rand_bf(rows * bC, 1.0f), v_w = rand_bf(bC * bKER, 0.5f);
      auto v_cs = rand_bf(nslots * bC * (bKER - 1), 1.0f);
      std::vector<float> v_g(rows * bVH), v_b(rows * bVH * U), v_st(nslots * bVH * bDK * bDV);
      for (auto& v : v_g) v = -0.05f - 0.1f * std::fabs(nd(rng));
      for (auto& v : v_b) v = 0.2f + 0.5f * std::fabs(nd(rng));
      for (auto& v : v_st) v = nd(rng);
      ref_qkv.emplace_back(v_qkv); ref_w.emplace_back(v_w); ref_cs.emplace_back(v_cs);
      bat_qkv.emplace_back(v_qkv); bat_w.emplace_back(v_w); bat_cs.emplace_back(v_cs);
      ref_g.emplace_back(v_g); ref_b.emplace_back(v_b); ref_st.emplace_back(v_st);
      bat_g.emplace_back(v_g); bat_b.emplace_back(v_b); bat_st.emplace_back(v_st);
      p_qkv[l] = bat_qkv[l].p; p_qkv_c[l] = bat_qkv[l].p; p_w[l] = bat_w[l].p; p_cs[l] = bat_cs[l].p;
      p_g[l] = bat_g[l].p; p_b[l] = bat_b[l].p; p_st[l] = bat_st[l].p;
    }
    Dev<int32_t> meta(std::vector<int32_t>{offset, offset + accepted, slot});
    Dev<int32_t> ref_starts(std::vector<int32_t>{offset, offset + accepted}), ref_slots(std::vector<int32_t>{slot});
    Dev<uint16_t> tmp_conv(rows * bC), tmp_out(rows * bVH * bDV);
    for (int l = 0; l < L; ++l) {
      CHECK_CUDA(blz_gdn_conv_ex(ref_qkv[l].p, bC, ref_starts.p, ref_slots.p, 1, bC, bKER, ref_w[l].p, ref_cs[l].p,
                                 tmp_conv.p, 1, 0));
      CHECK_CUDA(blz_gdn_multi_update(tmp_conv.p, ref_g[l].p, ref_b[l].p, ref_starts.p, ref_slots.p, 1, bKH, bVH,
                                      bDK, bDV, U, ref_st[l].p, tmp_out.p, 1, 0));
    }
    Dev<uint16_t*> d_qkv(p_qkv), d_cs(p_cs);
    Dev<const uint16_t*> d_qkv_c(p_qkv_c), d_w(p_w);
    Dev<const float*> d_g(p_g), d_b(p_b);
    Dev<float*> d_st(p_st);
    CHECK_CUDA(blz_gdn_conv_commit_batch(d_qkv.p, d_w.p, d_cs.p, L, meta.p, bC, bKER, 0));
    CHECK_CUDA(blz_gdn_recurrent_commit_batch_ex(d_qkv_c.p, d_g.p, d_b.p, d_st.p, L, meta.p, bKH, bVH, bDK, bDV, U, 0));
    int bad_layers = 0;
    for (int l = 0; l < L; ++l) {
      bad_layers += ref_cs[l].down() != bat_cs[l].down();
      bad_layers += ref_st[l].down() != bat_st[l].down();
    }
    EXPECT(bad_layers == 0, "gdp U=3 commit batch: %d mismatched layers", bad_layers);
    std::printf("gdp U=3 commit batch (3 layers, offset=2, accepted=4): bit-exact (%d mismatched layers)\n", bad_layers);
  }
}

static void test_gemm() {
  const int M = 7, N = 300, K = 2048;
  auto x = rand_bf(M * K, 1.0f), w = rand_bf(N * K, 0.05f);
  Dev<uint16_t> dx(x), dw(w), dout(M * N);
  blz_gemm* g = nullptr;
  EXPECT(blz_gemm_create(&g) == 0, "gemm create");
  CHECK_CUDA(blz_gemm_bf16(g, dx.p, K, dw.p, dout.p, N, M, N, K, 0));
  std::vector<float> ref(M * N);
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) {
      double acc = 0;
      for (int k = 0; k < K; ++k) acc += double(bf(x[m * K + k])) * bf(w[n * K + k]);
      ref[m * N + n] = float(acc);
    }
  const double e = max_rel(dout.down(), ref);
  EXPECT(e < 1e-2, "gemm: rel err %.2e", e);
  std::printf("gemm bf16 7x300x2048: rel err %.2e\n", e);
  blz_gemm_destroy(g);
}

static void test_fp8_dequant() {
  const int N = 256, K = 384;
  std::vector<uint8_t> w(N * K);
  for (auto& v : w) v = uint8_t(rng() & 0x7e);  // finite positive and negative codes
  auto scale = rand_bf((N / 128) * (K / 128), 0.01f);
  Dev<uint8_t> dw(w);
  Dev<uint16_t> ds(scale), dout(N * K);
  CHECK_CUDA(blz_fp8_block_dequant(dw.p, ds.p, 0, N, K, 128, 128, dout.p, 0));
  const auto got = dout.down();
  int bad = 0;
  for (int r = 0; r < N; ++r)
    for (int c = 0; c < K; ++c) {
      __nv_fp8_e4m3 q;
      q.__x = w[r * K + c];
      bad += got[r * K + c] != to_bf(float(q) * bf(scale[(r / 128) * (K / 128) + c / 128]));
    }
  EXPECT(bad == 0, "fp8 dequant: %d mismatches", bad);
  std::printf("fp8 block dequant: %d mismatches\n", bad);
}

static void test_pixtral_vision() {
  // 1. Pixtral 2D complex RoPE + QKV split
  {
    const int gh = 4, gw = 6, n = gh * gw, heads = 4, hd = 128, width = heads * hd;
    const float theta = 10000.0f;
    auto qkv = rand_bf(n * 3 * width, 1.0f);
    Dev<uint16_t> dqkv(qkv), dq(n * width), dk(n * width), dv(n * width);
    CHECK_CUDA(blz_vis_pixtral_qkv_rope(dqkv.p, gh, gw, heads, hd, theta, dq.p, dk.p, dv.p, 0));
    auto got_q = dq.down(), got_k = dk.down(), got_v = dv.down();
    std::vector<float> ref_q(n * width), ref_k(n * width), ref_v(n * width);
    for (int i = 0; i < n; ++i) {
      const int row = i / gw, col = i % gw;
      for (int h = 0; h < heads; ++h) {
        for (int p = 0; p < hd / 2; ++p) {
          const bool is_row = p < hd / 4;
          const float pos = float(is_row ? row : col);
          const int freq_idx = is_row ? (4 * p) : (4 * (p - hd / 4) + 2);
          const double inv = 1.0 / std::pow(double(theta), double(freq_idx) / double(hd));
          const float c = float(std::cos(pos * inv)), s = float(std::sin(pos * inv));
          for (int t = 0; t < 2; ++t) {
            const int base = i * 3 * width + t * width + h * hd;
            const float re = bf(qkv[base + 2 * p]), im = bf(qkv[base + 2 * p + 1]);
            auto& ref = (t == 0 ? ref_q : ref_k);
            ref[i * width + h * hd + 2 * p] = re * c - im * s;
            ref[i * width + h * hd + 2 * p + 1] = re * s + im * c;
          }
        }
        for (int d = 0; d < hd; ++d) ref_v[i * width + h * hd + d] = bf(qkv[i * 3 * width + 2 * width + h * hd + d]);
      }
    }
    const double eq = max_rel(got_q, ref_q), ek = max_rel(got_k, ref_k), ev = max_rel(got_v, ref_v);
    EXPECT(eq < 1e-2 && ek < 1e-2 && ev == 0.0, "pixtral qkv_rope: q=%.2e k=%.2e v=%.2e", eq, ek, ev);
    std::printf("pixtral qkv_rope (4x6, 4h x 128d): q=%.2e k=%.2e v=%.2e\n", eq, ek, ev);
  }
  // 2. Vision bidirectional attention at head_dim = 128 (kBK = 32)
  {
    const int n = 77, heads = 4, hd = 128, width = heads * hd;
    auto q = rand_bf(n * width, 0.5f), k = rand_bf(n * width, 0.5f), v = rand_bf(n * width, 0.5f);
    Dev<uint16_t> dq(q), dk(k), dv(v), dout(n * width);
    CHECK_CUDA(blz_vis_attention(dq.p, dk.p, dv.p, n, heads, hd, dout.p, 0));
    auto got = dout.down();
    std::vector<float> ref(n * width, 0.0f);
    const double scale = 1.0 / std::sqrt(double(hd));
    for (int h = 0; h < heads; ++h) {
      for (int qi = 0; qi < n; ++qi) {
        std::vector<double> sc(n);
        double mx = -1e30;
        for (int ki = 0; ki < n; ++ki) {
          double dot = 0.0;
          for (int d = 0; d < hd; ++d) dot += double(bf(q[qi * width + h * hd + d])) * bf(k[ki * width + h * hd + d]);
          sc[ki] = dot * scale;
          mx = std::max(mx, sc[ki]);
        }
        double sum = 0.0;
        for (int ki = 0; ki < n; ++ki) { sc[ki] = std::exp(sc[ki] - mx); sum += sc[ki]; }
        for (int d = 0; d < hd; ++d) {
          double acc = 0.0;
          for (int ki = 0; ki < n; ++ki) acc += (sc[ki] / sum) * double(bf(v[ki * width + h * hd + d]));
          ref[qi * width + h * hd + d] = float(acc);
        }
      }
    }
    const double e = max_rel(got, ref);
    EXPECT(e < 2e-2, "vision attention hd=128: rel err %.2e", e);
    std::printf("vision attention hd=128 (n=77, 4h): rel err %.2e\n", e);
  }
  // 3. Pixtral channel-major patch merge + biasless GELU tanh
  {
    const int gh = 4, gw = 6, merge = 2, dim = 32, n = gh * gw;
    const int nm = (gh / merge) * (gw / merge), mm = merge * merge;
    auto x = rand_bf(n * dim, 1.0f);
    Dev<uint16_t> dx(x), dout(n * dim);
    CHECK_CUDA(blz_vis_pixtral_merge(dx.p, gh, gw, merge, dim, dout.p, 0));
    auto got = dout.down();
    int bad = 0;
    for (int br = 0; br < gh / merge; ++br)
      for (int bc = 0; bc < gw / merge; ++bc) {
        const int m = br * (gw / merge) + bc;
        for (int d = 0; d < dim; ++d)
          for (int mr = 0; mr < merge; ++mr)
            for (int mc = 0; mc < merge; ++mc) {
              const uint16_t want = x[((br * merge + mr) * gw + (bc * merge + mc)) * dim + d];
              bad += got[m * (dim * mm) + d * mm + mr * merge + mc] != want;
            }
      }
    EXPECT(bad == 0, "pixtral merge: %d mismatches", bad);
    // biasless GELU tanh
    CHECK_CUDA(blz_vis_bias_act(dout.p, nullptr, nm, dim * mm, 1, 0));
    auto act = dout.down();
    std::vector<float> ref(n * dim);
    for (int i = 0; i < n * dim; ++i) {
      const float v = bf(got[i]);
      ref[i] = 0.5f * v * (1.0f + std::tanh(0.7978845608028654f * (v + 0.044715f * v * v * v)));
    }
    const double e = max_rel(act, ref);
    EXPECT(e < 1e-2, "biasless gelu_tanh: rel err %.2e", e);
    std::printf("pixtral merge + biasless gelu_tanh: %d merge mismatches, gelu rel err %.2e\n", bad, e);
  }
}

static void test_wide_seam() {
  const int T = 7, C = 3, H = 3072;
  const float eps = 1e-5f;
  auto streams = rand_bf(T * C * H, 1.0f);
  auto update = rand_bf(T * H, 0.5f);
  auto norm_w = rand_bf(H, 1.0f);
  std::vector<float> w_coeff = {0.8f, 1.1f, 0.5f, 0.95f, 0.98f, 0.92f};
  std::vector<float> r_coeff = {0.4f, 0.35f, 0.25f};

  // Unfused reference: write -> read -> rmsnorm -> round_mxfp8
  Dev<uint16_t> ds_ref(streams), du(update), dnw(norm_w), dres(T * H), dout_ref(T * H);
  Dev<float> dwc(w_coeff), drc(r_coeff);
  CHECK_CUDA(blz_stream_write(ds_ref.p, du.p, dwc.p, T, C, H, 0));
  CHECK_CUDA(blz_stream_read(ds_ref.p, drc.p, T, C, H, dres.p, 0));
  CHECK_CUDA(blz_rmsnorm(dres.p, nullptr, dnw.p, eps, T, H, 0, dout_ref.p, 0));
  CHECK_CUDA(blz_round_mxfp8(dout_ref.p, T * H, 0));

  // Fused write + read + rmsnorm + round_mxfp8
  Dev<uint16_t> ds_fus(streams), dout_fus(T * H);
  CHECK_CUDA(blz_stream_write_read_rmsnorm(ds_fus.p, du.p, dwc.p, drc.p, dnw.p, eps, T, C, H, 1, dout_fus.p, 0));
  const int bad_s = ds_ref.down() != ds_fus.down();
  auto a = dout_ref.down(), b = dout_fus.down();
  std::vector<float> af(T * H);
  for (int i = 0; i < T * H; ++i) af[i] = bf(a[i]);
  const double err_wrm = max_rel(b, af);
  EXPECT(bad_s == 0 && err_wrm < 1e-2, "wide fused write_read_rmsnorm: streams=%d rel=%.2e", bad_s, err_wrm);

  // Fused read + rmsnorm (no mx)
  Dev<uint16_t> dr_ref(T * H), dr_fus(T * H);
  CHECK_CUDA(blz_stream_read(ds_ref.p, drc.p, T, C, H, dres.p, 0));
  CHECK_CUDA(blz_rmsnorm(dres.p, nullptr, dnw.p, eps, T, H, 0, dr_ref.p, 0));
  CHECK_CUDA(blz_stream_read_rmsnorm(ds_ref.p, drc.p, dnw.p, eps, T, C, H, 0, dr_fus.p, 0));
  auto ra = dr_ref.down(), rb = dr_fus.down();
  for (int i = 0; i < T * H; ++i) af[i] = bf(ra[i]);
  const double err_rm = max_rel(rb, af);
  EXPECT(err_rm < 1e-2, "wide fused read_rmsnorm: rel=%.2e", err_rm);

  // Fused write_read2_rmsnorm & read2_rmsnorm vs sequential write + read_rmsnorm + read_rmsnorm
  std::vector<float> rc2 = {0.2f, 0.55f, 0.3f};
  auto nw2 = rand_bf(H, 1.0f);
  Dev<float> drc2(rc2);
  Dev<uint16_t> dnw2(nw2), ds_r2(streams), ds_f2(streams), do1_r(T * H), do2_r(T * H), do1_f(T * H), do2_f(T * H);
  CHECK_CUDA(blz_stream_write_read_rmsnorm(ds_r2.p, du.p, dwc.p, drc.p, dnw.p, eps, T, C, H, 0, do1_r.p, 0));
  CHECK_CUDA(blz_stream_read_rmsnorm(ds_r2.p, drc2.p, dnw2.p, eps, T, C, H, 0, do2_r.p, 0));
  CHECK_CUDA(blz_stream_write_read2_rmsnorm(ds_f2.p, du.p, dwc.p, drc.p, dnw.p, drc2.p, dnw2.p, eps, T, C, H, do1_f.p, do2_f.p, 0));
  EXPECT(ds_r2.down() == ds_f2.down(), "write_read2_rmsnorm: streams mismatched");
  EXPECT(do1_r.down() == do1_f.down() && do2_r.down() == do2_f.down(), "write_read2_rmsnorm: outputs mismatched");
  CHECK_CUDA(blz_stream_read2_rmsnorm(ds_f2.p, drc.p, dnw.p, drc2.p, dnw2.p, eps, T, C, H, do1_f.p, do2_f.p, 0));
  EXPECT(do1_r.down() == do1_f.down() && do2_r.down() == do2_f.down(), "read2_rmsnorm: outputs mismatched");

  // Fused clamped_relu2 + mx_round
  auto act_in = rand_bf(T * 4096, 2.0f);
  Dev<uint16_t> da_ref(act_in), da_fus(act_in);
  CHECK_CUDA(blz_clamped_relu2(da_ref.p, T, 4096, 16.0f, 0));
  CHECK_CUDA(blz_round_mxfp8(da_ref.p, T * 4096, 0));
  CHECK_CUDA(blz_clamped_relu2_mx(da_fus.p, T, 4096, 16.0f, 0));
  const int bad_act = da_ref.down() != da_fus.down();
  EXPECT(bad_act == 0, "clamped_relu2_mx: mismatched");

  // Fused MXFP8 epilogues: verify bit-exact codes & scales vs unfused single-pass (op -> blz_mxfp8_quant_rows).
  {
    Dev<uint8_t> c_ref(T * 4096), s_ref(T * 4096 / 32), c_fus(T * 4096), s_fus(T * 4096 / 32);
    Dev<uint16_t> da_orig(act_in), da_plain(act_in);
    CHECK_CUDA(blz_clamped_relu2(da_plain.p, T, 4096, 16.0f, 0));
    CHECK_CUDA(blz_mxfp8_quant_rows(da_plain.p, 4096, T, 4096, c_ref.p, s_ref.p, 0));
    CHECK_CUDA(blz_clamped_relu2_to_mxfp8(da_orig.p, T, 4096, 16.0f, c_fus.p, s_fus.p, 0));
    EXPECT(c_ref.down() == c_fus.down() && s_ref.down() == s_fus.down(), "clamped_relu2_to_mxfp8: mismatched");
  }
  {
    Dev<uint16_t> ds_plain(streams), ds_mx(streams), dout_plain(T * H);
    Dev<uint8_t> c_ref(T * H), s_ref(T * H / 32), c_fus(T * H), s_fus(T * H / 32);
    CHECK_CUDA(blz_stream_write_read_rmsnorm(ds_plain.p, du.p, dwc.p, drc.p, dnw.p, eps, T, C, H, 0, dout_plain.p, 0));
    CHECK_CUDA(blz_mxfp8_quant_rows(dout_plain.p, H, T, H, c_ref.p, s_ref.p, 0));
    CHECK_CUDA(blz_stream_write_read_rmsnorm_mxfp8(ds_mx.p, du.p, dwc.p, drc.p, dnw.p, eps, T, C, H, c_fus.p, s_fus.p, 0));
    EXPECT(ds_plain.down() == ds_mx.down(), "stream_write_read_rmsnorm_mxfp8: streams mismatched");
    EXPECT(c_ref.down() == c_fus.down() && s_ref.down() == s_fus.down(), "stream_write_read_rmsnorm_mxfp8: mx mismatched");
  }
  {
    auto g_in = rand_bf(T * 2048, 1.5f), u_in = rand_bf(T * 2048, 1.5f);
    Dev<uint16_t> dg(g_in), dup(u_in), dsm(T * 2048);
    Dev<uint8_t> c_ref(T * 2048), s_ref(T * 2048 / 32), c_fus(T * 2048), s_fus(T * 2048 / 32);
    CHECK_CUDA(blz_silu_mul(dg.p, 2048, dup.p, 2048, T, 2048, dsm.p, 0));
    CHECK_CUDA(blz_mxfp8_quant_rows(dsm.p, 2048, T, 2048, c_ref.p, s_ref.p, 0));
    CHECK_CUDA(blz_silu_mul_to_mxfp8(dg.p, 2048, dup.p, 2048, T, 2048, c_fus.p, s_fus.p, 0));
    EXPECT(c_ref.down() == c_fus.down() && s_ref.down() == s_fus.down(), "silu_mul_to_mxfp8: mismatched");
  }
  {
    auto x_in = rand_bf(T * H, 1.5f), r_in = rand_bf(T * H, 1.0f);
    Dev<uint16_t> dx(x_in), dr1(r_in), dr2(r_in), dn(T * H);
    Dev<uint8_t> c_ref(T * H), s_ref(T * H / 32), c_fus(T * H), s_fus(T * H / 32);
    CHECK_CUDA(blz_rmsnorm(dx.p, dr1.p, dnw.p, eps, T, H, 1, dn.p, 0));
    CHECK_CUDA(blz_mxfp8_quant_rows(dn.p, H, T, H, c_ref.p, s_ref.p, 0));
    CHECK_CUDA(blz_rmsnorm_to_mxfp8(dx.p, dr2.p, dnw.p, eps, T, H, 1, c_fus.p, s_fus.p, 0));
    EXPECT(dr1.down() == dr2.down(), "rmsnorm_to_mxfp8: residual mismatched");
    EXPECT(c_ref.down() == c_fus.down() && s_ref.down() == s_fus.down(), "rmsnorm_to_mxfp8: mx mismatched");
  }
  std::printf("wide fused seams + MXFP8 epilogues: bit-exact (write_read_rmsnorm rel=%.2e, read_rmsnorm rel=%.2e)\n", err_wrm, err_rm);
}

int main() {
  test_rmsnorm();
  test_attn_prep();
  test_attn_prep_mrope();
  test_router();
  test_gdn();
  test_gemm();
  test_fp8_dequant();
  test_pixtral_vision();
  test_wide_seam();
  std::printf(g_fail ? "FAILED (%d)\n" : "PASSED\n", g_fail);
  return g_fail ? 1 : 0;
}
