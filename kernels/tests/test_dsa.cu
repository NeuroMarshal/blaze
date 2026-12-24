#include "blaze/dsa.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

static void check(cudaError_t status) {
  if (status != cudaSuccess) {
    std::fprintf(stderr,"%s\n",cudaGetErrorString(status));
    std::exit(1);
  }
}
template<class T> T* alloc(size_t n) {
  T* p;
  check(cudaMallocManaged(&p,n*sizeof(T)));
  return p;
}

int main() {
  using B=__nv_bfloat16;
  constexpr int lens[]={2047,2048,2049,8191,8192,8193};
  constexpr int R=6,N=8193,D=128,H=4,K=2048;
  auto x=alloc<B>(2*N*D), q=alloc<B>(R*H*D), w=alloc<B>(R*H);
  auto slots=alloc<int64_t>(2*N), pos=alloc<int64_t>(R);
  auto map=alloc<int>(2*N), owners=alloc<int>(R), counts=alloc<int>(R), out=alloc<int>(R*K);
  auto keys=alloc<unsigned char>(2*N*D);
  auto scales=alloc<float>(2*N);
  auto scratch=alloc<unsigned>(R*N);
  std::iota(map,map+2*N,0);
  std::shuffle(map,map+2*N,std::mt19937(45));
  for (int i=0;i<2*N;i++) {
    slots[i]=map[i];
    for (int j=0;j<D;j++) x[i*D+j]=B(float(j==0 ? (i%31)-15 : 0));
  }
  for (int r=0;r<R;r++) {
    owners[r]=r%2;
    pos[r]=lens[r]-1;
    for (int h=0;h<H;h++) {
      w[r*H+h]=B(float(h==0 ? (r==4 ? 0 : r%2 ? -1 : 1) : 0));
      for (int j=0;j<D;j++) q[(r*H+h)*D+j]=B(float(j==0));
    }
  }
  check(blz_dsa_store(x,keys,scales,slots,2*N,nullptr));
  check(blz_dsa_select(q,w,H,keys,scales,map,N,owners,pos,K,scratch,out,K,counts,R,nullptr));
  check(cudaDeviceSynchronize());
  for (int r=0;r<R;r++) {
    std::vector<int> ids(lens[r]);
    std::iota(ids.begin(),ids.end(),owners[r]*N);
    auto score=[&](int i) { return std::max(i%31-15,0)*float(w[r*H]); };
    std::stable_sort(ids.begin(),ids.end(),[&](int a,int b){return score(a)>score(b);});
    ids.resize(std::min(lens[r],K));
    std::sort(ids.begin(),ids.end());
    if (counts[r]!=int(ids.size())) return 1;
    for (int j=0;j<counts[r];j++) {
      if (out[r*K+j]!=map[ids[j]]) {
        std::fprintf(stderr,"row %d col %d got %d expected %d\n",r,j,out[r*K+j],map[ids[j]]);
        return 1;
      }
    }
  }
  // Test tiled FP8 Tensor-Core prefill indexer (R=48 >= 16, H=16, N=8193, full + sliding window + mixed owners)
  {
    constexpr int RP = 48, HP = 16, NP = 8193, KP = 2048;
    auto xp = alloc<B>(2 * NP * D), qp = alloc<B>(RP * HP * D), wp = alloc<B>(RP * HP);
    auto sp = alloc<int64_t>(2 * NP), pp = alloc<int64_t>(RP);
    auto mp = alloc<int>(2 * NP), op = alloc<int>(RP), cp = alloc<int>(RP), outp = alloc<int>(RP * KP);
    auto keyp = alloc<unsigned char>(2 * NP * D);
    auto scalep = alloc<float>(2 * NP);
    auto scrp = alloc<unsigned>(RP * NP);
    std::iota(mp, mp + 2 * NP, 0);
    std::shuffle(mp, mp + 2 * NP, std::mt19937(123));
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    for (int i = 0; i < 2 * NP; ++i) {
      sp[i] = mp[i];
      for (int d = 0; d < D; ++d) xp[i * D + d] = B(dist(rng));
    }
    for (int r = 0; r < RP; ++r) {
      // First 32 rows same owner (TC path), last 16 rows mixed owners (fallback path)
      op[r] = (r < 32) ? 0 : (r & 1);
      pp[r] = (r < 8) ? (1000 + r) : (NP - 1 - (r % 13));
      for (int h = 0; h < HP; ++h) {
        wp[r * HP + h] = B(dist(rng) * 0.5f);
        for (int d = 0; d < D; ++d) qp[(r * HP + h) * D + d] = B(dist(rng));
      }
    }
    check(blz_dsa_store(xp, keyp, scalep, sp, 2 * NP, nullptr));
    // Verify against exact single-row path (rows=1 per row) on both window=0 and window=4096
    for (int win : {0, 4096}) {
      const int sstride = win > 0 ? win : NP;
      check(blz_dsa_select_window(qp, wp, HP, keyp, scalep, mp, NP, op, pp, KP, win, sstride, scrp, outp, KP, cp, RP, nullptr));
      check(cudaDeviceSynchronize());
      auto qref = alloc<B>(HP * D);
      auto scr_ref = alloc<unsigned>(sstride);
      auto out_ref = alloc<int>(KP);
      auto cnt_ref = alloc<int>(1);
      int mismatches = 0;
      for (int r = 0; r < RP; ++r) {
        std::copy_n(qp + r * HP * D, HP * D, qref);
        check(blz_dsa_select_window(qref, wp + r * HP, HP, keyp, scalep, mp, NP, op + r, pp + r, KP, win, sstride, scr_ref, out_ref, KP, cnt_ref, 1, nullptr));
        check(cudaDeviceSynchronize());
        if (cp[r] != cnt_ref[0]) {
          std::fprintf(stderr, "TC win=%d row %d count got %d want %d\n", win, r, cp[r], cnt_ref[0]);
          return 1;
        }
        for (int j = 0; j < cp[r]; ++j) {
          if (outp[r * KP + j] != out_ref[j]) ++mismatches;
        }
      }
      // Allow tiny FP8 MMA summation-order tie swaps (<0.2% of top-2048); must be nearly identical
      if (mismatches > 10) {
        std::fprintf(stderr, "TC win=%d too many mismatches: %d\n", win, mismatches);
        return 1;
      }
      std::printf("dsa prefill TC (R=%d H=%d N=%d win=%d): %d/%d boundary diffs\n", RP, HP, NP, win, mismatches, RP * KP);
    }
    // Benchmark 4096 rows x 16384 context (H=16)
    constexpr int BR = 4096, BN = 16384;
    auto bq = alloc<B>(BR * HP * D), bw = alloc<B>(BR * HP);
    auto bkeys = alloc<unsigned char>(BN * D);
    auto bscales = alloc<float>(BN);
    auto bmap = alloc<int>(BN), bown = alloc<int>(BR), bcnt = alloc<int>(BR), bout = alloc<int>(BR * KP);
    auto bpos = alloc<int64_t>(BR);
    auto bscr = alloc<unsigned>(size_t(BR) * BN);
    std::iota(bmap, bmap + BN, 0);
    std::fill_n(bown, BR, 0);
    for (int r = 0; r < BR; ++r) bpos[r] = BN - BR + r;
    for (int i = 0; i < BN; ++i) bscales[i] = 1.0f;
    for (int i = 0; i < BR * HP; ++i) bw[i] = B(1.0f);
    // Warmup + timed run
    check(blz_dsa_select_window(bq, bw, HP, bkeys, bscales, bmap, BN, bown, bpos, KP, 0, BN, bscr, bout, KP, bcnt, BR, nullptr));
    check(cudaDeviceSynchronize());
    cudaEvent_t t0, t1;
    check(cudaEventCreate(&t0));
    check(cudaEventCreate(&t1));
    check(cudaEventRecord(t0));
    check(blz_dsa_select_window(bq, bw, HP, bkeys, bscales, bmap, BN, bown, bpos, KP, 0, BN, bscr, bout, KP, bcnt, BR, nullptr));
    check(cudaEventRecord(t1));
    check(cudaEventSynchronize(t1));
    float ms = 0.f;
    check(cudaEventElapsedTime(&ms, t0, t1));
    std::printf("dsa prefill bench (4096x16384, H=16): %.2f ms/layer (8 layers = %.1f ms)\n", ms, ms * 8.0f);
    for (void* p : std::initializer_list<void*>{xp, qp, wp, sp, pp, mp, op, cp, outp, keyp, scalep, scrp,
                                                bq, bw, bkeys, bscales, bmap, bown, bcnt, bout, bpos, bscr}) {
      check(cudaFree(p));
    }
  }
  // Test multi-block top-k exactness (odd stride 65537, R=1/4/9/16, all-ties + mixed + CUDA graph replay)
  // and benchmark real 730K long-context NemoChonk geometry (H=4, K=2048, R=1/4/9/16).
  {
    check(blz_dsa_prepare());
    constexpr int HN = 4, KN = 2048, N_ODD = 65537, R_CHK = 4;
    auto xk = alloc<B>(N_ODD * D), qk = alloc<B>(R_CHK * HN * D), wk = alloc<B>(R_CHK * HN);
    auto sk = alloc<int64_t>(N_ODD), pk = alloc<int64_t>(R_CHK);
    auto mk = alloc<int>(N_ODD), ok = alloc<int>(R_CHK), ck = alloc<int>(R_CHK), outk = alloc<int>(R_CHK * KN);
    auto keyk = alloc<unsigned char>(N_ODD * D);
    auto scalek = alloc<float>(N_ODD);
    auto scrk = alloc<unsigned>(size_t(R_CHK) * N_ODD);
    std::iota(mk, mk + N_ODD, 0);
    std::shuffle(mk, mk + N_ODD, std::mt19937(999));
    for (int i = 0; i < N_ODD; ++i) {
      sk[i] = mk[i];
      for (int d = 0; d < D; ++d) xk[i * D + d] = B(float(d == 0 ? ((i % 31) - 15) : 0));
    }
    for (int r = 0; r < R_CHK; ++r) {
      ok[r] = 0;
      pk[r] = (r == 0) ? 1024 : (N_ODD - 1 - r);
      for (int h = 0; h < HN; ++h) {
        // Row 2 exercises all-zero ties across 65K positions; Row 3 exercises negative weights.
        wk[r * HN + h] = B(float(h == 0 ? (r == 2 ? 0 : (r == 3 ? -1 : 1)) : 0));
        for (int d = 0; d < D; ++d) qk[(r * HN + h) * D + d] = B(float(d == 0));
      }
    }
    check(blz_dsa_store(xk, keyk, scalek, sk, N_ODD, nullptr));
    // Capture into a CUDA graph, then replay to verify full CUDA graph compatibility.
    cudaStream_t gs;
    check(cudaStreamCreate(&gs));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    check(cudaStreamBeginCapture(gs, cudaStreamCaptureModeGlobal));
    check(blz_dsa_select_window(qk, wk, HN, keyk, scalek, mk, N_ODD, ok, pk, KN, 0, N_ODD, scrk, outk, KN, ck, R_CHK, gs));
    check(cudaStreamEndCapture(gs, &graph));
    check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    check(cudaGraphLaunch(exec, gs));
    check(cudaStreamSynchronize(gs));
    for (int r = 0; r < R_CHK; ++r) {
      const int len = int(pk[r]) + 1;
      std::vector<int> ids(len);
      std::iota(ids.begin(), ids.end(), 0);
      auto score = [&](int i) { return std::max((i % 31) - 15, 0) * float(wk[r * HN]); };
      std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return score(a) > score(b); });
      ids.resize(std::min(len, KN));
      std::sort(ids.begin(), ids.end());
      if (ck[r] != int(ids.size())) {
        std::fprintf(stderr, "MB graph row %d count got %d want %zu\n", r, ck[r], ids.size());
        return 1;
      }
      for (int j = 0; j < ck[r]; ++j) {
        if (outk[r * KN + j] != mk[ids[j]]) {
          std::fprintf(stderr, "MB graph row %d col %d got %d want %d\n", r, j, outk[r * KN + j], mk[ids[j]]);
          return 1;
        }
      }
    }
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    check(cudaStreamDestroy(gs));
    std::printf("dsa multi-block + CUDA graph exact check (R=%d, N=%d, ties+neg+short): PASS (0 diffs)\n", R_CHK, N_ODD);

    // Verify two caller-owned blz_dsa_workspace handles run concurrently on two separate streams with 0 cross-talk.
    {
      blz_dsa_workspace *ws0 = nullptr, *ws1 = nullptr;
      check(blz_dsa_workspace_create(&ws0));
      check(blz_dsa_workspace_create(&ws1));
      cudaStream_t s0, s1;
      check(cudaStreamCreate(&s0));
      check(cudaStreamCreate(&s1));
      auto scr0 = alloc<unsigned>(size_t(R_CHK) * N_ODD), scr1 = alloc<unsigned>(size_t(R_CHK) * N_ODD);
      auto out0 = alloc<int>(R_CHK * KN), out1 = alloc<int>(R_CHK * KN);
      auto cnt0 = alloc<int>(R_CHK), cnt1 = alloc<int>(R_CHK);
      for (int iter = 0; iter < 6; ++iter) {
        check(blz_dsa_select_window_ws(qk, wk, HN, keyk, scalek, mk, N_ODD, ok, pk, KN, 0, N_ODD, scr0, out0, KN, cnt0, R_CHK, ws0, s0));
        check(blz_dsa_select_window_ws(qk, wk, HN, keyk, scalek, mk, N_ODD, ok, pk, KN, 0, N_ODD, scr1, out1, KN, cnt1, R_CHK, ws1, s1));
      }
      check(cudaStreamSynchronize(s0));
      check(cudaStreamSynchronize(s1));
      for (int r = 0; r < R_CHK; ++r) {
        if (cnt0[r] != ck[r] || cnt1[r] != ck[r]) {
          std::fprintf(stderr, "dual-ws count mismatch row %d\n", r);
          return 1;
        }
        for (int j = 0; j < ck[r]; ++j) {
          if (out0[r * KN + j] != outk[r * KN + j] || out1[r * KN + j] != outk[r * KN + j]) {
            std::fprintf(stderr, "dual-ws output mismatch row %d col %d\n", r, j);
            return 1;
          }
        }
      }
      check(cudaStreamDestroy(s0));
      check(cudaStreamDestroy(s1));
      blz_dsa_workspace_destroy(ws0);
      blz_dsa_workspace_destroy(ws1);
      for (void* p : std::initializer_list<void*>{scr0, scr1, out0, out1, cnt0, cnt1}) check(cudaFree(p));
      std::printf("dsa dual-stream independent workspaces (6 concurrent rounds): PASS (0 diffs)\n");
    }

    // Test blz_dsa_fill_causal short-history fast path (mixed owners, window=0 and window=1024).
    {
      constexpr int RC = 6, STR = 4096, KC = 2048;
      constexpr int clens[RC] = {1, 17, 512, 1025, 2047, 2048};
      auto cmap = alloc<int>(4 * STR);
      auto cown = alloc<int>(RC), ccnt = alloc<int>(RC), cout = alloc<int>(RC * KC);
      auto cpos = alloc<int64_t>(RC);
      std::iota(cmap, cmap + 4 * STR, 0);
      std::shuffle(cmap, cmap + 4 * STR, std::mt19937(901));
      for (int r = 0; r < RC; ++r) {
        cown[r] = r % 4;
        cpos[r] = clens[r] - 1;
      }
      for (int win : {0, 1024}) {
        check(blz_dsa_fill_causal(cmap, STR, cown, cpos, KC, win, cout, KC, ccnt, RC, nullptr));
        check(cudaDeviceSynchronize());
        for (int r = 0; r < RC; ++r) {
          const int end = clens[r];
          const int j0 = (win > 0 && end > win) ? (end - win) : 0;
          const int expect_n = std::min(end - j0, KC);
          if (ccnt[r] != expect_n) {
            std::fprintf(stderr, "fill_causal win=%d row %d count got %d want %d\n", win, r, ccnt[r], expect_n);
            return 1;
          }
          for (int j = 0; j < expect_n; ++j) {
            const int want = cmap[cown[r] * STR + j0 + j];
            if (cout[r * KC + j] != want) {
              std::fprintf(stderr, "fill_causal win=%d row %d col %d got %d want %d\n", win, r, j, cout[r * KC + j], want);
              return 1;
            }
          }
        }
      }
      for (void* p : std::initializer_list<void*>{cmap, cown, ccnt, cout, cpos}) check(cudaFree(p));
      std::printf("dsa fill_causal short-history fast path (win=0 & 1024): PASS (0 diffs)\n");
    }

    // Test & benchmark multi-owner Tensor-Core scoring (C=4 x 4 verify rows & C=6 x 1 decode rows at N=32768).
    {
      constexpr int NM = 32768, OWN = 6, RM = 16;
      auto xm = alloc<B>(size_t(OWN) * NM * D);
      auto qm = alloc<B>(RM * HN * D), wm = alloc<B>(RM * HN);
      auto sm = alloc<int64_t>(size_t(OWN) * NM), pm = alloc<int64_t>(RM);
      auto mm = alloc<int>(size_t(OWN) * NM), om = alloc<int>(RM), cm = alloc<int>(RM), outm = alloc<int>(RM * KN);
      auto keym = alloc<unsigned char>(size_t(OWN) * NM * D);
      auto scalem = alloc<float>(size_t(OWN) * NM);
      auto scrm = alloc<unsigned>(size_t(RM) * NM);
      std::iota(mm, mm + size_t(OWN) * NM, 0);
      std::shuffle(mm, mm + size_t(OWN) * NM, std::mt19937(555));
      std::mt19937 rng(4242);
      std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
      for (size_t i = 0; i < size_t(OWN) * NM; ++i) {
        sm[i] = mm[i];
        xm[i * D] = B(dist(rng));
        xm[i * D + 1] = B(dist(rng));
        for (int d = 2; d < D; ++d) xm[i * D + d] = B(((i + d) % 7 - 3) * 0.25f);
      }
      check(blz_dsa_store(xm, keym, scalem, sm, OWN * NM, nullptr));
      for (int r = 0; r < RM; ++r) {
        om[r] = r / 4;  // 4 distinct owners x 4 verify rows
        pm[r] = NM - 16 + (r % 4) + (r / 4) * 3;
        for (int h = 0; h < HN; ++h) {
          wm[r * HN + h] = B(dist(rng) * 0.5f);
          for (int d = 0; d < D; ++d) qm[(r * HN + h) * D + d] = B(dist(rng));
        }
      }
      check(blz_dsa_select_window(qm, wm, HN, keym, scalem, mm, NM, om, pm, KN, 0, NM, scrm, outm, KN, cm, RM, nullptr));
      check(cudaDeviceSynchronize());
      auto sc1 = alloc<unsigned>(NM);
      auto o1 = alloc<int>(KN);
      auto c1 = alloc<int>(1);
      for (int r = 0; r < RM; ++r) {
        check(blz_dsa_select_window(qm + r * HN * D, wm + r * HN, HN, keym, scalem, mm, NM, om + r, pm + r, KN, 0, NM,
                                    sc1, o1, KN, c1, 1, nullptr));
        check(cudaDeviceSynchronize());
        if (cm[r] != c1[0]) {
          std::fprintf(stderr, "multi-owner C=4x4 count mismatch row %d: %d vs %d\n", r, cm[r], c1[0]);
          return 1;
        }
        for (int j = 0; j < cm[r]; ++j) {
          if (outm[r * KN + j] != o1[j]) {
            std::fprintf(stderr, "multi-owner C=4x4 mismatch row %d col %d: %d vs %d\n", r, j, outm[r * KN + j], o1[j]);
            return 1;
          }
        }
      }
      cudaEvent_t m0, m1;
      check(cudaEventCreate(&m0));
      check(cudaEventCreate(&m1));
      check(cudaEventRecord(m0));
      for (int it = 0; it < 8; ++it) {
        check(blz_dsa_select_window(qm, wm, HN, keym, scalem, mm, NM, om, pm, KN, 0, NM, scrm, outm, KN, cm, RM, nullptr));
      }
      check(cudaEventRecord(m1));
      check(cudaEventSynchronize(m1));
      float ms8 = 0.f;
      check(cudaEventElapsedTime(&ms8, m0, m1));
      std::printf("dsa multi-owner TC C=4x4 (R=16, N=%d): PASS (0 diffs), %.3f ms/layer -> 8 layers = %.2f ms\n",
                  NM, ms8 / 8.0f, ms8);
      for (void* p : std::initializer_list<void*>{xm, qm, wm, sm, pm, mm, om, cm, outm, keym, scalem, scrm, sc1, o1, c1}) {
        check(cudaFree(p));
      }
      check(cudaEventDestroy(m0));
      check(cudaEventDestroy(m1));
    }

    // Benchmark real 730,479-token context (NemoChonk H=4, K=2048) for R=1 (decode), 4 (MTP K=3), 9 (suffix), 16 (prefill).
    constexpr int NL = 730479, MAX_RL = 16;
    auto lq = alloc<B>(MAX_RL * HN * D), lw = alloc<B>(MAX_RL * HN);
    auto lkeys = alloc<unsigned char>(size_t(NL) * D);
    auto lscales = alloc<float>(NL);
    auto lmap = alloc<int>(NL), lown = alloc<int>(MAX_RL), lcnt = alloc<int>(MAX_RL), lout = alloc<int>(MAX_RL * KN);
    auto lpos = alloc<int64_t>(MAX_RL);
    auto lscr = alloc<unsigned>(size_t(MAX_RL) * NL);
    std::iota(lmap, lmap + NL, 0);
    std::shuffle(lmap, lmap + NL, std::mt19937(2026));
    std::fill_n(lown, MAX_RL, 0);
    for (int i = 0; i < NL; ++i) {
      lscales[i] = 1.0f;
      lkeys[size_t(i) * D] = uint8_t((i * 1315423911u) >> 26);  // 0..63, valid finite E4M3
    }
    for (int r = 0; r < MAX_RL; ++r) {
      lpos[r] = NL - MAX_RL + r;
      for (int h = 0; h < HN; ++h) {
        lw[r * HN + h] = B(0.5f);
        lq[(r * HN + h) * D] = B(1.0f);
      }
    }
    cudaEvent_t e0, e1;
    check(cudaEventCreate(&e0));
    check(cudaEventCreate(&e1));
    for (int rl : {1, 4, 9, 16}) {
      check(blz_dsa_select_window(lq, lw, HN, lkeys, lscales, lmap, NL, lown, lpos, KN, 0, NL, lscr, lout, KN, lcnt, rl, nullptr));
      check(cudaDeviceSynchronize());
      check(cudaEventRecord(e0));
      for (int it = 0; it < 8; ++it) {
        check(blz_dsa_select_window(lq, lw, HN, lkeys, lscales, lmap, NL, lown, lpos, KN, 0, NL, lscr, lout, KN, lcnt, rl, nullptr));
      }
      check(cudaEventRecord(e1));
      check(cudaEventSynchronize(e1));
      float ms8 = 0.f;
      check(cudaEventElapsedTime(&ms8, e0, e1));
      std::printf("dsa 730K bench (R=%2d, H=4, N=%d): %.3f ms/layer -> 8 layers = %.2f ms\n", rl, NL, ms8 / 8.0f, ms8);
    }
  }
  // 8. Tree verification: blz_dsa_fill_tree, blz_dsa_select_tree_ws (short, boundary 2045+8, long single-block 4096,
  //    long multi-block 16384), and blz_dsa_append_tail. Verify ZERO sibling leakage and exact ancestor inclusion.
  {
    const int HT = 4, KT = 2048;
    // Two sequences in one batch: seq 0 has 7 tree rows (root 0 -> {1,2}, 1->{3,4}, 2->{5,6}), seq 1 has 5 tree rows.
    const uint64_t masks_h[12] = {
      0b0000001ULL, 0b0000011ULL, 0b0000101ULL, 0b0001011ULL, 0b0010011ULL, 0b0100101ULL, 0b1000101ULL,
      0b00001ULL,   0b00011ULL,   0b00101ULL,   0b01011ULL,   0b10101ULL,
    };
    const int seq_start_h[3] = {0, 7, 12};
    const int owners_h[12] = {0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1};
    auto d_sstart = alloc<int>(3);
    auto d_kvl = alloc<int>(2);
    auto d_mask = alloc<uint64_t>(12);
    auto d_own = alloc<int>(12);
    std::copy_n(seq_start_h, 3, d_sstart);
    std::copy_n(masks_h, 12, d_mask);
    std::copy_n(owners_h, 12, d_own);

    // 8a. Short history fill_tree (seq0 kv_len=107, seq1 kv_len=65 -> both <= 2048)
    {
      const int S = 256;
      auto tbl = alloc<int>(2 * S);
      for (int i = 0; i < 2 * S; ++i) tbl[i] = 1000 + i;
      d_kvl[0] = 107;
      d_kvl[1] = 65;
      auto out = alloc<int>(12 * KT);
      auto cnt = alloc<int>(12);
      check(blz_dsa_fill_tree(tbl, S, d_own, d_sstart, d_kvl, 2, d_mask, KT, 0, out, KT, cnt, 12, nullptr));
      check(cudaDeviceSynchronize());
      for (int r = 0; r < 12; ++r) {
        const int si = r < 7 ? 0 : 1;
        const int slen = seq_start_h[si + 1] - seq_start_h[si];
        const int base = d_kvl[si] - slen;
        std::vector<int> exp;
        for (int p = 0; p < base; ++p) exp.push_back(tbl[si * S + p]);
        for (int j = 0; j < slen; ++j)
          if ((masks_h[r] >> j) & 1ULL) exp.push_back(tbl[si * S + base + j]);
        if (cnt[r] != int(exp.size())) {
          std::fprintf(stderr, "fill_tree row %d count %d != %zu\n", r, cnt[r], exp.size());
          std::abort();
        }
        for (int j = 0; j < cnt[r]; ++j) {
          if (out[r * KT + j] != exp[j]) {
            std::fprintf(stderr, "fill_tree row %d idx %d got %d != %d\n", r, j, out[r * KT + j], exp[j]);
            std::abort();
          }
        }
      }
      // Verify append_tail on top of fill_tree
      auto tail = alloc<int32_t>(12 * 4);
      for (int r = 0; r < 12; ++r)
        for (int j = 0; j < 4; ++j) tail[r * 4 + j] = 90000 + r * 10 + j;
      check(blz_dsa_append_tail(out, KT, cnt, tail, 3, 4, 12, nullptr));
      check(cudaDeviceSynchronize());
      for (int r = 0; r < 12; ++r) {
        const int c = cnt[r];
        for (int j = 0; j < 3; ++j) {
          if (out[r * KT + c - 3 + j] != 90000 + r * 10 + j) {
            std::fprintf(stderr, "append_tail mismatch row %d j %d\n", r, j);
            std::abort();
          }
        }
      }
      std::printf("dsa fill_tree + append_tail: 0 diffs ok\n");
    }

    // 8b. Select tree across boundary (seq0 base=2045 + 7 = 2052 > 2048, seq1 base=100 + 5 = 105),
    //     single-block long (4096), and multi-block long (16384): give masked siblings HUGE keys so any leak fails!
    for (int mode = 0; mode < 3; ++mode) {
      const int S = mode == 0 ? 4096 : (mode == 1 ? 4096 : 16384);
      d_kvl[0] = mode == 0 ? 2052 : (mode == 1 ? 4007 : 16007);
      d_kvl[1] = mode == 0 ? 105 : (mode == 1 ? 3005 : 12005);
      auto tbl = alloc<int>(2 * S);
      for (int i = 0; i < 2 * S; ++i) tbl[i] = i;
      auto keys = alloc<uint8_t>(size_t(2 * S) * D);
      auto scales = alloc<float>(2 * S);
      std::fill_n(keys, size_t(2 * S) * D, uint8_t(0));
      for (int i = 0; i < 2 * S; ++i) {
        scales[i] = 1.0f;
        keys[size_t(i) * D] = uint8_t(0x38);  // 1.0 in E4M3
      }
      // Make all tree slots have HUGE scale (1000.0) so any leaked non-ancestor sibling would win top-2048!
      for (int si = 0; si < 2; ++si) {
        const int slen = seq_start_h[si + 1] - seq_start_h[si];
        const int base = d_kvl[si] - slen;
        for (int j = 0; j < slen; ++j) scales[si * S + base + j] = 1000.0f;
      }
      auto q = alloc<B>(12 * HT * D);
      auto w = alloc<B>(12 * HT);
      for (int i = 0; i < 12 * HT * D; ++i) q[i] = B(0.f);
      for (int r = 0; r < 12; ++r)
        for (int h = 0; h < HT; ++h) {
          w[r * HT + h] = B(1.0f);
          q[(r * HT + h) * D] = B(1.0f);
        }
      auto scr = alloc<unsigned>(size_t(12) * S);
      auto out = alloc<int>(12 * KT);
      auto cnt = alloc<int>(12);
      check(blz_dsa_select_tree_ws(q, w, HT, keys, scales, tbl, S, d_own, d_sstart, d_kvl, 2, d_mask, 0, KT, 0, S, scr,
                                   out, KT, cnt, 12, nullptr, nullptr));
      check(cudaDeviceSynchronize());
      for (int r = 0; r < 12; ++r) {
        const int si = r < 7 ? 0 : 1;
        const int slen = seq_start_h[si + 1] - seq_start_h[si];
        const int base = d_kvl[si] - slen;
        const int pop = __builtin_popcountll(masks_h[r]);
        const int exp_cnt = std::min(KT, base + pop);
        if (cnt[r] != exp_cnt) {
          std::fprintf(stderr, "select_tree mode=%d row=%d count %d != %d\n", mode, r, cnt[r], exp_cnt);
          std::abort();
        }
        int anc_seen = 0;
        for (int j = 0; j < cnt[r]; ++j) {
          const int slot = out[r * KT + j];
          const int pos_in_seq = slot - si * S;
          if (pos_in_seq < 0 || pos_in_seq >= d_kvl[si]) {
            std::fprintf(stderr, "select_tree mode=%d row=%d out of range slot %d\n", mode, r, slot);
            std::abort();
          }
          if (pos_in_seq >= base) {
            const int bit = pos_in_seq - base;
            if (((masks_h[r] >> bit) & 1ULL) == 0ULL) {
              std::fprintf(stderr, "select_tree mode=%d row=%d SIBLING LEAK bit=%d!\n", mode, r, bit);
              std::abort();
            }
            ++anc_seen;
          }
        }
        if (anc_seen != pop) {
          std::fprintf(stderr, "select_tree mode=%d row=%d expected %d ancestors, got %d\n", mode, r, pop, anc_seen);
          std::abort();
        }
      }
      std::printf("dsa select_tree mode=%d (S=%d): 0 sibling leaks, all ancestors selected ok\n", mode, S);
    }
  }
  check(cudaDeviceReset());
}
