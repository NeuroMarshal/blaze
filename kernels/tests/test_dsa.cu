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
template<class T> T* alloc(int n) {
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
  }
  check(cudaDeviceReset());
}
