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
  check(cudaDeviceReset());
}
