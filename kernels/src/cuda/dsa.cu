// FP8 token index. Each query owns a causal prefix of its request's physical page table.
#include "blaze/dsa.h"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cub/block/block_scan.cuh>
#include <cstdint>
#include <cstring>

namespace {
using B = __nv_bfloat16;
using F = __nv_fp8_e4m3;
constexpr int D = 128;

__device__ float scale(float peak) {
  for (int i=16; i; i/=2) peak=fmaxf(peak,__shfl_xor_sync(~0u,peak,i));
  return __uint_as_float((__float_as_uint(fmaxf(peak,1.e-10f)/448.f)+0x7fffff)&0x7f800000);
}

// One warp per vector. Query values are rounded and widened in place.
__global__ void quantize(B* x, F* keys, float* scales, const int64_t* slots) {
  int64_t row=blockIdx.x;
  int lane=threadIdx.x;
  float v[4], peak=0;
  for (int i=0;i<4;i++) {
    v[i]=float(x[row*D+i*32+lane]);
    peak=fmaxf(peak,fabsf(v[i]));
  }
  float s=scale(peak);
  int64_t dst=slots ? slots[row] : row;
  if (dst<0) return;
  if (slots && !lane) scales[dst]=s;
  for (int i=0;i<4;i++) {
    F b(v[i]/s);
    if (slots) keys[dst*D+i*32+lane]=b;
    else x[row*D+i*32+lane]=B(float(b)*s);
  }
}

__global__ void scores(const B* __restrict__ q,const B* __restrict__ weights,int heads,const F* __restrict__ keys,
                       const float* __restrict__ scales,const int* __restrict__ table,int stride,
                       const int* __restrict__ owners,const int64_t* __restrict__ pos,int budget,
                       int window,int scratch_stride,unsigned* __restrict__ out) {
  extern __shared__ float sm[];
  int64_t row=blockIdx.y;
  int end=int(pos[row])+1;
  int j0=(window>0 && end>window) ? (end-window) : 0;
  int n=end-j0;
  if (n<=budget) return;
  float* sq=sm;
  float* sw=sm+heads*D;
  const int tid=threadIdx.x;
  for (int idx=tid; idx<heads*D; idx+=blockDim.x) sq[idx]=float(q[row*heads*D+idx]);
  for (int h=tid; h<heads; h+=blockDim.x) sw[h]=float(weights[row*heads+h]);
  __syncthreads();
  const int lane=tid&31, warp=tid>>5;
  const float inv_norm=rsqrtf(float(heads*D));
  const int* map=table+int64_t(owners[row])*stride+j0;
  for (int j=blockIdx.x*8+warp;j<n;j+=gridDim.x*8) {
    int64_t k=map[j];
    uint32_t raw=*reinterpret_cast<const uint32_t*>(keys+k*D+lane*4);
    F kb[4];
    std::memcpy(kb,&raw,4);
    const float v0=float(kb[0]), v1=float(kb[1]), v2=float(kb[2]), v3=float(kb[3]);
    float sum=0.f;
    for (int h=0;h<heads;h++) {
      const float4 qv=*reinterpret_cast<const float4*>(sq+h*D+lane*4);
      float dot=fmaf(v0,qv.x,fmaf(v1,qv.y,fmaf(v2,qv.z,v3*qv.w)));
      for (int i=16;i;i>>=1) dot+=__shfl_xor_sync(~0u,dot,i);
      sum=fmaf(fmaxf(dot,0.f),sw[h],sum);
    }
    if (!lane) {
      float score=sum*scales[k]*inv_norm;
      unsigned bits=score==0.f ? 0u : __float_as_uint(score);
      out[row*scratch_stride+j]=bits ^ (bits>>31 ? ~0u : 0x80000000u);
    }
  }
}

// Radix selection of the kth largest score. Ties take the earliest logical positions.
// Stable compaction returns physical addresses in causal order, excluding all padding.
__global__ void select_tokens(const unsigned* all,int budget,const int* table,int stride,const int* owners,
                              const int64_t* pos,int window,int scratch_stride,int* output,int ld,int* counts) {
  using Scan=cub::BlockScan<int,256>;
  __shared__ typename Scan::TempStorage tmp;
  __shared__ unsigned hist[256], prefix, remaining;
  int64_t row=blockIdx.x;
  int tid=threadIdx.x;
  int end=int(pos[row])+1;
  int j0=(window>0 && end>window) ? (end-window) : 0;
  int n=end-j0;
  const int* map=table+int64_t(owners[row])*stride+j0;
  const unsigned* a=all+row*scratch_stride;
  int* dst=output+row*ld;
  if (!tid) { counts[row]=min(n,budget); remaining=budget; prefix=0; }
  if(n<=budget) {
    for(int j=tid;j<n;j+=256) dst[j]=map[j];
    return;
  }
  unsigned mask=0;
  for(int shift=24;shift>=0;shift-=8) {
    hist[tid]=0;
    __syncthreads();
    for(int j=tid;j<n;j+=256) {
      unsigned x=a[j];
      if ((x&mask)==prefix) atomicAdd(&hist[(x>>shift)&255],1u);
    }
    __syncthreads();
    if (!tid) {
      for(int i=255;i>=0;i--) {
        if (hist[i]>=remaining) { prefix|=unsigned(i)<<shift; break; }
        remaining-=hist[i];
      }
    }
    mask|=255u<<shift;
    __syncthreads();
  }
  int ties=0, offset=0;
  for(int j=tid;j<n+tid;j+=256) {
    unsigned x=j<n ? a[j] : 0;
    int before,total;
    Scan(tmp).ExclusiveSum(int(x==prefix),before,total);
    bool keep=j<n && (x>prefix || (x==prefix && ties+before<int(remaining)));
    ties+=total;
    __syncthreads();
    Scan(tmp).ExclusiveSum(int(keep),before,total);
    if (keep) dst[offset+before]=map[j];
    offset+=total;
    __syncthreads();
  }
}
}

extern "C" cudaError_t blz_dsa_store(B* x,void* keys,float* scales,const int64_t* slots,int rows,cudaStream_t s) {
  if (!slots || rows<=0) return cudaErrorInvalidValue;
  quantize<<<rows,32,0,s>>>(x,static_cast<F*>(keys),scales,slots);
  return cudaGetLastError();
}
extern "C" cudaError_t blz_dsa_select_window(B* q,const B* weights,int heads,const void* keys,const float* scales,
  const int* table,int stride,const int* owners,const int64_t* pos,int budget,int window,int scratch_stride,
  unsigned* scratch,int* out,int ld,int* counts,int rows,cudaStream_t s) {
  if (rows<=0 || budget<=0 || ld<budget || heads<=0 || stride<=0 || scratch_stride<=0 || window<0) return cudaErrorInvalidValue;
  const int span = window>0 ? min(stride,window) : stride;
  if (scratch_stride < span) return cudaErrorInvalidValue;
  quantize<<<rows*heads,32,0,s>>>(q,nullptr,nullptr,nullptr);
  const size_t smem=size_t(heads)*(D+1)*sizeof(float);
  if (smem > 48u*1024u) return cudaErrorInvalidValue;
  int blocks_x=min(512,(span+7)/8);
  if (rows>1) blocks_x=min(blocks_x,max(1,(560+rows-1)/rows));
  scores<<<dim3(blocks_x,rows),256,smem,s>>>(q,weights,heads,static_cast<const F*>(keys),scales,
    table,stride,owners,pos,budget,window,scratch_stride,scratch);
  select_tokens<<<rows,256,0,s>>>(scratch,budget,table,stride,owners,pos,window,scratch_stride,out,ld,counts);
  return cudaGetLastError();
}
extern "C" cudaError_t blz_dsa_select(B* q,const B* weights,int heads,const void* keys,const float* scales,
  const int* table,int stride,const int* owners,const int64_t* pos,int budget,unsigned* scratch,
  int* out,int ld,int* counts,int rows,cudaStream_t s) {
  return blz_dsa_select_window(q,weights,heads,keys,scales,table,stride,owners,pos,budget,0,stride,scratch,out,ld,counts,rows,s);
}
