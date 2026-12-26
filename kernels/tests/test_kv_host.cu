// blz_kv_host_gather / blz_kv_host_fill: rows of a host pool gathered through the row cache are the pool's rows, over
// rounds of selections with repeats, line collisions and invalidated slots; every cached line holds its tag's row.
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "blaze/kv_host.h"

namespace {

void check(cudaError_t e, const char* w) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e));
    std::exit(1);
  }
}

}  // namespace

struct SideBytes {
  size_t data, scale;
};

SideBytes side_bytes(int fmt, int heads, int dim) {
  const size_t vals = size_t(heads) * dim;
  switch (fmt) {
    case BLZ_KV_NVFP4: return {vals / 2, vals / 16};
    case BLZ_KV_MXFP4: return {vals / 2, vals / 32};
    case BLZ_KV_MXFP8: return {vals, vals / 32};
    case BLZ_KV_FP8: return {vals, 0};
    case BLZ_KV_BF16:
    case BLZ_KV_FP16: return {vals * 2, 0};
    default: std::exit(1);
  }
}

int run_case(int heads, int dim, int format, const char* label, bool run_bench) {
  const int slots = 5000, lines = 1024, rows = 6, stride = 300;
  std::printf("=== kv_host test (%s, heads=%d, dim=%d) ===\n", label, heads, dim);
  const SideBytes kb = side_bytes(blz_kv_k_format(format), heads, dim);
  const SideBytes vb = side_bytes(blz_kv_v_format(format), heads, dim);
  const size_t ks_alloc = kb.scale ? kb.scale : 4, vs_alloc = vb.scale ? vb.scale : 4;
  std::mt19937 rng(5 + format);
  std::uniform_int_distribution<int> byte(0, 255);
  // host pool (mapped)
  uint8_t *hk, *hv, *hks, *hvs;
  check(cudaHostAlloc(&hk, slots * kb.data, cudaHostAllocMapped), "host alloc");
  check(cudaHostAlloc(&hv, slots * vb.data, cudaHostAllocMapped), "host alloc");
  check(cudaHostAlloc(&hks, slots * ks_alloc, cudaHostAllocMapped), "host alloc");
  check(cudaHostAlloc(&hvs, slots * vs_alloc, cudaHostAllocMapped), "host alloc");
  for (size_t i = 0; i < slots * kb.data; ++i) hk[i] = uint8_t(byte(rng));
  for (size_t i = 0; i < slots * vb.data; ++i) hv[i] = uint8_t(byte(rng));
  for (size_t i = 0; i < slots * ks_alloc; ++i) hks[i] = uint8_t(byte(rng));
  for (size_t i = 0; i < slots * vs_alloc; ++i) hvs[i] = uint8_t(byte(rng));
  auto dev = [](void* h) {
    void* d;
    check(cudaHostGetDevicePointer(&d, h, 0), "device pointer");
    return static_cast<uint8_t*>(d);
  };
  blz_nvfp4_pool pool{dev(hk), dev(hv), kb.scale ? dev(hks) : nullptr, vb.scale ? dev(hvs) : nullptr,
                      nullptr, nullptr, heads, dim, format};
  // cache and compact pool
  blz_nvfp4_row_cache cache{};
  cache.lines = lines;
  check(cudaMalloc(&cache.tag, lines * 4), "malloc");
  check(cudaMemset(cache.tag, 0xff, lines * 4), "memset");
  check(cudaMalloc(&cache.k_data, lines * kb.data), "malloc");
  check(cudaMalloc(&cache.v_data, lines * vb.data), "malloc");
  check(cudaMalloc(&cache.k_scale, lines * ks_alloc), "malloc");
  check(cudaMalloc(&cache.v_scale, lines * vs_alloc), "malloc");
  uint8_t *ok, *ov, *oks, *ovs;
  const size_t out_rows = size_t(rows) * stride;
  check(cudaMalloc(&ok, out_rows * kb.data), "malloc");
  check(cudaMalloc(&ov, out_rows * vb.data), "malloc");
  check(cudaMalloc(&oks, out_rows * ks_alloc), "malloc");
  check(cudaMalloc(&ovs, out_rows * vs_alloc), "malloc");
  blz_nvfp4_pool out{ok, ov, kb.scale ? oks : nullptr, vb.scale ? ovs : nullptr,
                     nullptr, nullptr, heads, dim, format};
  int32_t *table, *counts, *fills, *fill_n;
  check(cudaMalloc(&table, rows * stride * 4), "malloc");
  check(cudaMalloc(&counts, rows * 4), "malloc");
  check(cudaMalloc(&fills, out_rows * 12), "malloc");
  check(cudaMalloc(&fill_n, 4), "malloc");
  int bad = 0, filled_total = 0;
  {
    const std::vector<int64_t> loc{1, 1 + lines, -1, 3};
    int64_t* dloc;
    check(cudaMalloc(&dloc, loc.size() * sizeof(int64_t)), "malloc locations");
    check(cudaMemcpy(dloc, loc.data(), loc.size() * sizeof(int64_t), cudaMemcpyHostToDevice), "copy locations");
    auto seed = [&](uint8_t* buf, size_t width, int component) {
      if (!width) return;
      for (size_t r = 0; r < loc.size(); ++r)
        check(cudaMemset(buf + r * width, component + int(r), width), "seed packed row");
    };
    seed(ok, kb.data, 10);
    seed(ov, vb.data, 20);
    seed(oks, kb.scale, 30);
    seed(ovs, vb.scale, 40);
    check(blz_kv_host_publish(out, pool, cache, dloc, int(loc.size()), 0), "publish");
    check(cudaDeviceSynchronize(), "sync");
    for (size_t r = 0; r < loc.size(); ++r) {
      if (loc[r] < 0) continue;
      const size_t slot = size_t(loc[r]);
      int tag;
      check(cudaMemcpy(&tag, cache.tag + slot % lines, sizeof(tag), cudaMemcpyDeviceToHost), "read published tag");
      if (slot == 3 && tag != 3) ++bad;
      if (slot % lines == 1 && tag != 1 && tag != 1 + lines) ++bad;
      auto verify = [&](uint8_t* host, uint8_t* device, size_t width, int component) {
        if (!width) return;
        std::vector<uint8_t> expected(width, uint8_t(component + r));
        if (std::memcmp(host + slot * width, expected.data(), width)) ++bad;
        if (tag == int(slot)) {
          std::vector<uint8_t> cached(width);
          check(cudaMemcpy(cached.data(), device + slot % lines * width, width, cudaMemcpyDeviceToHost), "published row");
          if (cached != expected) ++bad;
        }
      };
      verify(hk, cache.k_data, kb.data, 10);
      verify(hv, cache.v_data, vb.data, 20);
      verify(hks, cache.k_scale, kb.scale, 30);
      verify(hvs, cache.v_scale, vb.scale, 40);
    }
    cudaFree(dloc);
  }
  std::vector<int> hot(400);
  for (auto& s : hot) s = std::uniform_int_distribution<int>(0, slots - 1)(rng);
  for (int round = 0; round < 12; ++round) {
    std::vector<int32_t> t(rows * stride, 0), c(rows);
    for (int r = 0; r < rows; ++r) {
      c[r] = std::uniform_int_distribution<int>(1, stride)(rng);
      for (int j = 0; j < c[r]; ++j)  // mostly a recurring set (cache hits), some fresh slots, colliding lines
        t[r * stride + j] = rng() % 4 ? hot[rng() % hot.size()] : int32_t(rng() % slots);
    }
    // some slots are rewritten (new tokens): host rows change, their lines are dropped first
    if (round % 3 == 2) {
      std::vector<int64_t> loc;
      for (int i = 0; i < 20; ++i) {
        const int s = hot[rng() % hot.size()];
        loc.push_back(s);
        for (size_t b = 0; b < kb.data; ++b) hk[s * kb.data + b] = uint8_t(byte(rng));
        for (size_t b = 0; b < vb.data; ++b) hv[s * vb.data + b] = uint8_t(byte(rng));
      }
      int64_t* dloc;
      check(cudaMalloc(&dloc, loc.size() * 8), "malloc");
      check(cudaMemcpy(dloc, loc.data(), loc.size() * 8, cudaMemcpyHostToDevice), "copy");
      check(blz_nvfp4_row_cache_invalidate(cache, blz_index_ptr{dloc, BLZ_I64}, int64_t(loc.size()), 0), "invalidate");
      check(cudaDeviceSynchronize(), "sync");
      cudaFree(dloc);
    }
    check(cudaMemcpy(table, t.data(), t.size() * 4, cudaMemcpyHostToDevice), "copy");
    check(cudaMemcpy(counts, c.data(), c.size() * 4, cudaMemcpyHostToDevice), "copy");
    check(cudaMemset(fill_n, 0, 4), "memset");
    check(blz_kv_host_gather(pool, cache, table, stride, counts, rows, stride, out, stride, fills, fill_n, int(out_rows), 0),
          "gather");
    check(blz_kv_host_fill(cache, out, fills, fill_n, int(out_rows), 0), "fill");
    check(cudaDeviceSynchronize(), "sync");
    int nf = 0;
    check(cudaMemcpy(&nf, fill_n, 4, cudaMemcpyDeviceToHost), "copy");
    filled_total += nf;
    std::vector<uint8_t> gk(out_rows * kb.data), gv(out_rows * vb.data);
    std::vector<uint8_t> gks(out_rows * kb.scale), gvs(out_rows * vb.scale);
    check(cudaMemcpy(gk.data(), ok, gk.size(), cudaMemcpyDeviceToHost), "copy");
    check(cudaMemcpy(gv.data(), ov, gv.size(), cudaMemcpyDeviceToHost), "copy");
    if (kb.scale) check(cudaMemcpy(gks.data(), oks, gks.size(), cudaMemcpyDeviceToHost), "copy");
    if (vb.scale) check(cudaMemcpy(gvs.data(), ovs, gvs.size(), cudaMemcpyDeviceToHost), "copy");
    for (int r = 0; r < rows; ++r)
      for (int j = 0; j < c[r]; ++j) {
        const int s = t[r * stride + j];
        const size_t o = size_t(r) * stride + j;
        if (std::memcmp(&gk[o * kb.data], &hk[s * kb.data], kb.data) ||
            std::memcmp(&gv[o * vb.data], &hv[s * vb.data], vb.data) ||
            (kb.scale && std::memcmp(&gks[o * kb.scale], &hks[s * kb.scale], kb.scale)) ||
            (vb.scale && std::memcmp(&gvs[o * vb.scale], &hvs[s * vb.scale], vb.scale)))
          ++bad;
      }
    // every line with a tag holds that slot's row
    std::vector<int32_t> tag(lines);
    std::vector<uint8_t> ck(lines * kb.data), cv(lines * vb.data);
    check(cudaMemcpy(tag.data(), cache.tag, lines * 4, cudaMemcpyDeviceToHost), "copy");
    check(cudaMemcpy(ck.data(), cache.k_data, ck.size(), cudaMemcpyDeviceToHost), "copy");
    check(cudaMemcpy(cv.data(), cache.v_data, cv.size(), cudaMemcpyDeviceToHost), "copy");
    for (int l = 0; l < lines; ++l)
      if (tag[l] >= 0 && (tag[l] % lines != l ||
                          std::memcmp(&ck[l * kb.data], &hk[tag[l] * kb.data], kb.data) ||
                          std::memcmp(&cv[l * vb.data], &hv[tag[l] * vb.data], vb.data)))
        ++bad;
  }
  std::printf("12 rounds: %d rows filled from host memory, %d mismatches %s\n", filled_total, bad, bad ? "FAIL" : "ok");
  // Deduplicated window gather with heavy overlap across 64 rows (mirrors QSA sparse prefill windows).
  {
    const int drws = 64, dstride = 128, cap = drws * dstride, ht_cap = 1 << 14;
    std::vector<int32_t> dt_h(cap, -1), dc_h(drws);
    for (int r = 0; r < drws; ++r) {
      dc_h[r] = 96 + (r % 33);
      for (int j = 0; j < dc_h[r]; ++j) dt_h[r * dstride + j] = (j < 80) ? (j * 3) : (240 + (r + j) % 120);
    }
    int32_t *dt_d = nullptr, *dc_d = nullptr, *ht_k = nullptr, *ht_v = nullptr, *uniq = nullptr, *uniq_n = nullptr, *remap = nullptr;
    int32_t *dfills = nullptr, *dfill_n = nullptr;
    uint8_t *ok_d = nullptr, *ov_d = nullptr, *oks_d = nullptr, *ovs_d = nullptr;
    check(cudaMalloc(&dt_d, cap * 4), "dt");
    check(cudaMalloc(&dc_d, drws * 4), "dc");
    check(cudaMalloc(&ht_k, ht_cap * 4), "htk");
    check(cudaMalloc(&ht_v, ht_cap * 4), "htv");
    check(cudaMalloc(&uniq, cap * 4), "uniq");
    check(cudaMalloc(&uniq_n, 4), "uniqn");
    check(cudaMalloc(&remap, cap * 4), "remap");
    check(cudaMalloc(&dfills, size_t(cap) * 12), "fills");
    check(cudaMalloc(&dfill_n, 4), "filln");
    check(cudaMalloc(&ok_d, size_t(cap) * kb.data), "ok");
    check(cudaMalloc(&ov_d, size_t(cap) * vb.data), "ov");
    check(cudaMalloc(&oks_d, size_t(cap) * ks_alloc), "oks");
    check(cudaMalloc(&ovs_d, size_t(cap) * vs_alloc), "ovs");
    check(cudaMemcpy(dt_d, dt_h.data(), cap * 4, cudaMemcpyHostToDevice), "cp dt");
    check(cudaMemcpy(dc_d, dc_h.data(), drws * 4, cudaMemcpyHostToDevice), "cp dc");
    blz_nvfp4_pool dout{ok_d, ov_d, kb.scale ? oks_d : nullptr, vb.scale ? ovs_d : nullptr,
                        nullptr, nullptr, heads, dim, format};
    check(blz_kv_host_dedup_gather(pool, cache, dt_d, dstride, dc_d, drws, dstride, ht_k, ht_v, ht_cap, uniq, uniq_n, cap,
                                   remap, dstride, dout, dfills, dfill_n, cap, 0), "dedup gather");
    check(blz_kv_host_fill(cache, dout, dfills, dfill_n, cap, 0), "dedup fill");
    int32_t un = 0;
    check(cudaMemcpy(&un, uniq_n, 4, cudaMemcpyDeviceToHost), "cp uniqn");
    std::vector<int32_t> remap_h(cap);
    std::vector<uint8_t> gk(size_t(un) * kb.data), gv(size_t(un) * vb.data);
    std::vector<uint8_t> gks(size_t(un) * kb.scale), gvs(size_t(un) * vb.scale);
    check(cudaMemcpy(remap_h.data(), remap, cap * 4, cudaMemcpyDeviceToHost), "cp remap");
    check(cudaMemcpy(gk.data(), ok_d, gk.size(), cudaMemcpyDeviceToHost), "cp gk");
    check(cudaMemcpy(gv.data(), ov_d, gv.size(), cudaMemcpyDeviceToHost), "cp gv");
    if (kb.scale) check(cudaMemcpy(gks.data(), oks_d, gks.size(), cudaMemcpyDeviceToHost), "cp gks");
    if (vb.scale) check(cudaMemcpy(gvs.data(), ovs_d, gvs.size(), cudaMemcpyDeviceToHost), "cp gvs");
    int dbad = (un <= 0 || un > 200) ? 1 : 0;
    for (int r = 0; r < drws; ++r)
      for (int j = 0; j < dc_h[r]; ++j) {
        const int s = dt_h[r * dstride + j], u = remap_h[r * dstride + j];
        if (u < 0 || u >= un || std::memcmp(&gk[size_t(u) * kb.data], &hk[size_t(s) * kb.data], kb.data) ||
            std::memcmp(&gv[size_t(u) * vb.data], &hv[size_t(s) * vb.data], vb.data) ||
            (kb.scale && std::memcmp(&gks[size_t(u) * kb.scale], &hks[size_t(s) * kb.scale], kb.scale)) ||
            (vb.scale && std::memcmp(&gvs[size_t(u) * vb.scale], &hvs[size_t(s) * vb.scale], vb.scale)))
          ++dbad;
      }
    std::printf("dedup gather: %d unique slots (from %d max), %d mismatches %s\n", un, cap, dbad, dbad ? "FAIL" : "ok");
    bad += dbad;
    cudaFree(dt_d), cudaFree(dc_d), cudaFree(ht_k), cudaFree(ht_v), cudaFree(uniq), cudaFree(uniq_n), cudaFree(remap);
    cudaFree(dfills), cudaFree(dfill_n), cudaFree(ok_d), cudaFree(ov_d), cudaFree(oks_d), cudaFree(ovs_d);
  }
  // Bounded-prefix multi-row dedup (512 rows x 128 cols = 65536 refs into <= 512 distinct physical slots).
  {
    const int drws = 512, dstride = 128, remap_elems = drws * dstride, ucap = 512, ht_cap = 1024;
    std::vector<int32_t> dt_h(remap_elems, -1), dc_h(drws);
    for (int r = 0; r < drws; ++r) {
      dc_h[r] = 64 + (r % 65);
      for (int j = 0; j < dc_h[r]; ++j) dt_h[r * dstride + j] = (r + j * 7) % ucap;
    }
    int32_t *dt_d = nullptr, *dc_d = nullptr, *ht_k = nullptr, *ht_v = nullptr, *uniq = nullptr, *uniq_n = nullptr, *remap = nullptr;
    int32_t *dfills = nullptr, *dfill_n = nullptr;
    uint8_t *ok_d = nullptr, *ov_d = nullptr, *oks_d = nullptr, *ovs_d = nullptr;
    check(cudaMalloc(&dt_d, size_t(remap_elems) * 4), "dt");
    check(cudaMalloc(&dc_d, size_t(drws) * 4), "dc");
    check(cudaMalloc(&ht_k, size_t(ht_cap) * 4), "htk");
    check(cudaMalloc(&ht_v, size_t(ht_cap) * 4), "htv");
    check(cudaMalloc(&uniq, size_t(ucap) * 4), "uniq");
    check(cudaMalloc(&uniq_n, 4), "uniqn");
    check(cudaMalloc(&remap, size_t(remap_elems) * 4), "remap");
    check(cudaMalloc(&dfills, size_t(ucap) * 12), "fills");
    check(cudaMalloc(&dfill_n, 4), "filln");
    check(cudaMalloc(&ok_d, size_t(ucap) * kb.data), "ok");
    check(cudaMalloc(&ov_d, size_t(ucap) * vb.data), "ov");
    check(cudaMalloc(&oks_d, size_t(ucap) * ks_alloc), "oks");
    check(cudaMalloc(&ovs_d, size_t(ucap) * vs_alloc), "ovs");
    check(cudaMemcpy(dt_d, dt_h.data(), size_t(remap_elems) * 4, cudaMemcpyHostToDevice), "cp dt");
    check(cudaMemcpy(dc_d, dc_h.data(), size_t(drws) * 4, cudaMemcpyHostToDevice), "cp dc");
    blz_nvfp4_pool dout{ok_d, ov_d, kb.scale ? oks_d : nullptr, vb.scale ? ovs_d : nullptr,
                        nullptr, nullptr, heads, dim, format};
    check(blz_kv_host_dedup_gather(pool, cache, dt_d, dstride, dc_d, drws, dstride, ht_k, ht_v, ht_cap, uniq, uniq_n, ucap,
                                   remap, dstride, dout, dfills, dfill_n, ucap, 0), "bounded dedup gather");
    check(blz_kv_host_fill(cache, dout, dfills, dfill_n, ucap, 0), "bounded dedup fill");
    int32_t un = 0;
    check(cudaMemcpy(&un, uniq_n, 4, cudaMemcpyDeviceToHost), "cp uniqn");
    std::vector<int32_t> remap_h(remap_elems);
    std::vector<uint8_t> gk(size_t(un) * kb.data), gv(size_t(un) * vb.data);
    std::vector<uint8_t> gks(size_t(un) * kb.scale), gvs(size_t(un) * vb.scale);
    check(cudaMemcpy(remap_h.data(), remap, size_t(remap_elems) * 4, cudaMemcpyDeviceToHost), "cp remap");
    check(cudaMemcpy(gk.data(), ok_d, gk.size(), cudaMemcpyDeviceToHost), "cp gk");
    check(cudaMemcpy(gv.data(), ov_d, gv.size(), cudaMemcpyDeviceToHost), "cp gv");
    if (kb.scale) check(cudaMemcpy(gks.data(), oks_d, gks.size(), cudaMemcpyDeviceToHost), "cp gks");
    if (vb.scale) check(cudaMemcpy(gvs.data(), ovs_d, gvs.size(), cudaMemcpyDeviceToHost), "cp gvs");
    int dbad = (un <= 0 || un > ucap) ? 1 : 0;
    for (int r = 0; r < drws; ++r)
      for (int j = 0; j < dc_h[r]; ++j) {
        const int s = dt_h[r * dstride + j], u = remap_h[r * dstride + j];
        if (u < 0 || u >= un || std::memcmp(&gk[size_t(u) * kb.data], &hk[size_t(s) * kb.data], kb.data) ||
            std::memcmp(&gv[size_t(u) * vb.data], &hv[size_t(s) * vb.data], vb.data) ||
            (kb.scale && std::memcmp(&gks[size_t(u) * kb.scale], &hks[size_t(s) * kb.scale], kb.scale)) ||
            (vb.scale && std::memcmp(&gvs[size_t(u) * vb.scale], &hvs[size_t(s) * vb.scale], vb.scale)))
          ++dbad;
      }
    std::printf("bounded dedup gather (%dx%d -> <=%d): %d unique, %d mismatches %s\n", drws, dstride, ucap, un, dbad,
                dbad ? "FAIL" : "ok");
    bad += dbad;
    cudaFree(dt_d), cudaFree(dc_d), cudaFree(ht_k), cudaFree(ht_v), cudaFree(uniq), cudaFree(uniq_n), cudaFree(remap);
    cudaFree(dfills), cudaFree(dfill_n), cudaFree(ok_d), cudaFree(ov_d), cudaFree(oks_d), cudaFree(ovs_d);
  }
  // bandwidth of gathers from host memory without the cache: 64 rows x 2048 slots of a 200k-slot pool
  if (run_bench) {
    const int big = 200000, rws = 64, cnt = 2048;
    uint8_t *bk, *bv, *bks, *bvs;
    check(cudaHostAlloc(&bk, size_t(big) * kb.data, cudaHostAllocMapped), "host alloc");
    check(cudaHostAlloc(&bv, size_t(big) * vb.data, cudaHostAllocMapped), "host alloc");
    check(cudaHostAlloc(&bks, size_t(big) * ks_alloc, cudaHostAllocMapped), "host alloc");
    check(cudaHostAlloc(&bvs, size_t(big) * vs_alloc, cudaHostAllocMapped), "host alloc");
    blz_nvfp4_pool bp{dev(bk), dev(bv), kb.scale ? dev(bks) : nullptr, vb.scale ? dev(bvs) : nullptr,
                      nullptr, nullptr, heads, dim, format};
    uint8_t *gk, *gv, *gks, *gvs;
    check(cudaMalloc(&gk, size_t(rws) * cnt * kb.data), "malloc");
    check(cudaMalloc(&gv, size_t(rws) * cnt * vb.data), "malloc");
    check(cudaMalloc(&gks, size_t(rws) * cnt * ks_alloc), "malloc");
    check(cudaMalloc(&gvs, size_t(rws) * cnt * vs_alloc), "malloc");
    blz_nvfp4_pool go{gk, gv, kb.scale ? gks : nullptr, vb.scale ? gvs : nullptr,
                      nullptr, nullptr, heads, dim, format};
    std::vector<int32_t> t(size_t(rws) * cnt), c(rws, cnt);
    for (auto& v : t) v = int32_t(rng() % big);
    int32_t *dt, *dc;
    check(cudaMalloc(&dt, t.size() * 4), "malloc");
    check(cudaMalloc(&dc, rws * 4), "malloc");
    check(cudaMemcpy(dt, t.data(), t.size() * 4, cudaMemcpyHostToDevice), "copy");
    check(cudaMemcpy(dc, c.data(), rws * 4, cudaMemcpyHostToDevice), "copy");
    blz_nvfp4_row_cache none{};
    cudaEvent_t a0, a1;
    cudaEventCreate(&a0), cudaEventCreate(&a1);
    check(blz_kv_host_gather(bp, none, dt, cnt, dc, rws, cnt, go, cnt, nullptr, nullptr, 0, 0), "gather");
    cudaEventRecord(a0);
    for (int i = 0; i < 5; ++i) blz_kv_host_gather(bp, none, dt, cnt, dc, rws, cnt, go, cnt, nullptr, nullptr, 0, 0);
    cudaEventRecord(a1);
    check(cudaEventSynchronize(a1), "time");
    float ms = 0;
    cudaEventElapsedTime(&ms, a0, a1);
    const double bytes = double(rws) * cnt * (kb.data + vb.data + kb.scale + vb.scale);
    std::printf("gather from host memory: %.1f MB in %.2f ms, %.1f GB/s\n", bytes / 1e6, ms / 5, bytes / (ms / 5) / 1e6);
    cudaEventDestroy(a0), cudaEventDestroy(a1);
    cudaFree(dt), cudaFree(dc), cudaFree(gk), cudaFree(gv), cudaFree(gks), cudaFree(gvs);
    cudaFreeHost(bk), cudaFreeHost(bv), cudaFreeHost(bks), cudaFreeHost(bvs);
  }
  cudaFree(cache.tag), cudaFree(cache.k_data), cudaFree(cache.v_data), cudaFree(cache.k_scale), cudaFree(cache.v_scale);
  cudaFree(ok), cudaFree(ov), cudaFree(oks), cudaFree(ovs), cudaFree(table), cudaFree(counts), cudaFree(fills), cudaFree(fill_n);
  cudaFreeHost(hk), cudaFreeHost(hv), cudaFreeHost(hks), cudaFreeHost(hvs);
  return bad ? 1 : 0;
}

int main() {
  int rc = 0;
  rc |= run_case(2, 256, BLZ_KV_NVFP4, "nvfp4", true);
  rc |= run_case(1, 256, BLZ_KV_NVFP4, "nvfp4", true);
  rc |= run_case(1, 256, BLZ_KV_MXFP4, "mxfp4", false);
  rc |= run_case(2, 256, BLZ_KV_MXFP4, "mxfp4", false);
  rc |= run_case(1, 256, BLZ_KV_MXFP8, "mxfp8", false);
  rc |= run_case(2, 256, BLZ_KV_MXFP8, "mxfp8", false);
  rc |= run_case(1, 256, BLZ_KV_FP8, "fp8", false);
  rc |= run_case(1, 256, BLZ_KV_FP16, "fp16", false);
  rc |= run_case(1, 256, BLZ_KV_BF16, "bf16", false);
  rc |= run_case(1, 256, blz_kv_pack_format(BLZ_KV_MXFP8, BLZ_KV_NVFP4), "mxfp8:nvfp4", false);
  rc |= run_case(2, 256, blz_kv_pack_format(BLZ_KV_BF16, BLZ_KV_MXFP4), "bf16:mxfp4", false);
  rc |= run_case(1, 256, blz_kv_pack_format(BLZ_KV_FP16, BLZ_KV_FP8), "fp16:fp8", false);
  return rc;
}
