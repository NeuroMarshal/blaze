// Wide route of HybridMoe (see blaze/hybrid.h, blaze/moe_wide.h): prefill-sized layer calls over every tier.
//
// One pass (<= wide_tokens tokens):
//   1. routes grouped by expert on the host (token order inside an expert); placement read under swap_mu_
//   2. GPU0-resident experts run on GPU0, GPU1-resident ones on GPU1, RAM experts are streamed to whichever GPU is
//      expected to finish first (stream and compute estimates; GPU1 also pays for receiving x and returning y)
//   3. per GPU: batches of items -> gate_up -> h_encode -> down; streamed batches alternate two staging halves, so
//      the copy engine fills one while the kernels read the other
//   4. GPU1's y goes back through pinned host memory (two halves) into GPU0's route-indexed y; combine on GPU0
// SSD-tier experts are streamed like RAM ones from a ring of pinned slots that ssd_io reader threads fill ahead, in the
// order the batches consume them (a 4096-token chunk touches nearly every expert of a layer).
// The arithmetic is the narrow route's, so a token's output does not depend on the route or the placement.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <future>
#include <stdexcept>
#include <utility>

#include "blaze/hybrid.h"
#include "blaze/moe_wide.h"
#include "blaze/nvfp4_gemm.h"
#include "blaze/log.h"

namespace blaze {

namespace {

constexpr int kBatchRoutes = 8192;  // routes per batch: h / h_planes and GPU1's y halves are sized for this
// Cost model of the RAM-expert split (microseconds): one PCIe 4.0 x16 link per GPU, and the measured wide kernels.
constexpr double kLinkBytesPerUs = 22000.0;
constexpr double kUsPerRoute = 0.5;

void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string("blaze wide: ") + what + ": " + cudaGetErrorString(e));
}

template <class T>
void dev_alloc(T** p, size_t n, const char* what) {
  check(cudaMalloc(reinterpret_cast<void**>(p), std::max<size_t>(1, n) * sizeof(T)), what);
}

template <class T>
void host_alloc(T** p, size_t n, const char* what) {
  check(cudaHostAlloc(reinterpret_cast<void**>(p), std::max<size_t>(1, n) * sizeof(T), cudaHostAllocPortable), what);
}

void project_experts(float cap, const blz_wide_batch& batch, cudaStream_t stream) {
  check(blz_wide_gate_up_v2(cap, &batch, stream), "gate_up");
  check(blz_wide_h_encode(&batch, stream), "h_encode");
  if (batch.a8) check(blz_wide_to_a8(batch.h_planes, batch.n_routes, batch.inter, stream), "h to a8");
  check(blz_wide_down_v2(cap, &batch, stream), "down");
}

}  // namespace

struct HybridMoe::Wide {
  struct Gpu {
    int device = -1;
    bool native_fp4 = false;
    cudaStream_t compute = nullptr;  // GPU1 only (GPU0 computes on the caller's stream)
    cudaStream_t copy = nullptr;     // record uploads
    cudaStream_t aux = nullptr;      // GPU0: imports of GPU1's y; GPU1: exports of its y
    uint8_t* staging = nullptr;      // [2][slots] records
    cudaEvent_t staged[2] = {}, freed[2] = {};
    uint16_t* x = nullptr;           // GPU1: token columns
    uint8_t* x_planes = nullptr;
    int32_t* x_emax = nullptr;
    blz_wide_item* items = nullptr;
    int2* tiles = nullptr;
    int32_t* route_token = nullptr;
    int32_t* route_of = nullptr;     // GPU0 & GPU1
    float* wts = nullptr;            // GPU1
    int32_t* route_counts = nullptr;
    uint16_t* h = nullptr;
    uint8_t* h_planes = nullptr;
    int32_t* h_emax = nullptr;
    uint16_t* y = nullptr;           // GPU0: [routes_cap][H]; GPU1: [2][kBatchRoutes][H] (half 1 also holds FP32 partial acc)
    cudaEvent_t y_ready[2] = {};     // GPU1: a y half was written (compute) / exported (aux)
    cudaEvent_t y_exported[2] = {};
    cudaEvent_t y_imported[2] = {};  // GPU0 aux: a y half was copied from the host
    cudaEvent_t host_consumed[2] = {};
    cudaEvent_t x_consumed = nullptr;
    cudaEvent_t kernels_done = nullptr;
  } gpu[2];
  int tokens_cap = 0, routes_cap = 0, items_cap = 0, tiles_cap = 0;
  int host_buf = 0;
  // pinned host (double-buffered route tables so passes run async)
  int32_t* ids = nullptr;
  uint16_t* x_host = nullptr;
  uint16_t* y_host = nullptr;  // [2][kBatchRoutes][H]
  blz_wide_item* items_host[2][2] = {};
  int2* tiles_host[2][2] = {};
  int32_t* route_token_host[2] = {};
  int32_t* route_of_host[2] = {};
  float* wts_host[2] = {};
  std::vector<int32_t> route_offsets, route_cursors, grouped_routes;
  // SSD-tier read-ahead: pinned slots and, per GPU, an event per slot recorded after its record left for the device.
  std::vector<uint8_t*> ahead;
  std::vector<cudaEvent_t> ahead_copied[2];
  cudaEvent_t ids_ready = nullptr, x_ready = nullptr, imports_done = nullptr;
};

void HybridMoe::init_wide() {
  if (cfg_.wide_tokens <= 0) return;
  // one expert takes at most one route per token: wide_tokens <= kBatchRoutes keeps every batch within the buffers
  if (cfg_.wide_tokens > kBatchRoutes) {
    std::fprintf(stderr, "blaze moe: wide_tokens %d above %d: %d\n", cfg_.wide_tokens, kBatchRoutes, kBatchRoutes);
    cfg_.wide_tokens = kBatchRoutes;
  }
  const expert::Geometry geo = store_->geometry();
  const int H = geo.hidden, I = geo.inter, E = num_experts();
  auto* w = new Wide;
  wide_ = w;
  w->tokens_cap = cfg_.wide_tokens;
  w->routes_cap = cfg_.wide_tokens * cfg_.topk;
  w->items_cap = E;
  w->tiles_cap = w->routes_cap / BLZ_WIDE_TILE_COLS + E;
  w->route_offsets.resize(E + 1);
  w->route_cursors.resize(E);
  w->grouped_routes.resize(w->routes_cap);
  // Adaptive staging slots when wide_slots == 0: target up to ~96 MiB (capped at 1/64 of GPU total VRAM) per GPU,
  // clamped to [8, 16] so both 8 GiB laptops and 16+ GiB workstations balance batch size against VRAM footprint.
  int slots = cfg_.wide_slots;
  if (slots <= 0) {
    size_t min_total = size_t(16) << 30;
    for (int g = 0; g < 2; ++g) {
      const int dev = g == 0 ? cfg_.gpu0 : cfg_.gpu1;
      if (dev < 0) continue;
      size_t free_b = 0, total_b = 0;
      if (cudaSetDevice(dev) == cudaSuccess && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b > 0)
        min_total = std::min(min_total, total_b);
    }
    const size_t budget = std::min(size_t(96) << 20, min_total / 64);
    slots = int(budget / std::max<size_t>(1, 2 * stride_));
    slots = std::max(8, std::min(16, slots));
    cfg_.wide_slots = slots;
  }
  for (int g = 0; g < 2; ++g) {
    Wide::Gpu& d = w->gpu[g];
    d.device = g == 0 ? cfg_.gpu0 : cfg_.gpu1;
    if (d.device < 0) continue;
    check(cudaSetDevice(d.device), "set device");
    d.native_fp4 = cfg_.wide_fp4 && H % 64 == 0 && I % 64 == 0 && blz_nvfp4_gemm_w4a4_supported();
    for (cudaStream_t* s : {&d.copy, &d.aux}) check(cudaStreamCreateWithFlags(s, cudaStreamNonBlocking), "stream");
    if (g == 1) check(cudaStreamCreateWithFlags(&d.compute, cudaStreamNonBlocking), "stream");
    for (int h = 0; h < 2; ++h) {
      for (cudaEvent_t* e : {&d.staged[h], &d.freed[h], &d.y_ready[h], &d.y_exported[h], &d.y_imported[h]})
        check(cudaEventCreateWithFlags(e, cudaEventDisableTiming), "event");
      check(cudaEventCreateWithFlags(&d.host_consumed[h], cudaEventDisableTiming), "event");
    }
    if (g == 1) check(cudaEventCreateWithFlags(&d.x_consumed, cudaEventDisableTiming), "event");
    check(cudaEventCreateWithFlags(&d.kernels_done, cudaEventDisableTiming), "event");
    dev_alloc(&d.staging, 2 * size_t(slots) * stride_, "staging");
    if (g == 1) dev_alloc(&d.x, size_t(w->tokens_cap) * H, "x");
    dev_alloc(&d.x_planes, size_t(w->tokens_cap) * 3 * H, "x planes");
    dev_alloc(&d.x_emax, size_t(w->tokens_cap), "x emax");
    dev_alloc(&d.items, size_t(w->items_cap), "items");
    dev_alloc(&d.tiles, size_t(w->tiles_cap), "tiles");
    dev_alloc(&d.route_token, size_t(w->routes_cap), "route tokens");
    dev_alloc(&d.route_of, size_t(w->routes_cap), "route_of");
    if (g == 1) dev_alloc(&d.wts, size_t(w->routes_cap), "wts");
    if (g == 0 && (d.native_fp4 || cfg_.device_routes) && resident_only())
      dev_alloc(&d.route_counts, E, "route counts");
    dev_alloc(&d.h, size_t(kBatchRoutes) * I, "h");
    dev_alloc(&d.h_planes, size_t(kBatchRoutes) * 3 * I, "h planes");
    dev_alloc(&d.h_emax, size_t(kBatchRoutes), "h emax");
    const size_t gpu1_y_elems =
        std::max<size_t>(2 * size_t(kBatchRoutes), size_t(kBatchRoutes) + 2 * size_t(w->tokens_cap)) * H;
    dev_alloc(&d.y, g == 0 ? size_t(w->routes_cap) * H : gpu1_y_elems, "y");
    for (int b = 0; b < 2; ++b) {
      host_alloc(&w->items_host[b][g], size_t(w->items_cap), "items");
      host_alloc(&w->tiles_host[b][g], size_t(w->tiles_cap), "tiles");
    }
    w->ahead_copied[g].resize(size_t(std::max(2, cfg_.ssd_io_threads)));
    for (cudaEvent_t& e : w->ahead_copied[g]) check(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "event");
  }
  check(cudaSetDevice(cfg_.gpu0), "set gpu0");
  check(cudaEventCreateWithFlags(&w->ids_ready, cudaEventDisableTiming), "event");
  check(cudaEventCreateWithFlags(&w->x_ready, cudaEventDisableTiming), "event");
  check(cudaEventCreateWithFlags(&w->imports_done, cudaEventDisableTiming), "event");
  host_alloc(&w->ids, size_t(w->routes_cap), "ids");
  for (int b = 0; b < 2; ++b) {
    host_alloc(&w->route_token_host[b], size_t(w->routes_cap), "route tokens");
    host_alloc(&w->route_of_host[b], size_t(w->routes_cap), "route_of");
    if (cfg_.gpu1 >= 0) host_alloc(&w->wts_host[b], size_t(w->routes_cap), "wts");
  }
  if (cfg_.gpu1 >= 0) {
    host_alloc(&w->x_host, size_t(w->tokens_cap) * H, "x");
    const size_t y_host_elems =
        std::max<size_t>(2 * size_t(kBatchRoutes), size_t(kBatchRoutes) + size_t(w->tokens_cap)) * H;
    host_alloc(&w->y_host, y_host_elems, "y");
  }
  w->ahead.resize(size_t(std::max(2, cfg_.ssd_io_threads)));
  for (uint8_t*& b : w->ahead) host_alloc(&b, stride_, "ssd read-ahead");
  prefill_routes_.assign(size_t(num_layers()) * E, 0);
}

void HybridMoe::free_wide() {
  Wide* w = wide_;
  if (!w) return;
  for (int g = 0; g < 2; ++g) {
    Wide::Gpu& d = w->gpu[g];
    if (d.device < 0) continue;
    cudaSetDevice(d.device);
    cudaDeviceSynchronize();
    for (cudaStream_t s : {d.compute, d.copy, d.aux})
      if (s) cudaStreamDestroy(s);
    for (int h = 0; h < 2; ++h) {
      for (cudaEvent_t e : {d.staged[h], d.freed[h], d.y_ready[h], d.y_exported[h], d.y_imported[h]}) cudaEventDestroy(e);
      cudaEventDestroy(d.host_consumed[h]);
    }
    if (d.x_consumed) cudaEventDestroy(d.x_consumed);
    cudaEventDestroy(d.kernels_done);
    for (void* p : {(void*)d.staging, (void*)d.x, (void*)d.x_planes, (void*)d.x_emax, (void*)d.items,
                    (void*)d.tiles, (void*)d.route_token, (void*)d.route_of, (void*)d.wts, (void*)d.h,
                    (void*)d.h_planes, (void*)d.h_emax, (void*)d.y, (void*)d.route_counts})
      if (p) cudaFree(p);
    for (int b = 0; b < 2; ++b) {
      cudaFreeHost(w->items_host[b][g]);
      cudaFreeHost(w->tiles_host[b][g]);
    }
    for (cudaEvent_t e : w->ahead_copied[g]) cudaEventDestroy(e);
  }
  cudaSetDevice(cfg_.gpu0);
  cudaEventDestroy(w->ids_ready);
  cudaEventDestroy(w->x_ready);
  cudaEventDestroy(w->imports_done);
  for (void* p : {(void*)w->ids, (void*)w->x_host, (void*)w->y_host,
                  (void*)w->route_token_host[0], (void*)w->route_token_host[1],
                  (void*)w->route_of_host[0], (void*)w->route_of_host[1],
                  (void*)w->wts_host[0], (void*)w->wts_host[1]})
    if (p) cudaFreeHost(p);
  for (uint8_t* b : w->ahead) cudaFreeHost(b);
  delete w;
  wide_ = nullptr;
}

void HybridMoe::sync_wide_locked() {
  if (!wide_) return;
  for (int g = 0; g < 2; ++g) {
    Wide::Gpu& d = wide_->gpu[g];
    if (d.device < 0 || !d.kernels_done) continue;
    check(cudaSetDevice(d.device), "set device");
    check(cudaEventSynchronize(d.kernels_done), "sync wide");
  }
  check(cudaSetDevice(cfg_.gpu0), "set gpu0");
}

cudaError_t HybridMoe::forward_wide(int layer, const uint16_t* x, int tokens, const int32_t* ids, const float* w,
                                    uint16_t* out, cudaStream_t stream) {
  if (!wide_) return cudaErrorNotSupported;
  const int H = store_->geometry().hidden, K = cfg_.topk;
  const int capacity = wide_->gpu[0].route_counts && cfg_.device_routes
      ? std::min(wide_->tokens_cap, kBatchRoutes / K) : wide_->tokens_cap;
  for (int t0 = 0; t0 < tokens; t0 += capacity) {
    const int n = std::min(capacity, tokens - t0);
    const cudaError_t err = wide_pass(layer, x + size_t(t0) * H, n, ids + size_t(t0) * K, w + size_t(t0) * K,
                                      out + size_t(t0) * H, stream);
    if (err != cudaSuccess) return err;
  }
  return cudaSuccess;
}

cudaError_t HybridMoe::wide_pass(int layer, const uint16_t* x, int T, const int32_t* ids, const float* wts,
                                 uint16_t* out, cudaStream_t stream) {
  struct WideGuard {
    HybridMoe* m;
    explicit WideGuard(HybridMoe* self) : m(self) {
      m->wide_inflight_.fetch_add(1, std::memory_order_relaxed);
    }
    ~WideGuard() {
      const int64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                             std::chrono::steady_clock::now().time_since_epoch())
                             .count();
      m->last_wide_ns_.store(ns, std::memory_order_relaxed);
      m->wide_inflight_.fetch_sub(1, std::memory_order_relaxed);
    }
  } wide_guard(this);
  Wide& W = *wide_;
  const expert::Geometry geo = store_->geometry();
  const int H = geo.hidden, I = geo.inter, K = cfg_.topk, E = num_experts();
  const int slots = std::max(1, cfg_.wide_slots);
  const int R = T * K;
  const bool has_gpu1 = cfg_.gpu1 >= 0;
  const bool async = resident_only() || (cfg_.device_routes && !has_gpu1);
  const auto native = [&](int gpu) { return T >= 64 && W.gpu[gpu].native_fp4; };
  const auto encode = [&](int gpu, const uint16_t* input, cudaStream_t s) {
    auto& d = W.gpu[gpu];
    if (native(gpu)) {
      check(blz_nvfp4_quant_rows(input, H, T, H, d.x_planes, d.x_planes + size_t(T) * (H / 2),
                                reinterpret_cast<float*>(d.x_emax), s), "encode fp4");
    } else {
      check(blz_wide_encode(input, T, H, d.x_planes, d.x_emax, s), "encode");
      if (cfg_.wide_a8) check(blz_wide_to_a8(d.x_planes, T, H, s), "x to a8");
    }
  };
  try {
    check(cudaSetDevice(cfg_.gpu0), "set gpu0");
    if (async)
      check(cudaStreamWaitEvent(stream, W.gpu[0].kernels_done, 0), "previous wide pass");
    auto& local = W.gpu[0];
    if (local.route_counts && (native(0) || cfg_.device_routes) && R <= kBatchRoutes) {
      const int tiles = R / BLZ_WIDE_TILE_COLS + E;
      check(blz_wide_plan_resident(ids, R, K, E, slot0_dev_ + size_t(layer) * E, pool0_, stride_, local.route_counts,
                                 local.items, local.tiles, tiles, local.route_token, local.route_of, stream), "device routes");
      encode(0, x, stream);
      blz_wide_batch bt{};
      bt.items = local.items, bt.tiles = local.tiles, bt.n_tiles = tiles, bt.n_routes = R;
      bt.route_token = local.route_token, bt.x_planes = local.x_planes, bt.x_emax = local.x_emax;
      bt.mult = mult0_ + size_t(layer) * E * 3, bt.hidden = H, bt.inter = I;
      bt.h = local.h, bt.h_planes = local.h_planes, bt.h_emax = local.h_emax, bt.y = local.y;
      bt.native_fp4 = native(0), bt.a8 = cfg_.wide_a8 && !bt.native_fp4, bt.tokens = T;
      bt.gate_cap = cfg_.gate_cap, bt.up_cap = cfg_.up_cap;
      project_experts(geo.relu2_cap, bt, stream);
      check(blz_wide_combine(local.route_of, wts, local.y, T, K, H, out, stream), "combine");
      check(cudaEventRecord(local.kernels_done, stream), "wide pass done");
      return cudaSuccess;
    }
    const int buf = W.host_buf;
    for (int g = 0; g < 2; ++g) {
      if (W.gpu[g].device < 0) continue;
      check(cudaSetDevice(W.gpu[g].device), "set device");
      check(cudaEventSynchronize(W.gpu[g].host_consumed[buf]), "host tables consumed");
    }
    check(cudaSetDevice(cfg_.gpu0), "set gpu0");
    check(cudaMemcpyAsync(W.ids, ids, size_t(R) * 4, cudaMemcpyDeviceToHost, stream), "ids");
    // The CPU only needs route IDs before grouping. Mark that transfer separately so grouping overlaps GPU0's
    // encoding and GPU1's x staging; all GPU work still remains ordered on the caller stream.
    check(cudaEventRecord(W.ids_ready, stream), "ids ready");
    if (has_gpu1) {
      check(cudaStreamWaitEvent(stream, W.gpu[1].x_consumed, 0), "wait x consumed");
      check(cudaMemcpyAsync(W.x_host, x, size_t(T) * H * 2, cudaMemcpyDeviceToHost, stream), "x to host");
      check(cudaMemcpyAsync(W.wts_host[buf], wts, size_t(R) * 4, cudaMemcpyDeviceToHost, stream), "wts to host");
      check(cudaEventRecord(W.x_ready, stream), "x ready");
    }
    encode(0, x, stream);
    check(cudaEventSynchronize(W.ids_ready), "ids ready");

    auto& start = W.route_offsets;
    auto& fill = W.route_cursors;
    auto& by_expert = W.grouped_routes;
    if (cfg_.group_routes) {
      if (cfg_.group_routes(W.ids, R, E, start.data(), fill.data(), by_expert.data()) != 0)
        throw std::runtime_error("expert id out of range");
    } else {
      std::fill(start.begin(), start.end(), 0);
      for (int r = 0; r < R; ++r) {
        const int e = W.ids[r];
        if (e < 0 || e >= E) throw std::runtime_error("expert id out of range");
        ++start[e + 1];
      }
      for (int e = 0; e < E; ++e) start[e + 1] += start[e];
      std::copy_n(start.begin(), E, fill.begin());
      for (int r = 0; r < R; ++r) by_expert[fill[W.ids[r]]++] = r;
    }
    const auto count = [&](int e) { return start[e + 1] - start[e]; };

    std::unique_lock<std::mutex> lock(swap_mu_);
    // Experts per GPU: resident ones first, then the streamed RAM experts.
    struct Item {
      int e;
      bool streamed;
      const uint8_t* src;  // device record (resident) or host record (streamed; null: read from SSD)
    };
    std::vector<Item> res[2], ram;
    for (int e = 0; e < E; ++e) {
      if (count(e) == 0) continue;
      const size_t i = size_t(layer) * E + e;
      const Tier t = placement_.tier[i];
      const int slot = placement_.slot[i];
      if (t == Tier::kGpu0) res[0].push_back({e, false, gpu_slot(Tier::kGpu0, slot)});
      else if (t == Tier::kGpu1) res[1].push_back({e, false, gpu_slot(Tier::kGpu1, slot)});
      else ram.push_back({e, true, host_records_[i]});
      prefill_routes_[i] += uint32_t(count(e));
    }
    // Split the RAM experts. Each GPU's time ~ max(its link's host -> device bytes, its compute); GPU1's partial y
    // comes back over GPU0's host -> device direction as one [T][H] FP32 sum once T >= 256 (else BF16 per route).
    const double shape_scale = (double(H) * double(I)) / (768.0 * 4096.0);
    const double us_per_route = (native(0) ? 0.10 : kUsPerRoute) * std::max(0.25, shape_scale);
    const double rec_us = double(stride_) / kLinkBytesPerUs, y_us = double(H) * 2 / kLinkBytesPerUs;
    const bool partial_model = has_gpu1 && T >= 256 && T <= W.tokens_cap;
    const double gpu1_return_us = double(T) * H * 4 / kLinkBytesPerUs;
    bool gpu1_return_charged = false;
    double link[2] = {0, 0}, comp[2] = {0, 0};
    for (int g = 0; g < 2; ++g)
      for (const Item& it : res[g]) comp[g] += us_per_route * count(it.e);
    if (has_gpu1) {
      link[1] += double(T) * H * 2 / kLinkBytesPerUs;
      if (partial_model) {
        if (!res[1].empty()) {
          link[0] += gpu1_return_us;
          gpu1_return_charged = true;
        }
      } else {
        for (const Item& it : res[1]) link[0] += y_us * count(it.e);
      }
    }
    std::sort(ram.begin(), ram.end(), [&](const Item& a, const Item& b) { return count(a.e) > count(b.e); });
    std::vector<Item> streamed[2];
    for (const Item& it : ram) {
      const double c = us_per_route * count(it.e);
      int best = 0;
      if (has_gpu1) {
        const double ret0 = partial_model ? (gpu1_return_charged ? 0.0 : gpu1_return_us) : y_us * count(it.e);
        const double t0 = std::max(link[0] + rec_us, comp[0] + c);
        const double t1 = std::max(link[1] + rec_us, comp[1] + c);
        const double t0_if1 = std::max(link[0] + ret0, comp[0]);  // GPU0 also imports GPU1's y
        best = std::max(t1, t0_if1) < std::max(t0, std::max(link[1], comp[1])) ? 1 : 0;
      }
      if (best == 0) {
        link[0] += rec_us, comp[0] += c;
      } else {
        const double ret0 = partial_model ? (gpu1_return_charged ? 0.0 : gpu1_return_us) : y_us * count(it.e);
        link[1] += rec_us, comp[1] += c, link[0] += ret0;
        gpu1_return_charged = true;
      }
      streamed[best].push_back(it);
    }

    // Route numbering (GPU0's routes first) and batches.
    struct Batch {
      int item0, items, tile0, tiles, route0, routes;
      bool streamed;
      int half;
    };
    std::vector<Batch> batches[2];
    int next_route = 0;
    int gpu_routes[2] = {0, 0};
    for (int g = 0; g < 2; ++g) {
      const int tile_cols = native(g) ? BLZ_WIDE_FP4_TILE_COLS : BLZ_WIDE_TILE_COLS;
      int n_items = 0, n_tiles = 0, half = 0;
      for (int pass = 0; pass < 2; ++pass) {
        const std::vector<Item>& list = pass == 0 ? res[g] : streamed[g];
        const bool is_streamed = pass == 1;
        Batch* b = nullptr;
        for (const Item& it : list) {
          const int c = count(it.e);
          if (!b || b->routes + c > kBatchRoutes || (is_streamed && b->items == slots)) {
            batches[g].push_back({n_items, 0, n_tiles, 0, next_route, 0, is_streamed, is_streamed ? half : 0});
            if (is_streamed) half ^= 1;
            b = &batches[g].back();
          }
          const uint8_t* rec = is_streamed
                                   ? W.gpu[g].staging + (size_t(b->half) * slots + size_t(b->items)) * stride_
                                   : it.src;
          W.items_host[buf][g][n_items] = {rec, it.e, next_route, c, 0};
          for (int col = 0; col < c; col += tile_cols) {
            W.tiles_host[buf][g][n_tiles++] = make_int2(b->items, col);
            ++b->tiles;
          }
          for (int j = start[it.e]; j < start[it.e + 1]; ++j) {
            const int r = by_expert[j];
            W.route_of_host[buf][r] = next_route;
            W.route_token_host[buf][next_route] = r / K;
            ++next_route;
          }
          ++b->items, ++n_items;
          b->routes += c;
          gpu_routes[g] += c;
        }
      }
    }
    const int gpu0_routes = gpu_routes[0], gpu1_routes = gpu_routes[1];
    // Partial reduction on GPU1 exports compact BF16 [T][H] (half the PCIe bytes of FP32 and beats raw routes
    // whenever GPU1 handles >1 route/token on average).
    const bool use_gpu1_partial = has_gpu1 && !batches[1].empty() && gpu1_routes > T && T <= W.tokens_cap &&
                                  size_t(T) <= size_t(W.routes_cap - gpu0_routes);

    // Tables.
    for (int g = 0; g < 2; ++g) {
      Wide::Gpu& d = W.gpu[g];
      if (d.device < 0) continue;
      check(cudaSetDevice(d.device), "set device");
      cudaStream_t cs = g == 0 ? stream : d.compute;
      const int n_items = batches[g].empty() ? 0 : batches[g].back().item0 + batches[g].back().items;
      const int n_tiles = batches[g].empty() ? 0 : batches[g].back().tile0 + batches[g].back().tiles;
      check(cudaMemcpyAsync(d.items, W.items_host[buf][g], size_t(n_items) * sizeof(blz_wide_item),
                            cudaMemcpyHostToDevice, cs),
            "items");
      check(cudaMemcpyAsync(d.tiles, W.tiles_host[buf][g], size_t(n_tiles) * sizeof(int2), cudaMemcpyHostToDevice, cs),
            "tiles");
      check(cudaMemcpyAsync(d.route_token, W.route_token_host[buf], size_t(R) * 4, cudaMemcpyHostToDevice, cs),
            "routes");
      if (g == 0) {
        check(cudaMemcpyAsync(d.route_of, W.route_of_host[buf], size_t(R) * 4, cudaMemcpyHostToDevice, cs), "route_of");
        check(cudaEventRecord(d.host_consumed[buf], cs), "host consumed0");
      } else {
        if (!batches[1].empty()) {
          check(cudaStreamWaitEvent(cs, d.y_exported[1], 0), "wait prev y1 export");
          check(cudaStreamWaitEvent(cs, W.x_ready, 0), "wait x");
          check(cudaMemcpyAsync(d.x, W.x_host, size_t(T) * H * 2, cudaMemcpyHostToDevice, cs), "x to gpu1");
          check(cudaEventRecord(d.x_consumed, cs), "x consumed");
          if (use_gpu1_partial) {
            check(cudaMemcpyAsync(d.route_of, W.route_of_host[buf], size_t(R) * 4, cudaMemcpyHostToDevice, cs),
                  "route_of1");
            check(cudaMemcpyAsync(d.wts, W.wts_host[buf], size_t(R) * 4, cudaMemcpyHostToDevice, cs), "wts1");
          }
          check(cudaEventRecord(d.host_consumed[buf], cs), "host consumed1");
          encode(1, d.x, cs);
        } else {
          check(cudaEventRecord(d.x_consumed, cs), "x consumed1");
          check(cudaEventRecord(d.host_consumed[buf], cs), "host consumed1");
        }
      }
    }

    // SSD-tier records in the order the loop below streams them, read ahead into the ring of pinned slots. A slot is
    // refilled only once the copy that read it out has completed (the reader waits for that copy's event).
    std::vector<std::pair<int, int>> ssd;  // (GPU, expert) per SSD-tier record
    {
      size_t nx[2] = {0, 0};
      while (nx[0] < batches[0].size() || nx[1] < batches[1].size())
        for (int g = 0; g < 2; ++g) {
          if (nx[g] >= batches[g].size()) continue;
          const Batch& b = batches[g][nx[g]++];
          if (!b.streamed) continue;
          for (int j = 0; j < b.items; ++j) {
            const int e = W.items_host[buf][g][b.item0 + j].expert;
            if (!host_records_[size_t(layer) * E + e]) ssd.emplace_back(g, e);
          }
        }
    }
    const size_t ring = W.ahead.size();
    std::vector<std::future<void>> reads(ssd.size());
    auto start_read = [&](size_t n) {
      const size_t slot = n % ring;
      // The previous user of the slot (record n - ring) and the GPU its copy was queued on.
      const cudaEvent_t copied = n >= ring ? W.ahead_copied[ssd[n - ring].first][slot] : nullptr;
      const int prev_dev = n >= ring ? W.gpu[ssd[n - ring].first].device : -1;
      reads[n] = std::async(std::launch::async, [this, &W, layer, slot, copied, prev_dev, e = ssd[n].second] {
        if (copied) {
          check(cudaSetDevice(prev_dev), "set device");
          check(cudaEventSynchronize(copied), "read-ahead slot");
        }
        store_->read(layer, e, W.ahead[slot], cfg_.ssd_direct);
      });
    };
    for (size_t n = 0; n < std::min(ring, ssd.size()); ++n) start_read(n);
    size_t ssd_next = 0;

    // Batches: both GPUs' work is issued interleaved so their copy engines and SMs run concurrently.
    const float* mult[2] = {mult0_ + size_t(layer) * E * 3, has_gpu1 ? mult1_ + size_t(layer) * E * 3 : nullptr};
    size_t next[2] = {0, 0};
    int y_half = 0;
    int gpu1_bi = 0;
    const int gpu1_nb = int(batches[1].size());
    bool any_import = false;
    bool aux0_waited_kernels = false;
    while (next[0] < batches[0].size() || next[1] < batches[1].size()) {
      for (int g = 0; g < 2; ++g) {
        if (next[g] >= batches[g].size()) continue;
        const Batch& b = batches[g][next[g]++];
        Wide::Gpu& d = W.gpu[g];
        check(cudaSetDevice(d.device), "set device");
        cudaStream_t cs = g == 0 ? stream : d.compute;
        if (b.streamed) {
          check(cudaStreamWaitEvent(d.copy, d.freed[b.half], 0), "wait staging");
          for (int j = 0; j < b.items; ++j) {
            const blz_wide_item& it = W.items_host[buf][g][b.item0 + j];
            const size_t i = size_t(layer) * E + it.expert;
            const uint8_t* src = host_records_[i];
            if (src) {
              check(cudaMemcpyAsync(const_cast<uint8_t*>(it.record), src, stride_, cudaMemcpyHostToDevice, d.copy),
                    "stream record");
              continue;
            }
            const size_t n = ssd_next++, slot = n % ring;  // SSD tier: the read-ahead slot of this record
            reads[n].get();
            check(cudaSetDevice(d.device), "set device");
            check(cudaMemcpyAsync(const_cast<uint8_t*>(it.record), W.ahead[slot], stride_, cudaMemcpyHostToDevice,
                                  d.copy),
                  "stream ssd record");
            check(cudaEventRecord(W.ahead_copied[g][slot], d.copy), "ssd record copied");
            if (n + ring < ssd.size()) start_read(n + ring);
          }
          check(cudaEventRecord(d.staged[b.half], d.copy), "staged");
          check(cudaStreamWaitEvent(cs, d.staged[b.half], 0), "wait staged");
        }
        blz_wide_batch bt{};
        bt.items = d.items + b.item0;
        bt.tiles = d.tiles + b.tile0;
        bt.n_tiles = b.tiles;
        bt.n_routes = b.routes;
        bt.route0 = b.route0;
        bt.route_token = d.route_token;
        bt.x_planes = d.x_planes, bt.x_emax = d.x_emax, bt.mult = mult[g];
        bt.hidden = H, bt.inter = I;
        bt.h = d.h, bt.h_planes = d.h_planes, bt.h_emax = d.h_emax;
        bt.native_fp4 = native(g) ? BLZ_WIDE_FP4_TILE_COLS : 0;
        bt.tokens = T;
        bt.a8 = cfg_.wide_a8 && !bt.native_fp4;
        bt.gate_cap = cfg_.gate_cap;
        bt.up_cap = cfg_.up_cap;
        if (g == 0) {
          bt.y = d.y + size_t(b.route0) * H;
        } else if (use_gpu1_partial) {
          bt.y = d.y;
          if (gpu1_bi == 0) check(cudaStreamWaitEvent(cs, d.y_exported[0], 0), "wait y0");
        } else {
          bt.y = d.y + size_t(y_half) * kBatchRoutes * H;
          check(cudaStreamWaitEvent(cs, d.y_exported[y_half], 0), "wait y half");
        }
        project_experts(geo.relu2_cap, bt, cs);
        if (b.streamed) check(cudaEventRecord(d.freed[b.half], cs), "freed");
        if (g == 1) {
          Wide::Gpu& d0 = W.gpu[0];
          if (use_gpu1_partial) {
            float* y1_acc = reinterpret_cast<float*>(d.y + size_t(kBatchRoutes) * H);
            if (gpu1_bi == 0) check(cudaStreamWaitEvent(cs, d.y_exported[1], 0), "wait y1");
            const bool is_last = (gpu1_bi + 1 == gpu1_nb);
            if (!is_last) {
              check(blz_wide_combine_accum_f32(d.route_of, d.wts, bt.y, b.route0, b.route0 + b.routes, T, K, H, y1_acc,
                                               gpu1_bi == 0, cs),
                    "combine accum");
            } else {
              // Final batch accumulates in FP32 and writes compact BF16 [T][H] directly into d.x (free after encode).
              check(blz_wide_combine_accum_bf16_final(d.route_of, d.wts, bt.y, b.route0, b.route0 + b.routes, T, K, H,
                                                      y1_acc, gpu1_bi == 0, d.x, cs),
                    "combine accum bf16");
              uint16_t* yh1 = W.y_host + size_t(kBatchRoutes) * H;
              uint16_t* y1_on_gpu0 = d0.y + size_t(gpu0_routes) * H;
              const int t0 = T / 2, t1 = T - t0;
              const size_t b0 = size_t(t0) * H * 2, b1 = size_t(t1) * H * 2;
              check(cudaEventRecord(d.y_ready[1], cs), "y1 ready");
              check(cudaStreamWaitEvent(d.aux, d.y_ready[1], 0), "wait y1 ready");
              check(cudaStreamWaitEvent(d.aux, d0.y_imported[1], 0), "wait host half1");
              if (b0 > 0) {
                check(cudaMemcpyAsync(yh1, d.x, b0, cudaMemcpyDeviceToHost, d.aux), "y1 h0 to host");
                check(cudaEventRecord(d.y_exported[0], d.aux), "y1 h0 exported");
              }
              if (b1 > 0) {
                check(cudaMemcpyAsync(yh1 + size_t(t0) * H, d.x + size_t(t0) * H, b1, cudaMemcpyDeviceToHost, d.aux),
                      "y1 h1 to host");
              }
              check(cudaEventRecord(d.y_exported[1], d.aux), "y1 exported");
              check(cudaSetDevice(cfg_.gpu0), "set gpu0");
              if (!aux0_waited_kernels) {
                check(cudaStreamWaitEvent(d0.aux, d0.kernels_done, 0), "wait prev gpu0 y");
                aux0_waited_kernels = true;
              }
              if (b0 > 0) {
                check(cudaStreamWaitEvent(d0.aux, d.y_exported[0], 0), "wait export h0");
                check(cudaMemcpyAsync(y1_on_gpu0, yh1, b0, cudaMemcpyHostToDevice, d0.aux), "y1 h0 to gpu0");
              }
              if (b1 > 0) {
                check(cudaStreamWaitEvent(d0.aux, d.y_exported[1], 0), "wait export h1");
                check(cudaMemcpyAsync(y1_on_gpu0 + size_t(t0) * H, yh1 + size_t(t0) * H, b1, cudaMemcpyHostToDevice,
                                      d0.aux),
                      "y1 h1 to gpu0");
              }
              check(cudaEventRecord(d0.y_imported[1], d0.aux), "y1 imported");
              any_import = true;
            }
            ++gpu1_bi;
          } else {
            // y half -> host -> GPU0's y at the batch's routes.
            uint16_t* yh = W.y_host + size_t(y_half) * kBatchRoutes * H;
            const size_t bytes = size_t(b.routes) * H * 2;
            check(cudaEventRecord(d.y_ready[y_half], cs), "y ready");
            check(cudaStreamWaitEvent(d.aux, d.y_ready[y_half], 0), "wait y");
            check(cudaStreamWaitEvent(d.aux, d0.y_imported[y_half], 0), "wait host half");
            check(cudaMemcpyAsync(yh, bt.y, bytes, cudaMemcpyDeviceToHost, d.aux), "y to host");
            check(cudaEventRecord(d.y_exported[y_half], d.aux), "y exported");
            check(cudaSetDevice(cfg_.gpu0), "set gpu0");
            if (!aux0_waited_kernels) {
              check(cudaStreamWaitEvent(d0.aux, d0.kernels_done, 0), "wait prev gpu0 y");
              aux0_waited_kernels = true;
            }
            check(cudaStreamWaitEvent(d0.aux, d.y_exported[y_half], 0), "wait export");
            check(cudaMemcpyAsync(d0.y + size_t(b.route0) * H, yh, bytes, cudaMemcpyHostToDevice, d0.aux), "y to gpu0");
            check(cudaEventRecord(d0.y_imported[y_half], d0.aux), "y imported");
            y_half ^= 1;
            any_import = true;
          }
        }
      }
    }
    check(cudaSetDevice(cfg_.gpu0), "set gpu0");
    if (any_import) {
      check(cudaEventRecord(W.imports_done, W.gpu[0].aux), "imports");
      check(cudaStreamWaitEvent(stream, W.imports_done, 0), "wait imports");
    }
    if (use_gpu1_partial) {
      const uint16_t* y1_on_gpu0 = W.gpu[0].y + size_t(gpu0_routes) * H;
      check(blz_wide_combine_add_bf16(W.gpu[0].route_of, wts, W.gpu[0].y, y1_on_gpu0, gpu0_routes, T, K, H, out,
                                      stream),
            "combine add bf16");
    } else {
      check(blz_wide_combine(W.gpu[0].route_of, wts, W.gpu[0].y, T, K, H, out, stream), "combine");
    }
    if (has_gpu1) {
      check(cudaSetDevice(cfg_.gpu1), "set gpu1");
      check(cudaEventRecord(W.gpu[1].kernels_done, W.gpu[1].compute), "wide gpu1 done");
      check(cudaSetDevice(cfg_.gpu0), "set gpu0");
    }
    check(cudaEventRecord(W.gpu[0].kernels_done, stream), "wide pass done");
    W.host_buf ^= 1;
    if (!ssd.empty()) check(cudaStreamSynchronize(stream), "wide pass");
    return cudaSuccess;
  } catch (const std::exception& e) {
    log("blaze: %s", e.what());
    cudaSetDevice(cfg_.gpu0);
    if (async) cudaStreamSynchronize(stream);
    return cudaErrorUnknown;
  }
}

}  // namespace blaze
