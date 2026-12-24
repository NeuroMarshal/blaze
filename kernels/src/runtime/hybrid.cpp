#include "blaze/hybrid.h"
#include "blaze/log.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <thread>
#ifdef __linux__
#include <sys/mman.h>
#endif

namespace blaze {

namespace {

void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string("blaze hybrid: ") + what + ": " + cudaGetErrorString(e));
}

// Pinned memory cannot be swapped out: an arena larger than what the system can spare starves every other process
// (the machine stops answering) instead of failing. Keep this much available after the arena.

size_t mem_available() {
  FILE* f = std::fopen("/proc/meminfo", "r");
  if (!f) return SIZE_MAX;
  char line[256];
  size_t kib = SIZE_MAX;
  while (std::fgets(line, sizeof(line), f))
    if (std::sscanf(line, "MemAvailable: %zu kB", &kib) == 1) break;
  std::fclose(f);
  return kib == SIZE_MAX ? SIZE_MAX : kib * 1024;
}

}  // namespace

HybridMoe::HybridMoe(const HybridConfig& cfg) : cfg_(cfg) {
  store_ = std::make_unique<ExpertStore>(cfg_.model_dir, "", 192 << 10, cfg_.mtp_dir);
  const int L = store_->num_layers(), E = store_->num_experts();
  const expert::Geometry geo = store_->geometry();
  const size_t n = size_t(L) * E;
  stride_ = store_->record_stride();
  // a pipeline stage's layers: the others are never placed nor routed here
  if (cfg_.layer_end < 0 || cfg_.layer_end > L) cfg_.layer_end = L;
  cfg_.layer_begin = std::clamp(cfg_.layer_begin, 0, cfg_.layer_end);
  const size_t held = size_t(cfg_.layer_end - cfg_.layer_begin) * E;
  // the last routed layer here always waits for its CPU experts (its output goes on: the next stage, the head)
  if (cfg_.defer_last == -2) cfg_.defer_last = std::min(store_->main_layers(), cfg_.layer_end) - 1;
  capacity_[0] = int(cfg_.gpu0_bytes / stride_);
  capacity_[1] = cfg_.gpu1 >= 0 ? int(cfg_.gpu1_bytes / stride_) : 0;
  int spare[3] = {0, 0, 0};
  if (cfg_.swap.enabled)
    for (int t = 0; t < 2; ++t) spare[t] = std::min(cfg_.swap.spare_slots, capacity_[t] / 2);
  if (cfg_.ram_bytes == HybridConfig::kRamAuto) {
    // RAM takes every expert the GPUs do not hold: nothing is left on SSD.
    const size_t on_gpu = std::min(held, size_t(capacity_[0] - spare[0]) + size_t(capacity_[1] - spare[1]));
    spare[2] = cfg_.swap.enabled ? cfg_.swap.spare_slots : 0;
    capacity_[2] = int(held - on_gpu) + spare[2];
  } else {
    capacity_[2] = int(cfg_.ram_bytes / stride_);
    if (cfg_.swap.enabled) spare[2] = std::min(cfg_.swap.spare_slots, capacity_[2] / 2);
  }
  std::vector<double> heat = cfg_.heat, heat_long = cfg_.heat_long;
  if (heat.empty() && !cfg_.swap.heat_path.empty()) {
    HeatProfile profile = load_heat(cfg_.swap.heat_path, L, E);
    heat = std::move(profile.recent), heat_long = std::move(profile.longterm);
  }
  if (store_->main_layers() < L) {
    const size_t main_n = size_t(store_->main_layers()) * E;
    const size_t gpu0_eff = size_t(std::max(0, capacity_[0] - spare[0]));
    const size_t gpu1_eff = size_t(std::max(0, capacity_[1] - spare[1]));
    if (heat.size() == n) {
      double sum = 0.0, main_max = 0.0, mtp_max = 0.0;
      size_t pos_cnt = 0;
      for (size_t i = 0; i < main_n; ++i)
        if (heat[i] > 0.0) {
          sum += heat[i];
          main_max = std::max(main_max, heat[i]);
          ++pos_cnt;
        }
      for (size_t i = main_n; i < n; ++i) mtp_max = std::max(mtp_max, heat[i]);
      if (pos_cnt > 0 && mtp_max == 0.0) {
        const double seed = (sum / double(pos_cnt)) * 1.5;
        std::fill(heat.begin() + main_n, heat.end(), seed);
        if (heat_long.size() == n) std::fill(heat_long.begin() + main_n, heat_long.end(), seed);
      }
      // When all routed experts fit across GPU0+GPU1 and GPU0 has room, pin the sequential MTP draft layer
      // on GPU0 to avoid PCIe mailbox round-trips on every speculative draft token.
      if (cfg_.gpu1 >= 0 && gpu0_eff >= size_t(n - main_n) + size_t(E) && gpu0_eff + gpu1_eff >= held) {
        const double pin = std::max(main_max, mtp_max) * 2.0 + 1.0;
        for (size_t i = main_n; i < n; ++i) heat[i] = pin + heat[i];
      }
    } else if (heat.empty() && cfg_.gpu1 >= 0 && gpu0_eff >= size_t(n - main_n) + size_t(E) &&
               gpu0_eff + gpu1_eff >= held) {
      heat.assign(n, 1.0);
      std::fill(heat.begin() + main_n, heat.end(), 1e6);
    }
  }
  if (heat_long.size() != n) heat_long = heat;
  placement_ = place_experts(L, E, heat, capacity_[0] - spare[0], capacity_[1] - spare[1], capacity_[2] - spare[2],
                             heat_long, cfg_.layer_begin, cfg_.layer_end);
  layer_resident_.assign(L, 0);
  if (!cfg_.swap.enabled || (placement_.used[2] == 0 && placement_.used[3] == 0)) {
    for (int l = cfg_.layer_begin; l < cfg_.layer_end; ++l) {
      uint8_t all_gpu0 = 1;
      for (int e = 0; e < E; ++e) {
        if (placement_.tier[size_t(l) * E + e] != Tier::kGpu0) {
          all_gpu0 = 0;
          break;
        }
      }
      layer_resident_[l] = all_gpu0;
    }
  }
  log("blaze: routed experts: %d layers x %d = %zu experts of %.2f MiB (%s): GPU0 %d, GPU1 %d, RAM %d%s; placement %s",
      L, E, held, stride_ / double(1 << 20), store_->prefix().c_str(), placement_.used[0], placement_.used[1],
      placement_.used[2], placement_.used[3] ? (", SSD " + std::to_string(placement_.used[3])).c_str() : "",
      heat.empty() ? "by layer order (no routing profile yet)" : "from the routing profile (hottest experts on the GPUs)");
  for (int t = 0; t < 3; ++t)
    for (int s = placement_.used[t]; s < capacity_[t]; ++s) free_[t].push_back(s);
  for (int t = 0; t < 4; ++t) stat_resident_[t] = placement_.used[t];
  score_ = heat.size() == n ? heat : std::vector<double>(n, 0.0);
  score_long_ = heat_long.size() == n ? heat_long : std::vector<double>(n, 0.0);

  // Multipliers and planning tables.
  mult_host_.resize(n * 3);
  std::vector<int32_t> slot0(n, -1), slot1(n, -1);
  host_records_.assign(n, nullptr);
  for (size_t i = 0; i < n; ++i) {
    std::memcpy(&mult_host_[i * 3], store_->mult(int(i / E), int(i % E)), 3 * sizeof(float));
    if (placement_.tier[i] == Tier::kGpu0) slot0[i] = placement_.slot[i];
    if (placement_.tier[i] == Tier::kSsd) slot0[i] = kSlotSsd;
    if (placement_.tier[i] == Tier::kGpu1) slot1[i] = placement_.slot[i];
  }

  // Host side first: pinned RAM arena and the mapped mailbox (portable: both GPUs DMA from them).
  const size_t arena = size_t(capacity_[2]) * stride_, avail = mem_available();
  const size_t host_reserve = size_t(cfg_.host_reserve_gib * double(1 << 30));
  if (arena > 0 && (avail < host_reserve || arena > avail - host_reserve))
    throw std::runtime_error("blaze hybrid: RAM tier of " + std::to_string(arena >> 20) + " MiB does not fit: " +
                             std::to_string(avail >> 20) + " MiB available, " + std::to_string(host_reserve >> 20) +
                             " MiB must stay free (lower the RAM budget)");
  if (capacity_[2] > 0) {
    char label[96];
    std::snprintf(label, sizeof(label), "pinning %.1f GiB of host RAM for %d RAM-tier expert slots",
                  arena / double(1 << 30), capacity_[2]);
    Stage stage(label);
    bool pinned = false;
#ifdef __linux__
    void* mem = mmap(nullptr, arena, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem != MAP_FAILED) {
      // First-touch of a multi-GiB pinned arena can otherwise stall every loader on THP compaction.
      madvise(mem, arena, MADV_NOHUGEPAGE);
      const int pt = std::max(1, std::min(16, cfg_.load_threads));
      const size_t slice = ((arena + size_t(pt) - 1) / size_t(pt) + 4095) & ~size_t(4095);
      std::vector<std::thread> touchers;
      for (int t = 0; t < pt; ++t) {
        const size_t b0 = size_t(t) * slice;
        if (b0 >= arena) break;
        const size_t b1 = std::min(arena, b0 + slice);
        touchers.emplace_back([mem, b0, b1] {
          volatile uint8_t* p = static_cast<volatile uint8_t*>(mem);
          for (size_t off = b0; off < b1; off += 4096) p[off] = 0;
        });
      }
      for (auto& th : touchers) th.join();
      if (cudaHostRegister(mem, arena, cudaHostRegisterPortable) == cudaSuccess) {
        ram_ = static_cast<uint8_t*>(mem);
        ram_arena_bytes_ = arena;
        ram_mmap_ = true;
        pinned = true;
      } else {
        cudaGetLastError();
        munmap(mem, arena);
      }
    }
#endif
    if (!pinned) check(cudaHostAlloc(reinterpret_cast<void**>(&ram_), arena, cudaHostAllocPortable), "RAM arena");
    stage.end("%.2f GiB/s", arena / double(1 << 30) / std::max(1e-9, stage.seconds()));
  }
  for (size_t i = 0; i < n; ++i)
    if (placement_.tier[i] == Tier::kRam) host_records_[i] = ram_slot(placement_.slot[i]);
  if (!resident_only()) {
    const blz_mail_layout ml = blz_mail_layout_for(geo.hidden);
    check(cudaHostAlloc(reinterpret_cast<void**>(&mail_), ml.total, cudaHostAllocMapped | cudaHostAllocPortable),
          "mailbox");
    std::memset(mail_, 0, ml.total);
  }
  check(cudaHostAlloc(reinterpret_cast<void**>(&heat_host_), n * 4, cudaHostAllocPortable), "heat snapshot");
  check(cudaHostAlloc(reinterpret_cast<void**>(&slot_q_), sizeof(blz_slot_queue),
                      cudaHostAllocMapped | cudaHostAllocPortable),
        "slot update queue");
  std::memset(slot_q_, 0, sizeof(blz_slot_queue));
  slot_q_->cap = BLZ_SLOT_QUEUE_CAP;
  heat_last_.assign(n, 0);
  loading_.assign(n, 0);

  // GPU0
  check(cudaSetDevice(cfg_.gpu0), "set gpu0");
  check(cudaMalloc(&pool0_, std::max<size_t>(1, size_t(capacity_[0]) * stride_)), "GPU0 pool");
  check(cudaMalloc(&slot0_dev_, n * 4), "slot table");
  check(cudaMemcpy(slot0_dev_, slot0.data(), n * 4, cudaMemcpyHostToDevice), "slot table");
  check(cudaMalloc(&slot1_dev_, n * 4), "slot1 table");
  check(cudaMemcpy(slot1_dev_, slot1.data(), n * 4, cudaMemcpyHostToDevice), "slot1 table");
  check(cudaMalloc(&mult0_, n * 3 * 4), "mult");
  check(cudaMemcpy(mult0_, mult_host_.data(), n * 3 * 4, cudaMemcpyHostToDevice), "mult");
  check(cudaMalloc(&heat_dev_, n * 4), "heat");
  check(cudaMemset(heat_dev_, 0, n * 4), "heat");
  check(cudaMalloc(&ws_mem_, blz_moe_workspace_bytes(geo.hidden, geo.inter)), "workspace");
  blz_moe_workspace_carve(ws_mem_, geo.hidden, geo.inter, &ws_);
  check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&slot_q_dev_), slot_q_, 0), "slot queue device pointer");
  if (mail_) {
    check(cudaMemset(ws_.defer, 0, sizeof(blz_moe_defer)), "defer state");
    check(cudaMalloc(&counters_, 8), "counters");
    check(cudaMemset(counters_, 0, 8), "counters");
    check(cudaHostGetDevicePointer(reinterpret_cast<void**>(&ws_.mail), mail_, 0), "mailbox device pointer");
    ws_.seq = counters_, ws_.blocks_done = counters_ + 1;
  } else {
    ws_.defer = nullptr;
  }
  check(cudaStreamCreateWithFlags(&swap_stream_[0], cudaStreamNonBlocking), "swap stream");
  check(cudaStreamCreateWithFlags(&d2h_stream_[0], cudaStreamNonBlocking), "swap stream");

  // GPU1
  if (cfg_.gpu1 >= 0) {
    check(cudaSetDevice(cfg_.gpu1), "set gpu1");
    check(cudaMalloc(&pool1_, std::max<size_t>(1, size_t(capacity_[1]) * stride_)), "GPU1 pool");
    check(cudaMalloc(&mult1_, n * 3 * 4), "mult1");
    check(cudaMemcpy(mult1_, mult_host_.data(), n * 3 * 4, cudaMemcpyHostToDevice), "mult1");
    check(cudaStreamCreateWithFlags(&swap_stream_[1], cudaStreamNonBlocking), "swap stream");
    check(cudaStreamCreateWithFlags(&d2h_stream_[1], cudaStreamNonBlocking), "swap stream");
  }

  load_tiers();

  if (cfg_.cpu_threads <= 0) {
    if (placement_.used[2] == 0 && placement_.used[3] == 0) {
      cfg_.cpu_threads = 1;
    } else {
      const cpu::AutoThreads tuned = cpu::select_worker_threads(geo, cfg_.cpu_fast_cols == 1, cfg_.cpu_cores);
      cfg_.cpu_threads = tuned.threads;
      cfg_.cpu_cores = tuned.cores;
      log("blaze: CPU experts auto: %d of %d physical cores (%d local-RAM across %d/%d NUMA node%s, %.1f GB/s in %.0f ms)",
          tuned.threads, tuned.physical_cores, tuned.local_ram_cores, tuned.ram_numa_nodes, tuned.numa_nodes,
          tuned.numa_nodes == 1 ? "" : "s", tuned.gbs, tuned.probe_ms);
    }
  }

  cpu::EngineConfig ec;
  ec.geo = geo, ec.num_layers = L, ec.num_experts = E, ec.threads = cfg_.cpu_threads, ec.cores = cfg_.cpu_cores;
  ec.store = store_.get();
  ec.fast_min_cols = cfg_.cpu_fast_cols;
  ec.gu_chunk_groups = cfg_.cpu_gu_chunk;
  ec.down_chunk_groups = cfg_.cpu_down_chunk;
  ec.ssd_io_threads = cfg_.ssd_io_threads;
  ec.tune_threads = cfg_.cpu_tune;
  ec.ssd_direct = cfg_.ssd_direct;
  ec.gate_cap = cfg_.gate_cap;
  ec.up_cap = cfg_.up_cap;
  if (mail_) cpu_ = std::make_unique<cpu::Engine>(ec, mail_, host_records_.data(), mult_host_.data());
  if (cfg_.gpu1 >= 0) {
    blz_moe_layer helper{geo.hidden, geo.inter, E, cfg_.topk, nullptr, nullptr, pool1_, int64_t(stride_), mult1_,
                         nullptr};
    helper.gate_cap = cfg_.gate_cap;
    helper.up_cap = cfg_.up_cap;
    gpu1_ = std::make_unique<Gpu1Service>(cfg_.gpu1, helper, mail_, geo.relu2_cap);
  }
  check(cudaSetDevice(cfg_.gpu0), "set gpu0");
  init_wide();
  if (cfg_.swap.enabled) {
    for (int t = 0; t < std::max(1, cfg_.swap.ssd_threads); ++t) ssd_pool_.emplace_back([this] { ssd_worker(); });
    swap_thread_ = std::thread([this] { swap_loop(); });
  }
}

HybridMoe::~HybridMoe() {
  if (swap_thread_.joinable()) {
    swap_stop_.store(true, std::memory_order_release);
    swap_thread_.join();
    save_profile();
  }
  free_wide();
  {
    std::lock_guard<std::mutex> lock(ssd_mu_);
    ssd_stop_ = true;
  }
  ssd_cv_.notify_all();
  for (auto& t : ssd_pool_) t.join();
  gpu1_.reset();
  cpu_.reset();
  cudaSetDevice(cfg_.gpu0);
  cudaFree(pool0_), cudaFree(extra_pool_), cudaFree(slot0_dev_), cudaFree(slot1_dev_), cudaFree(mult0_), cudaFree(heat_dev_);
  cudaFree(ws_mem_), cudaFree(counters_);
  for (cudaStream_t st : {swap_stream_[0], d2h_stream_[0]})
    if (st) cudaStreamDestroy(st);
  if (cfg_.gpu1 >= 0) {
    cudaSetDevice(cfg_.gpu1);
    cudaFree(pool1_), cudaFree(mult1_);
    for (cudaStream_t st : {swap_stream_[1], d2h_stream_[1]})
      if (st) cudaStreamDestroy(st);
  }
  if (ram_) {
    if (ram_mmap_) {
#ifdef __linux__
      cudaHostUnregister(ram_);
      munmap(ram_, ram_arena_bytes_);
#endif
    } else {
      cudaFreeHost(ram_);
    }
  }
  if (mail_) cudaFreeHost(mail_);
  if (heat_host_) cudaFreeHost(heat_host_);
  if (slot_q_) cudaFreeHost(slot_q_);
}

HybridStats HybridMoe::stats() const {
  HybridStats st;
  for (int t = 0; t < 4; ++t) {
    st.routes[t] = stat_routes_[t].load(std::memory_order_relaxed);
    st.resident[t] = stat_resident_[t].load(std::memory_order_relaxed);
  }
  st.moves_gpu = stat_moves_gpu_.load(std::memory_order_relaxed);
  st.moves_ram = stat_moves_ram_.load(std::memory_order_relaxed);
  return st;
}

void HybridMoe::load_tiers() {
  // Experts are streamed sequentially from checkpoint shards in large O_DIRECT windows, packed in parallel onto
  // CPU cores directly into the RAM arena or temporary buffers uploaded asynchronously to GPU0 / GPU1.
  const int L = store_->num_layers(), E = store_->num_experts();
  const size_t n = size_t(L) * E;
  size_t total = 0;
  for (size_t i = 0; i < n; ++i) total += placement_.tier[i] == Tier::kSsd ? 0 : stride_;
  const int threads = std::max(1, cfg_.load_threads);
  char label[96];
  std::snprintf(label, sizeof(label), "reading %.1f GiB of experts from the checkpoint (%d threads, O_DIRECT)",
                total / double(1 << 30), threads);
  Stage stage(label, double(total), "B");

  struct GpuUploader {
    int dev = -1;
    cudaStream_t stream = nullptr;
    uint8_t* pinned[2] = {nullptr, nullptr};
    cudaEvent_t done[2] = {nullptr, nullptr};
    int next = 0;
    std::mutex mu;
  } gpu_up[2];

  const int gpu_devs[2] = {cfg_.gpu0, cfg_.gpu1};
  std::mutex scratch_mu;
  std::vector<uint8_t*> scratch_free;
  std::vector<uint8_t*> scratch_all;

  auto cleanup_resources = [&] {
    for (int d = 0; d < 2; ++d) {
      if (gpu_up[d].dev < 0) continue;
      cudaSetDevice(gpu_up[d].dev);
      if (gpu_up[d].stream) cudaStreamSynchronize(gpu_up[d].stream);
      for (int h = 0; h < 2; ++h) {
        if (gpu_up[d].done[h]) cudaEventDestroy(gpu_up[d].done[h]);
        if (gpu_up[d].pinned[h]) cudaFreeHost(gpu_up[d].pinned[h]);
      }
      if (gpu_up[d].stream) cudaStreamDestroy(gpu_up[d].stream);
    }
    for (uint8_t* p : scratch_all) std::free(p);
  };

  try {
    for (int d = 0; d < 2; ++d) {
      if (gpu_devs[d] < 0) continue;
      gpu_up[d].dev = gpu_devs[d];
      check(cudaSetDevice(gpu_up[d].dev), "set device");
      check(cudaStreamCreateWithFlags(&gpu_up[d].stream, cudaStreamNonBlocking), "upload stream");
      for (int h = 0; h < 2; ++h) {
        check(cudaHostAlloc(reinterpret_cast<void**>(&gpu_up[d].pinned[h]), stride_, cudaHostAllocPortable), "staging");
        check(cudaEventCreateWithFlags(&gpu_up[d].done[h], cudaEventDisableTiming), "upload event");
      }
    }

    std::atomic<size_t> done_bytes{0};
    std::atomic<bool> stop_progress{false};
    std::thread progress([&] {
      while (!stop_progress.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        stage.progress(double(done_bytes.load(std::memory_order_relaxed)));
      }
    });

    auto want = [&](int l, int e) { return placement_.tier[size_t(l) * E + e] != Tier::kSsd; };
    auto defer_scales = [&](int l, int e) { return placement_.tier[size_t(l) * E + e] != Tier::kRam; };
    auto acquire_dst = [&](int l, int e) -> uint8_t* {
      const size_t i = size_t(l) * E + e;
      if (placement_.tier[i] == Tier::kRam) return ram_slot(placement_.slot[i]);
      std::lock_guard<std::mutex> lk(scratch_mu);
      if (!scratch_free.empty()) {
        uint8_t* p = scratch_free.back();
        scratch_free.pop_back();
        return p;
      }
      uint8_t* p = static_cast<uint8_t*>(std::aligned_alloc(64, stride_));
      if (!p) throw std::bad_alloc();
      scratch_all.push_back(p);
      return p;
    };
    auto on_complete = [&](int l, int e, uint8_t* dst) {
      const size_t i = size_t(l) * E + e;
      const Tier t = placement_.tier[i];
      if (t == Tier::kRam) return;
      const int d = t == Tier::kGpu0 ? 0 : 1;
      GpuUploader& up = gpu_up[d];
      uint8_t* gpu_dst = gpu_slot(t, placement_.slot[i]);
      {
        std::lock_guard<std::mutex> lk(up.mu);
        check(cudaSetDevice(up.dev), "set device");
        const int h = up.next;
        up.next ^= 1;
        check(cudaEventSynchronize(up.done[h]), "upload wait");
        std::memcpy(up.pinned[h], dst, stride_);
        check(cudaMemcpyAsync(gpu_dst, up.pinned[h], stride_, cudaMemcpyHostToDevice, up.stream), "upload");
        check(cudaEventRecord(up.done[h], up.stream), "upload event");
      }
      {
        std::lock_guard<std::mutex> lk(scratch_mu);
        scratch_free.push_back(dst);
      }
    };

    try {
      store_->stream_load(want, acquire_dst, on_complete, threads, done_bytes, 0, n, defer_scales);
      for (int d = 0; d < 2; ++d) {
        if (gpu_up[d].dev < 0) continue;
        check(cudaSetDevice(gpu_up[d].dev), "set device");
        check(cudaStreamSynchronize(gpu_up[d].stream), "upload sync");
      }
    } catch (...) {
      stop_progress.store(true, std::memory_order_release);
      progress.join();
      throw;
    }
    stop_progress.store(true, std::memory_order_release);
    progress.join();
    check(cudaSetDevice(cfg_.gpu0), "set gpu0");
    const double s = stage.seconds();
    stage.end("%.1f GiB at %.2f GB/s", done_bytes / double(1 << 30), done_bytes / std::max(1e-9, s) / 1e9);
  } catch (...) {
    cleanup_resources();
    cudaSetDevice(cfg_.gpu0);
    throw;
  }
  cleanup_resources();
  check(cudaSetDevice(cfg_.gpu0), "set gpu0");
}

namespace {
blz_moe_layer make_moe_layer(const HybridConfig& cfg, const ExpertStore& store, size_t stride,
                             const int32_t* slot0_dev, const int32_t* slot1_dev, const uint8_t* pool0,
                             const float* mult0, uint32_t* heat_dev, bool resident_only, const uint8_t* extra_pool,
                             int base_slots, int layer, const float* w, bool deferral, bool allow_defer) {
  const expert::Geometry geo = store.geometry();
  const int E = store.num_experts();
  return blz_moe_layer{geo.hidden,
                       geo.inter,
                       E,
                       cfg.topk,
                       slot0_dev + size_t(layer) * E,
                       cfg.gpu1 >= 0 ? slot1_dev + size_t(layer) * E : nullptr,
                       pool0,
                       int64_t(stride),
                       mult0 + size_t(layer) * E * 3,
                       resident_only ? nullptr : heat_dev + size_t(layer) * E,
                       deferral && allow_defer && layer < cfg.defer_last,
                       cfg.defer_min_rank,
                       w,
                       cfg.imm_heat,
                       cfg.defer_ssd_rank >= 0 ? cfg.defer_ssd_rank : cfg.defer_min_rank,
                       cfg.gate_cap,
                       cfg.up_cap,
                       resident_only,
                       extra_pool,
                       base_slots};
}
}  // namespace

cudaError_t HybridMoe::forward_begin(int layer, const uint16_t* x, int tokens, const int32_t* ids, const float* w,
                                     cudaStream_t stream, bool allow_defer) {
  const bool res = resident_only() || (layer >= 0 && layer < int(layer_resident_.size()) && layer_resident_[layer]);
  const bool deferral = !res && ws_.defer && cfg_.defer_last >= 0;
  const blz_moe_layer l = make_moe_layer(cfg_, *store_, stride_, slot0_dev_, slot1_dev_, pool0_, mult0_, heat_dev_,
                                         res, extra_pool_, capacity_[0], layer, w, deferral, allow_defer);
  blz_moe_workspace ws_use = ws_;
  if (res) {
    ws_use.mail = nullptr;
    ws_use.defer = nullptr;
  } else if (slot_q_dev_ != nullptr) {
    const cudaError_t qerr = blz_moe_apply_slot_updates(slot_q_dev_, slot0_dev_, slot1_dev_, stream);
    if (qerr != cudaSuccess) return qerr;
  }
  cudaError_t err = deferral ? blz_moe_defer_collect(l.hidden, tokens, &ws_use, stream) : cudaSuccess;
  if (err != cudaSuccess) return err;
  return blz_moe_gpu_route_layer_v2(store_->geometry().relu2_cap, &l, layer, x, tokens, ids, &ws_use, stream);
}

cudaError_t HybridMoe::forward_end(int layer, int tokens, const float* w, uint16_t* out, cudaStream_t stream,
                                   bool allow_defer) {
  const bool res = resident_only() || (layer >= 0 && layer < int(layer_resident_.size()) && layer_resident_[layer]);
  const bool deferral = !res && ws_.defer && cfg_.defer_last >= 0;
  const blz_moe_layer l = make_moe_layer(cfg_, *store_, stride_, slot0_dev_, slot1_dev_, pool0_, mult0_, heat_dev_,
                                         res, extra_pool_, capacity_[0], layer, w, deferral, allow_defer);
  blz_moe_workspace ws_use = ws_;
  if (res) {
    ws_use.mail = nullptr;
    ws_use.defer = nullptr;
  } else {
    const cudaError_t err = deferral ? blz_moe_wait_defer(&ws_use, stream) : blz_moe_wait_cpu(&ws_use, stream);
    if (err != cudaSuccess) return err;
  }
  return blz_moe_combine(&l, tokens, w, &ws_use, nullptr, out, stream);
}

cudaError_t HybridMoe::forward(int layer, const uint16_t* x, int tokens, const int32_t* ids, const float* w,
                               uint16_t* out, cudaStream_t stream, bool allow_defer) {
  const cudaError_t err = forward_begin(layer, x, tokens, ids, w, stream, allow_defer);
  if (err != cudaSuccess) return err;
  return forward_end(layer, tokens, w, out, stream, allow_defer);
}

}  // namespace blaze
