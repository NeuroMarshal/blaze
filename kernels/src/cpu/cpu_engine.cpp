// CPU expert engine (see blaze/cpu_engine.h).
#include "blaze/cpu_engine.h"
#include "blaze/log.h"

#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#ifdef __linux__
#include <dirent.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>

namespace blaze::cpu {

namespace {

constexpr int kMaxCols = BLZ_MOE_MAX_TOKENS;
// Spin while requests keep coming; after this long without one, poll with short sleeps.
constexpr auto kHotWindow = std::chrono::milliseconds(50);
constexpr auto kColdPoll = std::chrono::microseconds(100);

using Clock = std::chrono::steady_clock;

void pin_to_core(int core) {
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(core, &set);
  pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

template <typename T>
T* aligned_array(size_t n) {
  void* p = std::aligned_alloc(64, (n * sizeof(T) + 63) / 64 * 64);
  if (!p) throw std::bad_alloc();
  return static_cast<T*>(p);
}

}  // namespace

struct DownTask {
  int item, chunk;
};

struct Engine::Job {
  explicit Job(const expert::Geometry& geo) : geo(geo) {
    const int I = geo.inter;
    gu_sums = aligned_array<int64_t>(size_t(BLZ_MAIL_ITEMS) * geo.gu_rows());
    h_bits = aligned_array<uint16_t>(size_t(BLZ_MAIL_ITEMS) * I);
    // per column buffer: lo / mid / hi planes and the hi sums, each buffer 64-byte aligned (the stride the loop below
    // walks, rounded up: 2176 bytes, not 2144, for an intermediate size of 640)
    const size_t col_bytes = (3 * size_t(I) + 4 * size_t(I / 16) + 64 + 63) & ~size_t(63);
    h_mem = aligned_array<uint8_t>(size_t(BLZ_MAIL_ITEMS) * col_bytes);
    xq = aligned_array<int8_t>(size_t(kMaxCols) * geo.hidden);
    xq_shift = aligned_array<uint8_t>(size_t(kMaxCols) * (geo.hidden / 16));
    hq = aligned_array<int8_t>(size_t(BLZ_MAIL_ITEMS) * I);
    hq_shift = aligned_array<uint8_t>(size_t(BLZ_MAIL_ITEMS) * (I / 16));
    down_live = aligned_array<LiveBlock>(size_t(BLZ_MAIL_ITEMS) * size_t(geo.d_blocks()));
    uint8_t* p = h_mem;
    for (int i = 0; i < BLZ_MAIL_ITEMS; ++i) {
      ColumnBuffer& b = h_bufs[i];
      b.lo = p, b.mid = p + I, b.hi = reinterpret_cast<int8_t*>(p + 2 * I);
      b.hi_sum = reinterpret_cast<int32_t*>(p + 3 * I);
      p += col_bytes;
    }
    down_imm.resize(size_t(BLZ_MAIL_ITEMS) * size_t(geo.d_groups()));
    down_def.resize(size_t(BLZ_MAIL_ITEMS) * size_t(geo.d_groups()));
  }
  ~Job() {
    std::free(gu_sums);
    std::free(h_bits);
    std::free(h_mem);
    std::free(xq), std::free(xq_shift), std::free(hq), std::free(hq_shift), std::free(down_live);
  }

  expert::Geometry geo;
  uint32_t seq = 0;
  int layer = 0, tokens = 0, n_items = 0;
  int gu_chunk = 0, down_chunk = 0;
  int gu_per_item = 0, down_per_item = 0, total = 0;
  int gu_imm_total = 0, gu_def_total = 0;
  blz_moe_item items[BLZ_MAIL_ITEMS];
  const uint8_t* item_record[BLZ_MAIL_ITEMS];
  int order[BLZ_MAIL_ITEMS];        // processing order: RAM items first, SSD items last
  std::atomic<int> loaded[BLZ_MAIL_ITEMS];  // 1: resident in RAM; 0: SSD tier, chunks arriving (chunk_ready)
  int n_chunks = 0;                 // store chunks per record (0: no SSD tier)
  std::unique_ptr<std::atomic<int>[]> chunk_ready;  // [item][chunk]
  Column x_cols[kMaxCols];
  // Separate 64-byte cache lines eliminate cross-CCX false sharing across 48+ EPYC cores.
  alignas(64) std::atomic<int> next_gu_imm{1 << 30};
  alignas(64) std::atomic<int> next_gu_def{1 << 30};
  std::vector<DownTask> down_imm, down_def;
  alignas(64) std::atomic<int> down_head_imm{0};
  alignas(64) std::atomic<int> down_tail_imm{0};
  alignas(64) std::atomic<uint32_t> down_lock_imm{0};
  alignas(64) std::atomic<int> down_head_def{0};
  alignas(64) std::atomic<int> down_tail_def{0};
  alignas(64) std::atomic<uint32_t> down_lock_def{0};
  alignas(64) std::atomic<int> tasks_done{0};
  alignas(64) std::atomic<uint64_t> open_gen{0};
  alignas(64) std::atomic<int> active_workers{0};
  alignas(64) std::atomic<bool> done{false};
  int n_imm = 0;                    // items order[0 .. n_imm - 1] are immediate: done_imm once their down tasks finish
  alignas(64) std::atomic<int> imm_down_left{0};
  alignas(64) std::atomic<int> pending_gu[BLZ_MAIL_ITEMS];
  int64_t* gu_sums;  // [routes][2I]
  uint16_t* h_bits;  // [item][col][I]
  uint8_t* h_mem;
  ColumnBuffer h_bufs[BLZ_MAIL_ITEMS];
  bool fast = false;                // some item takes the approximate kernels
  int8_t* xq;                       // [col][H]
  uint8_t* xq_shift;                // [col][H / 16]
  int8_t* hq;                       // [item][col][I]
  uint8_t* hq_shift;                // [item][col][I / 16]
  LiveBlock* down_live;             // [item][d_blocks]: precomputed active blocks & quad masks for W2
  int down_n_live[BLZ_MAIL_ITEMS];  // live block count per item for W2
  Clock::time_point t_start{};
};

Engine::Engine(const EngineConfig& cfg, uint8_t* mail, const uint8_t* const* records, const float* mult)
    : cfg_(cfg),
      mail_(mail),
      layout_(blz_mail_layout_for(cfg.geo.hidden)),
      records_(records, records + size_t(cfg.num_layers) * cfg.num_experts),
      mult_(mult, mult + size_t(cfg.num_layers) * cfg.num_experts * 3) {
  jobs_[0] = std::make_unique<Job>(cfg.geo);
  jobs_[1] = std::make_unique<Job>(cfg.geo);
  if (!cfg.geo.valid() || cfg.threads < 1) throw std::invalid_argument("blaze::cpu::Engine: bad config");
  if (cfg.store) {
    for (auto& j : jobs_) {
      j->n_chunks = cfg.store->num_chunks();
      j->chunk_ready = std::make_unique<std::atomic<int>[]>(size_t(BLZ_MAIL_ITEMS) * j->n_chunks);
    }
    for (int i = 0; i < std::max(1, cfg.ssd_io_threads); ++i) io_threads_.emplace_back([this] { io_worker(); });
  }
  if (!cfg.cores.empty() && size_t(cfg.threads) > cfg.cores.size())
    log("blaze: %d CPU expert workers on %zu CPUs: several share a CPU (slow)", cfg.threads,
                 cfg.cores.size());
  auto* hdr = reinterpret_cast<blz_mail_header*>(mail_);
  last_seq_ = blz_req_seq(__atomic_load_n(&hdr->req, __ATOMIC_ACQUIRE));
  active_.store(cfg.threads, std::memory_order_relaxed);
  if (cfg.tune_threads && cfg.threads >= 4) {
    // eighths of the workers from a quarter up, all of them first
    for (int e = 8; e >= 2; --e) {
      const int n = std::max(2, (cfg.threads * e + 4) / 8);
      if (tuner_.counts.empty() || tuner_.counts.back() != n) tuner_.counts.push_back(n);
    }
    tuner_.cost.assign(tuner_.counts.size(), 0.0);
  }
  for (int i = 0; i < cfg.threads; ++i) threads_.emplace_back([this, i] { worker(i); });
}

Engine::~Engine() {
  stop_.store(true, std::memory_order_release);
  for (auto& t : threads_) t.join();
  {
    std::lock_guard<std::mutex> lock(io_mu_);
    io_stop_ = true;
  }
  io_cv_.notify_all();
  for (auto& t : io_threads_) t.join();
  for (void* p : staging_) std::free(p);
}

void Engine::io_worker() {
  for (;;) {
    IoTask t;
    {
      std::unique_lock<std::mutex> lock(io_mu_);
      io_cv_.wait(lock, [&] { return io_stop_ || !io_queue_.empty(); });
      if (io_stop_) return;
      t = io_queue_.front();
      io_queue_.pop_front();
    }
    try {
      cfg_.store->read_chunk(t.layer, t.expert, t.chunk, t.record, cfg_.ssd_direct);
    } catch (const std::exception& e) {
      log("blaze: reading layer %d expert %d from the checkpoint failed: %s", t.layer, t.expert, e.what());
      std::abort();
    }
    t.ready->store(1, std::memory_order_release);
  }
}

std::vector<int> parse_cpu_list(const std::string& spec) {
  std::vector<int> cpus;
  size_t pos = 0;
  while (pos < spec.size()) {
    const size_t comma = spec.find(',', pos);
    const std::string part = spec.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
    if (!part.empty()) {
      const size_t dash = part.find('-');
      auto index = [&](const std::string& value) {
        size_t used = 0;
        int core;
        try {
          core = std::stoi(value, &used);
        } catch (const std::exception&) {
          throw std::invalid_argument("--expert-cores: invalid HybridMoE CPU range " + part);
        }
        if (value.find_first_not_of(" \t", used) != std::string::npos || core < 0 || core >= CPU_SETSIZE)
          throw std::invalid_argument("--expert-cores: CPU index outside the HybridMoE affinity mask: " + value);
        return core;
      };
      const int lo = index(part.substr(0, dash));
      const int hi = dash == std::string::npos ? lo : index(part.substr(dash + 1));
      if (lo > hi) throw std::invalid_argument("--expert-cores: reversed HybridMoE CPU range " + part);
      for (int c = lo; c <= hi; ++c) cpus.push_back(c);
    }
    if (comma == std::string::npos) break;
    pos = comma + 1;
  }
  return cpus;
}

namespace {

int read_sysfs_first_int(const std::string& path, int fallback) {
  std::ifstream f(path);
  if (!f) return fallback;
  std::string line;
  if (!std::getline(f, line) || line.empty()) return fallback;
  try {
    size_t pos = 0;
    while (pos < line.size() && (line[pos] == ' ' || line[pos] == '\t')) ++pos;
    return std::stoi(line.substr(pos));
  } catch (...) {
    return fallback;
  }
}

int read_cpu_numa_node(int cpu) {
#ifdef __linux__
  const std::string dir_path = "/sys/devices/system/cpu/cpu" + std::to_string(cpu);
  DIR* d = opendir(dir_path.c_str());
  if (!d) return 0;
  int node = 0;
  while (dirent* ent = readdir(d)) {
    if (std::strncmp(ent->d_name, "node", 4) == 0 && ent->d_name[4] >= '0' && ent->d_name[4] <= '9') {
      try {
        node = std::stoi(ent->d_name + 4);
        break;
      } catch (...) {
      }
    }
  }
  closedir(d);
  return node;
#else
  (void)cpu;
  return 0;
#endif
}

struct CoreTopology {
  std::vector<int> ordered_cores;
  int numa_nodes = 1;
  int ram_numa_nodes = 1;
  int local_ram_cores = 1;
  size_t total_l3_bytes = 0;
};

size_t read_numa_mem_bytes(int node) {
#ifdef __linux__
  std::ifstream f("/sys/devices/system/node/node" + std::to_string(node) + "/meminfo");
  if (!f) return 1;  // unknown: assume populated
  std::string line;
  while (std::getline(f, line)) {
    const size_t pos = line.find("MemTotal:");
    if (pos == std::string::npos) continue;
    size_t i = pos + 9;
    while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) ++i;
    try {
      return std::stoull(line.substr(i)) * 1024ULL;
    } catch (...) {
      return 1;
    }
  }
  return 1;
#else
  (void)node;
  return 1;
#endif
}

size_t read_sysfs_size_bytes(const std::string& path) {
  std::ifstream f(path);
  if (!f) return 0;
  std::string line;
  if (!std::getline(f, line) || line.empty()) return 0;
  try {
    size_t used = 0;
    size_t val = std::stoull(line, &used);
    if (used < line.size()) {
      const char suf = line[used];
      if (suf == 'K' || suf == 'k') val <<= 10;
      else if (suf == 'M' || suf == 'm') val <<= 20;
      else if (suf == 'G' || suf == 'g') val <<= 30;
    }
    return val;
  } catch (...) {
    return 0;
  }
}

// Discover unique physical cores within `allowed_cores` (or the process affinity mask if empty):
// deduplicates SMT/HT siblings, puts faster P-cores ahead of E-cores on hybrid CPUs via cpufreq,
// and interleaves round-robin across NUMA nodes and L3 cache domains so any prefix `0..N` spans
// all memory controllers and L3 slices evenly.
CoreTopology discover_ordered_physical_cores(const std::vector<int>& allowed_cores) {
  std::vector<int> logical;
  if (!allowed_cores.empty()) {
    logical = allowed_cores;
    std::sort(logical.begin(), logical.end());
    logical.erase(std::unique(logical.begin(), logical.end()), logical.end());
  } else {
#ifdef __linux__
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
      for (int c = 0; c < CPU_SETSIZE; ++c)
        if (CPU_ISSET(c, &set)) logical.push_back(c);
    }
#endif
    if (logical.empty()) {
      const int hw = std::max(1, int(std::thread::hardware_concurrency()));
      for (int c = 0; c < hw; ++c) logical.push_back(c);
    }
  }

  struct PhysCore {
    int cpu = 0;
    int numa = 0;
    int l3 = 0;
    int max_khz = 0;
  };

  std::set<int> seen_sibling_root;
  std::map<std::pair<int, int>, size_t> l3_domain_bytes;
  std::vector<PhysCore> phys;
  for (int cpu : logical) {
    const std::string base = "/sys/devices/system/cpu/cpu" + std::to_string(cpu);
    const int sib_root = read_sysfs_first_int(base + "/topology/thread_siblings_list", cpu);
    if (!seen_sibling_root.insert(sib_root).second) continue;  // skip SMT hyperthread sibling
    PhysCore pc;
    pc.cpu = cpu;
    pc.numa = read_cpu_numa_node(cpu);
    pc.l3 = read_sysfs_first_int(base + "/cache/index3/shared_cpu_list", 0);
    pc.max_khz = read_sysfs_first_int(base + "/cpufreq/cpuinfo_max_freq",
                                      read_sysfs_first_int(base + "/cpufreq/scaling_max_freq", 0));
    const size_t l3_sz = read_sysfs_size_bytes(base + "/cache/index3/size");
    if (l3_sz > 0) l3_domain_bytes[{pc.numa, pc.l3}] = l3_sz;
    phys.push_back(pc);
  }
  if (phys.empty()) {
    for (int cpu : logical) phys.push_back({cpu, 0, 0, 0});
  }

  // Group: numa -> l3_domain -> cores sorted by max_khz descending (P-cores first), then cpu ascending.
  std::map<int, std::map<int, std::vector<PhysCore>>> by_numa_l3;
  for (const PhysCore& pc : phys) by_numa_l3[pc.numa][pc.l3].push_back(pc);
  for (auto& [_, l3_map] : by_numa_l3) {
    for (auto& [__, vec] : l3_map) {
      std::sort(vec.begin(), vec.end(), [](const PhysCore& a, const PhysCore& b) {
        if (a.max_khz != b.max_khz) return a.max_khz > b.max_khz;
        return a.cpu < b.cpu;
      });
    }
  }

  // Build per-NUMA interleaved lists across L3 domains, separating RAM-populated NUMA nodes from
  // zero-RAM NUMA nodes so local-DRAM cores are saturated before spilling across remote interconnect hops.
  std::vector<std::vector<int>> ram_numa_lists, ramless_numa_lists;
  for (auto& [node, l3_map] : by_numa_l3) {
    std::vector<std::vector<PhysCore>> domains;
    for (auto& [__, vec] : l3_map) domains.push_back(std::move(vec));
    // Sort domains so higher-frequency (P-core) domains come first on hybrid CPUs.
    std::stable_sort(domains.begin(), domains.end(), [](const auto& a, const auto& b) {
      return a.front().max_khz > b.front().max_khz;
    });
    std::vector<int> list;
    size_t idx = 0;
    bool progress = true;
    while (progress) {
      progress = false;
      for (const auto& dom : domains) {
        if (idx < dom.size()) {
          list.push_back(dom[idx].cpu);
          progress = true;
        }
      }
      ++idx;
    }
    if (read_numa_mem_bytes(node) > 0) ram_numa_lists.push_back(std::move(list));
    else ramless_numa_lists.push_back(std::move(list));
  }
  if (ram_numa_lists.empty()) ram_numa_lists.swap(ramless_numa_lists);

  CoreTopology out;
  out.numa_nodes = std::max(1, int(ram_numa_lists.size() + ramless_numa_lists.size()));
  out.ram_numa_nodes = std::max(1, int(ram_numa_lists.size()));
  for (const auto& [_, sz] : l3_domain_bytes) out.total_l3_bytes += sz;
  auto interleave_into = [&](const std::vector<std::vector<int>>& lists) {
    size_t idx = 0;
    bool progress = true;
    while (progress) {
      progress = false;
      for (const auto& nl : lists) {
        if (idx < nl.size()) {
          out.ordered_cores.push_back(nl[idx]);
          progress = true;
        }
      }
      ++idx;
    }
  };
  interleave_into(ram_numa_lists);
  out.local_ram_cores = std::max(1, int(out.ordered_cores.size()));
  interleave_into(ramless_numa_lists);
  return out;
}

}  // namespace

AutoThreads select_worker_threads(const expert::Geometry& geo, bool fast_q8, const std::vector<int>& allowed_cores) {
  const auto t_probe0 = Clock::now();
  const CoreTopology topo = discover_ordered_physical_cores(allowed_cores);
  const int P = int(topo.ordered_cores.size());
  AutoThreads res;
  res.physical_cores = P;
  res.local_ram_cores = topo.local_ram_cores;
  res.numa_nodes = topo.numa_nodes;
  res.ram_numa_nodes = topo.ram_numa_nodes;
  if (P <= 2) {
    res.threads = std::max(1, P);
    res.cores = topo.ordered_cores;
    res.probe_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_probe0).count();
    return res;
  }

  // Generate hardware-agnostic candidate counts spanning RAM-populated local cores.
  // When a multi-NUMA system has zero-RAM NUMA nodes (L < P, e.g. NPS2/NPS4 with partial DIMMs or
  // single-populated dual-socket servers), spilling CPU workers across remote interconnect hops onto
  // RAM-less nodes contends with GPU PCIe DMA and hurts real decode throughput even if remote L3 slices
  // look faster in a synthetic probe. Keep auto candidates on local-RAM physical cores whenever L >= 4;
  // on symmetric systems (L == P) all physical cores across all RAM-populated NUMA nodes are evaluated.
  std::vector<int> cands;
  auto add_cand = [&](int n) {
    n = std::clamp(n, 2, P);
    if (std::find(cands.begin(), cands.end(), n) == cands.end()) cands.push_back(n);
  };
  const int L = topo.local_ram_cores;
  const int cap = (L < P && L >= 4) ? L : P;
  if (cap <= 6) {
    add_cand(std::max(2, cap / 2));
    add_cand(cap - 1);
    add_cand(cap);
  } else {
    add_cand((cap + 3) / 4);
    add_cand((cap + 1) / 2);
    add_cand((2 * cap + 1) / 3);
    add_cand((3 * cap + 2) / 4);
    add_cand(cap);
  }
  std::sort(cands.begin(), cands.end());

  // Allocate a temporary cold-DRAM ring buffer strictly larger than total L3 cache so every timed pass
  // measures real DRAM bandwidth rather than L3 cache hits. Freed immediately; writes nothing to disk.
  const size_t rec_bytes = std::max<size_t>(64, geo.gu_bytes());
  const int n_exp = std::clamp(int((16u << 20) / rec_bytes), 4, 8);
  const size_t slice_bytes = size_t(n_exp) * rec_bytes;
  const size_t target_ring = std::clamp<size_t>(std::max<size_t>(topo.total_l3_bytes * 2, size_t(64) << 20),
                                                size_t(64) << 20, size_t(448) << 20);
  const size_t n_slices = std::max<size_t>(2, (target_ring + slice_bytes - 1) / slice_bytes);
  const size_t bank_bytes = n_slices * slice_bytes;
  uint8_t* bank = aligned_array<uint8_t>(bank_bytes);
  // First-touch across RAM-populated NUMA cores so pages land evenly on local memory controllers.
  {
    const int init_t = std::min(L, 32);
    std::vector<std::thread> init_pool;
    for (int t = 0; t < init_t; ++t) {
      init_pool.emplace_back([&, t] {
        pin_to_core(topo.ordered_cores[size_t(t)]);
        const size_t b0 = (bank_bytes * size_t(t)) / size_t(init_t);
        const size_t b1 = (bank_bytes * size_t(t + 1)) / size_t(init_t);
        // Initialize every byte so neither zero-page coalescing nor uninitialized reads bias cold-DRAM timing.
        const uint8_t pat = uint8_t(0x28 + (t * 7) % 0x30);
        std::memset(bank + b0, pat, b1 - b0);
        for (size_t i = b0; i < b1; i += 64) bank[i] = uint8_t((i * 131 + 17) & 0x77);
      });
    }
    for (auto& th : init_pool) th.join();
  }

  // Non-zero synthetic input column(s) matching exact `geo.hidden`.
  const int H = geo.hidden;
  std::vector<uint16_t> x_bf16(size_t(H), 0x3F00);  // 0.5f in BF16 (non-zero, exercises all blocks)
  std::vector<uint8_t> col_mem(4 * size_t(H) + 64);
  ColumnBuffer col_buf;
  col_buf.lo = col_mem.data();
  col_buf.mid = col_buf.lo + H;
  col_buf.hi = reinterpret_cast<int8_t*>(col_buf.mid + H);
  col_buf.hi_sum = reinterpret_cast<int32_t*>(col_buf.hi + H);
  encode_column(x_bf16.data(), H, col_buf);
  const Column col_exact = col_buf.view();
  std::vector<int8_t> xq(static_cast<size_t>(H));
  std::vector<uint8_t> xsh(static_cast<size_t>(H / 16));
  quantize_column_q8(col_exact, H, xq.data(), xsh.data());
  const QColumn col_q8{xq.data(), xsh.data()};

  const int G = geo.gu_groups();
  const int blocks = geo.gu_blocks();
  std::vector<int64_t> out(size_t(n_exp) * size_t(geo.gu_rows()));

  // Spawn one reusable probe pool of `cap` pinned physical-core threads (zero per-candidate thread spawn overhead).
  alignas(64) std::atomic<int> phase{0};
  alignas(64) std::atomic<int> cur_n{0};
  alignas(64) std::atomic<int> cur_chunk{2};
  alignas(64) std::atomic<const uint8_t*> cur_slice{bank};
  alignas(64) std::atomic<int> next_task{0};
  alignas(64) std::atomic<int> done_workers{0};
  alignas(64) std::atomic<int> phase_acks{0};
  alignas(64) std::atomic<bool> stop_probe{false};
  int total_tasks = 0;

  std::vector<std::thread> pool;
  pool.reserve(size_t(cap));
  for (int i = 0; i < cap; ++i) {
    pool.emplace_back([&, i] {
      pin_to_core(topo.ordered_cores[size_t(i)]);
      int seen = 0;
      while (!stop_probe.load(std::memory_order_acquire)) {
        const int ph = phase.load(std::memory_order_acquire);
        if (ph == seen) {
          _mm_pause();
          continue;
        }
        seen = ph;
        if (i < cur_n.load(std::memory_order_relaxed)) {
          const int ch = cur_chunk.load(std::memory_order_relaxed);
          const uint8_t* slice_base = cur_slice.load(std::memory_order_relaxed);
          const int per_item = (G + ch - 1) / ch;
          for (;;) {
            const int t = next_task.fetch_add(1, std::memory_order_acq_rel);
            if (t >= total_tasks) break;
            const int e = t / per_item;
            const int g0 = (t % per_item) * ch;
            const int g1 = std::min(G, g0 + ch);
            const uint8_t* rec = slice_base + size_t(e) * rec_bytes;
            int64_t* dst = out.data() + size_t(e) * size_t(geo.gu_rows());
            if (fast_q8) row_sums_q8_avx2(rec, blocks, g0, g1, &col_q8, 1, dst);
            else row_sums_avx2(rec, blocks, g0, g1, &col_exact, 1, dst);
          }
          done_workers.fetch_add(1, std::memory_order_release);
        }
        // Every thread (including inactive ones) acknowledges the phase so the coordinator never mutates
        // phase parameters while a lagging inactive thread is still observing the prior phase.
        phase_acks.fetch_add(1, std::memory_order_release);
      }
    });
  }

  size_t slice_idx = 0;
  auto run_once = [&](int n) -> double {
    const int ch = (G >= 128) ? std::clamp((n_exp * G) / std::max(n * 3, 64), 2, 16) : 2;
    const int per_item = (G + ch - 1) / ch;
    total_tasks = n_exp * per_item;
    cur_n.store(n, std::memory_order_relaxed);
    cur_chunk.store(ch, std::memory_order_relaxed);
    cur_slice.store(bank + slice_idx * slice_bytes, std::memory_order_relaxed);
    slice_idx = (slice_idx + 1) % n_slices;
    next_task.store(0, std::memory_order_relaxed);
    done_workers.store(0, std::memory_order_relaxed);
    phase_acks.store(0, std::memory_order_relaxed);
    const auto t0 = Clock::now();
    phase.fetch_add(1, std::memory_order_release);
    while (done_workers.load(std::memory_order_acquire) < n) _mm_pause();
    const double dt = std::chrono::duration<double>(Clock::now() - t0).count();
    while (phase_acks.load(std::memory_order_acquire) < cap) _mm_pause();
    return dt;
  };

  // One warmup pass across all `cap` threads so pool threads are awake & pinned.
  (void)run_once(cap);

  struct Score {
    int n;
    double sec;
  };
  std::vector<Score> scores;
  scores.reserve(cands.size());
  double best_sec = 1e9;
  for (int n : cands) {
    // Take median of 3 cold-DRAM passes (~1-2 ms total per candidate).
    double samples[3] = {run_once(n), run_once(n), run_once(n)};
    std::sort(samples, samples + 3);
    const double med = samples[1];
    scores.push_back({n, med});
    if (med < best_sec) best_sec = med;
  }

  stop_probe.store(true, std::memory_order_release);
  for (auto& th : pool) th.join();
  std::free(bank);

  // Choose the smallest core count within 3% of the peak speed: achieves the memory-bandwidth wall
  // with minimum cross-CCX jitter and leaves headroom for async I/O, vision, and swap threads.
  int best_n = cap;
  double chosen_sec = best_sec;
  for (const Score& sc : scores) {
    if (sc.sec <= best_sec * 1.03) {
      best_n = sc.n;
      chosen_sec = sc.sec;
      break;
    }
  }

  res.threads = best_n;
  res.cores.assign(topo.ordered_cores.begin(), topo.ordered_cores.begin() + best_n);
  res.gbs = chosen_sec > 0 ? double(slice_bytes) / chosen_sec / 1e9 : 0.0;
  res.probe_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_probe0).count();
  return res;
}

bool Engine::poll_request(Job& job, uint64_t next_gen) {
  auto* hdr = reinterpret_cast<blz_mail_header*>(mail_);
  const uint64_t req = __atomic_load_n(&hdr->req, __ATOMIC_ACQUIRE);
  const uint32_t seq = blz_req_seq(req), n = uint32_t(blz_req_cpu(req));
  if (seq == last_seq_) return false;
  last_seq_ = seq;
  narrow_calls_.fetch_add(1, std::memory_order_relaxed);
  if (n == 0) {
    empty_jobs_.fetch_add(1, std::memory_order_relaxed);
    return false;  // the GPU does not wait for requests without CPU items
  }
  // Fence off stragglers from next_gen - 2 before mutating this slot's Job state.
  job.open_gen.store(0, std::memory_order_seq_cst);
  while (job.active_workers.load(std::memory_order_seq_cst) != 0) _mm_pause();
  const int H = cfg_.geo.hidden;
  job.seq = seq;
  job.layer = hdr->layer;
  job.tokens = hdr->tokens;
  if (job.layer < 0 || job.layer >= cfg_.num_layers) {
    log("blaze: CPU expert request for layer %d of %d", job.layer, cfg_.num_layers);
    std::abort();
  }
  job.n_items = int(n);
  std::copy(hdr->items, hdr->items + n, job.items);
  // Records outside RAM (SSD tier) get a staging buffer; their chunks are queued for the readers below and the items
  // are processed last.
  int n_ssd = 0;
  for (int i = 0; i < int(n); ++i) {
    const uint8_t* rec = __atomic_load_n(&records_[size_t(job.layer) * cfg_.num_experts + job.items[i].expert],
                                         __ATOMIC_ACQUIRE);
    job.item_record[i] = rec;
    job.loaded[i].store(rec != nullptr ? 1 : 0, std::memory_order_relaxed);
    if (rec != nullptr) continue;
    if (cfg_.store == nullptr) {
      log("blaze: layer %d expert %d is not resident and there is no store", job.layer,
                   job.items[i].expert);
      std::abort();
    }
    if (size_t(n_ssd) == staging_.size()) {
      void* buf = std::aligned_alloc(4096, cfg_.store->record_stride());
      if (!buf) throw std::bad_alloc();
      staging_.push_back(buf);
    }
    job.item_record[i] = static_cast<const uint8_t*>(staging_[n_ssd++]);
    for (int c = 0; c < job.n_chunks; ++c) job.chunk_ready[size_t(i) * job.n_chunks + c].store(0, std::memory_order_relaxed);
  }
  {
    uint64_t routes = 0;
    uint64_t h[4] = {0, 0, 0, 0};
    for (int i = 0; i < int(n); ++i) {
      const int c = job.items[i].ncols;
      routes += uint64_t(c);
      const int b = (c <= 1) ? 0 : (c == 2) ? 1 : (c <= 4) ? 2 : 3;
      ++h[b];
    }
    routes_.fetch_add(routes, std::memory_order_relaxed);
    for (int b = 0; b < 4; ++b)
      if (h[b]) ncols_hist_[b].fetch_add(h[b], std::memory_order_relaxed);
  }
  // Processing order: immediate items (plan numbers them first) before deferred ones; RAM before SSD within each.
  job.n_imm = std::min(std::max(int(hdr->n_imm), 0), int(n));
  {
    int k = 0;
    for (int group = 0; group < 2; ++group)
      for (int ssd = 0; ssd < 2; ++ssd)
        for (int i = 0; i < int(n); ++i)
          if ((i < job.n_imm) == (group == 0) && (job.loaded[i].load(std::memory_order_relaxed) == 0) == (ssd == 1))
            job.order[k++] = i;
  }
  if (n_ssd > 0) {
    // Reads in processing order: the immediate items' gate/up chunks, then their down chunks, then the deferred ones.
    const int gu_chunks = cfg_.store->chunk_of(true, 0);
    {
      std::lock_guard<std::mutex> lock(io_mu_);
      for (const auto [k0, k1] : {std::pair{0, job.n_imm}, std::pair{job.n_imm, int(n)}})
        for (int down = 0; down < 2; ++down)
          for (int k = k0; k < k1; ++k) {
            const int i = job.order[k];
            if (job.loaded[i].load(std::memory_order_relaxed)) continue;
            for (int c = down ? gu_chunks : 0; c < (down ? job.n_chunks : gu_chunks); ++c)
              io_queue_.push_back({job.layer, job.items[i].expert, c, const_cast<uint8_t*>(job.item_record[i]),
                                   &job.chunk_ready[size_t(i) * job.n_chunks + c]});
          }
    }
    io_cv_.notify_all();
  }
  const uint8_t* planes = mail_ + layout_.planes;
  const int32_t* hi_sum = reinterpret_cast<const int32_t*>(mail_ + layout_.hi_sum);
  for (int t = 0; t < job.tokens; ++t) {
    const uint8_t* p = planes + size_t(t) * 3 * H;
    job.x_cols[t] = {p, p + H, reinterpret_cast<const int8_t*>(p + 2 * H), hi_sum + size_t(t) * (H / 16),
                     hdr->x_emax[t]};
  }
  job.fast = false;
  if (cfg_.fast_min_cols > 0)
    for (int i = 0; i < job.n_items; ++i) job.fast |= job.items[i].ncols >= cfg_.fast_min_cols;
  if (job.fast)
    for (int t = 0; t < job.tokens; ++t)
      quantize_column_q8(job.x_cols[t], H, job.xq + size_t(t) * H, job.xq_shift + size_t(t) * (H / 16));
  const expert::Geometry& geo = cfg_.geo;
  const int active_w = std::max(1, active_.load(std::memory_order_relaxed));
  // Adapt chunk granularity to this job's item count and worker count: target ~3 tasks per worker so
  // all EPYC cores stay busy (even on 1 expert's down projection!) without atomic contention on large I.
  job.gu_chunk = (cfg_.gu_chunk_groups <= 2 && geo.gu_groups() >= 128)
                     ? std::clamp((job.n_items * geo.gu_groups()) / std::max(active_w * 3, 64),
                                  cfg_.gu_chunk_groups, 16)
                     : cfg_.gu_chunk_groups;
  job.down_chunk = (cfg_.down_chunk_groups > 1 && geo.d_groups() <= 64)
                       ? std::clamp((job.n_items * geo.d_groups()) / std::max(active_w * 3, 48),
                                    1, cfg_.down_chunk_groups)
                       : cfg_.down_chunk_groups;
  job.gu_per_item = (geo.gu_groups() + job.gu_chunk - 1) / job.gu_chunk;
  job.down_per_item = (geo.d_groups() + job.down_chunk - 1) / job.down_chunk;
  job.gu_imm_total = job.n_imm * job.gu_per_item;
  job.gu_def_total = (job.n_items - job.n_imm) * job.gu_per_item;
  job.total = job.n_items * (job.gu_per_item + job.down_per_item);
  for (int i = 0; i < job.n_items; ++i) job.pending_gu[i].store(job.gu_per_item, std::memory_order_relaxed);
  job.down_head_imm.store(0, std::memory_order_relaxed);
  job.down_tail_imm.store(0, std::memory_order_relaxed);
  job.down_head_def.store(0, std::memory_order_relaxed);
  job.down_tail_def.store(0, std::memory_order_relaxed);
  job.down_lock_imm.store(0, std::memory_order_relaxed);
  job.down_lock_def.store(0, std::memory_order_relaxed);
  job.tasks_done.store(0, std::memory_order_relaxed);
  job.done.store(false, std::memory_order_relaxed);
  job.imm_down_left.store(job.n_imm < job.n_items ? job.n_imm * job.down_per_item : 0, std::memory_order_relaxed);
  job.t_start = Clock::now();
  job.next_gu_imm.store(0, std::memory_order_relaxed);
  job.next_gu_def.store(0, std::memory_order_relaxed);
  job.open_gen.store(next_gen, std::memory_order_release);
  return true;
}

void Engine::activate_gu_chunk(Job& job, int item, int g0, int g1) {
  if (cfg_.gate_cap > 0) return activate_gu_chunk_impl<true>(job, item, g0, g1);
  activate_gu_chunk_impl<false>(job, item, g0, g1);
}

// Compute nonlinear activation (clamped ReLU^2 or SwiGLU) right inside each worker's gu chunk while
// gu_sums is hot in L1 cache — parallelizes the entire 4096-wide activation across all CPU cores.
template <bool Capped>
void Engine::activate_gu_chunk_impl(Job& job, int item, int g0, int g1) {
  const blz_moe_item& it = job.items[item];
  const int I = cfg_.geo.inter;
  const float* m = &mult_[(size_t(job.layer) * cfg_.num_experts + it.expert) * 3];
  const int64_t* sums = job.gu_sums + size_t(it.route0) * cfg_.geo.gu_rows();
  const bool ungated = cfg_.geo.ungated();
  const int i0 = ungated ? 16 * g0 : 8 * g0;
  const int i1 = std::min(I, ungated ? 16 * g1 : 8 * g1);
  for (int c = 0; c < it.ncols; ++c) {
    const size_t rslot = size_t(it.route0) + c;
    const int emax = job.x_cols[it.cols[c]].emax;
    uint16_t* h = job.h_bits + rslot * I;
    if (emax < 0) {
      std::fill(h + i0, h + i1, canon::kCanonicalNaN);
      continue;
    }
    if (ungated) {
      for (int i = i0; i < i1; ++i) {
        const auto x1 = canon::a16_row_output(sums[size_t(i) * it.ncols + c], emax, m[0]);
        h[i] = canon::clamped_relu2_bf16(x1, cfg_.geo.relu2_cap);
      }
    } else {
      for (int i = i0; i < i1; ++i) {
        const uint16_t gv = canon::a16_row_output(sums[size_t(2 * i) * it.ncols + c], emax, m[0]);
        const uint16_t uv = canon::a16_row_output(sums[size_t(2 * i + 1) * it.ncols + c], emax, m[1]);
        if constexpr (Capped) h[i] = canon::capped_swiglu_bf16(gv, uv, cfg_.gate_cap, cfg_.up_cap);
        else h[i] = canon::swiglu_bf16(gv, uv);
      }
    }
  }
}

void Engine::finalize_item(Job& job, int item) {
  const blz_moe_item& it = job.items[item];
  const int I = cfg_.geo.inter;
  const int d_blocks = cfg_.geo.d_blocks();
  const bool is_fast = cfg_.fast_min_cols > 0 && it.ncols >= cfg_.fast_min_cols;
  if (is_fast) {
    QColumn qcols[kMaxCols];
    for (int c = 0; c < it.ncols; ++c) {
      const size_t rslot = size_t(it.route0) + c;
      const uint16_t* h = job.h_bits + rslot * I;
      // Fast Q8 down path skips the unused 3-plane A16 limb buffers while preserving exact emax & q/shift.
      job.h_bufs[rslot].emax =
          quantize_bf16_q8(h, I, job.hq + rslot * I, job.hq_shift + rslot * (I / 16));
      qcols[c] = {job.hq + rslot * I, job.hq_shift + rslot * (I / 16)};
    }
    job.down_n_live[item] =
        collect_live_blocks_q8(qcols, it.ncols, d_blocks, job.down_live + size_t(item) * d_blocks);
  } else {
    Column cols[kMaxCols];
    for (int c = 0; c < it.ncols; ++c) {
      const size_t rslot = size_t(it.route0) + c;
      const uint16_t* h = job.h_bits + rslot * I;
      encode_column(h, I, job.h_bufs[rslot]);
      cols[c] = job.h_bufs[rslot].view();
    }
    job.down_n_live[item] =
        collect_live_blocks(cols, it.ncols, d_blocks, job.down_live + size_t(item) * d_blocks);
  }
}

void Engine::run_tasks(Job& job, int index) {
  (void)index;
  const expert::Geometry& geo = cfg_.geo;
  const int H = geo.hidden;
  const int total = job.total;
  const int gu_per_item = job.gu_per_item, down_per_item = job.down_per_item;
  const int gu_imm_total = job.gu_imm_total, gu_def_total = job.gu_def_total;
  const int n_imm = job.n_imm;
  const bool track_imm = n_imm < job.n_items;
  const uint32_t seq = job.seq;
  thread_local std::vector<int64_t> down_sums;
  down_sums.resize(size_t(H) * kMaxCols);
  auto* hdr = reinterpret_cast<blz_mail_header*>(mail_);
  uint16_t* y_base = reinterpret_cast<uint16_t*>(mail_ + layout_.y);
  auto pop_down = [](std::atomic<int>& head, const std::atomic<int>& tail, const std::vector<DownTask>& q,
                     DownTask& out) {
    for (;;) {
      int h = head.load(std::memory_order_relaxed);
      const int tl = tail.load(std::memory_order_acquire);
      if (h >= tl) return false;
      if (head.compare_exchange_weak(h, h + 1, std::memory_order_acq_rel, std::memory_order_relaxed)) {
        out = q[size_t(h)];
        return true;
      }
    }
  };
  auto push_down = [](std::atomic<uint32_t>& lock, std::atomic<int>& tail, std::vector<DownTask>& q, int item, int n) {
    while (lock.exchange(1, std::memory_order_acquire)) _mm_pause();
    const int tl = tail.load(std::memory_order_relaxed);
    for (int c = 0; c < n; ++c) q[size_t(tl + c)] = {item, c};
    tail.store(tl + n, std::memory_order_release);
    lock.store(0, std::memory_order_release);
  };
  for (;;) {
    int item = -1, chunk = 0;
    bool down = false, imm = false;
    DownTask dt{};
    if (pop_down(job.down_head_imm, job.down_tail_imm, job.down_imm, dt)) {
      down = true;
      imm = true;
      item = dt.item;
      chunk = dt.chunk;
    } else {
      const int g = job.next_gu_imm.load(std::memory_order_relaxed) < gu_imm_total
                        ? job.next_gu_imm.fetch_add(1, std::memory_order_acq_rel)
                        : gu_imm_total;
      if (g < gu_imm_total) {
        imm = true;
        item = job.order[g / gu_per_item];
        chunk = g % gu_per_item;
      } else if (gu_def_total > 0 && pop_down(job.down_head_def, job.down_tail_def, job.down_def, dt)) {
        down = true;
        item = dt.item;
        chunk = dt.chunk;
      } else if (gu_def_total > 0 && job.next_gu_def.load(std::memory_order_relaxed) < gu_def_total) {
        const int gd = job.next_gu_def.fetch_add(1, std::memory_order_acq_rel);
        if (gd < gu_def_total) {
          item = job.order[n_imm + gd / gu_per_item];
          chunk = gd % gu_per_item;
        }
      }
    }
    if (item < 0) {
      if (job.done.load(std::memory_order_acquire)) break;
      _mm_pause();
      continue;
    }
    const blz_moe_item& it = job.items[item];
    const int step_g = down ? job.down_chunk : job.gu_chunk;
    const int g0 = chunk * step_g;
    const int g1 = std::min(g0 + step_g, down ? geo.d_groups() : geo.gu_groups());
    if (job.loaded[item].load(std::memory_order_relaxed) == 0) {
      // SSD tier: wait for the chunks holding row groups [g0, g1).
      const std::atomic<int>* ready = &job.chunk_ready[size_t(item) * job.n_chunks];
      for (int c = cfg_.store->chunk_of(down, g0); c <= cfg_.store->chunk_of(down, g1 - 1); ++c)
        while (ready[c].load(std::memory_order_acquire) == 0) _mm_pause();
    }
    const uint8_t* record = job.item_record[item];
    Column cols[kMaxCols];
    if (!down) {
      int64_t* gu = job.gu_sums + size_t(it.route0) * geo.gu_rows();
      if (cfg_.fast_min_cols > 0 && it.ncols >= cfg_.fast_min_cols) {
        QColumn q[kMaxCols];
        for (int c = 0; c < it.ncols; ++c)
          q[c] = {job.xq + size_t(it.cols[c]) * H, job.xq_shift + size_t(it.cols[c]) * (H / 16)};
        row_sums_q8_avx2(record, geo.gu_blocks(), g0, g1, q, it.ncols, gu);
      } else {
        for (int c = 0; c < it.ncols; ++c) cols[c] = job.x_cols[it.cols[c]];
        row_sums_avx2(record, geo.gu_blocks(), g0, g1, cols, it.ncols, gu);
      }
      activate_gu_chunk(job, item, g0, g1);
      if (job.pending_gu[item].fetch_sub(1, std::memory_order_acq_rel) == 1) {
        finalize_item(job, item);
        if (imm) push_down(job.down_lock_imm, job.down_tail_imm, job.down_imm, item, down_per_item);
        else push_down(job.down_lock_def, job.down_tail_def, job.down_def, item, down_per_item);
      }
    } else {
      const LiveBlock* live = job.down_live + size_t(item) * geo.d_blocks();
      const int n_live = job.down_n_live[item];
      for (int c = 0; c < it.ncols; ++c) cols[c] = job.h_bufs[size_t(it.route0) + c].view();
      if (cfg_.fast_min_cols > 0 && it.ncols >= cfg_.fast_min_cols) {
        const int I = geo.inter;
        QColumn q[kMaxCols];
        for (int c = 0; c < it.ncols; ++c) {
          const size_t rslot = size_t(it.route0) + c;
          q[c] = {job.hq + rslot * I, job.hq_shift + rslot * (I / 16)};
        }
        row_sums_q8_avx2(record + geo.gu_bytes(), geo.d_blocks(), g0, g1, q, it.ncols, down_sums.data(), live, n_live);
      } else {
        row_sums_avx2(record + geo.gu_bytes(), geo.d_blocks(), g0, g1, cols, it.ncols, down_sums.data(), live, n_live);
      }
      const float md = mult_[(size_t(job.layer) * cfg_.num_experts + it.expert) * 3 + 2];
      for (int c = 0; c < it.ncols; ++c) {
        uint16_t* y = y_base + (size_t(it.route0) + c) * H;
        const int emax = cols[c].emax;
        for (int r = 16 * g0; r < 16 * g1; ++r)
          y[r] = emax < 0 ? canon::kCanonicalNaN : canon::a16_row_output(down_sums[size_t(r) * it.ncols + c], emax, md);
      }
      if (imm && track_imm && job.imm_down_left.fetch_sub(1, std::memory_order_acq_rel) == 1)
        __atomic_store_n(&hdr->done_imm, seq, __ATOMIC_RELEASE);
    }
    if (job.tasks_done.fetch_add(1, std::memory_order_acq_rel) == total - 1) {
      job.next_gu_imm.store(1 << 30, std::memory_order_relaxed);
      job.next_gu_def.store(1 << 30, std::memory_order_relaxed);
      job.done.store(true, std::memory_order_release);
      __atomic_store_n(&hdr->done, seq, __ATOMIC_RELEASE);
      served_.fetch_add(1, std::memory_order_relaxed);
      const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - job.t_start).count();
      busy_ns_.fetch_add(uint64_t(ns), std::memory_order_relaxed);
      items_.fetch_add(uint64_t(job.n_items), std::memory_order_relaxed);
      if (!tuner_.counts.empty()) tune_note(double(ns), total);
    }
  }
}

// Windows of kTuneJobs jobs (those with at least as many tasks as the larger count would use) at one worker count each:
// first every count from all workers down, then the cheapest per task, with a neighbour every kTuneProbe-th window.
// A request's time per task falls with workers until the memory bandwidth or the other host threads are the limit.
namespace {
constexpr int kTuneJobs = 192;
constexpr int kTuneProbe = 8;
}  // namespace

void Engine::tune_note(double ns, int tasks) {
  Tuner& t = tuner_;
  if (tasks < 2) return;
  t.ns += ns, t.tasks += tasks;
  if (++t.jobs < kTuneJobs) return;
  const double c = t.ns / t.tasks;
  double& m = t.cost[t.cur];
  m = m == 0 ? c : 0.7 * m + 0.3 * c;
  t.jobs = 0, t.ns = 0, t.tasks = 0;
  ++t.windows;
  const int n = int(t.counts.size());
  int next;
  const auto unmeasured = std::find(t.cost.begin(), t.cost.end(), 0.0);
  if (unmeasured != t.cost.end()) {
    next = int(unmeasured - t.cost.begin());
  } else {
    int best = 0;
    for (int i = 1; i < n; ++i)
      if (t.cost[i] < t.cost[best]) best = i;
    next = best;
    if (t.windows % kTuneProbe == 0) next = (t.windows / kTuneProbe) % 2 ? std::max(0, best - 1) : std::min(n - 1, best + 1);
    if (t.windows == n)
      log("blaze: CPU experts: %d of %d workers (%.1f us per task; all workers %.1f us)", t.counts[best], cfg_.threads,
          t.cost[best] / 1e3, t.cost[0] / 1e3);
  }
  t.cur = next;
  active_.store(t.counts[next], std::memory_order_relaxed);
}

void Engine::worker(int index) {
  if (!cfg_.cores.empty()) pin_to_core(cfg_.cores[size_t(index) % cfg_.cores.size()]);
  uint64_t seen = job_gen_.load(std::memory_order_acquire);
  auto last_work = Clock::now();
  while (!stop_.load(std::memory_order_acquire)) {
    bool got = false;
    uint64_t gen = seen;
    if (index == 0) {
      const uint64_t next_gen = seen + 1;
      Job& cand = *jobs_[next_gen & 1];
      if (poll_request(cand, next_gen)) {
        seen = next_gen;
        gen = next_gen;
        job_gen_.store(next_gen, std::memory_order_release);
        got = true;
      }
    } else {
      const uint64_t g = job_gen_.load(std::memory_order_acquire);
      if (g != seen) {
        seen = g;
        gen = g;
        got = true;
      }
    }
    if (got && index < active_.load(std::memory_order_relaxed)) {
      Job& j = *jobs_[gen & 1];
      j.active_workers.fetch_add(1, std::memory_order_seq_cst);
      if (j.open_gen.load(std::memory_order_seq_cst) == gen) {
        run_tasks(j, index);
      }
      j.active_workers.fetch_sub(1, std::memory_order_acq_rel);
      last_work = Clock::now();
    } else if (got) {
      // a worker the tuner left out: the job is the others'
    } else if (Clock::now() - last_work < kHotWindow) {
      _mm_pause();
    } else {
      std::this_thread::sleep_for(kColdPoll);
    }
  }
}

}  // namespace blaze::cpu
