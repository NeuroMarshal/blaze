// Swap engine of HybridMoe (see blaze/hybrid.h): decayed route scores and exclusive moves between the tiers.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>

#include "blaze/hybrid.h"
#include "blaze/log.h"

namespace blaze {

namespace {

constexpr char kHeatMagicV1[8] = {'Q', 'R', 'T', 'H', 'E', 'A', 'T', '1'};
constexpr char kHeatMagic[8] = {'Q', 'R', 'T', 'H', 'E', 'A', 'T', '2'};
// Freed slots are reused after this many further layer calls: by then every plan made with the old tables, and the
// CPU / GPU1 work it published, is complete (one call can be planned before a table write becomes visible).
constexpr uint32_t kEpochCalls = 3;
// A move must win by at least this many (decayed) routes on top of the hysteresis factor, so noise never moves.
constexpr double kMinGain = 1.0;

void check(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw std::runtime_error(std::string("blaze swap: ") + what + ": " + cudaGetErrorString(e));
}

// The `count` indices of `idx` with the highest (hot) or lowest (cold) score, best first.
void select(std::vector<size_t>& idx, const std::vector<double>& score, size_t count, bool hot,
            blz_rank_experts rank) {
  if (rank) {
    idx.resize(rank(idx.data(), idx.size(), score.data(), score.size(), count, hot));
    return;
  }
  count = std::min(count, idx.size());
  auto better = [&](size_t a, size_t b) { return hot ? score[a] > score[b] : score[a] < score[b]; };
  std::partial_sort(idx.begin(), idx.begin() + ptrdiff_t(count), idx.end(), better);
  idx.resize(count);
}

void validate_swap_config(const SwapConfig& c) {
  if (c.period_ms <= 0) throw std::invalid_argument("swap period_ms must be positive");
  if (c.max_moves <= 0 || c.max_moves > std::numeric_limits<int>::max() / 2)
    throw std::invalid_argument("swap max_moves must be positive and at most INT_MAX / 2");
  if (!std::isfinite(c.halflife_tokens) || c.halflife_tokens <= 0)
    throw std::invalid_argument("swap halflife must be finite and positive");
  if (!std::isfinite(c.halflife_ssd_tokens) || c.halflife_ssd_tokens <= 0)
    throw std::invalid_argument("swap halflife_ssd must be finite and positive");
  if (!std::isfinite(c.hysteresis) || c.hysteresis < 0)
    throw std::invalid_argument("swap hysteresis must be finite and nonnegative");
  if (c.spare_slots < 0) throw std::invalid_argument("swap spare must be nonnegative");
  if (c.ssd_threads < 1) throw std::invalid_argument("swap ssd_threads must be positive");
  if (!std::isfinite(c.prefill_weight) || c.prefill_weight < 0)
    throw std::invalid_argument("swap prefill_weight must be finite and nonnegative");
  if (c.save_period_s <= 0) throw std::invalid_argument("swap save_s must be positive");
  if (c.log_period_s < 0) throw std::invalid_argument("swap log_s must be nonnegative");
}

template <typename T, typename Parse>
T numeric_option(const std::string& key, const std::string& value, Parse parse) {
  size_t used = 0;
  try {
    T number = parse(value, &used);
    if (used == value.size()) return number;
  } catch (const std::invalid_argument&) {
  } catch (const std::out_of_range&) {
  }
  throw std::invalid_argument("invalid numeric value for " + key + ": " + value);
}

int integer_option(const std::string& key, const std::string& value) {
  return numeric_option<int>(key, value, [](const auto& s, size_t* used) { return std::stoi(s, used); });
}

double real_option(const std::string& key, const std::string& value) {
  return numeric_option<double>(key, value, [](const auto& s, size_t* used) { return std::stod(s, used); });
}

void validate_hybrid_config(const HybridConfig& cfg) {
  if (cfg.cpu_fast_cols < 0) throw std::invalid_argument("cpu_fast_cols must be nonnegative");
  if (cfg.wide_tokens < 0) throw std::invalid_argument("wide_tokens must be nonnegative");
  if (cfg.wide_min_tokens < 0) throw std::invalid_argument("wide_min_tokens must be nonnegative");
  if (cfg.wide_slots < 0) throw std::invalid_argument("wide_slots must be nonnegative");
  if (cfg.imm_heat < 0) throw std::invalid_argument("imm_heat must be nonnegative");
  if (cfg.defer_ssd_rank < -1) throw std::invalid_argument("defer_ssd must be -1 or nonnegative");
  if (cfg.cpu_gu_chunk < 1) throw std::invalid_argument("cpu_gu_chunk must be positive");
  if (cfg.cpu_down_chunk < 1) throw std::invalid_argument("cpu_down_chunk must be positive");
  constexpr long double kGib = 1073741824.0L;
  if (!std::isfinite(cfg.host_reserve_gib) || cfg.host_reserve_gib < 0 ||
      static_cast<long double>(cfg.host_reserve_gib) * kGib >
          static_cast<long double>(std::numeric_limits<size_t>::max()))
    throw std::invalid_argument("host_reserve_gib must be finite, nonnegative, and representable");
  if (cfg.ssd_io_threads < 1) throw std::invalid_argument("ssd_io must be positive");
}

}  // namespace

SwapConfig parse_swap_options(const std::string& options, SwapConfig c) {
  std::stringstream ss(options);
  std::string kv;
  while (std::getline(ss, kv, ',')) {
    if (kv.empty()) continue;
    const size_t eq = kv.find('=');
    if (eq == std::string::npos) throw std::invalid_argument("swap option without '=': " + kv);
    const std::string key = kv.substr(0, eq), val = kv.substr(eq + 1);
    if (key == "enabled") c.enabled = val != "0" && val != "false" && val != "off";
    else if (key == "period_ms") c.period_ms = integer_option(key, val);
    else if (key == "max_moves") c.max_moves = integer_option(key, val);
    else if (key == "halflife") c.halflife_tokens = real_option(key, val);
    else if (key == "halflife_ssd") c.halflife_ssd_tokens = real_option(key, val);
    else if (key == "hysteresis") c.hysteresis = real_option(key, val);
    else if (key == "spare") c.spare_slots = integer_option(key, val);
    else if (key == "ssd_threads") c.ssd_threads = integer_option(key, val);
    else if (key == "prefill_weight") c.prefill_weight = real_option(key, val);
    else if (key == "demote") {
      if (val != "pcie" && val != "ssd") throw std::invalid_argument("demote must be pcie or ssd");
      c.demote = val;
    }
    else if (key == "save_s") c.save_period_s = integer_option(key, val);
    else if (key == "log_s") c.log_period_s = integer_option(key, val);
    else throw std::invalid_argument("unknown swap option: " + key);
  }
  validate_swap_config(c);
  return c;
}

void apply_hybrid_options(const std::string& options, HybridConfig& cfg) {
  std::stringstream ss(options);
  std::string kv;
  while (std::getline(ss, kv, ',')) {
    if (kv.empty()) continue;
    const size_t eq = kv.find('=');
    if (eq == std::string::npos) throw std::invalid_argument("option without '=': " + kv);
    const std::string key = kv.substr(0, eq), val = kv.substr(eq + 1);
    if (key == "cpu_fast_cols") cfg.cpu_fast_cols = integer_option(key, val);
    else if (key == "wide_tokens") cfg.wide_tokens = integer_option(key, val);
    else if (key == "wide_min_tokens") cfg.wide_min_tokens = integer_option(key, val);
    else if (key == "wide_slots") cfg.wide_slots = integer_option(key, val);
    else if (key == "defer_last") cfg.defer_last = integer_option(key, val);
    else if (key == "defer") cfg.defer_min_rank = integer_option(key, val), cfg.defer_last = -2;
    else if (key == "defer_min_rank") cfg.defer_min_rank = integer_option(key, val);
    else if (key == "defer_ssd") cfg.defer_ssd_rank = integer_option(key, val);
    else if (key == "imm_heat") cfg.imm_heat = integer_option(key, val);
    else if (key == "cpu_gu_chunk") cfg.cpu_gu_chunk = integer_option(key, val);
    else if (key == "cpu_down_chunk") cfg.cpu_down_chunk = integer_option(key, val);
    else if (key == "wide_a8") cfg.wide_a8 = integer_option(key, val) != 0;
    else if (key == "wide_fp4") cfg.wide_fp4 = integer_option(key, val) != 0;
    else if (key == "resident_fast") cfg.resident_fast = integer_option(key, val) != 0;
    else if (key == "device_routes") cfg.device_routes = integer_option(key, val) != 0;
    else if (key == "host_reserve_gib") cfg.host_reserve_gib = real_option(key, val);
    else if (key == "ssd_io") cfg.ssd_io_threads = integer_option(key, val);
    else if (key == "cpu_tune") cfg.cpu_tune = integer_option(key, val) != 0;
    else if (key == "ssd_direct") cfg.ssd_direct = integer_option(key, val) != 0;
    else if (key == "mtp_dir") cfg.mtp_dir = val;
    else if (key == "layers") {
      const size_t dash = val.find('-');
      if (dash == std::string::npos) throw std::invalid_argument("option layers=A-B: " + val);
      cfg.layer_begin = integer_option(key, val.substr(0, dash)), cfg.layer_end = integer_option(key, val.substr(dash + 1));
    }
    else throw std::invalid_argument("unknown blaze option: " + key);
  }
  validate_hybrid_config(cfg);
}

HeatProfile load_heat(const std::string& path, int num_layers, int num_experts) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return {};
  char magic[8];
  uint32_t dims[2];
  const size_t n = size_t(num_layers) * num_experts;
  HeatProfile h;
  h.recent.resize(n);
  // a profile of other layers (an MTP layer added or left out): its layers that exist here, the rest cold
  bool ok = std::fread(magic, 1, 8, f) == 8 &&
            (std::memcmp(magic, kHeatMagic, 8) == 0 || std::memcmp(magic, kHeatMagicV1, 8) == 0) &&
            std::fread(dims, 4, 2, f) == 2 && dims[1] == uint32_t(num_experts) && dims[0] > 0;
  const size_t stored = ok ? size_t(dims[0]) * num_experts : 0, keep = std::min(n, stored);
  std::vector<double> buf(stored);
  ok = ok && std::fread(buf.data(), 8, stored, f) == stored;
  if (ok) std::copy(buf.begin(), buf.begin() + keep, h.recent.begin());
  if (ok && std::memcmp(magic, kHeatMagic, 8) == 0) {
    h.longterm.assign(n, 0.0);
    ok = std::fread(buf.data(), 8, stored, f) == stored;
    if (ok) std::copy(buf.begin(), buf.begin() + keep, h.longterm.begin());
  } else {
    h.longterm = h.recent;
  }
  std::fclose(f);
  if (!ok) {
    log("blaze: ignoring routing profile %s (not a %d x %d profile)", path.c_str(), num_layers,
                 num_experts);
    return {};
  }
  return h;
}

void save_heat(const std::string& path, int num_layers, int num_experts, const HeatProfile& heat) {
  const std::string tmp = path + ".tmp";
  FILE* f = std::fopen(tmp.c_str(), "wb");
  if (!f) throw std::runtime_error("cannot write " + tmp);
  const uint32_t dims[2] = {uint32_t(num_layers), uint32_t(num_experts)};
  const size_t n = size_t(num_layers) * num_experts;
  const bool ok = heat.recent.size() == n && heat.longterm.size() == n && std::fwrite(kHeatMagic, 1, 8, f) == 8 &&
                  std::fwrite(dims, 4, 2, f) == 2 && std::fwrite(heat.recent.data(), 8, n, f) == n &&
                  std::fwrite(heat.longterm.data(), 8, n, f) == n;
  if (std::fclose(f) != 0 || !ok || std::rename(tmp.c_str(), path.c_str()) != 0)
    throw std::runtime_error("cannot write " + path);
}

void HybridMoe::save_profile() const {
  if (cfg_.swap.heat_path.empty()) return;
  try {
    HeatProfile h{score_, score_long_};
    if (cfg_.layer_begin > 0 || cfg_.layer_end < num_layers()) {
      // a pipeline stage's layers into the profile the other stages write too (theirs as the file has them)
      HeatProfile old = load_heat(cfg_.swap.heat_path, num_layers(), num_experts());
      const size_t n = size_t(num_layers()) * num_experts(), a = size_t(cfg_.layer_begin) * num_experts(),
                   b = size_t(cfg_.layer_end) * num_experts();
      if (old.recent.size() == n && old.longterm.size() == n)
        for (size_t i = 0; i < n; ++i)
          if (i < a || i >= b) h.recent[i] = old.recent[i], h.longterm[i] = old.longterm[i];
    }
    save_heat(cfg_.swap.heat_path, num_layers(), num_experts(), h);
  } catch (const std::exception& e) {
    log("blaze swap: %s", e.what());
  }
}

uint32_t HybridMoe::layer_calls() const {
  return blz_req_seq(__atomic_load_n(&reinterpret_cast<const blz_mail_header*>(mail_)->req, __ATOMIC_ACQUIRE));
}

uint8_t* HybridMoe::gpu_slot(Tier tier, int slot) const {
  if (tier == Tier::kGpu0 && slot >= capacity_[0]) return extra_pool_ + size_t(slot - capacity_[0]) * stride_;
  return (tier == Tier::kGpu0 ? pool0_ : pool1_) + size_t(slot) * stride_;
}

cudaError_t HybridMoe::reserve_extra_gpu(size_t bytes, cudaStream_t stream) {
  if (cfg_.gpu1 >= 0 || !ram_ || cfg_.defer_last >= 0) return cudaSuccess;
  std::lock_guard<std::mutex> lock(swap_mu_);
  sync_wide_locked();
  const size_t old_count = extra_experts_.size(), requested = bytes / stride_;
  const size_t available = std::count(placement_.tier.begin(), placement_.tier.end(), Tier::kRam) + old_count;
  const size_t count = std::min(requested, available);
  if (count == old_count || (count > old_count && (count - old_count) * stride_ < (64u << 20)))
    return cudaSuccess;
  cudaError_t err = cudaStreamSynchronize(stream);
  if (err != cudaSuccess) return err;

  // Flush any queued in-stream table updates before rewriting slot0_dev_ at a request boundary.
  if (slot_q_dev_) {
    err = blz_moe_apply_slot_updates(slot_q_dev_, slot0_dev_, slot1_dev_, stream);
    if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) return err;
  }

  // The extra GPU records have RAM backing for immediate eviction at a request boundary.
  std::vector<int32_t> slots(placement_.tier.size(), -1);
  for (size_t i = 0; i < slots.size(); ++i) {
    if (placement_.tier[i] == Tier::kGpu0 && placement_.slot[i] < capacity_[0]) slots[i] = placement_.slot[i];
    else if (placement_.tier[i] == Tier::kSsd) slots[i] = kSlotSsd;
  }
  if (old_count) {
    err = cudaMemcpy(slot0_dev_, slots.data(), slots.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) return err;
    err = cudaFree(extra_pool_);
    if (err != cudaSuccess) return err;
    extra_pool_ = nullptr;
    for (const size_t i : extra_experts_) {
      placement_.tier[i] = Tier::kRam;
      placement_.slot[i] = int((host_records_[i] - ram_) / stride_);
    }
    extra_experts_.clear();
  }
  if (!count) return cudaSuccess;

  std::vector<size_t> hot;
  for (size_t i = 0; i < score_.size(); ++i)
    if (!loading_[i] && placement_.tier[i] == Tier::kRam) hot.push_back(i);
  select(hot, score_, count, true, cfg_.rank_experts);
  if (hot.empty()) return cudaSuccess;
  uint8_t* pool = nullptr;
  err = cudaMalloc(&pool, hot.size() * stride_);
  if (err == cudaErrorMemoryAllocation) {
    cudaGetLastError();
    return cudaSuccess;
  }
  if (err != cudaSuccess) return err;
  for (size_t k = 0; k < hot.size() && err == cudaSuccess; ++k) {
    slots[hot[k]] = capacity_[0] + int(k);
    err = cudaMemcpyAsync(pool + k * stride_, host_records_[hot[k]], stride_, cudaMemcpyHostToDevice, swap_stream_[0]);
  }
  if (err == cudaSuccess) err = cudaStreamSynchronize(swap_stream_[0]);
  if (err == cudaSuccess)
    err = cudaMemcpy(slot0_dev_, slots.data(), slots.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
  if (err != cudaSuccess) {
    cudaFree(pool);
    return err;
  }
  extra_pool_ = pool;
  extra_experts_ = std::move(hot);
  for (const size_t i : extra_experts_) placement_.tier[i] = Tier::kGpu0, placement_.slot[i] = slots[i];
  return cudaSuccess;
}

void HybridMoe::active_expert_range(size_t& begin, size_t& end) const {
  const int L = num_layers(), E = num_experts();
  const int lb = std::clamp(cfg_.layer_begin, 0, L);
  const int le = cfg_.layer_end < 0 ? L : std::clamp(cfg_.layer_end, lb, L);
  begin = size_t(lb) * size_t(E);
  end = size_t(le) * size_t(E);
}

size_t HybridMoe::table_queue_free() const {
  if (!slot_q_) return 0;
  const uint32_t head = __atomic_load_n(&slot_q_->head, __ATOMIC_RELAXED);
  const uint32_t applied = __atomic_load_n(&slot_q_->applied, __ATOMIC_ACQUIRE);
  const uint32_t used = head - applied;
  return used >= slot_q_->cap ? 0 : size_t(slot_q_->cap - used);
}

// Publish slot-table changes into the mapped ring buffer; GPU0's compute stream drains them atomically right before
// plan_kernel so block 0 and token-encode blocks never see torn or inconsistent slot0/slot1 tables.
uint32_t HybridMoe::write_gpu_tables(const std::vector<std::pair<int32_t*, int32_t>>& writes) {
  if (!slot_q_) return 0;
  uint32_t head = __atomic_load_n(&slot_q_->head, __ATOMIC_RELAXED);
  if (writes.empty()) return head;
  const size_t n = score_.size();
  const uint32_t mask = slot_q_->cap - 1u;
  for (const auto& [ptr, val] : writes) {
    while (table_queue_free() == 0) {
      if (swap_stop_.load(std::memory_order_acquire)) return head;
      std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    uint32_t table = 0u, idx = 0u;
    if (ptr >= slot0_dev_ && ptr < slot0_dev_ + n) {
      table = 0u;
      idx = uint32_t(ptr - slot0_dev_);
    } else if (slot1_dev_ && ptr >= slot1_dev_ && ptr < slot1_dev_ + n) {
      table = 1u;
      idx = uint32_t(ptr - slot1_dev_);
    } else {
      throw std::runtime_error("blaze swap: table write target outside slot0/slot1 tables");
    }
    slot_q_->entries[head & mask] = {table, idx, val};
    ++head;
  }
  __atomic_store_n(&slot_q_->head, head, __ATOMIC_RELEASE);
  return head;
}

void HybridMoe::recycle(bool force) {
  const uint32_t now = layer_calls();
  const uint32_t applied_now = slot_q_ ? __atomic_load_n(&slot_q_->applied, __ATOMIC_ACQUIRE) : 0;
  const int E = num_experts();
  size_t keep = 0;
  for (PendingSlot& p : pending_) {
    if (!force) {
      if (!p.applied) {
        if (int32_t(applied_now - p.target_head) >= 0) {
          p.applied = true;
          p.ready = now + kEpochCalls;
        }
        pending_[keep++] = p;
        continue;
      }
      if (int32_t(now - p.ready) < 0) {
        pending_[keep++] = p;
        continue;
      }
    }
    if (p.clear_record >= 0 && host_records_[size_t(p.clear_record)] == ram_slot(p.slot)) {
      host_records_[size_t(p.clear_record)] = nullptr;
      cpu_->set_record(int(p.clear_record / E), int(p.clear_record % E), nullptr);
    }
    free_[int(p.tier)].push_back(p.slot);
  }
  pending_.resize(keep);
}

// Hot RAM experts take the GPU slots of the coldest GPU experts, which move to RAM. All moves of a round run at
// once: per GPU, promotions on one stream (host -> device copy engine); the evicted experts get their RAM copies
// either on another stream (device -> host, demote=pcie) or from the SSD pool (demote=ssd, completed in later rounds;
// until then they keep serving from VRAM).
void HybridMoe::swap_gpu_ram(int max_moves, double hysteresis, double min_gain) {
  if (capacity_[0] + capacity_[1] == 0 || capacity_[2] == 0 || max_moves <= 0) return;
  if (table_queue_free() < size_t(2 * max_moves) + BLZ_SLOT_QUEUE_CAP / 2) return;
  const int E = num_experts();
  size_t e_begin = 0, e_end = 0;
  active_expert_range(e_begin, e_end);
  const bool has_gpu1 = capacity_[1] > 0;
  const bool via_ssd = cfg_.swap.demote == "ssd";
  if (via_ssd) {
    const size_t max_inflight = size_t(std::max(1, 2 * cfg_.swap.max_moves));
    if (ssd_inflight_.size() >= max_inflight) return;
    max_moves = int(std::min<size_t>(size_t(max_moves), max_inflight - ssd_inflight_.size()));
  }
  std::vector<size_t> hot, cold;
  for (size_t i = e_begin; i < e_end; ++i) {
    if (loading_[i]) continue;
    const Tier t = placement_.tier[i];
    if (t == Tier::kRam) hot.push_back(i);
    // Strict 3-tier hierarchy when GPU1 is active: RAM swaps only with GPU1; GPU0 receives only the
    // hottest GPU1 experts via swap_gpu0_gpu1 (eliminates RAM -> GPU0 -> GPU1 ping-pong churn).
    else if (!layer_resident_[i / E] &&
             (has_gpu1 ? (t == Tier::kGpu1) : (t == Tier::kGpu0 && placement_.slot[i] < capacity_[0])))
      cold.push_back(i);
  }
  select(hot, score_, size_t(max_moves), true, cfg_.rank_experts);
  select(cold, score_, size_t(max_moves), false, cfg_.rank_experts);
  struct Move {
    size_t a, b;
    Tier gt;
    int g_new, r_new, r_old, g_old;
  };
  std::vector<Move> moves;
  for (size_t k = 0; k < std::min(hot.size(), cold.size()); ++k) {
    const size_t a = hot[k], b = cold[k];
    if (!(score_[a] > score_[b] * (1.0 + hysteresis) + min_gain)) break;
    const Tier gt = placement_.tier[b];
    std::vector<int>& gfree = free_[int(gt)];
    if (gfree.empty() || free_[2].empty()) break;
    moves.push_back({a, b, gt, gfree.back(), free_[2].back(), placement_.slot[a], placement_.slot[b]});
    gfree.pop_back(), free_[2].pop_back();
  }
  if (moves.empty()) return;
  for (int d = 0; d < 2; ++d) {
    const Tier gt = d == 0 ? Tier::kGpu0 : Tier::kGpu1;
    bool any = false;
    for (const Move& m : moves) any |= m.gt == gt;
    if (!any) continue;
    check(cudaSetDevice(d == 0 ? cfg_.gpu0 : cfg_.gpu1), "set device");
    for (const Move& m : moves) {
      if (m.gt != gt) continue;
      check(cudaMemcpyAsync(gpu_slot(gt, m.g_new), ram_slot(m.r_old), stride_, cudaMemcpyHostToDevice,
                            swap_stream_[d]),
            "promote");
      if (!via_ssd)
        check(cudaMemcpyAsync(ram_slot(m.r_new), gpu_slot(gt, m.g_old), stride_, cudaMemcpyDeviceToHost,
                              d2h_stream_[d]),
              "demote");
    }
  }
  for (int d = 0; d < 2; ++d) {
    if (!swap_stream_[d]) continue;
    check(cudaSetDevice(d == 0 ? cfg_.gpu0 : cfg_.gpu1), "set device");
    check(cudaStreamSynchronize(swap_stream_[d]), "promote");
    check(cudaStreamSynchronize(d2h_stream_[d]), "demote");
  }
  check(cudaSetDevice(cfg_.gpu0), "set gpu0");
  std::vector<std::pair<int32_t*, int32_t>> writes;
  std::vector<SsdLoad*> queued;
  for (const Move& m : moves) {
    int32_t* table = m.gt == Tier::kGpu0 ? slot0_dev_ : slot1_dev_;
    writes.push_back({table + m.a, m.g_new});
    if (via_ssd) {
      auto load = std::make_unique<SsdLoad>();
      load->expert = m.b, load->slot = m.r_new, load->demote = true, load->from_tier = m.gt, load->from_slot = m.g_old;
      loading_[m.b] = 1;
      queued.push_back(load.get());
      ssd_inflight_.push_back(std::move(load));
    } else {
      // The evicted expert's RAM record is valid before any plan can route it to the CPU.
      host_records_[m.b] = ram_slot(m.r_new);
      cpu_->set_record(int(m.b / E), int(m.b % E), host_records_[m.b]);
      writes.push_back({table + m.b, -1});
    }
  }
  const uint32_t target_head = write_gpu_tables(writes);
  for (const Move& m : moves) {
    placement_.tier[m.a] = m.gt, placement_.slot[m.a] = m.g_new;
    pending_.push_back({Tier::kRam, m.r_old, 0, int64_t(m.a), target_head, false});
    if (!via_ssd) {
      placement_.tier[m.b] = Tier::kRam, placement_.slot[m.b] = m.r_new;
      pending_.push_back({m.gt, m.g_old, 0, -1, target_head, false});
    }
  }
  if (!queued.empty()) {
    {
      std::lock_guard<std::mutex> lock(ssd_mu_);
      for (SsdLoad* l : queued) ssd_queue_.push_back(l);
    }
    ssd_cv_.notify_all();
  }
  stat_moves_gpu_.fetch_add(uint64_t(moves.size()), std::memory_order_relaxed);
}

// Promote the hottest GPU1 experts onto local GPU0 (0-latency VRAM, no PCIe mailbox hop) while moving GPU0's coldest
// non-pinned experts to GPU1. Two-phase table updates guarantee both experts remain in VRAM throughout the switch.
void HybridMoe::swap_gpu0_gpu1(int max_moves, double hysteresis, double min_gain) {
  if (cfg_.gpu1 < 0 || capacity_[0] == 0 || capacity_[1] == 0 || max_moves <= 0) return;
  if (table_queue_free() < size_t(4 * max_moves) + BLZ_SLOT_QUEUE_CAP / 2) return;
  const int E = num_experts();
  size_t e_begin = 0, e_end = 0;
  active_expert_range(e_begin, e_end);
  std::vector<size_t> hot1, cold0;
  for (size_t i = e_begin; i < e_end; ++i) {
    if (loading_[i]) continue;
    const Tier t = placement_.tier[i];
    if (t == Tier::kGpu1) hot1.push_back(i);
    else if (t == Tier::kGpu0 && !layer_resident_[i / E] && placement_.slot[i] < capacity_[0]) cold0.push_back(i);
  }
  select(hot1, score_, size_t(max_moves), true, cfg_.rank_experts);
  select(cold0, score_, size_t(max_moves), false, cfg_.rank_experts);
  struct Move {
    size_t a, b;
    int g0_new, g1_new, g1_old, g0_old;
  };
  std::vector<Move> moves;
  const double margin = 1.0 + 2.0 * hysteresis;
  for (size_t k = 0; k < std::min(hot1.size(), cold0.size()); ++k) {
    const size_t a = hot1[k], b = cold0[k];
    if (!(score_[a] > score_[b] * margin + min_gain)) break;
    if (free_[0].empty() || free_[1].empty()) break;
    moves.push_back({a, b, free_[0].back(), free_[1].back(), placement_.slot[a], placement_.slot[b]});
    free_[0].pop_back(), free_[1].pop_back();
  }
  if (moves.empty()) return;
  for (const Move& m : moves) {
    check(cudaMemcpyPeerAsync(gpu_slot(Tier::kGpu0, m.g0_new), cfg_.gpu0, gpu_slot(Tier::kGpu1, m.g1_old), cfg_.gpu1,
                              stride_, swap_stream_[0]),
          "gpu1->gpu0 promote");
    check(cudaMemcpyPeerAsync(gpu_slot(Tier::kGpu1, m.g1_new), cfg_.gpu1, gpu_slot(Tier::kGpu0, m.g0_old), cfg_.gpu0,
                              stride_, swap_stream_[1]),
          "gpu0->gpu1 demote");
  }
  for (int d = 0; d < 2; ++d) {
    check(cudaSetDevice(d == 0 ? cfg_.gpu0 : cfg_.gpu1), "set device");
    check(cudaStreamSynchronize(swap_stream_[d]), "gpu0<->gpu1 sync");
  }
  check(cudaSetDevice(cfg_.gpu0), "set gpu0");
  // Publish new slots and clear old slots in one atomic in-stream batch applied before the next plan_kernel.
  std::vector<std::pair<int32_t*, int32_t>> writes;
  writes.reserve(moves.size() * 4);
  for (const Move& m : moves) {
    writes.push_back({slot0_dev_ + m.a, m.g0_new});
    writes.push_back({slot1_dev_ + m.b, m.g1_new});
    writes.push_back({slot1_dev_ + m.a, -1});
    writes.push_back({slot0_dev_ + m.b, -1});
  }
  const uint32_t target_head = write_gpu_tables(writes);
  for (const Move& m : moves) {
    placement_.tier[m.a] = Tier::kGpu0, placement_.slot[m.a] = m.g0_new;
    placement_.tier[m.b] = Tier::kGpu1, placement_.slot[m.b] = m.g1_new;
    pending_.push_back({Tier::kGpu1, m.g1_old, 0, -1, target_head, false});
    pending_.push_back({Tier::kGpu0, m.g0_old, 0, -1, target_head, false});
  }
  stat_moves_gpu_.fetch_add(uint64_t(moves.size()), std::memory_order_relaxed);
}

// Hot SSD experts are read into RAM by the SSD pool, asynchronously to the rounds; the coldest RAM experts fall back
// to SSD at once (the checkpoint always has them), their slots reused after the epoch.
void HybridMoe::swap_ram_ssd(int max_moves) {
  if (capacity_[2] == 0 || max_moves <= 0) return;
  if (table_queue_free() < size_t(max_moves) + BLZ_SLOT_QUEUE_CAP / 2) return;
  const int E = num_experts();
  size_t e_begin = 0, e_end = 0;
  active_expert_range(e_begin, e_end);
  const size_t max_inflight = size_t(std::max(1, 2 * cfg_.swap.max_moves));
  if (ssd_inflight_.size() >= max_inflight) return;
  max_moves = int(std::min<size_t>(size_t(max_moves), max_inflight - ssd_inflight_.size()));
  std::vector<size_t> hot, cold;
  // Restrict to owned active layers so disabled MTP or non-owned PP layers can never evict live RAM experts.
  for (size_t i = e_begin; i < e_end; ++i) {
    const Tier t = placement_.tier[i];
    if (t == Tier::kSsd && !loading_[i]) hot.push_back(i);
    else if (t == Tier::kRam) cold.push_back(i);
  }
  select(hot, score_long_, size_t(max_moves), true, cfg_.rank_experts);
  select(cold, score_long_, size_t(max_moves), false, cfg_.rank_experts);
  std::vector<SsdLoad*> queued;
  std::vector<std::pair<int32_t*, int32_t>> writes;
  std::vector<int> evicted_ram_slots;
  for (size_t k = 0; k < std::min(hot.size(), cold.size()); ++k) {
    const size_t a = hot[k], b = cold[k];
    if (!(score_long_[a] > score_long_[b] * (1.0 + cfg_.swap.hysteresis) + kMinGain)) break;
    if (free_[2].empty()) break;
    auto load = std::make_unique<SsdLoad>();
    load->expert = a;
    load->slot = free_[2].back();
    free_[2].pop_back();
    loading_[a] = 1;
    queued.push_back(load.get());
    ssd_inflight_.push_back(std::move(load));
    const int r_old = placement_.slot[b];
    host_records_[b] = nullptr;
    cpu_->set_record(int(b / E), int(b % E), nullptr);
    placement_.tier[b] = Tier::kSsd, placement_.slot[b] = -1;
    writes.push_back({slot0_dev_ + b, kSlotSsd});
    evicted_ram_slots.push_back(r_old);
  }
  if (queued.empty()) return;
  const uint32_t target_head = write_gpu_tables(writes);
  for (int r_old : evicted_ram_slots) pending_.push_back({Tier::kRam, r_old, 0, -1, target_head, false});
  {
    std::lock_guard<std::mutex> lock(ssd_mu_);
    for (SsdLoad* l : queued) ssd_queue_.push_back(l);
  }
  ssd_cv_.notify_all();
}

// Publish the SSD reads that completed since the last round: promotions from SSD become RAM experts; experts evicted
// from VRAM switch to their new RAM copy, and their GPU slots are reused after the epoch.
void HybridMoe::finish_ssd_loads() {
  const int E = num_experts();
  size_t keep = 0;
  std::vector<std::pair<int32_t*, int32_t>> writes;
  std::vector<PendingSlot> freed;
  for (auto& up : ssd_inflight_) {
    SsdLoad& l = *up;
    const int state = l.state.load(std::memory_order_acquire);
    if (state == 0) {
      ssd_inflight_[keep++] = std::move(up);
      continue;
    }
    loading_[l.expert] = 0;
    if (state == 2) {
      log("blaze swap: %s", l.error.c_str());
      free_[2].push_back(l.slot);
      if (l.demote) {
        // the expert leaves VRAM all the same, to the SSD tier (the checkpoint always has it): kept in VRAM, it would
        // hold the spare slot its replacement took, and every failure would leave one spare fewer for the swaps
        host_records_[l.expert] = nullptr;
        cpu_->set_record(int(l.expert / E), int(l.expert % E), nullptr);
        placement_.tier[l.expert] = Tier::kSsd, placement_.slot[l.expert] = -1;
        if (l.from_tier == Tier::kGpu1) writes.push_back({slot1_dev_ + l.expert, -1});
        writes.push_back({slot0_dev_ + l.expert, kSlotSsd});
        freed.push_back({l.from_tier, l.from_slot, 0, -1});
      }
      continue;
    }
    host_records_[l.expert] = ram_slot(l.slot);
    cpu_->set_record(int(l.expert / E), int(l.expert % E), host_records_[l.expert]);
    placement_.tier[l.expert] = Tier::kRam, placement_.slot[l.expert] = l.slot;
    if (l.demote) {
      writes.push_back({(l.from_tier == Tier::kGpu0 ? slot0_dev_ : slot1_dev_) + l.expert, -1});
      freed.push_back({l.from_tier, l.from_slot, 0, -1});
    } else {
      writes.push_back({slot0_dev_ + l.expert, -1});  // SSD -> RAM: no longer marked as SSD tier
      stat_moves_ram_.fetch_add(1, std::memory_order_relaxed);
    }
  }
  ssd_inflight_.resize(keep);
  if (writes.empty()) return;
  const uint32_t target_head = write_gpu_tables(writes);
  for (PendingSlot& p : freed) {
    p.ready = 0;
    p.target_head = target_head;
    p.applied = false;
    pending_.push_back(p);
  }
}

void HybridMoe::ssd_worker() {
  const int E = num_experts();
  for (;;) {
    SsdLoad* l;
    {
      std::unique_lock<std::mutex> lock(ssd_mu_);
      ssd_cv_.wait(lock, [&] { return ssd_stop_ || !ssd_queue_.empty(); });
      if (ssd_stop_) return;
      l = ssd_queue_.front();
      ssd_queue_.pop_front();
    }
    try {
      store_->read(int(l->expert / E), int(l->expert % E), ram_slot(l->slot), cfg_.ssd_direct);
      l->state.store(1, std::memory_order_release);
    } catch (const std::exception& e) {
      l->error = e.what();
      l->state.store(2, std::memory_order_release);
    }
  }
}

// One round: snapshot the route counters, decay and add to the scores, then move. False when nothing was routed.
bool HybridMoe::swap_round(std::vector<uint32_t>& delta) {
  // Never drain or contend with active wide prefill passes; wait until the prefill burst settles.
  const int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                             std::chrono::steady_clock::now().time_since_epoch())
                             .count();
  const int64_t last_w = last_wide_ns_.load(std::memory_order_relaxed);
  if (wide_inflight_.load(std::memory_order_relaxed) > 0 || (last_w > 0 && now_ns - last_w < 40'000'000LL)) {
    stat_skipped_rounds_.fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  const size_t n = score_.size();
  check(cudaMemcpyAsync(heat_host_, heat_dev_, n * 4, cudaMemcpyDeviceToHost, swap_stream_[0]), "heat snapshot");
  check(cudaStreamSynchronize(swap_stream_[0]), "heat snapshot");
  std::lock_guard<std::mutex> lock(swap_mu_);  // wide passes read placement and slots
  sync_wide_locked();
  uint64_t routes = 0;
  const bool prefill = prefill_routes_.size() == n;
  for (size_t i = 0; i < n; ++i) {
    delta[i] = heat_host_[i] - heat_last_[i];
    heat_last_[i] = heat_host_[i];
    if (prefill && prefill_routes_[i]) {
      // Bound prefill burst heat per round so an 8K prefill pre-warms topic experts without drowning out
      // unique-item decode utility scores.
      const double pw = std::min(double(prefill_routes_[i]) * cfg_.swap.prefill_weight, 12.0);
      delta[i] += uint32_t(pw + 0.5);
      prefill_routes_[i] = 0;
    }
    routes += delta[i];
  }
  recycle(false);
  finish_ssd_loads();
  if (routes == 0) return false;
  size_t e_begin = 0, e_end = 0;
  active_expert_range(e_begin, e_end);
  const size_t active_n = e_end - e_begin;
  const int active_layers = std::max(1, int(active_n / size_t(std::max(1, num_experts()))));
  const double vram_frac = active_n > 0 ? double(capacity_[0] + capacity_[1]) / double(active_n) : 1.0;
  const double miss_frac = std::clamp(1.0 - vram_frac, 0.0, 1.0);
  // Coverage-adaptive stability: smooth the score window and cap per-round RAM<->GPU1 PCIe bursts so
  // tail noise cannot churn VRAM, while keeping GPU1->GPU0 P2P promotions responsive (no host traffic).
  const double eff_halflife = cfg_.swap.halflife_tokens * (1.0 + 2.0 * miss_frac);
  const double eff_hyst = cfg_.swap.hysteresis + 0.25 * miss_frac;
  const double eff_min_gain = kMinGain + 2.2 * miss_frac;
  const double gpu01_min_gain = kMinGain + 1.0 * miss_frac;
  const int ram_moves = miss_frac > 0.35
                            ? std::min(cfg_.swap.max_moves, std::max(2, cfg_.swap.max_moves / 2))
                            : cfg_.swap.max_moves;
  const int gpu01_moves = std::min(cfg_.swap.max_moves, std::max(2, cfg_.swap.max_moves / 4));

  const double tokens = double(routes) / (double(active_layers) * cfg_.topk);
  const double decay = std::exp2(-tokens / std::max(1.0, eff_halflife));
  const double decay_long = std::exp2(-tokens / std::max(1.0, cfg_.swap.halflife_ssd_tokens));

  // Utility weighting: measure real per-layer exposed GPU0->CPU stall time from the mailbox (zero sync)
  // so layers whose CPU experts actually delay combine (including sequential unoverlapped MTP draft layers)
  // earn proportionally higher VRAM placement priority than layers whose CPU work is fully hidden behind GPU.
  const int L = num_layers(), E = num_experts();
  const int main_layers = store_->main_layers();
  double mean_wait_us = 0.0;
  int wait_layers = 0;
  if (mail_) {
    const auto* ws = &reinterpret_cast<const blz_mail_header*>(mail_)->wait_stats;
    for (int l = 0; l < std::min(L, BLZ_MAIL_WAIT_LAYERS); ++l) {
      const uint64_t cur_ns = __atomic_load_n(&ws->layer_cpu_wait_ns[l], __ATOMIC_RELAXED);
      const uint32_t cur_c = __atomic_load_n(&ws->layer_calls[l], __ATOMIC_RELAXED);
      const uint64_t dns = cur_ns - layer_wait_last_ns_[l];
      const uint32_t dc = cur_c - layer_calls_last_[l];
      layer_wait_last_ns_[l] = cur_ns;
      layer_calls_last_[l] = cur_c;
      if (dc > 0) {
        const double sample_us = double(dns) / (1e3 * double(dc));
        layer_wait_us_[l] = layer_wait_us_[l] > 0.0 ? (0.8 * layer_wait_us_[l] + 0.2 * sample_us) : sample_us;
      }
      if (layer_wait_us_[l] > 0.0) {
        mean_wait_us += layer_wait_us_[l];
        ++wait_layers;
      }
    }
    if (wait_layers > 0) mean_wait_us /= double(wait_layers);
  }
  std::vector<double> layer_weight(size_t(L), 1.0);
  for (int l = 0; l < L; ++l) {
    const bool has_wait = l < BLZ_MAIL_WAIT_LAYERS && layer_calls_last_[l] > 0;
    const double lw = has_wait ? layer_wait_us_[l] : mean_wait_us;
    double w_layer = 1.0;
    if (mean_wait_us > 5.0 && has_wait) {
      // Gently damped feedback: hidden layers stay near 0.90x (zero ping-pong eviction), while layers with
      // heavy exposed GPU0->CPU stalls rise up to 1.8x to pull their hot experts into VRAM.
      w_layer = std::clamp(0.90 + 0.35 * (lw / mean_wait_us), 0.90, 1.8);
    }
    if (l >= main_layers) {
      // Sequential draft/MTP layers run with ncols=1 and zero batch amortization: prioritize their hot core
      // without letting cold MTP tail experts crowd out hot main-layer experts when VRAM slots are tight.
      const double mtp_cap = vram_frac < 0.5 ? 2.6 : 3.5;
      const double mtp_w = mean_wait_us > 5.0 ? (1.8 + 0.4 * (lw / std::max(mean_wait_us, 20.0))) : 2.2;
      w_layer = std::clamp(std::max(w_layer, mtp_w), 1.8, mtp_cap);
    }
    layer_weight[size_t(l)] = w_layer;
  }

  uint64_t per_tier[4] = {0, 0, 0, 0};
  for (size_t i = e_begin; i < e_end; ++i) {
    const int l = int(i / size_t(E));
    const double raw = double(delta[i]);
    const double util = layer_weight[size_t(l)] * raw;
    score_[i] = score_[i] * decay + util;
    score_long_[i] = score_long_[i] * decay_long + (l >= main_layers ? 3.0 * raw : raw);
    per_tier[int(placement_.tier[i])] += delta[i];
  }
  for (int t = 0; t < 4; ++t) stat_routes_[t].fetch_add(per_tier[t], std::memory_order_relaxed);
  // GPU promotions first: they remove CPU work, and SSD reads would otherwise take every spare RAM slot.
  swap_gpu_ram(ram_moves, eff_hyst, eff_min_gain);
  if ((++swap_rounds_ & 1) == 0) {
    swap_gpu0_gpu1(gpu01_moves, eff_hyst, gpu01_min_gain);
  }
  swap_ram_ssd(cfg_.swap.max_moves);
  return true;
}

void HybridMoe::swap_loop() {
  using clock = std::chrono::steady_clock;
  std::vector<uint32_t> delta(score_.size());
  auto next_save = clock::now() + std::chrono::seconds(cfg_.swap.save_period_s);
  auto last_log = clock::now();
  HybridStats logged = stats();
  uint64_t logged_cpu[6] = {cpu_->served(), cpu_->items(), cpu_->busy_ns(),
                            cpu_->routes(), cpu_->narrow_calls(), cpu_->ncols_hist(0)};
  uint64_t logged_skipped = stat_skipped_rounds_.load(std::memory_order_relaxed);
  blz_mail_wait_stats logged_wait{};
  if (mail_) {
    const auto* ws = &reinterpret_cast<const blz_mail_header*>(mail_)->wait_stats;
    logged_wait.hidden = __atomic_load_n(&ws->hidden, __ATOMIC_RELAXED);
    logged_wait.waits = __atomic_load_n(&ws->waits, __ATOMIC_RELAXED);
    logged_wait.cpu_late = __atomic_load_n(&ws->cpu_late, __ATOMIC_RELAXED);
    logged_wait.gpu1_late = __atomic_load_n(&ws->gpu1_late, __ATOMIC_RELAXED);
    logged_wait.wait_total_ns = __atomic_load_n(&ws->wait_total_ns, __ATOMIC_RELAXED);
    logged_wait.cpu_wait_ns = __atomic_load_n(&ws->cpu_wait_ns, __ATOMIC_RELAXED);
    logged_wait.gpu1_wait_ns = __atomic_load_n(&ws->gpu1_wait_ns, __ATOMIC_RELAXED);
  }
  bool unsaved = false;
  size_t e_begin = 0, e_end = 0;
  active_expert_range(e_begin, e_end);
  const size_t active_n = e_end - e_begin;
  const int active_layers = std::max(1, int(active_n / size_t(std::max(1, num_experts()))));
  const double vram_frac = active_n > 0 ? double(capacity_[0] + capacity_[1]) / double(active_n) : 1.0;
  const double miss_frac = std::clamp(1.0 - vram_frac, 0.0, 1.0);
  const int period_ms = (cfg_.swap.period_ms >= 50 && miss_frac > 0.35)
                            ? int(std::lround(cfg_.swap.period_ms * (1.0 + 2.0 * miss_frac)))
                            : cfg_.swap.period_ms;
  try {
    // The host's model captures CUDA graphs in global mode; this thread's copies must not invalidate them.
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    check(cudaThreadExchangeStreamCaptureMode(&mode), "capture mode");
    check(cudaSetDevice(cfg_.gpu0), "set gpu0");
    while (!swap_stop_.load(std::memory_order_acquire)) {
      std::this_thread::sleep_for(std::chrono::milliseconds(period_ms));
      unsaved |= swap_round(delta);
      const auto now = clock::now();
      if (unsaved && now >= next_save) {
        save_profile();
        unsaved = false;
        next_save = now + std::chrono::seconds(cfg_.swap.save_period_s);
      }
      if (cfg_.swap.log_period_s > 0 && now - last_log >= std::chrono::seconds(cfg_.swap.log_period_s)) {
        const HybridStats st = stats();
        uint64_t d[4], total = 0;
        for (int t = 0; t < 4; ++t) total += d[t] = st.routes[t] - logged.routes[t];
        const uint64_t cur_cpu[6] = {cpu_->served(), cpu_->items(), cpu_->busy_ns(),
                                     cpu_->routes(), cpu_->narrow_calls(), cpu_->ncols_hist(0)};
        const uint64_t cur_skipped = stat_skipped_rounds_.load(std::memory_order_relaxed);
        blz_mail_wait_stats cur_wait{};
        if (mail_) {
          const auto* ws = &reinterpret_cast<const blz_mail_header*>(mail_)->wait_stats;
          cur_wait.hidden = __atomic_load_n(&ws->hidden, __ATOMIC_RELAXED);
          cur_wait.waits = __atomic_load_n(&ws->waits, __ATOMIC_RELAXED);
          cur_wait.cpu_late = __atomic_load_n(&ws->cpu_late, __ATOMIC_RELAXED);
          cur_wait.gpu1_late = __atomic_load_n(&ws->gpu1_late, __ATOMIC_RELAXED);
          cur_wait.wait_total_ns = __atomic_load_n(&ws->wait_total_ns, __ATOMIC_RELAXED);
          cur_wait.cpu_wait_ns = __atomic_load_n(&ws->cpu_wait_ns, __ATOMIC_RELAXED);
          cur_wait.gpu1_wait_ns = __atomic_load_n(&ws->gpu1_wait_ns, __ATOMIC_RELAXED);
        }
        if (total > 0) {
          const double sec = std::chrono::duration<double>(now - last_log).count();
          const uint64_t jobs = cur_cpu[0] - logged_cpu[0];
          const uint64_t items = cur_cpu[1] - logged_cpu[1];
          const uint64_t busy = cur_cpu[2] - logged_cpu[2];
          const uint64_t cpu_routes = cur_cpu[3] - logged_cpu[3];
          const uint64_t ncalls = cur_cpu[4] - logged_cpu[4];
          const uint64_t ncol1 = cur_cpu[5] - logged_cpu[5];
          const uint64_t d_skipped = cur_skipped - logged_skipped;
          const double vram = 100.0 * (d[0] + d[1]) / total;
          const double reuse = items ? double(cpu_routes) / double(items) : 0.0;
          const double ncol1_pct = items ? 100.0 * double(ncol1) / double(items) : 0.0;
          const double ddr_gbs = busy > 0 ? (double(items) * double(stride_)) / double(busy) : 0.0;
          char ssd[48] = "";
          if (st.resident[3] > 0) std::snprintf(ssd, sizeof(ssd), ", SSD %.2f%%", 100.0 * d[3] / total);
          char wait_buf[128] = "";
          const uint64_t d_hid = cur_wait.hidden - logged_wait.hidden;
          const uint64_t d_wt = cur_wait.waits - logged_wait.waits;
          const uint64_t d_all = d_hid + d_wt;
          if (d_all > 0) {
            const uint64_t d_tot_ns = cur_wait.wait_total_ns - logged_wait.wait_total_ns;
            const uint64_t d_cpu_ns = cur_wait.cpu_wait_ns - logged_wait.cpu_wait_ns;
            const uint64_t d_g1_ns = cur_wait.gpu1_wait_ns - logged_wait.gpu1_wait_ns;
            std::snprintf(wait_buf, sizeof(wait_buf),
                          ", wait %.0f us (hidden %.0f%%, cpu %.0f us, gpu1 %.0f us)",
                          d_tot_ns / 1e3 / double(d_all), 100.0 * double(d_hid) / double(d_all),
                          d_cpu_ns / 1e3 / double(d_all), d_g1_ns / 1e3 / double(d_all));
          }
          char skip_buf[48] = "";
          if (d_skipped > 0) std::snprintf(skip_buf, sizeof(skip_buf), ", skipped %llu", (unsigned long long)d_skipped);
          log("blaze experts: %.0f tok in %.0f s, VRAM hits %.1f%% (GPU0 %.1f%%, GPU1 %.1f%%), CPU %.1f%%%s "
              "(items/job %.2f, items/call %.2f, reuse %.2fx, ncol1 %.0f%%, %.0f us, %.1f GB/s)%s, swaps %llu%s",
              double(total) / (double(active_layers) * cfg_.topk), sec, vram, 100.0 * d[0] / total,
              100.0 * d[1] / total, 100.0 * (d[2] + d[3]) / total, ssd, jobs ? double(items) / double(jobs) : 0.0,
              ncalls ? double(items) / double(ncalls) : 0.0, reuse, ncol1_pct, jobs ? busy / 1e3 / double(jobs) : 0.0,
              ddr_gbs, wait_buf,
              (unsigned long long)(st.moves_gpu - logged.moves_gpu + st.moves_ram - logged.moves_ram), skip_buf);
        }
        logged = st;
        for (int k = 0; k < 6; ++k) logged_cpu[k] = cur_cpu[k];
        logged_skipped = cur_skipped;
        logged_wait = cur_wait;
        last_log = now;
      }
    }
  } catch (const std::exception& e) {
    log("blaze swap: %s; swap engine stopped", e.what());
  }
}

}  // namespace blaze
