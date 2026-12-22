#include "blaze/store.h"

#include "blaze/repack.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cmath>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <thread>

namespace blaze {

namespace {

// Per-expert NVFP4 tensor names of the two common exporters (value = e2m1 * e4m3 * multiplier):
//   compressed-tensors (llm-compressor): <p>.weight_packed, <p>.weight_scale, <p>.weight_global_scale; m = 1 / global
//   ModelOpt:                            <p>.weight (U8),   <p>.weight_scale, <p>.weight_scale_2;      m = scale_2
struct Format {
  const char* codes;
  const char* scales;
  const char* global;
  bool reciprocal;
};
constexpr Format kFormats[] = {{"weight_packed", "weight_scale", "weight_global_scale", true},
                               {"weight", "weight_scale", "weight_scale_2", false}};

}  // namespace

ExpertStore::ExpertStore(const std::string& model_dir, const std::string& prefix_hint, size_t chunk_bytes,
                         const std::string& extra_dir)
    : st_(std::make_unique<SafetensorsDir>(model_dir)) {
  const bool v2 = st_->find("blaze.rg16_v2.records") != nullptr;
  const std::string version = v2 ? "blaze.rg16_v2." : "blaze.rg16_v1.";
  if ((packed_ = st_->find(version + "records"))) {
    const auto& dims = packed_->shape;
    const auto& scales = st_->at(version + "multipliers");
    const auto& geometry = st_->at(version + "geometry");
    if (!extra_dir.empty() || packed_->dtype != "U8" || dims.size() != 3 ||
        dims[0] <= 0 || dims[0] > std::numeric_limits<int>::max() ||
        dims[1] <= 0 || dims[1] > std::numeric_limits<int>::max() ||
        scales.dtype != "F32" || scales.shape != std::vector<int64_t>{dims[0], dims[1], 3} ||
        geometry.dtype != "I32" || geometry.shape != std::vector<int64_t>{v2 ? 6 + dims[0] : 2})
      throw std::runtime_error("blaze: invalid rg16 expert store");
    std::vector<int32_t> dimensions(geometry.shape[0]);
    if (geometry.bytes() != dimensions.size() * sizeof(int32_t))
      throw std::runtime_error("blaze: invalid rg16 geometry bytes");
    st_->read(geometry, dimensions.data(), geometry.bytes());
    layers_ = main_layers_ = int(dims[0]);
    geo_ = {dimensions[0], dimensions[1]};
    if (v2) {
      main_layers_ = dimensions[5];
      if (dimensions[2] != 1 || dimensions[3] != 1 || main_layers_ <= 0 || main_layers_ > layers_)
        throw std::runtime_error("blaze: unsupported rg16 layout or activation");
      geo_.layout = expert::Layout::UpDown;
      std::memcpy(&geo_.relu2_cap, &dimensions[4], sizeof(float));
      for (int l = 0; l < layers_; ++l) {
        if (dimensions[6+l] < 0 || (l && l != main_layers_ && dimensions[6+l] <= dimensions[5+l]))
          throw std::runtime_error("blaze: invalid rg16 source order");
      }
    }
    if (!geo_.valid() || geo_.inter > std::numeric_limits<int>::max() / 2)
      throw std::runtime_error("blaze: invalid rg16 expert geometry");
    experts_ = int(dims[1]);
    prefix_ = "rg16";
    init_geometry(chunk_bytes);
    const size_t n = size_t(layers_) * experts_;
    if (dims[2] != int64_t(stride_) || packed_->bytes() % stride_ != 0 || packed_->bytes() / stride_ != n ||
        scales.bytes() % (3 * sizeof(float)) != 0 || scales.bytes() / (3 * sizeof(float)) != n)
      throw std::runtime_error("blaze: invalid rg16 expert record length");
    mult_.resize(n * 3);
    st_->read(scales, mult_.data(), scales.bytes());
    for (size_t j = 0; j < mult_.size(); ++j) {
      const float m = mult_[j];
      if (!std::isfinite(m) || m < 0 || (v2 && (m == 0 || (j % 3 == 1 && m != 1))))
        throw std::runtime_error("blaze: invalid rg16 multiplier");
    }
    return;
  }
  // Find "<prefix>0.mlp.experts.0.gate_proj.<codes>" with U8 codes: the prefix of the decoder layers (the MTP block's
  // "mtp." layers are not served) and the exporter's naming.
  std::string prefix;
  const Format* fmt = nullptr;
  const std::string tail = "0.mlp.experts.0.gate_proj.";
  for (const auto& [name, t] : st_->tensors()) {
    const size_t at = name.find(tail);
    if (at == std::string::npos || t.dtype != "U8" || name.rfind("mtp.", 0) == 0) continue;
    const std::string p = name.substr(0, at), part = name.substr(at + tail.size());
    if (!prefix_hint.empty() && p != prefix_hint) continue;
    if (p.size() < 7 || p.compare(p.size() - 7, 7, "layers.") != 0) continue;
    for (const Format& f : kFormats)
      if (part == f.codes) prefix = p, fmt = &f;
    if (fmt) break;
  }
  if (!fmt) throw std::runtime_error("blaze: no NVFP4 routed experts (compressed-tensors or ModelOpt) in " + model_dir);
  auto name = [&](int l, int e, const char* proj, const char* part) {
    return prefix + std::to_string(l) + ".mlp.experts." + std::to_string(e) + "." + proj + "_proj." + part;
  };
  const auto* g0 = st_->find(name(0, 0, "gate", fmt->codes));
  const auto* d0 = st_->find(name(0, 0, "down", fmt->codes));
  if (!g0 || !d0 || g0->shape.size() != 2) throw std::runtime_error("blaze: unexpected expert tensors under " + prefix);
  const int I = int(g0->shape[0]), H = int(g0->shape[1] * 2);
  if (d0->shape.size() != 2 || d0->shape[0] != H || d0->shape[1] * 2 != I)
    throw std::runtime_error("blaze: down projection is not [H, I/2]");
  geo_ = {H, I};
  if (!geo_.valid()) throw std::runtime_error("blaze: expert geometry is not a multiple of 16");
  while (st_->find(name(0, experts_, "gate", fmt->codes))) ++experts_;
  while (st_->find(name(layers_, 0, "gate", fmt->codes))) ++layers_;
  main_layers_ = layers_;
  // the extra directory's MTP layers: ModelOpt or compressed-tensors names under "mtp.layers."
  const Format* xfmt = nullptr;
  int extra_layers = 0;
  auto xname = [&](int l, int e, const char* proj, const char* part) {
    return "mtp.layers." + std::to_string(l) + ".mlp.experts." + std::to_string(e) + "." + proj + "_proj." + part;
  };
  if (!extra_dir.empty()) {
    extra_ = std::make_unique<SafetensorsDir>(extra_dir);
    for (const Format& f : kFormats)
      if (const auto* t = extra_->find(xname(0, 0, "gate", f.codes)); t && t->dtype == "U8") xfmt = &f;
    if (!xfmt) throw std::runtime_error("blaze: no NVFP4 MTP experts (mtp.layers.0.mlp.experts.*) in " + extra_dir);
    const auto* xg = extra_->find(xname(0, 0, "gate", xfmt->codes));
    if (xg->shape != g0->shape) throw std::runtime_error("blaze: the MTP experts of " + extra_dir + " differ in shape");
    while (extra_->find(xname(extra_layers, 0, "gate", xfmt->codes))) ++extra_layers;
    if (extra_layers != 1)
      throw std::runtime_error("blaze: the MTP checkpoint " + extra_dir + " has " + std::to_string(extra_layers) +
                               " routed layers (one supported)");
    if (!extra_->find(xname(0, experts_ - 1, "gate", xfmt->codes)) || extra_->find(xname(0, experts_, "gate", xfmt->codes)))
      throw std::runtime_error("blaze: the MTP layer of " + extra_dir + " has another expert count");
    layers_ += extra_layers;
  }
  prefix_ = prefix;
  init_geometry(chunk_bytes);
  const size_t n = size_t(layers_) * experts_;
  mats_.resize(n * 3);
  mult_.resize(n * 3);
  const char* proj[3] = {"gate", "up", "down"};
  struct ScaleRead {
    const SafetensorsDir* dir;
    int file;
    uint64_t begin;
    size_t idx;
    bool reciprocal;
  };
  std::vector<ScaleRead> scales;
  scales.reserve(n * 3);
  for (int l = 0; l < layers_; ++l)
    for (int e = 0; e < experts_; ++e)
      for (int m = 0; m < 3; ++m) {
        const size_t i = (size_t(l) * experts_ + e) * 3 + m;
        const size_t rows = m == 2 ? H : I, k = m == 2 ? I : H;
        const bool x = l >= main_layers_;
        const SafetensorsDir* dir = x ? extra_.get() : st_.get();
        const Format* f = x ? xfmt : fmt;
        auto nm = [&](const char* part) { return x ? xname(l - main_layers_, e, proj[m], part) : name(l, e, proj[m], part); };
        Mat& mt = mats_[i];
        mt.dir = dir;
        mt.codes = &dir->at(nm(f->codes));
        mt.scales = &dir->at(nm(f->scales));
        if (mt.codes->bytes() != rows * k / 2 || mt.scales->bytes() != rows * k / 16 || mt.scales->dtype != "F8_E4M3")
          throw std::runtime_error("blaze: unexpected NVFP4 layout at " + nm(""));
        const auto& gs = dir->at(nm(f->global));
        if (gs.bytes() != 4) throw std::runtime_error("blaze: unexpected global scale size at " + nm(f->global));
        scales.push_back({dir, gs.file, gs.begin, i, f->reciprocal});
      }
  std::sort(scales.begin(), scales.end(), [](const ScaleRead& a, const ScaleRead& b) {
    if (a.dir != b.dir) return a.dir < b.dir;
    if (a.file != b.file) return a.file < b.file;
    return a.begin < b.begin;
  });
  SafetensorsDir::Bounce bounce;
  for (size_t s0 = 0; s0 < scales.size();) {
    size_t s1 = s0 + 1;
    uint64_t end = scales[s0].begin + 4;
    while (s1 < scales.size() && scales[s1].dir == scales[s0].dir && scales[s1].file == scales[s0].file &&
           scales[s1].begin >= end && scales[s1].begin - end <= (64ull << 10) &&
           scales[s1].begin + 4 - scales[s0].begin <= (4ull << 20)) {
      end = scales[s1].begin + 4;
      ++s1;
    }
    const uint8_t* buf =
        scales[s0].dir->read_file_span(scales[s0].file, scales[s0].begin, size_t(end - scales[s0].begin), bounce, false);
    for (size_t s = s0; s < s1; ++s) {
      float g = 0;
      std::memcpy(&g, buf + (scales[s].begin - scales[s0].begin), 4);
      if (!(g > 0)) throw std::runtime_error("blaze: bad global scale in checkpoint");
      mult_[scales[s].idx] = scales[s].reciprocal ? 1.0f / g : g;
    }
    s0 = s1;
  }
}

void ExpertStore::init_geometry(size_t chunk_bytes) {
  stride_ = (geo_.record_bytes() + 255) / 256 * 256;
  gu_chunk_groups_ = std::max<int>(1, int(chunk_bytes / (144 * size_t(geo_.gu_blocks()))));
  down_chunk_groups_ = std::max<int>(1, int(chunk_bytes / (144 * size_t(geo_.d_blocks()))));
  gu_chunks_ = (geo_.gu_groups() + gu_chunk_groups_ - 1) / gu_chunk_groups_;
  down_chunks_ = (geo_.d_groups() + down_chunk_groups_ - 1) / down_chunk_groups_;
}

void ExpertStore::read(int layer, int expert, void* dst, bool direct) const {
  auto* out = static_cast<uint8_t*>(dst);
  if (packed_) {
    thread_local SafetensorsDir::Bounce packed_bounce;
    const size_t at = (size_t(layer) * experts_ + expert) * stride_;
    std::memcpy(out, st_->read_range(*packed_, at, stride_, packed_bounce, direct), stride_);
    return;
  }
  std::memset(out + geo_.record_bytes(), 0, stride_ - geo_.record_bytes());
  const Mat* m = &mats_[(size_t(layer) * experts_ + expert) * 3];
  const int H = geo_.hidden, I = geo_.inter;
  thread_local SafetensorsDir::Bounce bounce[4];
  expert::PackSource gu_src{};
  gu_src.code_stride = size_t(H) / 2, gu_src.scale_stride = size_t(H) / 16;
  for (int k = 0; k < 2; ++k) {
    gu_src.codes[k] = m[k].dir->read_range(*m[k].codes, 0, m[k].codes->bytes(), bounce[2 * k], direct);
    gu_src.scales[k] = m[k].dir->read_range(*m[k].scales, 0, m[k].scales->bytes(), bounce[2 * k + 1], direct);
  }
  gu_src.row0 = 0, gu_src.interleaved = true;
  expert::pack_groups(gu_src, H, 0, geo_.gu_groups(), out);

  expert::PackSource d_src{};
  d_src.code_stride = size_t(I) / 2, d_src.scale_stride = size_t(I) / 16;
  d_src.codes[0] = d_src.codes[1] = m[2].dir->read_range(*m[2].codes, 0, m[2].codes->bytes(), bounce[0], direct);
  d_src.scales[0] = d_src.scales[1] = m[2].dir->read_range(*m[2].scales, 0, m[2].scales->bytes(), bounce[1], direct);
  d_src.row0 = 0, d_src.interleaved = false;
  expert::pack_groups(d_src, I, 0, geo_.d_groups(), out + geo_.gu_bytes());
}

void ExpertStore::stream_load(const std::function<bool(int layer, int expert)>& want,
                              const std::function<uint8_t*(int layer, int expert)>& acquire_dst,
                              const std::function<void(int layer, int expert, uint8_t* dst)>& on_complete,
                              int pack_threads, std::atomic<size_t>& done_bytes, size_t first, size_t end,
                              const std::function<bool(int layer, int expert)>& defer_scales) const {
  const size_t total_experts = size_t(layers_) * experts_;
  if (end > total_experts || first > end) throw std::invalid_argument("invalid expert load range");
  if (packed_) {
    constexpr size_t kWindowBytes = 32ull << 20;
    const size_t per_window = std::max<size_t>(1, kWindowBytes / stride_);
    SafetensorsDir::Bounce bounce;
    for (size_t i0 = first; i0 < end; i0 += per_window) {
      const size_t i1 = std::min(end, i0 + per_window);
      bool any = false;
      for (size_t i = i0; i < i1 && !any; ++i) any = want(int(i / experts_), int(i % experts_));
      if (!any) continue;
      const uint8_t* buf = st_->read_range(*packed_, i0 * stride_, (i1 - i0) * stride_, bounce, true);
      for (size_t i = i0; i < i1; ++i) {
        const int l = int(i / experts_), e = int(i % experts_);
        if (!want(l, e)) continue;
        uint8_t* dst = acquire_dst(l, e);
        std::memcpy(dst, buf + (i - i0) * stride_, stride_);
        on_complete(l, e, dst);
        done_bytes.fetch_add(stride_, std::memory_order_relaxed);
      }
    }
    return;
  }

  struct Part {
    const SafetensorsDir* dir;
    int file;
    uint64_t begin, end;
    int layer, expert;
    uint8_t matrix;  // 0=gate, 1=up, 2=down
    bool is_scale;
  };
  std::vector<Part> all_parts;
  std::vector<std::atomic<int>> pending(end - first);
  std::vector<std::atomic<uint8_t*>> slots(end - first);
  std::vector<std::array<std::vector<uint8_t>, 3>> stashed_scales(end - first);
  for (size_t i = first; i < end; ++i) {
    const int l = int(i / experts_), e = int(i % experts_);
    if (!want(l, e)) continue;
    pending[i - first].store(6, std::memory_order_relaxed);
    slots[i - first].store(nullptr, std::memory_order_relaxed);
    const Mat* m = &mats_[i * 3];
    for (uint8_t k = 0; k < 3; ++k) {
      all_parts.push_back({m[k].dir, m[k].codes->file, m[k].codes->begin, m[k].codes->end, l, e, k, false});
      all_parts.push_back({m[k].dir, m[k].scales->file, m[k].scales->begin, m[k].scales->end, l, e, k, true});
    }
  }
  if (all_parts.empty()) return;

  std::sort(all_parts.begin(), all_parts.end(), [](const Part& a, const Part& b) {
    if (a.dir != b.dir) return a.dir < b.dir;
    if (a.file != b.file) return a.file < b.file;
    return a.begin < b.begin;
  });
  std::vector<std::pair<size_t, size_t>> file_ranges;
  for (size_t i = 0; i < all_parts.size();) {
    size_t j = i + 1;
    while (j < all_parts.size() && all_parts[j].dir == all_parts[i].dir && all_parts[j].file == all_parts[i].file) ++j;
    file_ranges.emplace_back(i, j);
    i = j;
  }

  constexpr size_t kWindowBytes = 32ull << 20;
  constexpr uint64_t kMaxGapBytes = 2ull << 20;
  const int n_readers = std::min<int>(2, int(file_ranges.size()));
  const int n_packers = std::max(2, std::min(12, pack_threads));
  const int n_bufs = std::max(4, n_readers * 2);

  struct Window {
    SafetensorsDir::Bounce bounce;
    const uint8_t* data = nullptr;
    uint64_t base = 0;
    size_t p0 = 0, p1 = 0;
  };
  std::vector<Window> windows(n_bufs);
  std::mutex free_mu, work_mu;
  std::condition_variable free_cv, work_cv;
  std::vector<int> free_list(n_bufs);
  std::iota(free_list.begin(), free_list.end(), 0);
  struct Task {
    int win;
    size_t t0, t1;
  };
  std::deque<Task> tasks;
  std::vector<std::atomic<int>> win_pending(n_bufs);
  for (auto& wp : win_pending) wp.store(0, std::memory_order_relaxed);
  std::atomic<size_t> next_file{0};
  int active_readers = n_readers;
  std::atomic<bool> failed{false};
  std::string err_msg;
  auto record_error = [&](const char* msg) {
    {
      std::scoped_lock lk(work_mu, free_mu);
      if (!failed.exchange(true)) err_msg = msg;
    }
    work_cv.notify_all();
    free_cv.notify_all();
  };

  const int H = geo_.hidden, I = geo_.inter;
  const int gu_groups = geo_.gu_groups(), d_groups = geo_.d_groups();
  const size_t gu_bytes = geo_.gu_bytes(), rec_bytes = geo_.record_bytes();
  std::mutex slot_mu[64];

  auto reader_fn = [&] {
    try {
      for (size_t fi; !failed && (fi = next_file++) < file_ranges.size();) {
        const auto [f0, f1] = file_ranges[fi];
        for (size_t p = f0; p < f1 && !failed;) {
          const uint64_t w_begin = all_parts[p].begin;
          uint64_t w_end = all_parts[p].end;
          size_t q = p + 1;
          while (q < f1) {
            const uint64_t n_begin = all_parts[q].begin, n_end = all_parts[q].end;
            const uint64_t gap = n_begin > w_end ? n_begin - w_end : 0;
            const uint64_t next_end = std::max(w_end, n_end);
            if (gap > kMaxGapBytes || next_end - w_begin > kWindowBytes) break;
            w_end = next_end;
            ++q;
          }
          if (failed) break;
          int wi = -1;
          {
            std::unique_lock<std::mutex> lk(free_mu);
            free_cv.wait(lk, [&] { return failed || !free_list.empty(); });
            if (failed) break;
            wi = free_list.back();
            free_list.pop_back();
          }
          Window& win = windows[wi];
          win.base = w_begin;
          win.p0 = p;
          win.p1 = q;
          win.data = all_parts[p].dir->read_file_span(all_parts[p].file, w_begin, size_t(w_end - w_begin), win.bounce, true);
          constexpr size_t kPartsPerTask = 48;
          const size_t n_tasks = (q - p + kPartsPerTask - 1) / kPartsPerTask;
          win_pending[wi].store(int(n_tasks), std::memory_order_release);
          {
            std::lock_guard<std::mutex> lk(work_mu);
            for (size_t tp = p; tp < q; tp += kPartsPerTask) {
              tasks.push_back({wi, tp, std::min(q, tp + kPartsPerTask)});
            }
          }
          work_cv.notify_all();
          p = q;
        }
      }
    } catch (const std::exception& ex) {
      record_error(ex.what());
    }
    {
      std::lock_guard<std::mutex> lk(work_mu);
      --active_readers;
    }
    work_cv.notify_all();
  };

  auto packer_fn = [&] {
    try {
      for (;;) {
        Task tk{};
        {
          std::unique_lock<std::mutex> lk(work_mu);
          work_cv.wait(lk, [&] { return failed || !tasks.empty() || active_readers == 0; });
          if (failed || (tasks.empty() && active_readers == 0)) break;
          tk = tasks.front();
          tasks.pop_front();
        }
        const Window& win = windows[tk.win];
        for (size_t pi = tk.t0; pi < tk.t1; ++pi) {
          const Part& pt = all_parts[pi];
          const size_t idx = size_t(pt.layer) * experts_ + pt.expert - first;
          const uint8_t* src = win.data + (pt.begin - win.base);
          uint8_t* dst = slots[idx].load(std::memory_order_acquire);
          bool stashed = false;
          if (!dst) {
            std::lock_guard<std::mutex> lk(slot_mu[idx & 63]);
            dst = slots[idx].load(std::memory_order_relaxed);
            if (!dst) {
              if (pt.is_scale && defer_scales && defer_scales(pt.layer, pt.expert)) {
                const size_t nbytes = size_t(pt.end - pt.begin);
                stashed_scales[idx][pt.matrix].assign(src, src + nbytes);
                stashed = true;
              } else {
                dst = acquire_dst(pt.layer, pt.expert);
                std::memset(dst + rec_bytes, 0, stride_ - rec_bytes);
                for (int m = 0; m < 3; ++m) {
                  auto& sb = stashed_scales[idx][m];
                  if (sb.empty()) continue;
                  const bool mdown = m == 2;
                  const int mk = mdown ? I : H;
                  const int mg = mdown ? d_groups : gu_groups;
                  uint8_t* m_out = dst + (mdown ? gu_bytes : 0);
                  expert::pack_scales_part(sb.data(), mk, mg, size_t(mk) / 16, !mdown, m, m_out);
                  std::vector<uint8_t>().swap(sb);
                }
                slots[idx].store(dst, std::memory_order_release);
              }
            }
          }
          if (!stashed) {
            const bool down = pt.matrix == 2;
            const int k_dim = down ? I : H;
            const int groups = down ? d_groups : gu_groups;
            uint8_t* out_mat = dst + (down ? gu_bytes : 0);
            if (!pt.is_scale) {
              expert::pack_codes_part(src, k_dim, groups, size_t(k_dim) / 2, !down, int(pt.matrix), out_mat);
            } else {
              expert::pack_scales_part(src, k_dim, groups, size_t(k_dim) / 16, !down, int(pt.matrix), out_mat);
            }
          }
          if (pending[idx].fetch_sub(1, std::memory_order_acq_rel) == 1) {
            uint8_t* fin = slots[idx].load(std::memory_order_acquire);
            on_complete(pt.layer, pt.expert, fin);
            done_bytes.fetch_add(stride_, std::memory_order_relaxed);
          }
        }
        if (win_pending[tk.win].fetch_sub(1, std::memory_order_acq_rel) == 1) {
          {
            std::lock_guard<std::mutex> lk(free_mu);
            free_list.push_back(tk.win);
          }
          free_cv.notify_all();
        }
      }
    } catch (const std::exception& ex) {
      record_error(ex.what());
    }
  };

  std::vector<std::thread> readers, packers;
  for (int i = 0; i < n_packers; ++i) packers.emplace_back(packer_fn);
  for (int i = 0; i < n_readers; ++i) readers.emplace_back(reader_fn);
  for (auto& t : readers) t.join();
  for (auto& t : packers) t.join();
  if (failed) throw std::runtime_error(err_msg);
}

ExpertStore::Chunk ExpertStore::chunk(int c) const {
  if (c < gu_chunks_) return {false, c * gu_chunk_groups_, std::min((c + 1) * gu_chunk_groups_, geo_.gu_groups())};
  c -= gu_chunks_;
  return {true, c * down_chunk_groups_, std::min((c + 1) * down_chunk_groups_, geo_.d_groups())};
}

void ExpertStore::read_chunk(int layer, int expert, int c, void* dst, bool direct) const {
  const Chunk ch = chunk(c);
  if (packed_) {
    const size_t group = size_t(ch.down ? geo_.d_blocks() : geo_.gu_blocks()) * expert::kUnitBytes;
    const size_t start = (ch.down ? geo_.gu_bytes() : 0) + ch.g0 * group;
    const size_t bytes = (ch.g1 - ch.g0) * group;
    const size_t at = (size_t(layer) * experts_ + expert) * stride_;
    thread_local SafetensorsDir::Bounce packed_bounce;
    std::memcpy(static_cast<uint8_t*>(dst) + start,
                st_->read_range(*packed_, at + start, bytes, packed_bounce, direct), bytes);
    return;
  }
  const Mat* m = &mats_[(size_t(layer) * experts_ + expert) * 3];
  const int H = geo_.hidden, I = geo_.inter;
  thread_local SafetensorsDir::Bounce bounce[4];
  expert::PackSource src{};
  auto* out = static_cast<uint8_t*>(dst);
  if (!ch.down) {
    // Record rows [16 g0, 16 g1) interleave gate and up rows [8 g0, 8 g1).
    const int r0 = 8 * ch.g0, rows = 8 * (ch.g1 - ch.g0);
    src.code_stride = size_t(H) / 2, src.scale_stride = size_t(H) / 16;
    for (int k = 0; k < 2; ++k) {
      src.codes[k] = m[k].dir->read_range(*m[k].codes, r0 * src.code_stride, rows * src.code_stride, bounce[2 * k], direct);
      src.scales[k] =
          m[k].dir->read_range(*m[k].scales, r0 * src.scale_stride, rows * src.scale_stride, bounce[2 * k + 1], direct);
    }
    src.row0 = r0, src.interleaved = true;
    expert::pack_groups(src, H, ch.g0, ch.g1, out);
  } else {
    const int r0 = 16 * ch.g0, rows = 16 * (ch.g1 - ch.g0);
    src.code_stride = size_t(I) / 2, src.scale_stride = size_t(I) / 16;
    src.codes[0] = src.codes[1] =
        m[2].dir->read_range(*m[2].codes, r0 * src.code_stride, rows * src.code_stride, bounce[0], direct);
    src.scales[0] = src.scales[1] =
        m[2].dir->read_range(*m[2].scales, r0 * src.scale_stride, rows * src.scale_stride, bounce[1], direct);
    src.row0 = r0, src.interleaved = false;
    expert::pack_groups(src, I, ch.g0, ch.g1, out + geo_.gu_bytes());
  }
}

Placement place_experts(int num_layers, int num_experts, const std::vector<double>& heat, int gpu0_slots,
                        int gpu1_slots, int ram_slots, const std::vector<double>& ram_heat, int layer_begin,
                        int layer_end) {
  Placement p;
  p.num_layers = num_layers, p.num_experts = num_experts;
  const size_t all = size_t(num_layers) * num_experts;
  p.tier.assign(all, Tier::kSsd);
  p.slot.assign(all, -1);
  const int l1 = layer_end < 0 ? num_layers : std::min(layer_end, num_layers), l0 = std::clamp(layer_begin, 0, l1);
  // the held layers' experts only (a contiguous range of the [layer * E + expert] index)
  const size_t n = size_t(l1 - l0) * num_experts;
  std::vector<size_t> order(n);
  std::iota(order.begin(), order.end(), size_t(l0) * num_experts);
  // Experts are ranked by heat (ties in expert-major order, so a uniform profile gives each tier the same expert
  // ids from every layer).
  if (heat.size() == all) {
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
      return heat[a] != heat[b] ? heat[a] > heat[b] : a % num_experts < b % num_experts;
    });
  } else {
    // Uniform heat: expert-major order, so each tier takes the same expert ids from every layer.
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t a, size_t b) { return a % num_experts < b % num_experts; });
  }
  const int cap[3] = {gpu0_slots, gpu1_slots, ram_slots};
  if (ram_heat.size() == all) {
    const size_t on_gpu = std::min(n, size_t(std::max(0, gpu0_slots)) + size_t(std::max(0, gpu1_slots)));
    std::stable_sort(order.begin() + on_gpu, order.end(), [&](size_t a, size_t b) {
      return ram_heat[a] != ram_heat[b] ? ram_heat[a] > ram_heat[b] : a % num_experts < b % num_experts;
    });
  }
  size_t k = 0;
  for (int t = 0; t < 3; ++t) {
    for (int s = 0; s < cap[t] && k < n; ++s, ++k) {
      p.tier[order[k]] = Tier(t);
      p.slot[order[k]] = s;
      ++p.used[t];
    }
  }
  p.used[3] = int(n - k);
  return p;
}

}  // namespace blaze
