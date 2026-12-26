//! Model graphs with Gated DeltaNet, softmax attention and dense or MoE MLPs.
//! Projections with a shared input are stacked at load time.

mod wide;
pub(crate) mod dsa;
use crate::attention::{AttentionOperation, PrefillKernel};
use crate::attention::paged::{Pages, PagedAttention, PagedBatch, PagedStep, PREFILL_KERNEL_ROWS, QueryGroup};
use crate::config::{QSA_TABLE_STRIDE, LayerKind, MlpConfig, ModelConfig, RopeScaling};
use crate::graph::GraphCache;
use crate::gpu::{Collective, DevBuf, Event, HostMapped, Stream, check, stream_after};
use std::cell::{Cell, RefCell};
use crate::linear::{Cut, LinCtx, Linear};
use crate::logging::{self, Level, Stage};
use crate::quant::QuantConfig;
use crate::weights::{Checkpoint, Dtype};
use anyhow::{Context, Result, anyhow, bail, ensure};
use blaze_sys as sys;
use std::ffi::{CString, c_int};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::ptr::null_mut;
use std::sync::Arc;
use std::time::Instant;

/// This rank of a tensor-parallel group: heads, GDN heads, MLP rows and vocabulary are split `world` ways; the
/// row-parallel projections (o_proj, out_proj, down_proj) are summed over the group with the host all-reduce.
pub struct Tp {
    pub rank: usize,
    pub world: usize,
    pub(crate) collective: Collective,
    pub ar_bytes: usize,
}

/// Head counts and sizes this rank computes.
#[derive(Clone, Copy, Debug)]
pub struct Dims {
    pub heads: usize,
    pub kv_heads: usize,
    pub k_heads: usize,
    pub v_heads: usize,
    pub inter: usize,
    pub vocab: usize,
}

/// Split-K output rows must fit both attention workspaces, including diagnostic overrides.
fn bounded_mha_splits(requested: usize, rows: usize, parts_per_split: usize, capacity: usize) -> Result<usize> {
    ensure!((1..=64).contains(&requested), "attention splits must be in 1..=64");
    let available = capacity.checked_div(rows).and_then(|n| n.checked_div(parts_per_split)).unwrap_or(0);
    ensure!(available > 0, "attention partial workspace cannot hold {rows} rows");
    Ok(requested.min(available))
}

fn logits_width(vocab: usize, shard_vocab: usize, world: usize, full_logits: bool) -> usize {
    if world > 1 && !full_logits { shard_vocab } else { vocab }
}

pub(crate) fn load_hc(ckpt: &Checkpoint, prefix: &str) -> Result<HcBlock> {
    let inject = format!("{prefix}block_inject_weight.weight");
    Ok(HcBlock {
        norm: load_vec(ckpt, &format!("{prefix}hc_norm.weight"))?,
        down: load_vec(ckpt, &format!("{prefix}input_mix_weight_down.weight"))?,
        up: load_vec(ckpt, &format!("{prefix}input_mix_weight_up.weight"))?,
        inject: if ckpt.get(&inject).is_some() { Some(load_vec(ckpt, &inject)?) } else { None },
    })
}

/// Events of a forward's phase profile (4 marks a layer).
const PROF_EVENTS: usize = 640;

fn prefill_profile() -> bool {
    static P: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("BLAZE_PREFILL_PROFILE").is_ok_and(|v| v == "1"))
}

#[cfg(test)]
use crate::expert_runtime::stage_cores;

fn load_vec(ckpt: &Checkpoint, name: &str) -> Result<DevBuf> {
    load_rows(ckpt, name, None)
}

/// A bf16 tensor, or rows `rows` of it (first dimension).
fn load_rows(ckpt: &Checkpoint, name: &str, rows: Option<&[Range<usize>]>) -> Result<DevBuf> {
    let t = ckpt.info(name)?;
    if t.dtype != Dtype::Bf16 {
        bail!("{name}: expected bf16, got {:?}", t.dtype);
    }
    let raw = ckpt.bytes(name)?;
    match rows {
        None => DevBuf::from_slice(raw),
        Some(rows) => {
            let row_bytes = raw.len() / t.shape[0];
            let mut v = Vec::new();
            for r in rows {
                v.extend_from_slice(&raw[r.start * row_bytes..r.end * row_bytes]);
            }
            DevBuf::from_slice(&v)
        }
    }
}

enum AttentionPrep { Plain(dsa::Index), Gated { q_norm:DevBuf, k_norm:DevBuf } }

pub struct Attn {
    qkv: Linear,
    o: Linear,
    prep: AttentionPrep,
    /// QSA indexer: its projection is the last module of `qkv`; Gemma norms of the index query and keys
    index: Option<(DevBuf, DevBuf)>,
}

pub struct Gdn {
    in_proj: Linear,
    out: Linear,
    conv_w: DevBuf,
    a_log: DevBuf,
    dt_bias: DevBuf,
    norm: DevBuf,
}

pub struct SharedExpert {
    gu: Linear,
    down: Linear,
    gated: bool,
}

pub enum Mlp {
    Absent,
    Moe { expert_slot: usize, gate: Linear, shared: Option<SharedExpert> },
    Dense { gu: Linear, down: Linear },
}

/// Low-rank gated hyper-connection of one block: per-stream norm, mix down to one input,
/// gated injection of the block's output back into every stream.
pub struct HcBlock {
    pub(crate) norm: DevBuf,
    pub(crate) down: DevBuf,
    pub(crate) up: DevBuf,
    pub(crate) inject: Option<DevBuf>,
}

/// How a layer reads and updates the residual stream.
pub enum Mixing {
    Wide(Box<wide::Wide>),
    /// Pre-norm residual: RMSNorm before each block, residual add after.
    Norm { input: DevBuf, post: DevBuf },
    /// Hyper-connection streams.
    Hyper { attn: HcBlock, mlp: HcBlock },
}

pub enum FinalMix {
    Wide(wide::Reader),
    Norm(DevBuf),
    Hyper(HcBlock),
}

/// Per-layer n-gram embedding (PLE).
pub struct Ple {
    key: Linear,
    value: Linear,
    norm_key: DevBuf,
    norm_query: DevBuf,
    norm_conv: DevBuf,
    conv_w: DevBuf,
    mult: DevBuf,
    sizes: DevBuf,
    offsets: DevBuf,
    /// host copies of the hash parameters (row ids of upcoming prefill chunks, for read-ahead)
    host_hash: (Vec<i64>, Vec<i64>, Vec<i64>),
}

pub struct PleTable(*mut sys::blz_ple);

unsafe impl Send for PleTable {}

impl Drop for PleTable {
    fn drop(&mut self) {
        unsafe { sys::blz_ple_destroy(self.0) };
    }
}

pub struct Layer {
    mixer: Mixer,
    mix: Mixing,
    ple: Option<Ple>,
    mlp: Mlp,
}

enum Mixer {
    Attention(Attn),
    Gdn(Gdn),
}

impl Mixer {
    fn projections(&self) -> [&Linear; 2] {
        match self {
            Self::Attention(attn) => [&attn.qkv, &attn.o],
            Self::Gdn(gdn) => [&gdn.in_proj, &gdn.out],
        }
    }
}

impl Layer {
    fn projections(&self) -> impl Iterator<Item = &Linear> {
        let mlp = match &self.mlp {
            Mlp::Absent => [None;3],
            Mlp::Dense { gu, down } => [Some(gu), Some(down), None],
            Mlp::Moe { gate, shared, .. } => [Some(gate), shared.as_ref().map(|s| &s.gu), shared.as_ref().map(|s| &s.down)],
        };
        let wide_routed = match &self.mix {
            Mixing::Wide(w) => w.routed_projections(),
            _ => [None, None],
        };
        let dsa = match &self.mixer {
            Mixer::Attention(Attn { prep: AttentionPrep::Plain(idx), .. }) => idx.projections().map(Some),
            _ => [None, None, None],
        };
        self.mixer.projections().into_iter()
            .chain(self.ple.iter().flat_map(|ple| [&ple.key, &ple.value]))
            .chain(mlp.into_iter().flatten())
            .chain(wide_routed.into_iter().flatten())
            .chain(dsa.into_iter().flatten())
    }
}

pub use crate::expert_runtime::MoeEngine;

/// --kv-tokens auto: the ranks' agreement on the KV cache size. Every rank measures its free VRAM once the model is
/// loaded (weights, states, activations, scratch: everything but the KV pools), leaves Options::later_vram for what loads
/// after the model and reserve_gib, and takes as many KV tokens as the rest holds; the smallest count over the ranks
/// wins (the pools of a TP model are the same size on every rank).
pub struct KvAuto {
    pub barrier: RankBarrier,
    pub tokens: std::sync::atomic::AtomicUsize,
    host_bytes_per_token: std::sync::atomic::AtomicUsize,
    host_budget: std::sync::atomic::AtomicUsize,
}

impl KvAuto {
    pub fn new(world: usize) -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            barrier: RankBarrier::new(world), tokens: usize::MAX.into(),
            host_bytes_per_token: 0.into(), host_budget: usize::MAX.into(),
        })
    }
}

/// A barrier of the rank threads that a failed rank breaks: its waiters get an error instead of waiting for a rank
/// that will never come (a rank that runs out of VRAM loading its weights).
pub struct RankBarrier {
    n: usize,
    state: std::sync::Mutex<(usize, u64, bool)>,
    cv: std::sync::Condvar,
}

impl RankBarrier {
    pub fn new(n: usize) -> Self {
        Self { n: n.max(1), state: std::sync::Mutex::new((0, 0, false)), cv: std::sync::Condvar::new() }
    }

    /// Wait for every rank; Err once a rank has failed.
    pub fn wait(&self) -> Result<()> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.2 {
            bail!("another rank failed");
        }
        let generation = st.1;
        st.0 += 1;
        if st.0 == self.n {
            st.0 = 0;
            st.1 += 1;
            self.cv.notify_all();
            return Ok(());
        }
        while st.1 == generation && !st.2 {
            st = self.cv.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        if st.1 == generation {
            bail!("another rank failed");
        }
        Ok(())
    }

    /// This rank will not come: release the waiters (and fail later waits).
    pub fn fail(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.2 = true;
        self.cv.notify_all();
    }
}

/// KV tokens a model loads with before --kv-tokens auto sizes its pools (the token-sized buffers are made again then).
const KV_PROBE_TOKENS: usize = 4096;
/// --kv-tokens auto with routed experts: the KV tokens the sequences share (the expert slots take the rest of the VRAM;
/// a pool shared by KV pages and expert slots would size this by use).
const MOE_AUTO_CONTEXT: usize = 65536;

/// One rank's place in the pipeline: its stage, the layers it holds, the links to the stages before and after it
/// (pinned host memory: a 256-byte header with the flag, then the hidden rows of a step).
#[derive(Clone)]
pub struct PpRank {
    pub stage: usize,
    pub stages: usize,
    pub layers: Range<usize>,
    pub prev: Option<Arc<HostMapped>>,
    pub next: Option<Arc<HostMapped>>,
    /// this rank within its stage's tensor-parallel group, and the group's size (every stage the same): rank 0 hands
    /// the rows on, every rank of the next stage reads them
    pub tp_rank: usize,
    pub tp: usize,
}

/// Prefill spans of at least this many rows take the FlashAttention-2 kernel (shorter ones, verify and decode the split
/// decode kernel: a few query tiles cannot fill the GPU without splitting the context).

/// Bytes of a pipeline link's header (the flag) before its rows.
pub const PP_LINK_HEADER: usize = 256;

/// A pipeline link of `rows` rows of `width` values a step: the header and two slots (blaze/pp_link.h).
pub fn pp_link_bytes(rows: usize, width: usize) -> usize {
    PP_LINK_HEADER + 2 * (rows * width * 2).next_multiple_of(256)
}

/// The bytes of one slot of a link of `bytes`.
pub fn pp_slot_bytes(bytes: usize) -> usize {
    (bytes.saturating_sub(PP_LINK_HEADER) / 2) / 256 * 256
}

#[derive(Clone)]
pub struct Options {
    /// KV cache size in tokens (with `kv_auto`: set from the free VRAM after the load)
    pub max_tokens: usize,
    pub max_context: Option<usize>,
    pub kv_auto: Option<std::sync::Arc<KvAuto>>,
    /// VRAM per rank that what loads after the model takes (the drafter): left out of the KV cache (auto) and of the
    /// expert slots
    pub later_vram: Vec<usize>,
    /// VRAM on GPU 0 the vision tower would take there: kept for it by a dense model's KV (auto); a model with routed
    /// experts gives it to the expert slots (the tower takes the GPU only when room is left, else the CPU)
    pub vision_vram: usize,
    /// Explicit GPU vision also reserves tower memory when the model has routed experts.
    pub vision_gpu: bool,
    /// QSA models: KV pools in pinned host memory, read through a device row cache (decode) and a staged prefix
    /// (prefill); their VRAM goes to expert slots
    pub kv_host: bool,
    pub max_chunk: usize,
    pub max_seqs: usize,
    pub experts: crate::expert_runtime::ExpertOptions,
    /// VRAM kept free after the experts' slots (activations of cuBLAS, the allocator, the display).
    pub reserve_gib: f64,
    /// Decode: stream the next linear layer's weights into L2 on a side stream while the main stream waits on the
    /// all-reduce or runs the small attention / GDN kernels (MiB per window, 0: off).
    pub l2_prefetch_mib: Option<usize>,
    /// Keep the full logits of every step (tensor parallelism otherwise exchanges only each shard's best token).
    pub full_logits: bool,
    /// Extra recurrent-state rows (GDN, PLE) in VRAM for hot prefix-cache snapshots, after the max_seqs rows of live sequences.
    pub cache_rows: usize,
    /// Extra recurrent-state rows in host RAM for warm prefix-cache snapshots, demoted from VRAM when `cache_rows` fills
    /// (rows `max_seqs + cache_rows .. max_seqs + cache_rows + host_cache_rows`; allocated lazily on demand).
    pub host_cache_rows: usize,
    /// CPU threads reading PLE n-gram rows from the checkpoint (random reads: more threads, more reads in flight)
    pub ple_threads: usize,
    /// GiB of RAM for the PLE row cache
    pub ple_cache_gib: f64,
    /// Layers whose input hidden state (the residual stream entering the layer) every forward copies out, in order
    /// (a speculative drafter's features).
    pub capture_layers: Vec<usize>,
    /// Most rows of a speculative verify per sequence (GDN inputs are recorded for the replay of the accepted rows;
    /// every live sequence may verify in the same step); 0: none.
    pub max_verify: usize,
    pub kv_dtype: KvDtype,
    pub kv_layout: kv::KvLayout,
    /// Keep K and V rotated in the cache (blz_rht_rows), Q rotated the same way and the attention output rotated back:
    /// the scores and output are those of the plain vectors, but large channels spread before the quantizer sees them
    /// (QuaRot, TurboQuant: Hadamard; RotorQuant's block rotations); dense attention models only.
    pub kv_rotate: KvRotate,
    pub prefill_a16: PrefillA16,
    /// NVFP4 layers on many rows: W4A4 on FP4 tensor cores or BF16 (linear::GemmRoute)
    pub gemm: crate::linear::GemmRoute,
    /// Load-time storage format for eligible large plain-BF16 linear weights (`--bf16-weights`).
    pub bf16_weights: crate::linear::Bf16Weights,
    /// FP16 accumulation in short runs summed in FP32; None: choose by GPU architecture. This changes arithmetic
    /// relative to FP32 accumulation; quality must be checked on the workload.
    pub attn_f16_acc: Option<bool>,
    pub prefill_attention: PrefillAttention,
    pub verify_attention: VerifyAttention,
    /// pipeline parallelism (`--pp`): the stages (1: none), and this rank's stage (set by the engine for each rank)
    pub pp_stages: usize,
    /// tensor-parallel ranks of each pipeline stage
    pub pp_tp: usize,
    pub pp: Option<PpRank>,
    /// pipeline stages on other machines: (stage, address of its `blaze stage-worker`)
    pub pp_remote: Vec<(usize, String)>,
    /// pipeline stages: a step's rows in forwards of about this many (a prefill chunk's parts run on the stages at
    /// once: part k on stage s while part k + 1 on stage s - 1); 0: one forward a step
    pub pp_chunk: usize,
    /// EAGLE-4 drafter checkpoint (run on every rank; the layers it reads are captured)
    pub draft: Option<std::path::PathBuf>,
    /// CUDA graphs of the drafter's chain
    pub draft_graphs: bool,
    /// YaRN context extension by this factor over max_position_embeddings, when the config has no
    /// rope scaling of its own (the checkpoint stays as is)
    pub yarn_factor: Option<f64>,
    /// Draft trees: state levels of the GDN tree verify (the branching rows on one path it can hold; 0: no tree
    /// verify)
    pub tree_levels: usize,
    /// EAGLE-4 draft trees: frontier rows per item (top-k children per node; 0: chains); their depth is tree_levels
    pub tree_width: usize,
    /// EAGLE-4: this rank's vocabulary shard of the drafter's LM head in VRAM (Some(true)), in the pinned host table
    /// (Some(false)), or in VRAM when it fits with room to spare (None)
    pub draft_head_vram: Option<bool>,
    /// KV window in positions for the checkpoint's `mtp.*` drafter. Zero disables it.
    /// The target keeps the normalized final hidden state of each row for the drafter.
    pub mtp_window: usize,
    /// MTP drafter: the draft head scores only the first this many token ids of the vocabulary (the frequent ones; 0: all
    /// of them, the target's own head). The drafts are only proposals, the verify decides, so the loss is acceptance on
    /// text whose tokens lie beyond (non-Latin scripts), the gain the share of the head's bandwidth.
    pub mtp_head_vocab: usize,
    /// MTP drafter: LM head scoring strategy (`--mtp-head`: full, cands, or binary).
    pub mtp_head: MtpHead,
    /// MTP drafter: per sequence the draft head scores only the token ids the request has seen (prompt and output) and the
    /// most frequent ones, at most this many per rank (0: disabled; used with `--mtp-head cands`). Needs the target's LM head in BF16.
    pub mtp_head_cands: usize,
    /// The checkpoint of the MTP head (its `mtp.*` tensors; None: the target's own). A routed MTP layer's experts join the
    /// expert engine after the decoder layers (NVFP4, as the target's).
    pub mtp_model: Option<PathBuf>,
}

/// MTP draft LM-head scoring strategy (`--mtp-head`).
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum MtpHead {
    /// Exact full LM head over the whole vocabulary (runtime default: zero extra VRAM, no approximations).
    #[default]
    Full,
    /// Context-aware candidate shortlist (`ContextHotCands`, sized by `--mtp-head-cands`, zero extra VRAM).
    Cands,
    /// 1-bit FWHT full-vocabulary screening sketch (~62 MiB VRAM reserved ahead of KV/experts via later_vram)
    /// followed by exact BF16 top-2240 rerank.
    Binary,
}

impl MtpHead {
    pub fn name(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::Cands => "cands",
            Self::Binary => "binary",
        }
    }
}

/// The rotation of the cached K and V (--kv-rotate).
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum KvRotate {
    /// Hadamard where the model takes a rotation (dense softmax layers), else off: measured closer to a BF16 cache
    /// on both test models (35B ppl gap to BF16 KV 0.39% -> 0.21%; 27B per-token divergence -2.3%), same memory
    #[default]
    Auto,
    Off,
    /// randomized Hadamard over the whole head (QuaRot, TurboQuant): every value mixes with every other
    Hadamard,
    /// Givens rotations of pairs (RotorQuant's PlanarQuant)
    Planar,
    /// unit quaternions on groups of 4 (IsoQuant)
    Iso,
    /// 3D rotors of Cl(3,0) on groups of 3 (RotorQuant)
    Rotor,
}

impl KvRotate {
    fn kind(self) -> Option<c_int> {
        match self {
            Self::Off => None,
            Self::Auto | Self::Hadamard => Some(0),
            Self::Planar => Some(1),
            Self::Iso => Some(2),
            Self::Rotor => Some(3),
        }
    }
}

/// Projections kept at 16-bit inputs on prefill under a W4A4 route (--prefill-a16): their outputs persist over the
/// context, so the activations' FP4 rounding would stay in every later token's attention or recurrence.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum PrefillA16 {
    /// every NVFP4 weight as --gemm routes it
    #[default]
    None,
    /// the softmax layers' q / k / v projection (the KV cache)
    Kv,
    /// that and the GDN layers' input projection (their recurrent state)
    State,
}

pub use crate::attention::PrefillAttention;

/// Dense causal verify kernel selection; tree, windowed and non-NVFP4 calls retain the register kernel.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum VerifyAttention {
    #[default]
    Auto,
    Old,
    Fp32,
    Fp16,
    Pair32,
    Pair16,
}

impl VerifyAttention {
    fn resolve(self, f16: bool, paired_auto: bool) -> c_int {
        match self {
            // SM120 measurements: paired warps win at 9 x GQA6 rows but regress at 3/8 tokens.
            // Modes 5/6 retain the register path through 48 query-head rows.
            Self::Auto => (if paired_auto { 5 } else { 1 }) + f16 as c_int,
            Self::Old => 0,
            Self::Fp32 => 1,
            Self::Fp16 => 2,
            Self::Pair32 => 3,
            Self::Pair16 => 4,
        }
    }
}

pub use crate::kv::KvDtype;
use crate::kv::{self, KvRow};

/// The KV pools of the `n_full` softmax layers ([K codes, V codes, K scales, V scales] each) and the QSA index keys,
/// for opts.max_tokens tokens of this rank's heads.
fn alloc_kv(opts: &Options, cfg: &ModelConfig, row: KvRow, n_full: usize, s: &Stream) -> Result<(Vec<[DevBuf; 4]>, Vec<DevBuf>)> {
    let KvRow { k, v } = row.pools(opts.max_tokens)?;
    let ks = k.scales.max(16);
    let vs = v.scales.max(16);
    let host = opts.kv_host;
    let buf = |b: usize| if host { DevBuf::host_mapped(b) } else { DevBuf::zeroed(b, s) };
    let mut kv = Vec::new();
    for _ in 0..n_full {
        kv.push([buf(k.codes)?, buf(v.codes)?, buf(ks)?, buf(vs)?]);
    }
    let mut qsa_comp = Vec::new();
    if let Some(q) = &cfg.qsa {
        for _ in 0..n_full {
            qsa_comp.push(DevBuf::zeroed((opts.max_tokens / q.compress_ratio + 1) * q.head_dim * 2, s)?);
        }
    }
    Ok((kv, qsa_comp))
}

/// The KV pools as row buffers (rows: slots) for the draft-tree commit's moves.
fn kv_row_bufs(kv: &[[DevBuf; 4]], row: KvRow) -> Vec<sys::blz_row_buf> {
    let (k_codes, v_codes) = (row.k.codes as i64, row.v.codes as i64);
    let (k_scales, v_scales) = (row.k.scales as i64, row.v.scales as i64);
    let mut kvb = Vec::new();
    for pool in kv {
        kvb.push(sys::blz_row_buf { ptr: pool[0].ptr(), row_bytes: k_codes });
        kvb.push(sys::blz_row_buf { ptr: pool[1].ptr(), row_bytes: v_codes });
        if k_scales > 0 {
            kvb.push(sys::blz_row_buf { ptr: pool[2].ptr(), row_bytes: k_scales });
        }
        if v_scales > 0 {
            kvb.push(sys::blz_row_buf { ptr: pool[3].ptr(), row_bytes: v_scales });
        }
    }
    kvb
}

impl Options {
    /// Rows of the largest verify step: max_verify rows for every live sequence.
    pub fn verify_rows(&self) -> usize {
        self.max_verify * self.max_seqs.max(1)
    }
}

/// Byte offsets of the step metadata in one device buffer (filled by one host-to-device copy per step).
#[derive(Clone, Copy)]
pub struct MetaLayout {
    pub max_tokens: usize,
    pub max_seqs: usize,
    pub tokens: usize,
    pub positions: usize,
    pub locs: usize,
    pub rt_index: usize,
    pub seq_start: usize,
    pub seq_slots: usize,
    pub req_idx: usize,
    pub kv_lens: usize,
    pub logit_rows: usize,
    /// per token: its sequence's KV-table row and length after the step (QSA)
    pub tok_row: usize,
    pub tok_kv_len: usize,
    // sampling: logit edits of the sampled rows (ids, (a, b, c) per entry, offsets [rows + 1]); grammar masks
    // ([max_seqs][mask_words]) and the mask row of each logit row (-1: none)
    pub max_pen: usize,
    pub pen_off: usize,
    pub mask_row: usize,
    /// bytes copied every step; the lists below go up as far as filled
    pub base_bytes: usize,
    pub pen_ids: usize,
    pub sampling_rows: usize,
    pub sampling_coef: usize,
    pub mask_words: usize,
    pub mask: usize,
    /// tree verify (copied on tree steps only): ancestor mask per token (u64, bit j: row j of its sequence), parent row
    /// per token (absolute, -1: a root), the GDN program per token ([row, load, save] i32, depth-first per sequence)
    pub tree_mask: usize,
    pub tree_parent: usize,
    pub tree_prog: usize,
    /// M-RoPE height / width positions per token (int64; copied on steps with image rows only)
    pub pos_h: usize,
    pub pos_w: usize,
    pub bytes: usize,
}

impl MetaLayout {
    /// `head_rows`: most logit rows of a step (a verify step: every row of every sequence).
    pub fn new(max_tokens: usize, max_seqs: usize, head_rows: usize, vocab: usize) -> Self {
        let mut o = 0;
        let mut take = |n: usize| {
            let at = o;
            o += n.next_multiple_of(64);
            at
        };
        let tokens = take(max_tokens * 8);
        let positions = take(max_tokens * 8);
        let locs = take(max_tokens * 8);
        let rt_index = take(max_tokens * 8);
        let seq_start = take((max_seqs + 1) * 4);
        let seq_slots = take(max_seqs * 4);
        let req_idx = take(max_seqs * 4);
        let kv_lens = take(max_seqs * 4);
        let logit_rows = take(max_tokens * 4);
        let tok_row = take(max_tokens * 4);
        let tok_kv_len = take(max_tokens * 4);
        // a sampled row's edits: its penalized tokens (the output's distinct tokens, the prompt's with a repetition
        // penalty), bans, biases
        // edits of a step: at least one row's worth of the whole vocabulary (the scheduler splits steps beyond it)
        let max_pen = (head_rows * 32768).clamp(1 << 16, 1 << 21).max(vocab + 64);
        let pen_off = take((max_tokens + 1) * 4);
        let mask_row = take(max_tokens * 4);
        let sampling_rows = take(head_rows * std::mem::size_of::<crate::sampler::SamplingRow>());
        let base_bytes = take(0);
        let pen_ids = take(max_pen * 4);
        let sampling_coef = take(max_pen * 20);
        let mask_words = vocab.div_ceil(32);
        let mask = take(max_seqs * mask_words * 4);
        let tree_mask = take(max_tokens * 8);
        let tree_parent = take(max_tokens * 4);
        let tree_prog = take(max_tokens * 12);
        let pos_h = take(max_tokens * 8);
        let pos_w = take(max_tokens * 8);
        Self {
            max_tokens,
            max_seqs,
            tokens,
            positions,
            locs,
            rt_index,
            seq_start,
            seq_slots,
            req_idx,
            kv_lens,
            logit_rows,
            tok_row,
            tok_kv_len,
            max_pen,
            pen_off,
            mask_row,
            base_bytes,
            pen_ids,
            sampling_rows,
            sampling_coef,
            mask_words,
            mask,
            tree_mask,
            tree_parent,
            tree_prog,
            pos_h,
            pos_w,
            bytes: o,
        }
    }
}

/// QSA: query rows scored per pass (the scores scratch holds this many rows of the longest context's blocks); the row
/// stride of the selection table is config::QSA_TABLE_STRIDE (checked against the indexer's budget at load).
const QSA_SCORE_ROWS: usize = 256;
/// Rows of one sparse-attention call (a long prefill chunk goes in groups: smaller split-K partials).
const SPARSE_ROWS: usize = 1024;

use crate::execution::{self, ForwardOps};
use crate::layer_walk::BoundVisit;
pub use crate::execution::Span;

/// --kv-host: what reads a KV pool kept in host memory. Decode and verify rows gather their selected slots through a
/// device row cache per softmax layer into `compact` (row r * QSA_TABLE_STRIDE + j, GATHER_ROWS rows at a time, read
/// with the `identity` table); a prefill span stages its sequence's whole prefix into `stage` (rows = positions) and its
/// staged rows select through the identity table (position -> itself).
struct HostKv {
    use_cache: bool,
    stage_all: bool,
    scratch_rows: usize,
    caches: Vec<[DevBuf; 5]>,
    lines: usize,
    scratch: [DevBuf; 4],
    identity: DevBuf,
    ht_key: DevBuf,
    ht_val: DevBuf,
    ht_cap: usize,
    unique_slots: DevBuf,
    unique_n: DevBuf,
    remapped: DevBuf,
    fills: DevBuf,
    fill_n: DevBuf,
}

/// Rows of one gather into the compact pool (worst-case decode/verify or unbounded long context).
const GATHER_ROWS: usize = 64;
/// Rows of one deduplicated prefill gather when the sequence length fits in the compact pool (guarantees
/// unique slots <= sp.kv_len <= GATHER_ROWS * QSA_TABLE_STRIDE, filling all SMs in sparse prefill).
const PREFILL_GATHER_ROWS: usize = 512;

/// Power-of-two KV length bucket used to size QSA indexer score grids without scanning up to max_model_len.
pub(crate) fn qsa_kv_bucket(max_kv_len: usize) -> usize {
    max_kv_len.saturating_add(16).next_power_of_two().max(4096)
}

impl HostKv {
    /// Row cache of softmax layer `slot` (tag, K / V data, K / V scales).
    fn cache(&self, slot: usize) -> sys::blz_nvfp4_row_cache {
        let c = &self.caches[slot];
        sys::blz_nvfp4_row_cache { tag: c[0].ptr(), k_data: c[1].ptr(), v_data: c[2].ptr(), k_scale: c[3].ptr(), v_scale: c[4].ptr(), lines: self.lines as c_int }
    }

    /// Stage the full sequence prefix sequentially only when forced or when short enough that full staging beats
    /// deduplicated sparse window gathering.
    fn should_stage(&self, multi_row: bool, verify: bool, kv_len: usize, budget: usize) -> bool {
        self.stage_all || (multi_row && !verify && kv_len <= self.scratch_rows && kv_len <= 4 * budget)
    }
}

/// Activations of one forward of up to max_chunk tokens.
struct Work {
    residual: DevBuf,
    normed: DevBuf,
    x: DevBuf,
    proj: DevBuf,
    conv: DevBuf,
    g: DevBuf,
    beta: DevBuf,
    core: DevBuf,
    core_normed: DevBuf,
    gdn_prefill_ws: DevBuf,
    q: DevBuf,
    gate: DevBuf,
    attn: DevBuf,
    ids: DevBuf,
    weights: DevBuf,
    moe_latent: Option<DevBuf>,
    moe_out: DevBuf,
    shared: DevBuf,
    shared_act: DevBuf,
    gu: DevBuf,
    partial_o: DevBuf,
    partial_ml: DevBuf,
    gx: DevBuf,
    gres: DevBuf,
    gnormed: DevBuf,
    // hyper-connection streams [t, hc * hidden], their norm, mix workspace; head rows of the streams
    streams: Option<DevBuf>,
    hnorm: Option<DevBuf>,
    hc_t: Option<DevBuf>,
    hc_ws: Option<DevBuf>,
    gstreams: Option<DevBuf>,
    /// gate partial sums of the split combine (decode rows)
    hc_partial: Option<DevBuf>,
    ghnorm: Option<DevBuf>,
    // PLE: n-gram row ids [t, heads], embeddings [t, embed], key / gated / gated-normed [t, hc * hidden], value
    ple_ids: Option<DevBuf>,
    ple_emb: Option<DevBuf>,
    ple_key: Option<DevBuf>,
    ple_value: Option<DevBuf>,
    ple_gated: Option<DevBuf>,
    ple_gatedn: Option<DevBuf>,
    pairs: DevBuf,
    // Full-vocabulary FP32 sampling scratch; only alternatives and the chosen token cross to the host.
    sampling_valid_ids: DevBuf,
    sampling_mask_rows: DevBuf,
    sampling_logits: DevBuf,
    sampling_work: DevBuf,
    cand_pairs: DevBuf,
    head_readback: HostMapped,
    // QSA: index queries [t, heads, 128], block scores [score rows, max blocks], selected KV slots [t, table stride] with
    // their counts, the identity row list of the selection table
    qsa_q: Option<DevBuf>,
    qsa_scores: Option<DevBuf>,
    qsa_table: Option<DevBuf>,
    qsa_counts: Option<DevBuf>,
    qsa_rows: Option<DevBuf>,
    logits: DevBuf,
    next: DevBuf,
    meta: DevBuf,
    /// Shared scratch backing disjoint per-phase slices (`ple`, `gdn`, `attn`, `mlp`, `sampling`).
    arena: DevBuf,
}

impl Work {
    /// Every buffer's bytes (the VRAM log at load).
    fn sizes(&self) -> Vec<(&'static str, usize)> {
        vec![
            ("residual", self.residual.owned_bytes()),
            ("normed", self.normed.owned_bytes()),
            ("x", self.x.owned_bytes()),
            ("proj", self.proj.owned_bytes()),
            ("conv", self.conv.owned_bytes()),
            ("g", self.g.owned_bytes()),
            ("beta", self.beta.owned_bytes()),
            ("core", self.core.owned_bytes()),
            ("core_normed", self.core_normed.owned_bytes()),
            ("q", self.q.owned_bytes()),
            ("gate", self.gate.owned_bytes()),
            ("attn", self.attn.owned_bytes()),
            ("ids", self.ids.owned_bytes()),
            ("weights", self.weights.owned_bytes()),
            ("moe_latent", self.moe_latent.as_ref().map_or(0, |b| b.owned_bytes())),
            ("moe_out", self.moe_out.owned_bytes()),
            ("shared", self.shared.owned_bytes()),
            ("shared_act", self.shared_act.owned_bytes()),
            ("gu", self.gu.owned_bytes()),
            ("partial_o", self.partial_o.owned_bytes()),
            ("partial_ml", self.partial_ml.owned_bytes()),
            ("gx", self.gx.owned_bytes()),
            ("gres", self.gres.owned_bytes()),
            ("gnormed", self.gnormed.owned_bytes()),
            ("streams", self.streams.as_ref().map_or(0, |b| b.owned_bytes())),
            ("hnorm", self.hnorm.as_ref().map_or(0, |b| b.owned_bytes())),
            ("hc_t", self.hc_t.as_ref().map_or(0, |b| b.owned_bytes())),
            ("hc_ws", self.hc_ws.as_ref().map_or(0, |b| b.owned_bytes())),
            ("gstreams", self.gstreams.as_ref().map_or(0, |b| b.owned_bytes())),
            ("hc_partial", self.hc_partial.as_ref().map_or(0, |b| b.owned_bytes())),
            ("ghnorm", self.ghnorm.as_ref().map_or(0, |b| b.owned_bytes())),
            ("ple_ids", self.ple_ids.as_ref().map_or(0, |b| b.owned_bytes())),
            ("ple_emb", self.ple_emb.as_ref().map_or(0, |b| b.owned_bytes())),
            ("ple_key", self.ple_key.as_ref().map_or(0, |b| b.owned_bytes())),
            ("ple_value", self.ple_value.as_ref().map_or(0, |b| b.owned_bytes())),
            ("ple_gated", self.ple_gated.as_ref().map_or(0, |b| b.owned_bytes())),
            ("ple_gatedn", self.ple_gatedn.as_ref().map_or(0, |b| b.owned_bytes())),
            ("pairs", self.pairs.owned_bytes()),
            ("sampling_valid_ids", self.sampling_valid_ids.owned_bytes()),
            ("sampling_mask_rows", self.sampling_mask_rows.owned_bytes()),
            ("sampling_logits", self.sampling_logits.owned_bytes()),
            ("sampling_work", self.sampling_work.owned_bytes()),
            ("cand_pairs", self.cand_pairs.owned_bytes()),
            ("qsa_q", self.qsa_q.as_ref().map_or(0, |b| b.owned_bytes())),
            ("qsa_scores", self.qsa_scores.as_ref().map_or(0, |b| b.owned_bytes())),
            ("qsa_table", self.qsa_table.as_ref().map_or(0, |b| b.owned_bytes())),
            ("qsa_counts", self.qsa_counts.as_ref().map_or(0, |b| b.owned_bytes())),
            ("qsa_rows", self.qsa_rows.as_ref().map_or(0, |b| b.owned_bytes())),
            ("logits", self.logits.owned_bytes()),
            ("next", self.next.owned_bytes()),
            ("meta", self.meta.owned_bytes()),
            ("arena", self.arena.owned_bytes()),
        ]
    }
}

pub struct Model {
    pub cfg: ModelConfig,
    pub dims: Dims,
    pub tp: Tp,
    layers: Vec<Layer>,
    visits: Vec<crate::layer_walk::BoundVisit>,
    stage_visits: Range<usize>,
    final_capture: Option<usize>,
    /// the global index of `layers[0]` (pipeline stages hold a range of the layers), and the stage's hand-off
    /// counters (device: steps sent, steps received)
    layer0: usize,
    pp: Option<(PpRank, DevBuf)>,
    /// the pipeline steps this rank was sent (the same on every stage); BLAZE_PP_FAULT=N: the first stage fails its
    /// N-th forward, counted from 1 (a test of the abort path)
    pp_seq: Cell<u64>,
    pp_fault: Option<u64>,
    dump_dir: Option<PathBuf>,
    /// Optional CUDA timing events for prefill phases; allocated only with explicit profiling or debug logging.
    prof_events: Vec<crate::gpu::TimedEvent>,
    prof_pending: RefCell<Option<(Vec<u8>, usize)>>,
    final_mix: FinalMix,
    lm_head: Linear,
    ple_table: Option<PleTable>,
    /// PLE short-conv state [seqs, hc * hidden, 9] bf16 and n-gram history [seqs, 2] int64.
    ple_state: Option<(DevBuf, DevBuf)>,
    embed: Arc<HostMapped>,
    moe: Option<MoeEngine>,
    /// the expert engine's layer of the MTP head's routed experts
    pub mtp_moe_layer: Option<usize>,
    lin: LinCtx,
    _scratch: DevBuf,
    inv_freq: DevBuf,
    rope_scale: f32,
    // KV pools of the softmax layers (NVFP4): [slots, kv_heads, head_dim / 2] codes, [.., head_dim / 16] scales
    kv: Vec<[DevBuf; 4]>,
    kv_global: DevBuf,
    /// QSA: compressed index keys per softmax layer [pages, 128] and the raw keys of each sequence's incomplete block
    /// [max_seqs, ratio, 128]
    qsa_options: crate::attention::sparse::SparseOptions,
    dsa: Option<dsa::Cache>,
    qsa_comp: Vec<DevBuf>,
    qsa_ring: Vec<DevBuf>,
    // verify records (rows of the step, every verifying sequence's at its offset): PLE conv inputs [verify_rows,
    // channels], raw index keys per QSA layer [verify_rows, 128]; and per verify slot (the sequence's index in the
    // verify step): the ring rows before the verify [max_seqs, ratio, 128], the n-gram history before it
    ple_record: Option<DevBuf>,
    qsa_record: Vec<DevBuf>,
    _qsa_ring_save: Vec<DevBuf>,
    qsa_commit_buffers: Option<DevBuf>,
    req_to_token: DevBuf,
    host_kv: Option<HostKv>,
    // GDN states: conv [seqs, channels, kernel - 1] bf16, recurrent [seqs, v_heads, dk, dv] f32
    conv_state: Vec<DevBuf>,
    rec_state: Vec<DevBuf>,
    // Verify records per GDN layer: pre-conv qkv [verify_rows, channels] bf16, g and beta [verify_rows, v_heads] f32
    records: Vec<[DevBuf; 3]>,
    /// commit metadata per verify slot ([0, accepted, row, pad] i32): the uploads are synchronous copies that do not
    /// wait for the model stream, so the commits of one step must not share it
    commit_meta: DevBuf,
    commit_staging: RefCell<HostMapped>,
    /// Draft trees: the GDN tree verify's saved states, the row buffers a commit compacts (captured hidden states,
    /// GDN records: rows of the step) and the KV buffers (rows: slots), as blz_row_buf arrays with their counts, and
    /// the move pairs per verify slot ([rows: max_verify][slots: max_verify] pairs of i32)
    tree_scratch: Option<DevBuf>,
    tree_row_bufs: Option<(DevBuf, usize)>,
    tree_kv_bufs: Option<(DevBuf, usize)>,
    tree_pairs: DevBuf,
    /// CUDA graph of the GDN commit replay per verify slot
    commit_graphs: GraphCache<usize>,
    /// Pre-packed [6 * n_gdn] pointer table for batched state-only GDN commit replay
    gdn_commit_ptrs: Option<(DevBuf, usize)>,
    /// Captured hidden states [max_tokens, capture_layers, hidden] bf16.
    pub aux: Option<DevBuf>,
    work: Work,
    pub meta: MetaLayout,
    score_logits: Option<DevBuf>,
    pub stream: Stream,
    pf_bytes: usize,
    pub(crate) pf_stream: Stream,
    pub(crate) pf_fork: Event,
    pub(crate) pf_join: Event,
    pf_active: Cell<bool>,
    pub opts: Options,
    num_sms: usize,
    /// prefill attention accumulates in FP16 (Options::attn_f16_acc resolved for this GPU)
    attn_f16: bool,
    prefill_kernel: PrefillKernel,
    decode_f16: bool,
    verify_mode: c_int,
    /// The verify kernel and splits of each query length of one request measured at load (attn_tune.rs; index
    /// q_len); empty or None: the built-in rules.
    attn_policy: Vec<Option<crate::attn_tune::Choice>>,
    /// Options::kv_rotate's blz_rht_rows kind where the model takes it (dense softmax layers, a power-of-two head of
    /// 64..512)
    kv_rotate: Option<c_int>,
    /// image rows of the step being enqueued (set by the engine's runner): the M-RoPE streams differ, and these
    /// embeddings replace the gathered token rows
    mrope_step: Cell<bool>,
    img_segs: std::cell::RefCell<Vec<crate::mm::ImgSeg>>,
    /// which position stream (0 temporal, 1 height, 2 width) each rotary frequency takes (M-RoPE)
    mrope_comp: DevBuf,
    /// Number of VRAM sequence-state rows (`opts.max_seqs + opts.cache_rows`).
    vram_state_rows: usize,
    /// Lazy host-RAM snapshots of recurrent state for rows `vram_state_rows .. vram_state_rows + opts.host_cache_rows`.
    host_state: RefCell<Vec<Option<Vec<u8>>>>,
}

/// Assign rotary frequencies by stream using interleaved t/h/w frequencies or one contiguous section per stream.
fn mrope_components(rope: &crate::config::RopeConfig) -> Vec<u8> {
    let half = rope.rotary_dim / 2;
    let sec = &rope.mrope_section;
    (0..half)
        .map(|j| {
            if sec.len() != 3 {
                0
            } else if rope.mrope_interleaved {
                if j % 3 == 1 && j < 3 * sec[1] { 1 } else if j % 3 == 2 && j < 3 * sec[2] { 2 } else { 0 }
            } else if j < sec[0] {
                0
            } else if j < sec[0] + sec[1] {
                1
            } else {
                2
            }
        })
        .collect()
}

fn inv_freq(cfg: &ModelConfig) -> (Vec<f32>, f32) {
    let dim = cfg.rope.rotary_dim;
    let base = cfg.rope.theta;
    let extrap: Vec<f64> = (0..dim / 2).map(|i| 1.0 / base.powf((2 * i) as f64 / dim as f64)).collect();
    match cfg.rope.scaling {
        RopeScaling::None => (extrap.iter().map(|&f| f as f32).collect(), 1.0),
        RopeScaling::Yarn { factor, original_max, beta_fast, beta_slow } => {
            // Hugging Face _compute_yarn_parameters (truncated correction range).
            let corr = |rot: f64| (dim as f64 * (original_max as f64 / (rot * 2.0 * std::f64::consts::PI)).ln()) / (2.0 * base.ln());
            let low = corr(beta_fast).floor().max(0.0);
            let high = corr(beta_slow).ceil().min(dim as f64 - 1.0);
            let high = if (high - low).abs() < 1e-9 { high + 0.001 } else { high };
            let f: Vec<f32> = (0..dim / 2)
                .map(|i| {
                    let ramp = ((i as f64 - low) / (high - low)).clamp(0.0, 1.0);
                    let extrap_factor = 1.0 - ramp;
                    (extrap[i] / factor * (1.0 - extrap_factor) + extrap[i] * extrap_factor) as f32
                })
                .collect();
            let mscale = if factor <= 1.0 { 1.0 } else { 0.1 * factor.ln() + 1.0 };
            (f, mscale as f32)
        }
    }
}


struct ForwardProfile {
    elapsed: [f64; 5],
    phases: Vec<u8>,
    mark: Instant,
    start: Instant,
    synchronous: bool,
}

struct LayeredStep<'a> {
    model: &'a Model,
    spans: &'a [Span],
    rows: usize,
    n_logits: usize,
    verify: bool,
    sample: bool,
    sparse: bool,
    tree: bool,
    need_lse: bool,
    execution: u32,
    hnorm_ready: bool,
    pending_wide_write: Option<(*const f32, usize)>,
    profile: Option<ForwardProfile>,
}

impl LayeredStep<'_> {
    fn mix(&mut self, visit: BoundVisit) -> Result<()> {
        let model = self.model;
        let (cfg, w, s) = (&model.cfg, &model.work, &model.stream);
        let (h, eps) = (cfg.hidden, cfg.rms_eps);
        let (t, n) = (self.rows, self.spans.len());
        let (spans, sparse, verify, tree) = (self.spans, self.sparse, self.verify, self.tree);
        let li = visit.weight;
        let layer = &model.layers[li];
        // the model's first layer (a later pipeline stage's first one continues the residual stream)
        let first = visit.index == 0;
        match &layer.mix {
            Mixing::Wide(_) => unreachable!(),
            Mixing::Norm { input, .. } => {
                if first {
                    check(unsafe { sys::blz_rmsnorm(w.residual.ptr(), null_mut(), input.ptr(), eps, t as c_int, h as c_int, 1, w.normed.ptr(), s.0) }, "rmsnorm")?;
                } else {
                    model.reduce_norm(input, t)?;
                }
            }
            Mixing::Hyper { attn, .. } => {
                let ready = std::mem::replace(&mut self.hnorm_ready, false);
                let streams = w.streams.as_ref().unwrap();
                if first {
                    let c = cfg.hc.as_ref().unwrap().count;
                    check(unsafe { sys::blz_hc_widen(w.residual.ptr(), t as c_int, c as c_int, h as c_int, streams.ptr(), s.0) }, "hc widen")?;
                }
                if let Some(ple) = &layer.ple {
                    self.lap(4)?;
                    model.ple_apply(ple, t, n, verify)?;
                    self.lap(0)?;
                    model.dump(format_args!("l{li}_ple"), streams.ptr(), t, cfg.hc.as_ref().unwrap().count * h)?;
                }
                if ready && !first && layer.ple.is_none() {
                    model.hc_mix_only(attn, t, w.hnorm.as_ref().unwrap().ptr(), w.normed.ptr())?;
                } else {
                    model.hc_enter(attn, t, streams.ptr(), w.hnorm.as_ref().unwrap().ptr(), w.normed.ptr())?;
                }
                model.dump(format_args!("l{li}_attn_in"), w.normed.ptr(), t, h)?;
            }
        }
        if let Some(ci) = visit.capture {
            model.capture_residual(ci, w.residual.ptr(), t)?;
        }
        self.lap(4)?;
        let phase = match &layer.mixer {
            Mixer::Attention(attn) => {
                model.attention(attn, visit.slot, t, spans, sparse, verify, tree)?;
                1
            }
            Mixer::Gdn(gdn) => {
                model.gdn(gdn, visit.slot, t, n, verify, tree)?;
                2
            }
        };
        model.prefetch_mlp(layer, t)?;
        self.lap(phase)?;
        Ok(())
    }

    fn feed_forward(&mut self, vi: usize, visit: BoundVisit) -> Result<()> {
        let model = self.model;
        let cfg = &model.cfg;
        let w = &model.work;
        let h = cfg.hidden;
        let t = self.rows;
        let li = visit.weight;
        let layer = &model.layers[li];
        match &layer.mix {
            Mixing::Wide(_) => unreachable!(),
            Mixing::Norm { post, .. } => model.reduce_norm(post, t)?,
            Mixing::Hyper { attn, mlp } => {
                model.dump(format_args!("l{li}_attn_out"), w.x.ptr(), t, h)?;
                model.hc_exit_norm(attn, &mlp.norm, t)?;
                model.hc_mix_only(mlp, t, w.hnorm.as_ref().unwrap().ptr(), w.normed.ptr())?;
            }
        }
        self.lap(4)?;
        model.mlp(vi, layer, t)?;
        self.lap(3)?;
        if let Mixing::Hyper { mlp, .. } = &layer.mix {
            model.dump(format_args!("l{li}_mlp_out"), w.x.ptr(), t, h)?;
            let next_norm = model.visits.get(vi + 1).and_then(|nv| {
                let nl = &model.layers[nv.weight];
                if nl.ple.is_some() {
                    return None;
                }
                match &nl.mix {
                    Mixing::Hyper { attn, .. } => Some(&attn.norm),
                    _ => None,
                }
            });
            if let Some(next_w) = next_norm {
                model.hc_exit_norm(mlp, next_w, t)?;
                self.hnorm_ready = true;
            } else {
                model.hc_exit(mlp, t)?;
                self.hnorm_ready = false;
            }
            let streams = w.streams.as_ref().unwrap();
            model.dump(format_args!("l{li}_streams"), streams.ptr(), t, cfg.hc.as_ref().unwrap().count * h)?;
        }
        Ok(())
    }


    fn lap(&mut self, phase: usize) -> Result<()> {
        let Some(profile) = &mut self.profile else { return Ok(()) };
        let model = self.model;
        let stream = &model.stream;
        if profile.synchronous {
            stream.sync()?;
            profile.elapsed[phase] += profile.mark.elapsed().as_secs_f64();
            profile.mark = Instant::now();
        } else if profile.phases.len() < model.prof_events.len() {
            model.prof_events[profile.phases.len()].record(stream)?;
            profile.phases.push(phase as u8);
        }
        Ok(())
    }
}

impl ForwardOps for LayeredStep<'_> {
    fn stages(&self) -> &[Range<usize>] {
        std::slice::from_ref(&self.model.stage_visits)
    }

    fn run_stage(&mut self, visits: Range<usize>) -> Result<()> {
        let model = self.model;
        execution::run_visits(&model.visits, visits, |index, visit| {
            if let Mixing::Wide(ref block) = model.layers[visit.weight].mix {
                return block.run(self, visit);
            }
            self.mix(visit)?;
            self.feed_forward(index, visit)
        })
    }

    fn visits(&self) -> &[BoundVisit] {
        &self.model.visits
    }

    fn begin(&mut self) -> Result<()> {
        let model = self.model;
        // Each worker owns its policy. Reapply on entry so moving a model between threads, or alternating models
        // on one thread, cannot inherit another model's launch policy. Captured graphs retain their chosen kernels.
        unsafe {
            sys::blz_mha_set_f16_accumulate(model.decode_f16 as c_int);
            sys::blz_mha_set_verify(model.verify_mode);
        }
        let (t, n) = (self.rows, self.spans.len());
        let (verify, tree, n_logits) = (self.verify, self.tree, self.n_logits);
        if t == 0 || t > model.meta.max_tokens || n > model.meta.max_seqs || n_logits > model.meta.max_tokens {
            bail!("step of {t} tokens in {n} sequences exceeds the buffers");
        }
        if verify && self.spans.iter().any(|sp| sp.len > model.opts.max_verify) {
            bail!("verify of more than {} rows in a sequence", model.opts.max_verify);
        }
        if tree && (!verify || model.tree_row_bufs.is_none() || self.spans.iter().any(|sp| sp.len > 64)) {
            bail!("tree step without tree verify buffers, outside a verify or wider than 64 rows");
        }
        let s = &model.stream;
        let cfg = &model.cfg;
        let h = cfg.hidden;
        let w = &model.work;
        let m = &model.meta;
        check(
            unsafe {
                sys::blz_set_req_to_token(model.req_to_token.ptr(), model.meta_ptr(m.rt_index), model.meta_ptr(m.locs), t as c_int, s.0)
            },
            "set_req_to_token",
        )?;
        // a later pipeline stage starts from the hidden rows of the stage before it
        if let Some((p, counters)) = model.pp.as_ref().filter(|(p, _)| p.stage > 0) {
            let link = p.prev.as_ref().unwrap();
            check(unsafe { sys::blz_pp_wait(link.dev_ptr::<u64>(), counters.at::<u64>(1), s.0) }, "pipeline receive")?;
            model.pp_rows(link, counters, t, false)?;
        } else {
            check(
                unsafe {
                    sys::blz_embed_gather(model.meta_ptr(m.tokens), t as i64, model.embed.dev_ptr(), cfg.vocab as i64, (h * 2) as i64,
                                          w.residual.ptr(), s.0)
                },
                "embed",
            )?;
        }
        for seg in model.img_segs.borrow().iter().filter(|_| model.pp.as_ref().is_none_or(|(p, _)| p.stage == 0)) {
            let bytes = seg.count * h * 2;
            if (seg.row0 + seg.count) * h > seg.emb.len() || seg.at + seg.count > t {
                bail!("image rows {}..{} do not fit their embedding or the step", seg.row0, seg.row0 + seg.count);
            }
            // pageable host memory: the copy is staged before the call returns, so the embedding may be dropped after
            check(
                unsafe {
                    sys::cudaMemcpyAsync(w.residual.at::<u16>(seg.at * h).cast(), seg.emb.as_ptr().add(seg.row0 * h).cast(), bytes,
                                         sys::MEMCPY_H2D, s.0)
                },
                "image embeddings",
            )?;
        }
        model.prefill_report();
        let synchronous = prefill_profile() && t >= 256;
        let events = !synchronous && t >= 256 && !model.prof_events.is_empty();
        if synchronous || events {
            self.profile = Some(ForwardProfile {
                elapsed: [0.0; 5], phases: Vec::new(), mark: Instant::now(), start: Instant::now(), synchronous,
            });
        }
        if events {
            model.prof_events[0].record(s)?;
            self.profile.as_mut().unwrap().phases.push(4);
        }
        model.ple_request(t, n, verify)?;
        self.lap(0)
    }

    fn finish(&mut self) -> Result<()> {
        let model = self.model;
        let (cfg, w, s, m) = (&model.cfg, &model.work, &model.stream, &model.meta);
        let (h, eps) = (cfg.hidden, cfg.rms_eps);
        let (t, n_logits) = (self.rows, self.n_logits);
        let (sample, need_lse, execution) = (self.sample, self.need_lse, self.execution);
        self.lap(4)?;
        if let Some(profile) = self.profile.take() {
            if profile.synchronous {
                let [ple, attention, gdn, mlp, rest] = profile.elapsed.map(|seconds| seconds * 1e3);
                let elapsed = profile.start.elapsed().as_secs_f64() * 1e3;
                eprintln!(
                    "blaze prefill profile: {t} rows in {elapsed:.0} ms: PLE {ple:.0}, attention {attention:.0}, GDN {gdn:.0}, MLP / experts {mlp:.0}, rest {rest:.0}",
                );
            } else {
                *model.prof_pending.borrow_mut() = Some((profile.phases, t));
            }
        }
        if !matches!(model.final_mix, FinalMix::Wide(_)) {
            model.all_reduce(w.x.ptr(), t * h)?;
        }
        model.prefetch_join()?;
        // a pipeline stage before the last hands its rows on and is done (its first tensor-parallel rank: the rows
        // are the same on every one after the all-reduce)
        if let Some((p, counters)) = model.pp.as_ref().filter(|(p, _)| p.stage + 1 < p.stages) {
            if let Some((w_coeff, count)) = self.pending_wide_write.take() {
                check(unsafe { sys::blz_stream_write(w.streams.as_ref().unwrap().ptr(), w.x.ptr(), w_coeff, t as i32, count as i32, h as i32, s.0) }, "wide residual flush")?;
            }
            if p.tp_rank > 0 {
                return Ok(());
            }
            let link = p.next.as_ref().unwrap();
            let bytes = model.pp_rows(link, counters, t, true)?;
            check(unsafe { sys::blz_pp_signal(link.dev_ptr::<u64>().cast_mut(), counters.at::<u64>(0), bytes as u64, s.0) }, "pipeline send")?;
            return Ok(());
        }
        if let Some(column) = model.final_capture {
            check(unsafe { sys::blz_add(w.x.ptr(), w.residual.ptr(), (t * h) as i64, w.normed.ptr(), s.0) }, "final residual")?;
            model.capture_residual(column, w.normed.ptr(), t)?;
        }
        // the MTP drafter reads the final normed hidden state of every row (aux column 0); the head below takes its rows
        // from there (the sum x + residual is formed here once: the residual stream is updated in place)
        let kept = model.opts.mtp_window > 0 && matches!(model.final_mix, FinalMix::Norm(_) | FinalMix::Wide(_));
        // a hyper-connection model's MTP head reads the final streams
        if model.opts.mtp_window > 0 && let (FinalMix::Hyper(_), Some(streams), Some(hc)) = (&model.final_mix, &w.streams, &cfg.hc) {
            let aux = model.aux.as_ref().ok_or_else(|| anyhow!("MTP without the captured hidden-state buffer"))?;
            check(unsafe { sys::cudaMemcpyAsync(aux.ptr(), streams.ptr::<u16>().cast(), t * hc.count * h * 2, sys::MEMCPY_D2D, s.0) }, "final streams (MTP)")?;
        }
        let pending_wide = self.pending_wide_write.take();
        if kept {
            let aux = model.aux.as_ref().ok_or_else(|| anyhow!("MTP without the captured hidden-state buffer"))?;
            match &model.final_mix {
                FinalMix::Norm(norm) => check(unsafe { sys::blz_rmsnorm(w.x.ptr(), w.residual.ptr(), norm.ptr(), eps, t as c_int, h as c_int, 1, aux.ptr(), s.0) }, "final norm (MTP)")?,
                FinalMix::Wide(reader) => {
                    if let Some((w_coeff, _)) = pending_wide {
                        reader.write_and_run_into(model, t, w_coeff, aux.ptr())?;
                    } else {
                        reader.run_into(model, t, aux.ptr())?;
                    }
                }
                FinalMix::Hyper(_) => {}
            }
        }
        if n_logits > 0 {
            // h = x + residual of the listed rows, normed, through the head, greedy pick.
            let n = n_logits;
            let rows: *const i32 = model.meta_ptr(m.logit_rows);
            match &model.final_mix {
                FinalMix::Wide(_) | FinalMix::Norm(_) if kept => {
                    let aux = model.aux.as_ref().unwrap();
                    check(unsafe { sys::blz_gather_rows(aux.ptr(), h as i64, rows, n as c_int, h as c_int, w.gnormed.ptr(), s.0) }, "gather")?;
                }
                FinalMix::Wide(reader) => {
                    if let Some((w_coeff, _)) = pending_wide {
                        reader.write_and_run_into(model, t, w_coeff, w.normed.ptr())?;
                    } else {
                        reader.run(model, t)?;
                    }
                    check(unsafe {sys::blz_gather_rows(w.normed.ptr(),h as i64,rows,n as i32,h as i32,w.gnormed.ptr(),s.0)},"gather wide readout")?;
                }
                FinalMix::Norm(norm) => {
                    check(unsafe { sys::blz_gather_rows(w.x.ptr(), h as i64, rows, n as c_int, h as c_int, w.gx.ptr(), s.0) }, "gather")?;
                    check(unsafe { sys::blz_gather_rows(w.residual.ptr(), h as i64, rows, n as c_int, h as c_int, w.gres.ptr(), s.0) }, "gather")?;
                    check(unsafe { sys::blz_rmsnorm(w.gx.ptr(), w.gres.ptr(), norm.ptr(), eps, n as c_int, h as c_int, 1, w.gnormed.ptr(), s.0) }, "final norm")?;
                }
                FinalMix::Hyper(mixer) => {
                    let width = cfg.hc.as_ref().unwrap().count * h;
                    let (gs, gh) = (w.gstreams.as_ref().unwrap(), w.ghnorm.as_ref().unwrap());
                    let streams = w.streams.as_ref().unwrap();
                    check(unsafe { sys::blz_gather_rows(streams.ptr(), width as i64, rows, n as c_int, width as c_int, gs.ptr(), s.0) }, "gather")?;
                    model.hc_enter(mixer, n, gs.ptr(), gh.ptr(), w.gnormed.ptr())?;
                }
            }
            if sample {
                return model.sample_candidates(w.gnormed.ptr(), n, need_lse, execution);
            }
            if model.tp.world > 1 && !model.opts.full_logits {
                return model.greedy_sharded(w.gnormed.ptr(), n);
            }
            model.head(w.gnormed.ptr(), n, w.logits.ptr())?;
            model.mask_padding(n, cfg.vocab, 0)?;
            check(unsafe { sys::blz_argmax_bf16(w.logits.ptr(), n as c_int, cfg.vocab as c_int, cfg.vocab as i64, w.next.ptr(), s.0) }, "argmax")?;
        }
        Ok(())
    }
}


impl Model {
    /// The token embedding of a checkpoint as a pinned host table (shared by every rank; the GPUs read the rows
    /// they need over PCIe instead of keeping 1-2.5 GB in VRAM).
    pub(crate) fn load_embedding(dir: &Path, cfg: &ModelConfig) -> Result<HostMapped> {
        let ckpt = Checkpoint::open(dir)?;
        let name = if cfg.mistral.is_some() {
            "tok_embeddings.weight".to_owned()
        } else { format!("{}embed_tokens.weight", ckpt.text_prefix()) };
        let et = ckpt.info(&name)?;
        anyhow::ensure!(et.dtype == Dtype::Bf16 && et.shape == [cfg.vocab, cfg.hidden],
            "{name}: expected BF16 [{}, {}], found {:?} {:?}", cfg.vocab, cfg.hidden, et.dtype, et.shape);
        let mut embed = HostMapped::new(et.bytes())?;
        embed.host_slice_mut().copy_from_slice(ckpt.bytes(&name)?);
        Ok(embed)
    }

    pub(crate) fn load(
        dir: &Path, metadata: &crate::config::CheckpointMetadata, walk: &crate::layer_walk::BoundWalk,
        opts: Options, tp: Tp, embed: Arc<HostMapped>,
    ) -> Result<Self> {
        let mut opts = opts;
        if opts.kv_auto.is_some() {
            opts.max_tokens = KV_PROBE_TOKENS.max(opts.max_chunk);
        }
        let cfg = metadata.model.clone();
        if cfg.mistral.is_some() {
            ensure!(opts.pp.is_none(), "wide residual currently requires a single pipeline stage");
            ensure!(tp.world == 1 || opts.experts.gpu1_gib.unwrap_or(0.0) == 0.0,
                "--expert-gpu1-gib cannot be combined with --tp > 1 (GPU1 is a tensor-parallel rank)");
            ensure!(opts.capture_layers.is_empty(), "wide residual does not support intermediate activation taps");
            ensure!(opts.kv_rotate.kind().is_none(), "plain MQA requires --kv-rotate off");
        }
        if opts.kv_host {
            ensure!(cfg.layers.iter().any(|kind| kind.uses_kv()), "--kv-host: the stage plan has no Attention KV rows to place");
            ensure!((cfg.qsa.is_none() && cfg.mistral.is_none()) || !opts.kv_dtype.uses_tq3(),
                "--kv-host: the sparse Attention gather and row cache do not support rotated TQ3 KV storage");
        }
        let ckpt = Checkpoint::open(dir)?;
        if let Some(plan)=&cfg.mistral { plan.validate(&ckpt,&cfg,false)?; }
        let routed = cfg.routed_layers(&ckpt)?;
        let mx_experts = routed.iter().any(|layer| {
            ckpt.get(&format!("{}layers.{layer}.mlp.experts.0.gate_proj.weight_scale", ckpt.text_prefix()))
                .is_some_and(|s| s.dtype == crate::weights::Dtype::U8)
        });
        let mixed = !routed.is_empty() && routed.len() != cfg.layers.len();
        ensure!(!(mixed || mx_experts) || cfg.mistral.is_some() || opts.mtp_window == 0, "MTP cannot append its routed weights to a mixed expert store");
        let hf_quant = std::fs::read_to_string(dir.join("hf_quant_config.json")).ok().and_then(|s| serde_json::from_str(&s).ok());
        let mut quant = QuantConfig::from_model_config(&metadata.root, hf_quant.as_ref())?;
        quant.set_bf16_as_mxfp8(opts.bf16_weights == crate::linear::Bf16Weights::Mxfp8);
        let stream = Stream::new()?;
        let s = &stream;
        let p = ckpt.text_prefix();
        let (r, w) = (tp.rank, tp.world);
        let shards = cfg.tensor_shards(r, w)?;
        use crate::layer_walk::tensor_channels;
        // VRAM taken by each part of the load (free memory before and after), printed at the end
        let mut vram: Vec<(&str, f64)> = Vec::new();
        let mut free_at = crate::gpu::mem_info()?.0;
        let mut mark = |what: &'static str, s: &Stream| -> Result<()> {
            s.sync()?;
            let f = crate::gpu::mem_info()?.0;
            vram.push((what, free_at.saturating_sub(f) as f64 / (1u64 << 30) as f64));
            free_at = f;
            Ok(())
        };
        if opts.pp.is_some() && opts.mtp_window > 0 {
            bail!("pipeline stages with the MTP head: not supported yet");
        }
        let dims = Dims {
            heads: shards.query.len(),
            kv_heads: shards.kv.len(),
            k_heads: shards.gdn_keys.len(),
            v_heads: shards.gdn_values.len(),
            inter: shards.intermediate.len(),
            vocab: shards.vocab.len(),
        };
        let all = |name: String| (name, Cut::All);
        let rows = |name: String, ranges: Vec<Range<usize>>| (name, if w == 1 { Cut::All } else { Cut::Rows(ranges) });
        let cols = |name: String, range: Range<usize>| (name, if w == 1 { Cut::All } else { Cut::Cols(range) });

        let mut layers = Vec::with_capacity(cfg.layers.len());
        let hd = cfg.attn.head_dim;
        // a pipeline stage loads its own layers; the KV pools and GDN states follow them
        let held = opts.pp.as_ref().map_or(0..cfg.layers.len(), |p| p.layers.clone());
        let layer0 = held.start;
        let moe = matches!(cfg.mlp, MlpConfig::Moe { .. });
        let backbone = if r == 0 {
            logging::stage(format!("{} → GPU{}{}", if moe { "backbone weights (routed experts come later)" } else { "model weights" },
                                   if w > 1 { format!("s 0..{w}, a shard each") } else { crate::gpu::device().unwrap_or(0).to_string() },
                                   if opts.pp.is_some() { format!(", layers {}..{}", held.start, held.end) } else { String::new() }))
                .total(held.len() as f64, "layers")
        } else {
            Stage::none()
        };
        for i in held.clone() {
            if let Some(plan)=&cfg.mistral {
                layers.push(wide::load(&ckpt,&quant,&cfg,plan,&plan.blocks[i],&tp,&shards,s)?);
                backbone.progress((i+1-layer0) as f64);
                continue;
            }
            let l = format!("{p}layers.{i}.");
            let mixer = match cfg.layers[i] {
                LayerKind::Full => {
                    let a = format!("{l}self_attn.");
                    // q_proj rows per head: [query D | gate D]
                    let kv = tensor_channels(&shards.kv, hd);
                    let mut mods = vec![
                        rows(format!("{a}q_proj"), vec![tensor_channels(&shards.query, 2 * hd)]),
                        rows(format!("{a}k_proj"), vec![kv.clone()]),
                        rows(format!("{a}v_proj"), vec![kv]),
                    ];
                    if cfg.qsa.is_some() {
                        mods.push(all(format!("{a}indexer.index_qk_proj")));
                    }
                    let mut qkv = Linear::load(&ckpt, &quant, &mods, s)?;
                    qkv.a16 = opts.prefill_a16 != PrefillA16::None;
                    let index = match &cfg.qsa {
                        Some(_) => Some((
                            load_vec(&ckpt, &format!("{a}indexer.q_layernorm.weight"))?,
                            load_vec(&ckpt, &format!("{a}indexer.k_layernorm.weight"))?,
                        )),
                        None => None,
                    };
                    let attn = Attn {
                        qkv,
                        o: Linear::load(&ckpt, &quant, &[cols(format!("{a}o_proj"), tensor_channels(&shards.query, hd))], s)?,
                        prep: AttentionPrep::Gated {
                            q_norm: load_vec(&ckpt, &format!("{a}q_norm.weight"))?,
                            k_norm: load_vec(&ckpt, &format!("{a}k_norm.weight"))?,
                        },
                        index,
                    };
                    Mixer::Attention(attn)
                }
                LayerKind::Linear => {
                    let gc = cfg.gdn.as_ref().unwrap();
                    let g = format!("{l}linear_attn.");
                    let key_dim = gc.k_heads * gc.k_dim;
                    let vr = &shards.gdn_values;
                    let k = tensor_channels(&shards.gdn_keys, gc.k_dim);
                    let v = tensor_channels(vr, gc.v_dim);
                    // conv channels / in_proj_qkv rows: [q (key heads) | k (key heads) | v (value heads)]
                    let qkv_rows = vec![
                        k.clone(),
                        key_dim + k.start..key_dim + k.end,
                        2 * key_dim + v.start..2 * key_dim + v.end,
                    ];
                    let in_proj = Linear::load_exact(
                        &ckpt,
                        &quant,
                        &[
                            rows(format!("{g}in_proj_qkv"), qkv_rows.clone()),
                            rows(format!("{g}in_proj_z"), vec![v.clone()]),
                            rows(format!("{g}in_proj_b"), vec![vr.clone()]),
                            rows(format!("{g}in_proj_a"), vec![vr.clone()]),
                        ],
                        s,
                    )?;
                    let cut = |v: Vec<Range<usize>>| if w == 1 { None } else { Some(v) };
                    let mut in_proj = in_proj;
                    in_proj.a16 = opts.prefill_a16 == PrefillA16::State;
                    let gdn = Gdn {
                        in_proj,
                        out: Linear::load_exact(&ckpt, &quant, &[cols(format!("{g}out_proj"), v)], s)?,
                        conv_w: load_rows(&ckpt, &format!("{g}conv1d.weight"), cut(qkv_rows).as_deref())?,
                        a_log: load_rows(&ckpt, &format!("{g}A_log"), cut(vec![vr.clone()]).as_deref())?,
                        dt_bias: load_rows(&ckpt, &format!("{g}dt_bias"), cut(vec![vr.clone()]).as_deref())?,
                        norm: load_vec(&ckpt, &format!("{g}norm.weight"))?,
                    };
                    Mixer::Gdn(gdn)
                }
                LayerKind::Relative => bail!("relative attention needs the recurrent execution plan"),
            };
            let m = format!("{l}mlp.");
            let mlp = match routed.binary_search(&i) {
                Ok(expert_slot) => {
                    let has_shared_gate = ckpt.get(&format!("{m}shared_expert_gate.weight")).is_some();
                    let mut gate_mods = vec![all(format!("{m}gate"))];
                    if has_shared_gate {
                        gate_mods.push(all(format!("{m}shared_expert_gate")));
                    }
                    let MlpConfig::Moe { experts, top_k, shared_intermediate, .. } = cfg.mlp else {
                        bail!("routed layer {i} has no HybridMoE geometry");
                    };
                    ensure!(top_k > 0 && top_k <= experts, "layer {i}: invalid top-k {top_k} for {experts} experts");
                    let gate = Linear::load(&ckpt, &quant, &gate_mods, s)?;
                    ensure!(gate.n == experts + usize::from(has_shared_gate) && gate.k == cfg.hidden,
                        "{m} router dimensions differ from the registered expert geometry");
                    let shared = if shared_intermediate > 0 {
                        let gu = Linear::load(&ckpt, &quant,
                            &[all(format!("{m}shared_expert.gate_proj")), all(format!("{m}shared_expert.up_proj"))], s)?;
                        let down = Linear::load(&ckpt, &quant, &[all(format!("{m}shared_expert.down_proj"))], s)?;
                        ensure!(gu.k == cfg.hidden && gu.n == 2 * shared_intermediate && down.n == cfg.hidden && down.k == shared_intermediate,
                            "{m} shared expert projections do not match the configured width {shared_intermediate}");
                        Some(SharedExpert { gu, down, gated: has_shared_gate })
                    } else {
                        ensure!(!has_shared_gate, "{m} shared expert gate requires a nonzero shared expert width");
                        None
                    };
                    Mlp::Moe { expert_slot, gate, shared }
                }
                Err(_) => {
                    let ir = shards.intermediate.clone();
                    let gu = Linear::load(&ckpt, &quant,
                        &[rows(format!("{m}gate_proj"), vec![ir.clone()]), rows(format!("{m}up_proj"), vec![ir.clone()])], s)?;
                    let down = Linear::load(&ckpt, &quant, &[cols(format!("{m}down_proj"), ir)], s)?;
                    ensure!(gu.k == cfg.hidden && down.n == cfg.hidden && gu.n == 2 * down.k,
                        "{m} incompatible dense projection dimensions");
                    Mlp::Dense { gu, down }
                }
            };
            let mix = if cfg.hc.is_some() {
                Mixing::Hyper {
                    attn: load_hc(&ckpt, &format!("{l}attn_hyper_connection."))?,
                    mlp: load_hc(&ckpt, &format!("{l}mlp_hyper_connection."))?,
                }
            } else {
                Mixing::Norm {
                    input: load_vec(&ckpt, &format!("{l}input_layernorm.weight"))?,
                    post: load_vec(&ckpt, &format!("{l}post_attention_layernorm.weight"))?,
                }
            };
            let ple = match &cfg.ple {
                Some(pc) if pc.layers.contains(&i) => {
                    let q = format!("{l}ple.");
                    let e = format!("{q}ple_embedding.");
                    let ple_layer_idx = pc.layers.iter().position(|&li| li == i).unwrap_or(0);
                    let i64s_opt = |n: &str| -> Result<Option<Vec<i64>>> {
                        if ckpt.get(n).is_none() {
                            return Ok(None);
                        }
                        Ok(Some(
                            ckpt.bytes(n)?
                                .chunks_exact(8)
                                .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                                .collect(),
                        ))
                    };
                    let (mult_h, sizes_h, offsets_h) = match (
                        i64s_opt(&format!("{e}layer_multipliers"))?,
                        i64s_opt(&format!("{e}ngram_heads_vocab_sizes"))?,
                        i64s_opt(&format!("{e}ngram_heads_offsets"))?,
                    ) {
                        (Some(m), Some(sz), Some(of)) => (m, sz, of),
                        _ => crate::ngram::ple_hash_tables(
                            cfg.vocab,
                            pc.ngram_size,
                            pc.heads_per_ngram,
                            pc.vocab_size_base,
                            ple_layer_idx,
                            pc.seed,
                        ),
                    };
                    Some(Ple {
                        key: Linear::load(&ckpt, &quant, &[all(format!("{q}key_proj"))], s)?,
                        value: Linear::load(&ckpt, &quant, &[all(format!("{q}value_proj"))], s)?,
                        norm_key: load_vec(&ckpt, &format!("{q}norm_key.weight"))?,
                        norm_query: load_vec(&ckpt, &format!("{q}norm_query.weight"))?,
                        norm_conv: load_vec(&ckpt, &format!("{q}norm_conv.weight"))?,
                        conv_w: load_vec(&ckpt, &format!("{q}conv1d.weight"))?,
                        mult: DevBuf::from_slice(&mult_h)?,
                        sizes: DevBuf::from_slice(&sizes_h)?,
                        offsets: DevBuf::from_slice(&offsets_h)?,
                        host_hash: (mult_h, sizes_h, offsets_h),
                    })
                }
                _ => None,
            };
            layers.push(Layer {
                mixer,
                mix,
                ple,
                mlp,
            });
            backbone.progress((i + 1 - layer0) as f64);
        }
        let stage = opts.pp.as_ref().map_or(0, |p| p.stage);
        let visits: Vec<_> = walk.on_stage(stage).copied().collect();
        ensure!(!visits.is_empty(), "pipeline stage {stage} has no bound visits");
        let crate::layer_walk::StateSlots { kv: n_full, recurrent: n_gdn } = walk.state[stage];
        let final_mix = if cfg.mistral.is_some() {
            FinalMix::Wide(wide::Reader::final_read(&ckpt)?)
        } else if cfg.hc.is_some() {
            FinalMix::Hyper(load_hc(&ckpt, &format!("{p}hyper_connection_mixer."))?)
        } else {
            FinalMix::Norm(load_vec(&ckpt, &format!("{p}norm.weight"))?)
        };
        let lm_name = if cfg.mistral.is_some() { "output".to_owned() } else if cfg.tie_embeddings { format!("{p}embed_tokens") } else { "lm_head".into() };
        // the head on the last stage only
        let lm_head = if opts.pp.as_ref().is_some_and(|p| p.stage + 1 < p.stages) {
            Linear::empty(cfg.vocab, cfg.hidden)
        } else {
            Linear::load(&ckpt, &quant, &[rows(lm_name, vec![shards.vocab])], s)?
        };

        let (freqs, rope_scale) = inv_freq(&cfg);
        let mrope_comp = DevBuf::from_slice(&mrope_components(&cfg.rope))?;
        let inv_freq = DevBuf::from_slice(&freqs)?;
        mark("weights (no routed experts)", s)?;
        backbone.done(format!("{} layers, {n_full} softmax + {n_gdn} GDN visits, and the LM head", held.len()));
        let buffers = if r == 0 { logging::stage("KV cache, recurrent states, activation buffers") } else { Stage::none() };

        // KV pools for every softmax layer, GDN states for every linear layer, this rank's heads.
        let kv_row = KvRow::new(opts.kv_dtype, dims.kv_heads, hd)?;
        let (kv, qsa_comp) = alloc_kv(&opts, &cfg, kv_row, n_full, s)?;
        let kv_global = DevBuf::from_slice(&[1.0f32])?;
        let state_rows = opts.max_seqs.checked_add(opts.cache_rows).context("sequence state row count overflows")?;
        let _total_state_rows = state_rows.checked_add(opts.host_cache_rows).context("host prefix-cache state row count overflows")?;
        let host_cache_rows = opts.host_cache_rows;
        let mut qsa_ring = Vec::new();
        let (mut qsa_record, mut qsa_ring_save) = (Vec::new(), Vec::new());
        if let Some(q) = &cfg.qsa {
            for _ in 0..n_full {
                qsa_ring.push(DevBuf::zeroed(state_rows * q.compress_ratio * q.head_dim * 2, s)?);
                if opts.max_verify > 0 {
                    qsa_record.push(DevBuf::zeroed(opts.verify_rows() * q.head_dim * 2, s)?);
                    qsa_ring_save.push(DevBuf::zeroed(opts.max_seqs * q.compress_ratio * q.head_dim * 2, s)?);
                }
            }
        }
        let qsa_commit_buffers = if qsa_ring_save.is_empty() {
            None
        } else {
            let buffers: Vec<_> = qsa_ring.iter().zip(&qsa_ring_save).zip(&qsa_record)
                .map(|((ring, save), rec)| [ring.ptr::<u16>() as usize, save.ptr::<u16>() as usize, rec.ptr::<u16>() as usize])
                .collect();
            Some(DevBuf::from_slice(&buffers)?)
        };
        mark("KV pools + QSA keys", s)?;
        let ple_record = match (&cfg.ple, &cfg.hc, opts.max_verify > 0) {
            (Some(_), Some(hc), true) => Some(DevBuf::zeroed(opts.verify_rows() * hc.count * cfg.hidden * 2, s)?),
            _ => None,
        };
        let req_to_token = DevBuf::zeroed(opts.max_seqs * cfg.max_positions.min(opts.max_tokens) * 4, s)?;
        let (mut conv_state, mut rec_state) = (Vec::new(), Vec::new());
        if let Some(g) = &cfg.gdn {
            let channels = cfg.conv_channels(dims.k_heads,dims.v_heads);
            for _ in 0..n_gdn {
                conv_state.push(DevBuf::zeroed(state_rows * channels * (g.conv_kernel - 1) * 2, s)?);
                rec_state.push(DevBuf::zeroed(state_rows * dims.v_heads * g.k_dim * g.v_dim * 4, s)?);
            }
        }

        let mut records = Vec::new();
        if cfg.gdn.is_some() && opts.max_verify > 0 {
            let channels = cfg.conv_channels(dims.k_heads,dims.v_heads);
            let updates = cfg.delta_updates();
            for _ in 0..n_gdn {
                records.push([
                    DevBuf::zeroed(opts.verify_rows() * channels * 2, s)?,
                    DevBuf::zeroed(opts.verify_rows() * dims.v_heads * 4, s)?,
                    DevBuf::zeroed(opts.verify_rows() * dims.v_heads * updates * 4, s)?,
                ]);
            }
        }
        let commit_meta = DevBuf::zeroed(opts.max_seqs.max(1) * 32, s)?;
        let commit_staging = RefCell::new(HostMapped::new(opts.max_seqs.max(1) * 32)?);
        let gdn_commit_ptrs = if cfg.gdn.is_some() && !records.is_empty() {
            let gdn_visits: Vec<_> = visits.iter().filter(|v| matches!(layers[v.weight].mixer, Mixer::Gdn(_))).collect();
            if gdn_visits.is_empty() {
                None
            } else {
                let count = gdn_visits.len();
                let mut ptrs: Vec<usize> = Vec::with_capacity(count * 6);
                for v in &gdn_visits { ptrs.push(records[v.slot][0].ptr::<u8>() as usize); }
                for v in &gdn_visits {
                    let Mixer::Gdn(g) = &layers[v.weight].mixer else { unreachable!() };
                    ptrs.push(g.conv_w.ptr::<u8>() as usize);
                }
                for v in &gdn_visits { ptrs.push(conv_state[v.slot].ptr::<u8>() as usize); }
                for v in &gdn_visits { ptrs.push(records[v.slot][1].ptr::<u8>() as usize); }
                for v in &gdn_visits { ptrs.push(records[v.slot][2].ptr::<u8>() as usize); }
                for v in &gdn_visits { ptrs.push(rec_state[v.slot].ptr::<u8>() as usize); }
                Some((DevBuf::from_slice(&ptrs)?, count))
            }
        } else {
            None
        };
        mark("KV table, GDN states, verify records", s)?;
        // PLE: the n-gram table stays in its safetensors file, rows read on demand by CPU threads.
        let (mut ple_table, mut ple_state) = (None, None);
        // a pipeline stage without the PLE layer has none of it
        if let (Some(pc), Some(hc)) = (&cfg.ple, &cfg.hc)
            && pc.layers.iter().all(|l| held.contains(l))
        {
            if pc.layers.len() != 1 {
                bail!("PLE on {} layers (one supported)", pc.layers.len());
            }
            let ple_prefix = format!("{p}layers.{}.ple.ple_embedding.ngram_embedding.", pc.layers[0]);
            let shard0 = format!("{ple_prefix}shard_0.weight");
            let shard0_file = ckpt.info(&shard0)?.file;
            // Fast path: if every shard (and optional weight_scale) lives in one safetensors file, pass that file;
            // otherwise pass the checkpoint directory so PleService opens all backing shard files seamlessly!
            let single_file = ckpt
                .tensors
                .iter()
                .filter(|(k, _)| k.starts_with(&ple_prefix))
                .all(|(_, info)| info.file == shard0_file);
            let ple_path: &Path = if single_file { &ckpt.files[shard0_file] } else { dir };
            let cpath = CString::new(ple_path.to_string_lossy().as_bytes())?;
            let max_ids = opts.max_chunk.max(opts.max_seqs).max(opts.verify_rows())
                .checked_mul(2).and_then(|n| n.checked_mul(pc.heads_per_ngram))
                .and_then(|n| c_int::try_from(n).ok()).context("PLE batch exceeds the 32-bit row table capacity")?;
            let mut table = null_mut();
            let mut err = vec![0i8; 512];
            if unsafe { sys::blz_ple_create(cpath.as_ptr(), max_ids, c_int::try_from(opts.ple_threads)?, opts.ple_cache_gib, &mut table, err.as_mut_ptr().cast(), err.len()) } != 0 {
                let msg = unsafe { std::ffi::CStr::from_ptr(err.as_ptr().cast()) }.to_string_lossy().into_owned();
                bail!("PLE table: {msg}");
            }
            let table = PleTable(table);
            let row_dim = unsafe { sys::blz_ple_row_dim(table.0) } as usize;
            if row_dim * 2 * pc.heads_per_ngram != pc.embed_dim {
                bail!("PLE rows of {row_dim} values for a {}-wide embedding", pc.embed_dim);
            }
            let channels = hc.count * cfg.hidden;
            let state_len = (pc.conv_kernel - 1) * pc.ngram_size;
            let conv = DevBuf::zeroed(state_rows * channels * state_len * 2, s)?;
            let eos = cfg.eos.ok_or_else(|| anyhow!("PLE needs eos_token_id"))?;
            let hist = DevBuf::from_slice(&vec![eos; state_rows * 2])?;
            ple_table = Some(table);
            ple_state = Some((conv, hist));
        }
        let meta = MetaLayout::new(
            opts.max_chunk.max(opts.max_seqs).max(opts.verify_rows()),
            opts.max_seqs,
            opts.max_seqs.max(opts.verify_rows()),
            cfg.vocab,
        );
        mark("PLE", s)?;
        let dsa=dsa::Cache::alloc(&cfg,meta.max_tokens,opts.max_tokens,n_full,s)?;
        // the MTP head of a hyper-connection model reads the final streams (every one), else hidden-wide slots
        let aux_columns = if opts.mtp_window > 0 { cfg.hc.as_ref().map_or(1, |hc| hc.count) } else { opts.capture_layers.len() };
        let aux_width = aux_columns * cfg.hidden;
        let final_capture = opts.capture_layers.iter().position(|&tap| tap == cfg.walk.visits.len());
        let aux = if aux_width == 0 { None } else { Some(DevBuf::zeroed(meta.max_tokens * aux_width * 2, s)?) };
        mark("captured hidden states", s)?;
        let (mut tree_scratch, mut tree_row_bufs, mut tree_kv_bufs) = (None, None, None);
        if opts.tree_levels > 0 && opts.max_verify > 0 {
            if cfg.qsa.is_some() || cfg.ple.is_some() {
                bail!("draft trees with QSA or PLE layers are not supported");
            }
            if let Some(g) = &cfg.gdn {
                let floats = unsafe { sys::blz_gdn_tree_scratch_floats(opts.max_seqs as c_int, dims.v_heads as c_int, g.v_dim as c_int, opts.tree_levels as c_int) };
                tree_scratch = Some(DevBuf::zeroed(floats * 4, s)?);
            }
            let mut rows: Vec<sys::blz_row_buf> = Vec::new();
            if let Some(a) = &aux {
                rows.push(sys::blz_row_buf { ptr: a.ptr(), row_bytes: (aux_width * 2) as i64 });
            }
            if cfg.gdn.is_some() {
                let channels = cfg.conv_channels(dims.k_heads,dims.v_heads);
                let updates = cfg.delta_updates();
                for [qkv, gg, beta] in &records {
                    rows.push(sys::blz_row_buf { ptr: qkv.ptr(), row_bytes: (channels * 2) as i64 });
                    rows.push(sys::blz_row_buf { ptr: gg.ptr(), row_bytes: (dims.v_heads * 4) as i64 });
                    rows.push(sys::blz_row_buf { ptr: beta.ptr(), row_bytes: (dims.v_heads * updates * 4) as i64 });
                }
            }
            let mut kvb = kv_row_bufs(&kv, kv_row);
            if let Some(d) = &dsa {
                d.append_tree_kv_bufs(&mut kvb);
            }
            if rows.iter().chain(&kvb).any(|b| b.row_bytes % 4 != 0) {
                bail!("draft trees: a row of a moved buffer is not a multiple of 4 bytes");
            }
            tree_row_bufs = Some((DevBuf::from_slice(&rows)?, rows.len()));
            tree_kv_bufs = Some((DevBuf::from_slice(&kvb)?, kvb.len()));
        }
        let tree_pairs = DevBuf::zeroed(opts.max_seqs.max(1) * 5 * opts.max_verify.max(1) * 4, s)?;
        mark("draft-tree scratch", s)?;
        let tokenizer = crate::text::Text::tokenizer_json_path(dir);
        let valid_ids = if tokenizer.is_file() {
            crate::text::Text::valid_token_ids(&tokenizer, cfg.vocab)?
        } else {
            vec![u32::MAX; cfg.vocab.div_ceil(32)]
        };
        let work = Self::alloc_work(&cfg, &dims, w, &layers, &opts, &meta, &valid_ids, s)?;
        mark("activations (chunk + head rows)", s)?;
        if tp.rank == 0 {
            let mut big = work.sizes();
            big.sort_by(|a, b| b.1.cmp(&a.1));
            let top: Vec<String> = big.iter().take(10).map(|(k, b)| format!("{k} {:.0} MiB", *b as f64 / (1u64 << 20) as f64)).collect();
            eprintln!("blaze: largest activation buffers: {}", top.join(", "));
        }
        // Scratch NVFP4 weights are widened into for prefill GEMMs.
        let mut scratch_elems = lm_head.scratch_elems();
        for l in &layers {
            scratch_elems = scratch_elems.max(l.projections().map(Linear::scratch_elems).max().unwrap_or(0));
        }
        let scratch = DevBuf::new(scratch_elems.max(1) * 2)?;
        let mut gemm = null_mut();
        if unsafe { sys::blz_gemm_create(&mut gemm) } != 0 {
            bail!("cuBLAS init failed");
        }
        s.sync()?;
        mark("widening scratch + cuBLAS", s)?;
        buffers.done("");
        if tp.rank == 0 {
            let mut rows: Vec<(String, String)> = vram.iter().filter(|v| v.1 >= 0.005).map(|(k, g)| (k.to_string(), format!("{g:6.2} GiB"))).collect();
            let used: f64 = vram.iter().map(|v| v.1).sum();
            rows.push(("free now".into(), format!("{:6.2} GiB", free_at as f64 / (1u64 << 30) as f64)));
            logging::block(Level::Info, "memory", &format!("VRAM of GPU{} so far: {used:.2} GiB in these parts", crate::gpu::device().unwrap_or(0)), &rows);
        }

        let mut num_sms: c_int = 0;
        let mut dev: c_int = 0;
        unsafe {
            unsafe extern "C" {
                fn cudaGetDevice(device: *mut c_int) -> c_int;
            }
            cudaGetDevice(&mut dev);
            sys::cudaDeviceGetAttribute(&mut num_sms, sys::ATTR_MULTIPROCESSOR_COUNT, dev);
        }

        let rank = tp.rank;
        // prefill: FP16 accumulation where the GPU runs it twice as fast (the shared dequantization keeps the kernel on the
        // tensor cores); decode / verify only where the codes also convert in hardware (SM 12.x: on SM 8.x each warp
        // converts in software and the kernel waits on the ALUs, not the MMAs)
        let attn_f16 = opts.attn_f16_acc.unwrap_or_else(crate::gpu::fast_f16_accumulate);
        let decode_f16 = opts.attn_f16_acc.unwrap_or(crate::gpu::compute_capability().0 == 12);
        unsafe { sys::blz_mha_set_f16_accumulate(decode_f16 as c_int) };
        // Promote only the measured SM120 / GQA6 geometry; other GPUs and groups retain the existing policy.
        let paired_auto = crate::gpu::compute_capability() == (12, 0) && dims.heads / dims.kv_heads == 6;
        let verify_mode = opts.verify_attention.resolve(attn_f16, paired_auto);
        unsafe { sys::blz_mha_set_verify(verify_mode) };
        let mut kv_rotate = opts.kv_rotate.kind().filter(|_| cfg.qsa.is_none() && matches!(cfg.attn.head_dim, 64 | 128 | 256 | 512));
        if opts.kv_dtype.uses_tq3() {
            ensure!(cfg.qsa.is_none() && cfg.attn.head_dim == 256, "--kv-cache-dtype tq3 needs dense softmax layers with a head of 256");
            ensure!(opts.kv_rotate != KvRotate::Off, "--kv-rotate off: tq3 KV requires rotated keys and values");
            if kv_rotate.is_none() {
                if tp.rank == 0 {
                    eprintln!("blaze: --kv-cache-dtype tq3 quantizes rotated rows: --kv-rotate hadamard");
                }
                kv_rotate = Some(0);
            }
        }
        ensure!(matches!(opts.kv_rotate, KvRotate::Off | KvRotate::Auto) || kv_rotate.is_some(),
            "--kv-rotate {:?}: KV rotation requires dense softmax Attention with head dimension 64, 128, 256 or 512", opts.kv_rotate);
        let prefill_kernel = PagedAttention::bind_prefill(opts.prefill_attention, opts.kv_dtype, cfg.attn.head_dim, dims.heads, dims.kv_heads);
        let qsa_options = if cfg.qsa.is_some() { crate::attention::sparse::SparseOptions::load()? } else { Default::default() };
        let mut model = Self {
            cfg,
            dims,
            tp,
            layers,
            stage_visits: 0..visits.len(),
            final_capture,
            visits,
            layer0,
            pp: match opts.pp.clone() {
                Some(p) => Some((p, DevBuf::zeroed(16, s)?)),
                None => None,
            },
            pp_seq: Cell::new(0),
            prof_events: (0..if crate::logging::options().profile_prefill { PROF_EVENTS } else { 0 })
                .map(|_| crate::gpu::TimedEvent::new()).collect::<Result<_>>()?,
            prof_pending: RefCell::new(None),
            dump_dir: std::env::var_os("BLAZE_DUMP").map(PathBuf::from),
            pp_fault: std::env::var("BLAZE_PP_FAULT").ok().and_then(|v| v.parse().ok()),
            final_mix,
            lm_head,
            ple_table,
            ple_state,
            embed,
            moe: None,
            mtp_moe_layer: None,
            lin: LinCtx::bind(gemm, scratch.ptr(), scratch_elems, rank, opts.gemm),
            _scratch: scratch,
            inv_freq,
            rope_scale,
            kv,
            kv_global,
            qsa_options,
            dsa,
            qsa_comp,
            qsa_ring,
            ple_record,
            qsa_record,
            _qsa_ring_save: qsa_ring_save,
            qsa_commit_buffers,
            req_to_token,
            host_kv: None,
            conv_state,
            rec_state,
            records,
            commit_meta,
            commit_staging,
            tree_scratch,
            tree_row_bufs,
            tree_kv_bufs,
            tree_pairs,
            commit_graphs: GraphCache::new(if opts.draft_graphs { opts.max_seqs } else { 0 }),
            gdn_commit_ptrs,
            aux,
            work,
            meta,
            score_logits: None,
            stream,
            pf_bytes: opts.l2_prefetch_mib.unwrap_or_else(|| crate::gpu::l2_bytes()
                .map_or(4, |bytes| (bytes / 12 + (1 << 19)) >> 20))
                .checked_mul(1 << 20).context("--l2-prefetch-mib: Linear prefetch size overflows")?,
            pf_stream: Stream::new()?,
            pf_fork: Event::new()?,
            pf_join: Event::new()?,
            pf_active: Cell::new(false),
            opts,
            num_sms: num_sms.max(1) as usize,
            attn_f16,
            prefill_kernel,
            decode_f16,
            attn_policy: Vec::new(),
            kv_rotate,
            verify_mode,
            mrope_step: Cell::new(false),
            img_segs: Default::default(),
            mrope_comp,
            vram_state_rows: state_rows,
            host_state: RefCell::new(vec![None; host_cache_rows]),
        };
        // the tensor-core GEMVs' launches for this device and these shapes (cached; measured once per new shape)
        let mut weights = model.lm_head.tune_weights();
        for l in &model.layers {
            for lin in l.projections() {
                weights.extend(lin.tune_weights());
            }
        }
        let t0 = std::time::Instant::now();
        let tuned = model.lin.tune.tune(&weights, model.lin.gemm, &model.stream)?;
        let gemv_secs = t0.elapsed().as_secs_f64();
        if let Some(auto) = model.opts.kv_auto.clone() {
            model.size_kv(&auto)?;
        }
        let t1 = std::time::Instant::now();
        let measured = model.tune_attention()?;
        if model.tp.rank == 0 {
            let (major, minor) = crate::gpu::compute_capability();
            let fa2 = model.prefill_kernel == PrefillKernel::Flash && model.cfg.qsa.is_none();
            let prefill_f16 = if fa2 { model.attn_f16 } else { model.decode_f16 };
            let prefill_path = if model.cfg.qsa.is_some() { "QSA tensor-core sparse prefill (NVFP4 KV) + FA2 below budget" }
                else if fa2 { "FlashAttention-2 for spans >= 64 tokens" } else { "split decode path" };
            let acc = |f16: bool| if f16 { "FP16 accumulation in short runs (summed in FP32)" } else { "FP32 accumulation" };
            let mut rows = vec![
                ("prefill GEMMs".to_string(), model.lin.describe()),
                ("prefill attention".to_string(), format!("{prefill_path}, {}", acc(prefill_f16))),
                ("decode attention".to_string(), format!("register kernel, {}", acc(model.decode_f16))),
                ("verify attention".to_string(), format!("dense causal NVFP4: {} (other geometries: the register kernel)", match model.verify_mode {
                    0 => "register kernel",
                    1 => "shared dequantization, FP32, > 48 rows",
                    2 => "shared dequantization, FP16, > 48 rows",
                    3 => "experimental paired warps, FP32, > 16 rows",
                    4 => "experimental paired warps, FP16, > 16 rows",
                    5 => "paired warps, FP32, > 48 rows; register kernel for shorter calls",
                    _ => "paired warps, FP16, > 48 rows; register kernel for shorter calls",
                })),
            ];
            if !model.attn_policy.is_empty() {
                let lens: Vec<String> = model.attn_policy.iter().enumerate()
                    .filter_map(|(q, c)| c.map(|c| format!("{q}: {} x{}", c.describe(), c.splits))).collect();
                rows.push(("verify by query length".into(), format!("{} ({})", lens.join(", "), if measured > 0 {
                    format!("measured now in {:.1} s", t1.elapsed().as_secs_f64()) } else { "from the cache".into() })));
            }
            rows.push(("GEMV launches".into(), if tuned > 0 { format!("{tuned} weight shapes measured now in {gemv_secs:.1} s") } else { "from the cache".into() }));
            if model.opts.bf16_weights == crate::linear::Bf16Weights::Mxfp8 {
                let (cnt, orig_bytes) = quant.bf16_quantized_stats();
                let orig_gib = orig_bytes as f64 / (1u64 << 30) as f64;
                let mx_gib = orig_gib * (17.0 / 32.0);
                rows.push(("--bf16-weights".into(), format!("mxfp8: {cnt} projections, {orig_gib:.2} GiB BF16 -> {mx_gib:.2} GiB MXFP8 ({:.2} GiB VRAM freed; heads/routers/GDN/small gates stay BF16)", orig_gib - mx_gib)));
            }
            if model.opts.prefill_a16 != PrefillA16::None {
                let (mut on, mut all) = (0, 0);
                for l in &model.layers {
                    let [input, _] = l.mixer.projections();
                    all += input.a16 as usize;
                    on += input.a16_applies() as usize;
                }
                rows.push(("--prefill-a16".into(), format!("{on} of {all} projections on the W4A16 GEMM (the others' scales leave FP16: W4A4)")));
            }
            logging::block(Level::Info, "kernels", &format!("kernels for SM {major}.{minor} ({num_sms} SMs)"), &rows);
        }
        if model.opts.kv_host && (model.cfg.qsa.is_some() || model.cfg.mistral.is_some()) {
            let st = if model.tp.rank == 0 { logging::stage("KV cache in pinned host RAM") } else { Stage::none() };
            model.init_host_kv()?;
            st.done("");
        }
        let routed_range = routed.partition_point(|&layer| layer < held.start)..routed.partition_point(|&layer| layer < held.end);
        let owns_moe = model.cfg.mistral.is_none() || model.tp.rank == 0;
        if let MlpConfig::Moe { top_k, experts, intermediate, .. } = model.cfg.mlp
            && owns_moe
            && (!routed_range.is_empty() || model.opts.mtp_window > 0)
        {
            let store = if let Some(plan)=&model.cfg.mistral {
                plan.prepare(&ckpt,&model.cfg,model.cfg.mtp_layers>0)?
            } else if (mixed || mx_experts) && ckpt.get("blaze.rg16_v1.records").is_none() {
                crate::expert_rg16::per_expert_store(&ckpt, &routed, experts, model.cfg.hidden, intermediate)?
            } else {
                dir.to_path_buf()
            };
            let engine = model.start_moe(dir, &store, routed_range.clone(), top_k)?;
            let mut held = engine.layers();
            if model.opts.mtp_window > 0 {
                held -= 1;
                model.mtp_moe_layer = Some(held as usize);
            }
            ensure!(routed_range.end <= held.max(0) as usize,
                "expert store holds {held} layers but the plan needs routed slots {routed_range:?}");
            model.moe = Some(engine);
        }
        Ok(model)
    }

    /// The readers of a KV pool in host memory (--kv-host): a row cache per softmax layer of four selections per live
    /// sequence (decode tokens select mostly the same rows), the compact pool of GATHER_ROWS rows, the staging pool of one
    /// sequence's prefix.
    fn init_host_kv(&mut self) -> Result<()> {
        let s = &self.stream;
        let budget = self.qsa_budget();
        let kv_row = KvRow::new(self.opts.kv_dtype, self.dims.kv_heads, self.cfg.attn.head_dim)?;
        ensure!(
            self.opts.kv_dtype.host_align_ok(self.dims.kv_heads, self.cfg.attn.head_dim),
            "--kv-host: KV cache dtype {} is incompatible with kv_heads={} head_dim={}",
            self.opts.kv_dtype.name(),
            self.dims.kv_heads,
            self.cfg.attn.head_dim
        );
        let lines = (4 * budget * self.opts.max_seqs.max(1)).next_power_of_two();
        let ks_cache = if kv_row.k.scales > 0 { lines * kv_row.k.scales } else { 4 };
        let vs_cache = if kv_row.v.scales > 0 { lines * kv_row.v.scales } else { 4 };
        let mut caches = Vec::new();
        for _ in 0..self.kv.len() {
            let tag = DevBuf::new(lines * 4)?;
            check(unsafe { sys::cudaMemsetAsync(tag.ptr(), 0xff, lines * 4, s.0) }, "row cache tags")?;
            caches.push([
                tag,
                DevBuf::new(lines * kv_row.k.codes)?,
                DevBuf::new(lines * kv_row.v.codes)?,
                DevBuf::new(ks_cache)?,
                DevBuf::new(vs_cache)?,
            ]);
        }
        let stage_all = std::env::var_os("BLAZE_KV_HOST_STAGE_ALL").is_some();
        let crow = GATHER_ROWS * QSA_TABLE_STRIDE;
        let ht_cap = (2 * crow).next_power_of_two();
        let scratch_rows = if stage_all { crow.max(self.ctx_stride()) } else { crow };
        let ks_scratch = if kv_row.k.scales > 0 { scratch_rows * kv_row.k.scales } else { 4 };
        let vs_scratch = if kv_row.v.scales > 0 { scratch_rows * kv_row.v.scales } else { 4 };
        let scratch = [
            DevBuf::new(scratch_rows * kv_row.k.codes)?,
            DevBuf::new(scratch_rows * kv_row.v.codes)?,
            DevBuf::new(ks_scratch)?,
            DevBuf::new(vs_scratch)?,
        ];
        let identity: Vec<i32> = (0..scratch_rows as i32).collect();
        self.host_kv = Some(HostKv {
            use_cache: std::env::var_os("BLAZE_KV_HOST_NOCACHE").is_none(),
            stage_all,
            scratch_rows,
            caches,
            lines,
            scratch,
            identity: DevBuf::from_slice(&identity)?,
            ht_key: DevBuf::new(ht_cap * 4)?,
            ht_val: DevBuf::new(ht_cap * 4)?,
            ht_cap,
            unique_slots: DevBuf::new(crow * 4)?,
            unique_n: DevBuf::zeroed(4, s)?,
            remapped: DevBuf::new(PREFILL_GATHER_ROWS * QSA_TABLE_STRIDE * 4)?,
            fills: DevBuf::new(crow * 12)?,
            fill_n: DevBuf::zeroed(4, s)?,
        });
        s.sync()?;
        if self.tp.rank == 0 {
            let gib = (1u64 << 30) as f64;
            let pool: usize = self.kv.iter().flatten().map(DevBuf::bytes).sum();
            let cache_vram = self.kv.len() * (lines * (kv_row.k.codes + kv_row.v.codes + 4) + ks_cache + vs_cache);
            let scratch_vram = scratch_rows * (kv_row.k.codes + kv_row.v.codes) + ks_scratch + vs_scratch;
            eprintln!(
                "blaze: KV in host memory ({}): {:.2} GiB pinned; VRAM {:.2} GiB of row caches ({lines} rows a layer), {:.2} GiB shared staging and gather pool",
                self.opts.kv_dtype.name(),
                pool as f64 / gib,
                cache_vram as f64 / gib,
                scratch_vram as f64 / gib
            );
        }
        Ok(())
    }

    /// Bytes of KV cache state one token takes on this rank (pools, QSA index keys, its req_to_token entry while the
    /// context grows, QSA score rows; with --kv-host the pools are host memory and count apart, `host_kv_token_bytes`).
    fn kv_token_bytes(&self, pool_bytes: usize) -> usize {
        let n_full = self.kv.len();
        let pools = if self.opts.kv_host { 0.0 } else { 1.0 };
        let mut b = pools * pool_bytes as f64;
        if self.dsa.is_some() { b += (n_full*dsa::ROW_BYTES) as f64; }
        if let Some(q) = &self.cfg.qsa {
            b += (n_full * q.head_dim * 2) as f64 / q.compress_ratio as f64 + (QSA_SCORE_ROWS * 4) as f64 / q.compress_ratio as f64;
        }
        b as usize + self.opts.max_seqs * 4 + 1
    }

    fn later_vram(&self, routed: bool) -> usize {
        let input_rank = self.tp.rank == 0 && self.pp.as_ref().is_none_or(|(p, _)| p.stage == 0);
        let vision = if input_rank && (!routed || self.opts.vision_gpu) { self.opts.vision_vram } else { 0 };
        self.opts.later_vram.get(self.tp.rank).copied().unwrap_or(0) + vision
    }

    /// --kv-tokens auto: the KV pools from the VRAM left on this rank (KvAuto), agreed with the other ranks, and the
    /// token-sized buffers made again at that size. A model with routed experts gives the KV at most half of what is
    /// left (the experts' slots take the rest; --kv-tokens sets it exactly), capped at the contexts it can serve.
    fn size_kv(&mut self, auto: &KvAuto) -> Result<()> {
        let s = &self.stream;
        s.sync()?;
        let (free, _) = crate::gpu::mem_info()?;
        let gib = (1u64 << 30) as f64;
        let moe = matches!(self.cfg.mlp, MlpConfig::Moe { .. });
        let later = self.later_vram(moe);
        let reserve = (self.opts.reserve_gib * gib) as usize;
        // the variable token-sized probe pools are given back: they count as free (fixed DSA score/work buffers stay)
        let probe: usize = self.kv.iter().flatten().map(DevBuf::owned_bytes).sum::<usize>()
            + self.qsa_comp.iter().map(DevBuf::bytes).sum::<usize>()
            + self.dsa.as_ref().map_or(0, dsa::Cache::token_layer_bytes);
        let kv_row = KvRow::new(self.opts.kv_dtype, self.dims.kv_heads, self.cfg.attn.head_dim)?;
        // HostKv row caches + shared gather scratch are allocated right after size_kv on sparse --kv-host models.
        let host_kv_vram = if self.opts.kv_host && (self.cfg.qsa.is_some() || self.cfg.mistral.is_some()) {
            let lines = (4 * self.qsa_budget() * self.opts.max_seqs.max(1)).next_power_of_two();
            let row_bytes = kv_row.k.codes + kv_row.v.codes + kv_row.k.scales + kv_row.v.scales + 4;
            let caches = self.kv.len() * lines * row_bytes;
            let crow = GATHER_ROWS * QSA_TABLE_STRIDE;
            let remap_elems = PREFILL_GATHER_ROWS * QSA_TABLE_STRIDE;
            let scratch = crow * (kv_row.k.codes + kv_row.v.codes + kv_row.k.scales + kv_row.v.scales)
                + (3 * crow + remap_elems + 4 * (2 * crow).next_power_of_two()) * 4;
            caches + scratch
        } else {
            0
        };
        let budget = (free + probe).saturating_sub(later + reserve + host_kv_vram);
        let pool_bytes = kv_row.pools(self.kv.len())?.paired_bytes()?;
        let per_token = self.kv_token_bytes(pool_bytes);
        let positions = self.cfg.max_positions;
        // contexts the pools serve at most: every live sequence and every prompt-cache snapshot at full length
        let cap = (self.opts.max_seqs + self.opts.cache_rows + self.opts.host_cache_rows).max(1) * positions;
        let mut tokens = budget / per_token;
        let host = self.opts.kv_host;
        if host {
            // pools in pinned RAM: every live sequence at full length, within an eighth of the available RAM (the
            // experts' pinned copies take the most of it)
            let avail = crate::gpu::host_available_bytes().unwrap_or(16usize << 30);
            tokens = tokens.min(self.opts.max_seqs.max(1) * positions);
            auto.host_budget.fetch_min(avail / 8, std::sync::atomic::Ordering::SeqCst);
            let mut current = auto.host_bytes_per_token.load(std::sync::atomic::Ordering::SeqCst);
            loop {
                let next = current.checked_add(pool_bytes).ok_or_else(|| anyhow!("host KV size per token overflows"))?;
                match auto.host_bytes_per_token.compare_exchange_weak(
                    current, next, std::sync::atomic::Ordering::SeqCst, std::sync::atomic::Ordering::SeqCst,
                ) {
                    Ok(_) => break,
                    Err(observed) => current = observed,
                }
            }
        } else if moe {
            // every GiB of expert slots speeds up every token, KV beyond the contexts in use none: MOE_AUTO_CONTEXT
            // tokens shared by the sequences (pages are taken as they grow), within half of what is left
            tokens = (budget / 2 / per_token).min(positions.min(MOE_AUTO_CONTEXT));
        }
        tokens = tokens.min(cap);
        auto.tokens.fetch_min(tokens, std::sync::atomic::Ordering::SeqCst);
        auto.barrier.wait().context("--kv-tokens auto")?;
        let page = self.page_size().max(256);
        let host_bytes = auto.host_bytes_per_token.load(std::sync::atomic::Ordering::SeqCst);
        let host_limit = auto.host_budget.load(std::sync::atomic::Ordering::SeqCst).checked_div(host_bytes).unwrap_or(usize::MAX);
        let tokens = auto.tokens.load(std::sync::atomic::Ordering::SeqCst).min(host_limit) / page * page;
        if tokens < self.opts.max_chunk.max(page) {
            bail!(
                "--kv-tokens auto: {:.2} GiB free on GPU{} after the model, {:.2} GiB left for the drafter / vision tower and {:.2} GiB \
                 reserved: room for {tokens} KV tokens; lower --vram-reserve or --max-seqs, or set --kv-tokens",
                free as f64 / gib,
                self.tp.rank,
                later as f64 / gib,
                self.opts.reserve_gib
            );
        }
        self.opts.max_tokens = tokens;
        let n_full = self.kv.len();
        self.kv.clear();
        self.qsa_comp.clear();
        self.dsa = None;
        let (kv, qsa_comp) = alloc_kv(&self.opts, &self.cfg, kv_row, n_full, s)?;
        self.kv = kv;
        self.qsa_comp = qsa_comp;
        self.dsa = dsa::Cache::alloc(&self.cfg, self.meta.max_tokens, tokens, n_full, s)?;
        let ctx = self.ctx_stride();
        self.req_to_token = DevBuf::zeroed(self.opts.max_seqs * ctx * 4, s)?;
        if let (Some(q), Some(cur)) = (&self.cfg.qsa, &self.work.qsa_scores) {
            let need = QSA_SCORE_ROWS * (ctx / q.compress_ratio + 1) * 4;
            if need > cur.bytes() {
                self.work.qsa_scores = Some(DevBuf::zeroed(need, s)?);
            }
        }
        if self.tree_kv_bufs.is_some() {
            let mut kvb = kv_row_bufs(&self.kv, kv_row);
            if let Some(d) = &self.dsa {
                d.append_tree_kv_bufs(&mut kvb);
            }
            self.tree_kv_bufs = Some((DevBuf::from_slice(&kvb)?, kvb.len()));
        }
        s.sync()?;
        if self.tp.rank == 0 {
            let used = tokens as f64 * per_token as f64 / gib;
            eprintln!(
                "blaze: KV cache (auto): {tokens} tokens, {:.1} contexts of {positions}; {used:.2} GiB per GPU of {:.2} GiB free, {:.2} GiB left \
                 for the drafter / vision tower, {:.2} GiB reserved{}",
                tokens as f64 / positions as f64,
                (free + probe) as f64 / gib,
                later as f64 / gib,
                self.opts.reserve_gib,
                if moe { " (routed experts: the expert slots take the rest; --kv-tokens for longer contexts)" } else { "" }
            );
        }
        Ok(())
    }

    fn start_moe(&self, dir: &Path, store: &Path, routed: Range<usize>, top_k: usize) -> Result<MoeEngine> {
        let gpu0 = crate::gpu::device()?;
        let (free, _) = crate::gpu::mem_info()?;
        let later = self.later_vram(true);
        // Reserve HybridMoe's own non-slot GPU0 workspace (wide staging <= 96 MiB, h/h_planes, x_planes, y, narrow
        // scratch & routing tables) so expert slots do not eat into `later_vram` (MTP/draft) and CUDA graph headroom.
        let (moe_h, moe_i) = match &self.cfg.mlp {
            MlpConfig::Moe { intermediate, .. } => {
                let h = self.cfg.mistral.as_ref().map_or(self.cfg.hidden, |m| m.latent);
                (h, *intermediate)
            }
            MlpConfig::Dense { .. } => (self.cfg.hidden, self.cfg.hidden),
        };
        let wide_t = self.opts.max_chunk.min(8192);
        let wide_work = if wide_t > 0 {
            (96usize << 20) + 8192usize * moe_i * 5 + wide_t * (3 * moe_h + top_k * moe_h * 2)
        } else {
            0
        };
        let moe_work = wide_work + (48usize << 20);
        let gib = ((free.saturating_sub(later.saturating_add(moe_work))) as f64 / (1u64 << 30) as f64 - self.opts.reserve_gib).max(0.0);
        // an MTP head's routed layer: its experts from its checkpoint, after the decoder layers
        // (Mistral RG16 v2 stores already embed the MTP layer as slot 28 and reject extra_dir).
        let mut bindings = Vec::new();
        if self.opts.mtp_window > 0 && self.cfg.mistral.is_none() {
            let mtp = self.opts.mtp_model.clone().unwrap_or_else(|| dir.to_path_buf());
            if mtp.to_string_lossy().contains(',') {
                bail!("--mtp-model {}: a path with a comma", mtp.display());
            }
            bindings.push(format!("mtp_dir={}", mtp.display()));
        }
        // a pipeline stage: an engine of its own on its GPU over its layers (no helper GPU), with its share of the CPU
        // workers and their cores
        let (stage, stages) = self.pp.as_ref().map_or((0, 1), |(p, _)| (p.stage, p.stages));
        let (threads, core_list) = self.opts.experts.stage_workers(stage, stages)?;
        let gpu1 = match self.pp.as_ref() {
            Some(_) => {
                ensure!(self.opts.experts.gpu1_gib.unwrap_or_default() == 0.0, "--expert-gpu1-gib: HybridMoE pipeline stages own their GPUs exclusively");
                bindings.push(format!("layers={}-{}", routed.start, routed.end));
                -1
            }
            None if self.opts.experts.gpu1_gib.unwrap_or(0.0) > 0.0 => if gpu0 == 1 { 0 } else { 1 },
            None => -1,
        };
        let settings = &self.opts.experts;
        let placement = crate::expert_runtime::ExpertPlacement {
            primary: (gpu0, gib),
            secondary: (gpu1 >= 0).then_some((gpu1, settings.gpu1_gib.unwrap_or_default())),
            threads, cores: &core_list, all_resident: false,
        };
        let free_before = free;
        let workers_label = if threads == 0 { "auto".to_string() } else { threads.to_string() };
        let stage = logging::stage(format!("routed experts → GPU{gpu0}{} slots, pinned RAM{} ({workers_label} CPU expert workers)",
                                           if gpu1 >= 0 { format!(" + GPU{gpu1}") } else { String::new() },
                                           if self.opts.experts.ram_gib >= 0.0 { ", SSD" } else { "" }));
        if self.cfg.mistral.is_some() && self.opts.mtp_window==0 {
            bindings.push(format!("layers={}-{}",routed.start,routed.end));
        }
        let allow_quant_wide = self.opts.gemm != crate::linear::GemmRoute::Bf16;
        let cc = crate::gpu::compute_capability();
        let wide_fp4 = i32::from(allow_quant_wide && cc >= (12, 0));
        let wide_a8 = i32::from(allow_quant_wide && cc == (8, 9));
        let wide_tokens = self.opts.max_chunk.max(4096);
        let defaults = format!("host_reserve_gib=2,wide_tokens={wide_tokens},wide_fp4={wide_fp4},wide_a8={wide_a8}");
        let engine = MoeEngine::bind(store, top_k, (0.0, 0.0), settings, placement, &defaults, &bindings,
            || crate::expert_runtime::default_heat(if self.cfg.mistral.is_some(){store}else{dir}))?;
        let free_after = crate::gpu::mem_info()?.0;
        let gib_of = |b: usize| b as f64 / (1u64 << 30) as f64;
        stage.done(format!(
            "slots: GPU{gpu0} {gib:.2} GiB{}, the rest in pinned RAM{}; GPU{gpu0}: the engine took {:.2} GiB with its tables, {:.2} GiB free",
            if gpu1 >= 0 { format!(", GPU{gpu1} {:.2} GiB", self.opts.experts.gpu1_gib.unwrap_or(0.0).max(0.0)) } else { String::new() },
            if self.opts.experts.ram_gib >= 0.0 { " and on the SSD" } else { "" },
            gib_of(free_before.saturating_sub(free_after)),
            gib_of(free_after)
        ));
        Ok(engine)
    }

    fn alloc_work(cfg: &ModelConfig, d: &Dims, world: usize, layers: &[Layer], opts: &Options, meta: &MetaLayout, valid_ids: &[u32], s: &Stream) -> Result<Work> {
        // every forward forward() lets through: a prefill chunk, or a verify step of max_seqs x verify rows
        let t = meta.max_tokens;
        let h = cfg.hidden;
        let mut proj_cols = 0;
        let mut inter = 0;
        let mut shared_width = 0;
        let mut routed = false;
        for l in layers {
            proj_cols = proj_cols.max(l.mixer.projections()[0].n);
            match &l.mlp {
                Mlp::Absent=>{},
                Mlp::Moe { gate, shared, .. } => {
                    routed = true;
                    proj_cols = proj_cols.max(gate.n * if cfg.mistral.is_some(){2}else{1});
                    if let Some(shared) = shared {
                        shared_width = shared_width.max(shared.down.k);
                        inter = inter.max(shared.down.k);
                    }
                }
                Mlp::Dense { gu, down } => {
                    proj_cols = proj_cols.max(gu.n);
                    inter = inter.max(down.k);
                }
            }
        }
        let (heads, hd) = (d.heads, cfg.attn.head_dim);
        let (conv_ch, vh, vd) = match &cfg.gdn {
            Some(g) => (cfg.conv_channels(d.k_heads,d.v_heads), d.v_heads, g.v_dim),
            None => (0, 0, 0),
        };
        let topk = match cfg.mlp {
            MlpConfig::Moe { top_k, .. } if routed => top_k,
            _ => 0,
        };
        let parts_prefill = unsafe { sys::blz_nvfp4_mha_parts(heads as c_int, d.kv_heads as c_int, t as c_int, 1) } as usize;
        let parts_decode = unsafe { sys::blz_nvfp4_mha_parts(heads as c_int, d.kv_heads as c_int, 1, 64) } as usize;
        let mut partial_rows = (t * parts_prefill).max(opts.max_seqs * parts_decode);
        let token_selection = cfg.qsa.is_some() || cfg.mistral.is_some();
        if token_selection {
            // sparse attention: every row a one-token sequence, rows x splits <= max(rows, 4 x SMs / kv heads)
            let per_split = unsafe { sys::blz_nvfp4_mha_parts(heads as c_int, d.kv_heads as c_int, 1, 1) } as usize;
            partial_rows = partial_rows.max(t.min(SPARSE_ROWS).max(opts.max_seqs).max(opts.verify_rows()) * per_split);
        }
        let shared_output = usize::from(shared_width > 0) * t * h * 2;
        // rows the head may take in one step: one per sequence, or every row of a verify
        let head_rows = opts.max_seqs.max(opts.verify_rows());
        let ctx = cfg.max_positions.min(opts.max_tokens);
        let hcw = cfg.hc.as_ref().map(|hc| hc.count * h);
        let ple_c = cfg.ple.as_ref().and(hcw);
        let b = |n: usize| DevBuf::zeroed(n, s);
        let proj = b(t.max(opts.max_seqs) * proj_cols * 2)?;
        // PLE runs at the start of its layer, when proj holds nothing live: key -> proj -> gatedn.
        let ple_key = ple_c.map(|c| proj.view(t * c * 2).map_or_else(|| b(t * c * 2), Ok)).transpose()?;
        let ple_gatedn = ple_key.as_ref().and_then(|k| k.view(k.bytes()));

        // Pack scratch buffers whose lifetimes are strictly disjoint (`ple`, `gdn`, `attn`, `mlp`, `sampling`) into
        // one arena so GDN, Attention, MoE-MLP, and Sampling share the same VRAM (`conv` stays at offset 0).
        let alloc = |off: &mut usize, bytes: usize| -> (usize, usize) {
            if bytes == 0 {
                return (0, 0);
            }
            *off = (*off).next_multiple_of(256);
            let start = *off;
            *off += bytes;
            (start, bytes)
        };
        let mut off_ple = 0usize;
        let r_ple_gated = ple_c.map(|c| alloc(&mut off_ple, t * c * 2));
        let r_ple_emb = cfg.ple.as_ref().map(|p| alloc(&mut off_ple, t * p.embed_dim * 2));
        let r_ple_value = cfg.ple.as_ref().map(|_| alloc(&mut off_ple, t * h * 2));

        let mut off_gdn = 0usize;
        let r_conv = alloc(&mut off_gdn, t * conv_ch * 2);
        let r_g = alloc(&mut off_gdn, t * vh * 4);
        let r_beta = alloc(&mut off_gdn, t * vh * cfg.delta_updates() * 4);
        let r_core = alloc(&mut off_gdn, t * vh * vd * 2);
        let r_core_normed = alloc(&mut off_gdn, t * vh * vd * 2);
        let gdn_ws_bytes = cfg.gdn.as_ref().map_or(0, |g| unsafe {
            sys::blz_gdn_prefill_workspace_bytes_ex(t as c_int, d.v_heads as c_int, g.v_dim as c_int, cfg.delta_updates() as c_int)
        });
        let r_gdn_prefill_ws = alloc(&mut off_gdn, gdn_ws_bytes);

        let mut off_attn = 0usize;
        let r_q = alloc(&mut off_attn, t * heads * hd * 2);
        let r_gate = alloc(&mut off_attn, t * heads * hd * 2);
        let r_attn = alloc(&mut off_attn, t * heads * hd * 2);
        let r_partial_o = alloc(&mut off_attn, partial_rows * heads * hd * 4);
        let r_partial_ml = alloc(&mut off_attn, partial_rows * heads * 2 * 4);
        let r_qsa_q = cfg.qsa.as_ref().map(|q| alloc(&mut off_attn, t.max(head_rows) * q.heads * q.head_dim * 2));
        let r_qsa_scores = cfg.qsa.as_ref().map(|q| alloc(&mut off_attn, QSA_SCORE_ROWS * (ctx / q.compress_ratio + 1) * 4));
        let r_qsa_table = token_selection.then(|| alloc(&mut off_attn, t.max(head_rows) * QSA_TABLE_STRIDE * 4));

        let shortcut_overlap = cfg.mistral.is_some() && routed;
        let mut off_mlp = 0usize;
        let r_ids = (!shortcut_overlap).then(|| alloc(&mut off_mlp, t * topk * 4));
        let r_weights = (!shortcut_overlap).then(|| alloc(&mut off_mlp, t * topk * 4));
        let r_moe_out = (!shortcut_overlap).then(|| alloc(&mut off_mlp, shared_output));
        let r_shared = alloc(&mut off_mlp, shared_output);
        let r_shared_act = alloc(&mut off_mlp, t * inter * 2);
        let r_gu = alloc(&mut off_mlp, t * 2 * shared_width * 2);

        let mut off_samp = 0usize;
        let r_sampling_logits = alloc(&mut off_samp, (head_rows * d.vocab * world * 4).next_multiple_of(16));
        let samp_ws_bytes = unsafe { sys::blz_sampling_workspace_bytes(head_rows as c_int, (d.vocab * world) as c_int) };
        let r_sampling_work = alloc(&mut off_samp, samp_ws_bytes);

        let arena_bytes = off_ple.max(off_gdn).max(off_attn).max(off_mlp).max(off_samp).max(16);
        let arena = b(arena_bytes)?;
        let take = |(start, bytes): (usize, usize)| -> Result<DevBuf> {
            arena.slice(start, bytes).context("scratch arena slice out of bounds")
        };
        let (ids, weights, moe_latent, moe_out) = if let Some(plan) = cfg.mistral.as_ref().filter(|_| shortcut_overlap) {
            // Dedicated buffers outside the mixer/attention arena so shortcut-routed MoE can safely overlap GDP/DSA.
            (
                b(t * topk * 4)?,
                b(t * topk * 4)?,
                Some(b(t * plan.latent * 2)?),
                b(t * plan.latent * 2)?,
            )
        } else {
            (
                take(r_ids.unwrap())?,
                take(r_weights.unwrap())?,
                None,
                take(r_moe_out.unwrap())?,
            )
        };

        Ok(Work {
            residual: b(t * h * 2)?,
            normed: b(t * h * 2)?,
            x: b(t * h * 2)?,
            proj,
            conv: take(r_conv)?,
            g: take(r_g)?,
            beta: take(r_beta)?,
            core: take(r_core)?,
            core_normed: take(r_core_normed)?,
            gdn_prefill_ws: take(r_gdn_prefill_ws)?,
            q: take(r_q)?,
            gate: take(r_gate)?,
            attn: take(r_attn)?,
            ids,
            weights,
            moe_latent,
            moe_out,
            shared: take(r_shared)?,
            shared_act: take(r_shared_act)?,
            gu: take(r_gu)?,
            partial_o: take(r_partial_o)?,
            partial_ml: take(r_partial_ml)?,
            gx: b(head_rows * h * 2)?,
            gres: b(head_rows * h * 2)?,
            gnormed: b(head_rows * h * 2)?,
            streams: hcw.or_else(|| cfg.mistral.as_ref().map(|p|p.streams*h)).map(|c| b(t * c * 2)).transpose()?,
            hnorm: hcw.map(|c| b(t * c * 2)).transpose()?,
            hc_t: cfg.hc.as_ref().map(|hc| b(t.max(head_rows) * hc.lowrank * 2)).transpose()?,
            hc_ws: cfg
                .hc
                .as_ref()
                .map(|hc| {
                    let rows = t.max(head_rows) as c_int;
                    let bytes = unsafe { sys::blz_hc_mix_workspace_bytes(rows, hc.count as c_int, h as c_int, hc.lowrank as c_int) };
                    b(bytes.max(16))
                })
                .transpose()?,
            gstreams: hcw.map(|c| b(head_rows * c * 2)).transpose()?,
            hc_partial: hcw.map(|c| b(16usize.max(head_rows) * c.div_ceil(1024) * 8 * 4)).transpose()?,
            ghnorm: hcw.map(|c| b(head_rows * c * 2)).transpose()?,
            ple_ids: cfg.ple.as_ref().map(|p| b(t * 2 * p.heads_per_ngram * 8)).transpose()?,
            ple_emb: r_ple_emb.map(&take).transpose()?,
            ple_key,
            ple_value: r_ple_value.map(&take).transpose()?,
            ple_gated: r_ple_gated.map(&take).transpose()?,
            ple_gatedn,
            pairs: b((head_rows * 8 * 8).next_multiple_of(16))?,
            sampling_valid_ids: DevBuf::from_slice(valid_ids)?,
            sampling_mask_rows: DevBuf::zeroed(head_rows * 4, s)?,
            sampling_logits: take(r_sampling_logits)?,
            sampling_work: take(r_sampling_work)?,
            cand_pairs: b((head_rows * (sys::BLZ_TOPK_MAX + 2) * 8).next_multiple_of(16))?,
            head_readback: HostMapped::new(head_rows * (sys::BLZ_TOPK_MAX + 2) * 8)?,
            qsa_q: r_qsa_q.map(&take).transpose()?,
            qsa_scores: r_qsa_scores.map(&take).transpose()?,
            qsa_table: r_qsa_table.map(&take).transpose()?,
            qsa_counts: token_selection.then(|| b(t.max(head_rows) * 4)).transpose()?,
            qsa_rows: token_selection.then(|| DevBuf::from_slice(&(0..t.max(head_rows) as i32).collect::<Vec<i32>>()))
                .transpose()?,
            logits: b(head_rows * logits_width(cfg.vocab, d.vocab, world, opts.full_logits) * 2)?,
            next: b(head_rows * 4)?,
            meta: b(meta.bytes)?,
            arena,
        })
    }

    pub(crate) fn graph_row_limit(&self) -> usize {
        if self.host_kv.as_ref().is_some_and(|kv| kv.stage_all) {
            return 0;
        }
        self.moe.as_ref().map_or(usize::MAX, MoeEngine::capture_rows)
    }

    /// KV slots per page: QSA keeps one compressed key per page of `compress_ratio` slots.
    pub fn page_size(&self) -> usize {
        self.cfg.qsa.as_ref().map_or(1, |q| q.compress_ratio)
    }

    /// Context above which QSA selects (below it, the selection is every visible token: dense attention).
    pub fn qsa_budget(&self) -> usize {
        self.cfg.qsa.as_ref().map(|q|q.budget).or_else(||self.cfg.mistral.as_ref().map(|p|p.topk)).unwrap_or(usize::MAX)
    }

    /// Positions per request row of the KV table.
    pub fn ctx_stride(&self) -> usize {
        self.cfg.max_positions.min(self.opts.max_tokens)
    }

    pub fn meta_ptr<T>(&self, offset: usize) -> *mut T {
        self.work.meta.at::<u8>(offset).cast()
    }

    /// The linear-layer context (cuBLAS, scratch) of this rank, for a drafter running next to the model.
    pub fn lin_ctx(&self) -> &LinCtx {
        &self.lin
    }

    /// This rank's LM head (its vocabulary shard: dims.vocab rows from rank * dims.vocab).
    /// Tree verify buffers are allocated (Options::tree_levels).
    pub fn has_tree(&self) -> bool {
        self.tree_row_bufs.is_some()
    }

    pub fn lm_head(&self) -> &Linear {
        &self.lm_head
    }

    /// The pinned token embedding table [vocab, hidden] bf16.
    /// The rotary frequencies of the softmax layers (device, rotary_dim / 2) and their scale.
    /// The routed experts of `layer` (the expert engine's index) for `t` rows of x.
    pub fn moe_forward(&self, layer: usize, x: *const u16, t: usize, ids: *const i32, weights: *const f32, out: *mut u16) -> Result<()> {
        let moe = self.moe.as_ref().ok_or_else(|| anyhow!("MoE engine not started"))?;
        unsafe { moe.forward(layer, x, t, ids, weights, out, &self.stream) }
    }

    pub fn moe_can_split_narrow(&self, t: usize) -> bool {
        self.moe.as_ref().is_some_and(|moe| moe.can_split_narrow(t, &self.stream))
    }

    pub fn moe_forward_begin(&self, layer: usize, x: *const u16, t: usize, ids: *const i32, weights: *const f32) -> Result<()> {
        let moe = self.moe.as_ref().ok_or_else(|| anyhow!("MoE engine not started"))?;
        unsafe { moe.forward_begin(layer, x, t, ids, weights, &self.stream) }
    }

    pub fn moe_forward_end(&self, layer: usize, t: usize, weights: *const f32, out: *mut u16) -> Result<()> {
        let moe = self.moe.as_ref().ok_or_else(|| anyhow!("MoE engine not started"))?;
        unsafe { moe.forward_end(layer, t, weights, out, &self.stream) }
    }

    pub fn rope_tables(&self) -> (*const f32, f32) {
        (self.inv_freq.ptr(), self.rope_scale)
    }

    pub fn embed_table(&self) -> &HostMapped {
        &self.embed
    }

    pub fn sms(&self) -> usize {
        self.num_sms
    }

    pub fn meta_buffer(&self) -> &DevBuf {
        &self.work.meta
    }

    /// Zero the GDN state of row `slot` (a new sequence starts from an empty state).
    fn state_buffers(&self, mut visit: impl FnMut(&DevBuf, usize) -> Result<()>) -> Result<()> {
        if let Some(g) = &self.cfg.gdn {
            let d = &self.dims;
            let channels = self.cfg.conv_channels(d.k_heads,d.v_heads);
            for (conv, rec) in self.conv_state.iter().zip(&self.rec_state) {
                visit(conv, channels * (g.conv_kernel - 1) * 2)?;
                visit(rec, d.v_heads * g.k_dim * g.v_dim * 4)?;
            }
        }
        if let Some(q) = &self.cfg.qsa {
            for ring in &self.qsa_ring {
                visit(ring, q.compress_ratio * q.head_dim * 2)?;
            }
        }
        if let (Some((conv, _)), Some(pc), Some(hc)) = (&self.ple_state, &self.cfg.ple, &self.cfg.hc) {
            visit(conv, hc.count * self.cfg.hidden * (pc.conv_kernel - 1) * pc.ngram_size * 2)?;
        }
        Ok(())
    }

    pub(crate) fn vram_state_rows(&self) -> usize {
        self.vram_state_rows
    }

    fn state_row_bytes(&self) -> usize {
        let mut total = 0usize;
        let _ = self.state_buffers(|_, bytes| {
            total += bytes;
            Ok(())
        });
        if self.ple_state.is_some() {
            total += 16;
        }
        total
    }

    pub fn reset_state(&self, slot: usize) -> Result<()> {
        ensure!(slot < self.vram_state_rows, "reset_state row {slot} exceeds VRAM state rows {}", self.vram_state_rows);
        self.state_buffers(|buffer, bytes| check(unsafe {
            sys::cudaMemsetAsync(buffer.at::<u8>(slot * bytes).cast(), 0, bytes, self.stream.0)
        }, "reset sequence state"))?;
        if let Some((_, hist)) = &self.ple_state {
            let eos = self.cfg.eos.unwrap();
            self.stream.sync()?;
            hist.upload_at(slot * 16, &[eos, eos])?;
        }
        Ok(())
    }

    /// Debug: with BLAZE_DUMP=<dir>, write `rows` x `width` bf16 values at `ptr` to <dir>/<name>.bin (eager forwards
    /// only; a capture skips it).
    fn dump(&self, name: std::fmt::Arguments<'_>, ptr: *const u16, rows: usize, width: usize) -> Result<()> {
        let Some(dir) = &self.dump_dir else { return Ok(()) };
        let mut cap: c_int = 0;
        unsafe {
            unsafe extern "C" {
                fn cudaStreamIsCapturing(s: sys::cudaStream_t, status: *mut c_int) -> c_int;
            }
            cudaStreamIsCapturing(self.stream.0, &mut cap);
        }
        if cap != 0 {
            return Ok(());
        }
        self.stream.sync()?;
        let mut host = vec![0u16; rows * width];
        check(unsafe { sys::cudaMemcpy(host.as_mut_ptr().cast(), ptr.cast(), rows * width * 2, sys::MEMCPY_D2H) }, "dump")?;
        let bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::create_dir_all(dir)?;
        std::fs::write(dir.join(format!("{name}.bin")), bytes)?;
        Ok(())
    }

    #[allow(dead_code)]
    pub(crate) fn has_qsa(&self) -> bool {
        self.cfg.qsa.is_some()
    }

    /// True when the model's sparse attention indexer sizes its score scratch / selection grid from
    /// `qsa_kv_bucket(max_kv_len)` so CUDA graphs must key on that bucket.
    pub(crate) fn uses_sparse_kv_bucket(&self) -> bool {
        self.cfg.qsa.is_some() || self.cfg.mistral.is_some()
    }

    /// Low-rank hyper-connection mix from pre-normalized streams `hnorm`.
    fn hc_mix_only(&self, hc: &HcBlock, rows: usize, hnorm: *const u16, out: *mut u16) -> Result<()> {
        let (w, s, h) = (&self.work, &self.stream, self.cfg.hidden);
        let c = self.cfg.hc.as_ref().unwrap();
        check(
            unsafe {
                sys::blz_hc_mix(hnorm, hc.down.ptr(), hc.up.ptr(), w.hc_t.as_ref().unwrap().ptr(), out, rows as c_int, c.count as c_int,
                                h as c_int, c.lowrank as c_int, w.hc_ws.as_ref().unwrap().ptr(), s.0)
            },
            "hc mix",
        )
    }

    /// The streams' input to a block: per-stream norm, then the gated low-rank mix into `normed`.
    fn hc_enter(&self, hc: &HcBlock, rows: usize, streams: *const u16, hnorm: *mut u16, out: *mut u16) -> Result<()> {
        let (s, h) = (&self.stream, self.cfg.hidden);
        let c = self.cfg.hc.as_ref().unwrap();
        check(
            unsafe { sys::blz_grouped_rmsnorm(streams, hc.norm.ptr(), self.cfg.rms_eps, rows as c_int, c.count as c_int, h as c_int, hnorm, s.0) },
            "hc norm",
        )?;
        self.hc_mix_only(hc, rows, hnorm, out)
    }

    /// The block's output x back into the streams fused with the next sublayer's grouped RMSNorm into `hnorm`.
    fn hc_exit_norm(&self, hc: &HcBlock, next_w: &DevBuf, rows: usize) -> Result<()> {
        let (w, s, h) = (&self.work, &self.stream, self.cfg.hidden);
        let c = self.cfg.hc.as_ref().unwrap();
        let (streams, hnorm, inject) = (w.streams.as_ref().unwrap(), w.hnorm.as_ref().unwrap(), hc.inject.as_ref().unwrap());
        if rows <= 16 {
            return check(
                unsafe {
                    sys::blz_hc_combine_split_norm(streams.ptr(), hnorm.ptr(), inject.ptr(), w.x.ptr(), h as i64, next_w.ptr(),
                                                   self.cfg.rms_eps, rows as c_int, c.count as c_int, h as c_int,
                                                   w.hc_partial.as_ref().unwrap().ptr(), hnorm.ptr(), s.0)
                },
                "hc combine norm",
            );
        }
        check(
            unsafe {
                sys::blz_hc_combine_norm(streams.ptr(), hnorm.ptr(), inject.ptr(), w.x.ptr(), h as i64, next_w.ptr(),
                                         self.cfg.rms_eps, rows as c_int, c.count as c_int, h as c_int, hnorm.ptr(), s.0)
            },
            "hc combine norm",
        )
    }

    /// The block's output x back into the streams (gated injection, gates from the streams' norm).
    fn hc_exit(&self, hc: &HcBlock, rows: usize) -> Result<()> {
        let (w, s, h) = (&self.work, &self.stream, self.cfg.hidden);
        let c = self.cfg.hc.as_ref().unwrap();
        let (streams, hnorm, inject) = (w.streams.as_ref().unwrap(), w.hnorm.as_ref().unwrap(), hc.inject.as_ref().unwrap());
        if rows <= 16 {
            // few rows: gate dot products over many blocks
            return check(
                unsafe {
                    sys::blz_hc_combine_split(streams.ptr(), hnorm.ptr(), inject.ptr(), w.x.ptr(), h as i64, rows as c_int, c.count as c_int,
                                              h as c_int, w.hc_partial.as_ref().unwrap().ptr(), s.0)
                },
                "hc combine",
            );
        }
        check(
            unsafe {
                sys::blz_hc_combine(streams.ptr(), hnorm.ptr(), inject.ptr(), w.x.ptr(), h as i64, rows as c_int, c.count as c_int, h as c_int,
                                    s.0)
            },
            "hc combine",
        )
    }

    /// Start reading the PLE rows of `tokens` (appended after `prev`, the sequence's two previous tokens, or fewer at
    /// its start) into the page cache: the same hash as blz_ngram_hash, on the host.
    pub fn ple_warm(&self, prev: &[i64], tokens: &[i64]) {
        let (Some(table), Some(pc)) = (&self.ple_table, &self.cfg.ple) else { return };
        let ple = self.layers[pc.layers[0] - self.layer0].ple.as_ref().unwrap();
        let (mult, sizes, offsets) = &ple.host_hash;
        let eos = self.cfg.eos.unwrap_or(0);
        let ids = crate::ngram::embedding_rows(prev, tokens, eos, pc.heads_per_ngram, mult, sizes, offsets);
        unsafe { sys::blz_ple_warm(table.0, ids.as_ptr(), ids.len() as c_int) };
    }

    /// n-gram row ids of the step's tokens and the table request (the CPU reads them while the first layers run).
    fn ple_request(&self, t: usize, seqs: usize, verify: bool) -> Result<()> {
        let (Some(table), Some((_, hist)), Some(pc)) = (&self.ple_table, &self.ple_state, &self.cfg.ple) else { return Ok(()) };
        let ple = self.layers[pc.layers[0] - self.layer0].ple.as_ref().unwrap();
        let (w, s, m) = (&self.work, &self.stream, &self.meta);
        let ids = w.ple_ids.as_ref().unwrap();
        check(
            unsafe {
                sys::blz_ngram_hash(self.meta_ptr(m.tokens), self.meta_ptr(m.seq_start), self.meta_ptr(m.seq_slots), seqs as c_int,
                                    t as c_int, hist.ptr(), (!verify) as c_int, ple.mult.ptr(), ple.sizes.ptr(), ple.offsets.ptr(),
                                    pc.heads_per_ngram as c_int, self.cfg.eos.unwrap(), ids.ptr(), s.0)
            },
            "n-gram hash",
        )?;
        check(unsafe { sys::blz_ple_request(table.0, ids.ptr(), (t * 2 * pc.heads_per_ngram) as c_int, s.0) }, "PLE request")
    }

    /// PLE of `layer`: the embedding rows, key / value projections, the gate against the streams, the dilated short
    /// conv; the result is added to the streams.
    fn ple_apply(&self, ple: &Ple, t: usize, seqs: usize, verify: bool) -> Result<()> {
        let (w, s, h, m) = (&self.work, &self.stream, self.cfg.hidden, &self.meta);
        let (pc, hc) = (self.cfg.ple.as_ref().unwrap(), self.cfg.hc.as_ref().unwrap());
        let (table, (conv, _)) = (self.ple_table.as_ref().unwrap(), self.ple_state.as_ref().unwrap());
        let ch = hc.count * h;
        let (emb, key, value) = (w.ple_emb.as_ref().unwrap(), w.ple_key.as_ref().unwrap(), w.ple_value.as_ref().unwrap());
        let (gated, gatedn) = (w.ple_gated.as_ref().unwrap(), w.ple_gatedn.as_ref().unwrap());
        let (streams, query_n) = (w.streams.as_ref().unwrap(), w.hnorm.as_ref().unwrap());
        let eps = self.cfg.rms_eps;
        check(unsafe { sys::blz_ple_fetch(table.0, emb.ptr(), (t * 2 * pc.heads_per_ngram) as c_int, s.0) }, "PLE fetch")?;
        ple.key.run(&self.lin, emb.ptr(), pc.embed_dim, t, key.ptr(), ch, s)?;
        ple.value.run(&self.lin, emb.ptr(), pc.embed_dim, t, value.ptr(), h, s)?;
        let g = hc.count as c_int;
        check(unsafe { sys::blz_grouped_rmsnorm(key.ptr(), ple.norm_key.ptr(), eps, t as c_int, g, h as c_int, key.ptr(), s.0) }, "PLE key norm")?;
        check(
            unsafe { sys::blz_grouped_rmsnorm(streams.ptr(), ple.norm_query.ptr(), eps, t as c_int, g, h as c_int, query_n.ptr(), s.0) },
            "PLE query norm",
        )?;
        check(
            unsafe {
                sys::blz_ple_gate_norm(
                    key.ptr(), query_n.ptr(), value.ptr(), ple.norm_conv.ptr(), eps, t as c_int, g, h as c_int,
                    gated.ptr(), gatedn.ptr(), s.0,
                )
            },
            "PLE gate+norm",
        )?;
        if verify && let Some(rec) = &self.ple_record {
            check(unsafe { sys::cudaMemcpyAsync(rec.ptr(), gatedn.ptr::<u16>().cast(), t * ch * 2, sys::MEMCPY_D2D, s.0) }, "ple record")?;
        }
        check(
            unsafe {
                sys::blz_ple_conv(gatedn.ptr(), gated.ptr(), self.meta_ptr(m.seq_start), self.meta_ptr(m.seq_slots), seqs as c_int,
                                  ch as c_int, pc.conv_kernel as c_int, pc.ngram_size as c_int, ple.conv_w.ptr(), conv.ptr(),
                                  (!verify) as c_int, streams.ptr(), s.0)
            },
            "PLE conv",
        )
    }

    /// The last prefill forward's phases, once the GPU passed its events (else it is dropped when the next forward
    /// comes: its events are reused): printed when it was slow.
    fn prefill_report(&self) {
        let Some((phases, t)) = self.prof_pending.borrow_mut().take() else { return };
        let n = phases.len();
        if n < 2 || !self.prof_events[n - 1].done() {
            return;
        }
        let total = self.prof_events[n - 1].ms_since(&self.prof_events[0]);
        if !crate::logging::options().profile_prefill {
            return;
        }
        let mut ms = [0f32; 5];
        for i in 1..n {
            ms[phases[i] as usize] += self.prof_events[i].ms_since(&self.prof_events[i - 1]);
        }
        let level=if crate::logging::enabled(crate::logging::Level::Debug){crate::logging::Level::Debug}else{crate::logging::Level::Info};
        crate::logging::event(level,"gpu.prefill",serde_json::json!({"rank":self.tp.rank,"rows":t,
            "total_ms":total,"ple_ms":ms[0],"attention_ms":ms[1],"gdn_ms":ms[2],"mlp_ms":ms[3],"other_ms":ms[4],"tok_s":t as f32*1000.0/total.max(0.001)}));
    }

    /// A pipeline step begins: its number into the hand-off counters (before anything of the step that may fail).
    pub fn pp_begin(&self) -> Result<()> {
        if let Some((_, counters)) = &self.pp {
            let v = self.pp_seq.get();
            self.pp_seq.set(v + 1);
            check(unsafe { sys::blz_pp_set(counters.ptr(), v, self.stream.0) }, "pipeline step")?;
        }
        Ok(())
    }

    /// BLAZE_PP_FAULT=N: this is the first stage's step N, to fail before its hand-off.
    pub fn pp_fault_now(&self) -> bool {
        self.pp.as_ref().is_some_and(|(p, _)| p.stage == 0 && p.tp_rank == 0) && self.pp_fault == Some(self.pp_seq.get())
    }

    /// A step that failed on this stage before it handed its rows on: the next stage's wait is released (bytes
    /// u64::MAX, no rows) instead of spinning forever; the step's error is this stage's.
    pub fn pp_abort(&self) {
        if let Some((p, counters)) = self.pp.as_ref().filter(|(p, _)| p.stage + 1 < p.stages && p.tp_rank == 0) {
            let link = p.next.as_ref().unwrap();
            let v = self.pp_seq.get().saturating_sub(1);
            unsafe {
                sys::blz_pp_set(counters.ptr(), v, self.stream.0);
                // the slot's bytes word is the step's: the step before in that slot is taken first
                sys::blz_pp_wait_ack(link.dev_ptr::<u64>(), counters.at::<u64>(0), p.tp.max(1) as c_int, self.stream.0);
                sys::blz_pp_signal(link.dev_ptr::<u64>().cast_mut(), counters.at::<u64>(0), u64::MAX, self.stream.0);
            }
        }
    }

    /// The hidden rows of a step between this stage and a pipeline link (`send`: into it, else out of it): the
    /// residual stream and the last layer's output, or the hyper-connection streams.
    fn pp_rows(&self, link: &HostMapped, counters: &DevBuf, t: usize, send: bool) -> Result<usize> {
        let (w, s, h) = (&self.work, &self.stream, self.cfg.hidden);
        let hdr = link.dev_ptr::<u64>().cast_mut();
        let slot = pp_slot_bytes(link.bytes());
        let bufs: Vec<(*mut u16, usize)> = match (&w.streams, &self.cfg.hc) {
            (Some(streams), Some(hc)) => vec![(streams.ptr(), t * hc.count * h)],
            _ => vec![(w.x.ptr(), t * h), (w.residual.ptr(), t * h)],
        };
        let need: usize = bufs.iter().map(|b| b.1 * 2).sum::<usize>();
        if need > slot {
            bail!("pipeline link slot of {slot} B for {need} B of rows");
        }
        // the sender's counter: the steps signaled (its next one's slot); the receiver's: the step received
        let counter: *const u64 = counters.at::<u64>(if send { 0 } else { 1 });
        let (receiver, receivers) = self.pp.as_ref().map_or((0, 1), |(p, _)| (p.tp_rank, p.tp.max(1)));
        if send {
            check(unsafe { sys::blz_pp_wait_ack(hdr, counter, receivers as c_int, s.0) }, "pipeline slot")?;
        }
        let mut off = 0;
        for (buf, elems) in bufs {
            check(
                unsafe { sys::blz_pp_copy(hdr, slot as i64, counter, send as c_int, off as i64, buf.cast(), (elems * 2) as i64, s.0) },
                "pipeline rows",
            )?;
            off += elems * 2;
        }
        if !send {
            check(unsafe { sys::blz_pp_ack(hdr, counter, receiver as c_int, s.0) }, "pipeline slot back")?;
        }
        Ok(off)
    }

    /// The image rows of the next forward: whether the M-RoPE streams differ (positions in the metadata's pos_h / pos_w)
    /// and the embeddings that replace the gathered rows. Steps with image rows are never captured into a graph.
    pub fn set_image_rows(&self, mrope: bool, segs: &[crate::mm::ImgSeg]) {
        self.mrope_step.set(mrope);
        *self.img_segs.borrow_mut() = segs.to_vec();
    }

    /// Enqueue the forward of a step whose metadata is already in the device buffer (MetaLayout). `spans`: decode
    /// sequences (len 1) first, then prefill chunks. The head runs on the first `n_logits` rows listed in
    /// logit_rows and leaves greedy picks in `next`. `verify`: one span of draft rows whose GDN state is only read
    /// (its inputs are recorded for commit); `tree`: the verify rows of each span form a tree (MetaLayout tree_*).
    /// Capturable into a CUDA graph (no host synchronization).
    pub fn forward(&self, spans: &[Span], n_logits: usize, verify: bool, sample: bool, sparse: bool, tree: bool, need_lse: bool, execution: u32) -> Result<()> {
        execution::forward(&mut LayeredStep {
            model: self, spans, rows: spans.iter().map(|span| span.len).sum(),
            n_logits, verify, sample, sparse, tree, need_lse, execution, hnorm_ready: false, pending_wide_write: None, profile: None,
        })
    }

    /// x holds this rank's partial sums of a row-parallel projection: residual += sum over the group, normed =
    /// RMSNorm(residual) * (1 + w). One fused kernel for decode-sized steps.
    fn capture_residual(&self, column: usize, input: *const u16, rows: usize) -> Result<()> {
        let aux = self.aux.as_ref().context("missing draft activation buffer")?;
        let width = self.cfg.hidden * size_of::<u16>();
        check(unsafe {
            sys::cudaMemcpy2DAsync(aux.at::<u16>(column * self.cfg.hidden).cast(), self.opts.capture_layers.len() * width,
                input.cast(), width, width, rows, sys::MEMCPY_D2D, self.stream.0)
        }, "capture draft residual")
    }

    fn reduce_norm(&self, norm: &DevBuf, t: usize) -> Result<()> {
        let (w, s, h, eps) = (&self.work, &self.stream, self.cfg.hidden, self.cfg.rms_eps);
        self.tp.collective.sum_rmsnorm(w.x.ptr(), w.residual.ptr(), norm.ptr(), eps, t, h, true, w.normed.ptr(), s)
    }

    /// Start pulling up to l2_prefetch_mib of `lin`'s weights into L2 on the side stream (decode steps only); the
    /// side stream joins the main one at the end of the forward.
    fn prefetch(&self, lin: &Linear, t: usize) -> Result<()> {
        let budget = self.pf_bytes;
        if budget == 0 || t > 16 {
            return Ok(());
        }
        stream_after(&self.pf_stream, &self.stream, &self.pf_fork)?;
        let mut left = budget;
        for (p, bytes) in lin.regions() {
            if left == 0 {
                break;
            }
            let n = bytes.min(left);
            check(unsafe { sys::blz_l2_prefetch(p.cast(), n, self.pf_stream.0) }, "l2 prefetch")?;
            left -= n;
        }
        self.pf_active.set(true);
        Ok(())
    }

    fn prefetch_join(&self) -> Result<()> {
        if self.pf_active.replace(false) {
            stream_after(&self.stream, &self.pf_stream, &self.pf_join)?;
        }
        Ok(())
    }

    /// In-place sum of `elems` bf16 values over the tensor-parallel group (nothing with one rank).
    fn all_reduce(&self, data: *mut u16, elems: usize) -> Result<()> {
        if self.tp.world == 1 {
            return Ok(());
        }
        let bytes = elems * 2;
        if bytes > self.tp.ar_bytes {
            bail!("all-reduce of {bytes} B exceeds the buffer ({} B)", self.tp.ar_bytes);
        }
        self.tp.collective.sum_bf16(data, elems, &self.stream)
    }

    /// Microseconds per all-reduce of each size in `sizes` (bytes) through the zero-copy and the DMA path: every rank
    /// must call this at the same time (the calls are collective). For the choice of the DMA threshold.
    pub fn time_all_reduce(&self, sizes: &[usize]) -> Result<Vec<(f32, f32)>> {
        if self.tp.world == 1 {
            return Ok(Vec::new());
        }
        let s = &self.stream;
        let max = sizes.iter().copied().max().unwrap_or(0).min(self.tp.ar_bytes);
        let buf = DevBuf::zeroed(max.max(16), s)?;
        let timer = crate::gpu::Timer::new()?;
        let mut out = Vec::new();
        for &bytes in sizes {
            let bytes = bytes.min(max) / 16 * 16;
            let mut us = [0.0f32; 2];
            for (i, dma_min) in [i64::MAX, 0].into_iter().enumerate() {
                self.tp.collective.set_dma_min(dma_min);
                let call = || self.tp.collective.sum_bf16(buf.ptr(), bytes / size_of::<u16>(), s);
                for _ in 0..5 {
                    call()?;
                }
                const N: usize = 30;
                timer.start(s)?;
                for _ in 0..N {
                    call()?;
                }
                us[i] = 1000.0 * timer.stop(s)? / N as f32;
            }
            out.push((us[0], us[1]));
        }
        Ok(out)
    }

    /// All-reduces of at least `bytes` take the DMA path (the same value on every rank, between calls).
    pub fn set_dma_min(&self, bytes: i64) {
        self.tp.collective.set_dma_min(bytes);
    }

    /// Logits of `rows` normed hidden states into out [rows, vocab]: this rank's vocabulary slice, then the sum over
    /// the group (the other slices are zero).
    fn head(&self, normed: *const u16, rows: usize, out: *mut u16) -> Result<()> {
        let (v, s) = (self.cfg.vocab, &self.stream);
        if self.tp.world > 1 {
            check(unsafe { sys::cudaMemsetAsync(out.cast(), 0, rows * v * 2, s.0) }, "memset logits")?;
        }
        let col0 = self.tp.rank * self.dims.vocab;
        self.lm_head.run(&self.lin, normed, self.cfg.hidden, rows, unsafe { out.add(col0) }, v, s)?;
        self.all_reduce(out, rows * v)
    }

    /// Greedy picks of `rows` normed states into `next` without the full logits: each rank takes the argmax of its
    /// vocabulary shard, the (value, index) pairs of all ranks meet in a 16-byte-per-row all-reduce.
    fn greedy_sharded(&self, normed: *const u16, rows: usize) -> Result<()> {
        let (w, s, v) = (&self.work, &self.stream, self.dims.vocab);
        let (rank, world) = (self.tp.rank, self.tp.world);
        self.lm_head.run(&self.lin, normed, self.cfg.hidden, rows, w.logits.ptr(), v, s)?;
        self.mask_padding(rows, v, rank * v)?;
        let bytes = (world * rows * 8).next_multiple_of(16);
        check(unsafe { sys::cudaMemsetAsync(w.pairs.ptr(), 0, bytes, s.0) }, "memset pairs")?;
        check(
            unsafe {
                sys::blz_argmax_part(w.logits.ptr(), rows as c_int, v as c_int, v as i64, (rank * v) as c_int,
                                     w.pairs.at::<f32>(rank * rows * 2), s.0)
            },
            "argmax part",
        )?;
        self.tp.collective.sum_f32(w.pairs.ptr(), bytes, s)?;
        check(unsafe { sys::blz_argmax_merge(w.pairs.ptr(), world as c_int, rows as c_int, w.next.ptr(), s.0) }, "argmax merge")
    }

    fn mask_padding(&self, rows: usize, width: usize, col0: usize) -> Result<()> {
        check(unsafe { sys::blz_token_mask(self.work.logits.ptr(), width as i64, rows as c_int,
            col0 as c_int, width as c_int, self.meta.mask_words as c_int, self.work.sampling_valid_ids.ptr(),
            self.work.sampling_mask_rows.ptr(), self.stream.0) }, "padding mask")
    }

    fn sample_candidates(&self, normed: *const u16, rows: usize, need_lse: bool, execution: u32) -> Result<()> {
        let (w, s, local, m) = (&self.work, &self.stream, self.dims.vocab, &self.meta);
        let vocab = local * self.tp.world;
        self.lm_head.run(&self.lin, normed, self.cfg.hidden, rows, w.logits.ptr(), local, s)?;
        let bytes = (rows * vocab * 4).next_multiple_of(16);
        if self.tp.world > 1 {
            check(unsafe { sys::cudaMemsetAsync(w.sampling_logits.ptr(), 0, bytes, s.0) }, "sampling memset")?;
        }
        check(unsafe { sys::blz_sampling_pack(w.logits.ptr(), local as c_int, vocab as c_int, self.tp.rank as c_int,
            rows as c_int, w.sampling_logits.ptr(), s.0) }, "sampling pack")?;
        if self.tp.world > 1 {
            ensure!(bytes <= self.tp.ar_bytes, "sampling all-reduce exceeds its buffer");
            self.tp.collective.sum_f32(w.sampling_logits.ptr(), bytes, s)?;
        }
        check(unsafe { sys::blz_sampling_run(w.sampling_logits.ptr(), rows as c_int, vocab as c_int, self.cfg.vocab as c_int, w.sampling_valid_ids.ptr(),
            self.meta_ptr(m.sampling_rows), self.meta_ptr(m.pen_ids), self.meta_ptr(m.sampling_coef), self.meta_ptr(m.pen_off),
            self.meta_ptr(m.mask), self.meta_ptr(m.mask_row), m.mask_words as c_int, execution, need_lse,
            w.sampling_work.ptr(), w.sampling_work.bytes(), w.cand_pairs.ptr(), s.0) }, "sampling pipeline")
    }

    pub fn candidates(&self, rows: usize) -> Result<Vec<f32>> {
        self.read_head(&self.work.cand_pairs, rows * (sys::BLZ_TOPK_MAX + 2) * 2)
    }

    fn read_head<T: Copy + Default>(&self, source: &DevBuf, count: usize) -> Result<Vec<T>> {
        let staging = &self.work.head_readback;
        let bytes = count * size_of::<T>();
        ensure!(bytes <= source.bytes().min(staging.bytes()), "head readback exceeds workspace");
        check(unsafe {
            sys::cudaMemcpyAsync(staging.host_ptr().cast_mut(), source.ptr(), bytes, sys::MEMCPY_D2H, self.stream.0)
        }, "head readback")?;
        self.stream.sync()?;
        self.prefill_report();
        Ok(unsafe { std::slice::from_raw_parts(staging.host_ptr().cast::<T>(), count) }.to_vec())
    }

    /// Copy the recurrent state (GDN conv and recurrent, QSA ring, PLE conv and n-gram history) of row `src` to row
    /// `dst`. Rows `< vram_state_rows` live in VRAM; rows `>= vram_state_rows` live in host RAM (allocated lazily).
    pub fn copy_state(&self, src: usize, dst: usize) -> Result<()> {
        let vram = self.vram_state_rows;
        let total = vram + self.opts.host_cache_rows;
        ensure!(src < total && dst < total, "state copy row out of range: src={src}, dst={dst}, total={total}");
        if src == dst {
            return Ok(());
        }
        let row_total = self.state_row_bytes();
        if row_total == 0 {
            return Ok(());
        }
        let s = &self.stream;
        match (src < vram, dst < vram) {
            (true, true) => {
                let copy = |buf: &DevBuf, row_bytes: usize| -> Result<()> {
                    check(
                        unsafe {
                            sys::cudaMemcpyAsync(
                                buf.at::<u8>(dst * row_bytes).cast(),
                                buf.at::<u8>(src * row_bytes).cast(),
                                row_bytes,
                                sys::MEMCPY_D2D,
                                s.0,
                            )
                        },
                        "state copy",
                    )
                };
                self.state_buffers(&copy)?;
                if let Some((_, hist)) = &self.ple_state {
                    copy(hist, 16)?;
                }
            }
            (true, false) => {
                let mut host = self.host_state.borrow_mut();
                let slot = host[dst - vram].get_or_insert_with(|| vec![0u8; row_total]);
                debug_assert_eq!(slot.len(), row_total);
                let mut off = 0usize;
                let mut copy_d2h = |buf: &DevBuf, row_bytes: usize| -> Result<()> {
                    check(
                        unsafe {
                            sys::cudaMemcpyAsync(
                                slot[off..off + row_bytes].as_mut_ptr().cast(),
                                buf.at::<u8>(src * row_bytes).cast(),
                                row_bytes,
                                sys::MEMCPY_D2H,
                                s.0,
                            )
                        },
                        "state demote D2H",
                    )?;
                    off += row_bytes;
                    Ok(())
                };
                self.state_buffers(&mut copy_d2h)?;
                if let Some((_, hist)) = &self.ple_state {
                    copy_d2h(hist, 16)?;
                }
                debug_assert_eq!(off, row_total);
                // Complete pageable D2H before returning so the caller may immediately overwrite `src`.
                s.sync()?;
            }
            (false, true) => {
                let host = self.host_state.borrow();
                let slot = host[src - vram]
                    .as_ref()
                    .with_context(|| format!("host state slot {} was never populated", src - vram))?;
                debug_assert_eq!(slot.len(), row_total);
                let mut off = 0usize;
                let mut copy_h2d = |buf: &DevBuf, row_bytes: usize| -> Result<()> {
                    check(
                        unsafe {
                            sys::cudaMemcpyAsync(
                                buf.at::<u8>(dst * row_bytes).cast(),
                                slot[off..off + row_bytes].as_ptr().cast(),
                                row_bytes,
                                sys::MEMCPY_H2D,
                                s.0,
                            )
                        },
                        "state restore H2D",
                    )?;
                    off += row_bytes;
                    Ok(())
                };
                self.state_buffers(&mut copy_h2d)?;
                if let Some((_, hist)) = &self.ple_state {
                    copy_h2d(hist, 16)?;
                }
                debug_assert_eq!(off, row_total);
                // Complete pageable H2D before `slot` could be overwritten by a subsequent demotion.
                s.sync()?;
            }
            (false, false) => {
                let mut host = self.host_state.borrow_mut();
                let src_data = host[src - vram]
                    .as_ref()
                    .with_context(|| format!("host state slot {} was never populated", src - vram))?
                    .clone();
                host[dst - vram] = Some(src_data);
            }
        }
        Ok(())
    }

    /// Row `row` of the KV table: position p's KV slot = slots[p] (a sequence starting from a cached prefix).
    pub fn set_kv_row(&self, row: usize, slots: &[i32]) -> Result<()> {
        if slots.is_empty() {
            return Ok(());
        }
        self.stream.sync()?;
        self.req_to_token.upload_at(row * self.ctx_stride() * 4, slots)
    }

    /// Greedy picks of the last forward (one per span), after a stream synchronization.
    pub fn next_tokens(&self, n: usize) -> Result<Vec<i32>> {
        self.read_head(&self.work.next, n)
    }

    /// Logits of every position of one sequence (scoring): the head over all rows of the last forward.
    pub fn all_logits(&mut self, t: usize) -> Result<Vec<Vec<f32>>> {
        let v = self.cfg.vocab;
        if self.score_logits.as_ref().is_none_or(|b| b.bytes() < t * v * 2) {
            self.score_logits = Some(DevBuf::new(t * v * 2)?);
        }
        let (w, s) = (&self.work, &self.stream);
        let out = self.score_logits.as_ref().unwrap();
        match &self.final_mix {
            FinalMix::Wide(reader) => reader.run(self,t)?,
            FinalMix::Norm(norm) => check(
                unsafe { sys::blz_rmsnorm(w.x.ptr(), w.residual.ptr(), norm.ptr(), self.cfg.rms_eps, t as c_int, self.cfg.hidden as c_int, 1, w.normed.ptr(), s.0) },
                "final norm",
            )?,
            FinalMix::Hyper(mixer) => {
                let streams = w.streams.as_ref().unwrap();
                self.hc_enter(mixer, t, streams.ptr(), w.hnorm.as_ref().unwrap().ptr(), w.normed.ptr())?
            }
        }
        // in blocks of rows the all-reduce buffer holds
        let block = if self.tp.world == 1 { t } else { (self.tp.ar_bytes / (v * 2)).max(1) };
        let mut r0 = 0;
        while r0 < t {
            let n = block.min(t - r0);
            self.head(w.normed.at::<u16>(r0 * self.cfg.hidden), n, out.at::<u16>(r0 * v))?;
            r0 += n;
        }
        s.sync()?;
        let raw = out.download::<u16>(t * v)?;
        Ok(raw.chunks(v).map(|r| r.iter().map(|&b| half::bf16::from_bits(b).to_f32()).collect()).collect())
    }

    /// The final normed hidden state of logit row `row` of the last forward (every rank holds it whole).
    pub fn last_hidden(&self, row: usize) -> Result<Vec<f32>> {
        self.stream.sync()?;
        let h = self.cfg.hidden;
        let raw = self.work.gnormed.download::<u16>((row + 1) * h)?;
        Ok(raw[row * h..].iter().map(|&b| half::bf16::from_bits(b).to_f32()).collect())
    }

    pub fn last_logits(&self, row: usize) -> Result<Vec<f32>> {
        ensure!(self.tp.world == 1 || self.opts.full_logits, "last_logits requires full logits with tensor parallelism");
        self.stream.sync()?;
        let v = self.cfg.vocab;
        let raw = self.work.logits.download::<u16>((row + 1) * v)?;
        Ok(raw[row * v..].iter().map(|&b| half::bf16::from_bits(b).to_f32()).collect())
    }

    /// QSA of a softmax layer: index queries and compressed keys of the step (always, so later steps can select), then
    /// with `sparse` the KV slots every row attends to, in the selection table (rows 0..t, counts per row).
    fn qsa_index(&self, a: &Attn, slot: usize, t: usize, spans: &[Span], select: bool, needs_scores: bool, verify: bool) -> Result<()> {
        let q = self.cfg.qsa.as_ref().unwrap();
        let (qn, kn) = a.index.as_ref().unwrap();
        let (cfg, w, s, m) = (&self.cfg, &self.work, &self.stream, &self.meta);
        let (heads, kvh, hd) = (self.dims.heads, self.dims.kv_heads, cfg.attn.head_dim);
        let ld = a.qkv.n;
        let col = heads * 2 * hd + 2 * kvh * hd;
        let qbuf = w.qsa_q.as_ref().unwrap();
        if needs_scores {
            check(
                unsafe {
                    sys::blz_qsa_index_q(w.proj.ptr(), ld as i64, col as c_int, self.meta_ptr(m.positions), qn.ptr(), cfg.rms_eps, t as c_int,
                                         q.heads as c_int, q.head_dim as c_int, cfg.rope.rotary_dim as c_int, self.inv_freq.ptr(),
                                         self.rope_scale, qbuf.ptr(), s.0)
                },
                "qsa index q",
            )?;
        }
        let (comp, ring) = (&self.qsa_comp[slot], &self.qsa_ring[slot]);
        if verify && let Some(rec) = self.qsa_record.get(slot) {
            // raw index keys of the verify rows, for the commit to rebuild the ring
            let kcol = col + q.heads * q.head_dim;
            check(
                unsafe {
                    sys::cudaMemcpy2DAsync(rec.ptr(), q.head_dim * 2, w.proj.at::<u16>(kcol).cast(), ld * 2, q.head_dim * 2, t,
                                           sys::MEMCPY_D2D, s.0)
                },
                "qsa record",
            )?;
        }
        let rt_index = self.meta_ptr::<i64>(m.rt_index);
        let kv_stride = self.ctx_stride() as i64;
        check(
            unsafe {
                sys::blz_qsa_compress(w.proj.ptr(), ld as i64, (col + q.heads * q.head_dim) as c_int, self.meta_ptr(m.positions),
                                      rt_index, self.meta_ptr(m.tok_row), self.meta_ptr(m.tok_kv_len), t as c_int, q.head_dim as c_int,
                                      q.compress_ratio as c_int, kn.ptr(), cfg.rms_eps, cfg.rope.rotary_dim as c_int,
                                      self.inv_freq.ptr(), self.rope_scale, self.req_to_token.ptr(), kv_stride,
                                      ring.ptr(), comp.ptr(), s.0)
            },
            "qsa compress",
        )?;
        if !select {
            return Ok(());
        }
        let cap_blocks = self.ctx_stride() / q.compress_ratio + 1;
        let max_kv = spans.iter().map(|sp| sp.kv_len).max().unwrap_or(0);
        let max_blocks = if !verify && spans.iter().any(|sp| sp.len > 1) {
            max_kv / q.compress_ratio
        } else {
            (qsa_kv_bucket(max_kv) / q.compress_ratio).min(cap_blocks)
        };
        let (scores, table, counts) = (w.qsa_scores.as_ref().unwrap(), w.qsa_table.as_ref().unwrap(), w.qsa_counts.as_ref().unwrap());
        let block_topk = q.budget / q.compress_ratio;
        // decode rows one sequence each, prefill spans in passes of QSA_SCORE_ROWS rows of one sequence
        let mut passes: Vec<(usize, usize, bool, usize)> = Vec::new();
        for sp in spans {
            if sp.len == 1 {
                match passes.last_mut() {
                    Some((r0, n, false, kvl)) if *r0 + *n == sp.offset && *n < QSA_SCORE_ROWS => {
                        *n += 1;
                        *kvl = (*kvl).max(sp.kv_len);
                    }
                    _ => passes.push((sp.offset, 1, false, sp.kv_len)),
                }
            } else {
                let mut r = sp.offset;
                while r < sp.offset + sp.len {
                    let n = QSA_SCORE_ROWS.min(sp.offset + sp.len - r);
                    passes.push((r, n, true, sp.kv_len));
                    r += n;
                }
            }
        }
        for (r0, n, same, kv_len) in passes {
            let (rt, rt_stride) = match &self.host_kv {
                Some(h) if h.should_stage(same, verify, kv_len, q.budget) => (h.identity.ptr::<i32>(), 0i64),
                _ => (self.req_to_token.ptr::<i32>(), kv_stride),
            };
            if needs_scores {
                check(
                    unsafe {
                        sys::blz_qsa_scores(qbuf.ptr(), q.heads as c_int, q.head_dim as c_int, self.meta_ptr(m.positions), rt_index,
                                            self.meta_ptr(m.tok_row), r0 as c_int, n as c_int, same as c_int, q.compress_ratio as c_int,
                                            self.req_to_token.ptr(), kv_stride, comp.ptr(), max_blocks as c_int, scores.ptr(),
                                            max_blocks as i64, s.0)
                    },
                    "qsa scores",
                )?;
            }
            let sel_scores = if needs_scores { scores.ptr() } else { std::ptr::null() };
            check(
                unsafe {
                    sys::blz_qsa_select(sel_scores, max_blocks as i64, self.meta_ptr(m.positions), rt_index, kv_stride,
                                        self.meta_ptr(m.tok_row), r0 as c_int, n as c_int, q.compress_ratio as c_int,
                                        block_topk as c_int, rt, rt_stride, table.ptr(), QSA_TABLE_STRIDE as i64, counts.ptr(), s.0)
                },
                "qsa select",
            )?;
        }
        Ok(())
    }

    fn attention(&self, a: &Attn, slot: usize, t: usize, spans: &[Span], sparse: bool, verify: bool, tree: bool) -> Result<()> {
        let (cfg, w, s, m) = (&self.cfg, &self.work, &self.stream, &self.meta);
        let (heads, kvh, hd) = (self.dims.heads, self.dims.kv_heads, cfg.attn.head_dim);
        let plain = matches!(a.prep, AttentionPrep::Plain(_));
        let dsa_topk = plain && sparse;
        let dsa_table = plain && (sparse || self.host_kv.is_some());
        if let AttentionPrep::Plain(index) = &a.prep { index.run(self, slot, t, spans, dsa_topk, dsa_table, verify, tree)?; }
        if plain { wide::round_mx(w.normed.ptr(),t*cfg.hidden,s)?; }
        let ld = a.qkv.n;
        a.qkv.run(&self.lin, w.normed.ptr(), cfg.hidden, t, w.proj.ptr(), ld, s)?;
        self.prefetch(&a.o, t)?;
        let offset = heads * hd * if plain {1}else{2};
        let k: *mut u16 = w.proj.at(offset);
        let v: *const u16 = w.proj.at(offset + kvh * hd);
        if let AttentionPrep::Gated{q_norm,k_norm}=&a.prep {
        if self.mrope_step.get() {
            check(
                unsafe {
                    sys::blz_attn_prep_mrope(w.proj.ptr(), ld as i64, k, ld as i64, self.meta_ptr(m.positions), self.meta_ptr(m.pos_h),
                                             self.meta_ptr(m.pos_w), self.mrope_comp.ptr(), q_norm.ptr(), k_norm.ptr(), cfg.rms_eps,
                                             1, t as c_int, heads as c_int, kvh as c_int, hd as c_int, cfg.rope.rotary_dim as c_int,
                                             self.inv_freq.ptr(), self.rope_scale, w.q.ptr(), w.gate.ptr(), s.0)
                },
                "attn_prep (mrope)",
            )?;
        } else {
            check(
                unsafe {
                    sys::blz_attn_prep(w.proj.ptr(), ld as i64, k, ld as i64, self.meta_ptr(m.positions), q_norm.ptr(), k_norm.ptr(),
                                       cfg.rms_eps, 1, t as c_int, heads as c_int, kvh as c_int, hd as c_int,
                                       cfg.rope.rotary_dim as c_int, self.inv_freq.ptr(), self.rope_scale, w.q.ptr(),
                                       w.gate.ptr(), s.0)
                },
                "attn_prep",
            )?;
        }
        } else {
            let width=heads*hd*2;
            check(unsafe{sys::cudaMemcpy2DAsync(w.q.ptr(),width,w.proj.ptr(),ld*2,width,t,sys::MEMCPY_D2D,s.0)},"extract plain queries")?;
        }
        // BLAZE_DUMP: Q after norm and RoPE, the projection row with K (normed, RoPE) and V as they reach the cache
        // (scripts/kv_quant_study.py)
        self.dump(format_args!("q_{}", slot), w.q.ptr(), t, heads * hd)?;
        self.dump(format_args!("proj_{}", slot), w.proj.ptr(), t, ld)?;
        if let Some(dir) = &self.dump_dir {
            let meta = format!("{{\"heads\": {heads}, \"kv_heads\": {kvh}, \"head_dim\": {hd}, \"ld\": {ld}, \"k_offset\": {}, \
                                \"v_offset\": {}, \"layers\": {}}}\n", offset, offset + kvh * hd, self.kv.len());
            let _ = std::fs::write(dir.join("attn_meta.json"), meta);
        }
        if let Some(kind) = self.kv_rotate {
            // the cache keeps K and V rotated, Q the same: the scores are those of the plain vectors
            check(
                unsafe { sys::blz_rht_qkv(w.q.ptr(), heads as c_int, (heads * hd) as i64, k, v.cast_mut(), kvh as c_int, ld as i64, t as i64, hd as c_int, kind, s.0) },
                "rotate q, k, v",
            )?;
        }
        let pool = &self.kv[slot];
        let kvd = self.opts.kv_dtype;
        let locs = self.meta_ptr::<i64>(m.locs);
        let view = kv::pool_view(pool.each_ref().map(DevBuf::ptr), self.kv_global.ptr(), kvh, hd, kvd.format());
        let publish = self.host_kv.as_ref().filter(|h| h.use_cache && !h.stage_all &&
            kvd.host_align_ok(kvh, hd) && t <= GATHER_ROWS * QSA_TABLE_STRIDE);
        let slots = sys::blz_index_ptr { ptr: locs.cast(), kind: sys::BLZ_I64 };
        if let Some(h) = publish {
            let compact = h.scratch.each_ref().map(DevBuf::ptr);
            let identity = sys::blz_index_ptr { ptr: h.identity.ptr(), kind: sys::BLZ_I32 };
            unsafe {
                kv::store(kvd, [k, v], ld, identity, t, kvh, hd, compact, self.kv_global.ptr(), s)?;
                let packed = kv::pool_view(compact, self.kv_global.ptr(), kvh, hd, view.format);
                check(sys::blz_kv_host_publish(packed, view, h.cache(slot), locs, t as c_int, s.0), "publish host KV")?;
            }
        } else {
            unsafe {
                kv::store(kvd, [k, v], ld, slots, t, kvh, hd, pool.each_ref().map(DevBuf::ptr), self.kv_global.ptr(), s)?;
                if let Some(h) = &self.host_kv {
                    check(sys::blz_nvfp4_row_cache_invalidate(h.cache(slot), slots, t as i64, s.0), "row cache invalidate")?;
                }
            }
        }
        let attention = PagedAttention {
            stream: s, query: w.q.ptr(), output: w.attn.ptr(), heads, dim: hd,
            partial_output: w.partial_o.ptr(), partial_stats: w.partial_ml.ptr(),
        };
        // KV in host memory: every row selects (below the budget the selection is every visible token, as dense)
        // BLAZE_QSA_SPARSE_ALWAYS (check): 1 every step, decode / prefill only steps without / with a prefill span
        let sparse = if self.cfg.qsa.is_some() {
            let has_prefill = !verify && spans.iter().any(|sp| sp.len > 1);
            let select = sparse || self.host_kv.is_some() || self.qsa_options.force(has_prefill);
            self.qsa_index(a, slot, t, spans, select, sparse, verify)?;
            select
        } else {
            dsa_table
        };
        if sparse {
            // every row attends to its selected slots: the selection table is a KV table of one-row "sequences"
            // in groups of SPARSE_ROWS rows: the split-K partials then need room for one group only
            let (table, counts, rows) = (w.qsa_table.as_ref().unwrap(), w.qsa_counts.as_ref().unwrap(), w.qsa_rows.as_ref().unwrap());
            // rows [r0, r0 + n) attend through `tab` (QSA_TABLE_STRIDE per row) to rows of the pool `pv`
            let mha = |r0: usize, n: usize, pv: sys::blz_nvfp4_pool, tab: *const i32| -> Result<()> {
                // as the dense calls (within the partial-result workspace), at most 16
                let splits = match self.qsa_options.splits {
                    Some(requested) => self.attn_splits(n, 1, false, Some(requested))?,
                    None => self.attn_splits(n, 1, false, None)?.min(16),
                };
                let pages = Pages { pool: pv, table: tab, stride: QSA_TABLE_STRIDE };
                let group = QueryGroup {
                    rows: sys::blz_index_ptr { ptr: rows.ptr::<i32>().cast(), kind: sys::BLZ_I32 },
                    lengths: sys::blz_index_ptr { ptr: counts.at::<i32>(r0).cast(), kind: sys::BLZ_I32 },
                    sequences: n, query_len: 1, splits,
                };
                unsafe { attention.at(r0).split(pages, group, None) }
            };
            let tc_sparse_prefill = hd == 256 && heads % kvh == 0 && heads / kvh <= 16 && view.format == sys::BLZ_KV_NVFP4;
            match &self.host_kv {
                None => {
                    // Use Tensor-Core BF16 mma.m16n8k16 QSA sparse prefill directly on VRAM NVFP4 KV pool for
                    // prefill spans (>= 16 rows), while coalescing adjacent decode/short/verify rows into single
                    // batched split-K MHA launches (zero extra launch overhead on multi-sequence decode!).
                    let flush_mha = |start: usize, end: usize| -> Result<()> {
                        for r0 in (start..end).step_by(SPARSE_ROWS) {
                            mha(r0, (end - r0).min(SPARSE_ROWS), view, table.at::<i32>(r0 * QSA_TABLE_STRIDE))?;
                        }
                        Ok(())
                    };
                    let mut run_start: Option<usize> = None;
                    let mut run_end = 0usize;
                    for sp in spans {
                        if tc_sparse_prefill && sp.len >= 16 && !verify {
                            if let Some(s0) = run_start.take() {
                                flush_mha(s0, run_end)?;
                            }
                            check(
                                unsafe {
                                    sys::blz_nvfp4_qsa_sparse_prefill_counts(
                                        w.q.at::<u16>(sp.offset * heads * hd).cast(),
                                        (heads * hd) as i64,
                                        hd as i64,
                                        heads as c_int,
                                        view,
                                        null_mut(),
                                        0,
                                        sys::blz_index_ptr { ptr: null_mut(), kind: sys::BLZ_I32 },
                                        table.at::<i32>(sp.offset * QSA_TABLE_STRIDE),
                                        QSA_TABLE_STRIDE as i64,
                                        0,
                                        QSA_TABLE_STRIDE as c_int,
                                        counts.at::<i32>(sp.offset),
                                        null_mut(),
                                        null_mut(),
                                        null_mut(),
                                        1,
                                        sp.len as c_int,
                                        1.0 / (hd as f32).sqrt(),
                                        sys::BLZ_BF16,
                                        w.attn.at::<u16>(sp.offset * heads * hd).cast(),
                                        (heads * hd) as i64,
                                        hd as i64,
                                        s.0,
                                    )
                                },
                                "qsa sparse prefill (vram)",
                            )?;
                        } else {
                            match run_start {
                                Some(_) if run_end == sp.offset => run_end = sp.offset + sp.len,
                                Some(s0) => {
                                    flush_mha(s0, run_end)?;
                                    run_start = Some(sp.offset);
                                    run_end = sp.offset + sp.len;
                                }
                                None => {
                                    run_start = Some(sp.offset);
                                    run_end = sp.offset + sp.len;
                                }
                            }
                        }
                    }
                    if let Some(s0) = run_start {
                        flush_mha(s0, run_end)?;
                    }
                }
                Some(h) => {
                    let format = view.format;
                    let compact = kv::pool_view(h.scratch.each_ref().map(DevBuf::ptr), self.kv_global.ptr(), kvh, hd, format);
                    let no_cache = sys::blz_nvfp4_row_cache { tag: null_mut(), k_data: null_mut(), v_data: null_mut(), k_scale: null_mut(), v_scale: null_mut(), lines: 0 };
                    // BLAZE_KV_HOST_NOCACHE / BLAZE_KV_HOST_STAGE_ALL (checks): gathers without the row cache, every span staged
                    let cache = if h.use_cache { h.cache(slot) } else { no_cache };
                    let budget = self.qsa_budget();
                    let can_sparse_prefill = hd == 256 && heads % kvh == 0 && heads / kvh <= 16 && format == sys::BLZ_KV_NVFP4 && !verify;
                    let sparse_prefill = |r0: usize, n: usize, idx_tab: *const i32| -> Result<()> {
                        check(
                            unsafe {
                                sys::blz_nvfp4_qsa_sparse_prefill_counts(
                                    w.q.at::<u16>(r0 * heads * hd).cast(),
                                    (heads * hd) as i64,
                                    hd as i64,
                                    heads as c_int,
                                    compact,
                                    null_mut(),
                                    0,
                                    sys::blz_index_ptr { ptr: null_mut(), kind: sys::BLZ_I32 },
                                    idx_tab,
                                    QSA_TABLE_STRIDE as i64,
                                    0,
                                    QSA_TABLE_STRIDE as c_int,
                                    counts.at::<i32>(r0),
                                    null_mut(),
                                    null_mut(),
                                    null_mut(),
                                    1,
                                    n as c_int,
                                    1.0 / (hd as f32).sqrt(),
                                    sys::BLZ_BF16,
                                    w.attn.at::<u16>(r0 * heads * hd).cast(),
                                    (heads * hd) as i64,
                                    hd as i64,
                                    s.0,
                                )
                            },
                            "qsa sparse prefill",
                        )
                    };
                    // Coalesce adjacent decode, short prefill (< 8 rows), and verify spans into batched
                    // gather + fill + MHA launches (up to GATHER_ROWS). When any span in the run has >= 2 rows
                    // (e.g., speculative verify), deduplicate their heavily overlapping selected slots first so
                    // shared KV rows cross PCIe once, avoid cache-fill collisions, and stay hot in L2 for MHA.
                    let flush_host = |start: usize, end: usize, has_multi: bool| -> Result<()> {
                        for r0 in (start..end).step_by(GATHER_ROWS) {
                            let n = (end - r0).min(GATHER_ROWS);
                            let cap = (n * QSA_TABLE_STRIDE) as c_int;
                            if has_multi && n >= 2 {
                                let win_ht_cap = (2 * n * QSA_TABLE_STRIDE).next_power_of_two().min(h.ht_cap) as c_int;
                                check(
                                    unsafe {
                                        sys::blz_kv_host_dedup_gather(
                                            view, cache, table.at::<i32>(r0 * QSA_TABLE_STRIDE), QSA_TABLE_STRIDE as i64,
                                            counts.at::<i32>(r0), n as c_int, QSA_TABLE_STRIDE as c_int,
                                            h.ht_key.ptr(), h.ht_val.ptr(), win_ht_cap,
                                            h.unique_slots.ptr(), h.unique_n.ptr(), cap,
                                            h.remapped.ptr(), QSA_TABLE_STRIDE as i64,
                                            compact, h.fills.ptr(), h.fill_n.ptr(), cap, s.0,
                                        )
                                    },
                                    "kv host dedup gather",
                                )?;
                                check(unsafe { sys::blz_kv_host_fill(cache, compact, h.fills.ptr(), h.fill_n.ptr(), cap, s.0) }, "kv host fill")?;
                                mha(r0, n, compact, h.remapped.ptr())?;
                            } else {
                                check(unsafe { sys::cudaMemsetAsync(h.fill_n.ptr(), 0, 4, s.0) }, "fill count")?;
                                check(
                                    unsafe {
                                        sys::blz_kv_host_gather(view, cache, table.at::<i32>(r0 * QSA_TABLE_STRIDE), QSA_TABLE_STRIDE as i64,
                                                                counts.at::<i32>(r0), n as c_int, QSA_TABLE_STRIDE as c_int, compact,
                                                                QSA_TABLE_STRIDE as i64, h.fills.ptr(), h.fill_n.ptr(), cap, s.0)
                                    },
                                    "kv host gather",
                                )?;
                                check(unsafe { sys::blz_kv_host_fill(cache, compact, h.fills.ptr(), h.fill_n.ptr(), cap, s.0) }, "kv host fill")?;
                                mha(r0, n, compact, h.identity.ptr())?;
                            }
                        }
                        Ok(())
                    };
                    let mut run_start: Option<usize> = None;
                    let mut run_end = 0usize;
                    let mut run_multi = false;
                    for (i, sp) in spans.iter().enumerate() {
                        // Plain DSA always writes physical slots into `table` (never identity logical indices),
                        // so route it through dedup_gather / gather + VRAM row cache rather than logical staging.
                        if !plain && h.should_stage(sp.len > 1, verify, sp.kv_len, budget) {
                            if let Some(s0) = run_start.take() {
                                flush_host(s0, run_end, run_multi)?;
                                run_multi = false;
                            }
                            // short prefill span (or STAGE_ALL): stage the prefix sequentially
                            check(
                                unsafe {
                                    sys::blz_kv_host_gather(view, no_cache, self.req_to_token.at::<i32>(sp.row * self.ctx_stride()), 0,
                                                            self.meta_ptr::<i32>(m.kv_lens + i * 4), 1, sp.kv_len as c_int, compact, 0,
                                                            null_mut(), null_mut(), 0, s.0)
                                },
                                "kv host stage",
                            )?;
                            if can_sparse_prefill && sp.len >= 16 {
                                sparse_prefill(sp.offset, sp.len, table.at::<i32>(sp.offset * QSA_TABLE_STRIDE))?;
                            } else {
                                for r0 in (sp.offset..sp.offset + sp.len).step_by(SPARSE_ROWS) {
                                    mha(r0, (sp.offset + sp.len - r0).min(SPARSE_ROWS), compact, table.at::<i32>(r0 * QSA_TABLE_STRIDE))?;
                                }
                            }
                            continue;
                        }
                        if !verify && sp.len >= 8 {
                            if let Some(s0) = run_start.take() {
                                flush_host(s0, run_end, run_multi)?;
                                run_multi = false;
                            }
                            // long prefill span: deduplicate selected KV slots across each window before gathering
                            // through the row cache so shared rows cross PCIe once. When the full sequence fits inside
                            // the compact dedup buffer (<= GATHER_ROWS * QSA_TABLE_STRIDE = 131K slots), any query
                            // window can touch at most sp.kv_len distinct slots — batch up to PREFILL_GATHER_ROWS
                            // (512) rows so sparse prefill saturates every SM and eliminates 8x redundant re-gathers.
                            let dedup_cap = GATHER_ROWS * QSA_TABLE_STRIDE;
                            let dedup_rows = if sp.kv_len <= dedup_cap { PREFILL_GATHER_ROWS } else { GATHER_ROWS };
                            for r0 in (sp.offset..sp.offset + sp.len).step_by(dedup_rows) {
                                let n = (sp.offset + sp.len - r0).min(dedup_rows);
                                let unique_cap = sp.kv_len.min(n * QSA_TABLE_STRIDE).min(dedup_cap).max(1);
                                let cap = unique_cap as c_int;
                                let win_ht_cap = (2 * unique_cap).next_power_of_two().min(h.ht_cap) as c_int;
                                check(
                                    unsafe {
                                        sys::blz_kv_host_dedup_gather(
                                            view, cache, table.at::<i32>(r0 * QSA_TABLE_STRIDE), QSA_TABLE_STRIDE as i64,
                                            counts.at::<i32>(r0), n as c_int, QSA_TABLE_STRIDE as c_int,
                                            h.ht_key.ptr(), h.ht_val.ptr(), win_ht_cap,
                                            h.unique_slots.ptr(), h.unique_n.ptr(), cap,
                                            h.remapped.ptr(), QSA_TABLE_STRIDE as i64,
                                            compact, h.fills.ptr(), h.fill_n.ptr(), cap, s.0,
                                        )
                                    },
                                    "kv host dedup gather",
                                )?;
                                check(unsafe { sys::blz_kv_host_fill(cache, compact, h.fills.ptr(), h.fill_n.ptr(), cap, s.0) }, "kv host fill")?;
                                if can_sparse_prefill && n >= 16 {
                                    sparse_prefill(r0, n, h.remapped.ptr())?;
                                } else {
                                    mha(r0, n, compact, h.remapped.ptr())?;
                                }
                            }
                            continue;
                        }
                        match run_start {
                            Some(_) if run_end == sp.offset => {
                                run_end = sp.offset + sp.len;
                                run_multi |= sp.len >= 2;
                            }
                            Some(s0) => {
                                flush_host(s0, run_end, run_multi)?;
                                run_start = Some(sp.offset);
                                run_end = sp.offset + sp.len;
                                run_multi = sp.len >= 2;
                            }
                            None => {
                                run_start = Some(sp.offset);
                                run_end = sp.offset + sp.len;
                                run_multi = sp.len >= 2;
                            }
                        }
                    }
                    if let Some(s0) = run_start {
                        flush_host(s0, run_end, run_multi)?;
                    }
                }
            }
            if plain { wide::round_mx(w.attn.ptr(),t*heads*hd,s)?; } else {self.attn_gate(t)?;}
            a.o.run(&self.lin, w.attn.ptr(), heads * hd, t, w.x.ptr(), cfg.hidden, s)?;
            return Ok(());
        }
        let step = PagedStep {
            pages: Pages { pool: view, table: self.req_to_token.ptr(), stride: self.ctx_stride() },
            request_ids: self.meta_ptr(m.req_idx), lengths: self.meta_ptr(m.kv_lens),
            tree_mask: tree.then(|| self.meta_ptr::<u64>(m.tree_mask).cast_const()),
            prefill: self.prefill_kernel.for_step(!verify), fp16_accumulate: self.attn_f16,
            verify_mode: self.verify_mode,
        };
        let batch = PagedBatch {
            step, spans,
            splits: |count, rows, tree| self.attn_splits(count, rows, tree, None),
            mode: |rows: usize| self.attn_policy.get(rows).copied().flatten().map(|choice| choice.mode),
        };
        unsafe { attention.enqueue(batch) }?;
        // (in the cache's rotated basis under --kv-rotate)
        self.dump(format_args!("attn_core_{}", slot), w.attn.ptr(), t, heads * hd)?;
        if plain { wide::round_mx(w.attn.ptr(),t*heads*hd,s)?; } else {self.attn_gate(t)?;}
        a.o.run(&self.lin, w.attn.ptr(), heads * hd, t, w.x.ptr(), cfg.hidden, s)?;
        Ok(())
    }

    /// The output gate of `t` attention rows: attn *= sigmoid(gate), after the rotation back from the cache's basis
    /// under Options::kv_rotate (one pass).
    fn attn_gate(&self, t: usize) -> Result<()> {
        let (heads, hd, w, s) = (self.dims.heads, self.cfg.attn.head_dim, &self.work, &self.stream);
        if let Some(kind) = self.kv_rotate {
            check(unsafe { sys::blz_rht_inverse_mul_sigmoid(w.attn.ptr(), w.gate.ptr(), t as i64, heads as c_int, hd as c_int, kind, s.0) }, "unrotate + gate")
        } else {
            check(unsafe { sys::blz_mul_sigmoid(w.attn.ptr(), w.gate.ptr(), (t * heads * hd) as i64, s.0) }, "gate")
        }
    }

    /// Measure the dense decode / verify kernels and splits for every query length of one request up to the longest
    /// verify (attn_tune.rs) on the first softmax layer's pool near its longest context, or take them from the cache.
    /// Returns the lengths measured (0: cached, or the built-in rules apply).
    fn tune_attention(&mut self) -> Result<usize> {
        use crate::attn_tune::{self, Choice};
        let (heads, kvh, hd) = (self.dims.heads, self.dims.kv_heads, self.cfg.attn.head_dim);
        let enabled = std::env::var("BLAZE_TUNE").map(|v| v != "0").unwrap_or(true);
        let format = self.opts.kv_dtype.format();
        if !enabled || self.opts.verify_attention != VerifyAttention::Auto || format != sys::BLZ_KV_NVFP4 || hd != 256
            || self.cfg.qsa.is_some() || self.kv.is_empty() || kvh == 0 || heads % kvh != 0 {
            return Ok(0);
        }
        let max_q = self.opts.max_verify.clamp(1, PREFILL_KERNEL_ROWS - 1);
        // near the longest context (attention dominates there), capped so that measuring stays a fraction of a second
        let ctx = (self.ctx_stride().min(self.opts.max_tokens).saturating_sub(64) / 4096 * 4096).min(262_144);
        if ctx < 16_384 {
            return Ok(0);
        }
        let key = attn_tune::key(heads, kvh, hd, format, self.attn_f16, self.decode_f16, ctx);
        if let Some(t) = attn_tune::load(self.tp.rank, &key, max_q) {
            self.attn_policy = t;
            return Ok(0);
        }
        let s = &self.stream;
        // one request over `ctx` positions, its cache pages of 64 slots in a scattered order as a filled pool's
        let pages = ctx / 64;
        let mut order: Vec<usize> = (0..pages).collect();
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        for i in (1..pages).rev() {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            order.swap(i, (x % (i as u64 + 1)) as usize);
        }
        let r2t: Vec<i32> = (0..ctx).map(|p| (order[p / 64] * 64 + p % 64) as i32).collect();
        let d_r2t = DevBuf::from_slice(&r2t)?;
        let d_req = DevBuf::from_slice(&[0i32])?;
        let d_len = DevBuf::from_slice(&[ctx as i32])?;
        let pool = &self.kv[0];
        let view = kv::pool_view(pool.each_ref().map(DevBuf::ptr), self.kv_global.ptr(), kvh, hd, format);
        let w = &self.work;
        let cap = (w.partial_o.bytes() / (heads * hd * 4)).min(w.partial_ml.bytes() / (heads * 2 * 4));
        let group = heads / kvh;
        let timer = crate::gpu::Timer::new()?;
        let mut table = vec![None; max_q + 1];
        for q in 1..=max_q {
            let rows = q * group;
            let mut modes = vec![0];
            if rows > 16 {
                modes.push(3 + self.attn_f16 as c_int);
            }
            if rows > 48 {
                modes.push(1 + self.attn_f16 as c_int);
            }
            let mut best: Option<(f32, Choice)> = None;
            for mode in modes {
                unsafe { sys::blz_mha_set_verify(mode) };
                let vt = unsafe { sys::blz_nvfp4_mha_verify_tiles(heads as c_int, kvh as c_int, q as c_int) } as usize;
                if mode != 0 && vt == 0 {
                    continue;
                }
                let base = if vt == 0 {
                    let mt = rows.div_ceil(16).min(3);
                    (4 * self.num_sms / (q.div_ceil((16 * mt / group).max(1)) * kvh)).clamp(1, 64)
                } else {
                    (self.num_sms / (vt * kvh)).clamp(1, 64)
                };
                let parts = unsafe { sys::blz_nvfp4_mha_parts(heads as c_int, kvh as c_int, q as c_int, 1) } as usize;
                for splits in attn_tune::split_candidates(base) {
                    if bounded_mha_splits(splits, q, parts, cap)? != splits {
                        continue;
                    }
                    let attention = PagedAttention {
                        stream: s, query: w.q.ptr(), output: w.attn.ptr(), heads, dim: hd,
                        partial_output: w.partial_o.ptr(), partial_stats: w.partial_ml.ptr(),
                    };
                    let pages = Pages { pool: view, table: d_r2t.ptr(), stride: ctx };
                    let run = || {
                        let group = QueryGroup {
                            rows: sys::blz_index_ptr { ptr: d_req.ptr(), kind: sys::BLZ_I32 },
                            lengths: sys::blz_index_ptr { ptr: d_len.ptr(), kind: sys::BLZ_I32 },
                            sequences: 1, query_len: q, splits,
                        };
                        unsafe { attention.split(pages, group, None) }
                    };
                    run()?;
                    timer.start(s)?;
                    for _ in 0..3 {
                        run()?;
                    }
                    let ms = timer.stop(s)?;
                    if best.is_none_or(|(b, _)| ms < b) {
                        best = Some((ms, Choice { mode, splits }));
                    }
                }
            }
            table[q] = best.map(|b| b.1);
        }
        unsafe { sys::blz_mha_set_verify(self.verify_mode) };
        attn_tune::store(self.tp.rank, &key, &table);
        self.attn_policy = table;
        Ok(max_q)
    }

    /// Context splits of an attention call of `count` requests of `q_len` query rows: about four CTAs per SM over the
    /// call's query tiles and KV heads (a verify span of a few rows gets as many as a decode step, not one CTA walking
    /// the whole context), within the partial-result workspace.
    fn attn_splits(&self, count: usize, q_len: usize, tree: bool, requested: Option<usize>) -> Result<usize> {
        ensure!(count > 0 && q_len > 0, "attention requires nonempty query rows");
        let (heads, kvh, hd) = (self.dims.heads, self.dims.kv_heads, self.cfg.attn.head_dim);
        let group = heads / kvh;
        let mt = (q_len * group).div_ceil(16).min(3);
        let tiles = q_len.div_ceil((16 * mt / group).max(1));
        let cap = (self.work.partial_o.bytes() / (heads * hd * 4)).min(self.work.partial_ml.bytes() / (heads * 2 * 4));
        // the shared-dequantization kernel (NVFP4 pools) runs one CTA an SM: one full wave
        let vt = if self.opts.kv_dtype.format() == sys::BLZ_KV_NVFP4 && !tree {
            (unsafe { sys::blz_nvfp4_mha_verify_tiles(heads as c_int, kvh as c_int, q_len as c_int) }) as usize
        } else {
            0
        };
        let tuned = if tree { None } else { self.attn_policy.get(q_len).copied().flatten() };
        let target = requested.unwrap_or_else(|| match (tuned, vt) {
            (Some(c), _) => (c.splits / count).max(1),
            (None, 0) => (4 * self.num_sms / (count * tiles * kvh)).clamp(1, 64),
            (None, vt) => (self.num_sms / (count * vt * kvh)).clamp(1, 64),
        });
        let parts = unsafe { sys::blz_nvfp4_mha_parts(heads as c_int, kvh as c_int, q_len as c_int, 1) } as usize;
        let rows = count.checked_mul(q_len).context("attention row count overflow")?;
        bounded_mha_splits(target, rows, parts, cap)
    }

    fn prefetch_mlp(&self, layer: &Layer, t: usize) -> Result<()> {
        match &layer.mlp {
            Mlp::Absent => Ok(()),
            Mlp::Dense { gu, .. } => self.prefetch(gu, t),
            Mlp::Moe { gate, .. } => self.prefetch(gate, t),
        }
    }

    /// Before a verify of row `row` (verify slot `k`: the sequence's index among the step's verifying sequences): keep
    /// the QSA rings that verification overwrites.
    pub fn pre_verify(&self, row: usize, k: usize) -> Result<()> {
        if let (Some(q), Some(buf)) = (&self.cfg.qsa, &self.qsa_commit_buffers) {
            check(unsafe {
                sys::blz_qsa_commit_ring(buf.ptr(), self.qsa_record.len() as c_int, q.compress_ratio as c_int,
                    q.head_dim as c_int, row, k, 0, 0, 0, 1, self.stream.0)
            }, "save QSA rings")?;
        }
        Ok(())
    }

    /// A tree verify's accepted path (verify slot `k`): move its rows to the front of the sequence's rows, `rows`
    /// pairs (src, dst) of step rows (captured hidden states, GDN records) and `slots` pairs of KV slots, so that the
    /// commit replays it as a chain. Pairs in increasing order with src >= dst (a compaction in place).
    pub fn tree_moves(&self, k: usize, rows: &[(i32, i32)], slots: &[(i32, i32)]) -> Result<()> {
        let (Some((rb, nr)), Some((kb, nk))) = (&self.tree_row_bufs, &self.tree_kv_bufs) else {
            bail!("tree commit without tree buffers");
        };
        let mv = self.opts.max_verify;
        if rows.len() > mv || slots.len() > mv {
            bail!("tree commit of {} rows (max {mv})", rows.len().max(slots.len()));
        }
        let flat = |p: &[(i32, i32)]| -> Vec<i32> { p.iter().flat_map(|&(a, b)| [a, b]).collect() };
        let base = k * 5 * mv * 4;
        let s = &self.stream;
        if !rows.is_empty() {
            self.tree_pairs.upload_at(base, &flat(rows))?;
            check(unsafe { sys::blz_move_rows(rb.ptr(), *nr as c_int, self.tree_pairs.at::<u8>(base).cast(), rows.len() as c_int, s.0) }, "tree row moves")?;
        }
        if !slots.is_empty() {
            self.tree_pairs.upload_at(base + 2 * mv * 4, &flat(slots))?;
            check(
                unsafe { sys::blz_move_rows(kb.ptr(), *nk as c_int, self.tree_pairs.at::<u8>(base + 2 * mv * 4).cast(), slots.len() as c_int, s.0) },
                "tree kv moves",
            )?;
            if let Some(h) = &self.host_kv {
                let dsts: Vec<i32> = slots.iter().map(|&(_, dst)| dst).collect();
                self.tree_pairs.upload_at(base + 4 * mv * 4, &dsts)?;
                let idx = sys::blz_index_ptr { ptr: self.tree_pairs.at::<u8>(base + 4 * mv * 4).cast(), kind: sys::BLZ_I32 };
                for layer_slot in 0..self.kv.len() {
                    check(
                        unsafe { sys::blz_nvfp4_row_cache_invalidate(h.cache(layer_slot), idx, dsts.len() as i64, s.0) },
                        "tree row cache invalidate",
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Replay the first `accepted` rows of the last verify (row `row`'s sequence, verify slot `k`, its rows at `offset`
    /// in the step, which started at position `start` with `tokens`) into the recurrent states: GDN conv and recurrent
    /// state, the PLE conv state and n-gram history, the QSA ring of the trailing block, as if the rows had been
    /// decoded one by one.
    pub fn commit(&self, row: usize, accepted: usize, start: usize, tokens: &[i64], k: usize, offset: usize) -> Result<()> {
        let s = &self.stream;
        if let (Some(q), Some(buf)) = (&self.cfg.qsa, &self.qsa_commit_buffers) {
            check(unsafe {
                sys::blz_qsa_commit_ring(buf.ptr(), self.qsa_record.len() as c_int, q.compress_ratio as c_int,
                    q.head_dim as c_int, row, k, start, accepted, offset, 0, s.0)
            }, "restore QSA rings")?;
        }
        if accepted == 0 {
            return Ok(());
        }
        if let (Some((conv, hist)), Some(rec), Some(pc), Some(hc)) = (&self.ple_state, &self.ple_record, &self.cfg.ple, &self.cfg.hc) {
            let ple = self.layers[pc.layers[0] - self.layer0].ple.as_ref().unwrap();
            let ch = hc.count * self.cfg.hidden;
            let ple_off = k * 32;
            {
                let mut staging = self.commit_staging.borrow_mut();
                let vals = [0i32, accepted as i32, row as i32];
                let bytes = unsafe { std::slice::from_raw_parts(vals.as_ptr().cast::<u8>(), 12) };
                staging.host_slice_mut()[ple_off..ple_off + 12].copy_from_slice(bytes);
                unsafe { staging.upload_regions(&self.commit_meta, [(ple_off, 12)], s) }?;
            }
            let dummy = self.work.ple_key.as_ref().unwrap();
            check(
                unsafe {
                    sys::blz_ple_conv(rec.at::<u16>(offset * ch), rec.at::<u16>(offset * ch), self.commit_meta.at(k * 8), self.commit_meta.at(k * 8 + 2), 1, ch as c_int,
                                      pc.conv_kernel as c_int, pc.ngram_size as c_int, ple.conv_w.ptr(), conv.ptr(), 1, dummy.ptr(), s.0)
                },
                "commit ple conv",
            )?;
            let previous = tokens[accepted.saturating_sub(2)];
            check(unsafe {
                sys::blz_ngram_commit(hist.at::<i64>(row * 2), previous, tokens[accepted - 1], (accepted == 1) as c_int, s.0)
            }, "commit PLE history")?;
        }
        if self.cfg.gdn.is_none() {
            return Ok(());
        }
        // the replay reads rows [offset, offset + accepted) of the records and writes state row `row`, all through the
        // slot's commit metadata: the kernels' arguments are the same every round, so one CUDA graph per verify slot
        let gdn_off = k * 32 + 16;
        {
            let mut staging = self.commit_staging.borrow_mut();
            let vals = [offset as i32, (offset + accepted) as i32, row as i32];
            let bytes = unsafe { std::slice::from_raw_parts(vals.as_ptr().cast::<u8>(), 12) };
            staging.host_slice_mut()[gdn_off..gdn_off + 12].copy_from_slice(bytes);
            unsafe { staging.upload_regions(&self.commit_meta, [(gdn_off, 12)], s) }?;
        }
        if accepted <= 16
            && let Some((ptrs, n_layers)) = &self.gdn_commit_ptrs
        {
            let gc = self.cfg.gdn.as_ref().unwrap();
            let (kh, vh) = (self.dims.k_heads, self.dims.v_heads);
            let channels = self.cfg.conv_channels(kh,vh);
            let meta: *const i32 = self.commit_meta.at(k * 8 + 4);
            let n = *n_layers;
            check(
                unsafe {
                    sys::blz_gdn_conv_commit_batch(ptrs.at(0), ptrs.at(n), ptrs.at(2 * n), n as c_int, meta,
                                                   channels as c_int, gc.conv_kernel as c_int, s.0)
                },
                "commit conv batch",
            )?;
            return check(
                unsafe {
                    sys::blz_gdn_recurrent_commit_batch_ex(ptrs.at(0), ptrs.at(3 * n), ptrs.at(4 * n), ptrs.at(5 * n),
                                                           n as c_int, meta, kh as c_int, vh as c_int,
                                                           gc.k_dim as c_int, gc.v_dim as c_int,
                                                           self.cfg.delta_updates() as c_int, s.0)
                },
                "commit recurrent batch",
            );
        }
        self.commit_graphs.launch_required(k, s, || self.commit_replay(k))
    }

    /// The GDN part of a commit (verify slot `k`): conv and recurrent replay of the slot's accepted rows.
    fn commit_replay(&self, k: usize) -> Result<()> {
        let gc = self.cfg.gdn.as_ref().unwrap();
        let (w, s) = (&self.work, &self.stream);
        let (kh, vh) = (self.dims.k_heads, self.dims.v_heads);
        let channels = self.cfg.conv_channels(kh,vh);
        let seq_start: *const i32 = self.commit_meta.at(k * 8 + 4);
        let slots: *const i32 = self.commit_meta.at(k * 8 + 6);
        let updates = self.cfg.delta_updates();
        for visit in &self.visits {
            let Mixer::Gdn(g) = &self.layers[visit.weight].mixer else { continue };
            let slot = visit.slot;
            let [qkv, gg, beta] = &self.records[slot];
            check(
                unsafe {
                    sys::blz_gdn_conv_ex(qkv.ptr(), channels as i64, seq_start, slots, 1, channels as c_int, gc.conv_kernel as c_int,
                                         g.conv_w.ptr(), self.conv_state[slot].ptr(), w.conv.ptr(), 1, s.0)
                },
                "commit conv",
            )?;
            if updates > 1 {
                check(
                    unsafe {
                        sys::blz_gdn_multi_update(w.conv.ptr(), gg.ptr(), beta.ptr(), seq_start, slots, 1,
                                                  kh as i32, vh as i32, gc.k_dim as i32, gc.v_dim as i32,
                                                  updates as i32, self.rec_state[slot].ptr(), w.core.ptr(), 1, s.0)
                    },
                    "commit GDP recurrent",
                )?;
            } else {
                check(
                    unsafe {
                        sys::blz_gdn_recurrent_ex(w.conv.ptr(), gg.ptr(), beta.ptr(), seq_start, slots, 1, 0, kh as c_int, vh as c_int,
                                                  gc.k_dim as c_int, gc.v_dim as c_int, self.rec_state[slot].ptr(), w.core.ptr(), 1,
                                                  s.0)
                    },
                    "commit recurrent",
                )?;
            }
        }
        Ok(())
    }

    fn gdn(&self, g: &Gdn, slot: usize, t: usize, seqs: usize, verify: bool, tree: bool) -> Result<()> {
        let gc = self.cfg.gdn.as_ref().unwrap();
        let (cfg, w, s) = (&self.cfg, &self.work, &self.stream);
        let ld = g.in_proj.n;
        g.in_proj.run(&self.lin, w.normed.ptr(), cfg.hidden, t, w.proj.ptr(), ld, s)?;
        self.prefetch(&g.out, t)?;
        let (kh, vh) = (self.dims.k_heads, self.dims.v_heads);
        let channels = cfg.conv_channels(kh,vh);
        let z: *const u16 = w.proj.at(channels);
        let b: *const u16 = w.proj.at(channels + vh * gc.v_dim);
        let a: *const u16 = w.proj.at(channels + vh * gc.v_dim + vh);
        let m = &self.meta;
        let write = (!verify) as c_int;
        // a verify records its inputs for the commit's replay: the convolution copies its input rows, the gate writes
        // g and beta straight into the records (the recurrence reads them there)
        let (rec_qkv, g_out, beta_out): (*mut u16, *mut f32, *mut f32) = if verify {
            let [rq, rg, rb] = &self.records[slot];
            (rq.ptr(), rg.ptr(), rb.ptr())
        } else {
            (null_mut(), w.g.ptr(), w.beta.ptr())
        };
        if tree {
            check(
                unsafe {
                    sys::blz_gdn_conv_tree(w.proj.ptr(), ld as i64, self.meta_ptr(m.tree_parent), self.meta_ptr(m.seq_start),
                                           self.meta_ptr(m.seq_slots), seqs as c_int, channels as c_int, gc.conv_kernel as c_int,
                                           g.conv_w.ptr(), self.conv_state[slot].ptr(), w.conv.ptr(), rec_qkv, s.0)
                },
                "gdn_conv tree",
            )?;
        } else if !verify && seqs == 1 && (64..=32 * 65535).contains(&t) {
            check(unsafe {
                sys::blz_gdn_conv_prefill(w.proj.ptr(), ld as i64, self.meta_ptr(m.seq_start), self.meta_ptr(m.seq_slots),
                                          t as c_int, channels as c_int, gc.conv_kernel as c_int, g.conv_w.ptr(),
                                          self.conv_state[slot].ptr(), w.conv.ptr(), s.0)
            }, "gdn_conv prefill")?;
        } else {
            check(
                unsafe {
                    sys::blz_gdn_conv_rec(w.proj.ptr(), ld as i64, self.meta_ptr(m.seq_start), self.meta_ptr(m.seq_slots), seqs as c_int,
                                          channels as c_int, gc.conv_kernel as c_int, g.conv_w.ptr(), self.conv_state[slot].ptr(),
                                          w.conv.ptr(), write, rec_qkv, s.0)
                },
                "gdn_conv",
            )?;
        }
        if let Some(p) = &cfg.mistral {
            let u = p.updates as i32;
            check(unsafe{sys::blz_delta_gates(b,ld as i32,g.a_log.ptr(),g.dt_bias.ptr(),t as i32,vh as i32,u,g_out,beta_out,s.0)},"GDP gates")?;
            if tree {
                let scratch = self.tree_scratch.as_ref().unwrap();
                check(unsafe{sys::blz_gdn_multi_update_tree(w.conv.ptr(),g_out,beta_out,self.meta_ptr(m.tree_prog),
                    self.meta_ptr(m.seq_start),self.meta_ptr(m.seq_slots),seqs as i32,kh as i32,vh as i32,
                    gc.k_dim as i32,gc.v_dim as i32,u,self.rec_state[slot].ptr(),scratch.ptr(),
                    self.opts.tree_levels as i32,w.core.ptr(),s.0)},"GDP recurrence tree")?;
            } else {
                let (ws_ptr, ws_bytes) = if w.gdn_prefill_ws.bytes() > 0 {
                    (w.gdn_prefill_ws.ptr(), w.gdn_prefill_ws.bytes())
                } else {
                    (null_mut(), 0)
                };
                check(unsafe{sys::blz_gdn_multi_update_ws(w.conv.ptr(),g_out,beta_out,self.meta_ptr(m.seq_start),self.meta_ptr(m.seq_slots),
                    seqs as i32,t as i32,kh as i32,vh as i32,gc.k_dim as i32,gc.v_dim as i32,u,self.rec_state[slot].ptr(),w.core.ptr(),
                    write,ws_ptr,ws_bytes,s.0)},"GDP recurrence")?;
            }
            check(unsafe{sys::blz_gated_rmsnorm(w.core.ptr(),(vh*gc.v_dim) as i64,z,ld as i64,g.norm.ptr(),cfg.rms_eps,
                t as i32,vh as i32,gc.v_dim as i32,2,w.core_normed.ptr(),s.0)},"GDP gate before norm")?;
            return g.out.run(&self.lin,w.core_normed.ptr(),vh*gc.v_dim,t,w.x.ptr(),cfg.hidden,s);
        }
        check(
            unsafe {
                sys::blz_gdn_gate(a, ld as i64, b, ld as i64, g.a_log.ptr(), g.dt_bias.ptr(), t as c_int, vh as c_int,
                                  g_out, beta_out, s.0)
            },
            "gdn_gate",
        )?;
        if tree {
            let scratch = self.tree_scratch.as_ref().unwrap();
            check(
                unsafe {
                    sys::blz_gdn_recurrent_tree(w.conv.ptr(), g_out, beta_out, self.meta_ptr(m.tree_prog), self.meta_ptr(m.seq_start),
                                                self.meta_ptr(m.seq_slots), seqs as c_int, kh as c_int, vh as c_int, gc.k_dim as c_int,
                                                gc.v_dim as c_int, self.rec_state[slot].ptr(), scratch.ptr(),
                                                self.opts.tree_levels as c_int, w.core.ptr(), s.0)
                },
                "gdn_recurrent tree",
            )?;
        } else {
            let (ws_ptr, ws_bytes) = if w.gdn_prefill_ws.bytes() > 0 {
                (w.gdn_prefill_ws.ptr(), w.gdn_prefill_ws.bytes())
            } else {
                (null_mut(), 0)
            };
            check(
                unsafe {
                    sys::blz_gdn_recurrent_ws(w.conv.ptr(), g_out, beta_out, self.meta_ptr(m.seq_start), self.meta_ptr(m.seq_slots),
                                              seqs as c_int, t as c_int, kh as c_int, vh as c_int, gc.k_dim as c_int, gc.v_dim as c_int,
                                              self.rec_state[slot].ptr(), w.core.ptr(), write, ws_ptr, ws_bytes, s.0)
                },
                "gdn_recurrent",
            )?;
        }
        check(
            unsafe {
                sys::blz_gated_rmsnorm(w.core.ptr(), (vh * gc.v_dim) as i64, z, ld as i64, g.norm.ptr(), cfg.rms_eps,
                                       t as c_int, vh as c_int, gc.v_dim as c_int, gc.sigmoid_gate as c_int, w.core_normed.ptr(), s.0)
            },
            "gated_rmsnorm",
        )?;
        g.out.run(&self.lin, w.core_normed.ptr(), vh * gc.v_dim, t, w.x.ptr(), cfg.hidden, s)?;
        Ok(())
    }

    fn mlp(&self, vi: usize, layer: &Layer, t: usize) -> Result<()> {
        let (cfg, w, s) = (&self.cfg, &self.work, &self.stream);
        let h = cfg.hidden;
        match &layer.mlp {
            Mlp::Absent => Ok(()),
            Mlp::Moe { expert_slot, gate, shared } => {
                let MlpConfig::Moe { experts, top_k, norm_topk, .. } = cfg.mlp else { unreachable!() };
                gate.run(&self.lin, w.normed.ptr(), h, t, w.proj.ptr(), gate.n, s)?;
                check(
                    unsafe {
                        sys::blz_router_topk(w.proj.ptr(), gate.n as i64, t as c_int, experts as c_int, top_k as c_int,
                                             norm_topk as c_int, w.ids.ptr(), w.weights.ptr(), s.0)
                    },
                    "router",
                )?;
                let Some(shared) = shared else {
                    return self.moe_forward(*expert_slot, w.normed.ptr(), t, w.ids.ptr(), w.weights.ptr(), w.x.ptr());
                };
                // On narrow calls (`forward_begin`/`forward_end`), launch routed MoE first so CPU/GPU1 mailboxes wake
                // immediately, then run `shared_expert` directly on `s` while waiting for CPU/GPU1 before combining.
                let shared_intermediate = shared.down.k;
                let gu_ld = shared.gu.n;
                let split = self.moe_can_split_narrow(t);
                if split {
                    self.moe_forward_begin(*expert_slot, w.normed.ptr(), t, w.ids.ptr(), w.weights.ptr())?;
                } else {
                    self.moe_forward(*expert_slot, w.normed.ptr(), t, w.ids.ptr(), w.weights.ptr(), w.moe_out.ptr())?;
                }
                shared.gu.run(&self.lin, w.normed.ptr(), h, t, w.gu.ptr(), gu_ld, s)?;
                let up: *const u16 = w.gu.at(shared_intermediate);
                if let Some((xc, xs)) = shared.down.mxfp8_prequant_buf(&self.lin, t) {
                    check(
                        unsafe {
                            sys::blz_silu_mul_to_mxfp8(w.gu.ptr(), gu_ld as i64, up, gu_ld as i64, t as c_int,
                                                       shared_intermediate as c_int, xc, xs, s.0)
                        },
                        "silu_mul -> MXFP8",
                    )?;
                    shared.down.run_mxfp8_prequant(&self.lin, xc, xs, t, w.shared.ptr(), h, s)?;
                } else {
                    check(
                        unsafe {
                            sys::blz_silu_mul(w.gu.ptr(), gu_ld as i64, up, gu_ld as i64, t as c_int, shared_intermediate as c_int,
                                              w.shared_act.ptr(), s.0)
                        },
                        "silu_mul",
                    )?;
                    shared.down.run(&self.lin, w.shared_act.ptr(), shared_intermediate, t, w.shared.ptr(), h, s)?;
                }
                if split {
                    self.moe_forward_end(*expert_slot, t, w.weights.ptr(), w.moe_out.ptr())?;
                }
                if shared.gated {
                    let logit: *const u16 = w.proj.at(experts);
                    check(
                        unsafe {
                            sys::blz_add_sigmoid_scaled(w.moe_out.ptr(), w.shared.ptr(), logit, gate.n as i64, t as c_int, h as c_int,
                                                        w.x.ptr(), s.0)
                        },
                        "shared gate",
                    )
                } else {
                    check(unsafe { sys::blz_add(w.moe_out.ptr(), w.shared.ptr(), (t * h) as i64, w.x.ptr(), s.0) }, "add")
                }
            }
            Mlp::Dense { gu, down } => {
                let inter = gu.n / 2;
                gu.run(&self.lin, w.normed.ptr(), h, t, w.proj.ptr(), gu.n, s)?;
                let up: *const u16 = w.proj.at(inter);
                if let Some((xc, xs)) = down.mxfp8_prequant_buf(&self.lin, t) {
                    check(
                        unsafe { sys::blz_silu_mul_to_mxfp8(w.proj.ptr(), gu.n as i64, up, gu.n as i64, t as c_int, inter as c_int, xc, xs, s.0) },
                        "silu_mul -> MXFP8",
                    )?;
                    down.run_mxfp8_prequant(&self.lin, xc, xs, t, w.x.ptr(), h, s)?;
                } else {
                    check(
                        unsafe { sys::blz_silu_mul(w.proj.ptr(), gu.n as i64, up, gu.n as i64, t as c_int, inter as c_int, w.shared_act.ptr(), s.0) },
                        "silu_mul",
                    )?;
                    down.run(&self.lin, w.shared_act.ptr(), inter, t, w.x.ptr(), h, s)?;
                }
                if let Some(next) = self.visits.get(vi + 1) {
                    self.prefetch(self.layers[next.weight].mixer.projections()[0], t)?;
                }
                Ok(())
            }
        }
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        self.moe = None;
        unsafe {
            sys::blz_gemm_destroy(self.lin.gemm);
        }
    }
}

pub fn describe_load(path: &Path) -> Result<String> {
    let cfg = ModelConfig::load(path).with_context(|| format!("loading {}", path.display()))?;
    Ok(format!("{} layers, hidden {}", cfg.layers.len(), cfg.hidden))
}

#[cfg(test)]
mod stage_tests {
    #[test]
    fn logits_buffer_width_matches_the_head_output() {
        assert_eq!(super::logits_width(32000, 8000, 4, false), 8000);
        assert_eq!(super::logits_width(32000, 8000, 4, true), 32000);
        assert_eq!(super::logits_width(32000, 32000, 1, false), 32000);
    }

    #[test]
    fn attention_splits_respect_sparse_workspace_capacity() {
        assert_eq!(super::bounded_mha_splits(16, 1024, 4, 4096).unwrap(),1);
        assert_eq!(super::bounded_mha_splits(16, 1024, 4, 32768).unwrap(),8);
        assert_eq!(super::bounded_mha_splits(3, 1, 4, 32768).unwrap(),3);
        assert!(super::bounded_mha_splits(16, 1024, 4, 4095).is_err());
        assert!(super::bounded_mha_splits(0, 1024, 4, 4096).is_err());
        assert!(super::bounded_mha_splits(65, 1024, 4, 4096).is_err());
    }
    #[test]
    fn stage_cores_split_a_cpu_list() {
        assert_eq!(super::stage_cores("3-4,6,9-12", 0, 2).unwrap(), "3-4,6,9");
        assert_eq!(super::stage_cores("3-4,6,9-12", 1, 2).unwrap(), "10-12");
        assert_eq!(super::stage_cores("", 1, 2).unwrap(), "");
    }
}
