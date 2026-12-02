use super::KvDtype;
use super::dspark::{Cache as DraftCache, Draft};
use super::cuda::{AttentionScratch, Compute, Dense, from_bf16, prefill_attention_rows, to_bf16};
use super::generate::Input;
use super::vision::Vision;
use super::weights::{Experts, read_float};
use crate::config::{CheckpointMetadata, InklingLoop, MlpConfig, ModelConfig};
use crate::expert_rg16;
use crate::expert_runtime::MoeEngine;
use crate::gpu;
use crate::kv::{KvRow, SequenceKv, WindowReservation};
use crate::layer_walk::tensor_channels;
use crate::linear::Cut;
use crate::prefix_cache::{PrefixCache, SnapKind};
use crate::speculation::LookupDraft;
use crate::weights::{Checkpoint, Dtype};
use anyhow::{Context, Result, ensure};
use std::{collections::BTreeMap, ops::Range, path::Path};

#[path = "resident.rs"]
mod resident;
pub(super) use resident::Step;

const PREFIX: &str = "model.llm";
const GLOBAL_PAGE_TOKENS: usize = 16;

#[derive(Clone, Copy, PartialEq, Eq)]
enum KvPlacement {
    Device,
    GlobalHost,
    Host,
}

impl KvPlacement {
    fn in_host(self, local: bool) -> bool {
        matches!(self, Self::Host) || !local && matches!(self, Self::GlobalHost)
    }
}

struct Shape {
    hidden: usize,
    heads: usize,
    kv_heads: usize,
    dim: usize,
    relative: usize,
    extent: usize,
    conv: usize,
    block: usize,
    vocab: usize,
    unpadded_vocab: usize,
    eps: f32,
    qk_clip: f32,
    rel_clip: f32,
    log_floor: f32,
    log_alpha: f32,
    top_k: usize,
    experts: usize,
    intermediate: usize,
    route_scale: f32,
    gate_cap: f32,
    up_cap: f32,
    logit_cap: f32,
}

impl Shape {
    fn load(cfg: &ModelConfig, loops: &InklingLoop) -> Result<Self> {
        let get = |k: &str| {
            cfg.raw[k]
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .filter(|&v| v > 0)
                .with_context(|| format!("Inkling: expected positive integer {k}"))
        };
        let float = |k: &str| {
            cfg.raw[k]
                .as_f64()
                .map(|v| v as f32)
                .filter(|v| v.is_finite() && *v > 0.0)
                .with_context(|| format!("Inkling: expected positive number {k}"))
        };
        let MlpConfig::Moe {
            experts,
            top_k,
            intermediate,
            ..
        } = cfg.mlp
        else {
            anyhow::bail!("Inkling requires routed experts");
        };
        let (heads, kv_heads, dim) = (cfg.attn.heads, cfg.attn.kv_heads, cfg.attn.head_dim);
        ensure!(
            heads > 0 && kv_heads > 0 && heads % kv_heads == 0 && dim == 128,
            "Inkling requires grouped 128-dimensional heads"
        );
        for (key, expected) in [
            ("swa_num_attention_heads", heads),
            ("swa_num_key_value_heads", kv_heads),
            ("swa_head_dim", dim),
        ] {
            ensure!(
                cfg.raw[key].as_u64().is_none_or(|n| n == expected as u64),
                "Inkling: mismatched {key}"
            );
        }
        let block = get("n_layers_per_attn_res_block")?;
        ensure!(
            !loops.variable && (loops.passes == 1 || loops.core.start > 0
                && loops.core.start % block == 0
                && loops.core.end % block == 0
                && loops.core.len() >= block),
            "Inkling: unsupported loop/block layout"
        );
        let unpadded_vocab = get("unpadded_vocab_size")?;
        ensure!(
            unpadded_vocab <= cfg.vocab,
            "Inkling: unpadded vocabulary exceeds padded vocabulary"
        );
        let extent = get("rel_extent")?;
        ensure!(
            extent == loops.window,
            "Inkling: different global and local relative extents are unsupported"
        );
        ensure!(cfg.rms_eps.is_finite() && cfg.rms_eps > 0.0, "Inkling: invalid RMS epsilon");
        Ok(Self {
            hidden: cfg.hidden,
            heads,
            kv_heads,
            dim,
            relative: get("d_rel")?,
            extent,
            conv: get("sconv_kernel_size")?,
            block,
            vocab: cfg.vocab,
            unpadded_vocab,
            eps: cfg.rms_eps,
            qk_clip: float("qk_l2_clip_threshold")?,
            rel_clip: float("rel_l2_clip_threshold")?,
            log_floor: float("log_scaling_n_floor")?,
            log_alpha: float("log_scaling_alpha")?,
            top_k,
            experts,
            intermediate,
            route_scale: float("route_scale")?,
            gate_cap: float("mlp_gate_softcap")?,
            up_cap: float("mlp_up_softcap")?,
            logit_cap: float("final_logit_softcapping")?,
        })
    }

    fn q_width(&self) -> usize {
        self.heads * self.dim
    }
    fn kv_width(&self) -> usize {
        self.kv_heads * self.dim
    }
    fn rel_width(&self) -> usize {
        self.heads * self.relative
    }
}

struct Conv {
    // Taps are stored in lag order so each past row is contiguous.
    taps: Vec<Vec<f32>>,
    dynamic: Option<Dense>,
    scale: f32,
}

impl Conv {
    fn load(
        ckpt: &Checkpoint, prefix: &str, width: usize, channels: Range<usize>, s: &Shape,
        dynamic_heads: Option<&Range<usize>>,
    ) -> Result<Self> {
        let k = s.conv;
        let (taps, proj, scale) = if let Some(heads) = dynamic_heads {
            let weights = read_float(ckpt, &format!("{prefix}.static_w"), &[k, width])?;
            let proj = Dense::stack_cuts(ckpt, [(
                format!("{prefix}.weight_proj").as_str(),
                s.kv_heads * k,
                Cut::Rows(vec![tensor_channels(heads, k)]),
            )], s.hidden)?;
            (
                weights.chunks_exact(width).map(|row| row[channels.clone()].to_vec()).collect(),
                Some(proj),
                ((2 * k + 1) as f32).sqrt().recip(),
            )
        } else {
            let w = read_float(ckpt, &format!("{prefix}.weight"), &[width, 1, k])?;
            let w = &w[channels.start * k..channels.end * k];
            let taps = (0..k)
                .map(|lag| w.chunks_exact(k).map(|row| row[k - lag - 1]).collect())
                .collect();
            (taps, None, ((k + 1) as f32).sqrt().recip())
        };
        Ok(Self {
            taps,
            dynamic: proj,
            scale,
        })
    }

    #[cfg(test)]
    fn run(
        &self,
        state: &mut ConvState,
        x: &[f32],
        dyn_weights: Option<&[u16]>,
        pos: usize,
        dim: usize,
    ) -> Vec<f32> {
        let k = self.taps.len();
        let out = self.apply(x, dyn_weights, k.min(pos + 1), dim, |lag| {
            &state.rows[(pos - lag) % state.rows.len()]
        });
        if k > 1 {
            let slot = pos % state.rows.len();
            state.rows[slot].copy_from_slice(x);
        }
        out
    }

    #[cfg(test)]
    fn apply<'a>(
        &self, x: &[f32], dyn_weights: Option<&[u16]>, taps: usize, dim: usize,
        previous: impl Fn(usize) -> &'a [f32],
    ) -> Vec<f32> {
        let k = self.taps.len();
        let mut out = x.to_vec();
        for lag in 0..taps {
            let src = if lag == 0 { x } else { previous(lag) };
            let taps = &self.taps[lag];
            if let Some(d) = dyn_weights {
                for (head, ((out, src), taps)) in out
                    .chunks_exact_mut(dim)
                    .zip(src.chunks_exact(dim))
                    .zip(taps.chunks_exact(dim))
                    .enumerate()
                {
                    let extra = from_bf16(d[head * k + lag]);
                    for ((o, &v), &w) in out.iter_mut().zip(src).zip(taps) {
                        *o += v * (w + extra);
                    }
                }
            } else {
                for ((o, &v), &w) in out.iter_mut().zip(src).zip(taps) {
                    *o += v * w;
                }
            }
        }
        out.iter_mut().for_each(|v| *v = round(*v * self.scale));
        out
    }
}

#[cfg(test)]
struct ConvState {
    rows: Vec<Vec<f32>>,
}

#[cfg(test)]
impl ConvState {
    fn new(taps: usize, width: usize, slack: usize) -> Self {
        Self {
            rows: vec![vec![0.0; width]; if taps > 1 { taps - 1 + slack } else { 0 }],
        }
    }

    fn bf16_history(&self, pos: usize, taps: usize) -> Vec<u16> {
        (pos.saturating_sub(taps - 1)..pos)
            .flat_map(|p| self.rows[p % self.rows.len()].iter().copied().map(to_bf16))
            .collect()
    }

    #[allow(dead_code)]
    fn remember_bf16(&mut self, start: usize, width: usize, rows: &[u16]) {
        let slots = self.rows.len();
        let count = rows.len() / width;
        for r in count.saturating_sub(slots)..count {
            let slot = (start + r) % slots;
            for (dst, &value) in self.rows[slot].iter_mut().zip(&rows[r * width..(r + 1) * width]) {
                *dst = from_bf16(value);
            }
        }
    }

    #[allow(dead_code)]
    fn remember_f32(&mut self, start: usize, width: usize, rows: &[f32]) {
        let slots = self.rows.len();
        let count = rows.len() / width;
        for r in count.saturating_sub(slots)..count {
            self.rows[(start + r) % slots].copy_from_slice(&rows[r * width..(r + 1) * width]);
        }
    }
}

struct Controller {
    down: Dense,
    up: Dense,
}

impl Controller {
    fn load(ckpt: &Checkpoint, name: &str, hidden: usize, rank: usize) -> Result<Self> {
        let forget = format!("{name}.forget_weight");
        let gain = format!("{name}.gain_weight");
        ensure!(rank == 64, "Inkling requires rank-64 loop controllers");
        let up = Dense::stack(ckpt, &[(&forget, hidden), (&gain, hidden)], rank)?;
        Ok(Self {
            down: Dense::load(ckpt, &format!("{name}.down_weight"), rank, hidden * 2)?,
            up,
        })
    }

}

struct LoopInputs {
    queries: [Vec<f32>; 4],
    controllers: [Controller; 4],
}

struct RelativeAttention {
    query: Dense,
    key: Dense,
    value: Dense,
    output: Dense,
    bias: Dense,
    q_clip: Vec<f32>,
    rel_clip: Vec<f32>,
    k_conv: Conv,
    v_conv: Conv,
}

impl RelativeAttention {
    fn load(
        ckpt: &Checkpoint, prefix: &str, s: &Shape, local: bool,
        query_heads: Range<usize>, kv_heads: Range<usize>,
    ) -> Result<Self> {
        let q = tensor_channels(&query_heads, s.dim);
        let r = tensor_channels(&query_heads, s.relative);
        let kv = tensor_channels(&kv_heads, s.dim);
        let name = |suffix: &str| format!("{prefix}.attn.{suffix}");
        let rows = |range| Cut::Rows(vec![range]);
        let project = |suffix, height, cut| {
            Dense::stack_cuts(ckpt, [(name(suffix).as_str(), height, cut)], s.hidden)
        };
        let rel = read_float(ckpt, &name("rel_logits_proj.proj"), &[s.relative, s.extent])?;
        let mut rel_transposed = vec![0u16; rel.len()];
        for (i, row) in rel.chunks_exact(s.extent).enumerate() {
            for (j, &v) in row.iter().enumerate() {
                rel_transposed[j * s.relative + i] = to_bf16(v);
            }
        }
        let dynamic = (!local).then_some(&kv_heads);
        let clip = |suffix, dim, channels: Range<usize>| {
            let weights = read_float(ckpt, &name(suffix), &[s.heads, dim])?;
            Ok::<_, anyhow::Error>(weights[channels].to_vec())
        };
        Ok(Self {
            query: Dense::stack_cuts(
                ckpt,
                [
                    (name("wq_du.weight").as_str(), s.q_width(), rows(q.clone())),
                    (name("gate_attn.weight").as_str(), s.q_width(), rows(q.clone())),
                    (name("wr_du.weight").as_str(), s.rel_width(), rows(r.clone())),
                    (name("attn_sink_proj.weight").as_str(), s.heads, rows(query_heads)),
                ],
                s.hidden,
            )?,
            key: project("wk_dv.weight", s.kv_width(), rows(kv.clone()))?,
            value: project("wv_dv.weight", s.kv_width(), rows(kv.clone()))?,
            output: Dense::stack_cuts(ckpt, [(name("wo_ud.weight").as_str(), s.hidden, Cut::Cols(q.clone()))], s.q_width())?,
            bias: Dense::from_bf16(&rel_transposed, s.extent, s.relative)?,
            q_clip: clip("q_l2_clip.scale", s.dim, q)?,
            rel_clip: clip("rel_l2_clip.scale", s.relative, r)?,
            k_conv: Conv::load(ckpt, &name("k_sconv"), s.kv_width(), kv.clone(), s, dynamic)?,
            v_conv: Conv::load(ckpt, &name("v_sconv"), s.kv_width(), kv, s, dynamic)?,
        })
    }
}

struct Layer {
    local: bool,
    attention: RelativeAttention,
    norm_q: Vec<f32>,
    norm_k: Vec<f32>,
    norm_v: Vec<f32>,
    norm_mlp: Vec<f32>,
    res_query: Vec<f32>,
    res_mlp: Vec<f32>,
    loop_inputs: Option<LoopInputs>,
    attn_conv: Conv,
    mlp_conv: Conv,
    router: Dense,
    route_bias: Vec<f32>,
    experts: Experts,
}

impl Layer {
    fn load(
        ckpt: &Checkpoint,
        cfg: &ModelConfig,
        loops: &InklingLoop,
        s: &Shape,
        id: usize,
        messages: (&[f32], &[f32]),
        query_heads: Range<usize>,
        kv_heads: Range<usize>,
    ) -> Result<Self> {
        let prefix = format!("{PREFIX}.layers.{id}");
        let t = |name: &str| format!("{prefix}.{name}");
        let local = loops.is_local(id);
        let read = |name: &str, shape: &[usize]| read_float(ckpt, &t(name), shape);
        let dense = |name: &str, rows: usize, cols: usize| Dense::load(ckpt, &t(name), rows, cols);
        let attn_res = format!("{PREFIX}.attn_res");
        let res_query = if id == 0 {
            Vec::new()
        } else {
            let shape = if local { vec![s.hidden] } else { vec![3, s.hidden] };
            read_float(ckpt, &format!("{attn_res}.attn_queries.{}", id - 1), &shape)?
        };
        let loop_inputs = if loops.passes > 1 && loops.core.contains(&id) {
            let at = (id - loops.core.start) * 2 * s.hidden;
            let row = |data: &[f32], row: usize| data[at + row * s.hidden..at + (row + 1) * s.hidden].to_vec();
            let controller = |name| Controller::load(ckpt, &t(name), s.hidden, loops.gate_rank);
            let queries = [row(messages.0, 0), row(messages.1, 0), row(messages.1, 1), row(messages.0, 1)];
            Some(LoopInputs {
                queries,
                controllers: [
                    controller("controllers.attn")?,
                    controller("controllers.k")?,
                    controller("controllers.v")?,
                    controller("controllers.mlp")?,
                ],
            })
        } else {
            None
        };
        let norm_mlp = read("mlp_norm.weight", &[s.hidden])?;
        let attention = RelativeAttention::load(ckpt, &prefix, s, local, query_heads, kv_heads)?;
        let norm_q = read(if local { "attn_norm.weight" } else { "q_input_norm.weight" }, &[s.hidden])?;
        let norm_k = if local { Vec::new() } else { read("k_input_norm.weight", &[s.hidden])? };
        let norm_v = if local { Vec::new() } else { read("v_input_norm.weight", &[s.hidden])? };
        let attn_conv = Conv::load(ckpt, &t("attn_sconv"), s.hidden, 0..s.hidden, s, None)?;
        let mlp_conv = Conv::load(ckpt, &t("mlp_sconv"), s.hidden, 0..s.hidden, s, None)?;
        Ok(Self {
            local,
            attention,
            norm_q,
            norm_k,
            norm_v,
            norm_mlp,
            res_query,
            res_mlp: read_float(ckpt, &format!("{attn_res}.mlp_queries.{id}"), &[s.hidden])?,
            loop_inputs,
            attn_conv,
            mlp_conv,
            router: dense("mlp.gate.weight", s.experts, s.hidden)?,
            route_bias: read("mlp.gate.bias", &[s.experts])?,
            experts: Experts::load(ckpt, cfg, id)?,
        })
    }

}

struct VisitState {
    decode_graph: crate::graph::GraphCache<()>,
    stage_graph: crate::graph::GraphCache<(usize, usize, usize, usize, bool)>,
    kv: SequenceKv,
    history: [gpu::DevBuf; 4],
    verification: Option<[gpu::DevBuf; 4]>,
}

pub(super) struct SampleRow<'a> {
    pub params: &'a crate::sampler::SamplingParams,
    pub rng: &'a mut crate::sampler::Rng,
}

pub(super) enum VerifyCancellation<'a> {
    Callback(&'a dyn Fn() -> bool),
    Request(&'a crate::sched::GenRequest, &'a std::sync::atomic::AtomicBool),
}

impl VerifyCancellation<'_> {
    fn requested(&self) -> bool {
        match self {
            Self::Callback(check) => check(),
            Self::Request(job, stop) => stop.load(std::sync::atomic::Ordering::Relaxed) || job.abandoned(),
        }
    }
}

pub(super) enum Readout<'a> {
    None,
    Greedy,
    Verify { draft: &'a [u32], sample: Option<SampleRow<'a>>, cancel: VerifyCancellation<'a> },
    Sample(SampleRow<'a>),
}

impl<'a> Readout<'a> {
    pub fn next(params: &'a crate::sampler::SamplingParams, rng: &'a mut crate::sampler::Rng) -> Self {
        if params.greedy() { Self::Greedy } else { Self::Sample(SampleRow { params, rng }) }
    }

    fn kind(&self) -> crate::execution::Readout {
        match self {
            Self::None => crate::execution::Readout::None,
            Self::Greedy | Self::Sample(_) => crate::execution::Readout::Last,
            Self::Verify { .. } => crate::execution::Readout::Verify,
        }
    }
}

pub(super) enum Prediction {
    Token(u32),
    Verified(usize, u32),
    Cancelled,
}

pub struct Sequence {
    _kv_lease: Option<crate::kv::TokenLease>,
    draft: Option<DraftCache>,
    row: usize,
    position: usize,
    capacity: usize,
    visits: Vec<Vec<VisitState>>,
    history_copies: Vec<(gpu::DevBuf, i32)>,
}

struct Prefix {
    draft: Option<DraftCache>,
    _kv_lease: Option<crate::kv::TokenLease>,
    position: usize,
    visits: Vec<Vec<VisitState>>,
}

impl Sequence {
    pub fn len(&self) -> usize {
        self.position
    }
}

pub struct Options {
    pub graphs: bool,
    pub adaptive_verify: bool,
    pub draft: Option<std::path::PathBuf>,
    pub lookup_draft: Option<LookupDraft>,
    pub dspark_tokens: usize,
    pub suffix_assist: usize,
    pub dspark_head_vocab: usize,
    pub dspark_window: Option<usize>,
    pub device: i32,
    pub gpus: usize,
    pub tensor_ranks: usize,
    pub context: usize,
    pub max_seqs: usize,
    pub cache_rows: usize,
    pub kv_tokens: Option<usize>,
    pub expert_cache_mib: usize,
    pub reserve_bytes: usize,
    pub elastic_headroom: usize,
    pub gemm: crate::linear::GemmRoute,
    pub dflash_tokens: usize,
    pub experts: crate::expert_runtime::ExpertOptions,
    pub host_kv: bool,
    pub kv_dtype: KvDtype,
    pub kv_layout: crate::kv::KvLayout,
    pub max_image_tokens: usize,
    pub prefill_chunk: usize,
    pub prefill_step: usize,
    pub prefill_attention: super::PrefillAttention,
}

struct Device {
    id: i32,
    rank: usize,
    shape: RankShape,
    compute: Compute,
    scratch: AttentionScratch,
    capture_moe: bool,
    parallel: Option<ParallelAttention>,
}

#[derive(Clone)]
struct RankShape {
    query: Range<usize>,
    kv: Range<usize>,
    row: KvRow,
    widths: [usize; 4],
}

struct AttentionPeer {
    id: i32,
    rank: usize,
    shape: RankShape,
    compute: Compute,
    scratch: AttentionScratch,
    layers: BTreeMap<usize, (RelativeAttention, resident::AttentionWeights)>,
    input: gpu::DevBuf,
    partial: gpu::DevBuf,
    send_input: gpu::DeviceTransfer,
    receive_partial: gpu::DeviceTransfer,
}

impl Drop for AttentionPeer {
    fn drop(&mut self) {
        let _ = gpu::set_device(self.id);
    }
}

struct ParallelAttention {
    partial: gpu::DevBuf,
    incoming: gpu::DevBuf,
    rounded: gpu::DevBuf,
    peers: Vec<AttentionPeer>,
}

struct BoundRank<'a> {
    stage: usize,
    rank: usize,
    device: i32,
    shape: &'a RankShape,
    compute: &'a Compute,
}

impl Drop for Device {
    fn drop(&mut self) {
        let _ = gpu::set_device(self.id);
    }
}

pub struct Model {
    pub(super) spec_cost: Option<crate::speculation::SpecCost>,
    kv_budget: Option<crate::kv::TokenBudget>,
    executor: resident::Executor,
    draft: Option<Draft>,
    dflash: Option<super::dflash::Draft>,
    dflash_pending: bool,
    lookup_draft: Option<LookupDraft>,
    verify_limit: usize,
    neural_limit: usize,
    pub(super) suffix_assist: usize,
    prefill_wide_min: usize,
    ckpt: Checkpoint,
    cfg: Shape,
    loops: InklingLoop,
    walk: crate::layer_walk::BoundWalk,
    residual_walk: Vec<crate::layer_walk::ResidualVisit>,
    layers: Vec<Layer>,
    head: Dense,
    norm_embed: Vec<f32>,
    devices: Vec<Device>,
    expert_offsets: Vec<usize>,
    context: usize,
    global_kv_host: bool,
    kv_dtype: KvDtype,
    kv_layout: crate::kv::KvLayout,
    global_pools: Vec<Option<crate::kv::SharedVisitPool>>,
    kv_page_size: usize,
    elastic_experts: bool,
    elastic_headroom: usize,
    vision: Option<Vision>,
    prefill_chunk: usize,
    pub(super) prefill_step: usize,
    prefixes: PrefixCache<Prefix>,
}

impl Model {
    pub fn load(path: &Path, opts: Options) -> Result<Self> {
        Self::with_metadata(path, opts, &CheckpointMetadata::load(path)?)
    }

    pub fn with_metadata(path: &Path, opts: Options, metadata: &CheckpointMetadata) -> Result<Self> {
        let layout = metadata.model.walk.pipeline(opts.gpus, opts.tensor_ranks)?;
        Self::load_model(path, opts, metadata, &layout)
    }

    pub(crate) fn with_prepared(path: &Path, opts: Options, checkpoint: &crate::launch::PreparedCheckpoint) -> Result<Self> {
        checkpoint.pipeline.validate_shape(opts.gpus, opts.tensor_ranks)?;
        Self::load_model(path, opts, &checkpoint.metadata, &checkpoint.pipeline)
    }

    fn load_model(path: &Path, opts: Options, metadata: &CheckpointMetadata, layout: &crate::layer_walk::PipelineLayout) -> Result<Self> {
        let Options {
            graphs,
            adaptive_verify,
            draft: draft_path,
            lookup_draft,
            suffix_assist,
            dspark_tokens,
            dspark_head_vocab,
            dspark_window,
            device,
            gpus,
            tensor_ranks,
            context,
            max_seqs,
            cache_rows,
            kv_tokens,
            expert_cache_mib,
            reserve_bytes,
            elastic_headroom,
            gemm,
            dflash_tokens,
            experts,
            host_kv,
            kv_dtype,
            kv_layout,
            max_image_tokens,
            prefill_chunk,
            prefill_step,
            prefill_attention,
        } = opts;
        ensure!((1..=prefill_chunk).contains(&prefill_step), "prefill step must fit its execution buffers");
        super::validate_kv_dtype(kv_dtype)?;
        ensure!(max_seqs > 0, "model requires a sequence slot");
        let cfg = &metadata.model;
        let loops = cfg.inkling_loop.as_ref().context("expected an Inkling 2 loop checkpoint")?;
        let visits = &cfg.walk.visits;
        let world = gpus * tensor_ranks;
        let rank_devices = gpu::rank_devices(device, world, &[])?;
        let devices_by_rank: Vec<_> = (0..gpus).map(|stage| rank_devices[layout.ranks(stage).start]).collect();
        let distinct: std::collections::HashSet<_> = rank_devices.iter().collect();
        ensure!(distinct.len() == world, "pipeline and attention ranks require distinct devices");
        ensure!(
            (1..=2048).contains(&prefill_chunk),
            "Inkling prefill chunk must be in 1..=2048"
        );
        let root = &metadata.root;
        ensure!(dspark_tokens <= 7 && (dspark_tokens == 0 || dspark_tokens < prefill_chunk),
            "DSpark supports up to seven drafts and needs a prefill chunk larger than the draft count");
        ensure!(draft_path.is_none() || dspark_tokens == 0 && prefill_chunk >= 8,
            "Inkling DFlash needs a chunk of at least eight tokens and its own draft checkpoint");
        ensure!(lookup_draft.is_none_or(|draft| draft.limit() < prefill_chunk && draft_path.is_none() && dspark_tokens == 0),
            "lookup drafting needs a chunk larger than its draft count and exclusive use of verification");
        let dflash_config = draft_path.as_deref().map(crate::dflash::DFlashConfig::load).transpose()?;
        let neural_limit = match &dflash_config {
            Some(config) => dflash_tokens.min(config.block.saturating_sub(1)),
            None => lookup_draft.map_or(dspark_tokens, LookupDraft::limit),
        };
        let verify_limit = neural_limit.max(suffix_assist);
        let capture = if let Some(dflash) = &dflash_config {
            ensure!(dflash.block == 8, "this target requires DFlash blocks of eight tokens");
            let visits = crate::layer_walk::capture_visits(&dflash.target_layers, visits.len())?;
            resident::CapturePlacement::Drafter(visits)
        } else if dspark_tokens > 0 {
            let targets: [usize; 4] = serde_json::from_value(root["mtp_config"]["target_layer_ids"].clone())
                .context("DSpark target_layer_ids")?;
            resident::CapturePlacement::Host(crate::layer_walk::capture_visits(&targets, visits.len())?)
        } else {
            resident::CapturePlacement::None
        };
        let walk = cfg.walk.bind(layout, &cfg.layers, capture.visits());
        ensure!(
            context > 1 && context <= cfg.max_positions && context < i32::MAX as usize,
            "context must be within 2..={}",
            cfg.max_positions
        );
        let s = Shape::load(cfg, loops)?;
        ensure!(resident::Executor::supports(&s, cfg.layers.len()), "unsupported Inkling execution geometry");
        let placement = &layout.stage_by_layer;
        let mut rank_shapes = Vec::with_capacity(world);
        for rank in 0..world {
            let (_, local) = layout.rank_location(rank);
            let crate::config::TensorShards { query, kv, .. } = cfg.tensor_shards(local, tensor_ranks)?;
            let kv_width = kv.len() * s.dim;
            let row = KvRow::new(kv_dtype, kv.len(), s.dim)?;
            let residual_width = if local == 0 { s.hidden } else { 0 };
            rank_shapes.push(RankShape { query, kv, row, widths: [kv_width, kv_width, residual_width, residual_width] });
        }
        let kv_slack = prefill_attention_rows(prefill_chunk).saturating_sub(1).max(verify_limit);
        let mut kv_budgets = vec![0usize; world];
        for visit in &walk.visits {
            let local = loops.is_local(visit.layer);
            let slots = WindowReservation::new(context, local.then_some(loops.window), kv_slack).slots;
            let host_visit = host_kv && !local;
            for rank in layout.ranks(visit.stage) {
                let budget = &mut kv_budgets[rank];
                let (device, _) = kv_layout.visit_bytes(rank_shapes[rank].row, slots, context, host_visit)?;
                *budget = budget.checked_add(device).context("KV budget overflows")?;
            }
        }
        gpu::validate_vram(rank_devices.iter().copied().zip(kv_budgets.iter().copied()))?;

        let ckpt = Checkpoint::open(path)?;
        let embed = ckpt.info("model.llm.embed.weight")?;
        ensure!(
            embed.dtype == Dtype::Bf16 && embed.shape == [s.vocab, s.hidden],
            "Inkling: invalid embedding table"
        );
        let messages = if loops.passes > 1 {
            let shape = [loops.core.len() * 2, s.hidden];
            (read_float(&ckpt, "model.llm.middle_cycle_cross_pass_queries", &shape)?,
             read_float(&ckpt, "model.llm.middle_cycle_cross_pass_kv_queries", &shape)?)
        } else { (Vec::new(), Vec::new()) };
        let load_rank = |rank: usize| -> Result<Vec<(usize, Layer)>> {
            gpu::set_device(devices_by_rank[rank])?;
            let shape = &rank_shapes[layout.ranks(rank).start];
            placement.iter().enumerate().filter(|(_, assigned)| **assigned == rank)
                .map(|(id, _)| {
                    let layer = Layer::load(&ckpt, cfg, loops, &s, id, (&messages.0, &messages.1), shape.query.clone(), shape.kv.clone())?;
                    Ok((id, layer))
                })
                .collect()
        };
        let mut loaded = if gpus > 1 {
            std::thread::scope(|scope| -> Result<_> {
                let others: Vec<_> = (1..gpus).map(|rank| {
                    let load_rank = &load_rank;
                    scope.spawn(move || load_rank(rank))
                }).collect();
                let first = load_rank(0);
                let other_layers: Vec<_> = others.into_iter().map(|worker| {
                    worker.join().map_err(|_| anyhow::anyhow!("pipeline GPU loader stopped"))?
                }).collect();
                let mut layers = first?;
                for result in other_layers {
                    layers.extend(result?);
                }
                Ok(layers)
            })?
        } else {
            load_rank(0)?
        };
        loaded.sort_unstable_by_key(|(id, _)| *id);
        let layers: Vec<_> = loaded.into_iter().map(|(_, layer)| layer).collect();
        let expert_layout: Vec<_> = layout.layers_by_stage.iter().flatten().cloned().flatten().collect();
        let expert_offsets = (0..gpus).map(|stage| layout.weights(stage).start).collect();
        ensure!(s.hidden.is_multiple_of(16) && s.intermediate.is_multiple_of(16)
            && (1..=16).contains(&s.top_k) && s.top_k <= s.experts,
            "Inkling does not support this HybridMoe geometry");
        let threads = std::thread::available_parallelism().map_or(1, usize::from)
            .min(if gpus == 1 { 4 } else { 12 });
        let store = expert_rg16::cached_store(&ckpt, expert_rg16::STACKED_EXPERTS, &expert_layout, s.experts, s.hidden, s.intermediate, threads,
            |layer, expert, out| layers[layer].experts.to_rg16(&ckpt, expert, out))?;
        let last_device = walk.output_stage();
        gpu::set_device(devices_by_rank[last_device])?;
        let head = Dense::load(&ckpt, "model.llm.unembed.weight", s.vocab, s.hidden)?;
        let draft = (dspark_tokens > 0).then(|| {
            ensure!(s.hidden == 2304 && visits.len() == 48 && context < i32::MAX as usize - 8, "unsupported DSpark target");
            Draft::load(&ckpt, &root["mtp_config"], s.vocab, dspark_head_vocab, dspark_window)
        }).transpose()?;
        let vision = if max_image_tokens == 0 {
            None
        } else {
            Some(Vision::load(&ckpt, &root, s.hidden, max_image_tokens)?)
        };
        ensure!(experts.gpu1_gib.unwrap_or_default() == 0.0 || tensor_ranks > 1,
            "--expert-gpu1-gib: HybridMoE requires a second GPU in the attention rank group");
        let mut devices = Vec::with_capacity(gpus);
        let norm_embed = read_float(&ckpt, "model.llm.embed_norm.weight", &[s.hidden])?;
        let norm_final = read_float(&ckpt, "model.llm.norm.weight", &[s.hidden])?;
        let query_final = read_float(&ckpt, "model.llm.attn_res.output_query", &[s.hidden])?;
        let residual_walk = crate::layer_walk::residual_visits(visits, (loops.passes > 1).then_some(loops.core.start), s.block)?;
        let executor = resident::Executor::new(&devices_by_rank, layout, &layers, &s, prefill_chunk,
            capture, &walk, &residual_walk, &norm_embed, &norm_final, &query_final)?;
        let mut prefill_wide_min = 1;
        let make_scratch = |shape: &RankShape| -> Result<AttentionScratch> {
            let mut scratch = AttentionScratch::new(shape.query.len(), shape.kv.len(), s.extent, s.relative, prefill_chunk, s.conv)?;
            scratch.set_prefill_attention(prefill_attention);
            Ok(scratch)
        };
        let projection_rows = |shape: &RankShape| {
            let query = shape.query.len() * (2 * s.dim + s.relative + 1);
            let kv = shape.widths[0];
            (query + 2 * (kv + shape.kv.len() * s.conv)) * prefill_chunk + 2 * kv * (s.conv - 1)
        };
        for (stage, &id) in devices_by_rank.iter().enumerate() {
            let ranks = layout.ranks(stage);
            let rank = ranks.start;
            let shape = &rank_shapes[rank];
            gpu::set_device(id)?;
            let parallel = if tensor_ranks > 1 {
                let rows = prefill_chunk * s.hidden;
                let partial = gpu::DevBuf::new(rows * 4)?;
                let incoming = gpu::DevBuf::new(rows * 4)?;
                let rounded = gpu::DevBuf::new(rows * 2)?;
                let mut peers = Vec::with_capacity(tensor_ranks - 1);
                for peer in rank + 1..ranks.end {
                    let peer_id = rank_devices[peer];
                    let peer_shape = &rank_shapes[peer];
                    let send_input = gpu::DeviceTransfer::new(id, peer_id, rows * 6)?;
                    let receive_partial = gpu::DeviceTransfer::new(peer_id, id, rows * 4)?;
                    gpu::set_device(peer_id)?;
                    let peer_layers = layout.layers_by_stage[stage].iter().cloned().flatten().map(|layer| {
                        let prefix = format!("{PREFIX}.layers.{layer}");
                        let attention = RelativeAttention::load(&ckpt, &prefix, &s, loops.is_local(layer),
                            peer_shape.query.clone(), peer_shape.kv.clone())?;
                        let weights = resident::AttentionWeights::new(&attention)?;
                        Ok((layer, (attention, weights)))
                    }).collect::<Result<BTreeMap<_, _>>>()?;
                    let mut compute = Compute::new(s.hidden * 2, projection_rows(peer_shape), s.hidden, prefill_chunk, graphs)?;
                    compute.wide_controller = true;
                    peers.push(AttentionPeer {
                        id: peer_id, rank: peer, shape: peer_shape.clone(), compute, scratch: make_scratch(peer_shape)?,
                        layers: peer_layers, input: gpu::DevBuf::new(rows * 6)?, partial: gpu::DevBuf::new(rows * 4)?,
                        send_input, receive_partial,
                    });
                }
                gpu::set_device(id)?;
                Some(ParallelAttention { partial, incoming, rounded, peers })
            } else {
                None
            };
            let scratch = make_scratch(shape)?;
            let expert_range = layout.weights(stage);
            let expert_stride = expert_rg16::record_bytes(s.hidden, s.intermediate);
            let all_experts = expert_stride * s.experts * expert_range.len();
            let vision_reserve = if stage == last_device && vision.is_some() {
                max_image_tokens * 4 * 32768
            } else {
                0
            };
            let (free, _) = gpu::mem_info()?;
            let draft_reserve = if stage == last_device && let Some(draft) = &draft { DraftCache::bytes(context, kv_dtype, draft.window)? } else { 0 };
            let dflash_reserve = if stage == last_device && let Some((path, config)) = draft_path.as_ref().zip(dflash_config.as_ref()) {
                let extra_rows = crate::dflash::sequence_bytes(config, context, config.kv_heads)?
                    .checked_mul(max_seqs - 1).context("draft sequence pool size overflows")?;
                crate::drafter::vram_estimate(path, 1, None)?.checked_add(extra_rows).context("draft VRAM reserve overflows")?
            } else { 0 };
            let headroom = reserve_bytes;
            let reserve = headroom.saturating_add(vision_reserve).saturating_add(draft_reserve).saturating_add(dflash_reserve);
            let stage_budget = if expert_cache_mib == 0 {
                all_experts
            } else {
                expert_cache_mib
                    .checked_mul(1 << 20)
                    .context("expert cache budget overflows")?
                    .min(all_experts)
            };
            let expert_bytes = free.saturating_sub(kv_budgets[rank]).saturating_sub(reserve).min(stage_budget)
                / expert_stride * expert_stride;
            let missing = (stage_budget - expert_bytes).min(experts.gpu1_gib
                .map_or(usize::MAX, |gib| (gib * (1u64 << 30) as f64) as usize));
            let mut secondary = None;
            if missing >= expert_stride && let Some(group) = &parallel {
                for peer in &group.peers {
                    gpu::set_device(peer.id)?;
                    let free = gpu::mem_info()?.0;
                    let bytes = free.saturating_sub(kv_budgets[peer.rank]).saturating_sub(headroom).min(missing)
                        / expert_stride * expert_stride;
                    if bytes > secondary.map_or(0, |(_, reserved)| reserved) {
                        secondary = Some((peer.id, bytes));
                    }
                }
                gpu::set_device(id)?;
            }
            let mut compute = Compute::new(
                (s.hidden * 2).max(s.q_width()),
                s.vocab.saturating_mul(verify_limit + 1).max(projection_rows(shape)),
                s.hidden,
                prefill_chunk, graphs,
            )?;
            compute.wide_controller = true;
            let elastic_experts = world == 1 && expert_cache_mib == 0 && !host_kv && draft.is_none()
                && draft_path.is_none() && vision.is_none();
            let (threads, cores) = experts.stage_workers(stage, gpus)?;
            let all_resident = expert_bytes + secondary.map_or(0, |(_, reserved)| reserved) >= all_experts;
            let engine = MoeEngine::packed(&store, expert_range, id, expert_bytes, secondary, s.top_k,
                &experts, threads, &cores, prefill_chunk, all_resident, true, (s.gate_cap, s.up_cap))?;
            prefill_wide_min = prefill_wide_min.max(engine.wide_min_tokens());
            let capture_moe = !elastic_experts && engine.capture_rows() >= 1;
            compute.attach_expert_engine(engine);
            devices.push(Device {
                id, rank, shape: shape.clone(), compute, scratch, capture_moe, parallel,
            });
        }
        let dflash = draft_path.as_ref().zip(dflash_config).map(|(path, config)| {
            let device = &devices[last_device];
            gpu::set_device(device.id)?;
            super::dflash::Draft::load(path, &device.compute, device.id, ckpt.bytes("model.llm.embed.weight")?,
                &norm_embed, s.vocab, s.unpadded_vocab, config, context, max_seqs, prefill_chunk, graphs, gemm)
        }).transpose()?;
        let elastic_experts = world == 1 && expert_cache_mib == 0 && !host_kv && draft.is_none()
            && draft_path.is_none() && vision.is_none();
        let mut global_pools = Vec::with_capacity(world);
        let pool_enabled = kv_layout == crate::kv::KvLayout::Paged && !elastic_experts;
        if pool_enabled {
            let history_rows = s.conv - 1 + if verify_limit == 0 { 0 } else { s.conv + verify_limit };
            let pending = prefill_attention_rows(prefill_chunk).saturating_sub(1).max(verify_limit);
            for (stage, owner) in devices.iter().enumerate() {
                for rank_offset in 0..layout.ranks(stage).len() {
                    let rank = layout.ranks(stage).start + rank_offset;
                    let (device_id, shape) = if rank_offset == 0 {
                        (owner.id, &owner.shape)
                    } else {
                        let peer = &owner.parallel.as_ref().unwrap().peers[rank_offset - 1];
                        (peer.id, &peer.shape)
                    };
                    gpu::set_device(device_id)?;
                    let local_visits = walk.on_stage(stage).filter(|v| loops.is_local(v.layer)).count();
                    let global_visits = walk.on_stage(stage).filter(|v| !loops.is_local(v.layer)).count();
                    if global_visits == 0 {
                        global_pools.push(None);
                        continue;
                    }
                    let local_slots = WindowReservation::new(context, Some(loops.window), pending).slots;
                    let local_bytes = local_visits * (shape.row.pools(local_slots)?.paired_bytes()? + context.min(131072) * size_of::<i32>());
                    let history_bytes = (local_visits + global_visits) * (2 * shape.widths.iter().sum::<usize>() * history_rows);
                    let table_reserve = global_visits * context.min(262144) * size_of::<i32>();
                    let per_seq_fixed = local_bytes + history_bytes + table_reserve;
                    let free = gpu::mem_info()?.0;
                    let avail = free.saturating_sub(reserve_bytes).saturating_sub(max_seqs.min(4) * per_seq_fixed);
                    let row_bytes = shape.row.paired_bytes()?;
                    let max_slots = avail / row_bytes;
                    let wanted_seqs = (max_seqs.min(2) + cache_rows.min(2).max(1)).max(1);
                    let target_slots = global_visits.saturating_mul(context).saturating_mul(wanted_seqs);
                    let pool_slots = (max_slots.min(target_slots.max(global_visits * context)) / GLOBAL_PAGE_TOKENS) * GLOBAL_PAGE_TOKENS;
                    let pool = if pool_slots >= GLOBAL_PAGE_TOKENS * global_visits * 2 {
                        Some(crate::kv::SharedVisitPool::new(pool_slots, GLOBAL_PAGE_TOKENS, shape.kv.len(), s.dim, kv_dtype, false)?)
                    } else {
                        None
                    };
                    let _ = rank;
                    global_pools.push(pool);
                }
            }
        } else {
            global_pools.resize_with(world, || None);
        }
        let kv_page_size = if global_pools.iter().any(Option::is_some) { GLOBAL_PAGE_TOKENS } else { 1 };
        Ok(Self {
            executor,
            draft,
            dflash,
            dflash_pending: false,
            lookup_draft,
            verify_limit,
            neural_limit,
            suffix_assist,
            prefill_wide_min,
            ckpt,
            cfg: s,
            loops: loops.clone(),
            walk,
            residual_walk,
            layers,
            head,
            norm_embed,
            devices,
            expert_offsets,
            context,
            global_kv_host: host_kv,
            kv_dtype,
            kv_layout,
            global_pools,
            kv_page_size,
            spec_cost: adaptive_verify.then(Default::default),
            kv_budget: kv_tokens.map(crate::kv::TokenBudget::new),
            elastic_experts,
            elastic_headroom,
            vision,
            prefill_chunk,
            prefill_step,
            prefixes: PrefixCache::new(cache_rows),
        })
    }

    pub fn context(&self) -> usize {
        self.context
    }

    pub(super) fn hidden(&self) -> usize {
        self.cfg.hidden
    }

    pub fn cpu_expert_routes(&self) -> u64 {
        self.devices.iter().map(|d| d.compute.cpu_routes()).sum()
    }

    pub fn prefill_chunk(&self) -> usize {
        self.prefill_chunk
    }

    pub(super) fn prefill_wide_min(&self) -> usize {
        self.prefill_wide_min
    }

    pub(super) fn prefix_limits(&self, layout: &crate::execution::PrefillLayout, prompt: usize) -> (usize, usize) {
        if !self.prefixes.enabled() {
            return (0, 0);
        }
        let remaining = self.dflash.as_ref().map_or(1, |draft| draft.window().max(1));
        (layout.cache_boundary(remaining), prompt.saturating_sub(remaining))
    }

    pub(super) fn cache_enabled(&self) -> bool {
        self.prefixes.enabled()
    }

    pub(super) fn cached_prefixes(&self) -> usize {
        self.prefixes.len()
    }

    pub(super) fn cache_granularity(&self) -> usize {
        self.kv_page_size
    }

    pub(super) fn kv_page_stats(&self) -> (usize, usize) {
        let mut free = 0usize;
        let mut total = 0usize;
        for pool in self.global_pools.iter().flatten() {
            free += pool.free_pages();
            total += pool.total_pages();
        }
        (free, total)
    }

    fn visit_capacity(&self, capacity: usize, slack: usize, local: bool) -> WindowReservation {
        let pending = (prefill_attention_rows(self.prefill_chunk) - 1).max(slack);
        WindowReservation::new(capacity, local.then_some(self.loops.window), pending)
    }

    fn attention_ranks(&self) -> impl Iterator<Item = BoundRank<'_>> {
        self.devices.iter().enumerate().flat_map(|(stage, owner)| {
            let first = BoundRank { stage, rank: owner.rank, device: owner.id, shape: &owner.shape, compute: &owner.compute };
            let peers = owner.parallel.iter().flat_map(|attention| attention.peers.iter()).map(move |peer| {
                BoundRank { stage, rank: peer.rank, device: peer.id, shape: &peer.shape, compute: &peer.compute }
            });
            std::iter::once(first).chain(peers)
        })
    }

    fn allocate_visits_for(
        &self, capacity: usize, slack: usize, tier: KvPlacement, source: Option<(&[Vec<VisitState>], usize)>,
    ) -> Result<Option<Vec<Vec<VisitState>>>> {
        let mut all = Vec::with_capacity(self.global_pools.len());
        for rank in self.attention_ranks() {
            gpu::set_device(rank.device)?;
            let shared_pool = (tier == KvPlacement::Device)
                .then(|| self.global_pools.get(rank.rank).and_then(Option::as_ref))
                .flatten();
            let mut pages = [None, None];
            if self.kv_layout == crate::kv::KvLayout::Paged {
                let mut sizes = [0usize; 2];
                for visit in self.walk.on_stage(rank.stage) {
                    let local = self.loops.is_local(visit.layer);
                    if !local && shared_pool.is_some() {
                        continue;
                    }
                    let size = &mut sizes[usize::from(tier.in_host(local))];
                    *size = size.checked_add(self.visit_capacity(capacity, slack, local).slots).context("KV page capacity overflows")?;
                }
                for (index, size) in sizes.into_iter().enumerate().filter(|(_, size)| *size > 0) {
                    pages[index] = Some(crate::kv::VisitPages::new(size, rank.shape.kv.len(), self.cfg.dim, self.kv_dtype, index == 1)?);
                }
            }
            let mut rank_visits = Vec::new();
            for (slot_idx, visit) in self.walk.on_stage(rank.stage).enumerate() {
                let local = self.loops.is_local(visit.layer);
                let reservation = self.visit_capacity(capacity, slack, local);
                let kv = if !local && let Some(pool) = shared_pool {
                    let src_kv = source.map(|(v, pos)| (&v[rank.rank][slot_idx].kv, pos));
                    let Some(kv) = pool.allocate(reservation.slots, src_kv, &rank.compute.stream)? else {
                        return Ok(None);
                    };
                    kv
                } else {
                    match &mut pages[usize::from(tier.in_host(local))] {
                        Some(pool) => pool.reserve(reservation, capacity)?,
                        None => SequenceKv::new(reservation.slots, reservation.visible, rank.shape.kv.len(), self.cfg.dim, tier.in_host(local), self.kv_dtype)?,
                    }
                };
                rank_visits.push(VisitState {
                    decode_graph: crate::graph::GraphCache::new(1),
                    stage_graph: crate::graph::GraphCache::new(16),
                    kv,
                    history: resident::histories(rank.shape.widths, self.cfg.conv - 1)?,
                    verification: (slack > 0).then(|| resident::histories(rank.shape.widths, self.cfg.conv + slack)).transpose()?,
                });
            }
            all.push(rank_visits);
        }
        Ok(Some(all))
    }

    fn fits_sequence(&self, capacity: usize, slack: usize, tier: KvPlacement, reserve: usize) -> Result<bool> {
        let mut bytes = Vec::new();
        let mut host_bytes = 0usize;
        let s = &self.cfg;
        let history_rows = s.conv - 1 + if slack == 0 { 0 } else { s.conv + slack };
        for rank in self.attention_ranks() {
            let history_bytes = 2 * rank.shape.widths.iter().sum::<usize>() * history_rows;
            let shared_pool = (tier == KvPlacement::Device)
                .then(|| self.global_pools.get(rank.rank).and_then(Option::as_ref))
                .flatten();
            let mut budget = 0usize;
            for visit in self.walk.on_stage(rank.stage) {
                let local = self.loops.is_local(visit.layer);
                let slots = self.visit_capacity(capacity, slack, local).slots;
                let (device, host) = if !local && shared_pool.is_some() {
                    let table = capacity.checked_mul(size_of::<i32>()).context("KV slot table size overflows")?;
                    (table, table)
                } else {
                    self.kv_layout.visit_bytes(rank.shape.row, slots, capacity, tier.in_host(local))?
                };
                budget = budget.checked_add(history_bytes).and_then(|n| n.checked_add(device)).context("KV device budget overflows")?;
                host_bytes = host_bytes.checked_add(host).context("KV host budget overflows")?;
            }
            bytes.push((rank.device, budget));
        }
        if host_bytes > 0 && gpu::host_available_bytes().is_some_and(|available| available < host_bytes.saturating_add(reserve)) {
            return Ok(false);
        }
        if let Some(draft) = &self.draft {
            bytes[self.devices[self.walk.output_stage()].rank].1 += DraftCache::bytes(capacity, self.kv_dtype, draft.window)?;
        }
        for (device, bytes) in bytes {
            gpu::set_device(device)?;
            if gpu::mem_info()?.0 < bytes.saturating_add(reserve) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn copy_state(&self, source: &[Vec<VisitState>], dest: &mut [Vec<VisitState>], position: usize) -> Result<()> {
        let result = (|| {
            for rank in self.attention_ranks() {
                gpu::set_device(rank.device)?;
                let stream = &rank.compute.stream;
                for (from, to) in source[rank.rank].iter().zip(&mut dest[rank.rank]) {
                    if !to.kv.shares_storage(&from.kv) {
                        to.kv.copy_prefix(&from.kv, position, stream)?;
                    }
                    for (src, dst) in from.history.iter().zip(&to.history) {
                        super::cuda::copy_device::<u8>(stream, dst.ptr(), src.ptr(), src.bytes())?;
                    }
                }
            }
            for rank in self.attention_ranks() {
                gpu::set_device(rank.device)?;
                rank.compute.stream.sync()?;
            }
            Ok(())
        })();
        if result.is_err() {
            self.drain_resident();
        }
        result
    }

    fn allocate_draft_cache(&self, capacity: usize) -> Result<Option<DraftCache>> {
        self.draft.as_ref().map(|draft| {
            gpu::set_device(self.devices[self.walk.output_stage()].id)?;
            DraftCache::new(capacity, self.kv_dtype, draft.window)
        }).transpose()
    }

    fn copy_draft_prefix(&self, source: &Option<DraftCache>, destination: &mut Option<DraftCache>, position: usize) -> Result<()> {
        if let (Some(src), Some(dst)) = (source, destination) {
            let device = &self.devices[self.walk.output_stage()];
            gpu::set_device(device.id)?;
            let stream = &device.compute.stream;
            let copied = dst.copy_prefix(src, position, stream);
            let completed = stream.sync();
            copied?;
            completed?;
        }
        Ok(())
    }

    pub(super) fn remember_prefix(&mut self, seq: &Sequence, tokens: &[i64], kind: SnapKind, uncached: bool) -> Result<()> {
        ensure!(seq.position == tokens.len(), "prefix does not match committed sequence position");
        let budget = self.kv_budget.as_ref();
        let fits = |victim: Option<&Prefix>| {
            let released = victim.map_or(0, |prefix| prefix.position);
            budget.is_none_or(|budget| budget.fits(seq.position.saturating_sub(released)))
        };
        let Some((insertion, evicted)) = self.prefixes.prepare_insert_if(tokens, kind, uncached, fits) else {
            return Ok(());
        };
        drop(evicted);
        let mut visits = None;
        if self.fits_sequence(seq.position, 0, KvPlacement::Device, 256 << 20)? {
            visits = self.allocate_visits_for(seq.position, 0, KvPlacement::Device, Some((&seq.visits, seq.position)))?;
        }
        if visits.is_none() && self.global_kv_host && self.fits_sequence(seq.position, 0, KvPlacement::Host, 128 << 20)? {
            visits = self.allocate_visits_for(seq.position, 0, KvPlacement::Host, Some((&seq.visits, seq.position)))?;
        }
        if let Some(mut visits) = visits {
            self.copy_state(&seq.visits, &mut visits, seq.position)?;
            let mut draft = self.allocate_draft_cache(seq.position)?;
            self.copy_draft_prefix(&seq.draft, &mut draft, seq.position)?;
            self.prefixes.insert(insertion, tokens.to_vec(), Prefix { position: seq.position, visits, draft, _kv_lease: self.kv_budget.as_ref().map(|b| b.reserve(seq.position)).transpose()? }, kind);
        }
        Ok(())
    }

    pub(super) fn sequence(&mut self, capacity: usize, tokens: &[i64], row: usize, may_wait: bool) -> Result<Option<Sequence>> {
        ensure!(
            capacity > 0 && capacity <= self.context,
            "sequence needs {capacity} tokens, context limit is {}",
            self.context
        );
        let slack = self.draft_limit();
        if self.elastic_experts {
            let budget = |length: usize| self.walk.visits.iter().try_fold(0usize, |total, visit| {
                let reservation = self.visit_capacity(length, slack, self.loops.is_local(visit.layer));
                let (device, _) = self.kv_layout.visit_bytes(self.devices[0].shape.row, reservation.slots, length, false)?;
                total.checked_add(device).context("elastic KV budget overflows")
            });
            let requested = budget(capacity)?;
            let maximum = budget(self.context)?;
            gpu::set_device(self.devices[0].id)?;
            self.devices[0].compute.use_idle_kv_budget(requested, maximum, self.elastic_headroom)?;
        }
        let hit = self.prefixes.lookup_boundary(tokens);
        let reserve = if may_wait { 128 << 20 } else { 0 };
        let try_tier = |model: &mut Self, tier: KvPlacement, allow_evict_hit: bool| -> Result<Option<Vec<Vec<VisitState>>>> {
            let mut visits = None;
            let ok = crate::kv::reclaim(
                model,
                |model| {
                    if model.kv_budget.as_ref().is_some_and(|b| !b.fits(capacity)) {
                        return Ok(false);
                    }
                    let check_vram = may_wait || model.prefixes.len() > 0 || matches!(tier, KvPlacement::GlobalHost | KvPlacement::Host);
                    if check_vram && !model.fits_sequence(capacity, slack, tier, reserve)? {
                        return Ok(false);
                    }
                    let src = hit.and_then(|h| model.prefixes.get(h).map(|p| (p.visits.as_slice(), p.position)));
                    visits = model.allocate_visits_for(capacity, slack, tier, src)?;
                    Ok(visits.is_some())
                },
                |model| {
                    model.prefixes.evict(hit).is_some()
                        || (allow_evict_hit && model.prefixes.evict(None).is_some())
                },
            )?;
            Ok(ok.then(|| visits.unwrap()))
        };
        let mut visits = try_tier(self, KvPlacement::Device, !self.global_kv_host)?;
        if visits.is_none() && self.global_kv_host {
            visits = try_tier(self, KvPlacement::GlobalHost, true)?;
        }
        let Some(visits) = visits else {
            if may_wait {
                return Ok(None);
            }
            anyhow::bail!("sequence KV state exceeds available GPU or host memory");
        };
        self.prefixes.advance();
        let mut history_copies = Vec::new();
        if slack > 0 {
            for rank in self.attention_ranks() {
                gpu::set_device(rank.device)?;
                let mut copies = Vec::new();
                for state in &visits[rank.rank] {
                    let pending = state.verification.as_ref().unwrap();
                    copies.extend(rank.shape.widths.iter().enumerate().filter(|&(_, &width)| width > 0).map(|(i, &width)| blaze_sys::blz_row_copy {
                        dst: state.history[i].ptr(),
                        src: pending[i].ptr(),
                        width: width as i64,
                    }));
                }
                history_copies.push((gpu::DevBuf::from_slice(&copies)?, copies.len() as i32));
            }
        }
        let draft = self.allocate_draft_cache(capacity)?;
        let mut sequence = Sequence {
            _kv_lease: self.kv_budget.as_ref().map(|b| b.reserve(capacity)).transpose()?,
            draft,
            row,
            position: 0,
            capacity,
            visits,
            history_copies,
        };
        if let Some(hit) = hit && let Some(prefix) = self.prefixes.get(hit) {
            self.copy_state(&prefix.visits, &mut sequence.visits, prefix.position)?;
            self.copy_draft_prefix(&prefix.draft, &mut sequence.draft, prefix.position)?;
            sequence.position = prefix.position;
            self.prefixes.touch(hit, true);
        }
        Ok(Some(sequence))
    }

    fn embedding(&self, token: u32) -> Result<Vec<f32>> {
        let s = &self.cfg;
        let token = token as usize;
        ensure!(
            token < s.unpadded_vocab,
            "Inkling: token {token} outside vocabulary {}",
            s.unpadded_vocab
        );
        let row = self
            .ckpt
            .bytes("model.llm.embed.weight")?
            .chunks_exact(s.hidden * 2)
            .nth(token)
            .unwrap();
        let x: Vec<_> = row
            .chunks_exact(2)
            .map(|p| from_bf16(u16::from_le_bytes([p[0], p[1]])))
            .collect();
        Ok(normalized(&x, Some(&self.norm_embed), s.eps).into_iter().map(round).collect())
    }

    pub(super) fn draft_limit(&self) -> usize {
        self.verify_limit
    }

    pub(super) fn draft_name(&self) -> &'static str {
        if let Some(lookup) = self.lookup_draft { lookup.name() } else if self.dflash.is_some() { "DFlash2" } else { "DSpark" }
    }

    pub(super) fn lookup_draft(&self) -> Option<LookupDraft> {
        self.lookup_draft
    }

    pub(super) fn draft_tokens(&mut self, seq: &Sequence, anchor: u32, limit: usize) -> Result<Vec<u32>> {
        let limit = limit.min(self.neural_limit);
        if let Some(draft) = &mut self.dflash {
            let device = &self.devices[self.walk.output_stage()];
            gpu::set_device(device.id)?;
            let result = draft.propose(&device.compute, &self.head, seq.row, seq.position, anchor, limit);
            self.dflash_pending = false;
            return result;
        }
        let x = self.embedding(anchor)?;
        let device = &mut self.devices[self.walk.output_stage()];
        gpu::set_device(device.id)?;
        self.draft.as_ref().unwrap().propose(&mut device.compute, seq.draft.as_ref().unwrap(), &self.ckpt,
            &self.head, anchor, x, seq.position, self.cfg.unpadded_vocab, limit)
    }

    pub(super) fn verify<'a>(
        &mut self,
        seq: &mut Sequence,
        anchor: u32,
        draft: &'a [u32],
        sample: Option<SampleRow<'a>>,
        cancel: &'a dyn Fn() -> bool,
    ) -> Result<Option<(usize, u32)>> {
        if !draft.is_empty() {
            let input: Vec<_> = crate::speculation::verify_tokens(anchor, draft).map(Input::Token).collect();
            let cancel = VerifyCancellation::Callback(cancel);
            return match self.forward_gpu(seq, &input, Readout::Verify { draft, sample, cancel }, 0)? {
                Some(Prediction::Verified(kept, next)) => Ok(Some((kept, next))),
                Some(Prediction::Cancelled) => Ok(None),
                _ => anyhow::bail!("missing Inkling target verdict"),
            };
        }
        let readout = sample.map_or(Readout::Greedy, Readout::Sample);
        match self.forward(seq, anchor, readout)? {
            Some(Prediction::Token(id)) => Ok(Some((0, id))),
            _ => anyhow::bail!("missing Inkling target prediction"),
        }
    }

    pub fn encode_image(&self, bytes: &[u8]) -> Result<Vec<Vec<u16>>> {
        let rows = self.encode_decoded_image(&super::vision::decode_image(bytes)?)?;
        Ok(rows.chunks_exact(self.hidden()).map(<[u16]>::to_vec).collect())
    }

    pub(super) fn encode_decoded_image(&self, image: &crate::vision::RgbImage) -> Result<Vec<u16>> {
        let vision = self.vision.as_ref().context("Inkling vision is disabled")?;
        let device = &self.devices[self.walk.output_stage()];
        gpu::set_device(device.id)?;
        vision.encode(&device.compute, image)
    }

    pub(super) fn forward(&mut self, seq: &mut Sequence, token: u32, readout: Readout) -> Result<Option<Prediction>> {
        self.forward_gpu(seq, &[Input::Token(token)], readout, 0)
    }

    pub(super) fn prefill(
        &mut self, seq: &mut Sequence, input: &[Input], prompt_len: usize, readout: Readout,
    ) -> Result<Option<Prediction>> {
        let skip_features = self.prefill_skip_features(prompt_len, seq.position, input.len());
        self.forward_gpu(seq, input, readout, skip_features)
    }

    pub(super) fn prefill_skip_features(&self, prompt_len: usize, position: usize, rows: usize) -> usize {
        self.dflash.as_ref().map_or(0, |draft| {
            prompt_len.saturating_sub(draft.window()).saturating_sub(position).min(rows)
        })
    }
}

fn round(v: f32) -> f32 {
    from_bf16(to_bf16(v))
}

fn inv_rms(x: &[f32], eps: f32) -> f32 {
    (dot(x, x) / x.len() as f32 + eps).sqrt().recip()
}

pub(super) fn normalized(x: &[f32], scale: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let rms = inv_rms(x, eps);
    match scale {
        Some(s) => x.iter().zip(s).map(|(&x, &s)| x * rms * s).collect(),
        None => x.iter().map(|&x| x * rms).collect(),
    }
}

#[cfg(test)]
fn clip_scale(x: &[f32], max: f32) -> f32 {
    (max / (dot(x, x).sqrt() + 1e-6)).min(1.0)
}

pub(super) fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
        // The target features were detected above.
        return unsafe { dot_avx(a, b) };
    }
    a.iter().zip(b).map(|(&a, &b)| a * b).sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mut acc = [_mm256_setzero_ps(); 4];
    let n = a.len() / 32 * 32;
    for (a, b) in a[..n].chunks_exact(32).zip(b[..n].chunks_exact(32)) {
        for (i, acc) in acc.iter_mut().enumerate() {
            let (a, b) = unsafe { (_mm256_loadu_ps(a.as_ptr().add(i * 8)), _mm256_loadu_ps(b.as_ptr().add(i * 8))) };
            *acc = _mm256_fmadd_ps(a, b, *acc);
        }
    }
    let mut lanes = [0.0; 8];
    let sum = _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), sum) };
    lanes.into_iter().sum::<f32>() + a[n..].iter().zip(&b[n..]).map(|(&a, &b)| a * b).sum::<f32>()
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires CUDA"]
    fn relative_attention_shards_preserve_projection_and_convolution_layout() -> Result<()> {
        gpu::set_device(0)?;
        let dir = std::env::temp_dir().join(format!("blaze-relative-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&dir)?;
        let test = (|| -> Result<()> {
            let shape = Shape {
                hidden: 4, heads: 4, kv_heads: 2, dim: 2, relative: 3, extent: 4, conv: 2,
                block: 1, vocab: 16, unpadded_vocab: 16, eps: 1e-5, qk_clip: 1.0, rel_clip: 1.0,
                log_floor: 1.0, log_alpha: 1.0, top_k: 1, experts: 1, intermediate: 4,
                route_scale: 1.0, gate_cap: 1.0, up_cap: 1.0, logit_cap: 1.0,
            };
            let mut header = serde_json::Map::new();
            let mut raw = Vec::new();
            for (i, (name, dims)) in [
                ("wq_du.weight", &[8, 4][..]), ("gate_attn.weight", &[8, 4]), ("wr_du.weight", &[12, 4]),
                ("attn_sink_proj.weight", &[4, 4]), ("wk_dv.weight", &[4, 4]), ("wv_dv.weight", &[4, 4]),
                ("wo_ud.weight", &[4, 8]), ("rel_logits_proj.proj", &[3, 4]), ("q_l2_clip.scale", &[4, 2]),
                ("rel_l2_clip.scale", &[4, 3]), ("k_sconv.static_w", &[2, 4]), ("v_sconv.static_w", &[2, 4]),
                ("k_sconv.weight_proj", &[4, 4]), ("v_sconv.weight_proj", &[4, 4]),
            ].into_iter().enumerate() {
                let start = raw.len();
                raw.extend((0..dims.iter().product::<usize>()).flat_map(|j| to_bf16((i * 64 + j) as f32).to_le_bytes()));
                header.insert(format!("layer.attn.{name}"), serde_json::json!({
                    "dtype": "BF16", "shape": dims, "data_offsets": [start, raw.len()]
                }));
            }
            let header = serde_json::to_vec(&header)?;
            let mut file = (header.len() as u64).to_le_bytes().to_vec();
            file.extend(header);
            file.extend(raw);
            std::fs::write(dir.join("model.safetensors"), file)?;
            let ckpt = Checkpoint::open(&dir)?;
            let full = RelativeAttention::load(&ckpt, "layer", &shape, false, 0..4, 0..2)?;
            let (q, kv) = crate::layer_walk::attention_shards(4, 2, 1, 2)?;
            let shard = RelativeAttention::load(&ckpt, "layer", &shape, false, q, kv)?;
            let full_q = full.query.weight.download::<u16>(32 * 4)?;
            let selected = [4..8, 12..16, 22..28, 30..32].into_iter()
                .flat_map(|rows| rows.flat_map(|row| full_q[row * 4..row * 4 + 4].iter().copied()))
                .collect::<Vec<_>>();
            assert_eq!(shard.query.weight.download::<u16>(16 * 4)?, selected);
            assert_eq!(shard.key.weight.download::<u16>(8)?, full.key.weight.download::<u16>(16)?[8..]);
            let full_output = full.output.weight.download::<u16>(4 * 8)?;
            let selected = full_output.chunks_exact(8).flat_map(|row| row[4..].iter().copied()).collect::<Vec<_>>();
            assert_eq!(shard.output.weight.download::<u16>(4 * 4)?, selected);
            assert_eq!(shard.q_clip, full.q_clip[4..]);
            assert_eq!(shard.rel_clip, full.rel_clip[6..]);
            for (rank, row) in shard.k_conv.taps.iter().zip(&full.k_conv.taps) {
                assert_eq!(*rank, row[2..]);
            }
            let full_k = full.k_conv.dynamic.as_ref().unwrap().weight.download::<u16>(16)?;
            assert_eq!(shard.k_conv.dynamic.as_ref().unwrap().weight.download::<u16>(8)?, full_k[8..]);
            Ok(())
        })();
        std::fs::remove_dir_all(&dir)?;
        test
    }
    use crate::gpu::{DevBuf, Stream, check};

    #[test]
    #[ignore = "requires CUDA"]
    fn prefill_residual_convolution_matches_token_order() {
        gpu::set_device(0).unwrap();
        let (width, taps, tokens) = (256, 4, 19);
        let weights = (0..taps).map(|lag| {
            (0..width).map(|c| ((c * 29 + lag * 19) % 197) as f32 / 311.0 - 0.42).collect()
        }).collect();
        let conv = Conv { taps: weights, dynamic: None, scale: ((taps + 1) as f32).sqrt().recip() };
        let device_weights = DevBuf::from_slice(&conv.taps.iter().flatten().copied().collect::<Vec<_>>()).unwrap();
        let raw: Vec<_> = (0..tokens * width).map(|i| to_bf16((i * 13 % 227) as f32 / 57.0 - 2.0)).collect();
        let previous: Vec<_> = (0..tokens * width).map(|i| to_bf16((i * 51 % 389) as f32 / 62.0 - 3.0)).collect();
        let stream = Stream::new().unwrap();
        let mut serial = ConvState::new(taps, width, 0);
        let mut mlp = ConvState::new(taps, width, 0);
        for (start, count, add) in [(0, 2, false), (2, 9, true), (11, 8, true)] {
            let history = (taps - 1).min(start);
            let input = DevBuf::from_slice(&raw[(start - history) * width..(start + count) * width]).unwrap();
            let skip = DevBuf::from_slice(&previous[start * width..(start + count) * width]).unwrap();
            let output = DevBuf::new(count * width * 4).unwrap();
            check(unsafe {
                blaze_sys::blz_inkling_residual_conv(input.ptr(), if add { skip.ptr() } else { std::ptr::null() },
                    device_weights.ptr(), output.ptr(), width as i32, taps as i32, history as i32,
                    count as i32, conv.scale, stream.0)
            }, "prefill residual parity").unwrap();
            stream.sync().unwrap();
            let expected: Vec<_> = (start..start + count).flat_map(|position| {
                let x: Vec<_> = raw[position * width..][..width].iter().copied().map(from_bf16).collect();
                let mut out = conv.run(&mut serial, &x, None, position, 128);
                if add {
                    out.iter_mut().zip(&previous[position * width..][..width])
                        .for_each(|(dst, value)| *dst += from_bf16(*value));
                }
                out
            }).collect();
            assert_eq!(output.download::<f32>(count * width).unwrap(), expected);
            let routed: Vec<_> = raw[start * width..(start + count) * width].iter().copied()
                .map(|v| from_bf16(v) + 0.000_33).collect();
            let residual: Vec<_> = previous[start * width..(start + count) * width].iter().copied()
                .map(|v| from_bf16(v) - 0.029).collect();
            let history_rows = mlp.bf16_history(start, taps);
            let rounded = routed.iter().copied().map(to_bf16).collect::<Vec<_>>();
            let input = DevBuf::from_slice(&rounded).unwrap();
            let skip = DevBuf::from_slice(&residual).unwrap();
            let history = DevBuf::from_slice(&history_rows).unwrap();
            let output = DevBuf::new(count * width * 2).unwrap();
            let tail = DevBuf::new(count * width * 2).unwrap();
            check(unsafe {
                blaze_sys::blz_inkling_mlp_residual_conv(input.ptr(), skip.ptr(), history.ptr(), device_weights.ptr(),
                    output.ptr(), tail.ptr(), width as i32, taps as i32, (history_rows.len() / width) as i32,
                    count as i32, count as i32, conv.scale, stream.0)
            }, "prefill MLP residual parity").unwrap();
            stream.sync().unwrap();
            let expected: Vec<_> = rounded.chunks_exact(width).zip(residual.chunks_exact(width))
                .enumerate().flat_map(|(i, (row, skip))| {
                    let input = row.iter().copied().map(from_bf16).collect::<Vec<_>>();
                    conv.run(&mut mlp, &input, None, start + i, 128).into_iter().zip(skip)
                        .map(|(x, y)| to_bf16(x + y)).collect::<Vec<_>>()
                }).collect();
            assert_eq!(tail.download::<u16>(count * width).unwrap(), rounded);
            assert_eq!(output.download::<u16>(count * width).unwrap(), expected);
        }
    }

    #[test]
    #[ignore = "requires CUDA and AVX2/FMA"]
    fn prefill_kv_convolution_matches_cpu_with_history_and_dynamic_taps() {
        if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")) {
            return;
        }
        gpu::set_device(0).unwrap();
        let stream = Stream::new().unwrap();
        let (heads, dim, taps, count) = (2, 128, 4, 16);
        let width = heads * dim;
        let scale = ((2 * taps + 1) as f32).sqrt().recip();
        let clip = 5.0;
        let eps = 1e-6;
        let signal = |i: usize| ((i * 103 % 199) as f32 - 99.0) / 79.0;
        let static_taps: Vec<_> = (0..taps * width).map(|i| signal(i + 17) / 2.0).collect();
        let weights = DevBuf::from_slice(&static_taps.repeat(2)).unwrap();
        let conv = Conv {
            taps: static_taps.chunks_exact(width).map(<[f32]>::to_vec).collect(),
            dynamic: None,
            scale,
        };
        let raw: Vec<_> = (0..(count + taps - 1) * width).map(|i| to_bf16(signal(i))).collect();
        let dynamic: Vec<_> = (0..(count + taps - 1) * heads * taps)
            .map(|i| to_bf16(signal(i + 13) / 5.0)).collect();
        let k = DevBuf::new(count * width * 2).unwrap();
        let v = DevBuf::new(count * width * 2).unwrap();
        for (history, use_dynamic) in [(0, false), (1, true), (3, true), (3, false)] {
            let raw_gpu = DevBuf::from_slice(&raw).unwrap();
            let dynamic_gpu = DevBuf::from_slice(&dynamic[history * heads * taps..]).unwrap();
            let dyn_ptr = if use_dynamic { dynamic_gpu.ptr() } else { std::ptr::null() };
            check(unsafe {
                blaze_sys::blz_inkling_prefill_conv(raw_gpu.ptr(), raw_gpu.ptr(), dyn_ptr, dyn_ptr, weights.ptr(),
                    k.ptr(), v.ptr(), heads as i32, taps as i32, history as i32, count as i32, scale, clip, eps, stream.0)
            }, "prefill convolution parity").unwrap();
            stream.sync().unwrap();
            let mut state = ConvState::new(taps, width, 0);
            let mut keys = Vec::new();
            let mut values = Vec::new();
            for (pos, row) in raw.chunks_exact(width).take(history + count).enumerate() {
                let x: Vec<_> = row.iter().copied().map(from_bf16).collect();
                let d = use_dynamic.then(|| &dynamic[pos * heads * taps..(pos + 1) * heads * taps]);
                let y = conv.run(&mut state, &x, d, pos, dim);
                if pos >= history {
                    for head in y.chunks_exact(dim) {
                        let ks = clip_scale(head, clip);
                        let vs = inv_rms(head, eps);
                        keys.extend(head.iter().map(|x| to_bf16(x * ks)));
                        values.extend(head.iter().map(|x| to_bf16(x * vs)));
                    }
                }
            }
            assert_eq!(k.download::<u16>(count * width).unwrap(), keys);
            assert_eq!(v.download::<u16>(count * width).unwrap(), values);
        }
    }
}
