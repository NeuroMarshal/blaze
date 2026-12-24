//! Checkpoint MTP drafter (vLLM qwen3_5_mtp / SGLang Qwen3_5ForCausalLMMTP).
//! A BF16 KV ring bounds draft context; target verification decides which tokens are accepted.

use crate::eagle::{DraftTree, MAX_CHAIN};
use crate::graph::WarmGraphCache;
use crate::gpu::{DevBuf, HostMapped, Stream, check};
use crate::kv::{self, KvDtype, KvRow};
use crate::linear::{Cut, Linear};
use crate::model::{HcBlock, Model, load_hc};
use crate::quant::QuantConfig;
use crate::speculation::{DraftPlan, DraftReadback};
use crate::weights::{Checkpoint, Dtype};
use anyhow::{Context, Result, anyhow, bail, ensure};
use blaze_sys as sys;
use std::ffi::c_int;
use std::path::Path;
use std::ptr::null_mut;

/// Rows of one draft forward.
const ROWS: usize = 512;
const MAX_GRAPHS: usize = 192;
const DSA_DIM: usize = 128;
const DSA_TILE: usize = 16;

#[derive(Clone, Debug)]
pub struct MtpConfig {
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub inter: usize,
    pub eps: f32,
    pub rotary_dim: usize,
    /// attention window of the KV ring, positions
    pub window: usize,
    pub vocab: usize,
}

/// Per-forward metadata offsets in the staging / device metadata buffer (as eagle.rs).
struct Fwd {
    /// (item, rows) spans in order
    spans: Vec<(usize, usize)>,
    pos: usize,
    ring_pos: usize,
    loc: usize,
    tok: usize,
    row_owner: usize,
    req: usize,
    kvl: usize,
}

/// The layer between the target's hidden state and the head.
enum Body {
    Dense(Box<Dense>),
    Hyper(Box<Hyper>),
    Mistral(Box<Mistral>),
}

/// Qwen3.5: x = fc(concat(norm_e(embed), norm_h(hidden))), pre-norm attention and MLP, the final norm.
struct Dense {
    pre_emb: DevBuf,
    pre_hid: DevBuf,
    input_ln: DevBuf,
    post_ln: DevBuf,
    norm: DevBuf,
    fc: Linear,
    gu: Linear,
    down: Linear,
    /// this rank's MLP rows
    inter: usize,
    // work [ROWS, ...]
    emb: DevBuf,
    cat: DevBuf,
    hin: DevBuf,
    normed1: DevBuf,
    x2: DevBuf,
    gu_out: DevBuf,
    act: DevBuf,
    mlp: DevBuf,
}

/// Qwen4-Exp (SGLang qwen4_exp_mtp, its residual_linear_shared fusion): each stream s of the target's final streams H
/// (normed together, over all of them) through fc_hidden, plus fc_embedding of the normed embedding of the token,
///   S_s = fc_hidden(norm_h(H)_s) + fc_embedding(norm_e(embed(token)))
/// then the decoder layer on S: the attention and the routed MLP, each between its hyper-connection mix and combine. The
/// final mixer's mix of the streams is the head's input, the streams after the layer the next draft row's hidden input.
/// The routed experts run in the target's expert engine (its layer `moe_layer`, from the MTP checkpoint).
struct Hyper {
    pre_emb: DevBuf,
    pre_hid: DevBuf,
    fc_emb: Linear,
    fc_hid: Linear,
    attn_hc: HcBlock,
    mlp_hc: HcBlock,
    mixer: HcBlock,
    /// the router's logits, then the shared expert's gate logit
    gate: Linear,
    shared_gu: Linear,
    shared_down: Linear,
    has_shared_gate: bool,
    moe_layer: usize,
    experts: usize,
    top_k: usize,
    norm_topk: bool,
    shared_inter: usize,
    count: usize,
    lowrank: usize,
    // work [ROWS, ...]
    emb: DevBuf,
    eproj: DevBuf,
    hnorm: DevBuf,
    hproj: DevBuf,
    streams: DevBuf,
    block: DevBuf,
    hc_t: DevBuf,
    hc_ws: DevBuf,
    hc_partial: DevBuf,
    router: DevBuf,
    ids: DevBuf,
    weights: DevBuf,
    moe_out: DevBuf,
    sgu: DevBuf,
    sact: DevBuf,
    shared: DevBuf,
    x: DevBuf,
    /// [max_items, count * hidden]: each item's streams for its next draft row
    last_streams: DevBuf,
}

/// Mistral Large 5 (NemoChonk) sequential MTP layer (`mtp_layers.0`): standard RMSNorm (`zero_centered=0`),
/// MXFP8 `mtp_linear` over `[norm_e(embed), norm_h(hidden)]` (TP-sharded by columns), single residual stream,
/// plain MQA + FP8 DSA lightning indexer over the MTP ring, and shortcut-routed latent MoE (expert slot 28)
/// plus ungated clamped-ReLU² shared expert.
struct Mistral {
    pre_emb: DevBuf,
    pre_hid: DevBuf,
    fc: Linear,
    attn_norm: DevBuf,
    ffn_norm: DevBuf,
    norm: DevBuf,
    shortcut_norm: DevBuf,
    idx_q_norm: [DevBuf; 2],
    idx_k_norm: [DevBuf; 2],
    idx_wq_b: Linear,
    idx_wk: Linear,
    idx_weights_proj: Linear,
    gate: Linear,
    router_bias: DevBuf,
    routed_down: Linear,
    routed_norm: DevBuf,
    routed_up: Linear,
    shared_w1: Linear,
    shared_w2: Linear,
    /// expert engine layer index (Some(28) on rank 0; None on TP rank > 0)
    moe_layer: Option<usize>,
    experts: usize,
    top_k: usize,
    latent: usize,
    inter: usize,
    routed_scale: f32,
    cap: f32,
    idx_heads: usize,
    idx_topk: usize,
    idx_eps: f32,
    idx_score_stride: usize,
    // FP8 DSA indexer ring [slots * ring_len, ...]
    idx_keys: DevBuf,
    idx_scales: DevBuf,
    // work buffers
    emb: DevBuf,
    cat: DevBuf,
    hin: DevBuf,
    attn_in: DevBuf,
    ffn_in: DevBuf,
    idx_normed: DevBuf,
    idx_key: DevBuf,
    idx_query: DevBuf,
    idx_weights: DevBuf,
    idx_scores: DevBuf,
    idx_table: DevBuf,
    idx_counts: DevBuf,
    idx_rows: DevBuf,
    idx_ws: crate::model::dsa::Workspace,
    routed_in: DevBuf,
    router: DevBuf,
    ids: DevBuf,
    weights: DevBuf,
    latent_in: DevBuf,
    moe_out: DevBuf,
    routed_out: DevBuf,
    sact: DevBuf,
    shared: DevBuf,
}

struct BinHead {
    bits: DevBuf,
    scales: DevBuf,
    cands: DevBuf,
    cand_stride: usize,
}

/// GPU-side draft tree buffers for `Mtp::run_tree` (identical layout to EAGLE-4 `TreeBufs` / `blz_draft_tree`).
struct MtpTreeBufs {
    scores: DevBuf,
    tokens: DevBuf,
    parents: DevBuf,
    front_scores: DevBuf,
    front_tokens: DevBuf,
    front_node: DevBuf,
    front_hidden: DevBuf,
    ancestors: DevBuf,
    probs: DevBuf,
    cand_tokens: DevBuf,
    slot_base: usize,
    cap: usize,
}

pub struct Mtp {
    pub cfg: MtpConfig,
    body: Body,
    q_norm: Option<DevBuf>,
    k_norm: Option<DevBuf>,
    q_proj: Linear,
    kv_proj: Linear,
    o: Linear,
    /// the head over the first `head_rows` rows of this rank's vocabulary shard (None: the target's own head over the
    /// whole shard) and the pairs a rank without rows contributes
    head_lin: Option<Linear>,
    head_rows: usize,
    /// token id of this rank's first head row
    head_first: usize,
    no_pairs: DevBuf,
    /// candidate head: ids per item and rank (cap per call), the target's BF16 head shard, logits of the candidates
    cand_cap: usize,
    table: Option<*const u16>,
    /// optional 1-bit sign sketch over the full vocabulary shard: screens all tokens on GPU and reranks top
    /// candidates with exact BF16 `table` (zero language presets, zero OOV misses).
    bin_head: Option<BinHead>,
    cand_logits: DevBuf,
    /// this call scores the candidates (the plan carries them) rather than the whole shard
    use_cands: bool,
    /// this rank's heads and KV heads
    heads: usize,
    kv_heads: usize,
    collective: crate::gpu::Collective,
    one: DevBuf,
    kv_dtype: KvDtype,
    kv_row: KvRow,
    kv_pool: [DevBuf; 4],
    r2t: DevBuf,
    stride: usize,
    ring_len: usize,
    slots: usize,
    max_items: usize,
    // work [ROWS, ...]: the hidden inputs (width()), the attention's, the head's inputs
    hid: DevBuf,
    qkv_out: DevBuf,
    q_out: DevBuf,
    gate: DevBuf,
    attn: DevBuf,
    o_out: DevBuf,
    normed: DevBuf,
    partial_o: DevBuf,
    partial_ml: DevBuf,
    // chain [max_items, ...]
    last_normed: DevBuf,
    logits: DevBuf,
    pairs: DevBuf,
    pick: DevBuf,
    tok: DevBuf,
    record: DevBuf,
    readback: DraftReadback,
    staging: HostMapped,
    meta: DevBuf,
    meta_copied: Option<crate::gpu::Event>,
    graphs: WarmGraphCache<(usize, usize, bool, usize, bool)>,
    tree: Option<MtpTreeBufs>,
    tree_shape: (usize, usize),
    tree_graphs: WarmGraphCache<(usize, usize, usize, bool, usize, bool)>,
    dumped: bool,
}

// The all-reduce handle is used only by the rank's own thread.
unsafe impl Send for Mtp {}

/// VRAM of the MTP head on each rank beyond the target (weights, KV ring, work buffers, and optional 1-bit head sketch),
/// for `--kv-tokens auto` and expert-slot sizing (`later_vram`). `mtp`: the MTP checkpoint (None: the target's); routed
/// experts go to the expert engine's tiers, not counted here.
pub fn vram_estimate(dir: &Path, mtp: Option<&Path>, world: usize, window: usize, max_items: usize, slots: usize,
                     max_context: Option<usize>, head_vocab: usize, head: crate::model::MtpHead,
                     kv_dtype: KvDtype) -> Result<usize> {
    let ckpt = Checkpoint::open(mtp.unwrap_or(dir))?;
    let world = world.max(1);
    let cfg = crate::config::ModelConfig::load(dir)?;
    let kv_parts = world.min(cfg.attn.kv_heads).max(1);
    let mut bytes = 0usize;
    for (name, t) in &ckpt.tensors {
        let is_mtp = name.starts_with("mtp.") || name.starts_with("mtp_");
        if is_mtp && !name.contains(".experts.") {
            // scaled BF16 linear weights convert to 1-byte MXFP8 in VRAM (skipping qscale_weight)
            if name.ends_with(".qscale_weight") {
                continue;
            }
            let scaled = name.ends_with(".weight")
                && ckpt.get(&format!("{}.qscale_weight", name.trim_end_matches(".weight"))).is_some();
            let raw = if scaled { t.numel() + t.numel() / 32 } else { t.bytes() };
            let parts = if name == "mtp.fc.weight" || name.contains("norm") || name.contains(".indexer.")
                || name.contains("router_biases") || name.contains(".gate.") || name.contains("routed_expert_") { 1 }
                else if name.contains(".k_proj.") || name.contains(".v_proj.") || name.contains(".wk.") || name.contains(".wv.") { kv_parts }
                else { world };
            bytes += raw.div_ceil(parts);
        }
    }
    if head_vocab > 0
        && let Some(lm) = ckpt.get("lm_head.weight").or_else(|| ckpt.get("output.weight"))
    {
        bytes += lm.bytes() / lm.shape[0].max(1) * head_vocab.div_ceil(world);
    }
    let h = cfg.hidden;
    if head == crate::model::MtpHead::Binary && head_vocab == 0 && h % 32 == 0 && h <= 4096 {
        // Reserve the 1-bit FWHT binary screening sketch ahead of KV cache and expert slots.
        let shard = cfg.vocab.div_ceil(world);
        let n_tiles = shard.div_ceil(32);
        let bits_bytes = n_tiles * (h / 32) * 32 * 4;
        let scales_bytes = n_tiles * 32 * 4;
        let cands_bytes = slots.max(1) * 2240 * 4;
        bytes += bits_bytes + scales_bytes + cands_bytes;
    }
    let eff_kv = if kv_dtype == KvDtype::Tq3 { KvDtype::Bf16 } else { kv_dtype };
    let kv_row = KvRow::new(eff_kv, cfg.attn.kv_heads.div_ceil(world), cfg.attn.head_dim)?;
    let dsa_row = if cfg.mistral.is_some() { DSA_DIM + 4 } else { 0 };
    // KV pools + optional DSA FP8 index ring + work buffers of ROWS rows
    let streams = cfg.hc.as_ref().map_or(0, |hc| 5 * hc.count * h);
    let work = ROWS * (14 * h + streams + 3 * cfg.attn.heads * cfg.attn.head_dim + 4 * 17408usize.min(h * 4)) * 2 / world.max(1);
    let pool_bytes = window.checked_add(MAX_CHAIN).and_then(|n| n.checked_mul(slots))
        .and_then(|n| n.checked_mul(kv_row.paired_bytes().ok()? + dsa_row)).context("MTP KV pool size overflows")?;
    let ctx_stride = max_context.map_or(cfg.max_positions, |m| m.min(cfg.max_positions));
    let r2t_bytes = max_items.max(1).checked_mul(ctx_stride.saturating_add(MAX_CHAIN))
        .and_then(|n| n.checked_mul(4)).context("MTP position table size overflows")?;
    Ok(bytes + pool_bytes + r2t_bytes + work + (96 << 20))
}

/// Does the checkpoint in `dir` carry an MTP head (`mtp.*` or `mtp_layers.*` tensors)?
pub fn has_head(dir: &Path) -> Result<bool> {
    Ok(Checkpoint::open(dir)?.tensors.keys().any(|k| k.starts_with("mtp.") || k.starts_with("mtp_layers.")))
}

impl Mtp {
    /// Load this rank's part of the MTP head in `dir` (the target's checkpoint or an MTP one) on the current GPU, for
    /// `max_items` active sequence rows, `slots` KV ring rows (`max_items + cache_rows`), contexts of `stride`
    /// positions, and a KV ring of `window` positions per row.
    pub fn load(dir: &Path, model: &Model, max_items: usize, slots: usize, stride: usize, window: usize) -> Result<Self> {
        let ckpt = Checkpoint::open(dir)?;
        let tc = &model.cfg;
        let (h, hd) = (tc.hidden, tc.attn.head_dim);
        let hyper = tc.hc.is_some();
        let mistral = tc.mistral.is_some();
        let inter = match (&tc.mlp, hyper || mistral) {
            (crate::config::MlpConfig::Dense { intermediate }, false) => *intermediate,
            (crate::config::MlpConfig::Moe { shared_intermediate, .. }, true) => *shared_intermediate,
            _ => bail!("MTP head: Qwen3.5 dense, Qwen4-Exp hyper-connection, or Mistral5 routed layers only"),
        };
        let cfg = MtpConfig {
            hidden: h,
            heads: tc.attn.heads,
            kv_heads: tc.attn.kv_heads,
            head_dim: hd,
            inter,
            eps: tc.rms_eps,
            rotary_dim: tc.rope.rotary_dim,
            window,
            vocab: tc.vocab,
        };
        if hd != 256 || window == 0 {
            bail!("MTP: head dim {hd}, window {window} (head dim 256 and a window supported)");
        }
        let s = &model.stream;
        let (r, world) = (model.tp.rank, model.tp.world);
        use crate::layer_walk::{attention_shards, tensor_channels, tensor_slice};
        let split = |axis, width| tensor_slice(axis, width, r, world);
        let (query, kv) = attention_shards(cfg.heads, cfg.kv_heads, r, world)?;
        let mlp = split("MTP MLP rows", inter)?;
        if hyper && world > 1 {
            bail!("MTP head of a hyper-connection model with tensor parallelism: not supported");
        }
        let need: &[&str] = if mistral {
            &["mtp_linear.weight", "mtp_norm_e.weight", "mtp_norm_h.weight", "mtp_norm.weight", "mtp_layers.0.attention.wq.weight"]
        } else if hyper {
            &["mtp.fc_hidden.weight", "mtp.fc_embedding.weight", "mtp.layers.0.self_attn.q_proj.weight", "mtp.hyper_connection_mixer.hc_norm.weight"]
        } else {
            &["mtp.fc.weight", "mtp.layers.0.self_attn.q_proj.weight", "mtp.norm.weight"]
        };
        for name in need {
            if ckpt.get(name).is_none() {
                bail!("{}: no MTP head (tensor {name} missing)", dir.display());
            }
        }
        let vec = |name: &str, n: usize| -> Result<DevBuf> {
            let t = ckpt.info(name)?;
            if t.dtype != Dtype::Bf16 || t.numel() != n {
                bail!("{name}: bf16 [{n}] expected");
            }
            let b = DevBuf::new(t.bytes())?;
            b.upload(ckpt.bytes(name)?)?;
            Ok(b)
        };
        // the MTP tensors are BF16 in Qwen NVFP4 checkpoints (and ScaledBf16/BF16 in Mistral5, auto-detected via qscale_weight)
        let quant = QuantConfig::from_model_config(&serde_json::json!({}), None)?;
        let lin = |mods: Vec<(&str, Cut)>| Linear::load(&ckpt, &quant, &mods.into_iter().map(|(n, c)| (n.to_string(), c)).collect::<Vec<_>>(), s);
        // BF16 projections give higher recursive MTP acceptance (+17 tok/s measured on math) at ~75 MiB VRAM;
        // opt-in BLAZE_MTP_FP8=1 halves MTP projection weights (~38 MiB) for tight-VRAM GPUs.
        let fp8_mtp = !mistral && std::env::var_os("BLAZE_MTP_FP8").is_some();
        let lin_fast = |mods: Vec<(&str, Cut)>| {
            let owned: Vec<(String, Cut)> = mods.into_iter().map(|(n, c)| (n.to_string(), c)).collect();
            if fp8_mtp {
                Linear::load_bf16_as_fp8(&ckpt, &quant, &owned, s)
            } else {
                Linear::load(&ckpt, &quant, &owned, s)
            }
        };
        let rows = |range| Cut::Rows(vec![range]);
        let (heads, kv_heads, inter_r) = (query.len(), kv.len(), mlp.len());
        let kv_channels = tensor_channels(&kv, hd);
        let (qd, kvd) = (heads * hd, kv_heads * hd);
        let ldq = if mistral { qd + 2 * kvd } else { 2 * qd + 2 * kvd };
        let b = |n: usize| DevBuf::zeroed(n, s);
        let kv_dtype = if model.opts.kv_dtype == KvDtype::Tq3 { KvDtype::Bf16 } else { model.opts.kv_dtype };
        let kv_row = KvRow::new(kv_dtype, kv_heads, hd)?;
        anyhow::ensure!(slots >= max_items, "MTP KV slot pool ({slots}) < max_items ({max_items})");
        let tree_shape = if model.opts.tree_width > 1 && model.opts.tree_levels >= 2 {
            ensure!(world == 1, "MTP draft trees currently require --tp 1 (got --tp {world})");
            (model.opts.tree_width, model.opts.tree_levels)
        } else {
            (0, 0)
        };
        let max_front = max_items * tree_shape.0.max(1);
        ensure!(max_front <= ROWS, "MTP tree frontier ({max_front}) exceeds row workspace ({ROWS})");
        let ring_len = window.checked_add(MAX_CHAIN).context("MTP KV window overflows")?;
        let base_slots = slots.checked_mul(ring_len).context("MTP KV pool size overflows")?;
        let tree_slots = if tree_shape.0 > 1 { max_items * tree_shape.0 * tree_shape.1 } else { 0 };
        let ring = base_slots.checked_add(tree_slots).context("MTP KV pool size overflows")?;
        anyhow::ensure!(ring <= i32::MAX as usize, "MTP KV pool exceeds slot index range");
        let stride = stride.checked_add(MAX_CHAIN).context("MTP position table overflows")?;
        let table: Vec<i32> = (0..max_items).flat_map(|row| (0..stride).map(move |p| (row * ring_len + p % ring_len) as i32)).collect();
        let parts_decode = unsafe { sys::blz_nvfp4_mha_parts(heads as c_int, kv_heads as c_int, 1, 64) } as usize;
        let partial_rows = (ROWS * heads).max(max_front * heads * parts_decode);
        let shard = model.dims.vocab;
        // a restricted head: the first `head_vocab` ids split evenly over the ranks (each reads its own rows of the
        // checkpoint's head, whatever the target's cut)
        let head_vocab = model.opts.mtp_head_vocab.min(tc.vocab);
        let per_rank = head_vocab.div_ceil(world);
        let head_first = if head_vocab == 0 { r * shard } else { r * per_rank };
        let head_rows = if head_vocab == 0 { shard } else { head_vocab.saturating_sub(r * per_rank).min(per_rank) };
        let head_name = if mistral { "output" } else { "lm_head" };
        let head_lin = if head_vocab > 0 && head_rows > 0 {
            Some(lin(vec![(head_name, Cut::Rows(vec![head_first..head_first + head_rows]))])?)
        } else {
            None
        };
        let lm_bf16 = model.lm_head().bf16_rows().filter(|_| head_vocab == 0);
        let (bin_head, head_table, cand_cap) = match model.opts.mtp_head {
            crate::model::MtpHead::Full => (None, None, 0),
            crate::model::MtpHead::Cands => {
                let tbl = lm_bf16.ok_or_else(|| anyhow!(
                    "--mtp-head cands: requires a plain BF16 target LM head and --mtp-head-vocab 0"
                ))?;
                anyhow::ensure!(model.opts.mtp_head_cands > 0, "--mtp-head cands: requires --mtp-head-cands > 0");
                (None, Some(tbl), model.opts.mtp_head_cands)
            }
            crate::model::MtpHead::Binary => {
                let tbl = lm_bf16.ok_or_else(|| anyhow!(
                    "--mtp-head binary: requires a plain BF16 target LM head and --mtp-head-vocab 0"
                ))?;
                anyhow::ensure!(
                    h % 32 == 0 && h <= 4096,
                    "--mtp-head binary: requires hidden_size divisible by 32 and <= 4096 (got {h})"
                );
                let c_stride = unsafe { sys::blz_binary_lm_head_cand_stride(shard as c_int) } as usize;
                anyhow::ensure!(c_stride > 0, "--mtp-head binary: invalid vocabulary shard {shard}");
                let n_tiles = shard.div_ceil(32);
                let bits_bytes = n_tiles * (h / 32) * 32 * 4;
                let scales_bytes = n_tiles * 32 * 4;
                let cands_bytes = max_front * c_stride * 4;
                let bits = DevBuf::new(bits_bytes)?;
                let scales = DevBuf::new(scales_bytes)?;
                let cands = b(cands_bytes)?;
                check(
                    unsafe { sys::blz_binary_lm_head_pack(tbl, shard as c_int, h as c_int, bits.ptr(), scales.ptr(), s.0) },
                    "MTP binary LM head pack",
                )?;
                s.sync()?;
                (Some(BinHead { bits, scales, cands, cand_stride: c_stride }), Some(tbl), 0)
            }
        };
        let no_pairs: Vec<f32> = (0..max_front).flat_map(|_| [-3.0e38f32, 0.0]).collect();
        // metadata of one call (prepare): candidate ids + extend/chain/tree Fwd arrays (pos, ring_pos, loc, tok, row_owner, req, kvl)
        let fwd_meta = 4 * ROWS * 8 + ROWS * 4 + 2 * ((max_front + 1) * 4).next_multiple_of(64) + 512;
        let ext_fwds = (model.opts.max_chunk + max_items * (MAX_CHAIN + 1)).div_ceil(ROWS) + 2;
        let max_steps = MAX_CHAIN.max(tree_shape.1 + 1);
        let meta_bytes = (max_items * cand_cap * 4).next_multiple_of(64) + (ext_fwds + max_steps) * fwd_meta + 4096;
        let body = if let Some(plan) = &tc.mistral {
            let crate::config::MlpConfig::Moe { experts, top_k, .. } = tc.mlp else { unreachable!() };
            if r == 0 {
                ensure!(model.mtp_moe_layer.is_some(), "Mistral5 MTP head: the expert engine holds no MTP layer");
            }
            let p = "mtp_layers.0";
            let dsa_cfg = &tc.raw["mtp"]["dsa"];
            let idx_heads = dsa_cfg["n_heads"].as_u64().map(|v| v as usize).unwrap_or(plan.index_heads);
            let idx_topk = dsa_cfg["topk"].as_u64().map(|v| v as usize).unwrap_or(plan.topk);
            let idx_eps = dsa_cfg["norm_eps"].as_f64().map(|v| v as f32).unwrap_or(plan.index_eps);
            ensure!(idx_topk <= crate::config::QSA_TABLE_STRIDE, "MTP DSA topk {idx_topk} exceeds table stride");
            ensure!((2 * h).is_multiple_of(world), "MTP mtp_linear width {} not divisible by TP={world}", 2 * h);
            let fc_cut = if world == 1 {
                Cut::All
            } else {
                let slice = 2 * h / world;
                Cut::Cols(r * slice..(r + 1) * slice)
            };
            let idx_norm = |stem: &str, dim: usize| -> Result<[DevBuf; 2]> {
                Ok([vec(&format!("{p}.attention.indexer.{stem}.weight"), dim)?, vec(&format!("{p}.attention.indexer.{stem}.bias"), dim)?])
            };
            let router_bias_info = ckpt.info(&format!("{p}.router_biases"))?;
            ensure!(router_bias_info.dtype == Dtype::F32 && router_bias_info.shape == [experts], "MTP router_biases shape/dtype mismatch");
            let router_bias = DevBuf::from_slice(ckpt.bytes(&format!("{p}.router_biases"))?)?;
            let idx_score_stride = window.min(stride);
            let idx_rows_host: Vec<i32> = (0..max_front as i32).collect();
            Body::Mistral(Box::new(Mistral {
                pre_emb: vec("mtp_norm_e.weight", h)?,
                pre_hid: vec("mtp_norm_h.weight", h)?,
                fc: lin(vec![("mtp_linear", fc_cut)])?,
                attn_norm: vec(&format!("{p}.attention_norm.weight"), h)?,
                ffn_norm: vec(&format!("{p}.ffn_norm.weight"), h)?,
                norm: vec("mtp_norm.weight", h)?,
                shortcut_norm: vec(&format!("{p}.shortcut_moe_pre_norm.weight"), h)?,
                idx_q_norm: idx_norm("q_input_norm", h)?,
                idx_k_norm: idx_norm("k_norm", DSA_DIM)?,
                idx_wq_b: lin(vec![(&format!("{p}.attention.indexer.wq_b"), Cut::All)])?,
                idx_wk: lin(vec![(&format!("{p}.attention.indexer.wk"), Cut::All)])?,
                idx_weights_proj: lin(vec![(&format!("{p}.attention.indexer.weights_proj"), Cut::All)])?,
                gate: lin(vec![(&format!("{p}.gate"), Cut::All)])?,
                router_bias,
                routed_down: lin(vec![(&format!("{p}.routed_expert_down_proj"), Cut::All)])?,
                routed_norm: vec(&format!("{p}.routed_expert_norm.weight"), plan.latent)?,
                routed_up: lin(vec![(&format!("{p}.routed_expert_up_proj"), Cut::All)])?,
                shared_w1: lin(vec![(&format!("{p}.shared_experts.w1"), rows(mlp.clone()))])?,
                shared_w2: lin(vec![(&format!("{p}.shared_experts.w2"), Cut::Cols(mlp))])?,
                moe_layer: model.mtp_moe_layer,
                experts,
                top_k,
                latent: plan.latent,
                inter: inter_r,
                routed_scale: plan.routed_scale,
                cap: plan.cap,
                idx_heads,
                idx_topk,
                idx_eps,
                idx_score_stride,
                idx_keys: b(ring * DSA_DIM)?,
                idx_scales: b(ring * 4)?,
                emb: b(ROWS * h * 2)?,
                cat: b(ROWS * 2 * h * 2)?,
                hin: b(ROWS * h * 2)?,
                attn_in: b(ROWS * h * 2)?,
                ffn_in: b(ROWS * h * 2)?,
                idx_normed: b(ROWS * h * 2)?,
                idx_key: b(ROWS * DSA_DIM * 2)?,
                idx_query: b(max_front * idx_heads * DSA_DIM * 2)?,
                idx_weights: b(max_front * idx_heads * 2)?,
                idx_scores: b(max_front.min(DSA_TILE).max(1) * idx_score_stride * 4)?,
                idx_table: b(max_front * crate::config::QSA_TABLE_STRIDE * 4)?,
                idx_counts: b(max_front * 4)?,
                idx_rows: DevBuf::from_slice(&idx_rows_host)?,
                idx_ws: crate::model::dsa::Workspace::new()?,
                routed_in: b(max_front * h * 2)?,
                router: b(max_front * experts * 4)?,
                ids: b(max_front * top_k * 4)?,
                weights: b(max_front * top_k * 4)?,
                latent_in: b(max_front * plan.latent * 2)?,
                moe_out: b(max_front * plan.latent * 2)?,
                routed_out: b(max_front * h * 2)?,
                sact: b(max_front * inter_r * 2)?,
                shared: b(max_front * h * 2)?,
            }))
        } else if let Some(hc) = &tc.hc {
            let crate::config::MlpConfig::Moe { experts, top_k, norm_topk, .. } = tc.mlp else { unreachable!() };
            let moe_layer = model.mtp_moe_layer.ok_or_else(|| anyhow!("MTP head with routed experts: the expert engine holds no MTP layer"))?;
            let (count, lowrank) = (hc.count, hc.lowrank);
            let hw = count * h;
            let m = "mtp.layers.0.mlp.";
            let has_shared_gate = ckpt.get(&format!("{m}shared_expert_gate.weight")).is_some();
            let mut gate_mods = vec![(format!("{m}gate"), Cut::All)];
            if has_shared_gate {
                gate_mods.push((format!("{m}shared_expert_gate"), Cut::All));
            }
            let gate = Linear::load(&ckpt, &quant, &gate_mods, s)?;
            let ws = unsafe { sys::blz_hc_mix_workspace_bytes(ROWS as c_int, count as c_int, h as c_int, lowrank as c_int) };
            Body::Hyper(Box::new(Hyper {
                pre_emb: vec("mtp.pre_fc_norm_embedding.weight", h)?,
                pre_hid: vec("mtp.pre_fc_norm_hidden.weight", hw)?,
                fc_emb: lin_fast(vec![("mtp.fc_embedding", Cut::All)])?,
                fc_hid: lin_fast(vec![("mtp.fc_hidden", Cut::All)])?,
                attn_hc: load_hc(&ckpt, "mtp.layers.0.attn_hyper_connection.")?,
                mlp_hc: load_hc(&ckpt, "mtp.layers.0.mlp_hyper_connection.")?,
                mixer: load_hc(&ckpt, "mtp.hyper_connection_mixer.")?,
                router: b(ROWS * gate.n * 2)?,
                gate,
                shared_gu: lin_fast(vec![(&format!("{m}shared_expert.gate_proj"), Cut::All), (&format!("{m}shared_expert.up_proj"), Cut::All)])?,
                shared_down: lin_fast(vec![(&format!("{m}shared_expert.down_proj"), Cut::All)])?,
                has_shared_gate,
                moe_layer,
                experts,
                top_k,
                norm_topk,
                shared_inter: inter,
                count,
                lowrank,
                emb: b(ROWS * h * 2)?,
                eproj: b(ROWS * h * 2)?,
                hnorm: b(ROWS * hw * 2)?,
                hproj: b(ROWS * hw * 2)?,
                streams: b(ROWS * hw * 2)?,
                block: b(ROWS * h * 2)?,
                hc_t: b(ROWS * lowrank * 2)?,
                hc_ws: b(ws.max(16))?,
                hc_partial: b(16usize.max(ROWS) * hw.div_ceil(1024) * count.max(8) * 4)?,
                ids: b(ROWS * top_k * 4)?,
                weights: b(ROWS * top_k * 4)?,
                moe_out: b(ROWS * h * 2)?,
                sgu: b(ROWS * 2 * inter * 2)?,
                sact: b(ROWS * inter * 2)?,
                shared: b(ROWS * h * 2)?,
                x: b(ROWS * h * 2)?,
                last_streams: b(max_items * hw * 2)?,
            }))
        } else {
            Body::Dense(Box::new(Dense {
                pre_emb: vec("mtp.pre_fc_norm_embedding.weight", h)?,
                pre_hid: vec("mtp.pre_fc_norm_hidden.weight", h)?,
                input_ln: vec("mtp.layers.0.input_layernorm.weight", h)?,
                post_ln: vec("mtp.layers.0.post_attention_layernorm.weight", h)?,
                norm: vec("mtp.norm.weight", h)?,
                fc: lin(vec![("mtp.fc", Cut::All)])?,
                gu: lin(vec![("mtp.layers.0.mlp.gate_proj", rows(mlp.clone())), ("mtp.layers.0.mlp.up_proj", rows(mlp.clone()))])?,
                down: lin(vec![("mtp.layers.0.mlp.down_proj", Cut::Cols(mlp))])?,
                inter: inter_r,
                emb: b(ROWS * h * 2)?,
                cat: b(ROWS * 2 * h * 2)?,
                hin: b(ROWS * h * 2)?,
                normed1: b(ROWS * h * 2)?,
                x2: b(ROWS * h * 2)?,
                gu_out: b(ROWS * 2 * inter_r * 2)?,
                act: b(ROWS * inter_r * 2)?,
                mlp: b(ROWS * h * 2)?,
            }))
        };
        let width = tc.hc.as_ref().map_or(h, |hc| hc.count * h);
        let (q_norm, k_norm, q_proj, kv_proj, o) = if mistral {
            let a = "mtp_layers.0.attention";
            (
                None,
                None,
                lin(vec![(&format!("{a}.wq"), rows(tensor_channels(&query, hd)))])?,
                lin(vec![
                    (&format!("{a}.wk"), rows(kv_channels.clone())),
                    (&format!("{a}.wv"), rows(kv_channels)),
                ])?,
                lin(vec![(&format!("{a}.wo"), Cut::Cols(tensor_channels(&query, hd)))])?,
            )
        } else {
            (
                Some(vec("mtp.layers.0.self_attn.q_norm.weight", hd)?),
                Some(vec("mtp.layers.0.self_attn.k_norm.weight", hd)?),
                lin_fast(vec![("mtp.layers.0.self_attn.q_proj", rows(tensor_channels(&query, 2 * hd)))])?,
                lin_fast(vec![
                    ("mtp.layers.0.self_attn.k_proj", rows(kv_channels.clone())),
                    ("mtp.layers.0.self_attn.v_proj", rows(kv_channels)),
                ])?,
                lin_fast(vec![("mtp.layers.0.self_attn.o_proj", Cut::Cols(tensor_channels(&query, hd)))])?,
            )
        };
        let kv_pool = [
            b(ring * kv_row.codes)?,
            b(ring * kv_row.codes)?,
            b((ring * kv_row.scales).max(16))?,
            b((ring * kv_row.scales).max(16))?,
        ];
        let tree = if tree_shape.0 > 1 {
            let (tk, td) = tree_shape;
            let cap = tk + (td - 1) * tk * tk;
            Some(MtpTreeBufs {
                scores: b(max_items * cap * 4)?,
                tokens: b(max_items * cap * 8)?,
                parents: b(max_items * cap * 4)?,
                front_scores: b(max_items * tk * 4)?,
                front_tokens: b(max_items * tk * 8)?,
                front_node: b(max_items * tk * 4)?,
                front_hidden: b(max_items * tk * width * 2)?,
                ancestors: b(max_items * tk * td * 4)?,
                probs: b(max_items * tk * tk * 4)?,
                cand_tokens: b(max_items * tk * tk * 8)?,
                slot_base: base_slots,
                cap,
            })
        } else {
            None
        };
        let has_bin_head = bin_head.is_some();
        let bin_cstride = bin_head.as_ref().map_or(0, |bh| bh.cand_stride);
        let cand_logit_cols = bin_cstride.max(cand_cap).max(512);
        let m = Self {
            head_lin,
            head_rows,
            head_first,
            cand_cap,
            table: head_table,
            cand_logits: b(if head_table.is_some() { max_front * cand_logit_cols * 4 } else { 16 })?,
            bin_head,
            use_cands: false,
            no_pairs: DevBuf::from_slice(&no_pairs)?,
            body,
            q_norm,
            k_norm,
            q_proj,
            kv_proj,
            o,
            heads,
            kv_heads,
            collective: model.tp.collective.clone(),
            one: DevBuf::from_slice(&[1.0f32])?,
            kv_dtype,
            kv_row,
            kv_pool,
            r2t: DevBuf::from_slice(&table)?,
            stride,
            ring_len,
            slots,
            max_items,
            hid: b(ROWS * width * 2)?,
            qkv_out: b(ROWS * ldq * 2)?,
            q_out: b(ROWS * qd * 2)?,
            gate: b(if mistral { 16 } else { ROWS * qd * 2 })?,
            attn: b(ROWS * qd * 2)?,
            o_out: b(ROWS * h * 2)?,
            normed: b(ROWS * h * 2)?,
            partial_o: b(partial_rows * hd * 4)?,
            partial_ml: b(partial_rows * 2 * 4)?,
            last_normed: b(max_items * h * 2)?,
            logits: b(if has_bin_head { 16 } else { max_front * shard * 2 })?,
            pairs: b((world * max_items * 8).next_multiple_of(16))?,
            pick: b(max_items * 4)?,
            tok: b(max_items * 8)?,
            record: b(MAX_CHAIN * max_items * 8)?,
            readback: DraftReadback::new(MAX_CHAIN * max_items)?,
            staging: HostMapped::new(meta_bytes)?,
            meta: b(meta_bytes)?,
            meta_copied: None,
            graphs: WarmGraphCache::new(if model.opts.draft_graphs { MAX_GRAPHS } else { 0 }),
            tree,
            tree_shape,
            tree_graphs: WarmGraphCache::new(if model.opts.draft_graphs { MAX_GRAPHS } else { 0 }),
            dumped: false,
            cfg,
        };
        let mut weights = Vec::new();
        for l in m.linears() {
            weights.extend(l.tune_weights());
        }
        model.lin_ctx().tune.tune(&weights, model.lin_ctx().gemm, s)?;
        Ok(m)
    }

    /// The layer's projections (the head's aside).
    fn linears(&self) -> Vec<&Linear> {
        let mut v = vec![&self.q_proj, &self.kv_proj, &self.o];
        match &self.body {
            Body::Dense(d) => v.extend([&d.fc, &d.gu, &d.down]),
            Body::Hyper(y) => v.extend([&y.fc_emb, &y.fc_hid, &y.gate, &y.shared_gu, &y.shared_down]),
            Body::Mistral(ms) => v.extend([
                &ms.fc, &ms.idx_wq_b, &ms.idx_wk, &ms.idx_weights_proj,
                &ms.gate, &ms.routed_down, &ms.routed_up, &ms.shared_w1, &ms.shared_w2,
            ]),
        }
        v
    }

    /// Values of a draft row's hidden input: the target's final normed hidden state, or its final streams.
    fn width(&self) -> usize {
        match &self.body {
            Body::Dense(_) | Body::Mistral(_) => self.cfg.hidden,
            Body::Hyper(y) => y.count * self.cfg.hidden,
        }
    }

    pub fn uses_binary_head(&self) -> bool {
        self.bin_head.is_some()
    }

    pub fn describe(&self) -> String {
        let head = if let Some(bin) = &self.bin_head {
            format!(
                ", 1-bit full-vocab head ({:.1} MiB → top-{} BF16 rerank)",
                (bin.bits.bytes() + bin.scales.bytes()) as f64 / (1u64 << 20) as f64,
                bin.cand_stride,
            )
        } else if self.head_lin.is_some() {
            format!(", head over {} vocabulary rows on this rank", self.head_rows)
        } else {
            String::new()
        };
        let routed = match &self.body {
            Body::Hyper(y) => format!(", its routed experts in the expert engine (layer {})", y.moe_layer),
            Body::Mistral(ms) => match ms.moe_layer {
                Some(l) => format!(", DSA top-{} + routed experts (layer {l})", ms.idx_topk),
                None => format!(", DSA top-{} (routed experts on rank 0)", ms.idx_topk),
            },
            Body::Dense(_) => String::new(),
        };
        let kv_bytes: usize = self.kv_pool.iter().map(DevBuf::bytes).sum::<usize>()
            + match &self.body {
                Body::Mistral(ms) => ms.idx_keys.bytes() + ms.idx_scales.bytes(),
                _ => 0,
            };
        format!(
            "MTP head: window {}{head}, weights {:.0} MiB on this rank{routed}, KV ring ({}) {:.1} MiB",
            self.cfg.window,
            self.linears().iter().flat_map(|l| l.regions()).map(|r| r.1).sum::<usize>() as f64 / (1u64 << 20) as f64,
            self.kv_dtype.name(),
            kv_bytes as f64 / (1u64 << 20) as f64,
        )
    }

    pub fn copy_state(&self, src: usize, dst: usize, s: &Stream) -> Result<()> {
        anyhow::ensure!(src < self.slots && dst < self.slots, "MTP KV state row out of range");
        let code_bytes = self.ring_len * self.kv_row.codes;
        for pool in [&self.kv_pool[0], &self.kv_pool[1]] {
            check(
                unsafe {
                    sys::cudaMemcpyAsync(
                        pool.at::<u8>(dst * code_bytes).cast(),
                        pool.at::<u8>(src * code_bytes).cast(),
                        code_bytes,
                        sys::MEMCPY_D2D,
                        s.0,
                    )
                },
                "MTP copy_state",
            )?;
        }
        if self.kv_row.scales > 0 {
            let scale_bytes = self.ring_len * self.kv_row.scales;
            for pool in [&self.kv_pool[2], &self.kv_pool[3]] {
                check(
                    unsafe {
                        sys::cudaMemcpyAsync(
                            pool.at::<u8>(dst * scale_bytes).cast(),
                            pool.at::<u8>(src * scale_bytes).cast(),
                            scale_bytes,
                            sys::MEMCPY_D2D,
                            s.0,
                        )
                    },
                    "MTP copy_state scales",
                )?;
            }
        }
        if let Body::Mistral(ms) = &self.body {
            let kbytes = self.ring_len * DSA_DIM;
            let sbytes = self.ring_len * 4;
            check(
                unsafe {
                    sys::cudaMemcpyAsync(ms.idx_keys.at::<u8>(dst * kbytes).cast(), ms.idx_keys.at::<u8>(src * kbytes).cast(), kbytes, sys::MEMCPY_D2D, s.0)
                },
                "MTP copy_state DSA keys",
            )?;
            check(
                unsafe {
                    sys::cudaMemcpyAsync(ms.idx_scales.at::<u8>(dst * sbytes).cast(), ms.idx_scales.at::<u8>(src * sbytes).cast(), sbytes, sys::MEMCPY_D2D, s.0)
                },
                "MTP copy_state DSA scales",
            )?;
        }
        Ok(())
    }

    pub fn reset_state(&self, slot: usize, s: &Stream) -> Result<()> {
        anyhow::ensure!(slot < self.slots, "MTP KV state row out of range");
        let code_bytes = self.ring_len * self.kv_row.codes;
        for pool in [&self.kv_pool[0], &self.kv_pool[1]] {
            check(
                unsafe { sys::cudaMemsetAsync(pool.at::<u8>(slot * code_bytes).cast(), 0, code_bytes, s.0) },
                "MTP reset_state",
            )?;
        }
        if self.kv_row.scales > 0 {
            let scale_bytes = self.ring_len * self.kv_row.scales;
            for pool in [&self.kv_pool[2], &self.kv_pool[3]] {
                check(
                    unsafe { sys::cudaMemsetAsync(pool.at::<u8>(slot * scale_bytes).cast(), 0, scale_bytes, s.0) },
                    "MTP reset_state scales",
                )?;
            }
        }
        if let Body::Mistral(ms) = &self.body {
            let kbytes = self.ring_len * DSA_DIM;
            let sbytes = self.ring_len * 4;
            check(unsafe { sys::cudaMemsetAsync(ms.idx_keys.at::<u8>(slot * kbytes).cast(), 0, kbytes, s.0) }, "MTP reset DSA keys")?;
            check(unsafe { sys::cudaMemsetAsync(ms.idx_scales.at::<u8>(slot * sbytes).cast(), 0, sbytes, s.0) }, "MTP reset DSA scales")?;
        }
        Ok(())
    }

    fn put<T: Copy>(&mut self, offset: usize, values: &[T]) {
        let bytes = std::mem::size_of_val(values);
        let dst = &mut self.staging.host_slice_mut()[offset..offset + bytes];
        // SAFETY: plain-old-data copy into the pinned staging buffer.
        dst.copy_from_slice(unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), bytes) });
    }

    /// The metadata of a call in the staging buffer, copied to the device: when drafting (`plan.k > 0`), the final
    /// extend row per item (`last_fwd`) and all chain steps sit first at shape-invariant offsets so a single CUDA graph
    /// captures them together, followed by earlier `kv_only` context rows; when `plan.k == 0`, all context rows run as
    /// `kv_only`. Rows before an item's last `window` are skipped: no draft position reads them.
    fn prepare(&mut self, model: &Model, plan: &DraftPlan) -> Result<(Vec<Fwd>, usize, Vec<Vec<usize>>, bool)> {
        let n_items = plan.items.len();
        anyhow::ensure!(plan.items.iter().all(|it| it.row < self.max_items), "MTP draft row outside KV pool");
        if plan.k > 0 {
            anyhow::ensure!(plan.items.iter().all(|it| !it.tokens.is_empty()), "MTP draft requires non-empty item tokens");
        }
        if let Some(ev) = &self.meta_copied {
            check(unsafe { sys::cudaEventSynchronize(ev.0) }, "MTP meta copy done")?;
        }
        let w = self.cfg.window;
        let mut fwds: Vec<Fwd> = Vec::new();
        let mut off = 0usize;
        let mut alloc = |n: usize, sz: usize| {
            let at = off;
            off += (n * sz).next_multiple_of(64);
            at
        };
        let layout = |spans: Vec<(usize, usize)>, alloc: &mut dyn FnMut(usize, usize) -> usize| {
            let rows: usize = spans.iter().map(|s| s.1).sum();
            let n = spans.len();
            Fwd {
                pos: alloc(rows, 8),
                ring_pos: alloc(rows, 8),
                loc: alloc(rows, 8),
                tok: alloc(rows, 8),
                row_owner: alloc(rows, 4),
                req: alloc(n, 4),
                kvl: alloc(n, 4),
                spans,
            }
        };
        // the candidate ids of every item at the start of the metadata: their address depends on the shape only
        let is_tree = plan.tree.is_some();
        let (tk, td) = plan.tree.unwrap_or((0, 0));
        self.use_cands = !is_tree && self.bin_head.is_none() && self.cand_cap > 0 && plan.k > 0 && plan.cands.len() == n_items && plan.cands.iter().all(|c| !c.is_empty());
        let cand_at = if self.use_cands { alloc(n_items * self.cand_cap, 4) } else { 0 };
        let n_chain = if is_tree { td } else { plan.k };
        if is_tree {
            fwds.push(layout((0..n_items).map(|i| (i, 1)).collect(), &mut alloc));
            for _ in 1..td {
                fwds.push(layout((0..n_items * tk).map(|r| (r / tk, 1)).collect(), &mut alloc));
            }
        } else if plan.k > 0 {
            fwds.push(layout((0..n_items).map(|i| (i, 1)).collect(), &mut alloc));
            for _ in 1..plan.k {
                fwds.push(layout((0..n_items).map(|i| (i, 1)).collect(), &mut alloc));
            }
        }
        let mut cur: Vec<(usize, usize)> = Vec::new();
        let mut cur_rows = 0;
        let mut kv_start: Vec<Vec<usize>> = Vec::new();
        let mut starts: Vec<usize> = Vec::new();
        for (i, it) in plan.items.iter().enumerate() {
            let end_kv = if n_chain > 0 { it.tokens.len().saturating_sub(1) } else { it.tokens.len() };
            let mut r = it.tokens.len().saturating_sub(w).min(end_kv);
            while r < end_kv {
                let take = (end_kv - r).min(ROWS - cur_rows);
                cur.push((i, take));
                starts.push(r);
                cur_rows += take;
                r += take;
                if cur_rows == ROWS {
                    fwds.push(layout(std::mem::take(&mut cur), &mut alloc));
                    kv_start.push(std::mem::take(&mut starts));
                    cur_rows = 0;
                }
            }
        }
        if cur_rows > 0 {
            fwds.push(layout(std::mem::take(&mut cur), &mut alloc));
            kv_start.push(std::mem::take(&mut starts));
        }
        if off > self.meta.bytes() {
            bail!("MTP metadata of {off} bytes exceeds the staging buffer");
        }
        if self.use_cands {
            // this rank's share: the ids of its vocabulary shard, as row numbers of its head, padded with -1
            let (r, shard, cap) = (model.tp.rank, model.dims.vocab, self.cand_cap);
            let mut ids = vec![-1i32; n_items * cap];
            for (i, c) in plan.cands.iter().enumerate() {
                let (lo, hi) = (c.partition_point(|&t| (t as usize) < r * shard), c.partition_point(|&t| (t as usize) < (r + 1) * shard));
                for (d, &t) in ids[i * cap..(i + 1) * cap].iter_mut().zip(&c[lo..hi]) {
                    *d = t - (r * shard) as i32;
                }
            }
            self.put(cand_at, &ids);
        }
        let slot_base = self.tree.as_ref().map_or(0, |t| t.slot_base);
        let max_td = self.tree_shape.1;
        let mut max_kvl = 0usize;
        for (f, fwd) in fwds.iter().enumerate() {
            let (mut pos, mut ring_pos, mut loc, mut tok, mut row_owner, mut req, mut kvl) =
                (vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
            for (si, &(i, len)) in fwd.spans.iter().enumerate() {
                let it = &plan.items[i];
                let history = it.history_offset()?;
                let end = it.pos0 + it.tokens.len();
                if is_tree && f >= 1 && f < n_chain {
                    // Tree frontier step j = f (1..td-1): write K/V + DSA keys to scratch slot, attend to
                    // frozen committed window [0..committed_kvl) plus `j` ancestor tail slots.
                    let (j, lane) = (f, si % tk);
                    let committed_kvl = history + it.tokens.len();
                    pos.push((end + j - 1) as i64);
                    ring_pos.push(committed_kvl.saturating_sub(1) as i64);
                    loc.push((slot_base + (i * max_td + j - 1) * tk + lane) as i64);
                    row_owner.push(it.row as i32);
                    req.push(it.row as i32);
                    kvl.push((committed_kvl + j) as i32);
                    max_kvl = max_kvl.max(committed_kvl.min(w));
                    continue;
                }
                let first = if f < n_chain {
                    if f == 0 {
                        let r0 = it.tokens.len() - 1;
                        let t = it.tokens[r0];
                        tok.push(if crate::mm::is_image_key(t) { 0 } else { t });
                        it.pos0 + r0
                    } else {
                        // chain step j = f: the row at the position after the extend's last, plus j - 1
                        end + (f - 1)
                    }
                } else {
                    let r0 = kv_start[f - n_chain][si];
                    tok.extend(it.tokens[r0..r0 + len].iter().map(|&t| if crate::mm::is_image_key(t) { 0 } else { t }));
                    it.pos0 + r0
                };
                let offset = history + (first - it.pos0);
                for j in 0..len {
                    pos.push((first + j) as i64);
                    ring_pos.push((offset + j) as i64);
                    loc.push((it.row * self.ring_len + (offset + j) % self.ring_len) as i64);
                    row_owner.push(it.row as i32);
                }
                req.push(it.row as i32);
                let end_kvl = offset + len;
                kvl.push(end_kvl as i32);
                if f < n_chain {
                    max_kvl = max_kvl.max(end_kvl.min(w));
                }
            }
            self.put(fwd.pos, &pos);
            self.put(fwd.ring_pos, &ring_pos);
            self.put(fwd.loc, &loc);
            self.put(fwd.tok, &tok);
            self.put(fwd.row_owner, &row_owner);
            self.put(fwd.req, &req);
            self.put(fwd.kvl, &kvl);
        }
        unsafe { self.staging.upload_regions(&self.meta, [(0, off)], &model.stream) }?;
        let ev = match self.meta_copied.take() {
            Some(e) => e,
            None => crate::gpu::Event::new()?,
        };
        check(unsafe { sys::cudaEventRecord(ev.0, model.stream.0) }, "MTP meta copy event")?;
        self.meta_copied = Some(ev);
        let sparse = matches!(&self.body, Body::Mistral(ms) if max_kvl > ms.idx_topk);
        Ok((fwds, n_chain, kv_start, sparse))
    }

    /// Extend over `plan.items` (the last target step's rows, their final hidden states captured by `model`), then draft
    /// `plan.k` tokens after each item. Returns the drafts per item.
    pub fn run(&mut self, model: &Model, plan: &DraftPlan) -> Result<Vec<Vec<i64>>> {
        let n_items = plan.items.len();
        if n_items == 0 {
            return Ok(Vec::new());
        }
        if n_items > self.max_items || plan.k > MAX_CHAIN || plan.tree.is_some() {
            bail!("MTP draft of {n_items} items x {} tokens (max {} x {MAX_CHAIN}, chains only)", plan.k, self.max_items);
        }
        let (fwds, n_chain, kv_start, sparse) = self.prepare(model, plan)?;
        let s = &model.stream;
        let dump = std::env::var_os("BLAZE_MTP_DUMP").filter(|_| !self.dumped && model.tp.rank == 0 && matches!(self.body, Body::Dense(_)));
        // When drafting with a single small kv_only batch (the common decode-verify case: 1..3 accepted tokens),
        // fuse extend_kv_only into the same CUDA graph as layer+chain to eliminate ~15 eager kernel launches per step.
        let has_mm_kv = plan.items.iter().any(|it| it.mm.is_some());
        let fused_kv = if plan.k > 0 && dump.is_none() && !has_mm_kv && fwds.len() == n_chain + 1 {
            let n_kv: usize = fwds[n_chain].spans.iter().map(|sp| sp.1).sum();
            if n_kv > 0 && n_kv <= 16 && 16 + n_items <= ROWS { n_kv } else { 0 }
        } else {
            0
        };
        if fused_kv > 0 {
            let wd = self.width();
            let aux = model.aux.as_ref().ok_or_else(|| anyhow!("MTP without captured hidden states"))?;
            let copy_all = || -> Result<()> {
                let mut row = 0;
                for (si, &(i, len)) in fwds[n_chain].spans.iter().enumerate() {
                    let a: *const u16 = aux.at((plan.items[i].aux_row + kv_start[0][si]) * wd);
                    check(unsafe { sys::cudaMemcpyAsync(self.hid.at::<u16>(row * wd).cast(), a.cast(), len * wd * 2, sys::MEMCPY_D2D, s.0) }, "MTP extend hidden")?;
                    row += len;
                }
                for (i, it) in plan.items.iter().enumerate() {
                    let a: *const u16 = aux.at((it.aux_row + it.tokens.len() - 1) * wd);
                    check(unsafe { sys::cudaMemcpyAsync(self.hid.at::<u16>((16 + i) * wd).cast(), a.cast(), wd * 2, sys::MEMCPY_D2D, s.0) }, "MTP last hidden")?;
                }
                Ok(())
            };
            if let Err(error) = copy_all() {
                let _ = s.sync();
                return Err(error);
            }
            let key = (plan.k, n_items, self.use_cands, fused_kv, sparse);
        let enqueue = self.graphs.launch(key, &model.stream, || {
            self.extend_kv_only_from_hid(model, &fwds[n_chain], fused_kv, &[])?;
            check(
                unsafe {
                    sys::cudaMemcpyAsync(self.hid.ptr(), self.hid.at::<u16>(16 * wd).cast(), n_items * wd * 2, sys::MEMCPY_D2D, s.0)
                },
                "MTP stage last hidden",
            )?;
            let last_tok: *const i64 = self.meta.at::<u8>(fwds[0].tok).cast();
            self.layer(model, &fwds[0], last_tok, sparse, None)?;
            for i in 0..n_items {
                self.keep_last(i, i, s)?;
            }
            self.chain(model, n_items, &fwds[1..n_chain], sparse)
        });
            if let Err(error) = enqueue {
                let _ = s.sync();
                return Err(error);
            }
            let rec = self.readback.read(&self.record, plan.k * n_items, s)?;
            return Ok((0..n_items).map(|i| (0..plan.k).map(|j| rec[j * n_items + i]).collect()).collect());
        }
        // Fill KV ring entries for non-final extend rows with KV-only projection (skipping Q, attention, o_proj, MoE, mixer).
        if let Err(error) = self.extend_kv_only(model, plan, &fwds[n_chain..], &kv_start) {
            let _ = s.sync();
            return Err(error);
        }
        if plan.k == 0 {
            // Only sync when multimodal host image embeddings were copied asynchronously from `plan`;
            // otherwise `extend_kv_only` pipelines seamlessly with the next target step on `model.stream`.
            if has_mm_kv {
                s.sync()?;
            }
            return Ok(vec![Vec::new(); n_items]);
        }
        let copy_last_hid = || -> Result<()> {
            let wd = self.width();
            let aux = model.aux.as_ref().ok_or_else(|| anyhow!("MTP without captured hidden states"))?;
            for (i, it) in plan.items.iter().enumerate() {
                let a: *const u16 = aux.at((it.aux_row + it.tokens.len() - 1) * wd);
                check(unsafe { sys::cudaMemcpyAsync(self.hid.at::<u16>(i * wd).cast(), a.cast(), wd * 2, sys::MEMCPY_D2D, s.0) }, "MTP last hidden")?;
            }
            Ok(())
        };
        if let Err(error) = copy_last_hid() {
            let _ = s.sync();
            return Err(error);
        }
        if let Some(dir) = dump {
            self.dumped = true;
            let last_tok: *const i64 = self.meta.at::<u8>(fwds[0].tok).cast();
            self.layer(model, &fwds[0], last_tok, sparse, None)?;
            for i in 0..n_items {
                self.keep_last(i, i, s)?;
            }
            return self.run_dump(model, plan, &fwds[1..n_chain], Path::new(&dir));
        }
        let key = (plan.k, n_items, self.use_cands, 0, sparse);
        let enqueue = self.graphs.launch(key, &model.stream, || {
            let last_tok: *const i64 = self.meta.at::<u8>(fwds[0].tok).cast();
            self.layer(model, &fwds[0], last_tok, sparse, None)?;
            for i in 0..n_items {
                self.keep_last(i, i, s)?;
            }
            self.chain(model, n_items, &fwds[1..n_chain], sparse)
        });
        if let Err(error) = enqueue {
            let _ = s.sync();
            return Err(error);
        }
        let rec = self.readback.read(&self.record, plan.k * n_items, s)?;
        Ok((0..n_items).map(|i| (0..plan.k).map(|j| rec[j * n_items + i]).collect()).collect())
    }

    /// Extend over `plan.items`, then grow a draft tree of `plan.tree` = (K, D) after each item via one CUDA graph
    /// per shape and a single host sync at the end. Works across all MTP bodies (Dense, Hyper, Mistral) and heads
    /// (Binary, Full, Cands).
    pub fn run_tree(&mut self, model: &Model, plan: &DraftPlan) -> Result<Vec<DraftTree>> {
        let n_items = plan.items.len();
        let Some((tk, td)) = plan.tree else { bail!("MTP tree draft without a tree shape") };
        if n_items == 0 {
            return Ok(Vec::new());
        }
        if n_items > self.max_items || tk != self.tree_shape.0 || td < 2 || td > self.tree_shape.1 {
            bail!("MTP tree draft of {n_items} items, shape {:?} (buffers: {} items, shape {:?})", (tk, td), self.max_items, self.tree_shape);
        }
        anyhow::ensure!(plan.items.iter().all(|it| !it.tokens.is_empty()), "MTP tree draft requires non-empty item tokens");
        let (fwds, n_steps, kv_start, sparse) = self.prepare(model, plan)?;
        let s = &model.stream;
        let has_mm_kv = plan.items.iter().any(|it| it.mm.is_some());
        let fused_kv = if !has_mm_kv && fwds.len() == n_steps + 1 {
            let n_kv: usize = fwds[n_steps].spans.iter().map(|sp| sp.1).sum();
            if n_kv > 0 && n_kv <= 16 && 16 + n_items <= ROWS { n_kv } else { 0 }
        } else {
            0
        };
        let wd = self.width();
        let aux = model.aux.as_ref().ok_or_else(|| anyhow!("MTP without captured hidden states"))?;
        if fused_kv > 0 {
            let copy_all = || -> Result<()> {
                let mut row = 0;
                for (si, &(i, len)) in fwds[n_steps].spans.iter().enumerate() {
                    let a: *const u16 = aux.at((plan.items[i].aux_row + kv_start[0][si]) * wd);
                    check(unsafe { sys::cudaMemcpyAsync(self.hid.at::<u16>(row * wd).cast(), a.cast(), len * wd * 2, sys::MEMCPY_D2D, s.0) }, "MTP tree extend hidden")?;
                    row += len;
                }
                for (i, it) in plan.items.iter().enumerate() {
                    let a: *const u16 = aux.at((it.aux_row + it.tokens.len() - 1) * wd);
                    check(unsafe { sys::cudaMemcpyAsync(self.hid.at::<u16>((16 + i) * wd).cast(), a.cast(), wd * 2, sys::MEMCPY_D2D, s.0) }, "MTP tree last hidden")?;
                }
                Ok(())
            };
            if let Err(error) = copy_all() {
                let _ = s.sync();
                return Err(error);
            }
            let key = (tk, td, n_items, self.use_cands, fused_kv, sparse);
            let enqueue = self.tree_graphs.launch(key, s, || {
                self.extend_kv_only_from_hid(model, &fwds[n_steps], fused_kv, &[])?;
                check(
                    unsafe { sys::cudaMemcpyAsync(self.hid.ptr(), self.hid.at::<u16>(16 * wd).cast(), n_items * wd * 2, sys::MEMCPY_D2D, s.0) },
                    "MTP tree stage last hidden",
                )?;
                let last_tok: *const i64 = self.meta.at::<u8>(fwds[0].tok).cast();
                self.layer(model, &fwds[0], last_tok, sparse, None)?;
                for i in 0..n_items {
                    self.keep_last(i, i, s)?;
                }
                self.grow(model, n_items, &fwds[1..n_steps], sparse)
            });
            if let Err(error) = enqueue {
                let _ = s.sync();
                return Err(error);
            }
        } else {
            if let Err(error) = self.extend_kv_only(model, plan, &fwds[n_steps..], &kv_start) {
                let _ = s.sync();
                return Err(error);
            }
            let copy_last = || -> Result<()> {
                for (i, it) in plan.items.iter().enumerate() {
                    let a: *const u16 = aux.at((it.aux_row + it.tokens.len() - 1) * wd);
                    check(unsafe { sys::cudaMemcpyAsync(self.hid.at::<u16>(i * wd).cast(), a.cast(), wd * 2, sys::MEMCPY_D2D, s.0) }, "MTP tree last hidden")?;
                }
                Ok(())
            };
            if let Err(error) = copy_last() {
                let _ = s.sync();
                return Err(error);
            }
            let key = (tk, td, n_items, self.use_cands, 0, sparse);
            let enqueue = self.tree_graphs.launch(key, s, || {
                let last_tok: *const i64 = self.meta.at::<u8>(fwds[0].tok).cast();
                self.layer(model, &fwds[0], last_tok, sparse, None)?;
                for i in 0..n_items {
                    self.keep_last(i, i, s)?;
                }
                self.grow(model, n_items, &fwds[1..n_steps], sparse)
            });
            if let Err(error) = enqueue {
                let _ = s.sync();
                return Err(error);
            }
        }
        s.sync()?;
        let t = self.tree.as_ref().unwrap();
        let (cap, used) = (t.cap, tk + (td - 1) * tk * tk);
        let scores: Vec<f32> = t.scores.download(n_items * cap)?;
        let tokens: Vec<i64> = t.tokens.download(n_items * cap)?;
        let parents: Vec<i32> = t.parents.download(n_items * cap)?;
        Ok((0..n_items)
            .map(|i| DraftTree {
                tokens: tokens[i * cap..i * cap + used].to_vec(),
                scores: scores[i * cap..i * cap + used].to_vec(),
                parents: parents[i * cap..i * cap + used].to_vec(),
                top_k: tk,
                depth: td,
            })
            .collect())
    }

    /// Capturable tree growth after the root extend layer: root top-K candidates, then `D - 1` frontier steps.
    fn grow(&self, model: &Model, items: usize, steps: &[Fwd], sparse: bool) -> Result<()> {
        let s = &model.stream;
        let wd = self.width();
        let t = self.tree.as_ref().unwrap();
        let (tk, max_td) = self.tree_shape;
        let dt = sys::blz_draft_tree {
            scores: t.scores.ptr(),
            tokens: t.tokens.ptr(),
            parents: t.parents.ptr(),
            front_scores: t.front_scores.ptr(),
            front_tokens: t.front_tokens.ptr(),
            front_node: t.front_node.ptr(),
            ancestors: t.ancestors.ptr(),
            slot_base: t.slot_base as i32,
            top_k: tk as i32,
            max_depth: max_td as i32,
            cap: t.cap as i32,
        };
        self.head_topk(model, self.last_normed.ptr(), items, tk, t.probs.ptr(), t.cand_tokens.ptr())?;
        let root_hid: *const u16 = match &self.body {
            Body::Dense(_) | Body::Mistral(_) => self.last_normed.ptr(),
            Body::Hyper(y) => y.last_streams.ptr(),
        };
        check(
            unsafe {
                sys::blz_tree_begin(dt, items as c_int, t.probs.ptr(), t.cand_tokens.ptr(), root_hid, wd as c_int,
                                    t.front_hidden.ptr(), s.0)
            },
            "MTP tree begin",
        )?;
        let rows = items * tk;
        let next_hid: *const u16 = match &self.body {
            Body::Dense(_) | Body::Mistral(_) => self.normed.ptr(),
            Body::Hyper(y) => y.streams.ptr(),
        };
        for (j, fwd) in steps.iter().enumerate() {
            let step = j + 1;
            check(
                unsafe { sys::cudaMemcpyAsync(self.hid.ptr(), t.front_hidden.ptr::<u8>().cast(), rows * wd * 2, sys::MEMCPY_D2D, s.0) },
                "MTP tree hidden",
            )?;
            self.layer(model, fwd, t.front_tokens.ptr(), sparse, Some(step))?;
            self.head_topk(model, self.normed.ptr(), rows, tk, t.probs.ptr(), t.cand_tokens.ptr())?;
            check(
                unsafe {
                    sys::blz_tree_step(dt, items as c_int, step as c_int, t.probs.ptr(), t.cand_tokens.ptr(), next_hid,
                                       wd as c_int, t.front_hidden.ptr(), s.0)
                },
                "MTP tree step",
            )?;
        }
        Ok(())
    }

    /// Top-K softmax probabilities and global token IDs for `rows` hidden vectors (single-rank tree drafting).
    fn head_topk(&self, model: &Model, input: *const u16, rows: usize, k: usize, probs: *mut f32, tokens: *mut i64) -> Result<()> {
        let (s, h) = (&model.stream, self.cfg.hidden);
        if let Some(bin) = &self.bin_head {
            return check(
                unsafe {
                    sys::blz_binary_lm_head_topk(
                        input, h as i64, rows as c_int, model.dims.vocab as c_int, h as c_int,
                        bin.bits.ptr(), bin.scales.ptr(), self.table.unwrap(), self.head_first as c_int,
                        bin.cands.ptr(), self.cand_logits.ptr(), k as c_int, probs, tokens, s.0,
                    )
                },
                "MTP binary lm_head topk",
            );
        }
        let head_rows = self.head_rows;
        match &self.head_lin {
            Some(l) => l.run(model.lin_ctx(), input, h, rows, self.logits.ptr(), head_rows, s)?,
            None => model.lm_head().run(model.lin_ctx(), input, h, rows, self.logits.ptr(), model.dims.vocab, s)?,
        }
        check(
            unsafe {
                sys::blz_bf16_softmax_topk(
                    self.logits.ptr(), head_rows as i64, rows as c_int, head_rows as c_int,
                    self.head_first as c_int, k as c_int, probs, tokens, s.0,
                )
            },
            "MTP full lm_head topk",
        )
    }

    /// BLAZE_MTP_DUMP=dir: the first drafting call of item 0 for the reference (scripts/ref_mtp.py): its tokens, first
    /// position and the target's final hidden states of its rows, the drafts, and the normed output of the draft after the
    /// extend and every chain step (the head's input), one file each.
    fn run_dump(&mut self, model: &Model, plan: &DraftPlan, steps: &[Fwd], dir: &Path) -> Result<Vec<Vec<i64>>> {
        let (h, s, n_items, k) = (self.cfg.hidden, &model.stream, plan.items.len(), plan.k);
        std::fs::create_dir_all(dir)?;
        let it = &plan.items[0];
        let aux = model.aux.as_ref().ok_or_else(|| anyhow!("no captured hidden states"))?;
        let all: Vec<u16> = aux.download((it.aux_row + it.tokens.len()) * h)?;
        let bytes = |v: &[u16]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        std::fs::write(dir.join("hidden.bin"), bytes(&all[it.aux_row * h..]))?;
        // eager chain with the head input kept after every step
        self.head(model, n_items, 0)?;
        s.sync()?;
        let mut normed = vec![self.last_normed.download::<u16>(n_items * h)?[..h].to_vec()];
        for (j, fwd) in steps.iter().enumerate() {
            self.next_hidden(n_items, s)?;
            self.layer(model, fwd, self.tok.ptr(), false, None)?;
            for i in 0..n_items {
                self.keep_last(i, i, s)?;
            }
            self.head(model, n_items, j + 1)?;
            s.sync()?;
            normed.push(self.last_normed.download::<u16>(n_items * h)?[..h].to_vec());
        }
        let rec: Vec<i64> = self.record.download(k * n_items)?;
        let drafts: Vec<Vec<i64>> = (0..n_items).map(|i| (0..k).map(|j| rec[j * n_items + i]).collect()).collect();
        for (j, v) in normed.iter().enumerate() {
            std::fs::write(dir.join(format!("normed_{j}.bin")), bytes(v))?;
        }
        let meta = serde_json::json!({"tokens": it.tokens, "pos0": it.pos0, "drafts": drafts[0], "hidden": h, "window": self.cfg.window});
        std::fs::write(dir.join("meta.json"), meta.to_string())?;
        eprintln!("blaze: MTP dump of {} rows and {k} drafts in {}", it.tokens.len(), dir.display());
        Ok(drafts)
    }

    fn overlay_image_embeds(emb: &DevBuf, segs: &[crate::mm::ImgSeg], n: usize, h: usize, s: &Stream) -> Result<()> {
        for seg in segs {
            if (seg.row0 + seg.count) * h > seg.emb.len() || seg.at + seg.count > n {
                bail!("MTP image rows {}..{} do not fit their embedding or step", seg.row0, seg.row0 + seg.count);
            }
            check(
                unsafe {
                    sys::cudaMemcpyAsync(
                        emb.at::<u16>(seg.at * h).cast(),
                        seg.emb.as_ptr().add(seg.row0 * h).cast(),
                        seg.count * h * 2,
                        sys::MEMCPY_H2D,
                        s.0,
                    )
                },
                "MTP image embeddings",
            )?;
        }
        Ok(())
    }

    /// Populate KV cache slots for context rows that are never read by the current step's query row(s),
    /// skipping Q/attention/o_proj/MoE/shared/mixer completely.
    fn extend_kv_only(&self, model: &Model, plan: &DraftPlan, fwds: &[Fwd], kv_start: &[Vec<usize>]) -> Result<()> {
        if fwds.is_empty() {
            return Ok(());
        }
        let (wd, s) = (self.width(), &model.stream);
        let aux = model.aux.as_ref().ok_or_else(|| anyhow!("MTP without captured hidden states"))?;
        for (f, fwd) in fwds.iter().enumerate() {
            let mut row = 0;
            let mut segs = Vec::new();
            for (si, &(i, len)) in fwd.spans.iter().enumerate() {
                let it = &plan.items[i];
                let r0 = kv_start[f][si];
                let a: *const u16 = aux.at((it.aux_row + r0) * wd);
                check(unsafe { sys::cudaMemcpyAsync(self.hid.at::<u16>(row * wd).cast(), a.cast(), len * wd * 2, sys::MEMCPY_D2D, s.0) }, "MTP extend hidden")?;
                if let Some(mm) = &it.mm {
                    segs.extend(mm.segments(it.pos0 + r0 + 1, len, row));
                }
                row += len;
            }
            let n: usize = fwd.spans.iter().map(|s| s.1).sum();
            self.extend_kv_only_from_hid(model, fwd, n, &segs)?;
        }
        Ok(())
    }

    fn round_mx(x: *mut u16, n: usize, s: &Stream) -> Result<()> {
        check(unsafe { sys::blz_round_mxfp8(x, i32::try_from(n)?, s.0) }, "MTP MXFP8 activation")
    }

    /// Mistral5 MTP input fusion: `hin = mtp_linear(round_mx(cat(norm_e(embed(tok)), norm_h(hid))))`,
    /// sharded across TP ranks per `_shard_eagle_inputs`.
    fn mistral_fuse(&self, model: &Model, ms: &Mistral, tok: *const i64, n: usize, segs: &[crate::mm::ImgSeg]) -> Result<()> {
        let (c, s, lin) = (&self.cfg, &model.stream, model.lin_ctx());
        let h = c.hidden;
        let (rank, world) = (model.tp.rank, model.tp.world);
        if world == 1 {
            check(
                unsafe { sys::blz_embed_gather(tok, n as i64, model.embed_table().dev_ptr(), c.vocab as i64, (h * 2) as i64, ms.emb.ptr(), s.0) },
                "MTP embed",
            )?;
            Self::overlay_image_embeds(&ms.emb, segs, n, h, s)?;
            check(
                unsafe { sys::blz_rmsnorm_ld(ms.emb.ptr(), h as i64, ms.pre_emb.ptr(), c.eps, n as c_int, h as c_int, ms.cat.ptr(), (2 * h) as i64, s.0) },
                "MTP norm_e",
            )?;
            check(
                unsafe { sys::blz_rmsnorm_ld(self.hid.ptr(), h as i64, ms.pre_hid.ptr(), c.eps, n as c_int, h as c_int, ms.cat.at::<u16>(h), (2 * h) as i64, s.0) },
                "MTP norm_h",
            )?;
            Self::round_mx(ms.cat.ptr(), n * 2 * h, s)?;
            ms.fc.run(lin, ms.cat.ptr(), 2 * h, n, ms.hin.ptr(), h, s)?;
        } else if world == 2 {
            // Rank 0 projects norm_e(embed); rank 1 projects norm_h(hid); one all-reduce sums them.
            if rank == 0 {
                check(
                    unsafe { sys::blz_embed_gather(tok, n as i64, model.embed_table().dev_ptr(), c.vocab as i64, (h * 2) as i64, ms.emb.ptr(), s.0) },
                    "MTP embed",
                )?;
                Self::overlay_image_embeds(&ms.emb, segs, n, h, s)?;
                check(
                    unsafe { sys::blz_rmsnorm(ms.emb.ptr(), null_mut(), ms.pre_emb.ptr(), c.eps, n as c_int, h as c_int, 0, ms.attn_in.ptr(), s.0) },
                    "MTP norm_e",
                )?;
            } else {
                check(
                    unsafe { sys::blz_rmsnorm(self.hid.ptr(), null_mut(), ms.pre_hid.ptr(), c.eps, n as c_int, h as c_int, 0, ms.attn_in.ptr(), s.0) },
                    "MTP norm_h",
                )?;
            }
            Self::round_mx(ms.attn_in.ptr(), n * h, s)?;
            ms.fc.run(lin, ms.attn_in.ptr(), h, n, ms.hin.ptr(), h, s)?;
            self.collective.sum_bf16(ms.hin.ptr(), n * h, s)?;
        } else {
            check(
                unsafe { sys::blz_embed_gather(tok, n as i64, model.embed_table().dev_ptr(), c.vocab as i64, (h * 2) as i64, ms.emb.ptr(), s.0) },
                "MTP embed",
            )?;
            Self::overlay_image_embeds(&ms.emb, segs, n, h, s)?;
            check(
                unsafe { sys::blz_rmsnorm_ld(ms.emb.ptr(), h as i64, ms.pre_emb.ptr(), c.eps, n as c_int, h as c_int, ms.cat.ptr(), (2 * h) as i64, s.0) },
                "MTP norm_e",
            )?;
            check(
                unsafe { sys::blz_rmsnorm_ld(self.hid.ptr(), h as i64, ms.pre_hid.ptr(), c.eps, n as c_int, h as c_int, ms.cat.at::<u16>(h), (2 * h) as i64, s.0) },
                "MTP norm_h",
            )?;
            Self::round_mx(ms.cat.ptr(), n * 2 * h, s)?;
            let slice = 2 * h / world;
            ms.fc.run(lin, ms.cat.at::<u16>(rank * slice), 2 * h, n, ms.hin.ptr(), h, s)?;
            self.collective.sum_bf16(ms.hin.ptr(), n * h, s)?;
        }
        Ok(())
    }

    fn mistral_dsa_store(&self, model: &Model, ms: &Mistral, x: *const u16, loc: *const i64, n: usize) -> Result<()> {
        let (s, h, lin) = (&model.stream, self.cfg.hidden, model.lin_ctx());
        ms.idx_wk.run(lin, x, h, n, ms.idx_key.ptr(), DSA_DIM, s)?;
        check(
            unsafe {
                sys::blz_vis_layernorm(ms.idx_key.ptr(), ms.idx_k_norm[0].ptr(), ms.idx_k_norm[1].ptr(), ms.idx_eps, n as i32, DSA_DIM as i32, ms.idx_key.ptr(), s.0)
            },
            "MTP DSA k_norm",
        )?;
        check(
            unsafe { sys::blz_dsa_store(ms.idx_key.ptr(), ms.idx_keys.ptr(), ms.idx_scales.ptr(), loc, n as i32, s.0) },
            "MTP DSA store",
        )
    }

    /// Run KV-only projection for `n` rows already copied into `self.hid[0..n]` (CUDA-graph capturable when `segs` is empty).
    fn extend_kv_only_from_hid(&self, model: &Model, fwd: &Fwd, n: usize, segs: &[crate::mm::ImgSeg]) -> Result<()> {
        let (c, s, lin) = (&self.cfg, &model.stream, model.lin_ctx());
        let (h, hd) = (c.hidden, c.head_dim);
        let tok: *const i64 = self.meta.at::<u8>(fwd.tok).cast();
        let pos: *const i64 = self.meta.at::<u8>(fwd.pos).cast();
        let loc: *const i64 = self.meta.at::<u8>(fwd.loc).cast();
        if let Body::Mistral(ms) = &self.body {
            self.mistral_fuse(model, ms, tok, n, segs)?;
            check(
                unsafe { sys::blz_rmsnorm(ms.hin.ptr(), null_mut(), ms.attn_norm.ptr(), c.eps, n as c_int, h as c_int, 0, ms.attn_in.ptr(), s.0) },
                "MTP attn norm",
            )?;
            self.mistral_dsa_store(model, ms, ms.attn_in.ptr(), loc, n)?;
            Self::round_mx(ms.attn_in.ptr(), n * h, s)?;
            let kvd = self.kv_heads * hd;
            let ld = 2 * kvd;
            self.kv_proj.run(lin, ms.attn_in.ptr(), h, n, self.qkv_out.ptr(), ld, s)?;
            let k: *const u16 = self.qkv_out.ptr();
            let v: *const u16 = self.qkv_out.at(kvd);
            let slots = sys::blz_index_ptr { ptr: loc.cast(), kind: sys::BLZ_I64 };
            return unsafe {
                kv::store(self.kv_dtype, [k, v], ld, slots, n, self.kv_heads, hd, self.kv_pool.each_ref().map(DevBuf::ptr), self.one.ptr(), s)
            };
        }
        let x_in: *const u16 = match &self.body {
            Body::Hyper(y) => {
                let hw = y.count * h;
                check(unsafe { sys::blz_embed_gather(tok, n as i64, model.embed_table().dev_ptr(), c.vocab as i64, (h * 2) as i64, y.emb.ptr(), s.0) }, "MTP embed")?;
                Self::overlay_image_embeds(&y.emb, segs, n, h, s)?;
                check(unsafe { sys::blz_rmsnorm_ld_zc(y.emb.ptr(), h as i64, y.pre_emb.ptr(), c.eps, n as c_int, h as c_int, y.block.ptr(), h as i64, s.0) }, "MTP embedding norm")?;
                y.fc_emb.run(lin, y.block.ptr(), h, n, y.eproj.ptr(), h, s)?;
                check(unsafe { sys::blz_rmsnorm_ld_zc(self.hid.ptr(), hw as i64, y.pre_hid.ptr(), c.eps, n as c_int, hw as c_int, y.hnorm.ptr(), hw as i64, s.0) }, "MTP hidden norm")?;
                y.fc_hid.run(lin, y.hnorm.ptr(), h, n * y.count, y.hproj.ptr(), h, s)?;
                check(unsafe { sys::blz_hc_widen(y.eproj.ptr(), n as c_int, y.count as c_int, h as c_int, y.streams.ptr(), s.0) }, "MTP widen")?;
                check(unsafe { sys::blz_add(y.streams.ptr(), y.hproj.ptr(), (n * hw) as i64, y.streams.ptr(), s.0) }, "MTP fusion")?;
                self.hc_mix(y, &y.attn_hc, n, y.block.ptr(), s)?;
                y.block.ptr()
            }
            Body::Dense(d) => {
                check(unsafe { sys::blz_embed_gather(tok, n as i64, model.embed_table().dev_ptr(), c.vocab as i64, (h * 2) as i64, d.emb.ptr(), s.0) }, "MTP embed")?;
                Self::overlay_image_embeds(&d.emb, segs, n, h, s)?;
                check(unsafe { sys::blz_rmsnorm_ld_zc(d.emb.ptr(), h as i64, d.pre_emb.ptr(), c.eps, n as c_int, h as c_int, d.cat.ptr(), (2 * h) as i64, s.0) }, "MTP embedding norm")?;
                check(unsafe { sys::blz_rmsnorm_ld_zc(self.hid.ptr(), h as i64, d.pre_hid.ptr(), c.eps, n as c_int, h as c_int, d.cat.at::<u16>(h), (2 * h) as i64, s.0) }, "MTP hidden norm")?;
                d.fc.run(lin, d.cat.ptr(), 2 * h, n, d.hin.ptr(), h, s)?;
                check(unsafe { sys::blz_rmsnorm(d.hin.ptr(), null_mut(), d.input_ln.ptr(), c.eps, n as c_int, h as c_int, 1, d.normed1.ptr(), s.0) }, "MTP input norm")?;
                d.normed1.ptr()
            }
            Body::Mistral(_) => unreachable!(),
        };
        let kvd = self.kv_heads * hd;
        let ld = 2 * kvd;
        let (inv_freq, rope_scale) = model.rope_tables();
        self.kv_proj.run(lin, x_in, h, n, self.qkv_out.ptr(), ld, s)?;
        let k: *mut u16 = self.qkv_out.ptr();
        let v: *const u16 = self.qkv_out.at(kvd);
        check(
            unsafe {
                sys::blz_attn_prep(k, ld as i64, k, ld as i64, pos, std::ptr::null(), self.k_norm.as_ref().unwrap().ptr(), c.eps, 1, n as c_int,
                                   0, self.kv_heads as c_int, hd as c_int, c.rotary_dim as c_int, inv_freq, rope_scale,
                                   null_mut(), null_mut(), s.0)
            },
            "MTP kv prep",
        )?;
        let slots = sys::blz_index_ptr { ptr: loc.cast(), kind: sys::BLZ_I64 };
        unsafe {
            kv::store(self.kv_dtype, [k.cast_const(), v], ld, slots, n, self.kv_heads, hd, self.kv_pool.each_ref().map(DevBuf::ptr), self.one.ptr(), s)
        }
    }

    /// The head on the extend's last rows, then every chain step: the previous row's output and the token just picked
    /// through the layer, the head again.
    fn chain(&self, model: &Model, items: usize, steps: &[Fwd], sparse: bool) -> Result<()> {
        let s = &model.stream;
        self.head(model, items, 0)?;
        for (j, fwd) in steps.iter().enumerate() {
            self.next_hidden(items, s)?;
            self.layer(model, fwd, self.tok.ptr(), sparse, None)?;
            for i in 0..items {
                self.keep_last(i, i, s)?;
            }
            self.head(model, items, j + 1)?;
        }
        Ok(())
    }

    /// Row `r` of the forward's head input becomes item `i`'s, its output (the normed row, or the streams) the item's
    /// next hidden input.
    fn keep_last(&self, i: usize, r: usize, s: &crate::gpu::Stream) -> Result<()> {
        let h = self.cfg.hidden;
        check(
            unsafe { sys::cudaMemcpyAsync(self.last_normed.at::<u16>(i * h).cast(), self.normed.at::<u16>(r * h).cast(), h * 2, sys::MEMCPY_D2D, s.0) },
            "MTP keep",
        )?;
        if let Body::Hyper(y) = &self.body {
            let hw = y.count * h;
            check(
                unsafe { sys::cudaMemcpyAsync(y.last_streams.at::<u16>(i * hw).cast(), y.streams.at::<u16>(r * hw).cast(), hw * 2, sys::MEMCPY_D2D, s.0) },
                "MTP keep streams",
            )?;
        }
        Ok(())
    }

    /// The hidden inputs of a chain step: every item's kept output.
    fn next_hidden(&self, items: usize, s: &crate::gpu::Stream) -> Result<()> {
        let (src, wd) = match &self.body {
            Body::Dense(_) | Body::Mistral(_) => (self.last_normed.ptr::<u16>(), self.cfg.hidden),
            Body::Hyper(y) => (y.last_streams.ptr::<u16>(), y.count * self.cfg.hidden),
        };
        check(unsafe { sys::cudaMemcpyAsync(self.hid.ptr(), src.cast_const().cast(), items * wd * 2, sys::MEMCPY_D2D, s.0) }, "MTP chain hidden")
    }

    /// The draft layer over the forward's rows: hidden inputs in `hid`, tokens at `tok`; every row's head input in
    /// `normed` (and its streams in the hyper body's `streams`). When `tree_step` is `Some(j)`, rows are depth-`j`
    /// frontier lanes attending to their committed window plus `j` tree ancestor tail slots.
    fn layer(&self, model: &Model, fwd: &Fwd, tok: *const i64, sparse: bool, tree_step: Option<usize>) -> Result<()> {
        match &self.body {
            Body::Dense(d) => self.layer_dense(model, d, fwd, tok, tree_step),
            Body::Hyper(y) => self.layer_hyper(model, y, fwd, tok, tree_step),
            Body::Mistral(ms) => self.layer_mistral(model, ms, fwd, tok, sparse, tree_step),
        }
    }

    fn layer_mistral(&self, model: &Model, ms: &Mistral, fwd: &Fwd, tok: *const i64, sparse: bool, tree_step: Option<usize>) -> Result<()> {
        let (c, s, lin) = (&self.cfg, &model.stream, model.lin_ctx());
        let h = c.hidden;
        let n: usize = fwd.spans.iter().map(|s| s.1).sum();
        // 1. x = mtp_linear(cat(norm_e(embed(tok)), norm_h(hid)))
        self.mistral_fuse(model, ms, tok, n, &[])?;
        // 2. Launch shortcut-routed MoE BEFORE attention (reads pre-attention `hin`), overlapping CPU/GPU1 experts
        //    with DSA + attention + shared expert.
        let mut split_moe = false;
        if let Some(moe_layer) = ms.moe_layer {
            check(
                unsafe { sys::blz_rmsnorm(ms.hin.ptr(), null_mut(), ms.shortcut_norm.ptr(), c.eps, n as c_int, h as c_int, 0, ms.routed_in.ptr(), s.0) },
                "MTP shortcut norm",
            )?;
            check(
                unsafe {
                    sys::blz_gemm_bf16_f32(
                        lin.gemm, ms.routed_in.ptr(), h as i64, ms.gate.bf16_rows().context("expected BF16 MTP router")?,
                        ms.router.ptr(), ms.experts as i64, n as i32, ms.experts as i32, h as i32, s.0,
                    )
                },
                "MTP router logits",
            )?;
            check(
                unsafe {
                    sys::blz_router_sigmoid_topk(
                        ms.router.ptr(), ms.router_bias.ptr(), n as i32, ms.experts as i32, ms.top_k as i32,
                        ms.routed_scale, ms.ids.ptr(), ms.weights.ptr(), s.0,
                    )
                },
                "MTP sigmoid routing",
            )?;
            ms.routed_down.run(lin, ms.routed_in.ptr(), h, n, ms.latent_in.ptr(), ms.latent, s)?;
            Self::round_mx(ms.latent_in.ptr(), n * ms.latent, s)?;
            split_moe = model.moe_can_split_narrow(n);
            if split_moe {
                model.moe_forward_begin(moe_layer, ms.latent_in.ptr(), n, ms.ids.ptr(), ms.weights.ptr())?;
            } else {
                model.moe_forward(moe_layer, ms.latent_in.ptr(), n, ms.ids.ptr(), ms.weights.ptr(), ms.moe_out.ptr())?;
            }
        }
        // 3. Attention: attention_norm(hin) -> DSA indexer + plain MQA (NVFP4 4over6 KV) -> o_out
        check(
            unsafe { sys::blz_rmsnorm(ms.hin.ptr(), null_mut(), ms.attn_norm.ptr(), c.eps, n as c_int, h as c_int, 0, ms.attn_in.ptr(), s.0) },
            "MTP attn norm",
        )?;
        self.attention_mistral(model, ms, fwd, sparse, tree_step)?;
        // 4. hin += all_reduce(o_out); ffn_in = ffn_norm(hin)
        self.collective.sum_rmsnorm(self.o_out.ptr(), ms.hin.ptr(), ms.ffn_norm.ptr(), c.eps, n, h, false, ms.ffn_in.ptr(), s)?;
        // 5. Shared expert: w2(round_mx(clamped_relu2(w1(round_mx(ffn_in)))))
        Self::round_mx(ms.ffn_in.ptr(), n * h, s)?;
        ms.shared_w1.run(lin, ms.ffn_in.ptr(), h, n, ms.sact.ptr(), ms.inter, s)?;
        check(unsafe { sys::blz_clamped_relu2_mx(ms.sact.ptr(), n as i32, ms.inter as i32, ms.cap, s.0) }, "MTP clamped ReLU2 + MXFP8")?;
        ms.shared_w2.run(lin, ms.sact.ptr(), ms.inter, n, ms.shared.ptr(), h, s)?;
        // 6. Join routed MoE on rank 0: latent RMSNorm -> up_proj -> add into shared
        if let Some(moe_layer) = ms.moe_layer {
            if split_moe {
                model.moe_forward_end(moe_layer, n, ms.weights.ptr(), ms.moe_out.ptr())?;
            }
            check(
                unsafe { sys::blz_rmsnorm(ms.moe_out.ptr(), null_mut(), ms.routed_norm.ptr(), c.eps, n as c_int, ms.latent as c_int, 0, ms.latent_in.ptr(), s.0) },
                "MTP latent norm",
            )?;
            ms.routed_up.run(lin, ms.latent_in.ptr(), ms.latent, n, ms.routed_out.ptr(), h, s)?;
            check(unsafe { sys::blz_add(ms.shared.ptr(), ms.routed_out.ptr(), (n * h) as i64, ms.shared.ptr(), s.0) }, "MTP shared + routed")?;
        }
        // 7. hin += all_reduce(shared + routed); normed = mtp_norm(hin)
        self.collective.sum_rmsnorm(ms.shared.ptr(), ms.hin.ptr(), ms.norm.ptr(), c.eps, n, h, false, self.normed.ptr(), s)
    }

    fn attention_mistral(&self, model: &Model, ms: &Mistral, fwd: &Fwd, sparse: bool, tree_step: Option<usize>) -> Result<()> {
        let (c, s, lin) = (&self.cfg, &model.stream, model.lin_ctx());
        let (h, hd) = (c.hidden, c.head_dim);
        let (heads, kv_heads) = (self.heads, self.kv_heads);
        let (qd, kvd) = (heads * hd, kv_heads * hd);
        let ldq = qd + 2 * kvd;
        let n: usize = fwd.spans.iter().map(|s| s.1).sum();
        let loc: *const i64 = self.meta.at::<u8>(fwd.loc).cast();
        // Always populate FP8 DSA indexer keys at `loc`.
        self.mistral_dsa_store(model, ms, ms.attn_in.ptr(), loc, n)?;
        if sparse {
            check(
                unsafe {
                    sys::blz_vis_layernorm(ms.attn_in.ptr(), ms.idx_q_norm[0].ptr(), ms.idx_q_norm[1].ptr(), ms.idx_eps, n as i32, h as i32, ms.idx_normed.ptr(), s.0)
                },
                "MTP DSA q_norm",
            )?;
            Self::round_mx(ms.idx_normed.ptr(), n * h, s)?;
            ms.idx_wq_b.run(lin, ms.idx_normed.ptr(), h, n, ms.idx_query.ptr(), ms.idx_heads * DSA_DIM, s)?;
            ms.idx_weights_proj.run(lin, ms.attn_in.ptr(), h, n, ms.idx_weights.ptr(), ms.idx_heads, s)?;
            let owners: *const i32 = self.meta.at::<u8>(fwd.row_owner).cast();
            let ring_pos: *const i64 = self.meta.at::<u8>(fwd.ring_pos).cast();
            let tail_len = tree_step.unwrap_or(0);
            let committed_budget = ms.idx_topk.saturating_sub(tail_len).max(1);
            for r in (0..n).step_by(DSA_TILE) {
                let take = (n - r).min(DSA_TILE);
                check(
                    unsafe {
                        sys::blz_dsa_select_window_ws(
                            ms.idx_query.at(r * ms.idx_heads * DSA_DIM),
                            ms.idx_weights.at(r * ms.idx_heads),
                            ms.idx_heads as i32,
                            ms.idx_keys.ptr(),
                            ms.idx_scales.ptr(),
                            self.r2t.ptr(),
                            self.stride as i32,
                            owners.add(r),
                            ring_pos.add(r),
                            committed_budget as i32,
                            c.window as i32,
                            ms.idx_score_stride as i32,
                            ms.idx_scores.ptr(),
                            ms.idx_table.at(r * crate::config::QSA_TABLE_STRIDE),
                            crate::config::QSA_TABLE_STRIDE as i32,
                            ms.idx_counts.at(r),
                            take as i32,
                            ms.idx_ws.ptr(),
                            s.0,
                        )
                    },
                    "MTP DSA select",
                )?;
            }
            if tail_len > 0 {
                let t = self.tree.as_ref().unwrap();
                check(
                    unsafe {
                        sys::blz_dsa_append_tail(
                            ms.idx_table.ptr(),
                            crate::config::QSA_TABLE_STRIDE as i32,
                            ms.idx_counts.ptr(),
                            t.ancestors.ptr(),
                            tail_len as i32,
                            self.tree_shape.1 as i32,
                            n as i32,
                            s.0,
                        )
                    },
                    "MTP DSA tree append tail",
                )?;
            }
        }
        // Plain MQA projections with MXFP8 activation rounding
        Self::round_mx(ms.attn_in.ptr(), n * h, s)?;
        self.q_proj.run(lin, ms.attn_in.ptr(), h, n, self.qkv_out.ptr(), ldq, s)?;
        self.kv_proj.run(lin, ms.attn_in.ptr(), h, n, self.qkv_out.at(qd), ldq, s)?;
        let q_bytes = qd * 2;
        check(
            unsafe { sys::cudaMemcpy2DAsync(self.q_out.ptr(), q_bytes, self.qkv_out.ptr(), ldq * 2, q_bytes, n, sys::MEMCPY_D2D, s.0) },
            "MTP extract plain Q",
        )?;
        let k: *const u16 = self.qkv_out.at(qd);
        let v: *const u16 = self.qkv_out.at(qd + kvd);
        let slots = sys::blz_index_ptr { ptr: loc.cast(), kind: sys::BLZ_I64 };
        unsafe {
            kv::store(self.kv_dtype, [k, v], ldq, slots, n, kv_heads, hd, self.kv_pool.each_ref().map(DevBuf::ptr), self.one.ptr(), s)?;
        }
        let pool = kv::pool_view(self.kv_pool.each_ref().map(DevBuf::ptr), self.one.ptr(), kv_heads, hd, self.kv_dtype.format());
        if sparse {
            let group = heads / kv_heads;
            let mt = group.div_ceil(16).min(3);
            let tiles = 1usize.div_ceil((16 * mt / group).max(1));
            let cap = self.partial_o.bytes() / (heads * hd * 4);
            let max_splits = (ms.idx_topk / 64).clamp(1, 16);
            let mut splits = (4 * model.sms() / (n * tiles * kv_heads)).clamp(1, max_splits);
            while splits > 1
                && n * unsafe { sys::blz_nvfp4_mha_parts(heads as c_int, kv_heads as c_int, 1, splits as c_int) } as usize > cap
            {
                splits /= 2;
            }
            check(
                unsafe {
                    sys::blz_mha_decode_window(
                        self.q_out.ptr(), qd as i64, hd as i64, heads as c_int, pool,
                        ms.idx_table.ptr(), crate::config::QSA_TABLE_STRIDE as i64,
                        sys::blz_index_ptr { ptr: ms.idx_rows.ptr::<i32>().cast(), kind: sys::BLZ_I32 },
                        sys::blz_index_ptr { ptr: ms.idx_counts.ptr::<i32>().cast(), kind: sys::BLZ_I32 },
                        n as c_int, 1, splits as c_int, 1.0 / (hd as f32).sqrt(), 0, 1,
                        self.partial_o.ptr(), self.partial_ml.ptr(), sys::BLZ_BF16,
                        self.attn.ptr(), qd as i64, hd as i64, s.0,
                    )
                },
                "MTP DSA sparse attention",
            )?;
        } else if let Some(step) = tree_step {
            self.run_tree_tail_attention(model, fwd, pool, qd, hd, n, step)?;
        } else {
            self.run_dense_attention(model, fwd, pool, qd, hd)?;
        }
        Self::round_mx(self.attn.ptr(), n * qd, s)?;
        self.o.run(lin, self.attn.ptr(), qd, n, self.o_out.ptr(), h, s)
    }

    fn layer_dense(&self, model: &Model, d: &Dense, fwd: &Fwd, tok: *const i64, tree_step: Option<usize>) -> Result<()> {
        let (c, s, lin) = (&self.cfg, &model.stream, model.lin_ctx());
        let h = c.hidden;
        let n: usize = fwd.spans.iter().map(|s| s.1).sum();
        // x = fc(concat(norm(embed(token)), norm(hidden)))
        check(
            unsafe { sys::blz_embed_gather(tok, n as i64, model.embed_table().dev_ptr(), c.vocab as i64, (h * 2) as i64, d.emb.ptr(), s.0) },
            "MTP embed",
        )?;
        check(
            unsafe { sys::blz_rmsnorm_ld_zc(d.emb.ptr(), h as i64, d.pre_emb.ptr(), c.eps, n as c_int, h as c_int, d.cat.ptr(), (2 * h) as i64, s.0) },
            "MTP embedding norm",
        )?;
        check(
            unsafe { sys::blz_rmsnorm_ld_zc(self.hid.ptr(), h as i64, d.pre_hid.ptr(), c.eps, n as c_int, h as c_int, d.cat.at::<u16>(h), (2 * h) as i64, s.0) },
            "MTP hidden norm",
        )?;
        d.fc.run(lin, d.cat.ptr(), 2 * h, n, d.hin.ptr(), h, s)?;
        check(
            unsafe { sys::blz_rmsnorm(d.hin.ptr(), std::ptr::null_mut(), d.input_ln.ptr(), c.eps, n as c_int, h as c_int, 1, d.normed1.ptr(), s.0) },
            "MTP input norm",
        )?;
        self.attention(model, fwd, d.normed1.ptr(), tree_step)?;
        // x += attention (summed over the ranks); x2 = norm(x)
        self.add_norm(d, self.o_out.ptr(), d.post_ln.ptr(), d.x2.ptr(), n, s)?;
        d.gu.run(lin, d.x2.ptr(), h, n, d.gu_out.ptr(), 2 * d.inter, s)?;
        check(
            unsafe { sys::blz_silu_mul(d.gu_out.ptr(), (2 * d.inter) as i64, d.gu_out.at(d.inter), (2 * d.inter) as i64, n as c_int, d.inter as c_int, d.act.ptr(), s.0) },
            "MTP silu",
        )?;
        d.down.run(lin, d.act.ptr(), d.inter, n, d.mlp.ptr(), h, s)?;
        // x += mlp; normed = mtp.norm(x)
        self.add_norm(d, d.mlp.ptr(), d.norm.ptr(), self.normed.ptr(), n, s)
    }

    /// The streams' mix for a block: their grouped norm into `hnorm` (the combine's gates read it), the block's input in
    /// `out`.
    fn hc_mix_only(&self, y: &Hyper, hc: &HcBlock, n: usize, out: *mut u16, s: &crate::gpu::Stream) -> Result<()> {
        let h = self.cfg.hidden;
        check(
            unsafe {
                sys::blz_hc_mix(y.hnorm.ptr(), hc.down.ptr(), hc.up.ptr(), y.hc_t.ptr(), out, n as c_int, y.count as c_int, h as c_int,
                                y.lowrank as c_int, y.hc_ws.ptr(), s.0)
            },
            "MTP hc mix",
        )
    }

    fn hc_mix(&self, y: &Hyper, hc: &HcBlock, n: usize, out: *mut u16, s: &crate::gpu::Stream) -> Result<()> {
        let h = self.cfg.hidden;
        check(
            unsafe { sys::blz_grouped_rmsnorm(y.streams.ptr(), hc.norm.ptr(), self.cfg.eps, n as c_int, y.count as c_int, h as c_int, y.hnorm.ptr(), s.0) },
            "MTP hc norm",
        )?;
        self.hc_mix_only(y, hc, n, out, s)
    }

    /// A block's output back into the streams fused with the next sublayer's grouped RMSNorm into `y.hnorm`.
    fn hc_combine_norm(&self, y: &Hyper, hc: &HcBlock, next_w: &DevBuf, out: *const u16, n: usize, s: &crate::gpu::Stream) -> Result<()> {
        let h = self.cfg.hidden;
        let inject = hc.inject.as_ref().ok_or_else(|| anyhow!("MTP: a hyper-connection block without block_inject_weight"))?;
        check(
            unsafe {
                if n <= 16 {
                    sys::blz_hc_combine_split_norm(y.streams.ptr(), y.hnorm.ptr(), inject.ptr(), out, h as i64, next_w.ptr(), self.cfg.eps,
                                                   n as c_int, y.count as c_int, h as c_int, y.hc_partial.ptr(), y.hnorm.ptr(), s.0)
                } else {
                    sys::blz_hc_combine_norm(y.streams.ptr(), y.hnorm.ptr(), inject.ptr(), out, h as i64, next_w.ptr(), self.cfg.eps,
                                             n as c_int, y.count as c_int, h as c_int, y.hnorm.ptr(), s.0)
                }
            },
            "MTP hc combine norm",
        )
    }

    fn layer_hyper(&self, model: &Model, y: &Hyper, fwd: &Fwd, tok: *const i64, tree_step: Option<usize>) -> Result<()> {
        let (c, s, lin) = (&self.cfg, &model.stream, model.lin_ctx());
        let h = c.hidden;
        let hw = y.count * h;
        let n: usize = fwd.spans.iter().map(|s| s.1).sum();
        // S_s = fc_hidden(norm_h(H)_s) + fc_embedding(norm_e(embed(token)))
        check(
            unsafe { sys::blz_embed_gather(tok, n as i64, model.embed_table().dev_ptr(), c.vocab as i64, (h * 2) as i64, y.emb.ptr(), s.0) },
            "MTP embed",
        )?;
        check(
            unsafe { sys::blz_rmsnorm_ld_zc(y.emb.ptr(), h as i64, y.pre_emb.ptr(), c.eps, n as c_int, h as c_int, y.block.ptr(), h as i64, s.0) },
            "MTP embedding norm",
        )?;
        y.fc_emb.run(lin, y.block.ptr(), h, n, y.eproj.ptr(), h, s)?;
        check(
            unsafe { sys::blz_rmsnorm_ld_zc(self.hid.ptr(), hw as i64, y.pre_hid.ptr(), c.eps, n as c_int, hw as c_int, y.hnorm.ptr(), hw as i64, s.0) },
            "MTP hidden norm",
        )?;
        // every stream a row of fc_hidden
        y.fc_hid.run(lin, y.hnorm.ptr(), h, n * y.count, y.hproj.ptr(), h, s)?;
        check(unsafe { sys::blz_hc_widen(y.eproj.ptr(), n as c_int, y.count as c_int, h as c_int, y.streams.ptr(), s.0) }, "MTP widen")?;
        check(unsafe { sys::blz_add(y.streams.ptr(), y.hproj.ptr(), (n * hw) as i64, y.streams.ptr(), s.0) }, "MTP fusion")?;
        // attention between its mix and combine
        self.hc_mix(y, &y.attn_hc, n, y.block.ptr(), s)?;
        self.attention(model, fwd, y.block.ptr(), tree_step)?;
        self.hc_combine_norm(y, &y.attn_hc, &y.mlp_hc.norm, self.o_out.ptr(), n, s)?;
        // the routed MLP (the experts in the expert engine) and the shared expert, gated
        self.hc_mix_only(y, &y.mlp_hc, n, y.block.ptr(), s)?;
        y.gate.run(lin, y.block.ptr(), h, n, y.router.ptr(), y.gate.n, s)?;
        check(
            unsafe {
                sys::blz_router_topk(y.router.ptr(), y.gate.n as i64, n as c_int, y.experts as c_int, y.top_k as c_int, y.norm_topk as c_int,
                                     y.ids.ptr(), y.weights.ptr(), s.0)
            },
            "MTP router",
        )?;
        let si = y.shared_inter;
        let split = model.moe_can_split_narrow(n);
        if split {
            model.moe_forward_begin(y.moe_layer, y.block.ptr(), n, y.ids.ptr(), y.weights.ptr())?;
        } else {
            model.moe_forward(y.moe_layer, y.block.ptr(), n, y.ids.ptr(), y.weights.ptr(), y.moe_out.ptr())?;
        }
        y.shared_gu.run(lin, y.block.ptr(), h, n, y.sgu.ptr(), 2 * si, s)?;
        check(
            unsafe { sys::blz_silu_mul(y.sgu.ptr(), (2 * si) as i64, y.sgu.at(si), (2 * si) as i64, n as c_int, si as c_int, y.sact.ptr(), s.0) },
            "MTP shared silu",
        )?;
        y.shared_down.run(lin, y.sact.ptr(), si, n, y.shared.ptr(), h, s)?;
        if split {
            model.moe_forward_end(y.moe_layer, n, y.weights.ptr(), y.moe_out.ptr())?;
        }
        if y.has_shared_gate {
            check(
                unsafe {
                    sys::blz_add_sigmoid_scaled(y.moe_out.ptr(), y.shared.ptr(), y.router.at(y.experts), y.gate.n as i64, n as c_int, h as c_int,
                                                y.x.ptr(), s.0)
                },
                "MTP shared gate",
            )?;
        } else {
            check(unsafe { sys::blz_add(y.moe_out.ptr(), y.shared.ptr(), (n * h) as i64, y.x.ptr(), s.0) }, "MTP shared add")?;
        }
        self.hc_combine_norm(y, &y.mlp_hc, &y.mixer.norm, y.x.ptr(), n, s)?;
        // the head's input: the final mixer's mix (the streams stay for the next draft row)
        self.hc_mix_only(y, &y.mixer, n, self.normed.ptr(), s)
    }

    /// The layer's attention on x (its rows of the forward): gated query, q / k norms, partial rotary, KV into the ring;
    /// the output projection in `o_out` (this rank's partial sums).
    fn attention(&self, model: &Model, fwd: &Fwd, x: *const u16, tree_step: Option<usize>) -> Result<()> {
        let (c, s, lin) = (&self.cfg, &model.stream, model.lin_ctx());
        let (h, hd) = (c.hidden, c.head_dim);
        let (heads, kv_heads) = (self.heads, self.kv_heads);
        let (qd, kvd) = (heads * hd, kv_heads * hd);
        let ldq = 2 * qd + 2 * kvd;
        let n: usize = fwd.spans.iter().map(|s| s.1).sum();
        let pos: *const i64 = self.meta.at::<u8>(fwd.pos).cast();
        let loc: *const i64 = self.meta.at::<u8>(fwd.loc).cast();
        let (inv_freq, rope_scale) = model.rope_tables();
        // attention: gated query, q / k norms, partial rotary, KV into the ring
        self.q_proj.run(lin, x, h, n, self.qkv_out.ptr(), ldq, s)?;
        self.kv_proj.run(lin, x, h, n, self.qkv_out.at(2 * qd), ldq, s)?;
        let k: *mut u16 = self.qkv_out.at(2 * qd);
        let v: *const u16 = self.qkv_out.at(2 * qd + kvd);
        check(
            unsafe {
                sys::blz_attn_prep(self.qkv_out.ptr(), ldq as i64, k, ldq as i64, pos, self.q_norm.as_ref().unwrap().ptr(),
                                   self.k_norm.as_ref().unwrap().ptr(), c.eps, 1, n as c_int,
                                   heads as c_int, kv_heads as c_int, hd as c_int, c.rotary_dim as c_int, inv_freq, rope_scale,
                                   self.q_out.ptr(), self.gate.ptr(), s.0)
            },
            "MTP attention prep",
        )?;
        let slots = sys::blz_index_ptr { ptr: loc.cast(), kind: sys::BLZ_I64 };
        unsafe {
            kv::store(self.kv_dtype, [k.cast_const(), v], ldq, slots, n, kv_heads, hd, self.kv_pool.each_ref().map(DevBuf::ptr), self.one.ptr(), s)?;
        }
        let pool = kv::pool_view(self.kv_pool.each_ref().map(DevBuf::ptr), self.one.ptr(), kv_heads, hd, self.kv_dtype.format());
        if let Some(step) = tree_step {
            self.run_tree_tail_attention(model, fwd, pool, qd, hd, n, step)?;
        } else {
            self.run_dense_attention(model, fwd, pool, qd, hd)?;
        }
        check(unsafe { sys::blz_mul_sigmoid(self.attn.ptr(), self.gate.ptr(), (n * qd) as i64, s.0) }, "MTP attention gate")?;
        self.o.run(lin, self.attn.ptr(), qd, n, self.o_out.ptr(), h, s)?;
        Ok(())
    }

    fn run_tree_tail_attention(&self, model: &Model, fwd: &Fwd, pool: sys::blz_nvfp4_pool, qd: usize, hd: usize, n: usize, step: usize) -> Result<()> {
        let (c, s) = (&self.cfg, &model.stream);
        let (heads, kv_heads) = (self.heads, self.kv_heads);
        let t = self.tree.as_ref().unwrap();
        let cap = self.partial_o.bytes() / (heads * hd * 4);
        let max_splits = (c.window / 64).clamp(1, 64);
        let mut splits = (4 * model.sms() / (n * kv_heads).max(1)).clamp(1, max_splits);
        while splits > 1
            && n * unsafe { sys::blz_nvfp4_mha_parts(heads as c_int, kv_heads as c_int, 1, splits as c_int) } as usize > cap
        {
            splits /= 2;
        }
        check(
            unsafe {
                sys::blz_mha_decode_tail(
                    self.q_out.ptr::<u16>().cast(),
                    qd as i64,
                    hd as i64,
                    heads as c_int,
                    pool,
                    self.r2t.ptr(),
                    self.stride as i64,
                    sys::blz_index_ptr { ptr: self.meta.at::<u8>(fwd.req).cast(), kind: sys::BLZ_I32 },
                    sys::blz_index_ptr { ptr: self.meta.at::<u8>(fwd.kvl).cast(), kind: sys::BLZ_I32 },
                    n as c_int,
                    splits as c_int,
                    1.0 / (hd as f32).sqrt(),
                    (c.window + step) as c_int,
                    t.ancestors.ptr(),
                    step as c_int,
                    self.tree_shape.1 as c_int,
                    self.partial_o.ptr(),
                    self.partial_ml.ptr(),
                    sys::BLZ_BF16,
                    self.attn.ptr::<u16>().cast(),
                    qd as i64,
                    hd as i64,
                    s.0,
                )
            },
            "MTP tree tail attention",
        )
    }

    fn run_dense_attention(&self, model: &Model, fwd: &Fwd, pool: sys::blz_nvfp4_pool, qd: usize, hd: usize) -> Result<()> {
        let (c, s) = (&self.cfg, &model.stream);
        let (heads, kv_heads) = (self.heads, self.kv_heads);
        // leading one-row spans in one call, every longer span on its own
        let n1 = fwd.spans.iter().take_while(|sp| sp.1 == 1).count();
        let mut calls: Vec<(usize, usize, usize, usize)> = Vec::new(); // (first span, spans, q_len, first row)
        if n1 > 0 {
            calls.push((0, n1, 1, 0));
        }
        let mut row = n1;
        for (si, sp) in fwd.spans.iter().enumerate().skip(n1) {
            calls.push((si, 1, sp.1, row));
            row += sp.1;
        }
        for (first, count, q_len, r0) in calls {
            // about four CTAs per SM over the call's query tiles and KV heads, within the partial workspace
            let group = heads / kv_heads;
            let mt = (q_len * group).div_ceil(16).min(3);
            let tiles = q_len.div_ceil((16 * mt / group).max(1));
            let cap = self.partial_o.bytes() / (heads * hd * 4);
            let max_splits = (c.window / 64).clamp(1, 16);
            let mut splits = (4 * model.sms() / (count * tiles * kv_heads)).clamp(1, max_splits);
            while splits > 1
                && count * q_len * unsafe { sys::blz_nvfp4_mha_parts(heads as c_int, kv_heads as c_int, q_len as c_int, splits as c_int) } as usize > cap
            {
                splits /= 2;
            }
            check(
                unsafe {
                    sys::blz_mha_decode_window(
                        self.q_out.at::<u16>(r0 * qd).cast(),
                        qd as i64,
                        hd as i64,
                        heads as c_int,
                        pool,
                        self.r2t.ptr(),
                        self.stride as i64,
                        sys::blz_index_ptr { ptr: self.meta.at::<u8>(fwd.req + first * 4).cast(), kind: sys::BLZ_I32 },
                        sys::blz_index_ptr { ptr: self.meta.at::<u8>(fwd.kvl + first * 4).cast(), kind: sys::BLZ_I32 },
                        count as c_int,
                        q_len as c_int,
                        splits as c_int,
                        1.0 / (hd as f32).sqrt(),
                        c.window as c_int,
                        1,
                        self.partial_o.ptr(),
                        self.partial_ml.ptr(),
                        sys::BLZ_BF16,
                        self.attn.at::<u16>(r0 * qd).cast(),
                        qd as i64,
                        hd as i64,
                        s.0,
                    )
                },
                "MTP attention",
            )?;
        }
        Ok(())
    }

    /// hin += x (all-reduced over the ranks first), out = rmsnorm(hin, w) with the zero-centered weight.
    fn add_norm(&self, d: &Dense, x: *mut u16, w: *const u16, out: *mut u16, n: usize, s: &crate::gpu::Stream) -> Result<()> {
        let (h, eps) = (self.cfg.hidden, self.cfg.eps);
        self.collective.sum_rmsnorm(x, d.hin.ptr(), w, eps, n, h, true, out, s)
    }

    /// The candidate head: fused streaming candidate logits + 2-stage argmax across all SMs (single-rank writes tok &
    /// record directly with zero intermediate candidate-logit writes or extra merge launches).
    fn head_cands(&self, model: &Model, items: usize, step: usize) -> Result<()> {
        let (s, h, c) = (&model.stream, self.cfg.hidden, self.cand_cap);
        let (rank, world, shard) = (model.tp.rank, model.tp.world, model.dims.vocab);
        let ids: *const i32 = self.meta.ptr();
        if world == 1 {
            return check(
                unsafe {
                    sys::blz_candidate_argmax(
                        self.last_normed.ptr(), h as i64, items as c_int, h as c_int, self.table.unwrap(), ids, c as c_int,
                        (rank * shard) as c_int, self.cand_logits.ptr(), std::ptr::null_mut(), self.tok.ptr(),
                        self.record.at::<i64>(step * items), s.0,
                    )
                },
                "MTP candidate argmax",
            );
        }
        let bytes = (world * items * 8).next_multiple_of(16);
        check(unsafe { sys::cudaMemsetAsync(self.pairs.ptr(), 0, bytes, s.0) }, "MTP memset pairs")?;
        check(
            unsafe {
                sys::blz_candidate_argmax(
                    self.last_normed.ptr(), h as i64, items as c_int, h as c_int, self.table.unwrap(), ids, c as c_int,
                    (rank * shard) as c_int, self.cand_logits.ptr(), self.pairs.at::<f32>(rank * items * 2),
                    std::ptr::null_mut(), std::ptr::null_mut(), s.0,
                )
            },
            "MTP candidate argmax",
        )?;
        self.collective.sum_f32(self.pairs.ptr(), bytes, s)?;
        check(unsafe { sys::blz_argmax_merge(self.pairs.ptr(), world as c_int, items as c_int, self.pick.ptr(), s.0) }, "MTP argmax merge")?;
        check(unsafe { sys::blz_widen_i32(self.pick.ptr(), self.tok.ptr(), self.record.at::<i64>(step * items), items as c_int, s.0) }, "MTP pick")
    }

    /// 2-stage full-vocabulary draft argmax: Stage 1 screens all vocabulary rows on GPU via the 1-bit sign sketch;
    /// Stage 2 reranks the surviving candidates against the exact BF16 LM head.
    fn head_binary(&self, model: &Model, bin: &BinHead, items: usize, step: usize) -> Result<()> {
        let (s, h) = (&model.stream, self.cfg.hidden);
        let (rank, world, shard) = (model.tp.rank, model.tp.world, model.dims.vocab);
        if world == 1 {
            return check(
                unsafe {
                    sys::blz_binary_lm_head_argmax(
                        self.last_normed.ptr(), h as i64, items as c_int, shard as c_int, h as c_int,
                        bin.bits.ptr(), bin.scales.ptr(), self.table.unwrap(), (rank * shard) as c_int,
                        bin.cands.ptr(), self.cand_logits.ptr(), std::ptr::null_mut(), self.tok.ptr(),
                        self.record.at::<i64>(step * items), s.0,
                    )
                },
                "MTP binary lm_head argmax",
            );
        }
        let bytes = (world * items * 8).next_multiple_of(16);
        check(unsafe { sys::cudaMemsetAsync(self.pairs.ptr(), 0, bytes, s.0) }, "MTP memset pairs")?;
        check(
            unsafe {
                sys::blz_binary_lm_head_argmax(
                    self.last_normed.ptr(), h as i64, items as c_int, shard as c_int, h as c_int,
                    bin.bits.ptr(), bin.scales.ptr(), self.table.unwrap(), (rank * shard) as c_int,
                    bin.cands.ptr(), self.cand_logits.ptr(), self.pairs.at::<f32>(rank * items * 2),
                    std::ptr::null_mut(), std::ptr::null_mut(), s.0,
                )
            },
            "MTP binary lm_head argmax",
        )?;
        self.collective.sum_f32(self.pairs.ptr(), bytes, s)?;
        check(unsafe { sys::blz_argmax_merge(self.pairs.ptr(), world as c_int, items as c_int, self.pick.ptr(), s.0) }, "MTP argmax merge")?;
        check(unsafe { sys::blz_widen_i32(self.pick.ptr(), self.tok.ptr(), self.record.at::<i64>(step * items), items as c_int, s.0) }, "MTP pick")
    }

    /// The target's LM head on `last_normed` (this rank's vocabulary shard, the (value, index) pairs merged over the
    /// ranks): the greedy draft token of every item in `tok` and in the record at `step`.
    fn head(&self, model: &Model, items: usize, step: usize) -> Result<()> {
        if let Some(bin) = &self.bin_head {
            return self.head_binary(model, bin, items, step);
        }
        if self.use_cands {
            return self.head_cands(model, items, step);
        }
        let (s, h) = (&model.stream, self.cfg.hidden);
        let (rank, world, shard) = (model.tp.rank, model.tp.world, model.dims.vocab);
        let rows = self.head_rows;
        let bytes = (world * items * 8).next_multiple_of(16);
        check(unsafe { sys::cudaMemsetAsync(self.pairs.ptr(), 0, bytes, s.0) }, "MTP memset pairs")?;
        if rows == 0 {
            // this rank's shard lies beyond the restricted vocabulary: a pair no pick can beat
            check(
                unsafe { sys::cudaMemcpyAsync(self.pairs.at::<f32>(rank * items * 2).cast(), self.no_pairs.ptr(), items * 8, sys::MEMCPY_D2D, s.0) },
                "MTP empty pairs",
            )?;
        } else {
            match &self.head_lin {
                Some(l) => l.run(model.lin_ctx(), self.last_normed.ptr(), h, items, self.logits.ptr(), rows, s)?,
                None => model.lm_head().run(model.lin_ctx(), self.last_normed.ptr(), h, items, self.logits.ptr(), shard, s)?,
            }
            check(
                unsafe {
                    sys::blz_argmax_part(self.logits.ptr(), items as c_int, rows as c_int, rows as i64, self.head_first as c_int,
                                         self.pairs.at::<f32>(rank * items * 2), s.0)
                },
                "MTP argmax part",
            )?;
        }
        self.collective.sum_f32(self.pairs.ptr(), bytes, s)?;
        check(unsafe { sys::blz_argmax_merge(self.pairs.ptr(), world as c_int, items as c_int, self.pick.ptr(), s.0) }, "MTP argmax merge")?;
        check(
            unsafe { sys::blz_widen_i32(self.pick.ptr(), self.tok.ptr(), self.record.at::<i64>(step * items), items as c_int, s.0) },
            "MTP pick",
        )
    }
}
