//! Checkpoint MTP drafter (vLLM qwen3_5_mtp / SGLang Qwen3_5ForCausalLMMTP).
//! A BF16 KV ring bounds draft context; target verification decides which tokens are accepted.

use crate::eagle::MAX_CHAIN;
use crate::graph::WarmGraphCache;
use crate::gpu::{DevBuf, HostMapped, Stream, check};
use crate::linear::{Cut, Linear};
use crate::model::{HcBlock, Model, load_hc};
use crate::quant::QuantConfig;
use crate::speculation::{DraftPlan, DraftReadback};
use crate::weights::{Checkpoint, Dtype};
use anyhow::{Context, Result, anyhow, bail};
use blaze_sys as sys;
use std::ffi::c_int;
use std::path::Path;

/// Rows of one draft forward.
const ROWS: usize = 512;
const MAX_GRAPHS: usize = 192;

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
    loc: usize,
    tok: usize,
    req: usize,
    kvl: usize,
}

/// The layer between the target's hidden state and the head.
enum Body {
    Dense(Box<Dense>),
    Hyper(Box<Hyper>),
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

struct BinHead {
    bits: DevBuf,
    scales: DevBuf,
    cands: DevBuf,
    cand_stride: usize,
}

pub struct Mtp {
    pub cfg: MtpConfig,
    body: Body,
    q_norm: DevBuf,
    k_norm: DevBuf,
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
    /// optional 1-bit sign sketch over the full vocabulary shard (~61 MiB for 248K x 2048): screens all tokens in
    /// ~80 us on GPU and reranks top candidates with exact BF16 `table` (zero language presets, zero OOV misses).
    bin_head: Option<BinHead>,
    cand_logits: DevBuf,
    /// this call scores the candidates (the plan carries them) rather than the whole shard
    use_cands: bool,
    /// this rank's heads and KV heads
    heads: usize,
    kv_heads: usize,
    collective: crate::gpu::Collective,
    one: DevBuf,
    no_scales: DevBuf,
    k_pool: DevBuf,
    v_pool: DevBuf,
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
    graphs: WarmGraphCache<(usize, usize, bool, usize)>,
    dumped: bool,
}

// The all-reduce handle is used only by the rank's own thread.
unsafe impl Send for Mtp {}

/// VRAM of the MTP head on each rank beyond the target (weights, KV ring, work buffers, and optional 1-bit head sketch),
/// for `--kv-tokens auto` and expert-slot sizing (`later_vram`). `mtp`: the MTP checkpoint (None: the target's); routed
/// experts go to the expert engine's tiers, not counted here.
pub fn vram_estimate(dir: &Path, mtp: Option<&Path>, world: usize, window: usize, slots: usize, head_vocab: usize,
                     head: crate::model::MtpHead) -> Result<usize> {
    let ckpt = Checkpoint::open(mtp.unwrap_or(dir))?;
    let world = world.max(1);
    let cfg = crate::config::ModelConfig::load(dir)?;
    let kv_parts = world.min(cfg.attn.kv_heads).max(1);
    let mut bytes = 0usize;
    for (name, t) in &ckpt.tensors {
        if name.starts_with("mtp.") && !name.contains(".mlp.experts.") {
            // fc and the norms are on every rank, the layer's projections split
            let parts = if name == "mtp.fc.weight" || name.contains("norm") { 1 }
                else if name.contains(".k_proj.") || name.contains(".v_proj.") { kv_parts }
                else { world };
            bytes += t.bytes().div_ceil(parts);
        }
    }
    if head_vocab > 0
        && let Some(lm) = ckpt.get("lm_head.weight")
    {
        bytes += lm.bytes() / lm.shape[0].max(1) * head_vocab.div_ceil(world);
    }
    let h = cfg.hidden;
    if head == crate::model::MtpHead::Binary && head_vocab == 0 && h % 32 == 0 && h <= 2048 {
        // Reserve the 1-bit FWHT binary screening sketch ahead of KV cache and expert slots.
        let shard = cfg.vocab.div_ceil(world);
        let n_tiles = shard.div_ceil(32);
        let bits_bytes = n_tiles * (h / 32) * 32 * 4;
        let scales_bytes = n_tiles * 32 * 4;
        let cands_bytes = slots.max(1) * 2240 * 4;
        bytes += bits_bytes + scales_bytes + cands_bytes;
    }
    let kv = cfg.attn.kv_heads.div_ceil(world) * cfg.attn.head_dim * 2;
    // two BF16 pools, the metadata and the work buffers of ROWS rows (about 14 hidden-wide buffers, the qkv and MLP ones;
    // five of the streams' width with hyper-connections)
    let streams = cfg.hc.as_ref().map_or(0, |hc| 5 * hc.count * h);
    let work = ROWS * (14 * h + streams + 3 * cfg.attn.heads * cfg.attn.head_dim + 4 * 17408usize.min(h * 4)) * 2 / world.max(1);
    let pool_bytes = window.checked_add(MAX_CHAIN).and_then(|n| n.checked_mul(slots))
        .and_then(|n| n.checked_mul(2 * kv)).context("MTP KV pool size overflows")?;
    Ok(bytes + pool_bytes + work + (96 << 20))
}

/// Does the checkpoint in `dir` carry an MTP head (`mtp.*` tensors)?
pub fn has_head(dir: &Path) -> Result<bool> {
    Ok(Checkpoint::open(dir)?.tensors.keys().any(|k| k.starts_with("mtp.")))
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
        let inter = match (&tc.mlp, hyper) {
            (crate::config::MlpConfig::Dense { intermediate }, false) => *intermediate,
            (crate::config::MlpConfig::Moe { shared_intermediate, .. }, true) => *shared_intermediate,
            _ => bail!("MTP head: the Qwen3.5 dense layer or the Qwen4-Exp routed one between hyper-connection streams only"),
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
        let need: &[&str] = if hyper {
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
        // the MTP tensors are BF16 in the NVFP4 checkpoints (hf_quant_config excludes `mtp*`; an MTP checkpoint's routed
        // experts are the expert engine's): no quantization rules
        let quant = QuantConfig::from_model_config(&serde_json::json!({}), None)?;
        let lin = |mods: Vec<(&str, Cut)>| Linear::load(&ckpt, &quant, &mods.into_iter().map(|(n, c)| (n.to_string(), c)).collect::<Vec<_>>(), s);
        // BF16 projections give higher recursive MTP acceptance (+17 tok/s measured on math) at ~75 MiB VRAM;
        // opt-in BLAZE_MTP_FP8=1 halves MTP projection weights (~38 MiB) for tight-VRAM GPUs.
        let fp8_mtp = std::env::var_os("BLAZE_MTP_FP8").is_some();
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
        let ldq = 2 * qd + 2 * kvd;
        let b = |n: usize| DevBuf::zeroed(n, s);
        let kv_row = kv_heads * hd * 2;
        anyhow::ensure!(slots >= max_items, "MTP KV slot pool ({slots}) < max_items ({max_items})");
        let ring_len = window.checked_add(MAX_CHAIN).context("MTP KV window overflows")?;
        let ring = slots.checked_mul(ring_len).context("MTP KV pool size overflows")?;
        anyhow::ensure!(ring <= i32::MAX as usize, "MTP KV pool exceeds slot index range");
        let stride = stride.checked_add(MAX_CHAIN).context("MTP position table overflows")?;
        let table: Vec<i32> = (0..max_items).flat_map(|row| (0..stride).map(move |p| (row * ring_len + p % ring_len) as i32)).collect();
        let parts_decode = unsafe { sys::blz_nvfp4_mha_parts(heads as c_int, kv_heads as c_int, 1, 64) } as usize;
        let partial_rows = (ROWS * heads).max(max_items * heads * parts_decode);
        let shard = model.dims.vocab;
        // a restricted head: the first `head_vocab` ids split evenly over the ranks (each reads its own rows of the
        // checkpoint's head, whatever the target's cut)
        let head_vocab = model.opts.mtp_head_vocab.min(tc.vocab);
        let per_rank = head_vocab.div_ceil(world);
        let head_first = if head_vocab == 0 { r * shard } else { r * per_rank };
        let head_rows = if head_vocab == 0 { shard } else { head_vocab.saturating_sub(r * per_rank).min(per_rank) };
        let head_lin = if head_vocab > 0 && head_rows > 0 {
            Some(lin(vec![("lm_head", Cut::Rows(vec![head_first..head_first + head_rows]))])?)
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
                    h % 32 == 0 && h <= 2048,
                    "--mtp-head binary: requires hidden_size divisible by 32 and <= 2048 (got {h})"
                );
                let c_stride = unsafe { sys::blz_binary_lm_head_cand_stride(shard as c_int) } as usize;
                anyhow::ensure!(c_stride > 0, "--mtp-head binary: invalid vocabulary shard {shard}");
                let n_tiles = shard.div_ceil(32);
                let bits_bytes = n_tiles * (h / 32) * 32 * 4;
                let scales_bytes = n_tiles * 32 * 4;
                let cands_bytes = max_items * c_stride * 4;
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
        let no_pairs: Vec<f32> = (0..max_items).flat_map(|_| [-3.0e38f32, 0.0]).collect();
        // metadata of one call (prepare): every item's candidate ids, the extend over at most one step's rows (a prefill
        // chunk and every item's chain plus one) in forwards of ROWS rows, the chain steps
        let fwd_meta = 3 * ROWS * 8 + 2 * ((max_items + 1) * 4).next_multiple_of(64);
        let ext_fwds = (model.opts.max_chunk + max_items * (MAX_CHAIN + 1)).div_ceil(ROWS) + 2;
        let meta_bytes = (max_items * cand_cap * 4).next_multiple_of(64) + (ext_fwds + MAX_CHAIN) * fwd_meta + 4096;
        let body = if let Some(hc) = &tc.hc {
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
        let m = Self {
            head_lin,
            head_rows,
            head_first,
            cand_cap,
            table: head_table,
            cand_logits: b(if head_table.is_some() { max_items * model.opts.mtp_head_cands.max(512) * 4 } else { 16 })?,
            bin_head,
            use_cands: false,
            no_pairs: DevBuf::from_slice(&no_pairs)?,
            body,
            q_norm: vec("mtp.layers.0.self_attn.q_norm.weight", hd)?,
            k_norm: vec("mtp.layers.0.self_attn.k_norm.weight", hd)?,
            q_proj: lin_fast(vec![("mtp.layers.0.self_attn.q_proj", rows(tensor_channels(&query, 2 * hd)))])?,
            kv_proj: lin_fast(vec![
                ("mtp.layers.0.self_attn.k_proj", rows(kv_channels.clone())),
                ("mtp.layers.0.self_attn.v_proj", rows(kv_channels)),
            ])?,
            o: lin_fast(vec![("mtp.layers.0.self_attn.o_proj", Cut::Cols(tensor_channels(&query, hd)))])?,
            heads,
            kv_heads,
            collective: model.tp.collective.clone(),
            one: DevBuf::from_slice(&[1.0f32])?,
            no_scales: b(16)?,
            k_pool: b(ring * kv_row)?,
            v_pool: b(ring * kv_row)?,
            r2t: DevBuf::from_slice(&table)?,
            stride,
            ring_len,
            slots,
            max_items,
            hid: b(ROWS * width * 2)?,
            qkv_out: b(ROWS * ldq * 2)?,
            q_out: b(ROWS * qd * 2)?,
            gate: b(ROWS * qd * 2)?,
            attn: b(ROWS * qd * 2)?,
            o_out: b(ROWS * h * 2)?,
            normed: b(ROWS * h * 2)?,
            partial_o: b(partial_rows * hd * 4)?,
            partial_ml: b(partial_rows * 2 * 4)?,
            last_normed: b(max_items * h * 2)?,
            logits: b(max_items * shard * 2)?,
            pairs: b((world * max_items * 8).next_multiple_of(16))?,
            pick: b(max_items * 4)?,
            tok: b(max_items * 8)?,
            record: b(MAX_CHAIN * max_items * 8)?,
            readback: DraftReadback::new(MAX_CHAIN * max_items)?,
            staging: HostMapped::new(meta_bytes)?,
            meta: b(meta_bytes)?,
            graphs: WarmGraphCache::new(if model.opts.draft_graphs { MAX_GRAPHS } else { 0 }),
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
        }
        v
    }

    /// Values of a draft row's hidden input: the target's final normed hidden state, or its final streams.
    fn width(&self) -> usize {
        match &self.body {
            Body::Dense(_) => self.cfg.hidden,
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
            Body::Dense(_) => String::new(),
        };
        format!(
            "MTP head: window {}{head}, BF16 weights {:.0} MiB on this rank{routed}, KV ring {:.0} MiB",
            self.cfg.window,
            self.linears().iter().flat_map(|l| l.regions()).map(|r| r.1).sum::<usize>() as f64 / (1u64 << 20) as f64,
            (self.k_pool.bytes() * 2) as f64 / (1u64 << 20) as f64,
        )
    }

    pub fn copy_state(&self, src: usize, dst: usize, s: &Stream) -> Result<()> {
        anyhow::ensure!(src < self.slots && dst < self.slots, "MTP KV state row out of range");
        let row_bytes = self.ring_len * self.kv_heads * self.cfg.head_dim * 2;
        for pool in [&self.k_pool, &self.v_pool] {
            check(
                unsafe {
                    sys::cudaMemcpyAsync(
                        pool.at::<u8>(dst * row_bytes).cast(),
                        pool.at::<u8>(src * row_bytes).cast(),
                        row_bytes,
                        sys::MEMCPY_D2D,
                        s.0,
                    )
                },
                "MTP copy_state",
            )?;
        }
        Ok(())
    }

    pub fn reset_state(&self, slot: usize, s: &Stream) -> Result<()> {
        anyhow::ensure!(slot < self.slots, "MTP KV state row out of range");
        let row_bytes = self.ring_len * self.kv_heads * self.cfg.head_dim * 2;
        for pool in [&self.k_pool, &self.v_pool] {
            check(
                unsafe { sys::cudaMemsetAsync(pool.at::<u8>(slot * row_bytes).cast(), 0, row_bytes, s.0) },
                "MTP reset_state",
            )?;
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
    fn prepare(&mut self, model: &Model, plan: &DraftPlan) -> Result<(Vec<Fwd>, usize, Vec<Vec<usize>>)> {
        let n_items = plan.items.len();
        anyhow::ensure!(plan.items.iter().all(|it| it.row < self.max_items), "MTP draft row outside KV pool");
        if plan.k > 0 {
            anyhow::ensure!(plan.items.iter().all(|it| !it.tokens.is_empty()), "MTP draft requires non-empty item tokens");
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
            Fwd { pos: alloc(rows, 8), loc: alloc(rows, 8), tok: alloc(rows, 8), req: alloc(n, 4), kvl: alloc(n, 4), spans }
        };
        // the candidate ids of every item at the start of the metadata: their address depends on the shape only
        self.use_cands = self.bin_head.is_none() && self.cand_cap > 0 && plan.k > 0 && plan.cands.len() == n_items && plan.cands.iter().all(|c| !c.is_empty());
        let cand_at = if self.use_cands { alloc(n_items * self.cand_cap, 4) } else { 0 };
        let n_chain = plan.k;
        if plan.k > 0 {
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
            let end_kv = if plan.k > 0 { it.tokens.len().saturating_sub(1) } else { it.tokens.len() };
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
        for (f, fwd) in fwds.iter().enumerate() {
            let (mut pos, mut loc, mut tok, mut req, mut kvl) = (vec![], vec![], vec![], vec![], vec![]);
            for (si, &(i, len)) in fwd.spans.iter().enumerate() {
                let it = &plan.items[i];
                let history = it.history_offset()?;
                let end = it.pos0 + it.tokens.len();
                let first = if f < n_chain {
                    if f == 0 {
                        let r0 = it.tokens.len() - 1;
                        tok.push(it.tokens[r0]);
                        it.pos0 + r0
                    } else {
                        // chain step j = f: the row at the position after the extend's last, plus j - 1
                        end + (f - 1)
                    }
                } else {
                    let r0 = kv_start[f - n_chain][si];
                    tok.extend_from_slice(&it.tokens[r0..r0 + len]);
                    it.pos0 + r0
                };
                let offset = history + (first - it.pos0);
                for j in 0..len {
                    pos.push((first + j) as i64);
                    loc.push((it.row * self.ring_len + (offset + j) % self.ring_len) as i64);
                }
                req.push(it.row as i32);
                kvl.push((offset + len) as i32);
            }
            self.put(fwd.pos, &pos);
            self.put(fwd.loc, &loc);
            self.put(fwd.tok, &tok);
            self.put(fwd.req, &req);
            self.put(fwd.kvl, &kvl);
        }
        unsafe { self.staging.upload_regions(&self.meta, [(0, off)], &model.stream) }?;
        Ok((fwds, n_chain, kv_start))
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
        let (fwds, n_chain, kv_start) = self.prepare(model, plan)?;
        let s = &model.stream;
        let dump = std::env::var_os("BLAZE_MTP_DUMP").filter(|_| !self.dumped && model.tp.rank == 0 && matches!(self.body, Body::Dense(_)));
        // When drafting with a single small kv_only batch (the common decode-verify case: 1..3 accepted tokens),
        // fuse extend_kv_only into the same CUDA graph as layer+chain to eliminate ~15 eager kernel launches per step.
        let fused_kv = if plan.k > 0 && dump.is_none() && fwds.len() == n_chain + 1 {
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
            let key = (plan.k, n_items, self.use_cands, fused_kv);
            let enqueue = self.graphs.launch(key, &model.stream, || {
                self.extend_kv_only_from_hid(model, &fwds[n_chain], fused_kv)?;
                check(
                    unsafe {
                        sys::cudaMemcpyAsync(self.hid.ptr(), self.hid.at::<u16>(16 * wd).cast(), n_items * wd * 2, sys::MEMCPY_D2D, s.0)
                    },
                    "MTP stage last hidden",
                )?;
                let last_tok: *const i64 = self.meta.at::<u8>(fwds[0].tok).cast();
                self.layer(model, &fwds[0], last_tok)?;
                for i in 0..n_items {
                    self.keep_last(i, i, s)?;
                }
                self.chain(model, n_items, &fwds[1..n_chain])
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
            s.sync()?;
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
            self.layer(model, &fwds[0], last_tok)?;
            for i in 0..n_items {
                self.keep_last(i, i, s)?;
            }
            return self.run_dump(model, plan, &fwds[1..n_chain], Path::new(&dir));
        }
        let key = (plan.k, n_items, self.use_cands, 0);
        let enqueue = self.graphs.launch(key, &model.stream, || {
            let last_tok: *const i64 = self.meta.at::<u8>(fwds[0].tok).cast();
            self.layer(model, &fwds[0], last_tok)?;
            for i in 0..n_items {
                self.keep_last(i, i, s)?;
            }
            self.chain(model, n_items, &fwds[1..n_chain])
        });
        if let Err(error) = enqueue {
            let _ = s.sync();
            return Err(error);
        }
        let rec = self.readback.read(&self.record, plan.k * n_items, s)?;
        Ok((0..n_items).map(|i| (0..plan.k).map(|j| rec[j * n_items + i]).collect()).collect())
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
            self.layer(model, fwd, self.tok.ptr())?;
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
            for (si, &(i, len)) in fwd.spans.iter().enumerate() {
                let a: *const u16 = aux.at((plan.items[i].aux_row + kv_start[f][si]) * wd);
                check(unsafe { sys::cudaMemcpyAsync(self.hid.at::<u16>(row * wd).cast(), a.cast(), len * wd * 2, sys::MEMCPY_D2D, s.0) }, "MTP extend hidden")?;
                row += len;
            }
            let n: usize = fwd.spans.iter().map(|s| s.1).sum();
            self.extend_kv_only_from_hid(model, fwd, n)?;
        }
        Ok(())
    }

    /// Run KV-only projection for `n` rows already copied into `self.hid[0..n]` (CUDA-graph capturable).
    fn extend_kv_only_from_hid(&self, model: &Model, fwd: &Fwd, n: usize) -> Result<()> {
        let (c, s, lin) = (&self.cfg, &model.stream, model.lin_ctx());
        let (h, hd) = (c.hidden, c.head_dim);
        let tok: *const i64 = self.meta.at::<u8>(fwd.tok).cast();
        let pos: *const i64 = self.meta.at::<u8>(fwd.pos).cast();
        let loc: *const i64 = self.meta.at::<u8>(fwd.loc).cast();
        let x_in: *const u16 = match &self.body {
            Body::Hyper(y) => {
                let hw = y.count * h;
                check(unsafe { sys::blz_embed_gather(tok, n as i64, model.embed_table().dev_ptr(), c.vocab as i64, (h * 2) as i64, y.emb.ptr(), s.0) }, "MTP embed")?;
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
                check(unsafe { sys::blz_rmsnorm_ld_zc(d.emb.ptr(), h as i64, d.pre_emb.ptr(), c.eps, n as c_int, h as c_int, d.cat.ptr(), (2 * h) as i64, s.0) }, "MTP embedding norm")?;
                check(unsafe { sys::blz_rmsnorm_ld_zc(self.hid.ptr(), h as i64, d.pre_hid.ptr(), c.eps, n as c_int, h as c_int, d.cat.at::<u16>(h), (2 * h) as i64, s.0) }, "MTP hidden norm")?;
                d.fc.run(lin, d.cat.ptr(), 2 * h, n, d.hin.ptr(), h, s)?;
                check(unsafe { sys::blz_rmsnorm(d.hin.ptr(), std::ptr::null_mut(), d.input_ln.ptr(), c.eps, n as c_int, h as c_int, 1, d.normed1.ptr(), s.0) }, "MTP input norm")?;
                d.normed1.ptr()
            }
        };
        let kvd = self.kv_heads * hd;
        let ld = 2 * kvd;
        let (inv_freq, rope_scale) = model.rope_tables();
        self.kv_proj.run(lin, x_in, h, n, self.qkv_out.ptr(), ld, s)?;
        let k: *mut u16 = self.qkv_out.ptr();
        let v: *const u16 = self.qkv_out.at(kvd);
        check(
            unsafe {
                sys::blz_attn_prep(k, ld as i64, k, ld as i64, pos, std::ptr::null(), self.k_norm.ptr(), c.eps, 1, n as c_int,
                                   0, self.kv_heads as c_int, hd as c_int, c.rotary_dim as c_int, inv_freq, rope_scale,
                                   std::ptr::null_mut(), std::ptr::null_mut(), s.0)
            },
            "MTP kv prep",
        )?;
        check(
            unsafe {
                sys::blz_kv_store_dense(k.cast(), v.cast(), ld as i64, ld as i64, loc.cast(), sys::BLZ_I64, n as i64,
                                        self.kv_heads as c_int, hd as c_int, sys::BLZ_KV_BF16, self.k_pool.ptr(), self.v_pool.ptr(),
                                        self.one.ptr(), self.one.ptr(), s.0)
            },
            "MTP kv store only",
        )?;
        Ok(())
    }

    /// The head on the extend's last rows, then every chain step: the previous row's output and the token just picked
    /// through the layer, the head again.
    fn chain(&self, model: &Model, items: usize, steps: &[Fwd]) -> Result<()> {
        let s = &model.stream;
        self.head(model, items, 0)?;
        for (j, fwd) in steps.iter().enumerate() {
            self.next_hidden(items, s)?;
            self.layer(model, fwd, self.tok.ptr())?;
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
            Body::Dense(_) => (self.last_normed.ptr::<u16>(), self.cfg.hidden),
            Body::Hyper(y) => (y.last_streams.ptr::<u16>(), y.count * self.cfg.hidden),
        };
        check(unsafe { sys::cudaMemcpyAsync(self.hid.ptr(), src.cast_const().cast(), items * wd * 2, sys::MEMCPY_D2D, s.0) }, "MTP chain hidden")
    }

    /// The draft layer over the forward's rows: hidden inputs in `hid`, tokens at `tok`; every row's head input in
    /// `normed` (and its streams in the hyper body's `streams`).
    fn layer(&self, model: &Model, fwd: &Fwd, tok: *const i64) -> Result<()> {
        match &self.body {
            Body::Dense(d) => self.layer_dense(model, d, fwd, tok),
            Body::Hyper(y) => self.layer_hyper(model, y, fwd, tok),
        }
    }

    fn layer_dense(&self, model: &Model, d: &Dense, fwd: &Fwd, tok: *const i64) -> Result<()> {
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
        self.attention(model, fwd, d.normed1.ptr())?;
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

    fn layer_hyper(&self, model: &Model, y: &Hyper, fwd: &Fwd, tok: *const i64) -> Result<()> {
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
        self.attention(model, fwd, y.block.ptr())?;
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
    fn attention(&self, model: &Model, fwd: &Fwd, x: *const u16) -> Result<()> {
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
                sys::blz_attn_prep(self.qkv_out.ptr(), ldq as i64, k, ldq as i64, pos, self.q_norm.ptr(), self.k_norm.ptr(), c.eps, 1, n as c_int,
                                   heads as c_int, kv_heads as c_int, hd as c_int, c.rotary_dim as c_int, inv_freq, rope_scale,
                                   self.q_out.ptr(), self.gate.ptr(), s.0)
            },
            "MTP attention prep",
        )?;
        check(
            unsafe {
                sys::blz_kv_store_dense(k.cast(), v.cast(), ldq as i64, ldq as i64, loc.cast(), sys::BLZ_I64, n as i64, kv_heads as c_int, hd as c_int,
                                        sys::BLZ_KV_BF16, self.k_pool.ptr(), self.v_pool.ptr(), self.one.ptr(), self.one.ptr(), s.0)
            },
            "MTP kv store",
        )?;
        let pool = sys::blz_nvfp4_pool {
            k_data: self.k_pool.ptr(),
            v_data: self.v_pool.ptr(),
            k_scale: self.no_scales.ptr(),
            v_scale: self.no_scales.ptr(),
            k_g: self.one.ptr(),
            v_g: self.one.ptr(),
            heads: kv_heads as c_int,
            dim: hd as c_int,
            format: sys::BLZ_KV_BF16,
        };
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
        check(unsafe { sys::blz_mul_sigmoid(self.attn.ptr(), self.gate.ptr(), (n * qd) as i64, s.0) }, "MTP attention gate")?;
        self.o.run(lin, self.attn.ptr(), qd, n, self.o_out.ptr(), h, s)?;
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
