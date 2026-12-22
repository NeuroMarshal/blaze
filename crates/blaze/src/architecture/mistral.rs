use super::Composition;
use crate::config::{AttnConfig, GdnConfig, LayerKind, MlpConfig, RopeConfig, RopeScaling, need};
use crate::layer_walk::LayerWalk;
use crate::weights::{Checkpoint, Dtype};
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Ffn {
    Dense(usize),
    Routed(usize),
}

#[derive(Clone, Debug)]
pub(crate) struct Block {
    pub raw: usize,
    pub mixer: LayerKind,
    pub state: usize,
    pub ffn: Option<Ffn>,
}

#[derive(Clone, Debug)]
pub(crate) struct Plan {
    pub blocks: Vec<Block>,
    pub latent: usize,
    pub updates: usize,
    pub cap: f32,
    pub streams: usize,
    pub forget: f32,
    pub routed_scale: f32,
    pub topk: usize,
    pub index_heads: usize,
    pub index_eps: f32,
}

fn pattern(s: &str, declared: usize) -> Result<Vec<Block>> {
    ensure!(
        s.len() == declared && declared != 0,
        "invalid hybrid_layer_pattern length"
    );
    let mut blocks: Vec<Block> = Vec::new();
    let mut states = [0, 0];
    let mut slot = 0;
    for (raw, op) in s.bytes().enumerate() {
        match op {
            b'M' | b'*' => {
                let dsa = op == b'*';
                let index = usize::from(dsa);
                blocks.push(Block {
                    raw,
                    mixer: if dsa {
                        LayerKind::Full
                    } else {
                        LayerKind::Linear
                    },
                    state: states[index],
                    ffn: None,
                });
                states[index] += 1;
            }
            b'E' | b'-' => {
                let b = blocks.last_mut().context("FFN without mixer")?;
                ensure!(
                    b.ffn.is_none() && raw == b.raw + 1,
                    "duplicate FFN at raw position {raw}"
                );
                b.ffn = Some(if op == b'-' {
                    Ffn::Dense(raw)
                } else {
                    slot += 1;
                    Ffn::Routed(slot - 1)
                });
            }
            _ => bail!("unsupported hybrid symbol at position {raw}"),
        }
    }
    Ok(blocks)
}

pub(crate) fn normalize(mut t: Value) -> Result<Value> {
    ensure!(
        t["layer_naming_convention"] == "megatron"
            && t["gdp"].is_object()
            && t["dsa"].is_object()
            && t["residual"]["wide_residual"].is_object()
            && t["hybrid_layer_pattern"].is_string(),
        "unsupported consolidated architecture"
    );
    ensure!(
        t["model_type"].is_null() || t["model_type"] == "mistral_large5",
        "unsupported consolidated model_type"
    );
    t["model_type"] = "mistral_large5".into();
    for (to, from) in [
        ("hidden_size", "dim"),
        ("num_attention_heads", "n_heads"),
        ("num_key_value_heads", "n_kv_heads"),
        ("rms_norm_eps", "norm_eps"),
        ("tie_word_embeddings", "tied_embeddings"),
    ] {
        t[to] = t[from].clone();
    }
    t["num_hidden_layers"] = pattern(
        t["hybrid_layer_pattern"].as_str().unwrap(),
        need(&t, "n_layers")?,
    )?
    .len()
    .into();
    Ok(t)
}

pub(super) fn compose(
    _: &Value,
    t: &Value,
    n: usize,
    _: LayerKind,
    attn: &AttnConfig,
) -> Result<Composition> {
    let blocks = pattern(
        t["hybrid_layer_pattern"]
            .as_str()
            .context("missing hybrid pattern")?,
        need(t, "n_layers")?,
    )?;
    let (g, m, d, w) = (
        &t["gdp"],
        &t["moe"],
        &t["dsa"],
        &t["residual"]["wide_residual"],
    );
    ensure!(
        blocks.len() == n
            && t["nope"] == "nope"
            && d["rope_head_dim"] == 0
            && d["fp8_indexer"] == true
            && need(d, "head_dim")? == 128
            && (1..=64).contains(&need(d, "n_heads")?)
            && need(d, "topk")? <= crate::config::QSA_TABLE_STRIDE
            && d["match_nope"] == true
            && attn.kv_heads == 1
            && t["tied_embeddings"] == false,
        "unsupported DSA or embedding configuration"
    );
    ensure!(
        g["output_gate"] == "mamba2"
            && g["decay"]["activation"] == "softplus"
            && g["decay"]["lower_bound"].is_null()
            && g["n_qk_heads"] == g["n_v_heads"]
            && g["conv_kernel_size"] == 4,
        "unsupported GDP configuration"
    );
    ensure!(
        t["ffn_type"] == "squared_relu"
            && m["shortcut_moe_pos1"] == true
            && m["expert_latent_rms_norm"] == true
            && m["renorm_strategy"] == "NORMALIZED_SIGMOID"
            && m["router_bias_space"] == "score"
            && m["num_shared_experts"] == 1
            && m["experts_fake_quant"] == "mxfp4"
            && w["wide_embedding"] == false,
        "unsupported residual or MoE configuration"
    );
    let updates = need(g, "num_householder")?;
    let cap = t["squared_relu_tanh_clamp_scale"]
        .as_f64()
        .context("missing ReLU clamp")? as f32;
    let latent = need(m, "expert_latent_dim")?;
    let intermediate = need(m, "expert_hidden_dim")?;
    let experts = need(m, "num_experts")?;
    let top_k = need(m, "num_experts_per_tok")?;
    ensure!(
        cap.is_finite()
            && cap > 0.
            && updates > 0
            && latent > 0
            && latent % 32 == 0
            && intermediate > 0
            && intermediate % 32 == 0
            && top_k > 0
            && top_k <= experts
            && experts <= 512
            && top_k <= 32,
        "invalid expert geometry or GDP update count"
    );
    ensure!(
        need(g, "qk_head_dim")? == 128
            && need(g, "v_head_dim")? % 32 == 0
            && need(w, "num_residuals")? > 0
            && need(w, "num_residuals")? <= 16
            && latent <= need(t, "hidden_size")?
            && need(d, "topk")? > 0,
        "unsupported GDP or residual geometry"
    );
    let layers = blocks.iter().map(|b| b.mixer).collect();
    Ok(Composition {
        layers,
        walk: LayerWalk::new(n, None)?.ordered_stages(),
        mistral: Some(Plan {
            blocks,
            latent,
            updates,
            cap,
            streams: need(w, "num_residuals")?,
            forget: w["retention"]["max_forget"]
                .as_f64()
                .context("missing retention factor")? as f32,
            routed_scale: m["routed_scale"]
                .as_f64()
                .context("missing routing scale")? as f32,
            topk: need(d, "topk")?,
            index_heads: need(d, "n_heads")?,
            index_eps: d["norm_eps"].as_f64().context("missing DSA epsilon")? as f32,
        }),
        mlp: MlpConfig::Moe {
            experts,
            top_k,
            intermediate,
            shared_intermediate: intermediate,
            norm_topk: true,
        },
        inkling_loop: None,
        gdn: Some(GdnConfig {
            k_heads: need(g, "n_qk_heads")?,
            v_heads: need(g, "n_v_heads")?,
            k_dim: need(g, "qk_head_dim")?,
            v_dim: need(g, "v_head_dim")?,
            conv_kernel: need(g, "conv_kernel_size")?,
            sigmoid_gate: false,
        }),
        rope: RopeConfig {
            theta: 0.,
            rotary_dim: 0,
            mrope_section: vec![],
            mrope_interleaved: false,
            scaling: RopeScaling::None,
        },
        hc: None,
        ple: None,
        qsa: None,
        max_positions: need(t, "max_position_embeddings")?,
        mtp_layers: need(&t["mtp"], "n_layers")?,
    })
}

impl Plan {
    pub(crate) fn validate(
        &self,
        ckpt: &Checkpoint,
        cfg: &crate::config::ModelConfig,
        verbose: bool,
    ) -> Result<()> {
        macro_rules! report { ($($arg:tt)*) => { if verbose {println!($($arg)*);} }; }
        let t = &cfg.raw;
        let h = cfg.hidden;
        let MlpConfig::Moe {
            experts,
            intermediate: i,
            ..
        } = cfg.mlp
        else {
            bail!("expected MoE")
        };
        let check = |name: &str, dtype: Dtype, shape: &[usize]| -> Result<()> {
            let info = ckpt.info(name)?;
            ensure!(
                info.dtype == dtype && info.shape == shape,
                "{name}: expected {dtype:?} {shape:?}, found {:?} {:?}",
                info.dtype,
                info.shape
            );
            Ok(())
        };
        use Dtype::{Bf16, F32, U8};
        let norm = |name: &str| check(name, Bf16, &[h]);
        let linear = |name: &str, n: usize, k: usize, mx: bool| -> Result<()> {
            check(&format!("{name}.weight"), Bf16, &[n, k])?;
            if mx {
                check(&format!("{name}.qscale_weight"), F32, &[n, k / 32])?;
            }
            Ok(())
        };
        let routed = |p: &str| -> Result<()> {
            linear(&format!("{p}.gate"), experts, h, false)?;
            check(&format!("{p}.router_biases"), F32, &[experts])?;
            norm(&format!("{p}.shortcut_moe_pre_norm.weight"))?;
            linear(
                &format!("{p}.routed_expert_down_proj"),
                self.latent,
                h,
                false,
            )?;
            linear(&format!("{p}.routed_expert_up_proj"), h, self.latent, false)?;
            check(
                &format!("{p}.routed_expert_norm.weight"),
                Bf16,
                &[self.latent],
            )?;
            for (mat, n, k) in [("w1", i, self.latent), ("w2", self.latent, i)] {
                for e in 0..experts {
                    let stem = format!("{p}.experts.{e}.{mat}");
                    check(&format!("{stem}.weight"), U8, &[n, k / 2])?;
                    check(&format!("{stem}.weight_scale"), U8, &[n, k / 32])?;
                }
            }
            linear(&format!("{p}.shared_experts.w1"), i, h, true)?;
            linear(&format!("{p}.shared_experts.w2"), h, i, true)
        };
        let dsa = |p: &str, d: &Value| -> Result<()> {
            let q = cfg.attn.heads * cfg.attn.head_dim;
            let kv = cfg.attn.kv_heads * cfg.attn.head_dim;
            let (dh, nh) = (need(d, "head_dim")?, need(d, "n_heads")?);
            for (name, n, k, mx) in [
                ("wq", q, h, true),
                ("wk", kv, h, true),
                ("wv", kv, h, true),
                ("wo", h, q, true),
                ("indexer.wq_b", dh * nh, h, true),
                ("indexer.wk", dh, h, false),
                ("indexer.weights_proj", nh, h, false),
            ] {
                linear(&format!("{p}.attention.{name}"), n, k, mx)?;
            }
            for field in ["weight", "bias"] {
                check(
                    &format!("{p}.attention.indexer.k_norm.{field}"),
                    Bf16,
                    &[dh],
                )?;
                norm(&format!("{p}.attention.indexer.q_input_norm.{field}"))?;
            }
            Ok(())
        };
        let streams = need(&t["residual"]["wide_residual"], "num_residuals")?;
        let connection = |p: &str| -> Result<()> {
            for key in [
                "reader.read_logit",
                "writer.write_logit",
                "writer.discount.retention_logit",
            ] {
                check(&format!("{p}.{key}"), Bf16, &[streams])?;
            }
            Ok(())
        };
        for key in ["tok_embeddings", "output"] {
            linear(key, cfg.vocab, h, false)?;
        }
        norm("norm.weight")?;
        check("wide_residual_readout.read_logit", Bf16, &[streams])?;
        report!("raw block visit mixer ffn state expert_slot");
        for (index, b) in self.blocks.iter().enumerate() {
            let p = format!("layers.{}", b.raw);
            let mixer = if b.mixer == LayerKind::Linear {
                "GDP"
            } else {
                "DSA"
            };
            let (ffn, slot) = match b.ffn {
                Some(Ffn::Dense(raw)) => (format!("dense@{raw}"), "-".into()),
                Some(Ffn::Routed(s)) => (format!("moe@{}", b.raw), s.to_string()),
                None => ("-".into(), "-".into()),
            };
            report!("{} {index} {index} {mixer} {ffn} {} {slot}", b.raw, b.state);
            norm(&format!("{p}.attention_norm.weight"))?;
            connection(&format!("{p}.attention_connection"))?;
            if b.mixer == LayerKind::Linear {
                let g = cfg.gdn.as_ref().context("missing GDP")?;
                let q = g.k_heads * g.k_dim;
                let v = g.v_heads * g.v_dim;
                for (name, n) in [("q", q), ("k", q * self.updates), ("v", v * self.updates)] {
                    linear(&format!("{p}.attention.w{name}"), n, h, false)?;
                    check(
                        &format!("{p}.attention.{name}_conv1d.weight"),
                        Bf16,
                        &[n, g.conv_kernel],
                    )?;
                }
                for (name, n) in [
                    ("wo_gate", v),
                    ("w_decay", g.v_heads),
                    ("w_beta", g.v_heads * self.updates),
                ] {
                    linear(&format!("{p}.attention.{name}"), n, h, false)?;
                }
                linear(&format!("{p}.attention.wo"), h, v, false)?;
                check(&format!("{p}.attention.o_norm.weight"), Bf16, &[v])?;
                for name in ["A_log", "dt_bias"] {
                    check(&format!("{p}.attention.decay.{name}"), Bf16, &[g.v_heads])?;
                }
            } else {
                dsa(&p, &t["dsa"])?;
            }
            let Some(ffn) = b.ffn else { continue };
            let fp = match ffn {
                Ffn::Dense(raw) => {
                    let f = format!("layers.{raw}");
                    let size = need(t, "hidden_dim")?;
                    linear(&format!("{f}.ffn.ffn.w1"), size, h, true)?;
                    linear(&format!("{f}.ffn.ffn.w2"), h, size, true)?;
                    f
                }
                Ffn::Routed(_) => {
                    routed(&p)?;
                    check(
                        &format!("{p}.shortcut_moe_reader.read_logit"),
                        Bf16,
                        &[streams],
                    )?;
                    p
                }
            };
            norm(&format!("{fp}.ffn_norm.weight"))?;
            connection(&format!("{fp}.ffn_connection"))?;
        }
        if cfg.mtp_layers > 0 {
            ensure!(cfg.mtp_layers == 1, "unsupported MTP layer count");
            for name in [
                "mtp_norm_e",
                "mtp_norm_h",
                "mtp_norm",
                "mtp_layers.0.attention_norm",
                "mtp_layers.0.ffn_norm",
            ] {
                norm(&format!("{name}.weight"))?;
            }
            linear("mtp_linear", h, 2 * h, true)?;
            routed("mtp_layers.0")?;
            dsa("mtp_layers.0", &t["mtp"]["dsa"])?;
        }
        let vision = &t["vision_encoder"];
        if vision.is_object() {
            let v = need(vision, "hidden_size")?;
            let mid = need(vision, "intermediate_size")?;
            let patch = need(vision, "patch_size")?;
            let merge = need(vision, "spatial_merge_size")?;
            check(
                "vision_encoder.patch_conv.weight",
                Bf16,
                &[v, need(vision, "num_channels")?, patch, patch],
            )?;
            for key in ["vision_encoder.ln_pre", "pre_mm_projector_norm"] {
                check(&format!("{key}.weight"), Bf16, &[v])?;
            }
            for layer in 0..need(vision, "num_hidden_layers")? {
                let p = format!("vision_encoder.transformer.layers.{layer}");
                for key in ["attention_norm", "ffn_norm"] {
                    check(&format!("{p}.{key}.weight"), Bf16, &[v])?;
                }
                for key in ["wq", "wk", "wv", "wo"] {
                    linear(&format!("{p}.attention.{key}"), v, v, false)?;
                }
                for (key, n, k) in [("w1", mid, v), ("w2", v, mid), ("w3", mid, v)] {
                    linear(&format!("{p}.feed_forward.{key}"), n, k, false)?;
                }
            }
            linear("patch_merger.merging_layer", v, v * merge * merge, false)?;
            linear("vision_language_adapter.w_in", h, v, false)?;
            linear("vision_language_adapter.w_out", h, h, false)?;
        }
        report!(
            "ReLU² cap {}, tensor payload {} bytes",
            self.cap,
            ckpt.tensors.values().map(|t| t.bytes()).sum::<usize>()
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nano_plan() -> Result<()> {
        let config = crate::config::ModelConfig::from_json(&serde_json::from_str(include_str!(
            "../../tests/fixtures/nano-params.json"
        ))?)?;
        let p = config.mistral.unwrap();
        assert_eq!(p.blocks.len(), 40);
        let raw = |f: fn(&Block) -> bool| {
            p.blocks
                .iter()
                .filter(|b| f(b))
                .map(|b| b.raw)
                .collect::<Vec<_>>()
        };
        assert_eq!(
            raw(|b| b.mixer == LayerKind::Full),
            [5, 12, 21, 30, 39, 48, 57, 64]
        );
        assert_eq!(raw(|b| b.ffn.is_none()), [4, 11, 20, 29, 38, 47, 56, 63]);
        assert_eq!(
            raw(|b| matches!(b.ffn, Some(Ffn::Routed(_)))),
            [
                5, 7, 9, 12, 14, 16, 18, 21, 23, 25, 27, 30, 32, 34, 36, 39, 41, 43, 45, 48, 50,
                52, 54, 57, 59, 61, 64, 66
            ]
        );
        assert_eq!(
            p.blocks
                .iter()
                .filter_map(|b| if let Some(Ffn::Dense(w)) = b.ffn {
                    Some(w)
                } else {
                    None
                })
                .collect::<Vec<_>>(),
            [1, 3, 69, 71]
        );
        for invalid in ["", "E", "M-E", "*EE", "-M", "M?"] {
            assert!(pattern(invalid, invalid.len()).is_err());
        }
        Ok(())
    }
}

impl Plan {
    pub(crate) fn prepare(
        &self,
        ckpt: &Checkpoint,
        cfg: &crate::config::ModelConfig,
        draft: bool,
    ) -> Result<std::path::PathBuf> {
        use crate::expert_rg16::{self, mxfp4::Matrix};
        use std::sync::Mutex;
        let MlpConfig::Moe {
            experts,
            intermediate,
            ..
        } = cfg.mlp
        else {
            bail!("missing MoE")
        };
        let mut sources: Vec<_> = self
            .blocks
            .iter()
            .filter_map(|b| matches!(b.ffn, Some(Ffn::Routed(_))).then_some(b.raw))
            .collect();
        let main = sources.len();
        if draft {
            ensure!(cfg.mtp_layers == 1, "missing MTP layer");
            sources.push(0);
        }
        let mut key = b"blaze-rg16-v2:up-down:mxfp4-rne-1".to_vec();
        let index = std::fs::read(ckpt.dir.join("consolidated.safetensors.index.json"))?;
        key.extend_from_slice(blake3::hash(&index).as_bytes());
        let stats = Mutex::new(([0u64; 256], vec![(0u64, 0usize); sources.len()]));
        let split = expert_rg16::matrix_bytes(intermediate, self.latent);
        let matrices = |slot: usize, id: usize| {
            let prefix = if slot < main { "layers" } else { "mtp_layers" };
            let stem = format!("{prefix}.{}.experts.{id}", sources[slot]);
            [
                (format!("{stem}.w1"), intermediate, self.latent),
                (format!("{stem}.w2"), self.latent, intermediate),
            ]
        };
        let dir = expert_rg16::write_records(
            ckpt,
            &key,
            &sources,
            experts,
            self.latent,
            intermediate,
            6,
            Some(expert_rg16::UpDown {
                main_layers: main,
                relu2_cap: self.cap,
            }),
            |slot, id, out| {
                let mut factors = [1.; 3];
                for (idx, (stem, n, k)) in matrices(slot, id).into_iter().enumerate() {
                    let matrix = Matrix::read(ckpt, &stem, n, k)?;
                    let buf = &mut out[idx * split..(idx + 1) * split];
                    factors[idx * 2] = matrix.pack(buf)?;
                    let gaps = matrix.gaps();
                    let mut stats = stats.lock().unwrap();
                    for (dst, src) in stats.0.iter_mut().zip(gaps) {
                        *dst += src;
                    }
                    let changed = gaps[18..].iter().sum::<u64>();
                    if changed > stats.1[slot].0 {
                        stats.1[slot] = (changed, id);
                    }
                }
                Ok(factors)
            },
        )?;
        let (hist, worst) = stats.into_inner().unwrap();
        if hist.iter().any(|&v| v > 0) {
            let stored = Checkpoint::open(&dir)?;
            let records = stored.bytes("blaze.rg16_v2.records")?;
            let factors = stored.bytes("blaze.rg16_v2.multipliers")?;
            let stride = stored.info("blaze.rg16_v2.records")?.shape[2];
            let mut sample = vec![];
            for (slot, (_, worst_id)) in worst.into_iter().enumerate() {
                for id in [0, (slot * 193 + 71) % experts, worst_id] {
                    let record = slot * experts + id;
                    for (idx, (stem, n, k)) in matrices(slot, id).into_iter().enumerate() {
                        let m = Matrix::read(ckpt, &stem, n, k)?;
                        let at = record * 12 + idx * 8;
                        let g = f32::from_le_bytes(factors[at..at + 4].try_into()?);
                        let offset = record * stride + idx * split;
                        let (l2, max) = m.error(&records[offset..offset + split], g);
                        ensure!(l2.is_finite() && max.is_finite(), "nonfinite RG16 error");
                        sample.push(
                            serde_json::json!({"weight":stem,"g":g,"relative_l2":l2,"max_abs":max}),
                        );
                    }
                }
            }
            println!(
                "{}",
                serde_json::json!({"gap_histogram":hist.as_slice(),"rebased":hist[18..].iter().sum::<u64>(),"sample":sample})
            );
        }
        Ok(dir)
    }
}
