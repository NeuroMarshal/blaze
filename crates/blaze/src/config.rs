//! The model's own `config.json`, read into what the graph builder needs. Unknown fields stay reachable through
//! `raw`; shapes that the config leaves implicit (e.g. the gated attention output) are taken from the weights.

use anyhow::{Context, Result, anyhow, bail, ensure};
use crate::layer_walk::{LayerWalk, attention_shards, tensor_slice};
use serde_json::Value;
use std::ops::Range;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// Softmax attention over the KV cache.
    Full,
    /// Gated DeltaNet linear attention with a recurrent state.
    Linear,
    Relative,
}

impl LayerKind {
    pub(crate) fn uses_kv(self) -> bool {
        matches!(self, Self::Full | Self::Relative)
    }
}

#[derive(Debug, Clone)]
pub struct AttnConfig {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
}

#[derive(Debug, Clone)]
pub struct GdnConfig {
    pub k_heads: usize,
    pub v_heads: usize,
    pub k_dim: usize,
    pub v_dim: usize,
    pub conv_kernel: usize,
    /// Gate of the output norm: sigmoid(z) when the config's output_gate_type is "sigmoid", else silu(z).
    pub sigmoid_gate: bool,
}

#[derive(Debug, Clone)]
pub enum MlpConfig {
    Dense { intermediate: usize },
    Moe { experts: usize, top_k: usize, intermediate: usize, shared_intermediate: usize, norm_topk: bool },
}

#[derive(Debug, Clone)]
pub enum RopeScaling {
    None,
    Yarn { factor: f64, original_max: usize, beta_fast: f64, beta_slow: f64 },
}

#[derive(Debug, Clone)]
pub struct RopeConfig {
    pub theta: f64,
    /// Rotated leading dims of each head (head_dim * partial_rotary_factor).
    pub rotary_dim: usize,
    pub mrope_section: Vec<usize>,
    pub mrope_interleaved: bool,
    pub scaling: RopeScaling,
}

/// Hyper-connections (Qwen4-Exp): `count` residual streams of `hidden` each, low-rank gated mixing.
#[derive(Debug, Clone)]
pub struct HcConfig {
    pub count: usize,
    pub lowrank: usize,
}

/// Per-layer n-gram embedding (Qwen4-Exp PLE).
#[derive(Debug, Clone)]
pub struct PleConfig {
    /// Decoder layers that add a PLE embedding to their streams.
    pub layers: Vec<usize>,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub embed_dim: usize,
    pub conv_kernel: usize,
}

/// Slots of one row of the QSA selection table (the selected keys of one query row).
pub const QSA_TABLE_STRIDE: usize = 2056;

/// Qwen sparse attention (compressed indexer) of the softmax layers.
#[derive(Debug, Clone)]
pub struct QsaConfig {
    pub heads: usize,
    pub head_dim: usize,
    pub budget: usize,
    pub compress_ratio: usize,
}

pub use crate::layer_walk::LayerVisit;

#[derive(Debug, Clone)]
pub struct InklingLoop {
    pub core: Range<usize>,
    pub passes: usize,
    pub gate_rank: usize,
    pub variable: bool,
    pub window: usize,
    local: Vec<bool>,
}

impl InklingLoop {
    fn parse(t: &Value, layers: usize) -> Result<Self> {
        let c = t.get("loop_config").context("Inkling: missing loop_config")?;
        let core = need(c, "core_start")?..need(c, "core_end")?;
        let passes = need(c, "num_passes")?;
        let gate_rank = need(c, "gate_rank")?;
        let window = need(t, "sliding_window_size")?;
        anyhow::ensure!(core.start < core.end && core.end <= layers, "Inkling: invalid core layer range {core:?}");
        anyhow::ensure!(passes > 0 && gate_rank > 0 && window > 0, "Inkling: loop passes, gate rank and sliding window must be positive");
        let ids = t.get("local_layer_ids").and_then(Value::as_array).context("Inkling: missing local_layer_ids")?;
        let mut local = vec![false; layers];
        for id in ids {
            let id = id.as_u64().and_then(|id| usize::try_from(id).ok()).context("Inkling: invalid local attention layer ID")?;
            let slot = local.get_mut(id).with_context(|| format!("Inkling: local attention layer {id} is out of range"))?;
            anyhow::ensure!(!*slot, "Inkling: duplicate local attention layer {id}");
            *slot = true;
        }
        Ok(Self { core, passes, gate_rank, variable: c["is_varloop"].as_bool().unwrap_or(false), window, local })
    }

    pub fn is_local(&self, layer: usize) -> bool {
        self.local[layer]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CheckpointLayout {
    Qwen35,
    Qwen4Exp,
    Inkling2Loop,
}

impl CheckpointLayout {
    fn runtime_defaults(self) -> crate::launch::RuntimeDefaults {
        match self {
            Self::Qwen35 | Self::Qwen4Exp => crate::launch::RuntimeDefaults::default(),
            Self::Inkling2Loop => crate::launch::RuntimeDefaults {
                kv_layout: crate::kv::KvLayout::Ring,
                ..Default::default()
            },
        }
    }

    fn resolve(root: &Value) -> Result<(Self, &str)> {
        use CheckpointLayout::*;
        let fields = [("text_config.model_type", &root["text_config"]["model_type"]), ("model_type", &root["model_type"])];
        let types = fields.into_iter().filter_map(|(path, value)| value.as_str().map(|name| (path, name)));
        let lists = [("text_config.architectures", &root["text_config"]["architectures"]), ("architectures", &root["architectures"])];
        let architectures = lists.into_iter().flat_map(|(path, value)| {
            value.as_array().into_iter().flatten().filter_map(move |entry| entry.as_str().map(|name| (path, name)))
        });
        let mut found = None;
        let mut class = None;
        let mut identities = Vec::new();
        for (path, name) in types.chain(architectures) {
            identities.push((path, name));
            let layout = match name {
                "inkling2_loop" | "inkling2_loop_text"
                | "Inkling2LoopForConditionalGeneration" | "Inkling2LoopForCausalLM" => Inkling2Loop,
                "qwen3_5" | "qwen3_5_text" | "qwen3_5_moe" | "qwen3_5_moe_text"
                | "Qwen3_5ForConditionalGeneration" | "Qwen3_5ForCausalLM"
                | "Qwen3_5MoeForConditionalGeneration" | "Qwen3_5MoeForCausalLM" => Qwen35,
                "qwen4_exp" | "qwen4_exp_text" | "Qwen4ExpForConditionalGeneration" => Qwen4Exp,
                _ => continue,
            };
            if path.ends_with("architectures") {
                class.get_or_insert(name);
            }
            if let Some((other_path, other_name, other_layout)) = found {
                anyhow::ensure!(layout == other_layout,
                    "conflicting checkpoint architectures: {other_path}={other_name:?}, {path}={name:?}");
            } else {
                found = Some((path, name, layout));
            }
        }
        match found {
            Some((_, name, layout)) => Ok((layout, class.unwrap_or(name))),
            None if identities.is_empty() => bail!("config.json is missing model_type and architectures"),
            None => {
                let fields = identities.iter().map(|(key, value)| format!("{key}={value:?}")).collect::<Vec<_>>();
                bail!("unsupported checkpoint architecture ({})", fields.join(", "));
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub architecture: String,
    checkpoint_layout: CheckpointLayout,
    pub hidden: usize,
    pub layers: Vec<LayerKind>,
    pub(crate) walk: LayerWalk,
    pub vocab: usize,
    pub rms_eps: f32,
    pub tie_embeddings: bool,
    pub max_positions: usize,
    pub attn: AttnConfig,
    pub gdn: Option<GdnConfig>,
    pub mlp: MlpConfig,
    pub rope: RopeConfig,
    pub mtp_layers: usize,
    pub hc: Option<HcConfig>,
    pub ple: Option<PleConfig>,
    pub qsa: Option<QsaConfig>,
    pub inkling_loop: Option<InklingLoop>,
    pub eos: Option<i64>,
    /// The text part of the config (`text_config` of multimodal checkpoints).
    pub raw: Value,
}

pub struct CheckpointMetadata {
    pub model: ModelConfig,
    pub(crate) root: Value,
}

pub(crate) struct TensorShards {
    pub(crate) query: Range<usize>,
    pub(crate) kv: Range<usize>,
    pub(crate) gdn_keys: Range<usize>,
    pub(crate) gdn_values: Range<usize>,
    pub(crate) intermediate: Range<usize>,
    pub(crate) vocab: Range<usize>,
}

impl CheckpointMetadata {
    pub fn load(dir: &Path) -> Result<Self> {
        Self::from_json(ModelConfig::read_json(dir)?)
    }

    pub(crate) fn from_json(root: Value) -> Result<Self> {
        let model = ModelConfig::from_json(&root)?;
        Ok(Self { model, root })
    }
}

fn usize_of(v: &Value, key: &str) -> Option<usize> {
    v.get(key).and_then(Value::as_u64).map(|x| x as usize)
}

fn need(v: &Value, key: &str) -> Result<usize> {
    usize_of(v, key).ok_or_else(|| anyhow!("config: missing integer `{key}`"))
}

impl ModelConfig {
    pub(crate) fn runtime_defaults(&self) -> crate::launch::RuntimeDefaults {
        self.checkpoint_layout.runtime_defaults()
    }

    pub(crate) fn uses_looped_executor(&self) -> bool {
        match self.checkpoint_layout {
            CheckpointLayout::Qwen35 | CheckpointLayout::Qwen4Exp => false,
            CheckpointLayout::Inkling2Loop => true,
        }
    }

    pub(crate) fn validate_kv_layout(&self, layout: crate::kv::KvLayout) -> Result<()> {
        use crate::kv::KvLayout;
        match (self.uses_looped_executor(), layout) {
            (true, KvLayout::Paged) => anyhow::bail!("--kv-layout paged is not implemented for this relative attention backend"),
            (false, KvLayout::Ring) => anyhow::bail!("--kv-layout ring is not implemented for the layered KV executor"),
            _ => Ok(()),
        }
    }

    pub(crate) fn validate_tensor_parallel(&self, ranks: usize) -> Result<()> {
        self.tensor_shards(0, ranks).map(|_| ())
    }

    pub(crate) fn tensor_shards(&self, rank: usize, ranks: usize) -> Result<TensorShards> {
        if ranks > 1 {
            anyhow::ensure!(self.inkling_loop.is_none(), "tensor parallelism of recurrent residual mixing is not supported yet");
            anyhow::ensure!(!matches!(self.mlp, MlpConfig::Moe { .. }), "tensor parallelism of routed experts is not supported yet");
            anyhow::ensure!(self.qsa.is_none(), "tensor parallelism of QSA is not supported yet");
            anyhow::ensure!(self.hc.is_none(), "tensor parallelism of hyper-connections is not supported yet");
        }
        let (keys, values) = self.gdn.as_ref().map_or((0, 0), |gdn| (gdn.k_heads, gdn.v_heads));
        let intermediate = match self.mlp {
            MlpConfig::Dense { intermediate } => intermediate,
            MlpConfig::Moe { shared_intermediate, .. } => shared_intermediate,
        };
        let split = |axis, size| tensor_slice(axis, size, rank, ranks);
        let (query, kv) = attention_shards(self.attn.heads, self.attn.kv_heads, rank, ranks)?;
        Ok(TensorShards {
            query, kv,
            gdn_keys: split("GDN key heads", keys)?,
            gdn_values: split("GDN value heads", values)?,
            intermediate: split("MLP rows", intermediate)?,
            vocab: split("vocabulary", self.vocab)?,
        })
    }

    pub fn load(dir: &Path) -> Result<Self> {
        Self::from_json(&Self::read_json(dir)?)
    }

    pub(crate) fn configure_context(&mut self, yarn_factor: Option<f64>, limit: Option<usize>) -> Result<()> {
        if let Some(factor) = yarn_factor.filter(|&factor| factor > 1.0) {
            anyhow::ensure!(matches!(self.rope.scaling, RopeScaling::None), "--yarn-factor: the config already scales its rope");
            self.rope.scaling = RopeScaling::Yarn {
                factor, original_max: self.max_positions, beta_fast: 32.0, beta_slow: 1.0,
            };
            self.max_positions = (self.max_positions as f64 * factor) as usize;
        }
        if let Some(limit) = limit {
            anyhow::ensure!(limit > 1 && limit <= self.max_positions,
                "--max-model-len {limit} exceeds the configured model context {} (use explicit YaRN to extend it)", self.max_positions);
            self.max_positions = limit;
        }
        Ok(())
    }

    pub(crate) fn read_json(dir: &Path) -> Result<Value> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
        serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))
    }

    pub fn from_json(root: &Value) -> Result<Self> {
        let (layout, architecture) = CheckpointLayout::resolve(root)?;
        let t = root.get("text_config").unwrap_or(root).clone();
        let hidden = need(&t, "hidden_size")?;
        let n = need(&t, "num_hidden_layers")?;
        let inkling_loop = (layout == CheckpointLayout::Inkling2Loop).then(|| InklingLoop::parse(&t, n)).transpose()?;
        let softmax = if inkling_loop.is_some() { LayerKind::Relative } else { LayerKind::Full };
        let layers = match t.get("layer_types").and_then(Value::as_array) {
            Some(kinds) => kinds
                .iter()
                .map(|k| match k.as_str() {
                    // Qwen4-Exp names its softmax layers by their sparse indexer (QsaConfig)
                    Some("full_attention" | "attention" | "qwen_sparse_attention") => Ok(softmax),
                    Some("linear_attention") => Ok(LayerKind::Linear),
                    other => Err(anyhow!("config: unknown layer type {other:?}")),
                })
                .collect::<Result<Vec<_>>>()?,
            None => match usize_of(&t, "full_attention_interval").filter(|&n| n > 0) {
                Some(every) => (0..n).map(|i| if (i + 1) % every == 0 { softmax } else { LayerKind::Linear }).collect(),
                None => vec![softmax; n],
            },
        };
        if layers.len() != n {
            bail!("config: {} layer types for {n} layers", layers.len());
        }
        anyhow::ensure!(inkling_loop.is_none() || layers.iter().all(|&kind| kind == LayerKind::Relative),
            "recurrent residual mixing requires relative attention at each visit");
        let walk = if let Some(repeated) = &inkling_loop {
            LayerWalk::new(n, Some((repeated.core.clone(), repeated.passes)))?
        } else {
            let repeat = t.get("loop_config").filter(|v| !v.is_null()).map(|v| -> Result<_> {
                let fields = v.as_object().context("loop_config must be an object")?;
                ensure!(fields.keys().all(|key| matches!(key.as_str(), "core_start" | "core_end" | "num_passes")),
                    "this checkpoint layout supports a fixed repeated core without custom loop state");
                Ok((need(v, "core_start")?..need(v, "core_end")?, need(v, "num_passes")?))
            }).transpose()?;
            LayerWalk::new(n, repeat)?.ordered_stages()
        };
        let heads = need(&t, "num_attention_heads")?;
        anyhow::ensure!(heads > 0, "config: num_attention_heads must be positive");
        let attn = AttnConfig {
            heads,
            kv_heads: usize_of(&t, "num_key_value_heads").unwrap_or(heads),
            head_dim: usize_of(&t, "head_dim").unwrap_or(hidden / heads),
        };
        let gdn = if layers.contains(&LayerKind::Linear) {
            Some(GdnConfig {
                k_heads: need(&t, "linear_num_key_heads")?,
                v_heads: need(&t, "linear_num_value_heads")?,
                k_dim: need(&t, "linear_key_head_dim")?,
                v_dim: need(&t, "linear_value_head_dim")?,
                conv_kernel: usize_of(&t, "linear_conv_kernel_dim").unwrap_or(4),
                sigmoid_gate: t.get("output_gate_type").and_then(Value::as_str) == Some("sigmoid"),
            })
        } else {
            None
        };
        let mlp = if inkling_loop.is_some() {
            let experts = need(&t, "n_routed_experts")?;
            let top_k = need(&t, "num_experts_per_tok")?;
            anyhow::ensure!(top_k > 0 && top_k <= experts, "Inkling: invalid top-k {top_k} for {experts} experts");
            MlpConfig::Moe {
                experts,
                top_k,
                intermediate: need(&t, "intermediate_size")?,
                shared_intermediate: 0,
                norm_topk: true,
            }
        } else {
            match usize_of(&t, "num_experts") {
                Some(experts) if experts > 0 => MlpConfig::Moe {
                    experts,
                    top_k: need(&t, "num_experts_per_tok")?,
                    intermediate: need(&t, "moe_intermediate_size")?,
                    shared_intermediate: usize_of(&t, "shared_expert_intermediate_size").unwrap_or(0),
                    norm_topk: t.get("norm_topk_prob").and_then(Value::as_bool).unwrap_or(true),
                },
                _ => MlpConfig::Dense { intermediate: need(&t, "intermediate_size")? },
            }
        };
        let rope = if inkling_loop.is_some() {
            RopeConfig { theta: 0.0, rotary_dim: 0, mrope_section: Vec::new(), mrope_interleaved: false, scaling: RopeScaling::None }
        } else {
            Self::rope(&t, attn.head_dim)?
        };
        let hc = usize_of(&t, "hc_count").filter(|&c| c > 1).map(|count| HcConfig {
            count,
            lowrank: usize_of(&t, "hc_lowrank").unwrap_or(16),
        });
        let ple = match t.get("ple_layer_ids").and_then(Value::as_array) {
            Some(ids) if !ids.is_empty() => Some(PleConfig {
                // SGLang's _has_ple: layer_id + 1 in ple_layer_ids
                layers: ids.iter().filter_map(Value::as_u64).filter(|&i| i >= 1).map(|i| i as usize - 1).collect(),
                ngram_size: need(&t, "ngram_size")?,
                heads_per_ngram: need(&t, "heads_per_ngram")?,
                embed_dim: need(&t, "ple_embed_dim")?,
                conv_kernel: usize_of(&t, "ple_conv_kernel_size").unwrap_or(4),
            }),
            _ => None,
        };
        if let Some(ple) = &ple {
            ensure!(walk.visits.iter().all(|visit| visit.pass == 0 || !ple.layers.contains(&visit.layer)),
                "a repeated PLE layer needs separate n-gram and convolution state per visit");
        }
        let qsa = usize_of(&t, "indexer_n_heads").map(|heads| -> Result<QsaConfig> {
            let (budget, ratio) = (need(&t, "indexer_budget")?, need(&t, "indexer_compress_ratio")?);
            // a select row holds up to (budget / ratio) * ratio + ratio - 1 slots (blz_qsa_select: top blocks of
            // `ratio` keys and the trailing partial block) in a table row of QSA_TABLE_STRIDE
            let blocks = budget / ratio.max(1);
            if ratio == 0 || blocks == 0 || blocks > 2048 || blocks * ratio + ratio - 1 > QSA_TABLE_STRIDE {
                anyhow::bail!("indexer_budget {budget} / indexer_compress_ratio {ratio}: a selection of at most 2048 blocks and \
                               {QSA_TABLE_STRIDE} slots is supported");
            }
            Ok(QsaConfig { heads, head_dim: need(&t, "indexer_head_dim")?, budget, compress_ratio: ratio })
        });
        let qsa = match qsa {
            Some(q) => Some(q?),
            None => None,
        };
        let eos = t.get("eos_token_id").or_else(|| root.get("eos_token_id")).and_then(Value::as_i64);
        Ok(Self {
            architecture: architecture.to_owned(),
            checkpoint_layout: layout,
            hidden,
            layers,
            walk,
            vocab: need(&t, "vocab_size")?,
            rms_eps: t.get("rms_norm_eps").and_then(Value::as_f64).unwrap_or(1e-6) as f32,
            tie_embeddings: root
                .get("tie_word_embeddings")
                .or_else(|| t.get("tie_word_embeddings"))
                .and_then(Value::as_bool)
                .unwrap_or(false),
            max_positions: usize_of(&t, "max_position_embeddings")
                .or_else(|| inkling_loop.as_ref().and_then(|_| usize_of(&t, "model_max_length")))
                .unwrap_or(32768),
            attn,
            gdn,
            mlp,
            rope,
            mtp_layers: usize_of(&t, "mtp_num_hidden_layers")
                .or_else(|| inkling_loop.as_ref().and_then(|_| usize_of(&root["mtp_config"], "num_hidden_layers")))
                .unwrap_or(0),
            hc,
            ple,
            qsa,
            inkling_loop,
            eos,
            raw: t,
        })
    }

    fn rope(t: &Value, head_dim: usize) -> Result<RopeConfig> {
        // Newer configs nest everything in rope_parameters; older ones use rope_theta / rope_scaling.
        let p = t.get("rope_parameters").or_else(|| t.get("rope_scaling")).cloned().unwrap_or(Value::Null);
        let f = |k: &str| p.get(k).and_then(Value::as_f64).or_else(|| t.get(k).and_then(Value::as_f64));
        let theta = f("rope_theta").unwrap_or(10000.0);
        let partial = f("partial_rotary_factor").unwrap_or(1.0);
        let mrope_section = p
            .get("mrope_section")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(Value::as_u64).map(|x| x as usize).collect())
            .unwrap_or_default();
        let scaling = match p.get("rope_type").or_else(|| p.get("type")).and_then(Value::as_str) {
            Some("yarn") => RopeScaling::Yarn {
                factor: f("factor").ok_or_else(|| anyhow!("yarn rope without factor"))?,
                original_max: p
                    .get("original_max_position_embeddings")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| anyhow!("yarn rope without original_max_position_embeddings"))? as usize,
                beta_fast: f("beta_fast").unwrap_or(32.0),
                beta_slow: f("beta_slow").unwrap_or(1.0),
            },
            None | Some("default") => RopeScaling::None,
            Some(other) => bail!("rope type {other} is not supported yet"),
        };
        Ok(RopeConfig {
            theta,
            rotary_dim: ((head_dim as f64) * partial).round() as usize,
            mrope_section,
            mrope_interleaved: p.get("mrope_interleaved").and_then(Value::as_bool).unwrap_or(false),
            scaling,
        })
    }

    pub fn full_layers(&self) -> usize {
        self.layers.iter().filter(|kind| kind.uses_kv()).count()
    }

    pub(crate) fn routed_layers(&self, weights: &crate::weights::Checkpoint) -> Result<Vec<usize>> {
        if !matches!(self.mlp, MlpConfig::Moe { .. }) {
            return Ok(Vec::new());
        }
        if self.relative_attention() {
            return Ok((0..self.layers.len()).collect());
        }
        let prefix = weights.text_prefix();
        let has = |prefix: String| weights.tensors.range(prefix.clone()..).next()
            .is_some_and(|(key, _)| key.starts_with(&prefix));
        let mut routed = Vec::new();
        for layer in 0..self.layers.len() {
            let mlp = format!("{prefix}layers.{layer}.mlp.");
            let expert = has(format!("{mlp}gate.")) || has(format!("{mlp}experts."));
            let dense = has(format!("{mlp}gate_proj."));
            ensure!(expert != dense, "{mlp} needs exactly one feed-forward layout (dense or routed experts)");
            if expert {
                routed.push(layer);
            }
        }
        ensure!(!routed.is_empty(), "checkpoint config specifies routed experts but no routed layers were found");
        Ok(routed)
    }

    pub(crate) fn relative_attention(&self) -> bool {
        self.layers.contains(&LayerKind::Relative)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_nested_types_and_architecture_aliases() {
        use serde_json::json;
        assert_eq!(CheckpointLayout::resolve(&json!({
            "model_type": "vision_wrapper",
            "text_config": {"model_type": "qwen3_5_moe_text"},
            "architectures": ["UnknownOuterClass", "Qwen3_5MoeForConditionalGeneration"],
        })).unwrap(), (CheckpointLayout::Qwen35, "Qwen3_5MoeForConditionalGeneration"));
        assert_eq!(CheckpointLayout::resolve(&json!({
            "architectures": ["UnknownOuterClass", "Inkling2LoopForCausalLM"],
        })).unwrap(), (CheckpointLayout::Inkling2Loop, "Inkling2LoopForCausalLM"));
        assert!(CheckpointLayout::resolve(&json!({"model_type": "unknown"})).is_err());
        assert!(CheckpointLayout::resolve(&json!({
            "model_type": "inkling2_loop",
            "text_config": {"model_type": "qwen3_5_text"},
        })).unwrap_err().to_string().contains("conflicting checkpoint architectures"));
        assert!(CheckpointLayout::resolve(&json!({
            "model_type": "qwen4_exp",
            "text_config": {"model_type": "qwen3_5_text"},
        })).unwrap_err().to_string().contains("text_config.model_type"));
        assert!(CheckpointLayout::resolve(&json!({
            "model_type": "qwen3",
            "architectures": ["DFlash2DraftModel"],
        })).is_err());
    }

    #[test]
    fn inkling_loop_visits_keep_weight_ids_and_separate_cache_slots() {
        let mut text = serde_json::json!({
            "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64},
            "sliding_window_size": 1024,
            "local_layer_ids": (0..24).filter(|i| i % 6 != 5).collect::<Vec<_>>(),
        });
        let layout = InklingLoop::parse(&text, 24).unwrap();
        let walk = LayerWalk::new(24, Some((layout.core.clone(), layout.passes))).unwrap();
        assert_eq!(walk.visits.len(), 48);
        assert_eq!(walk.visits.iter().filter(|visit| !layout.is_local(visit.layer)).count(), 8);
        for (i, pass) in [6, 18, 30].into_iter().zip(0..3) {
            assert_eq!(walk.visits[i], LayerVisit { layer: 6, pass });
        }
        assert_eq!(walk.visits[42], LayerVisit { layer: 18, pass: 0 });
        text["local_layer_ids"] = serde_json::json!([0, 0]);
        assert!(InklingLoop::parse(&text, 24).is_err());
    }
}
