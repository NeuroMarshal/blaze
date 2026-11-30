use crate::config::{InklingLoop, LayerKind, MlpConfig, need, usize_of};
use crate::kv::{KvLayout, SequenceStorage};
use crate::launch::RuntimeDefaults;
use crate::layer_walk::LayerWalk;
use anyhow::{Context, Result, anyhow, bail, ensure};
use serde_json::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Execution {
    Layered,
    Recurrent,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ExpertWeights {
    PerLayer,
    AllLayers,
}

pub(crate) struct Composition {
    pub layers: Vec<LayerKind>,
    pub walk: LayerWalk,
    pub inkling_loop: Option<InklingLoop>,
    pub mlp: MlpConfig,
}

pub(crate) fn layer_types(t: &Value, n: usize, softmax: LayerKind) -> Result<Vec<LayerKind>> {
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
        None => match usize_of(t, "full_attention_interval").filter(|&n| n > 0) {
            Some(every) => (0..n)
                .map(|i| {
                    if (i + 1) % every == 0 {
                        softmax
                    } else {
                        LayerKind::Linear
                    }
                })
                .collect(),
            None => vec![softmax; n],
        },
    };
    if layers.len() != n {
        bail!("config: {} layer types for {n} layers", layers.len());
    }
    Ok(layers)
}

fn decoder(t: &Value, n: usize, attention: LayerKind) -> Result<Composition> {
    let layers = layer_types(t, n, attention)?;
    let repeat = t
        .get("loop_config")
        .filter(|v| !v.is_null())
        .map(|v| -> Result<_> {
            let fields = v.as_object().context("loop_config must be an object")?;
            ensure!(
                fields
                    .keys()
                    .all(|key| matches!(key.as_str(), "core_start" | "core_end" | "num_passes")),
                "this checkpoint layout supports a fixed repeated core without custom loop state"
            );
            Ok((
                need(v, "core_start")?..need(v, "core_end")?,
                need(v, "num_passes")?,
            ))
        })
        .transpose()?;
    let walk = LayerWalk::new(n, repeat)?.ordered_stages();
    let mlp = match usize_of(t, "num_experts") {
        Some(experts) if experts > 0 => MlpConfig::Moe {
            experts,
            top_k: need(t, "num_experts_per_tok")?,
            intermediate: need(t, "moe_intermediate_size")?,
            shared_intermediate: usize_of(t, "shared_expert_intermediate_size").unwrap_or(0),
            norm_topk: t
                .get("norm_topk_prob")
                .and_then(Value::as_bool)
                .unwrap_or(true),
        },
        _ => MlpConfig::Dense {
            intermediate: need(t, "intermediate_size")?,
        },
    };
    Ok(Composition {
        layers,
        walk,
        mlp,
        inkling_loop: None,
    })
}

#[derive(Debug)]
pub(crate) struct Architecture {
    pub chat: fn(&std::path::Path, &crate::text::Text, bool) -> crate::server::ChatAdapters,
    pub compose: fn(&Value, usize, LayerKind) -> Result<Composition>,
    pub identifiers: &'static [&'static str],
    pub execution: Execution,
    pub sequence_storage: SequenceStorage,
    pub attention: LayerKind,
    pub experts: ExpertWeights,
    pub defaults: fn() -> RuntimeDefaults,
}

impl PartialEq for Architecture {
    fn eq(&self, other: &Self) -> bool {
        self.identifiers == other.identifiers
    }
}
impl Eq for Architecture {}

pub(crate) const QWEN35: Architecture = Architecture {
    chat: |path, _, _| crate::server::ChatAdapters::standard(path),
    compose: decoder,
    identifiers: &[
        "qwen3_5",
        "qwen3_5_text",
        "qwen3_5_moe",
        "qwen3_5_moe_text",
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5ForCausalLM",
        "Qwen3_5MoeForConditionalGeneration",
        "Qwen3_5MoeForCausalLM",
    ],
    execution: Execution::Layered,
    sequence_storage: SequenceStorage::SharedPages,
    attention: LayerKind::Full,
    experts: ExpertWeights::PerLayer,
    defaults: RuntimeDefaults::default,
};

const QWEN4_EXP: Architecture = Architecture {
    identifiers: &[
        "qwen4_exp",
        "qwen4_exp_text",
        "Qwen4ExpForConditionalGeneration",
    ],
    ..QWEN35
};

pub(crate) const INKLING: Architecture = Architecture {
    chat: |path, text, vision| crate::server::ChatAdapters::token_chat(
        path, crate::inkling::chat_markers(text), vision.then_some(crate::inkling::decode_image),
    ),
    compose: crate::inkling::compose,
    identifiers: &[
        "inkling2_loop",
        "inkling2_loop_text",
        "Inkling2LoopForConditionalGeneration",
        "Inkling2LoopForCausalLM",
    ],
    execution: Execution::Recurrent,
    sequence_storage: SequenceStorage::VisitRings,
    attention: LayerKind::Relative,
    experts: ExpertWeights::AllLayers,
    defaults: || RuntimeDefaults { pp_chunk: 0, l2_prefetch_mib: Some(0), kv_layout: KvLayout::Ring, reserve_gib: 0.5, elastic_reserve_gib: 0.375, image_limit: 4, ..Default::default() },
};

const REGISTERED: &[&Architecture] = &[&QWEN35, &QWEN4_EXP, &INKLING];

impl Architecture {
    pub(crate) fn resolve(root: &Value) -> Result<(&'static Self, &str)> {
        let fields = [
            ("text_config.model_type", &root["text_config"]["model_type"]),
            ("model_type", &root["model_type"]),
        ];
        let types = fields
            .into_iter()
            .filter_map(|(path, value)| value.as_str().map(|name| (path, name)));
        let lists = [
            (
                "text_config.architectures",
                &root["text_config"]["architectures"],
            ),
            ("architectures", &root["architectures"]),
        ];
        let architectures = lists.into_iter().flat_map(|(path, value)| {
            value
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(move |entry| entry.as_str().map(|name| (path, name)))
        });
        let mut found = None;
        let mut class = None;
        let mut identities = Vec::new();
        for (path, name) in types.chain(architectures) {
            identities.push((path, name));
            let Some(layout) = REGISTERED
                .iter()
                .copied()
                .find(|adapter| adapter.identifiers.contains(&name))
            else {
                continue;
            };
            if path.ends_with("architectures") {
                class.get_or_insert(name);
            }
            if let Some((other_path, other_name, other_layout)) = found {
                anyhow::ensure!(
                    layout == other_layout,
                    "conflicting checkpoint architectures: {other_path}={other_name:?}, {path}={name:?}"
                );
            } else {
                found = Some((path, name, layout));
            }
        }
        match found {
            Some((_, name, layout)) => Ok((layout, class.unwrap_or(name))),
            None if identities.is_empty() => {
                bail!("config.json is missing model_type and architectures")
            }
            None => {
                let fields = identities
                    .iter()
                    .map(|(key, value)| format!("{key}={value:?}"))
                    .collect::<Vec<_>>();
                bail!(
                    "unsupported checkpoint architecture ({})",
                    fields.join(", ")
                );
            }
        }
    }
}
