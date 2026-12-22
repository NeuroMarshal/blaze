pub(crate) mod mistral;
mod qwen;

use crate::config::{AttnConfig, GdnConfig, HcConfig, InklingLoop, LayerKind, MlpConfig, PleConfig, QsaConfig, RopeConfig, usize_of};
use crate::kv::{KvLayout, SequenceStorage};
use crate::launch::RuntimeDefaults;
use crate::layer_walk::{LayerWalk, TensorPartition};
use anyhow::{Result, anyhow, bail};
use serde_json::Value;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Readouts {
    pub logits: bool,
    pub constrained_sampling: bool,
    pub embeddings: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VisionBinding {
    Tower,
    NativePatches,
}

pub(crate) struct Composition {
    pub mistral: Option<mistral::Plan>,
    pub layers: Vec<LayerKind>,
    pub walk: LayerWalk,
    pub inkling_loop: Option<InklingLoop>,
    pub mlp: MlpConfig,
    pub gdn: Option<GdnConfig>,
    pub rope: RopeConfig,
    pub hc: Option<HcConfig>,
    pub ple: Option<PleConfig>,
    pub qsa: Option<QsaConfig>,
    pub max_positions: usize,
    pub mtp_layers: usize,
}

pub(crate) fn layer_types(t: &Value, n: usize, softmax: LayerKind) -> Result<Vec<LayerKind>> {
    let layers = match t.get("layer_types").and_then(Value::as_array) {
        Some(kinds) => kinds
            .iter()
            .map(|k| match k.as_str() {
                // Qwen4 / Qwen4-Exp names its softmax layers by their sparse indexer (QsaConfig)
                Some("full_attention" | "attention" | "qwen_sparse_attention" | "indexed_attention") => Ok(softmax),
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

#[derive(Debug)]
pub(crate) struct Architecture {
    pub chat: fn(&std::path::Path, &crate::text::Text, bool) -> crate::server::ChatAdapters,
    pub compose: fn(&Value, &Value, usize, LayerKind, &AttnConfig) -> Result<Composition>,
    pub identifiers: &'static [&'static str],
    pub readouts: Readouts,
    pub vision: VisionBinding,
    pub partition: TensorPartition,
    pub sequence_storage: SequenceStorage,
    pub attention: LayerKind,
    pub routed_layers: fn(&crate::weights::Checkpoint, usize) -> Result<Vec<usize>>,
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
    compose: qwen::decoder,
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
    readouts: Readouts { logits: true, constrained_sampling: true, embeddings: true },
    vision: VisionBinding::Tower,
    partition: TensorPartition::Decoder,
    sequence_storage: SequenceStorage::SharedPages,
    attention: LayerKind::Full,
    routed_layers: qwen::routed_layers,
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

pub(crate) const QWEN4: Architecture = Architecture {
    identifiers: &[
        "qwen4",
        "qwen4_text",
        "qwen4_moe",
        "qwen4_moe_text",
        "Qwen4ForConditionalGeneration",
        "Qwen4ForCausalLM",
        "Qwen4MoeForConditionalGeneration",
        "Qwen4MoeForCausalLM",
    ],
    ..QWEN35
};

const STANDARD_LOOP: Architecture = Architecture {
    compose: qwen::looped_decoder,
    identifiers: &[
        "standard_loop",
        "StandardLoopForCausalLM",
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
    readouts: Readouts { logits: false, constrained_sampling: false, embeddings: false },
    vision: VisionBinding::NativePatches,
    partition: TensorPartition::AttentionOnly,
    sequence_storage: SequenceStorage::VisitRings,
    attention: LayerKind::Relative,
    routed_layers: |_, layers| Ok((0..layers).collect()),
    defaults: || RuntimeDefaults { pp_chunk: 0, l2_prefetch_mib: Some(0), kv_layout: KvLayout::Ring, reserve_gib: 0.5, elastic_reserve_gib: 0.375, image_limit: 4, draft_tokens: Some(7), ..Default::default() },
};

const RELATIVE_DECODER: Architecture = Architecture {
    compose: crate::inkling::compose_sequential,
    identifiers: &[
        "relative_decoder",
        "RelativeDecoderForCausalLM",
    ],
    ..INKLING
};

const MISTRAL_LARGE5: Architecture = Architecture {
    identifiers: &["mistral_large5", "MistralLarge5ForConditionalGeneration"],
    compose: mistral::compose,
    chat: |_,_,_|crate::server::ChatAdapters::tekken(),
    routed_layers: |_, _| bail!("Mistral routed layers require the hybrid block plan"),
    defaults: || RuntimeDefaults {
        kv_dtype: crate::kv::KvDtype::Nvfp4FourOverSix,
        kv_rotate: crate::model::KvRotate::Off,
        draft_tokens: Some(3),
        mtp_head: crate::model::MtpHead::Binary,
        ..Default::default()
    },
    ..QWEN35
};

const REGISTERED: &[&Architecture] = &[&QWEN35, &QWEN4_EXP, &QWEN4, &STANDARD_LOOP, &INKLING, &RELATIVE_DECODER, &MISTRAL_LARGE5];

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
