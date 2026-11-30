use crate::config::LayerKind;
use crate::kv::KvLayout;
use anyhow::{Result, bail};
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

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Architecture {
    pub identifiers: &'static [&'static str],
    pub execution: Execution,
    pub attention: LayerKind,
    pub experts: ExpertWeights,
    pub kv_layout: KvLayout,
}

pub(crate) const QWEN35: Architecture = Architecture {
    identifiers: &["qwen3_5", "qwen3_5_text", "qwen3_5_moe", "qwen3_5_moe_text",
        "Qwen3_5ForConditionalGeneration", "Qwen3_5ForCausalLM", "Qwen3_5MoeForConditionalGeneration", "Qwen3_5MoeForCausalLM"],
    execution: Execution::Layered,
    attention: LayerKind::Full,
    experts: ExpertWeights::PerLayer,
    kv_layout: KvLayout::Paged,
};

const QWEN4_EXP: Architecture = Architecture {
    identifiers: &["qwen4_exp", "qwen4_exp_text", "Qwen4ExpForConditionalGeneration"],
    ..QWEN35
};

pub(crate) const INKLING: Architecture = Architecture {
    identifiers: &["inkling2_loop", "inkling2_loop_text", "Inkling2LoopForConditionalGeneration", "Inkling2LoopForCausalLM"],
    execution: Execution::Recurrent,
    attention: LayerKind::Relative,
    experts: ExpertWeights::AllLayers,
    kv_layout: KvLayout::Ring,
};

const REGISTERED: &[&Architecture] = &[&QWEN35, &QWEN4_EXP, &INKLING];

impl Architecture {
    pub(crate) fn resolve(root: &Value) -> Result<(&'static Self, &str)> {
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
            let Some(layout) = REGISTERED.iter().copied().find(|adapter| adapter.identifiers.contains(&name)) else {
                continue;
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
