use crate::config::{ExecutionKind, ModelConfig};
use crate::model::{KvDtype, PrefillAttention};
use crate::vision::VisionMode;
use anyhow::{Result, bail, ensure};
use clap::ValueEnum;
use serde_json::{Value, json};
use std::path::Path;

pub struct LaunchOptions<'a> {
    pub tp: usize,
    pub pp: usize,
    pub max_seqs: usize,
    pub context: Option<usize>,
    pub yarn_factor: Option<f64>,
    pub chunk: usize,
    pub kv_dtype: KvDtype,
    pub kv_host: bool,
    pub attention: PrefillAttention,
    pub expert_threads: usize,
    pub draft: Option<&'a Path>,
    pub speculation: &'a str,
    pub vision: VisionMode,
}

pub enum Executor {
    Layered,
    Looped(crate::inkling::Options),
}

pub struct LaunchPlan {
    pub checkpoint: ModelConfig,
    pub executor: Executor,
    pub effective: Value,
}

impl LaunchOptions<'_> {
    pub fn resolve(self, path: &Path) -> Result<LaunchPlan> {
        self.bind(ModelConfig::load(path)?)
    }

    fn bind(self, mut checkpoint: ModelConfig) -> Result<LaunchPlan> {
        let mut effective = json!({
            "kind": checkpoint.execution.name(),
            "architecture": checkpoint.architecture,
            "tensor_parallel": self.tp,
            "pipeline_stages": self.pp,
            "prefill_chunk": self.chunk,
            "kv_dtype": self.kv_dtype.name(),
            "kv_location": if self.kv_host { "host" } else { "device" },
        });
        let executor = match checkpoint.execution {
            ExecutionKind::Layered => {
                checkpoint.configure_context(self.yarn_factor, self.context)?;
                effective["context"] = json!(checkpoint.max_positions);
                effective["prefill_attention"] = json!(self.attention.to_possible_value().map(|v| v.get_name().to_owned()));
                effective["drafter"] = json!(self.draft.filter(|_| self.speculation != "none"));
                Executor::Layered
            }
            ExecutionKind::Looped => {
                ensure!(self.tp == 1 && (1..=2).contains(&self.pp),
                    "this checkpoint supports --pp 1 or --pp 2 with --tp 1");
                ensure!(self.max_seqs == 1, "this checkpoint supports --max-seqs 1");
                ensure!(matches!(self.speculation, "auto" | "none" | "draft" | "dflash"),
                    "this checkpoint supports DFlash2 via --draft-model");
                ensure!(!matches!(self.speculation, "draft" | "dflash") || self.draft.is_some(),
                    "--spec-method {} needs --draft-model", self.speculation);
                let draft = self.draft.filter(|_| self.speculation != "none");
                let context = self.context.unwrap_or(checkpoint.max_positions);
                ensure!((2..=checkpoint.max_positions).contains(&context) && context < i32::MAX as usize,
                    "context must be within 2..={}", checkpoint.max_positions);
                ensure!((1..=2048).contains(&self.chunk), "this checkpoint requires --chunk in 1..=2048");
                ensure!(draft.is_none() || self.chunk >= 8, "DFlash2 needs a chunk of at least eight tokens");
                let kv_dtype = match self.kv_dtype {
                    KvDtype::Bf16 => crate::inkling::KvDtype::Bf16,
                    KvDtype::Nvfp4 => crate::inkling::KvDtype::Nvfp4,
                    KvDtype::Nvfp4FourOverSix => crate::inkling::KvDtype::Nvfp4FourOverSix,
                    dtype => bail!("KV cache dtype {dtype:?} is unavailable for this checkpoint"),
                };
                let prefill_attention = match self.attention {
                    PrefillAttention::Auto => crate::inkling::PrefillAttention::Tensor,
                    PrefillAttention::Split => crate::inkling::PrefillAttention::Scalar,
                };
                effective["context"] = json!(context);
                effective["prefill_attention"] = json!(prefill_attention.to_possible_value().map(|v| v.get_name().to_owned()));
                effective["drafter"] = json!(draft);
                Executor::Looped(crate::inkling::Options {
                    device: 0,
                    gpus: self.pp,
                    context,
                    expert_cache_mib: 0,
                    expert_threads: Some(self.expert_threads),
                    host_kv: self.kv_host,
                    kv_dtype,
                    prefill_attention,
                    draft: draft.map(Path::to_owned),
                    dspark_tokens: 0,
                    dspark_head_vocab: 0,
                    prefill_chunk: self.chunk,
                    max_image_tokens: if self.vision == VisionMode::Off { 0 } else { 1024 },
                })
            }
        };
        Ok(LaunchPlan { checkpoint, executor, effective })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options() -> LaunchOptions<'static> {
        LaunchOptions {
            tp: 1, pp: 2, max_seqs: 1, context: Some(8192), yarn_factor: None, chunk: 1024,
            kv_dtype: KvDtype::Nvfp4FourOverSix, kv_host: false, attention: PrefillAttention::Auto,
            expert_threads: 8, draft: Some(Path::new("draft")), speculation: "auto", vision: VisionMode::Off,
        }
    }

    #[test]
    fn launch_options_validate_and_bind_at_startup() -> Result<()> {
        let text = json!({
            "hidden_size": 256, "num_hidden_layers": 4, "vocab_size": 1024,
            "num_attention_heads": 4, "max_position_embeddings": 32768, "intermediate_size": 128,
            "n_routed_experts": 8, "num_experts_per_tok": 2,
            "loop_config": {"core_start": 1, "core_end": 3, "num_passes": 2, "gate_rank": 32},
            "sliding_window_size": 256, "local_layer_ids": [0, 2]
        });
        let layered = ModelConfig::from_json(&json!({"model_type": "qwen3_5", "text_config": text}))?;
        let looped = ModelConfig::from_json(&json!({"model_type": "inkling2_loop", "text_config": text}))?;
        let plan = LaunchOptions { tp: 2, pp: 1, ..options() }.bind(layered)?;
        assert!(matches!(plan.executor, Executor::Layered));
        assert_eq!(plan.effective["context"], 8192);

        let plan = LaunchOptions { speculation: "none", ..options() }.bind(looped.clone())?;
        let Executor::Looped(opts) = plan.executor else { panic!("expected looped executor") };
        assert_eq!(opts.gpus, 2);
        assert_eq!(opts.context, 8192);
        assert_eq!(opts.kv_dtype, crate::inkling::KvDtype::Nvfp4FourOverSix);
        assert_eq!(opts.prefill_attention, crate::inkling::PrefillAttention::Tensor);
        assert!(opts.draft.is_none());
        assert!(LaunchOptions { tp: 2, ..options() }.bind(looped.clone()).is_err());
        assert!(LaunchOptions { kv_dtype: KvDtype::Fp8, ..options() }.bind(looped).is_err());
        Ok(())
    }
}
