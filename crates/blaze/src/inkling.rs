mod config;
pub use config::InklingLoop;
pub(crate) use config::{compose, compose_sequential};
mod cpu;
mod dspark;
mod dflash;
mod cuda;
mod forward;
pub(crate) mod weights;
pub use forward::{Model, Options, Sequence};
mod generate;
pub use generate::{generate, tokenize_prompt};
mod vision;
pub(crate) use generate::start_worker;
pub(crate) use vision::decode_image;

pub use crate::kv::KvDtype;
pub use crate::attention::PrefillAttention;

impl Options {
    pub(crate) fn from_launch(
        launch: &crate::launch::LaunchOptions<'_>, limits: crate::launch::DraftLimits, runtime: crate::launch::RuntimeDefaults,
        model: &crate::config::ModelConfig,
    ) -> anyhow::Result<Self> {
        use crate::speculation::Method;
        use crate::vision::VisionMode;
        use anyhow::ensure;

        ensure!(!launch.remote_stage, "this checkpoint requires local pipeline stages");
        ensure!(launch.vision != VisionMode::Cpu, "this checkpoint requires --vision gpu, auto or off");
        ensure!(launch.host_cache_rows == 0,
            "--prompt-cache-host-slots {}: relative Attention has no host-RAM prefix state tier", launch.host_cache_rows);
        ensure!(launch.yarn_factor.is_none_or(|factor| factor == 1.0),
            "YaRN cannot scale this checkpoint's relative attention");
        ensure!(launch.speculation != Method::Eagle,
            "this execution plan does not support --spec-method {}", launch.speculation);
        let draft = launch.draft.filter(|_| launch.speculation.uses_external_draft());
        let requested_context = launch.context.unwrap_or(model.max_positions);
        let context = requested_context.min(launch.kv_tokens.unwrap_or(usize::MAX));
        ensure!((2..=model.max_positions).contains(&context) && context < i32::MAX as usize,
            "context must be within 2..={}", model.max_positions);
        ensure!((1..=2048).contains(&launch.chunk), "this checkpoint requires --chunk in 1..=2048");
        ensure!(draft.is_none() || launch.chunk >= 8, "DFlash2 needs a chunk of at least eight tokens");
        validate_kv_dtype(runtime.kv_dtype)?;
        ensure!(runtime.pp_chunk == 0,
            "--pp-chunk {}: recurrent pipeline stages pass a complete batch with its residual history", runtime.pp_chunk);
        ensure!(runtime.l2_prefetch_mib.unwrap_or(0) == 0,
            "--l2-prefetch-mib: recurrent Linear has no side-stream weight prefetch binding");
        ensure!(launch.mtp_head_cands.unwrap_or(0) == 0,
            "--mtp-head-cands {}: the recurrent draft head scores contiguous vocabulary rows and cannot gather candidate IDs", launch.mtp_head_cands.unwrap_or(0));
        ensure!(runtime.mtp_head == crate::model::MtpHead::Full,
            "--mtp-head {}: the recurrent draft head only supports the full vocabulary head", runtime.mtp_head.name());
        ensure!(matches!(runtime.prefill_a16, crate::model::PrefillA16::None),
            "--prefill-a16 {:?}: relative Attention binds BF16 projections and has no NVFP4 input precision override", runtime.prefill_a16);
        ensure!(matches!(runtime.kv_rotate, crate::model::KvRotate::Auto | crate::model::KvRotate::Off),
            "--kv-rotate {:?}: relative Attention reads unrotated K/V rows", runtime.kv_rotate);
        ensure!(runtime.verify_attention == crate::model::VerifyAttention::Auto,
            "--verify-attention {:?}: relative Attention has no dense causal verify kernel", runtime.verify_attention);
        ensure!(draft.is_some() || matches!(runtime.gemm, crate::linear::GemmRoute::Auto | crate::linear::GemmRoute::Bf16),
            "--gemm {:?}: relative decoder Linear projections bind BF16 weights", runtime.gemm);
        ensure!(runtime.bf16_weights == crate::linear::Bf16Weights::Bf16,
            "--bf16-weights {}: relative decoder Linear projections bind BF16 weights", runtime.bf16_weights.name());
        ensure!(runtime.attn_f16_acc.fp16() != Some(true),
            "--attn-f16-acc {:?}: relative Attention accumulates in FP32", runtime.attn_f16_acc);
        let limit = limits.tokens;
        let dspark_tokens = if launch.speculation == Method::Mtp {
            ensure!(launch.draft.is_none() && launch.mtp_model.is_none(),
                "this MTP operation uses the draft tensors in the target checkpoint");
            ensure!(model.mtp_layers > 0, "the checkpoint has no MTP layers");
            limit.min(7)
        } else {
            0
        };
        Ok(Self {
            graphs: launch.graphs,
            adaptive_verify: false,
            device: 0,
            gpus: launch.pp,
            tensor_ranks: launch.tp,
            context,
            max_seqs: launch.max_seqs,
            cache_rows: launch.cache_rows,
            expert_cache_mib: 0,
            kv_tokens: launch.kv_tokens,
            experts: launch.experts.clone(),
            reserve_bytes: (runtime.reserve_gib * (1u64 << 30) as f64) as usize,
            elastic_headroom: (runtime.elastic_reserve_gib * (1u64 << 30) as f64) as usize,
            gemm: runtime.gemm,
            dflash_tokens: limit,
            host_kv: launch.kv_host,
            kv_dtype: runtime.kv_dtype,
            kv_layout: runtime.kv_layout,
            prefill_attention: runtime.attention,
            draft: draft.map(std::path::Path::to_owned),
            lookup_draft: launch.speculation.lookup(limit),
            suffix_assist: if limit > 0 && (draft.is_some() || dspark_tokens > 0) { limits.suffix_assist } else { 0 },
            dspark_tokens,
            dspark_head_vocab: launch.mtp_head_vocab,
            dspark_window: (launch.mtp_window > 0).then_some(launch.mtp_window),
            prefill_chunk: launch.chunk,
            prefill_step: launch.chunk,
            max_image_tokens: if launch.vision == VisionMode::Off { 0 } else { 1024 },
        })
    }
}

pub(crate) fn chat_markers(text: &crate::text::Text) -> anyhow::Result<blaze_chat::TokenChatMarkers> {
    let id = |token| text.token_id(token).ok_or_else(|| anyhow::anyhow!("tokenizer is missing {token}"));
    Ok(blaze_chat::TokenChatMarkers {
        assistant: id("<|message_model|>")?,
        reasoning: id("<|content_thinking|>")?,
        content: id("<|content_text|>")?,
        invoke: id("<|content_invoke_tool_json|>")?,
        end: id("<|end_message|>")?,
    })
}

pub(crate) fn validate_kv_dtype(dtype: KvDtype) -> anyhow::Result<()> {
    anyhow::ensure!(matches!(dtype, KvDtype::Bf16 | KvDtype::Nvfp4 | KvDtype::Nvfp4FourOverSix),
        "KV cache dtype {} is unavailable for this checkpoint", dtype.name());
    Ok(())
}
