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
