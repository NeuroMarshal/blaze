mod cpu;
mod dspark;
mod dflash;
mod cuda;
mod forward;
pub(crate) mod weights;
pub use forward::{Model, Options, Sequence};
mod generate;
pub use generate::{generate, render_chat, tokenize_prompt};
mod vision;
pub(crate) use generate::inputs_from_tokens;
pub(crate) use vision::decode_image;

pub use crate::kv::KvDtype;
pub use crate::attention::PrefillAttention;

pub(crate) fn validate_kv_dtype(dtype: KvDtype) -> anyhow::Result<()> {
    anyhow::ensure!(matches!(dtype, KvDtype::Bf16 | KvDtype::Nvfp4 | KvDtype::Nvfp4FourOverSix),
        "KV cache dtype {} is unavailable for this checkpoint", dtype.name());
    Ok(())
}
