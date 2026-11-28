use super::{chat::TokenChat, *};
use crate::inkling::{Options, chat_markers, decode_image, start_worker};

pub async fn prepare_looped(
    path: &std::path::Path, text: Arc<Text>, options: Options,
    checkpoint: crate::config::CheckpointMetadata, queue: usize, mm: MmConfig,
) -> Result<ServingModel> {
    let vocab = checkpoint.model.vocab;
    let max_context = options.context;
    let chat = TokenChat {
        template: blaze_chat::MessageTemplate::load(&path.join("chat_template.jinja")),
        markers: chat_markers(&text),
        decode_image: (options.max_image_tokens > 0).then_some(decode_image),
    };
    let sched = start_worker(path.to_path_buf(), options, checkpoint, text.clone(), queue).await?;
    Ok(ServingModel {
        sched, text, grammars: None, max_context, vocab, mm,
        adapters: RequestAdapters { token_chat: Some(chat), embeddings: false },
    })
}
