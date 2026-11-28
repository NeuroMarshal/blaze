use super::{chat::TokenChat, *};
use crate::inkling::{Options, chat_markers, decode_image, start_worker};
use anyhow::ensure;

pub struct Config {
    pub path: std::path::PathBuf,
    pub options: Options,
    pub checkpoint: crate::config::CheckpointMetadata,
    pub service: ServeConfig,
    pub queue: usize,
    pub media: MmConfig,
}

pub async fn serve(config: Config) -> Result<()> {
    let Config { path, options, checkpoint, service, queue, media } = config;
    ensure!(service.default_max_tokens > 0 && queue > 0, "generation budget and queue must be positive");
    let early = super::listen(&service.host, service.port).await?;
    let text = Arc::new(Text::load(&path)?);
    let vocab = checkpoint.model.vocab;
    let max_context = options.context;
    let chat = TokenChat {
        template: blaze_chat::MessageTemplate::load(&path.join("chat_template.jinja")),
        markers: chat_markers(&text),
        decode_image: (options.max_image_tokens > 0).then_some(decode_image),
    };
    let sched = start_worker(path.clone(), options, checkpoint, text.clone(), queue).await?;
    let result = super::serve_with(early, sched.clone(), &path, text, None, service, max_context, vocab, media, RequestAdapters { token_chat: Some(chat), embeddings: false }).await;
    sched.shutdown();
    result
}
