use crate::engine::Engine;
use crate::sched::{SchedConfig, Scheduler};
use crate::server::{self, MmConfig, ServingModel};
use crate::text::Text;
use crate::config::{CheckpointMetadata, ModelConfig};
use crate::attention::PrefillAttention;
use crate::kv::{KvDtype, KvLayout};
use crate::layer_walk::PipelineLayout;
pub use crate::speculation::{DraftLimits, DraftOverrides, Method};
use crate::vision::{self, EncoderBatch, VisionMode};
use anyhow::{Result, ensure};
use clap::ValueEnum;
use serde_json::{Value, json};
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug)]
pub struct RuntimeDefaults {
    pub ple_threads: usize,
    pub ple_cache_gib: f64,
    pub pp_chunk: usize,
    pub l2_prefetch_mib: Option<usize>,
    pub reserve_gib: f64,
    pub elastic_reserve_gib: f64,
    pub image_limit: usize,
    pub draft_tokens: Option<usize>,
    pub kv_rotate: crate::model::KvRotate,
    pub gemm: crate::linear::GemmRoute,
    pub prefill_a16: crate::model::PrefillA16,
    pub verify_attention: crate::model::VerifyAttention,
    pub attn_f16_acc: crate::attention::Accumulation,

    pub kv_layout: KvLayout,
    pub kv_dtype: KvDtype,
    pub attention: PrefillAttention,
}

impl Default for RuntimeDefaults {
    fn default() -> Self {
        Self {
            ple_threads: 64, ple_cache_gib: 4.0,
            pp_chunk: 512, l2_prefetch_mib: None,
            reserve_gib: 0.8, elastic_reserve_gib: 0.8, image_limit: 999, draft_tokens: None,
            kv_rotate: Default::default(), gemm: Default::default(), prefill_a16: Default::default(),
            verify_attention: Default::default(), attn_f16_acc: Default::default(),
            kv_layout: Default::default(), kv_dtype: Default::default(), attention: Default::default(),
        }
    }
}

#[derive(Clone, Copy, Default)]
pub struct RuntimeOverrides {
    pub ple_threads: Option<usize>,
    pub ple_cache_gib: Option<f64>,
    pub pp_chunk: Option<usize>,
    pub l2_prefetch_mib: Option<usize>,
    pub reserve_gib: Option<f64>,
    pub kv_rotate: Option<crate::model::KvRotate>,
    pub gemm: Option<crate::linear::GemmRoute>,
    pub prefill_a16: Option<crate::model::PrefillA16>,
    pub verify_attention: Option<crate::model::VerifyAttention>,
    pub attn_f16_acc: Option<crate::attention::Accumulation>,

    pub kv_layout: Option<KvLayout>,
    pub kv_dtype: Option<KvDtype>,
    pub attention: Option<PrefillAttention>,
}

impl RuntimeOverrides {
    pub fn resolve(self, model: &ModelConfig) -> Result<RuntimeDefaults> {
        let defaults = model.runtime_defaults();
        let kv_layout = self.kv_layout.unwrap_or(defaults.kv_layout);
        model.sequence_storage().validate(kv_layout)?;
        let ple_threads = self.ple_threads.unwrap_or(defaults.ple_threads);
        let ple_cache_gib = self.ple_cache_gib.unwrap_or(defaults.ple_cache_gib);
        ensure!(self.ple_threads.is_none() || model.ple.is_some(), "--ple-threads: the operation graph has no PLE row reader");
        ensure!(self.ple_cache_gib.is_none() || model.ple.is_some(), "--ple-cache-gib: the operation graph has no PLE row cache");
        ensure!((1..=i32::MAX as usize).contains(&ple_threads), "--ple-threads: PLE requires a positive 32-bit worker count");
        ensure!(ple_cache_gib.is_finite() && ple_cache_gib >= 0.0 && ple_cache_gib < usize::MAX as f64 / (1u64 << 30) as f64,
            "--ple-cache-gib: PLE row cache size must fit a nonnegative byte count");
        Ok(RuntimeDefaults {
            ple_threads, ple_cache_gib,
            pp_chunk: self.pp_chunk.unwrap_or(defaults.pp_chunk),
            l2_prefetch_mib: self.l2_prefetch_mib.or(defaults.l2_prefetch_mib),
            reserve_gib: self.reserve_gib.unwrap_or(defaults.reserve_gib),
            elastic_reserve_gib: self.reserve_gib.unwrap_or(defaults.elastic_reserve_gib),
            image_limit: defaults.image_limit,
            draft_tokens: defaults.draft_tokens,
            kv_rotate: self.kv_rotate.unwrap_or(defaults.kv_rotate),
            gemm: self.gemm.unwrap_or(defaults.gemm),
            prefill_a16: self.prefill_a16.unwrap_or(defaults.prefill_a16),
            verify_attention: self.verify_attention.unwrap_or(defaults.verify_attention),
            attn_f16_acc: self.attn_f16_acc.unwrap_or(defaults.attn_f16_acc),

            kv_layout,
            kv_dtype: self.kv_dtype.unwrap_or(defaults.kv_dtype),
            attention: self.attention.unwrap_or(defaults.attention),
        })
    }
}

pub struct LaunchOptions<'a> {
    pub graphs: bool,
    pub tp: usize,
    pub pp: usize,
    pub remote_stage: bool,
    pub max_seqs: usize,
    pub cache_rows: usize,
    pub context: Option<usize>,
    pub yarn_factor: Option<f64>,
    pub chunk: usize,
    pub runtime: RuntimeOverrides,
    pub kv_host: bool,
    pub kv_tokens: Option<usize>,
    pub experts: crate::expert_runtime::ExpertOptions,
    pub draft: Option<&'a Path>,
    pub mtp_model: Option<&'a Path>,
    pub mtp_head_vocab: usize,
    pub mtp_head_cands: Option<usize>,
    pub speculation: Method,
    pub mtp_window: usize,
    pub draft_limits: DraftOverrides,
    pub draft_head: crate::drafter::HeadPlacement,
    pub vision: VisionMode,
}

enum Executor {
    Layered,
    Looped(crate::inkling::Options),
}

pub struct PreparedCheckpoint {
    pub(crate) metadata: CheckpointMetadata,
    pub(crate) pipeline: PipelineLayout,
    context_bound: bool,
}

impl PreparedCheckpoint {
    pub fn new(metadata: CheckpointMetadata, stages: usize, tensor_ranks: usize) -> Result<Self> {
        let pipeline = metadata.model.walk.pipeline(stages, tensor_ranks)?;
        Ok(Self { metadata, pipeline, context_bound: false })
    }

    pub(crate) fn bind_context(&mut self, factor: Option<f64>, limit: Option<usize>) -> Result<()> {
        if !self.context_bound {
            self.metadata.model.configure_context(factor, limit)?;
            self.context_bound = true;
        }
        Ok(())
    }
}

pub struct LaunchPlan {
    checkpoint: PreparedCheckpoint,
    executor: Executor,
    pub draft_limits: DraftLimits,
    pub speculation: Method,
    pub mtp_head_cands: usize,
    pub mtp_window: usize,
    pub effective: Value,
    pub runtime: RuntimeDefaults,
}

impl LaunchOptions<'_> {
    pub fn resolve(self, path: &Path) -> Result<LaunchPlan> {
        use crate::drafter::{HeadPlacement, Kind};
        let checkpoint = CheckpointMetadata::load(path)?;
        let external = self.speculation.uses_external_draft();
        let kind = self.draft.filter(|_| external).map(crate::drafter::kind).transpose()?;
        if let Some(kind) = kind {
            ensure!(!matches!((self.speculation, kind), (Method::Eagle, Kind::DFlash) | (Method::Dflash, Kind::Eagle)),
                "--spec-method {} conflicts with the {:?} operation registered by --draft-model", self.speculation, kind);
            ensure!(kind != Kind::Eagle || !checkpoint.model.uses_looped_executor(),
                "--draft-model selects EAGLE-4, which requires target activation taps unavailable in the recurrent executor");
        }
        ensure!(self.draft_head == HeadPlacement::Auto || kind == Some(Kind::Eagle),
            "--draft-head-vram controls placement of the EAGLE-4 vocabulary head and requires an active EAGLE-4 drafter");
        self.bind(checkpoint, kind)
    }

    fn bind(mut self, checkpoint: CheckpointMetadata, kind: Option<crate::drafter::Kind>) -> Result<LaunchPlan> {
        let model = &checkpoint.model;
        ensure!(!self.speculation.needs_checkpoint() || self.draft.is_some(),
            "--spec-method {} needs --draft-model", self.speculation);
        let looped = model.uses_looped_executor();
        let runtime = self.runtime.resolve(model)?;
        let explicit_mtp = self.speculation == Method::Mtp;
        if self.speculation == Method::Auto && self.mtp_window > 0 && self.draft.is_none() {
            self.speculation = Method::Mtp;
        }
        ensure!(self.speculation != Method::Mtp || self.draft.is_none(),
            "--spec-method mtp uses the target MTP head and cannot bind --draft-model");
        let capacity = if looped { self.chunk } else { usize::MAX };
        let draft_limits = self.draft_limits.resolve(self.speculation, kind, runtime.draft_tokens, capacity)?;
        let mut effective = json!({
            "speculation": self.speculation.to_string(),
            "max_verify": draft_limits.verify,
            "draft_tokens": draft_limits.tokens,
            "draft_tree_width": draft_limits.tree_width,
            "suffix_assist": draft_limits.suffix_assist,
            "kind": if looped { "looped" } else { "layered" },
            "architecture": model.architecture,
            "tensor_parallel": self.tp,
            "pipeline_stages": self.pp,
            "prefill_chunk": self.chunk,
            "prefill_attention": runtime.attention.to_possible_value().map(|v| v.get_name().to_owned()),
            "kv_dtype": runtime.kv_dtype.name(),
            "kv_layout": runtime.kv_layout.name(),
            "kv_host_requested": self.kv_host,
            "graphs_requested": self.graphs,
        });
        model.validate_tensor_parallel(self.tp)?;
        let mut checkpoint = PreparedCheckpoint::new(checkpoint, self.pp, self.tp)?;
        let executor = match looped {
            false => {
                checkpoint.bind_context(self.yarn_factor, self.context)?;
                effective["context"] = json!(checkpoint.metadata.model.max_positions);
                effective["drafter"] = json!(self.draft.filter(|_| self.speculation.uses_external_draft()));
                Executor::Layered
            }
            true => {
                let options = crate::inkling::Options::from_launch(&self, draft_limits, runtime, &checkpoint.metadata.model)?;
                effective["context"] = json!(options.context);
                effective["drafter"] = json!(options.draft.as_deref());
                Executor::Looped(options)
            }
        };
        let (mtp_window, mtp_head_cands) = if !looped && self.speculation == Method::Mtp {
            let window = if self.mtp_window == 0 { 8192 } else { self.mtp_window };
            let cands = self.mtp_head_cands.unwrap_or(if explicit_mtp && self.mtp_head_vocab == 0 { 32768 } else { 0 });
            (window, cands)
        } else { (0, 0) };
        effective["mtp_window"] = json!(mtp_window);
        effective["mtp_head_cands"] = json!(mtp_head_cands);
        Ok(LaunchPlan { checkpoint, executor, effective, runtime, draft_limits, speculation: self.speculation, mtp_window, mtp_head_cands })
    }
}

pub struct ServingOptions<'a> {
    pub step_tokens: usize,
    pub adaptive_verify: bool,
    pub queue: usize,
    pub vision: VisionMode,
    pub vision_threads: Option<usize>,
    pub processor_kwargs: Option<&'a str>,
    pub image_limit: &'a str,
    pub encoder_batch: EncoderBatch,
    pub low_detail_pixels: u64,
    pub fetch_timeout: Duration,
    pub fetch_max_bytes: usize,
    pub media_domains: Vec<String>,
}

impl LaunchPlan {
    pub fn uses_layered_engine(&self) -> bool {
        matches!(&self.executor, Executor::Layered)
    }

    pub fn prepare_serving(
        self, runtime: &tokio::runtime::Runtime, path: &Path, options: ServingOptions<'_>,
        load_layered: impl FnOnce(PreparedCheckpoint, RuntimeDefaults, usize) -> Result<Engine>,
    ) -> Result<ServingModel> {
        let stage = crate::logging::stage("tokenizer and chat template");
        let text = Arc::new(Text::load(path)?);
        let vocab = self.checkpoint.metadata.model.vocab;
        stage.done(format!("vocabulary {vocab}, end tokens {:?}", text.eos));

        let mm_kwargs: vision::Overrides = match options.processor_kwargs.filter(|s| !s.trim().is_empty()) {
            Some(j) => vision::Overrides::parse(&serde_json::from_str(j).map_err(|e| anyhow::anyhow!("--mm-processor-kwargs: {e}"))?)
                .map_err(|e| anyhow::anyhow!("--mm-processor-kwargs: {e}"))?,
            None => Default::default(),
        };
        let images = if options.image_limit.trim().is_empty() { self.runtime.image_limit } else {
            server::parse_limit(options.image_limit).map_err(anyhow::Error::msg)?
        };
        if let Some(threads) = options.vision_threads {
            ensure!((1..=i32::MAX as usize).contains(&threads), "--vision-threads: CPU vision encoder requires a positive 32-bit thread count");
            ensure!(matches!(options.vision, VisionMode::Cpu | VisionMode::Auto) && self.uses_layered_engine(),
                "--vision-threads: this vision binding has no CPU encoder for the requested mode");
        }
        let chat = self.checkpoint.metadata.model.chat_adapters(path, &text, options.vision != VisionMode::Off);
        let (sched, grammars, context, tower) = match self.executor {
            Executor::Looped(mut model) => {
                model.adaptive_verify = options.adaptive_verify;
                model.prefill_step = model.prefill_step.min(options.step_tokens);
                mm_kwargs.validate_native_patches().map_err(|reason| anyhow::anyhow!("--mm-processor-kwargs: {reason}"))?;
                ensure!(options.encoder_batch.images <= 1 && options.encoder_batch.patches == 0,
                    "--mm-encoder-batch / --mm-encoder-patches: the native patch encoder runs one complete image per pass");
                let context = model.context;
                let sched = runtime.block_on(crate::inkling::start_worker(
                    path.to_owned(), model, self.checkpoint, text.clone(), options.queue,
                ))?;
                (sched, None, context, None)
            }
            Executor::Layered => {
                // the grammar compiler of structured outputs and forced tool calls (llguidance's token trie: about 1.5 s for a
                // 248k vocabulary) works next to the load
                let grammar_job = {
                    let (path, eos) = (path.join("tokenizer.json"), text.eos.clone());
                    std::thread::Builder::new().name("grammars".into()).spawn(move || {
                        let t0 = Instant::now();
                        (crate::structured::Grammars::load(&path, &eos, vocab), t0.elapsed().as_secs_f64())
                    })?
                };
                let tower = vision::TowerPlan::prepare(path, options.vision, mm_kwargs.max_pixels)?;
                let vision_bytes = tower.as_ref().map_or(0, vision::TowerPlan::vram);
                let e = load_layered(self.checkpoint, self.runtime, vision_bytes)?;
                // Auto checks remaining VRAM after the target model loads.
                let cores = std::thread::available_parallelism().map_or(8, |n| n.get());
                let st = (options.vision != VisionMode::Off).then(|| crate::logging::stage(format!("vision tower ({})", format!("{:?}", options.vision).to_lowercase())));
                let tower = tower.map(|plan| plan.load(path, options.vision_threads.unwrap_or((cores / 2).max(4)),
                    e.input_device(), options.encoder_batch)).transpose()?;
                if let Some(st) = st {
                    st.done(if tower.is_some() { "" } else { "none in the checkpoint" });
                }
                let max_context = e.info.ctx_stride;
                let cfg = SchedConfig::for_launch(self.speculation, self.draft_limits, self.mtp_head_cands > 0, &e.info, &text,
                    options.step_tokens, options.queue, options.adaptive_verify)?;
                let sched = Scheduler::start(e, cfg);
                let grammars = {
                    let st = (!grammar_job.is_finished()).then(|| crate::logging::stage("grammar compiler (finishing)"));
                    let (grammars, secs) = grammar_job.join().map_err(|_| anyhow::anyhow!("the grammar compiler panicked"))?;
                    if let Some(st) = st {
                        st.done("");
                    }
                    match grammars {
                        Ok(g) => {
                            eprintln!("blaze: grammar compiler (structured outputs, forced tool calls) ready in {secs:.2} s, next to the load");
                            Some(g)
                        }
                        Err(e) => {
                            eprintln!("blaze: structured outputs disabled: {e}");
                            None
                        }
                    }
                };
                (sched, grammars, max_context, tower.map(Arc::new))
            }
        };
        let media = MmConfig::new(tower, mm_kwargs, images, options.low_detail_pixels, options.fetch_timeout,
            options.fetch_max_bytes, options.media_domains);
        Ok(ServingModel::new(sched, text, grammars, context, vocab, media, chat))
    }

    pub fn generate(
        self, path: &Path, text: Arc<Text>, prompt: &str, max_tokens: usize, logits: bool,
        load_layered: impl FnOnce(PreparedCheckpoint, RuntimeDefaults) -> Result<Engine>,
    ) -> Result<()> {
        ensure!(max_tokens > 0, "--max-tokens must be positive");
        let decode_log = std::env::var("BLAZE_DECODE_LOG").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
        let profile = std::env::var_os("BLAZE_PROFILE_DECODE").is_some();
        let diagnostics = logits || profile || decode_log > 0;
        match self.executor {
            Executor::Looped(mut options) => {
                ensure!(!logits, "--logits requires a readout with vocabulary scores");
                options.max_seqs = 1;
                options.cache_rows = 0;
                let rt = tokio::runtime::Builder::new_current_thread().build()?;
                let sched = rt.block_on(crate::inkling::start_worker(path.to_owned(), options, self.checkpoint, text.clone(), 1))?;
                run_prompt(sched, &text, prompt, max_tokens)
            }
            Executor::Layered => {
                let e = load_layered(self.checkpoint, self.runtime)?;
                if diagnostics {
                    ensure!(self.speculation == Method::None,
                        "per-step decode diagnostics require single-token execution, incompatible with the requested drafter");
                    return generate_diagnostics(e, &text, prompt, max_tokens, logits, profile, decode_log);
                }
                let cfg = SchedConfig::for_launch(self.speculation, self.draft_limits, self.mtp_head_cands > 0,
                    &e.info, &text, e.info.max_chunk, 1, false)?;
                run_prompt(Scheduler::start(e, cfg), &text, prompt, max_tokens)
            }
        }
    }
}

fn run_prompt(scheduler: Scheduler, text: &Text, prompt: &str, max_tokens: usize) -> Result<()> {
    use crate::sched::{Finish, GenEvent, GenRequest};
    let ids = text.encode(prompt)?;
    let n = ids.len();
    ensure!(n > 0, "generation needs a non-empty prompt");
    let params = crate::sampler::SamplingParams { temperature: 0.0, ..Default::default() };
    let (events, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let mut req = GenRequest::new(ids.into_iter().map(i64::from).collect(), params, events, Default::default());
    req.max_tokens = max_tokens;
    req.stop_ids = text.eos.iter().map(|&id| i32::try_from(id)).collect::<Result<_, _>>()?;
    let started = Instant::now();
    scheduler.submit(req).map_err(|err| anyhow::anyhow!("generation admission failed: {err:?}"))?;
    let mut first = None;
    let mut count = 0usize;
    let mut decode = text.stream_decoder();
    let mut stdout = std::io::stdout().lock();
    if n <= 200 {
        write!(stdout, "{prompt}")?;
    }
    loop {
        match rx.blocking_recv() {
            Some(GenEvent::Token(id, _)) => {
                first.get_or_insert_with(Instant::now);
                count += 1;
                if let Some(piece) = decode(u32::try_from(id)?)? {
                    write!(stdout, "{piece}")?;
                    stdout.flush()?;
                }
            }
            Some(GenEvent::Started { .. }) => {}
            Some(GenEvent::Done(Finish::Length | Finish::Stop)) => break,
            Some(GenEvent::Done(Finish::Cancelled)) => anyhow::bail!("generation cancelled"),
            Some(GenEvent::Embedding(_)) => anyhow::bail!("generation returned an embedding"),
            Some(GenEvent::Error(reason)) => anyhow::bail!("{reason}"),
            None => anyhow::bail!("generation worker exited before completion"),
        }
    }
    writeln!(stdout)?;
    let first = first.unwrap_or_else(Instant::now);
    let prefill = first.duration_since(started).as_secs_f64();
    let elapsed = first.elapsed().as_secs_f64();
    let decoded = count.saturating_sub(1);
    eprintln!("blaze: prompt {n} tokens in {prefill:.2} s ({:.0} tok/s), {decoded} tokens decoded in {elapsed:.2} s ({:.1} tok/s)",
        n as f64 / prefill.max(1e-9), decoded as f64 / elapsed.max(1e-9));
    Ok(())
}

fn generate_diagnostics(mut e: Engine, text: &Text, prompt: &str, max_tokens: usize,
                        logits: bool, profile: bool, every: usize) -> Result<()> {
    let ids: Vec<i64> = text.encode(prompt)?.into_iter().map(i64::from).collect();
    let mut seq = e.open()?;
    let t1 = Instant::now();
    let next = e.prefill(&mut seq, &ids)?;
    let prefill = t1.elapsed().as_secs_f64();
    let mut out = vec![next as u32];
    let stdout = std::io::stdout();
    if ids.len() > 200 {
        eprintln!("blaze: prompt of {} tokens", ids.len());
        print!("{}", text.decode(&out)?);
    } else {
        print!("{prompt}{}", text.decode(&out)?);
    }
    stdout.lock().flush()?;
    if logits {
        show_top(&e, text)?;
    }
    // BLAZE_PROFILE_DECODE: profile the decode only (nsys --capture-range=cudaProfilerApi)
    if profile {
        crate::gpu::profiler(true)?;
    }
    let t2 = Instant::now();
    // BLAZE_DECODE_LOG=N: decode speed of every N tokens on stderr
    let mut lap = Instant::now();
    while out.len() < max_tokens && !text.eos.contains(out.last().unwrap()) {
        if every > 0 && out.len() % every == 0 && out.len() > 1 {
            eprintln!("blaze: tokens {}..{}: {:.1} tok/s", out.len() - every, out.len(), every as f64 / lap.elapsed().as_secs_f64());
            lap = Instant::now();
        }
        let last = [*out.last().unwrap() as i64];
        let next = e.step(&mut [&mut seq], &[&last])?[0];
        let prev = text.decode(&out)?;
        out.push(next as u32);
        let all = text.decode(&out)?;
        print!("{}", &all[prev.len().min(all.len())..]);
        stdout.lock().flush()?;
        if logits {
            show_top(&e, text)?;
        }
    }
    let decode = t2.elapsed().as_secs_f64();
    if profile {
        crate::gpu::profiler(false)?;
    }
    println!();
    eprintln!(
        "blaze: prompt {} tokens in {:.2} s ({:.0} tok/s), {} tokens decoded in {:.2} s ({:.1} tok/s)",
        ids.len(),
        prefill,
        ids.len() as f64 / prefill,
        out.len() - 1,
        decode,
        (out.len() - 1) as f64 / decode.max(1e-9)
    );
    e.close(seq);
    Ok(())
}

fn show_top(e: &Engine, text: &Text) -> Result<()> {
    let l = e.last_logits(0)?;
    let mut idx: Vec<usize> = (0..l.len()).collect();
    idx.sort_by(|a, b| l[*b].partial_cmp(&l[*a]).unwrap());
    let top: Vec<String> = idx[..5].iter().map(|&i| format!("{:?}={:.2}", text.decode(&[i as u32]).unwrap_or_default(), l[i])).collect();
    eprintln!("  [{}]", top.join(" "));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options() -> LaunchOptions<'static> {
        LaunchOptions {
            graphs: true, tp: 1, pp: 2, remote_stage: false, max_seqs: 1, cache_rows: 4,
            context: Some(8192), yarn_factor: None, chunk: 1024,
            runtime: RuntimeOverrides { kv_dtype: Some(KvDtype::Nvfp4FourOverSix), ..Default::default() }, kv_host: false,
            mtp_window: 0, kv_tokens: None,
            experts: crate::expert_runtime::ExpertOptions { threads: 8, ..Default::default() }, draft: Some(Path::new("draft")), mtp_model: None, mtp_head_vocab: 0, mtp_head_cands: None,
            draft_limits: DraftOverrides { tokens: Some(4), ..Default::default() }, draft_head: Default::default(),
            speculation: Method::Auto, vision: VisionMode::Off,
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
        let mut fixed = text.clone();
        fixed["loop_config"].as_object_mut().unwrap().remove("gate_rank");
        let layered = CheckpointMetadata::from_json(json!({"model_type": "qwen3_5", "text_config": fixed}))?;
        let looped = || CheckpointMetadata::from_json(json!({"model_type": "inkling2_loop", "text_config": text}));
        assert!(!layered.model.relative_attention());
        assert_eq!(layered.model.walk.visits.len(), 6);
        assert_eq!(layered.model.walk.pipeline(2, 2)?.layers_by_stage, [vec![0..1], vec![1..4]]);
        assert!(looped()?.model.relative_attention());
        let defaults = RuntimeOverrides::default().resolve(&looped()?.model)?;
        assert_eq!(defaults.kv_layout, KvLayout::Ring);
        assert_eq!(defaults.kv_dtype, KvDtype::Bf16);
        assert_eq!(defaults.attention, PrefillAttention::Auto);
        let split = RuntimeOverrides { attention: Some(PrefillAttention::Split), ..Default::default() }
            .resolve(&looped()?.model)?;
        assert_eq!(split.kv_layout, KvLayout::Ring);
        assert_eq!(split.attention, PrefillAttention::Split);
        let mut invalid = text.clone();
        invalid["layer_types"] = json!(["attention", "linear_attention", "attention", "attention"]);
        assert!(CheckpointMetadata::from_json(json!({"model_type": "inkling2_loop", "text_config": invalid})).is_err());
        let plan = LaunchOptions { tp: 2, pp: 1, ..options() }.bind(layered, None)?;
        assert!(matches!(plan.executor, Executor::Layered));
        plan.checkpoint.pipeline.validate_shape(1, 2)?;
        assert!(plan.checkpoint.pipeline.validate_shape(2, 1).is_err());
        let model = &plan.checkpoint.metadata.model;
        let walk = model.walk.bind(&plan.checkpoint.pipeline, &model.layers, &[]);
        assert_eq!(walk.stages, [0..6]);
        assert_eq!(plan.effective["context"], 8192);
        assert_eq!(plan.runtime.kv_layout, KvLayout::Paged);

        let plan = LaunchOptions { speculation: Method::None, ..options() }.bind(looped()?, None)?;
        plan.checkpoint.pipeline.validate_shape(2, 1)?;
        let Executor::Looped(opts) = plan.executor else { panic!("expected looped executor") };
        assert_eq!(opts.gpus, 2);
        assert_eq!(plan.runtime.kv_layout, KvLayout::Ring);
        assert!(LaunchOptions { runtime: RuntimeOverrides { kv_layout: Some(KvLayout::Paged), ..Default::default() },
            ..options() }.bind(looped()?, None).is_err());
        assert_eq!(opts.context, 8192);
        assert_eq!(opts.cache_rows, 4);
        assert_eq!(opts.kv_dtype, crate::inkling::KvDtype::Nvfp4FourOverSix);
        assert_eq!(opts.prefill_attention, PrefillAttention::Auto);
        assert!(opts.draft.is_none());
        let plan = LaunchOptions { speculation: Method::Ngram, chunk: 3, ..options() }.bind(looped()?, None)?;
        let Executor::Looped(opts) = plan.executor else { panic!("expected looped executor") };
        assert_eq!(opts.lookup_draft, Some(crate::sched::LookupDraft::Ngram(2)));
        assert!(opts.draft.is_none());
        assert!(LaunchOptions { pp: 3, ..options() }.bind(looped()?, None).is_ok());
        assert!(LaunchOptions { pp: 4, ..options() }.bind(looped()?, None).is_err());
        let plan = LaunchOptions { tp: 2, ..options() }.bind(looped()?, None)?;
        let Executor::Looped(opts) = plan.executor else { panic!("expected looped executor") };
        assert_eq!(opts.tensor_ranks, 2);
        assert!(LaunchOptions { tp: 3, ..options() }.bind(looped()?, None).is_err());
        assert!(LaunchOptions { remote_stage: true, ..options() }.bind(looped()?, None).is_err());
        assert!(LaunchOptions { vision: VisionMode::Cpu, ..options() }.bind(looped()?, None).is_err());
        assert!(LaunchOptions { yarn_factor: Some(2.0), ..options() }.bind(looped()?, None).is_err());
        assert!(LaunchOptions { draft: None, speculation: Method::Dflash, ..options() }.bind(looped()?, None).is_err());
        assert!(LaunchOptions { draft: None, speculation: Method::Mtp, ..options() }.bind(looped()?, None).is_err());
        let mut checkpoint = looped()?;
        checkpoint.model.mtp_layers = 3;
        let plan = LaunchOptions { draft: None, speculation: Method::Mtp, draft_limits: DraftOverrides { tokens: Some(9), ..Default::default() }, ..options() }.bind(checkpoint, None)?;
        let Executor::Looped(opts) = plan.executor else { panic!("expected looped executor") };
        assert_eq!(opts.dspark_tokens, 7);
        assert!(LaunchOptions { runtime: RuntimeOverrides { kv_dtype: Some(KvDtype::Fp8), ..Default::default() }, ..options() }.bind(looped()?, None).is_err());
        Ok(())
    }
}
