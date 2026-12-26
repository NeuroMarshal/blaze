use crate::engine::Engine;
use crate::sched::{SchedConfig, Scheduler};
use crate::server::{self, MmConfig, ServingModel};
use crate::text::Text;
use crate::config::{CheckpointMetadata, ModelConfig};
use crate::attention::PrefillAttention;
use crate::kv::{KvDtype, KvFormat, KvLayout};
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
    pub bf16_weights: crate::linear::Bf16Weights,
    pub prefill_a16: crate::model::PrefillA16,
    pub verify_attention: crate::model::VerifyAttention,
    pub attn_f16_acc: crate::attention::Accumulation,

    pub kv_layout: KvLayout,
    pub kv_dtype: KvDtype,
    pub attention: PrefillAttention,
    pub mtp_head: crate::model::MtpHead,
}

impl Default for RuntimeDefaults {
    fn default() -> Self {
        Self {
            ple_threads: 64, ple_cache_gib: 4.0,
            pp_chunk: 512, l2_prefetch_mib: None,
            reserve_gib: 0.8, elastic_reserve_gib: 0.8, image_limit: 999, draft_tokens: None,
            kv_rotate: Default::default(), gemm: Default::default(), bf16_weights: Default::default(), prefill_a16: Default::default(),
            verify_attention: Default::default(), attn_f16_acc: Default::default(),
            kv_layout: Default::default(), kv_dtype: Default::default(), attention: Default::default(),
            mtp_head: Default::default(),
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
    pub bf16_weights: Option<crate::linear::Bf16Weights>,
    pub prefill_a16: Option<crate::model::PrefillA16>,
    pub verify_attention: Option<crate::model::VerifyAttention>,
    pub attn_f16_acc: Option<crate::attention::Accumulation>,

    pub kv_layout: Option<KvLayout>,
    pub kv_dtype: Option<KvDtype>,
    pub k_dtype: Option<KvFormat>,
    pub v_dtype: Option<KvFormat>,
    pub attention: Option<PrefillAttention>,
    pub mtp_head: Option<crate::model::MtpHead>,
}

impl RuntimeOverrides {
    pub fn resolve(self, model: &ModelConfig) -> Result<RuntimeDefaults> {
        let defaults = model.runtime_defaults();
        let kv_layout = self.kv_layout.unwrap_or(defaults.kv_layout);
        model.sequence_storage().validate(kv_layout)?;
        let mut kv_dtype = self.kv_dtype.unwrap_or(defaults.kv_dtype);
        if let Some(k) = self.k_dtype {
            kv_dtype.k = k;
        }
        if let Some(v) = self.v_dtype {
            kv_dtype.v = v;
        }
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
            bf16_weights: self.bf16_weights.unwrap_or(defaults.bf16_weights),
            prefill_a16: self.prefill_a16.unwrap_or(defaults.prefill_a16),
            verify_attention: self.verify_attention.unwrap_or(defaults.verify_attention),
            attn_f16_acc: self.attn_f16_acc.unwrap_or(defaults.attn_f16_acc),

            kv_layout,
            kv_dtype,
            attention: self.attention.unwrap_or(defaults.attention),
            mtp_head: self.mtp_head.unwrap_or(defaults.mtp_head),
        })
    }

    pub(crate) fn sources(self, model: &ModelConfig) -> Value {
        let base = RuntimeDefaults::default();
        let arch = model.runtime_defaults();
        let src = |explicit: bool, arch_override: bool| {
            if explicit { "override" } else if arch_override { "architecture" } else { "blaze" }
        };
        json!({
            "kv-layout": src(self.kv_layout.is_some(), arch.kv_layout != base.kv_layout),
            "kv-cache-dtype": src(self.kv_dtype.is_some() || self.k_dtype.is_some() || self.v_dtype.is_some(), arch.kv_dtype != base.kv_dtype),
            "prefill-attention": src(self.attention.is_some(), arch.attention != base.attention),
            "pp-chunk": src(self.pp_chunk.is_some(), arch.pp_chunk != base.pp_chunk),
            "l2-prefetch-mib": src(self.l2_prefetch_mib.is_some(), arch.l2_prefetch_mib != base.l2_prefetch_mib),
            "vram-reserve": src(self.reserve_gib.is_some(), arch.reserve_gib != base.reserve_gib),
            "ple-threads": src(self.ple_threads.is_some(), arch.ple_threads != base.ple_threads),
            "ple-cache-gib": src(self.ple_cache_gib.is_some(), arch.ple_cache_gib != base.ple_cache_gib),
            "kv-rotate": src(self.kv_rotate.is_some(), arch.kv_rotate != base.kv_rotate),
            "gemm": src(self.gemm.is_some(), arch.gemm != base.gemm),
            "bf16-weights": src(self.bf16_weights.is_some(), arch.bf16_weights != base.bf16_weights),
            "prefill-a16": src(self.prefill_a16.is_some(), arch.prefill_a16 != base.prefill_a16),
            "verify-attention": src(self.verify_attention.is_some(), arch.verify_attention != base.verify_attention),
            "attn-f16-acc": src(self.attn_f16_acc.is_some(), arch.attn_f16_acc != base.attn_f16_acc),
            "mtp-head": src(self.mtp_head.is_some(), arch.mtp_head != base.mtp_head),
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
    pub host_cache_rows: usize,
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

enum ExecutionBackend {
    Standard,
    Relative(crate::inkling::Options),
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
    backend: ExecutionBackend,
    draft_kind: Option<crate::drafter::Kind>,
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
            ensure!(kind != Kind::Eagle || !checkpoint.model.uses_relative_attention(),
                "--draft-model selects EAGLE-4, which requires target activation taps unavailable with relative Attention");
        }
        ensure!(self.draft_head == HeadPlacement::Auto || kind == Some(Kind::Eagle),
            "--draft-head-vram controls placement of the EAGLE-4 vocabulary head and requires an active EAGLE-4 drafter");
        self.bind(checkpoint, kind)
    }

    fn bind(mut self, checkpoint: CheckpointMetadata, kind: Option<crate::drafter::Kind>) -> Result<LaunchPlan> {
        let model = &checkpoint.model;
        ensure!(!self.speculation.needs_checkpoint() || self.draft.is_some(),
            "--spec-method {} needs --draft-model", self.speculation);
        let relative = model.uses_relative_attention();
        let runtime = self.runtime.resolve(model)?;
        let runtime_sources = self.runtime.sources(model);
        if self.speculation == Method::Auto && self.mtp_window > 0 && self.draft.is_none() {
            self.speculation = Method::Mtp;
        }
        ensure!(self.speculation != Method::Mtp || self.draft.is_none(),
            "--spec-method mtp uses the target MTP head and cannot bind --draft-model");
        let capacity = if relative { self.chunk } else { usize::MAX };
        let draft_limits = self.draft_limits.resolve(self.speculation, kind, runtime.draft_tokens, capacity)?;
        let mut effective = json!({
            "speculation": self.speculation.to_string(),
            "max_verify": draft_limits.verify,
            "draft_tokens": draft_limits.tokens,
            "draft_tree_width": draft_limits.tree_width,
            "draft_tree_depth": draft_limits.tree_depth,
            "suffix_assist": draft_limits.suffix_assist,
            "attention_op": if relative { "relative" } else { "standard" },
            "looped": model.is_looped(),
            "visits": model.walk.visits.len(),
            "architecture": model.architecture,
            "tensor_parallel": self.tp,
            "pipeline_stages": self.pp,
            "prefill_chunk": self.chunk,
            "prefill_attention": runtime.attention.to_possible_value().map(|v| v.get_name().to_owned()),
            "kv_dtype": runtime.kv_dtype.name(),
            "kv_layout": runtime.kv_layout.name(),
            "bf16_weights": runtime.bf16_weights.name(),
            "kv_host_requested": self.kv_host,
            "graphs_requested": self.graphs,
            "runtime_sources": runtime_sources,
        });
        model.validate_tensor_parallel(self.tp)?;
        let mut checkpoint = PreparedCheckpoint::new(checkpoint, self.pp, self.tp)?;
        let backend = match relative {
            false => {
                checkpoint.bind_context(self.yarn_factor, self.context)?;
                effective["context"] = json!(checkpoint.metadata.model.max_positions);
                effective["drafter"] = json!(self.draft.filter(|_| self.speculation.uses_external_draft()));
                ExecutionBackend::Standard
            }
            true => {
                let options = crate::inkling::Options::from_launch(&self, draft_limits, runtime, &checkpoint.metadata.model)?;
                effective["context"] = json!(options.context);
                effective["drafter"] = json!(options.draft.as_deref());
                ExecutionBackend::Relative(options)
            }
        };
        let mut runtime = runtime;
        let (mtp_window, mtp_head_cands) = if !relative && self.speculation == Method::Mtp {
            let window = if self.mtp_window == 0 { 8192 } else { self.mtp_window };
            // If the user passed --mtp-head-cands > 0 without setting --mtp-head (and arch default is Full), select Cands.
            if self.runtime.mtp_head.is_none()
                && runtime.mtp_head == crate::model::MtpHead::Full
                && self.mtp_head_cands.is_some_and(|n| n > 0)
            {
                runtime.mtp_head = crate::model::MtpHead::Cands;
            }
            if self.mtp_head_vocab > 0 {
                ensure!(
                    runtime.mtp_head == crate::model::MtpHead::Full,
                    "--mtp-head {} cannot be combined with --mtp-head-vocab {}",
                    runtime.mtp_head.name(),
                    self.mtp_head_vocab
                );
            }
            let cands = match runtime.mtp_head {
                crate::model::MtpHead::Cands => {
                    let n = self.mtp_head_cands.unwrap_or(8192);
                    ensure!(n > 0, "--mtp-head cands requires a positive --mtp-head-cands count");
                    n
                }
                crate::model::MtpHead::Full | crate::model::MtpHead::Binary => 0,
            };
            (window, cands)
        } else if self.speculation == Method::Mtp {
            (self.mtp_window, 0)
        } else {
            (0, 0)
        };
        effective["mtp_window"] = json!(mtp_window);
        effective["mtp_head"] = json!(runtime.mtp_head.name());
        effective["mtp_head_cands"] = json!(mtp_head_cands);
        Ok(LaunchPlan { checkpoint, backend, draft_kind: kind, effective, runtime, draft_limits, speculation: self.speculation, mtp_window, mtp_head_cands })
    }
}

pub struct ServingOptions<'a> {
    pub step_tokens: usize,
    pub fair: crate::sched::FairShare,
    pub fair_explicit: bool,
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
    pub fn chat_parsers(&self) -> (&'static str,&'static str) {
        if self.checkpoint.metadata.model.mistral.is_some() { ("tekken", "mistral") }
        else { ("qwen3_coder", "qwen3") }
    }

    fn start_worker(
        self, runtime: &tokio::runtime::Runtime, path: &Path, text: Arc<Text>,
        queue: usize, step_tokens: Option<usize>, fair: crate::sched::FairShare, fair_explicit: bool, adaptive: bool,
        load_standard: impl FnOnce(PreparedCheckpoint, RuntimeDefaults) -> Result<Engine>,
    ) -> Result<(Scheduler, usize)> {
        match self.backend {
            ExecutionBackend::Relative(mut options) => {
                ensure!(!fair_explicit, "--prefill-share / --prefill-slice-ms require the standard decoder scheduler");
                options.adaptive_verify = adaptive;
                if let Some(limit) = step_tokens {
                    options.prefill_step = options.prefill_step.min(limit);
                }
                let context = options.context;
                let sched = runtime.block_on(crate::inkling::start_worker(path.to_owned(), options, self.checkpoint, text, queue))?;
                Ok((sched, context))
            }
            ExecutionBackend::Standard => {
                let e = load_standard(self.checkpoint, self.runtime)?;
                let context = e.info.ctx_stride;
                let mut cfg = SchedConfig::for_launch(self.speculation, self.draft_kind, self.draft_limits, self.mtp_head_cands,
                    &e.info, &text, step_tokens.unwrap_or(e.info.max_chunk), queue, adaptive)?;
                cfg.fair = fair;
                Ok((Scheduler::start(e, cfg), context))
            }
        }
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
        use crate::architecture::VisionBinding;
        let model = &self.checkpoint.metadata.model;
        let binding = model.vision_binding();
        let readouts = model.readouts();
        if let Some(threads) = options.vision_threads {
            ensure!((1..=i32::MAX as usize).contains(&threads), "--vision-threads: CPU vision encoder requires a positive 32-bit thread count");
            ensure!(matches!(options.vision, VisionMode::Cpu | VisionMode::Auto) && binding == VisionBinding::Tower,
                "--vision-threads: this vision binding has no CPU encoder for the requested mode");
        }
        let chat = model.chat_adapters(path, &text, options.vision != VisionMode::Off);
        let tower_plan = match binding {
            VisionBinding::Tower => vision::TowerPlan::prepare(path, options.vision, mm_kwargs.max_pixels)?,
            VisionBinding::NativePatches => {
                mm_kwargs.validate_native_patches().map_err(|reason| anyhow::anyhow!("--mm-processor-kwargs: {reason}"))?;
                ensure!(options.encoder_batch.images <= 1 && options.encoder_batch.patches == 0,
                    "--mm-encoder-batch / --mm-encoder-patches: the native patch encoder runs one complete image per pass");
                None
            }
        };
        let grammar_job = if readouts.constrained_sampling {
            let (tok_path, eos, tekken) = (
                crate::text::Text::tokenizer_json_path(path),
                text.eos.clone(),
                text.tekken(),
            );
            Some(std::thread::Builder::new().name("grammars".into()).spawn(move || {
                match tekken {
                    Some(codec) => crate::structured::Grammars::load_tekken(codec, &eos, vocab),
                    None => crate::structured::Grammars::load(&tok_path, &eos, vocab),
                }
            })?)
        } else { None };
        let mut tower = None;
        let (sched, context) = self.start_worker(runtime, path, text.clone(), options.queue, Some(options.step_tokens),
            options.fair, options.fair_explicit, options.adaptive_verify, |checkpoint, defaults| {
                let bytes = tower_plan.as_ref().map_or(0, vision::TowerPlan::vram);
                let e = load_layered(checkpoint, defaults, bytes)?;
                if let Some(plan) = tower_plan {
                    let cores = std::thread::available_parallelism().map_or(8, |n| n.get());
                    let threads = options.vision_threads.unwrap_or((cores / 2).max(4));
                    tower = Some(Arc::new(plan.load(path, threads, e.input_device(), options.encoder_batch)?));
                }
                Ok(e)
            })?;
        let grammars = match grammar_job {
            Some(job) => match job.join().map_err(|_| anyhow::anyhow!("the grammar compiler panicked"))? {
                Ok(grammars) => Some(grammars),
                Err(err) => {
                    eprintln!("blaze: structured outputs disabled: {err}");
                    None
                }
            },
            None => None,
        };
        let media = MmConfig::new(tower, mm_kwargs, images, options.low_detail_pixels, options.fetch_timeout,
            options.fetch_max_bytes, options.media_domains);
        Ok(ServingModel::new(sched, text, grammars, context, vocab, media, chat, readouts.embeddings))
    }

    pub fn generate(
        mut self, path: &Path, text: Arc<Text>, prompt: &str, max_tokens: usize, logits: bool,
        load_layered: impl FnOnce(PreparedCheckpoint, RuntimeDefaults) -> Result<Engine>,
    ) -> Result<()> {
        ensure!(max_tokens > 0, "--max-tokens must be positive");
        let decode_log = std::env::var("BLAZE_DECODE_LOG").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
        let profile = std::env::var_os("BLAZE_PROFILE_DECODE").is_some();
        let profile_prefill = std::env::var_os("BLAZE_PROFILE_PREFILL").is_some();
        let diagnostics = logits || profile || profile_prefill || decode_log > 0;
        let readouts = self.checkpoint.metadata.model.readouts();
        ensure!(!logits || readouts.logits, "--logits requires a readout with vocabulary scores");
        if diagnostics && readouts.logits {
            ensure!(self.speculation == Method::None,
                "per-step decode diagnostics require single-token execution, incompatible with the requested drafter");
            let e = load_layered(self.checkpoint, self.runtime)?;
            return generate_diagnostics(e, &text, prompt, max_tokens, logits, profile, profile_prefill, decode_log);
        }
        if let ExecutionBackend::Relative(ref mut options) = self.backend {
            options.cache_rows = 0;
        }
        let runtime = tokio::runtime::Builder::new_current_thread().build()?;
        let (sched, _) = self.start_worker(&runtime, path, text.clone(), 1, None, crate::sched::FairShare::default(), false, false, load_layered)?;
        run_prompt(sched, &text, prompt, max_tokens)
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
                        logits: bool, profile: bool, profile_prefill: bool, every: usize) -> Result<()> {
    let ids: Vec<i64> = text.encode(prompt)?.into_iter().map(i64::from).collect();
    let mut seq = e.open()?;
    if profile_prefill {
        crate::gpu::profiler(true)?;
    }
    let t1 = Instant::now();
    let next = e.prefill(&mut seq, &ids)?;
    let prefill = t1.elapsed().as_secs_f64();
    if profile_prefill {
        crate::gpu::profiler(false)?;
    }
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
            graphs: true, tp: 1, pp: 2, remote_stage: false, max_seqs: 1, cache_rows: 4, host_cache_rows: 0,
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
        assert!(!layered.model.uses_relative_attention());
        assert!(layered.model.is_looped());
        assert_eq!(layered.model.walk.visits.len(), 6);
        assert_eq!(layered.model.walk.pipeline(2, 2)?.layers_by_stage, [vec![0..1], vec![1..4]]);
        assert!(looped()?.model.uses_relative_attention());
        assert!(looped()?.model.is_looped());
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
        assert!(matches!(plan.backend, ExecutionBackend::Standard));
        assert_eq!(plan.effective["attention_op"], "standard");
        assert_eq!(plan.effective["looped"], true);
        plan.checkpoint.pipeline.validate_shape(1, 2)?;
        assert!(plan.checkpoint.pipeline.validate_shape(2, 1).is_err());
        let model = &plan.checkpoint.metadata.model;
        let walk = model.walk.bind(&plan.checkpoint.pipeline, &model.layers, &[]);
        assert_eq!(walk.stages, [0..6]);
        assert_eq!(plan.effective["context"], 8192);
        assert_eq!(plan.runtime.kv_layout, KvLayout::Paged);

        let plan = LaunchOptions { speculation: Method::None, ..options() }.bind(looped()?, None)?;
        plan.checkpoint.pipeline.validate_shape(2, 1)?;
        let ExecutionBackend::Relative(opts) = plan.backend else { panic!("expected relative backend") };
        assert_eq!(opts.gpus, 2);
        assert_eq!(plan.runtime.kv_layout, KvLayout::Ring);
        let paged_looped = LaunchOptions { runtime: RuntimeOverrides { kv_layout: Some(KvLayout::Paged), ..Default::default() },
            ..options() }.bind(looped()?, None)?;
        assert_eq!(paged_looped.runtime.kv_layout, KvLayout::Paged);
        let ExecutionBackend::Relative(paged_opts) = paged_looped.backend else { panic!("expected relative backend") };
        assert_eq!(paged_opts.kv_layout, KvLayout::Paged);
        let ring_layered = LaunchOptions { tp: 2, pp: 1, runtime: RuntimeOverrides { kv_layout: Some(KvLayout::Ring), ..Default::default() },
            ..options() }.bind(CheckpointMetadata::from_json(json!({"model_type": "qwen3_5", "text_config": fixed}))?, None)?;
        assert_eq!(ring_layered.runtime.kv_layout, KvLayout::Ring);
        assert_eq!(opts.context, 8192);
        assert_eq!(opts.cache_rows, 4);
        assert_eq!(opts.kv_dtype, crate::inkling::KvDtype::Nvfp4FourOverSix);
        assert_eq!(opts.prefill_attention, PrefillAttention::Auto);
        assert!(opts.draft.is_none());
        let plan = LaunchOptions { speculation: Method::Ngram, chunk: 3, ..options() }.bind(looped()?, None)?;
        let ExecutionBackend::Relative(opts) = plan.backend else { panic!("expected relative backend") };
        assert_eq!(opts.lookup_draft, Some(crate::sched::LookupDraft::Ngram(2)));
        assert!(opts.draft.is_none());
        assert!(LaunchOptions { pp: 3, ..options() }.bind(looped()?, None).is_ok());
        assert!(LaunchOptions { pp: 4, ..options() }.bind(looped()?, None).is_err());
        let plan = LaunchOptions { tp: 2, ..options() }.bind(looped()?, None)?;
        let ExecutionBackend::Relative(opts) = plan.backend else { panic!("expected relative backend") };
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
        let ExecutionBackend::Relative(opts) = plan.backend else { panic!("expected relative backend") };
        assert_eq!(opts.dspark_tokens, 7);
        assert!(LaunchOptions { runtime: RuntimeOverrides { kv_dtype: Some(KvDtype::Fp8), ..Default::default() }, ..options() }.bind(looped()?, None).is_err());
        Ok(())
    }

    #[test]
    fn controlled_compositions_inherit_shared_attention_and_loop_primitives() -> Result<()> {
        // Composition 1: relative Attention in a plain sequential layer stack (no loop_config).
        let sequential_rel = json!({
            "architectures": ["RelativeDecoderForCausalLM"],
            "hidden_size": 256, "num_hidden_layers": 4, "vocab_size": 1024,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 128,
            "max_position_embeddings": 16384, "intermediate_size": 128,
            "n_routed_experts": 8, "num_experts_per_tok": 2,
            "sliding_window_size": 256
        });
        let rel_meta = CheckpointMetadata::from_json(sequential_rel.clone())?;
        assert!(rel_meta.model.uses_relative_attention());
        assert!(!rel_meta.model.is_looped());
        assert_eq!(rel_meta.model.walk.visits.len(), 4);
        let rel_plan = LaunchOptions { tp: 1, pp: 2, speculation: Method::None, ..options() }.bind(rel_meta, None)?;
        assert_eq!(rel_plan.effective["attention_op"], "relative");
        assert_eq!(rel_plan.effective["looped"], false);
        assert_eq!(rel_plan.effective["visits"], 4);
        assert_eq!(rel_plan.runtime.kv_layout, KvLayout::Ring);
        assert_eq!(rel_plan.effective["runtime_sources"]["kv-layout"], "architecture");
        let rel_paged = LaunchOptions {
            tp: 1, pp: 2, speculation: Method::None,
            runtime: RuntimeOverrides { kv_layout: Some(KvLayout::Paged), ..Default::default() },
            ..options()
        }.bind(CheckpointMetadata::from_json(sequential_rel.clone())?, None)?;
        assert_eq!(rel_paged.runtime.kv_layout, KvLayout::Paged);
        assert_eq!(rel_paged.effective["runtime_sources"]["kv-layout"], "override");

        // Composition 2: standard Attention in a fixed loop automatically inherits FlashAttention.
        let standard_loop = json!({
            "architectures": ["StandardLoopForCausalLM"],
            "hidden_size": 1024, "num_hidden_layers": 4, "vocab_size": 1024,
            "num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 256,
            "max_position_embeddings": 32768, "intermediate_size": 512,
            "loop_config": {"core_start": 1, "core_end": 3, "num_passes": 3}
        });
        let loop_meta = CheckpointMetadata::from_json(standard_loop.clone())?;
        assert!(!loop_meta.model.uses_relative_attention());
        assert!(loop_meta.model.is_looped());
        assert_eq!(loop_meta.model.walk.visits.len(), 8);
        let loop_plan = LaunchOptions { tp: 1, pp: 1, speculation: Method::None, ..options() }.bind(loop_meta, None)?;
        assert!(matches!(loop_plan.backend, ExecutionBackend::Standard));
        assert_eq!(loop_plan.effective["attention_op"], "standard");
        assert_eq!(loop_plan.effective["looped"], true);
        assert_eq!(loop_plan.effective["visits"], 8);
        assert_eq!(loop_plan.effective["runtime_sources"]["kv-layout"], "blaze");
        let model = &loop_plan.checkpoint.metadata.model;
        let bound = model.walk.bind(&loop_plan.checkpoint.pipeline, &model.layers, &[]);
        // Shared weights for repeated layers (1, 2) with independent per-visit KV slots (0..8).
        assert_eq!(bound.state[0].kv, 8);
        assert_eq!(bound.visits.iter().map(|v| (v.layer, v.slot)).collect::<Vec<_>>(),
            [(0, 0), (1, 1), (2, 2), (1, 3), (2, 4), (1, 5), (2, 6), (3, 7)]);
        // Standard Attention automatically inherits FlashAttention under prefill-attention=auto.
        assert_eq!(
            crate::attention::paged::PagedAttention::bind_prefill(
                loop_plan.runtime.attention, loop_plan.runtime.kv_dtype,
                model.attn.head_dim, model.attn.heads, model.attn.kv_heads,
            ),
            crate::attention::PrefillKernel::Flash
        );
        // Explicit --prefill-attention split overrides auto cleanly.
        assert_eq!(
            crate::attention::paged::PagedAttention::bind_prefill(
                PrefillAttention::Split, loop_plan.runtime.kv_dtype,
                model.attn.head_dim, model.attn.heads, model.attn.kv_heads,
            ),
            crate::attention::PrefillKernel::Split
        );
        // StandardLoop rejects a config without repeated passes.
        let mut non_looped = standard_loop;
        non_looped.as_object_mut().unwrap().remove("loop_config");
        assert!(CheckpointMetadata::from_json(non_looped).is_err());

        // Explicit --mtp-head mode resolution: boring runtime default Full, explicit Binary / Cands, and validation.
        let std_cfg = || CheckpointMetadata::from_json(json!({
            "model_type": "qwen3_5",
            "text_config": {
                "hidden_size": 256, "num_hidden_layers": 2, "vocab_size": 1024,
                "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64,
                "max_position_embeddings": 16384, "intermediate_size": 128
            }
        }));
        let def_mtp = LaunchOptions {
            tp: 1, pp: 1, draft: None, speculation: Method::Mtp, ..options()
        }.bind(std_cfg()?, None)?;
        assert_eq!(def_mtp.runtime.mtp_head, crate::model::MtpHead::Full);
        assert_eq!(def_mtp.mtp_head_cands, 0);
        assert_eq!(def_mtp.effective["runtime_sources"]["mtp-head"], "blaze");

        let bin_mtp = LaunchOptions {
            tp: 1, pp: 1, draft: None, speculation: Method::Mtp,
            runtime: RuntimeOverrides { mtp_head: Some(crate::model::MtpHead::Binary), ..Default::default() },
            ..options()
        }.bind(std_cfg()?, None)?;
        assert_eq!(bin_mtp.runtime.mtp_head, crate::model::MtpHead::Binary);
        assert_eq!(bin_mtp.mtp_head_cands, 0);
        assert_eq!(bin_mtp.effective["runtime_sources"]["mtp-head"], "override");

        let cands_mtp = LaunchOptions {
            tp: 1, pp: 1, draft: None, speculation: Method::Mtp,
            runtime: RuntimeOverrides { mtp_head: Some(crate::model::MtpHead::Cands), ..Default::default() },
            ..options()
        }.bind(std_cfg()?, None)?;
        assert_eq!(cands_mtp.runtime.mtp_head, crate::model::MtpHead::Cands);
        assert_eq!(cands_mtp.mtp_head_cands, 8192);

        let implicit_cands = LaunchOptions {
            tp: 1, pp: 1, draft: None, speculation: Method::Mtp, mtp_head_cands: Some(4096), ..options()
        }.bind(std_cfg()?, None)?;
        assert_eq!(implicit_cands.runtime.mtp_head, crate::model::MtpHead::Cands);
        assert_eq!(implicit_cands.mtp_head_cands, 4096);

        assert!(LaunchOptions {
            tp: 1, pp: 1, draft: None, speculation: Method::Mtp, mtp_head_vocab: 512,
            runtime: RuntimeOverrides { mtp_head: Some(crate::model::MtpHead::Binary), ..Default::default() },
            ..options()
        }.bind(std_cfg()?, None).is_err());

        // --bf16-weights defaults to Bf16, overrides cleanly to Mxfp8 on standard models, and rejects relative attention.
        assert_eq!(def_mtp.runtime.bf16_weights, crate::linear::Bf16Weights::Bf16);
        assert_eq!(def_mtp.effective["bf16_weights"], "bf16");
        assert_eq!(def_mtp.effective["runtime_sources"]["bf16-weights"], "blaze");
        let mx_std = LaunchOptions {
            tp: 1, pp: 1, draft: None, speculation: Method::None,
            runtime: RuntimeOverrides { bf16_weights: Some(crate::linear::Bf16Weights::Mxfp8), ..Default::default() },
            ..options()
        }.bind(std_cfg()?, None)?;
        assert_eq!(mx_std.runtime.bf16_weights, crate::linear::Bf16Weights::Mxfp8);
        assert_eq!(mx_std.effective["bf16_weights"], "mxfp8");

        // Independent --k-cache-dtype / --v-cache-dtype override --kv-cache-dtype and architecture defaults.
        let split_flags = LaunchOptions {
            tp: 1, pp: 1, draft: None, speculation: Method::None,
            runtime: RuntimeOverrides {
                kv_dtype: Some(KvDtype::Bf16),
                k_dtype: Some(KvFormat::Mxfp8),
                v_dtype: Some(KvFormat::Nvfp4FourOverSix),
                ..Default::default()
            },
            ..options()
        }.bind(std_cfg()?, None)?;
        assert_eq!(split_flags.runtime.kv_dtype, KvDtype::split(KvFormat::Mxfp8, KvFormat::Nvfp4FourOverSix));
        assert_eq!(split_flags.effective["kv_dtype"], "mxfp8:nvfp4_4over6");
        assert_eq!(split_flags.effective["runtime_sources"]["kv-cache-dtype"], "override");
        let k_only = LaunchOptions {
            tp: 1, pp: 1, draft: None, speculation: Method::None,
            runtime: RuntimeOverrides { k_dtype: Some(KvFormat::Fp16), ..Default::default() },
            ..options()
        }.bind(std_cfg()?, None)?;
        assert_eq!(k_only.runtime.kv_dtype, KvDtype::split(KvFormat::Fp16, KvFormat::Bf16));
        assert_eq!(k_only.effective["kv_dtype"], "fp16:bf16");
        assert_eq!(mx_std.effective["runtime_sources"]["bf16-weights"], "override");
        assert!(LaunchOptions {
            tp: 1, pp: 1, draft: None, speculation: Method::None,
            runtime: RuntimeOverrides { bf16_weights: Some(crate::linear::Bf16Weights::Mxfp8), ..Default::default() },
            ..options()
        }.bind(CheckpointMetadata::from_json(sequential_rel)?, None).is_err());
        Ok(())
    }
}
