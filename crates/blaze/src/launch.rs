use crate::engine::Engine;
use crate::sched::{SchedConfig, Scheduler};
use crate::server::{self, ChatAdapters, MmConfig, ServingModel};
use crate::text::Text;
use crate::config::{CheckpointMetadata, ModelConfig};
use crate::attention::PrefillAttention;
use crate::kv::{KvDtype, KvLayout};
use crate::layer_walk::PipelineLayout;
pub use crate::speculation::Method;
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
            reserve_gib: 0.8, elastic_reserve_gib: 0.8, image_limit: 999,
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
    pub mtp_head_cands: usize,
    pub speculation: Method,
    pub draft_tree_width: Option<usize>,
    pub draft_head: crate::drafter::HeadPlacement,
    pub draft_tokens: usize,
    pub suffix_assist: usize,
    pub max_verify: Option<usize>,
    pub vision: VisionMode,
}

enum Executor {
    Layered,
    Looped(crate::inkling::Options),
}

pub struct PreparedCheckpoint {
    pub(crate) metadata: CheckpointMetadata,
    pub(crate) pipeline: PipelineLayout,
}

impl PreparedCheckpoint {
    pub fn new(metadata: CheckpointMetadata, stages: usize, tensor_ranks: usize) -> Result<Self> {
        let pipeline = metadata.model.walk.pipeline(stages, tensor_ranks)?;
        Ok(Self { metadata, pipeline })
    }
}

pub struct LaunchPlan {
    checkpoint: PreparedCheckpoint,
    executor: Executor,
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
        ensure!(self.draft_tree_width.unwrap_or(0) <= 1 || kind == Some(Kind::Eagle),
            "--draft-tree-width requires EAGLE-4 to expand the frontier at each draft step");
        ensure!(self.draft_head == HeadPlacement::Auto || kind == Some(Kind::Eagle),
            "--draft-head-vram controls placement of the EAGLE-4 vocabulary head and requires an active EAGLE-4 drafter");
        self.bind(checkpoint)
    }

    fn bind(self, checkpoint: CheckpointMetadata) -> Result<LaunchPlan> {
        let model = &checkpoint.model;
        ensure!(!self.speculation.needs_checkpoint() || self.draft.is_some(),
            "--spec-method {} needs --draft-model", self.speculation);
        let looped = model.uses_looped_executor();
        let runtime = self.runtime.resolve(model)?;
        let mut effective = json!({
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
        if looped {
            crate::layer_walk::attention_shards(model.attn.heads, model.attn.kv_heads, 0, self.tp)?;
        } else {
            model.validate_tensor_parallel(self.tp)?;
        }
        let checkpoint = PreparedCheckpoint::new(checkpoint, self.pp, self.tp)?;
        let model = &checkpoint.metadata.model;
        let executor = match looped {
            false => {
                let mut configured = model.clone();
                configured.configure_context(self.yarn_factor, self.context)?;
                effective["context"] = json!(configured.max_positions);
                effective["drafter"] = json!(self.draft.filter(|_| self.speculation.uses_external_draft()));
                Executor::Layered
            }
            true => {
                let options = crate::inkling::Options::from_launch(&self, runtime, model)?;
                effective["context"] = json!(options.context);
                effective["drafter"] = json!(options.draft.as_deref());
                Executor::Looped(options)
            }
        };
        Ok(LaunchPlan { checkpoint, executor, effective, runtime })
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
        scheduler_config: impl FnOnce(&Engine, &Text) -> Result<SchedConfig>,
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
        match self.executor {
            Executor::Looped(mut model) => {
                model.adaptive_verify = options.adaptive_verify;
                model.prefill_step = model.prefill_step.min(options.step_tokens);
                mm_kwargs.validate_native_patches().map_err(|reason| anyhow::anyhow!("--mm-processor-kwargs: {reason}"))?;
                ensure!(options.encoder_batch.images <= 1 && options.encoder_batch.patches == 0,
                    "--mm-encoder-batch / --mm-encoder-patches: the native patch encoder runs one complete image per pass");
                let media = MmConfig::new(None, mm_kwargs, images, options.low_detail_pixels, options.fetch_timeout,
                    options.fetch_max_bytes, options.media_domains);
                let context = model.context;
                let decode_image = (model.max_image_tokens > 0)
                    .then_some(crate::inkling::decode_image as server::ImageDecoder);
                let sched = runtime.block_on(crate::inkling::start_worker(
                    path.to_owned(), model, self.checkpoint, text.clone(), options.queue,
                ))?;
                let markers = crate::inkling::chat_markers(&text);
                let chat = ChatAdapters::token_chat(path, markers, decode_image);
                Ok(ServingModel::new(sched, text, None, context, vocab, media, chat))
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
                let vision_bytes = vision::vram_need(path, options.vision, mm_kwargs.max_pixels);
                let e = load_layered(self.checkpoint, self.runtime, vision_bytes)?;
                // Auto checks remaining VRAM after the target model loads.
                let cores = std::thread::available_parallelism().map_or(8, |n| n.get());
                let st = (options.vision != VisionMode::Off).then(|| crate::logging::stage(format!("vision tower ({})", format!("{:?}", options.vision).to_lowercase())));
                let tower =
                    vision::Vision::load(path, options.vision, options.vision_threads.unwrap_or((cores / 2).max(4)), e.input_device(), mm_kwargs.max_pixels,
                                                options.encoder_batch)?;
                if let Some(st) = st {
                    st.done(if tower.is_some() { "" } else { "none in the checkpoint" });
                }
                let mm = server::MmConfig::new(
                    tower.map(std::sync::Arc::new),
                    mm_kwargs,
                    images,
                    options.low_detail_pixels,
                    options.fetch_timeout,
                    options.fetch_max_bytes,
                    options.media_domains,
                );
                let max_context = e.info.ctx_stride;
                let vocab = e.info.vocab;
                let cfg = scheduler_config(&e, &text)?;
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
                Ok(ServingModel::new(sched, text, grammars, max_context, vocab, mm, ChatAdapters::standard(path)))
            }
        }
    }

    pub fn generate(
        self, path: &Path, text: &Text, prompt: &str, max_tokens: usize, logits: bool,
        load_layered: impl FnOnce(PreparedCheckpoint, RuntimeDefaults) -> Result<Engine>,
    ) -> Result<()> {
        if let Executor::Looped(mut options) = self.executor {
            anyhow::ensure!(!logits, "--logits requires a readout with vocabulary scores");
            options.max_seqs = 1;
            options.cache_rows = 0;
            let mut model = crate::inkling::Model::with_prepared(path, options, &self.checkpoint)?;
            let ids = crate::inkling::tokenize_prompt(&model, text, prompt, &[])?;
            let params = crate::sampler::SamplingParams { temperature: 0.0, ..Default::default() };
            let output = crate::inkling::generate(&mut model, text, &ids, max_tokens, &params, || false, |_| true)?;
            let completion = text.decode(&output.ids)?;
            if ids.len() <= 200 {
                print!("{prompt}");
            }
            println!("{completion}");
            let prefill = output.prompt_elapsed.as_secs_f64();
            let decode = output.decode_elapsed.as_secs_f64();
            let prompt_tokens = ids.len();
            let tokens = output.ids.len();
            eprintln!("blaze: prompt {prompt_tokens} tokens in {prefill:.2} s ({:.0} tok/s), {tokens} tokens decoded in {decode:.2} s ({:.1} tok/s)",
                prompt_tokens as f64 / prefill, tokens as f64 / decode);
            return Ok(());
        }
        let mut e = load_layered(self.checkpoint, self.runtime)?;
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
        let profile = std::env::var_os("BLAZE_PROFILE_DECODE").is_some();
        if profile {
            crate::gpu::profiler(true)?;
        }
        let t2 = Instant::now();
        // BLAZE_DECODE_LOG=N: decode speed of every N tokens on stderr
        let every: usize = std::env::var("BLAZE_DECODE_LOG").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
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
            suffix_assist: 0, kv_tokens: None, max_verify: None,
            experts: crate::expert_runtime::ExpertOptions { threads: 8, ..Default::default() }, draft: Some(Path::new("draft")), mtp_model: None, mtp_head_vocab: 0, mtp_head_cands: 0,
            draft_tree_width: None, draft_head: Default::default(),
            speculation: Method::Auto, draft_tokens: 4, vision: VisionMode::Off,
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
        let plan = LaunchOptions { tp: 2, pp: 1, ..options() }.bind(layered)?;
        assert!(matches!(plan.executor, Executor::Layered));
        plan.checkpoint.pipeline.validate_shape(1, 2)?;
        assert!(plan.checkpoint.pipeline.validate_shape(2, 1).is_err());
        let model = &plan.checkpoint.metadata.model;
        let walk = model.walk.bind(&plan.checkpoint.pipeline, &model.layers, &[]);
        assert_eq!(walk.stages, [0..6]);
        assert_eq!(plan.effective["context"], 8192);
        assert_eq!(plan.runtime.kv_layout, KvLayout::Paged);

        let plan = LaunchOptions { speculation: Method::None, ..options() }.bind(looped()?)?;
        plan.checkpoint.pipeline.validate_shape(2, 1)?;
        let Executor::Looped(opts) = plan.executor else { panic!("expected looped executor") };
        assert_eq!(opts.gpus, 2);
        assert_eq!(plan.runtime.kv_layout, KvLayout::Ring);
        assert!(LaunchOptions { runtime: RuntimeOverrides { kv_layout: Some(KvLayout::Paged), ..Default::default() },
            ..options() }.bind(looped()?).is_err());
        assert_eq!(opts.context, 8192);
        assert_eq!(opts.cache_rows, 4);
        assert_eq!(opts.kv_dtype, crate::inkling::KvDtype::Nvfp4FourOverSix);
        assert_eq!(opts.prefill_attention, PrefillAttention::Auto);
        assert!(opts.draft.is_none());
        let plan = LaunchOptions { speculation: Method::Ngram, chunk: 3, ..options() }.bind(looped()?)?;
        let Executor::Looped(opts) = plan.executor else { panic!("expected looped executor") };
        assert_eq!(opts.lookup_draft, Some(crate::sched::LookupDraft::Ngram(2)));
        assert!(opts.draft.is_none());
        assert!(LaunchOptions { pp: 3, ..options() }.bind(looped()?).is_ok());
        assert!(LaunchOptions { pp: 4, ..options() }.bind(looped()?).is_err());
        let plan = LaunchOptions { tp: 2, ..options() }.bind(looped()?)?;
        let Executor::Looped(opts) = plan.executor else { panic!("expected looped executor") };
        assert_eq!(opts.tensor_ranks, 2);
        assert!(LaunchOptions { tp: 3, ..options() }.bind(looped()?).is_err());
        assert!(LaunchOptions { remote_stage: true, ..options() }.bind(looped()?).is_err());
        assert!(LaunchOptions { vision: VisionMode::Cpu, ..options() }.bind(looped()?).is_err());
        assert!(LaunchOptions { yarn_factor: Some(2.0), ..options() }.bind(looped()?).is_err());
        assert!(LaunchOptions { draft: None, speculation: Method::Dflash, ..options() }.bind(looped()?).is_err());
        assert!(LaunchOptions { draft: None, speculation: Method::Mtp, ..options() }.bind(looped()?).is_err());
        let mut checkpoint = looped()?;
        checkpoint.model.mtp_layers = 3;
        let plan = LaunchOptions { draft: None, speculation: Method::Mtp, draft_tokens: 9, ..options() }.bind(checkpoint)?;
        let Executor::Looped(opts) = plan.executor else { panic!("expected looped executor") };
        assert_eq!(opts.dspark_tokens, 7);
        assert!(LaunchOptions { runtime: RuntimeOverrides { kv_dtype: Some(KvDtype::Fp8), ..Default::default() }, ..options() }.bind(looped()?).is_err());
        Ok(())
    }
}
