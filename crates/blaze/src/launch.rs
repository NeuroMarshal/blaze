use crate::engine::Engine;
use crate::sched::{SchedConfig, Scheduler};
use crate::server::{self, MmConfig, ServingModel};
use crate::text::Text;
use crate::config::CheckpointMetadata;
use crate::attention::PrefillAttention;
use crate::kv::KvDtype;
pub use crate::speculation::Method;
use crate::vision::{self, EncoderBatch, VisionMode};
use anyhow::{Result, ensure};
use clap::ValueEnum;
use serde_json::{Value, json};
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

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
    pub kv_dtype: KvDtype,
    pub kv_host: bool,
    pub attention: PrefillAttention,
    pub expert_threads: usize,
    pub draft: Option<&'a Path>,
    pub mtp_model: Option<&'a Path>,
    pub mtp_head_vocab: usize,
    pub speculation: Method,
    pub lookup_tokens: usize,
    pub vision: VisionMode,
}

enum Executor {
    Layered,
    Looped(crate::inkling::Options),
}

pub struct LaunchPlan {
    pub checkpoint: CheckpointMetadata,
    executor: Executor,
    pub effective: Value,
}

impl LaunchOptions<'_> {
    pub fn resolve(self, path: &Path) -> Result<LaunchPlan> {
        self.bind(CheckpointMetadata::load(path)?)
    }

    fn bind(self, checkpoint: CheckpointMetadata) -> Result<LaunchPlan> {
        let model = &checkpoint.model;
        ensure!(!self.speculation.needs_checkpoint() || self.draft.is_some(),
            "--spec-method {} needs --draft-model", self.speculation);
        let relative = model.relative_attention();
        let mut effective = json!({
            "kind": if relative { "looped" } else { "layered" },
            "architecture": model.architecture,
            "tensor_parallel": self.tp,
            "pipeline_stages": self.pp,
            "prefill_chunk": self.chunk,
            "prefill_attention": self.attention.to_possible_value().map(|v| v.get_name().to_owned()),
            "kv_dtype": self.kv_dtype.name(),
            "kv_host_requested": self.kv_host,
            "graphs_requested": self.graphs,
        });
        if relative {
            crate::layer_walk::attention_shards(model.attn.heads, model.attn.kv_heads, 0, self.tp)?;
        } else {
            model.validate_tensor_parallel(self.tp)?;
        }
        model.walk.pipeline(self.pp, self.tp)?;
        let executor = match relative {
            false => {
                let mut configured = model.clone();
                configured.configure_context(self.yarn_factor, self.context)?;
                effective["context"] = json!(configured.max_positions);
                effective["drafter"] = json!(self.draft.filter(|_| self.speculation != Method::None));
                Executor::Layered
            }
            true => {
                ensure!(!self.remote_stage, "this checkpoint requires local pipeline stages");
                ensure!(self.vision != VisionMode::Cpu, "this checkpoint requires --vision gpu, auto or off");
                ensure!(self.yarn_factor.is_none_or(|factor| factor == 1.0),
                    "YaRN cannot scale this checkpoint's relative attention");
                ensure!(self.speculation != Method::Eagle,
                    "this execution plan does not support --spec-method {}", self.speculation);
                let draft = self.draft.filter(|_| matches!(self.speculation, Method::Auto | Method::Draft | Method::Dflash));
                let context = self.context.unwrap_or(model.max_positions);
                ensure!((2..=model.max_positions).contains(&context) && context < i32::MAX as usize,
                    "context must be within 2..={}", model.max_positions);
                ensure!((1..=2048).contains(&self.chunk), "this checkpoint requires --chunk in 1..=2048");
                ensure!(draft.is_none() || self.chunk >= 8, "DFlash2 needs a chunk of at least eight tokens");
                crate::inkling::validate_kv_dtype(self.kv_dtype)?;
                let limit = self.lookup_tokens.min(self.chunk - 1);
                let lookup_draft = self.speculation.lookup(limit);
                let dspark_tokens = if self.speculation == Method::Mtp {
                    ensure!(self.draft.is_none() && self.mtp_model.is_none(),
                        "this MTP operation uses the draft tensors in the target checkpoint");
                    ensure!(model.mtp_layers > 0, "the checkpoint has no MTP layers");
                    limit.min(7)
                } else {
                    0
                };
                effective["context"] = json!(context);
                effective["drafter"] = json!(draft);
                Executor::Looped(crate::inkling::Options {
                    graphs: self.graphs,
                    device: 0,
                    gpus: self.pp,
                    tensor_ranks: self.tp,
                    context,
                    max_seqs: self.max_seqs,
                    cache_rows: self.cache_rows,
                    expert_cache_mib: 0,
                    expert_threads: Some(self.expert_threads),
                    host_kv: self.kv_host,
                    kv_dtype: self.kv_dtype,
                    prefill_attention: self.attention,
                    draft: draft.map(Path::to_owned),
                    lookup_draft,
                    dspark_tokens,
                    dspark_head_vocab: self.mtp_head_vocab,
                    prefill_chunk: self.chunk,
                    max_image_tokens: if self.vision == VisionMode::Off { 0 } else { 1024 },
                })
            }
        };
        Ok(LaunchPlan { checkpoint, executor, effective })
    }
}

pub struct ServingOptions<'a> {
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
        load_layered: impl FnOnce(CheckpointMetadata, usize) -> Result<Engine>,
        scheduler_config: impl FnOnce(&Engine, &Text) -> Result<SchedConfig>,
    ) -> Result<ServingModel> {
        let stage = crate::logging::stage("tokenizer and chat template");
        let text = Arc::new(Text::load(path)?);
        let vocab = self.checkpoint.model.vocab;
        stage.done(format!("vocabulary {vocab}, end tokens {:?}", text.eos));

        match self.executor {
            Executor::Looped(model) => {
                let images = if options.image_limit.is_empty() { 4 } else {
                    server::parse_limit(options.image_limit).map_err(anyhow::Error::msg)?
                };
                let media = MmConfig::new(None, Default::default(), images, 0, options.fetch_timeout,
                    options.fetch_max_bytes, options.media_domains);
                runtime.block_on(server::prepare_looped(path, text, model, self.checkpoint, options.queue, media))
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
                let mm_kwargs: vision::Overrides = match options.processor_kwargs.filter(|s| !s.trim().is_empty()) {
                    Some(j) => vision::Overrides::parse(&serde_json::from_str(j).map_err(|e| anyhow::anyhow!("--mm-processor-kwargs: {e}"))?)
                        .map_err(|e| anyhow::anyhow!("--mm-processor-kwargs: {e}"))?,
                    None => Default::default(),
                };
                let e = load_layered(self.checkpoint, vision::vram_need(path, options.vision, mm_kwargs.max_pixels))?;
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
                    server::parse_limit(options.image_limit).map_err(|e| anyhow::anyhow!(e))?,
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
                Ok(ServingModel::new(sched, text, grammars, max_context, vocab, mm))
            }
        }
    }

    pub fn generate(
        self, path: &Path, text: &Text, prompt: &str, max_tokens: usize, logits: bool,
        load_layered: impl FnOnce(CheckpointMetadata) -> Result<Engine>,
    ) -> Result<()> {
        if let Executor::Looped(mut options) = self.executor {
            anyhow::ensure!(!logits, "--logits requires a readout with vocabulary scores");
            options.max_seqs = 1;
            options.cache_rows = 0;
            let mut model = crate::inkling::Model::with_metadata(path, options, &self.checkpoint)?;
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
        let mut e = load_layered(self.checkpoint)?;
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
            kv_dtype: KvDtype::Nvfp4FourOverSix, kv_host: false, attention: PrefillAttention::Auto,
            expert_threads: 8, draft: Some(Path::new("draft")), mtp_model: None, mtp_head_vocab: 0,
            speculation: Method::Auto, lookup_tokens: 4, vision: VisionMode::Off,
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
        let mut invalid = text.clone();
        invalid["layer_types"] = json!(["attention", "linear_attention", "attention", "attention"]);
        assert!(CheckpointMetadata::from_json(json!({"model_type": "inkling2_loop", "text_config": invalid})).is_err());
        let plan = LaunchOptions { tp: 2, pp: 1, ..options() }.bind(layered)?;
        assert!(matches!(plan.executor, Executor::Layered));
        assert_eq!(plan.effective["context"], 8192);

        let plan = LaunchOptions { speculation: Method::None, ..options() }.bind(looped()?)?;
        let Executor::Looped(opts) = plan.executor else { panic!("expected looped executor") };
        assert_eq!(opts.gpus, 2);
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
        let plan = LaunchOptions { draft: None, speculation: Method::Mtp, lookup_tokens: 9, ..options() }.bind(checkpoint)?;
        let Executor::Looped(opts) = plan.executor else { panic!("expected looped executor") };
        assert_eq!(opts.dspark_tokens, 7);
        assert!(LaunchOptions { kv_dtype: KvDtype::Fp8, ..options() }.bind(looped()?).is_err());
        Ok(())
    }
}
