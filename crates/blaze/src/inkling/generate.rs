use super::{Model, Options};
use super::forward::{Prediction, Readout};
use crate::sampler::{Rng, SamplingParams};
use crate::text::Text;
use anyhow::{Context, Result, ensure};
use crate::sched::{Finish, GenEvent, GenRequest, SchedStats, Scheduler};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

pub struct Generation {
    pub ids: Vec<u32>,
    pub stop: bool,
    pub prompt_elapsed: std::time::Duration,
    pub decode_elapsed: std::time::Duration,
}

pub enum Input {
    Token(u32),
    Image(Vec<u16>),
}

pub fn tokenize_prompt(model: &Model, text: &Text, prompt: &str, images: &[Vec<u8>]) -> Result<Vec<Input>> {
    inputs_with_images(model, text, text.encode(prompt)?, images.len(), |i| model.encode_image(&images[i]))
}

pub(crate) fn inputs_from_tokens(
    model: &Model, text: &Text, tokens: Vec<u32>, images: &[crate::vision::RgbImage],
) -> Result<Vec<Input>> {
    inputs_with_images(model, text, tokens, images.len(), |i| model.encode_decoded_image(&images[i]))
}

fn inputs_with_images(
    model: &Model,
    text: &Text,
    ids: Vec<u32>,
    images: usize,
    mut encode: impl FnMut(usize) -> Result<Vec<Vec<u16>>>,
) -> Result<Vec<Input>> {
    let placeholder = text
        .token_id("<|unused_200054|>")
        .context("Inkling tokenizer is missing the image token")?;
    let count = ids.iter().filter(|&&id| id == placeholder).count();
    ensure!(
        count == images,
        "expected {images} image placeholders, found {count}",
    );
    let mut image_index = 0;
    let mut input = Vec::with_capacity(ids.len());
    for id in ids {
        if id == placeholder {
            input.extend(encode(image_index)?.into_iter().map(Input::Image));
            image_index += 1;
        } else {
            input.push(Input::Token(id));
        }
        ensure!(input.len() < model.context(), "prompt exceeds the model context");
    }
    Ok(input)
}

pub fn generate(
    model: &mut Model,
    text: &Text,
    prompt: &[Input],
    max_tokens: usize,
    sampling: &SamplingParams,
    cancelled: impl Fn() -> bool,
    mut publish: impl FnMut(u32) -> bool,
) -> Result<Generation> {
    ensure!(
        max_tokens > 0 && !prompt.is_empty(),
        "prompt and generation budget must be non-empty"
    );
    let capacity = prompt.len().checked_add(max_tokens).context("context budget overflows")?;
    let start = Instant::now();
    ensure!(!cancelled(), "request cancelled");
    let mut seq = model.sequence(capacity)?;
    let mut prediction = None;
    let mut rng = sampling.seed.map_or_else(Rng::from_time, Rng::new);
    let chunk_size = model.prefill_chunk();
    let mut chunks = crate::execution::prefill_chunks(prompt, chunk_size, model.prefill_wide_min(),
        super::cuda::PREFILL_ATTENTION_ROWS).peekable();
    while let Some(chunk) = chunks.next() {
        ensure!(!cancelled(), "request cancelled");
        let readout = if chunks.peek().is_none() { Readout::next(sampling, &mut rng) } else { Readout::None };
        if let Some(out) = model.prefill(&mut seq, chunk, prompt.len(), readout)? {
            prediction = Some(out);
        }
    }
    let prompt_elapsed = start.elapsed();
    let start = Instant::now();
    let mut ids = Vec::new();
    let mut stop = false;
    let mut drafted = 0;
    let mut accepted = 0;
    let mut draft_time = std::time::Duration::ZERO;
    let mut verify_time = std::time::Duration::ZERO;
    'decode: while ids.len() < max_tokens {
        let id = match prediction.as_ref().context("Inkling generated no prediction")? {
            Prediction::Token(id) => *id,
            Prediction::Verified(_, _) => anyhow::bail!("unexpected Inkling speculative verdict"),
        };
        ids.push(id);
        if text.eos.contains(&id) {
            stop = true;
            break;
        }
        if !publish(id) {
            break;
        }
        let remaining = max_tokens - ids.len();
        if remaining == 0 { break; }
        let limit = model.draft_limit().min(remaining);
        if limit > 0 {
            let t = Instant::now();
            let draft = model.draft_tokens(&seq, id, limit)?;
            draft_time += t.elapsed();
            let t = Instant::now();
            let sample = (!sampling.greedy()).then_some(super::forward::SampleRow { params: sampling, rng: &mut rng });
            let (kept, next) = model.verify(&mut seq, id, &draft, sample)?;
            verify_time += t.elapsed();
            accepted += kept;
            drafted += draft.len();
            for &token in &draft[..kept] {
                ids.push(token);
                if text.eos.contains(&token) { stop = true; break 'decode; }
                if !publish(token) { break 'decode; }
            }
            prediction = Some(Prediction::Token(next));
        } else {
            prediction = model.forward(&mut seq, id, Readout::next(sampling, &mut rng))?;
        }
    }
    if drafted > 0 {
        crate::eprintln!("{} proposed in {:.3}s, verified in {:.3}s; accepted {accepted} / {drafted} draft tokens",
            model.draft_name(), draft_time.as_secs_f64(), verify_time.as_secs_f64());
    }
    Ok(Generation {
        ids,
        stop,
        prompt_elapsed,
        decode_elapsed: start.elapsed(),
    })
}

pub(super) fn draw(logits: &[f32], p: &SamplingParams, rng: &mut Rng) -> u32 {
    let (best, &max) = logits
        .iter()
        .enumerate()
        .rev()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .unwrap();
    if p.greedy() {
        return best as u32;
    }
    if p.top_k <= 0 && p.top_p == 1.0 && p.min_p == 0.0 {
        let mut weights: Vec<_> = logits.iter().map(|&l| ((l - max) / p.temperature).exp()).collect();
        let mut pick = rng.next_f32() * weights.iter().sum::<f32>();
        for (i, w) in weights.drain(..).enumerate() {
            pick -= w;
            if pick < 0.0 {
                return i as u32;
            }
        }
        return best as u32;
    }
    let mut cands: Vec<_> = logits.iter().enumerate().collect();
    let k = usize::try_from(p.top_k).ok().filter(|&k| k > 0).unwrap_or(cands.len());
    let compare = |(a_id, a): &(usize, &f32), (b_id, b): &(usize, &f32)| {
        b.total_cmp(a).then(a_id.cmp(b_id))
    };
    if k < cands.len() {
        cands.select_nth_unstable_by(k, compare);
        cands.truncate(k);
    }
    cands.sort_unstable_by(compare);
    let weights: Vec<_> = cands.iter().map(|&(_, l)| ((l - max) / p.temperature).exp()).collect();
    let mut keep = weights.len();
    if p.top_p < 1.0 {
        let threshold = weights.iter().sum::<f32>() * p.top_p;
        let mut mass = 0.0;
        for (i, &w) in weights.iter().enumerate() {
            mass += w;
            if mass >= threshold {
                keep = i + 1;
                break;
            }
        }
    }
    if p.min_p > 0.0 {
        keep = weights[..keep].iter().take_while(|&&w| w >= p.min_p).count().max(1);
    }
    let mut pick = rng.next_f32() * weights[..keep].iter().sum::<f32>();
    for (&(id, _), &w) in cands[..keep].iter().zip(&weights) {
        pick -= w;
        if pick < 0.0 {
            return id as u32;
        }
    }
    cands[keep - 1].0 as u32
}

pub(crate) async fn start_worker(path: PathBuf, options: Options, text: Arc<Text>, queue: usize) -> Result<Scheduler> {
    let (ready, status) = tokio::sync::oneshot::channel();
    let sched = Scheduler::start_worker(queue, "blaze-sched", move |rx, stop, stats| {
        let stage = crate::logging::stage("model weights and CUDA buffers");
        let mut model = match Model::load(&path, options) {
            Ok(model) => model,
            Err(err) => {
                let _ = ready.send(Err(err));
                return;
            }
        };
        stage.done("ready");
        if ready.send(Ok(())).is_err() {
            return;
        }
        for job in rx {
            if stop.load(Ordering::Acquire) {
                break;
            }
            if job.cancel_requested() {
                stats.cancelled.fetch_add(1, Ordering::Relaxed);
                continue;
            }
            stats.running.store(1, Ordering::Relaxed);
            if let Err(err) = run_job(&mut model, &text, job, &stop, &stats) {
                stats.errors.fetch_add(1, Ordering::Relaxed);
                crate::eprintln!("generation failed: {err:#}");
            }
            stats.running.store(0, Ordering::Relaxed);
        }
    })?;
    status.await.context("model worker exited during startup")??;
    Ok(sched)
}

fn run_job(model: &mut Model, text: &Text, mut job: GenRequest, stop: &AtomicBool, stats: &SchedStats) -> Result<()> {
    stats.queue_time.observe(job.trace.received.elapsed().as_secs_f64());
    let mut run = || {
        ensure!(!job.embed && job.constraint.is_none() && job.think.is_none() && job.params.logprobs.is_none(),
            "generation option is unavailable for this model");
        let ids = std::mem::take(&mut job.tokens).into_iter().map(u32::try_from).collect::<std::result::Result<_, _>>()?;
        let input = inputs_from_tokens(model, text, ids, &job.images)?;
        let budget = job.max_tokens.min(model.context().saturating_sub(input.len()));
        let cpu_before = model.cpu_expert_routes();
        let mut last = None;
        let _ = job.events.send(GenEvent::Started { prompt_tokens: input.len(), cached_tokens: 0 });
        let result = generate(
            model, text, &input, budget, &job.params,
            || stop.load(Ordering::Relaxed) || job.abandoned(),
            |id| {
                let now = Instant::now();
                if let Some(previous) = last.replace(now) {
                    stats.inter_token.observe(now.duration_since(previous).as_secs_f64());
                } else {
                    stats.ttft.observe(now.duration_since(job.trace.received).as_secs_f64());
                }
                job.events.send(GenEvent::Token(id as i32, None)).is_ok()
            },
        )?;
        if result.stop && let Some(&eos) = result.ids.last() {
            let _ = job.events.send(GenEvent::Token(eos as i32, None));
        }
        let finish = if job.abandoned() {
            stats.cancelled.fetch_add(1, Ordering::Relaxed);
            Finish::Cancelled
        } else if result.stop {
            Finish::Stop
        } else {
            Finish::Length
        };
        let _ = job.events.send(GenEvent::Done(finish));
        stats.completed.fetch_add(1, Ordering::Relaxed);
        stats.prompt_tokens.fetch_add(input.len() as u64, Ordering::Relaxed);
        stats.prefill_tokens.fetch_add(input.len() as u64, Ordering::Relaxed);
        stats.generation_tokens.fetch_add(result.ids.len() as u64, Ordering::Relaxed);
        stats.prefill_micros.fetch_add(result.prompt_elapsed.as_micros() as u64, Ordering::Relaxed);
        stats.decode_micros.fetch_add(result.decode_elapsed.as_micros() as u64, Ordering::Relaxed);
        stats.prefill_step.observe(result.prompt_elapsed.as_secs_f64());
        stats.request_time.observe(job.trace.received.elapsed().as_secs_f64());
        crate::eprintln!(
            "Inkling {} prompt tokens in {:.3}s, {} generated tokens in {:.3}s, {} CPU expert routes",
            input.len(), result.prompt_elapsed.as_secs_f64(), result.ids.len(), result.decode_elapsed.as_secs_f64(),
            model.cpu_expert_routes() - cpu_before
        );
        Ok(())
    };
    let result = run();
    if let Err(err) = &result {
        let _ = job.events.send(GenEvent::Error(format!("{err:#}")));
    }
    result
}
