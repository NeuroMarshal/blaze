use super::{Model, Options};
use super::forward::{Prediction, Readout};
use crate::execution::PrefillLayout;
use crate::mm::{EmbedCache, image_hash, image_row_key};
use crate::sampler::{Rng, SamplingParams};
use crate::speculation::{self, LookupDraft};
use crate::suffix::{SuffixCorpus, SuffixIndex};
use crate::text::Text;
use anyhow::{Context, Result, ensure};
use crate::sched::{ActiveSteps, Finish, GenEvent, GenRequest, SchedStats, Scheduler, TokenTiming};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

pub struct Generation {
    pub ids: Vec<u32>,
    pub stop: bool,
    pub prompt_elapsed: std::time::Duration,
    pub decode_elapsed: std::time::Duration,
    cached_tokens: usize,
}

pub enum Input {
    Token(u32),
    Image { values: Arc<Vec<u16>>, offset: usize, hash: u64 },
}

pub fn tokenize_prompt(model: &Model, text: &Text, prompt: &str, images: &[Vec<u8>]) -> Result<Vec<Input>> {
    inputs_with_images(model, text, text.encode(prompt)?, images.len(), |i| {
        let image = super::vision::decode_image(&images[i])?;
        let key = image_hash(&image);
        Ok((Arc::new(model.encode_decoded_image(&image)?), key))
    })
}

pub(crate) fn inputs_from_tokens(
    model: &Model, text: &Text, tokens: Vec<u32>, images: &[crate::vision::RgbImage], cache: &mut EmbedCache,
) -> Result<Vec<Input>> {
    inputs_with_images(model, text, tokens, images.len(), |i| {
        let key = image_hash(&images[i]);
        if let Some(values) = cache.get(key) {
            return Ok((values, key));
        }
        let values = Arc::new(model.encode_decoded_image(&images[i])?);
        cache.put(key, values.clone());
        Ok((values, key))
    })
}

fn inputs_with_images(
    model: &Model,
    text: &Text,
    ids: Vec<u32>,
    images: usize,
    mut encode: impl FnMut(usize) -> Result<(Arc<Vec<u16>>, u64)>,
) -> Result<Vec<Input>> {
    let placeholder = text.image_placeholder;
    ensure!(images == 0 || placeholder.is_some(), "checkpoint metadata is missing the image placeholder");
    let count = ids.iter().filter(|&&id| Some(id) == placeholder).count();
    ensure!(
        count == images,
        "expected {images} image placeholders, found {count}",
    );
    let mut image_index = 0;
    let mut input = Vec::with_capacity(ids.len());
    for id in ids {
        if Some(id) == placeholder {
            let (values, hash) = encode(image_index)?;
            let width = model.hidden();
            ensure!(values.len().is_multiple_of(width), "incomplete image embedding row");
            input.extend((0..values.len()).step_by(width)
                .map(|offset| Input::Image { values: values.clone(), offset, hash }));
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
    ensure!(!cancelled(), "request cancelled");
    let mut state = GenerationState::open(model, prompt, max_tokens, sampling, 0, false)?
        .context("sequence did not fit")?;
    let suffix = SuffixCorpus::default();
    while state.advance(model, prompt, sampling, &suffix, |id| text.eos.contains(&id), &cancelled, &mut publish)? {}
    state.result(model).context("request cancelled")
}

struct GenerationState {
    seq: super::Sequence,
    layout: PrefillLayout,
    keys: Vec<i64>,
    cached_tokens: usize,
    max_tokens: usize,
    pending: Option<u32>,
    rng: Rng,
    ids: Vec<u32>,
    lookup_prompt: Vec<i64>,
    suffix: Option<SuffixIndex>,
    stopped: bool,
    start: Instant,
    prompt_elapsed: Option<Duration>,
    draft_time: Duration,
    verify_time: Duration,
    drafted: usize,
    accepted: usize,
}

impl GenerationState {
    fn open(
        model: &mut Model, prompt: &[Input], max_tokens: usize, sampling: &SamplingParams, row: usize, may_wait: bool,
    ) -> Result<Option<Self>> {
        ensure!(max_tokens > 0 && !prompt.is_empty(), "prompt and generation budget must be non-empty");
        let capacity = prompt.len().checked_add(max_tokens).context("context budget overflows")?;
        let start = Instant::now();
        let layout = PrefillLayout::new(prompt.len(), model.prefill_chunk(), model.prefill_wide_min(),
            super::cuda::PREFILL_ATTENTION_ROWS);
        let limit = model.prefix_boundary(&layout);
        let keys: Vec<_> = prompt[..limit].iter().enumerate().map(|(position, row)| match row {
            Input::Token(id) => i64::from(*id),
            Input::Image { hash, offset, .. } => image_row_key(*hash ^ (*offset as u64).rotate_left(29), position),
        }).collect();
        let Some(seq) = model.sequence(capacity, &keys, row, may_wait)? else { return Ok(None) };
        let cached_tokens = seq.len();
        let lookup_prompt = if model.lookup_draft().is_some() {
            prompt.iter().map(|input| match input {
                Input::Token(id) => i64::from(*id),
                Input::Image { .. } => i64::MAX,
            }).collect()
        } else { Vec::new() };
        Ok(Some(Self {
            seq, layout, keys, cached_tokens, max_tokens,
            pending: None, rng: sampling.seed.map_or_else(Rng::from_time, Rng::new), ids: Vec::new(),
            lookup_prompt, suffix: None,
            stopped: false, start, prompt_elapsed: None, draft_time: Duration::ZERO, verify_time: Duration::ZERO,
            drafted: 0, accepted: 0,
        }))
    }

    fn advance(
        &mut self, model: &mut Model, prompt: &[Input], sampling: &SamplingParams, suffix: &SuffixCorpus,
        is_stop: impl Fn(u32) -> bool, cancelled: impl Fn() -> bool, mut publish: impl FnMut(u32) -> bool,
    ) -> Result<bool> {
        if cancelled() {
            return Ok(false);
        }
        if self.prompt_elapsed.is_none() {
            let start = self.seq.len();
            let end = self.layout.end(start);
            let last = end == prompt.len();
            let readout = if last { Readout::next(sampling, &mut self.rng) } else { Readout::None };
            let out = model.prefill(&mut self.seq, &prompt[start..end], prompt.len(), readout)?;
            if end == self.keys.len() && let Err(err) = model.remember_prefix(&self.seq, &self.keys) {
                crate::eprintln!("prefix cache: {err:#}");
            }
            if last {
                self.pending = Some(predicted_token(out)?);
                self.prompt_elapsed = Some(self.start.elapsed());
                self.start = Instant::now();
            }
            return Ok(true);
        }

        let anchor = self.pending.take().context("generation step has no prediction")?;
        if !self.emit(anchor, &is_stop, &mut publish) {
            return Ok(false);
        }
        let remaining = self.max_tokens - self.ids.len();
        if remaining == 0 {
            return Ok(false);
        }
        let limit = model.draft_limit().min(remaining);
        if limit == 0 {
            self.pending = Some(predicted_token(model.forward(&mut self.seq, anchor, Readout::next(sampling, &mut self.rng))?)?);
            return Ok(true);
        }

        let start = Instant::now();
        let draft = if let Some(lookup) = model.lookup_draft() {
            let mut draft = match lookup {
                LookupDraft::Ngram(_) => speculation::ngram_draft(&self.lookup_prompt, &self.ids, limit),
                LookupDraft::Suffix(_) => suffix.propose(&mut self.suffix, &self.lookup_prompt,
                    self.ids.iter().map(|&id| id as i32), limit).0,
            };
            speculation::truncate_at_non_token(&mut draft);
            draft.into_iter().map(|id| id as u32).collect()
        } else {
            model.draft_tokens(&self.seq, anchor, limit)?
        };
        self.draft_time += start.elapsed();
        let start = Instant::now();
        let sample = (!sampling.greedy()).then_some(super::forward::SampleRow { params: sampling, rng: &mut self.rng });
        let (kept, next) = model.verify(&mut self.seq, anchor, &draft, sample)?;
        self.verify_time += start.elapsed();
        self.accepted += kept;
        self.drafted += draft.len();
        for &token in &draft[..kept] {
            if cancelled() || !self.emit(token, &is_stop, &mut publish) {
                return Ok(false);
            }
        }
        self.pending = Some(next);
        Ok(self.ids.len() < self.max_tokens)
    }

    fn emit(&mut self, token: u32, is_stop: &impl Fn(u32) -> bool, publish: &mut impl FnMut(u32) -> bool) -> bool {
        self.ids.push(token);
        if let Some(suffix) = &mut self.suffix {
            suffix.push(token as i32);
        }
        self.stopped = is_stop(token);
        !self.stopped && publish(token)
    }

    fn result(self, model: &Model) -> Option<Generation> {
        let prompt_elapsed = self.prompt_elapsed?;
        if self.drafted > 0 {
            crate::eprintln!("{} proposed in {:.3}s, verified in {:.3}s; accepted {} / {} draft tokens", model.draft_name(),
                self.draft_time.as_secs_f64(), self.verify_time.as_secs_f64(), self.accepted, self.drafted);
        }
        Some(Generation {
            ids: self.ids, stop: self.stopped, prompt_elapsed, decode_elapsed: self.start.elapsed(),
            cached_tokens: self.cached_tokens,
        })
    }
}

fn predicted_token(out: Option<Prediction>) -> Result<u32> {
    match out {
        Some(Prediction::Token(id)) => Ok(id),
        Some(Prediction::Verified(_, _)) => anyhow::bail!("unexpected speculative verdict"),
        None => anyhow::bail!("generation step returned no prediction"),
    }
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

pub(crate) async fn start_worker(
    path: PathBuf, mut options: Options, metadata: crate::config::CheckpointMetadata, text: Arc<Text>, queue: usize,
) -> Result<Scheduler> {
    options.max_seqs = options.max_seqs.min(queue.max(1));
    Scheduler::start_steps(
        queue,
        options.max_seqs,
        move || {
            let stage = crate::logging::stage("model weights and CUDA buffers");
            let model = Model::with_metadata(&path, options, &metadata)?;
            stage.done("ready");
            Ok((model, SuffixCorpus::default(), EmbedCache::default()))
        },
        move |(model, _, cache), job| start_job(model, &text, job, cache),
        |(model, _, _), job, work, row, may_wait| open_job(model, job, work, row, may_wait),
        |(model, suffix, _), job, work, stop, stats| advance_job(model, suffix, job, work, stop, stats),
        |(model, _, _), jobs, stop, stats| advance_decode_batch(model, jobs, stop, stats),
    ).await
}

struct ActiveRequest {
    input: Vec<Input>,
    generation: Option<GenerationState>,
    started: bool,
    cpu_routes: u64,
    batched: bool,
    timing: TokenTiming,
}

fn start_job(model: &Model, text: &Text, job: &mut GenRequest, cache: &mut EmbedCache) -> Result<ActiveRequest> {
    ensure!(!job.embed && job.constraint.is_none() && job.think.is_none() && job.params.logprobs.is_none(),
        "generation option is unavailable for this model");
    let ids = std::mem::take(&mut job.tokens).into_iter().map(u32::try_from).collect::<std::result::Result<_, _>>()?;
    let input = inputs_from_tokens(model, text, ids, &std::mem::take(&mut job.images), cache)?;
    Ok(ActiveRequest { input, generation: None, started: false, cpu_routes: 0, batched: false, timing: TokenTiming::default() })
}

fn open_job(model: &mut Model, job: &GenRequest, work: &mut ActiveRequest, row: usize, may_wait: bool) -> Result<bool> {
    let budget = job.max_tokens.min(model.context().saturating_sub(work.input.len()));
    work.generation = GenerationState::open(model, &work.input, budget, &job.params, row, may_wait)?;
    Ok(work.generation.is_some())
}

fn advance_decode_batch(model: &mut Model, jobs: &mut ActiveSteps<ActiveRequest>, stop: &AtomicBool, stats: &SchedStats) -> (usize, Result<()>) {
    if stop.load(Ordering::Relaxed) {
        return (0, Ok(()));
    }
    let greedy = jobs[0].1.params.greedy();
    let count = jobs.iter().take(model.decode_rows()).take_while(|(_, job, work)| {
        let state = work.generation.as_ref().unwrap();
        job.params.greedy() == greedy && (greedy || job.params.uses_device_sampling())
            && !job.abandoned() && state.ids.len() + 1 < state.max_tokens
            && state.pending.is_some_and(|id| !job.stop_ids.contains(&(id as i32)))
    }).count();
    if count < 2 {
        return (0, Ok(()));
    }
    let programs = if greedy {
        Vec::new()
    } else {
        match model.reserve_sampling(count) {
            Ok(true) => {}
            Ok(false) => return (0, Ok(())),
            Err(err) => return (count, Err(err)),
        }
        jobs.iter().take(count).map(|(_, job, work)| {
            let rng = &work.generation.as_ref().unwrap().rng;
            job.params.row(rng.lookahead(0))
        }).collect()
    };
    let t0 = Instant::now();
    let before = model.cpu_expert_routes();
    let mut requests: Vec<_> = jobs.iter_mut().take(count).map(|(_, job, work)| {
        let state = work.generation.as_mut().unwrap();
        let anchor = state.pending.take().unwrap();
        state.ids.push(anchor);
        work.timing.record(Instant::now(), job.trace.received, stats);
        let _ = job.events.send(GenEvent::Token(anchor as i32, None));
        (&mut state.seq, anchor)
    }).collect();
    let picks = match model.decode_batch(&mut requests, &programs) {
        Ok(picks) => picks,
        Err(err) => return (count, Err(err)),
    };
    let elapsed = t0.elapsed();
    let routes = model.cpu_expert_routes() - before;
    for (i, ((_, _, work), next)) in jobs.iter_mut().zip(picks).enumerate() {
        let state = work.generation.as_mut().unwrap();
        state.pending = Some(next);
        if !greedy {
            state.rng.next_f32();
        }
        work.cpu_routes += routes / count as u64 + u64::from((i as u64) < routes % count as u64);
        work.batched = true;
    }
    stats.generation_tokens.fetch_add(count as u64, Ordering::Relaxed);
    stats.decode_micros.fetch_add(elapsed.as_micros() as u64, Ordering::Relaxed);
    stats.decode_step.observe(elapsed.as_secs_f64());
    (count, Ok(()))
}

fn advance_job(
    model: &mut Model, suffix: &mut SuffixCorpus, job: &mut GenRequest, work: &mut ActiveRequest, stop: &AtomicBool, stats: &SchedStats,
) -> Result<Option<Finish>> {
    let cancelled = || stop.load(Ordering::Relaxed) || job.abandoned();
    let prompt_tokens = work.input.len();
    let state = work.generation.as_mut().unwrap();
    if !work.started {
        if cancelled() {
            return Ok(Some(Finish::Cancelled));
        }
        let _ = job.events.send(GenEvent::Started { prompt_tokens, cached_tokens: state.cached_tokens });
        stats.prompt_tokens.fetch_add(prompt_tokens as u64, Ordering::Relaxed);
        stats.cached_tokens.fetch_add(state.cached_tokens as u64, Ordering::Relaxed);
        work.started = true;
    }
    let mut publish = |id| {
        work.timing.record(Instant::now(), job.trace.received, stats);
        job.events.send(GenEvent::Token(id as i32, None)).is_ok()
    };
    let cpu_before = model.cpu_expert_routes();
    let position = state.seq.len();
    let generated = state.ids.len();
    let prefill = state.prompt_elapsed.is_none();
    let start = Instant::now();
    let pending = state.advance(model, &work.input, &job.params, suffix,
        |id| job.stop_ids.contains(&(id as i32)), cancelled, &mut publish)?;
    let elapsed = start.elapsed();
    work.cpu_routes += model.cpu_expert_routes() - cpu_before;
    if prefill {
        let rows = state.seq.len() - position;
        if rows > 0 {
            stats.prefill_tokens.fetch_add(rows as u64, Ordering::Relaxed);
            stats.prefill_micros.fetch_add(elapsed.as_micros() as u64, Ordering::Relaxed);
            stats.prefill_step.observe(elapsed.as_secs_f64());
            stats.cache_entries.store(model.cached_prefixes(), Ordering::Relaxed);
        }
    } else {
        let tokens = state.ids.len() - generated;
        if tokens > 0 {
            stats.generation_tokens.fetch_add(tokens as u64, Ordering::Relaxed);
            stats.decode_micros.fetch_add(elapsed.as_micros() as u64, Ordering::Relaxed);
            stats.decode_step.observe(elapsed.as_secs_f64());
        }
    }
    if pending {
        return Ok(None);
    }
    let Some(result) = work.generation.take().unwrap().result(model) else {
        return Ok(Some(Finish::Cancelled));
    };
    if result.stop && let Some(&token) = result.ids.last() {
        publish(token);
    }
    if matches!(model.lookup_draft(), Some(LookupDraft::Suffix(_))) {
        suffix.keep(result.ids.iter().map(|&id| id as i32));
    }
    let prefilled = prompt_tokens - result.cached_tokens;
    crate::eprintln!(
        "Inkling {prefilled} prompt tokens in {:.3}s, {} generated tokens in {:.3}s, {} CPU expert routes{}, {} prompt tokens cached",
        result.prompt_elapsed.as_secs_f64(), result.ids.len(), result.decode_elapsed.as_secs_f64(),
        work.cpu_routes, if work.batched { " (shared batch estimate)" } else { "" }, result.cached_tokens
    );
    Ok(Some(if result.stop { Finish::Stop } else if cancelled() { Finish::Cancelled } else { Finish::Length }))
}
