use super::{Model, Options};
use super::forward::{Prediction, Readout, SampleRow, Step, VerifyCancellation};
use crate::execution::{BatchShape, PrefillLayout, Readout as OutputRows};
use crate::prefix_cache::{SnapKind, cache_points};
use crate::mm::{EmbedCache, image_hash, image_row_key};
use crate::sampler::{Rng, SamplingParams};
use crate::speculation::{ChainTracker, LookupDraft};
use crate::suffix::{SuffixCorpus, SuffixIndex};
use crate::text::Text;
use anyhow::{Context, Result, ensure};
use crate::sched::{ActiveSteps, Finish, GenEvent, GenRequest, SchedStats, Scheduler, StepBackend, TokenTiming};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

pub struct Generation {
    pub ids: Vec<u32>,
    pub stop: bool,
    pub prompt_elapsed: std::time::Duration,
    pub decode_elapsed: std::time::Duration,
}

pub enum Input {
    Token(u32),
    Image { values: Arc<Vec<u16>>, offset: usize, hash: u64 },
}

impl Input {
    fn cache_key(&self, position: usize) -> i64 {
        match self {
            Self::Token(id) => i64::from(*id),
            Self::Image { hash, offset, .. } => image_row_key(*hash, *offset, position),
        }
    }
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
    let mut state = GenerationState::open(model, prompt, max_tokens, sampling, 0, false, &[])?
        .context("sequence did not fit")?;
    let suffix = SuffixCorpus::default();
    while state.advance(model, prompt, sampling, &suffix, |id| text.eos.contains(&id), &cancelled, &mut publish)? {}
    state.result().context("request cancelled")
}

struct GenerationState {
    seq: super::Sequence,
    layout: PrefillLayout,
    keys: Vec<i64>,
    points: std::collections::VecDeque<usize>,
    prompt_boundary: usize,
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
    chain: ChainTracker<u32>,
}

impl GenerationState {
    fn open(
        model: &mut Model, prompt: &[Input], max_tokens: usize, sampling: &SamplingParams, row: usize, may_wait: bool, requested_points: &[usize],
    ) -> Result<Option<Self>> {
        ensure!(max_tokens > 0 && !prompt.is_empty(), "prompt and generation budget must be non-empty");
        let capacity = prompt.len().checked_add(max_tokens).context("context budget overflows")?;
        let start = Instant::now();
        let layout = PrefillLayout::new(prompt.len(), model.prefill_step, model.prefill_wide_min(),
            super::cuda::PREFILL_ATTENTION_ROWS);
        let (prompt_boundary, limit) = model.prefix_limits(&layout, prompt.len());
        let keys: Vec<_> = prompt[..limit].iter().enumerate().map(|(i, row)| row.cache_key(i)).collect();
        let Some(seq) = model.sequence(capacity, &keys, row, may_wait)? else { return Ok(None) };
        let cached_tokens = seq.len();
        let lookup_prompt = if model.lookup_draft().is_some() || model.suffix_assist > 0 {
            prompt.iter().map(|input| match input {
                Input::Token(id) => i64::from(*id),
                Input::Image { .. } => i64::MAX,
            }).collect()
        } else { Vec::new() };
        Ok(Some(Self {
            seq, layout, keys, cached_tokens, max_tokens, prompt_boundary,
            points: cache_points(requested_points, model.cache_granularity(), cached_tokens, limit),
            pending: None, rng: sampling.seed.map_or_else(Rng::from_time, Rng::new), ids: Vec::new(),
            lookup_prompt, suffix: None,
            stopped: false, start, prompt_elapsed: None, draft_time: Duration::ZERO, verify_time: Duration::ZERO,
            chain: ChainTracker::default(),
        }))
    }

    fn prefill_end(&self, start: usize) -> usize {
        let mut end = self.layout.end(start);
        if self.prompt_boundary > start {
            end = end.min(self.prompt_boundary);
        }
        self.points.front().map_or(end, |&point| end.min(point))
    }

    fn advance(
        &mut self, model: &mut Model, prompt: &[Input], sampling: &SamplingParams, suffix: &SuffixCorpus,
        is_stop: impl Fn(u32) -> bool, cancelled: impl Fn() -> bool, mut publish: impl FnMut(u32) -> bool,
    ) -> Result<bool> {
        if cancelled() || self.stopped || self.ids.len() == self.max_tokens {
            return Ok(false);
        }
        if self.prompt_elapsed.is_none() {
            let start = self.seq.len();
            let end = self.prefill_end(start);
            let last = end == prompt.len();
            let readout = if last { Readout::next(sampling, &mut self.rng) } else { Readout::None };
            let out = model.prefill(&mut self.seq, &prompt[start..end], prompt.len(), readout)?;
            self.finish_prefill(model, end, last, out)?;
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
        let limit = model.draft_limit().min(remaining - 1);
        let round = Instant::now();
        let mut draft = self.propose(model, anchor, limit, suffix, &is_stop)?;
        if let Some(cost) = &model.spec_cost {
            let chosen = cost.choose_after_baseline(&[draft.len()], &[&self.chain.acceptance])[0];
            self.chain.trim(&mut draft, chosen);
        }
        if draft.is_empty() {
            let next = predicted_token(model.forward(&mut self.seq, anchor, Readout::next(sampling, &mut self.rng))?)?;
            self.note_decode(next);
            if let Some(cost) = &mut model.spec_cost {
                cost.note_decode(1, round.elapsed().as_secs_f64());
            }
            return Ok(true);
        }

        let start = Instant::now();
        let sample = (!sampling.greedy()).then_some(SampleRow { params: sampling, rng: &mut self.rng });
        let Some((kept, next)) = model.verify(&mut self.seq, anchor, &draft, sample, &cancelled)? else {
            return Ok(false);
        };
        self.verify_time += start.elapsed();
        if let Some(cost) = &mut model.spec_cost { cost.note_verify(1, draft.len() + 1, round.elapsed().as_secs_f64()); }
        Ok(self.accept(&draft, kept, next, is_stop, cancelled, publish))
    }

    fn finish_prefill(&mut self, model: &mut Model, end: usize, last: bool, out: Option<Prediction>) -> Result<()> {
        let kind = if self.points.front() == Some(&end) {
            self.points.pop_front();
            Some(SnapKind::Point)
        } else { (end == self.prompt_boundary).then_some(SnapKind::Prompt) };
        if let Some(kind) = kind && let Err(err) = model.remember_prefix(&self.seq, &self.keys[..end], kind, self.cached_tokens == 0) {
            crate::eprintln!("prefix cache: {err:#}");
        }
        if last {
            self.pending = Some(predicted_token(out)?);
            self.prompt_elapsed = Some(self.start.elapsed());
            self.start = Instant::now();
        }
        Ok(())
    }

    fn propose(&mut self, model: &mut Model, anchor: u32, limit: usize, suffix: &SuffixCorpus, is_stop: impl Fn(u32) -> bool) -> Result<Vec<u32>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let start = Instant::now();
        let mut draft = if let Some(lookup) = model.lookup_draft() {
            lookup.draft(&self.lookup_prompt, &self.ids, limit, suffix, &mut self.suffix)
                .into_iter().map(|id| id as u32).collect()
        } else {
            let neural = model.draft_tokens(&self.seq, anchor, limit)?;
            if model.suffix_assist > neural.len() {
                let proposal = suffix.propose(&mut self.suffix, &self.lookup_prompt, self.ids.iter().map(|&id| id as i32),
                    model.suffix_assist.min(limit));
                crate::speculation::suffix_assist(proposal, neural.len())
                    .map_or(neural, |ids| ids.into_iter().map(|id| id as u32).collect())
            } else { neural }
        };
        ChainTracker::truncate_at_stop(&mut draft, is_stop);
        self.draft_time += start.elapsed();
        Ok(draft)
    }

    fn note_decode(&mut self, next: u32) {
        self.chain.note_decode(next);
        self.pending = Some(next);
    }

    fn accept(
        &mut self, draft: &[u32], kept: usize, next: u32,
        is_stop: impl Fn(u32) -> bool, cancelled: impl Fn() -> bool, mut publish: impl FnMut(u32) -> bool,
    ) -> bool {
        self.chain.note_verified(draft.len(), kept, false);
        for &token in &draft[..kept] {
            if cancelled() || !self.emit(token, &is_stop, &mut publish) {
                return false;
            }
        }
        self.pending = Some(next);
        self.ids.len() < self.max_tokens
    }

    fn emit(&mut self, token: u32, is_stop: &impl Fn(u32) -> bool, publish: &mut impl FnMut(u32) -> bool) -> bool {
        self.ids.push(token);
        if let Some(suffix) = &mut self.suffix {
            suffix.push(token as i32);
        }
        self.stopped = is_stop(token);
        !self.stopped && publish(token)
    }

    fn cache_completion(&mut self, model: &mut Model, prompt: &[Input]) -> Result<()> {
        if !model.cache_enabled() { return Ok(()); }
        let committed = self.seq.len().checked_sub(prompt.len()).context("completion precedes the end of the prompt")?;
        let output = self.ids.get(..committed).context("committed state extends past the generated output")?;
        self.keys.extend(prompt.iter().enumerate().skip(self.keys.len()).map(|(i, row)| row.cache_key(i)));
        self.keys.extend(output.iter().copied().map(i64::from));
        model.remember_prefix(&self.seq, &self.keys, SnapKind::Finish, false)
    }

    fn result(self) -> Option<Generation> {
        let prompt_elapsed = self.prompt_elapsed?;
        Some(Generation {
            ids: self.ids, stop: self.stopped, prompt_elapsed, decode_elapsed: self.start.elapsed(),
        })
    }
}

fn predicted_token(out: Option<Prediction>) -> Result<u32> {
    match out {
        Some(Prediction::Token(id)) => Ok(id),
        Some(Prediction::Verified(_, _) | Prediction::Cancelled) => anyhow::bail!("unexpected speculative verdict"),
        None => anyhow::bail!("generation step returned no prediction"),
    }
}

struct RecurrentBackend {
    model: Model,
    text: Arc<Text>,
    suffix: SuffixCorpus,
    cache: EmbedCache,
}

impl StepBackend for RecurrentBackend {
    type Request = ActiveRequest;

    fn prepare(&mut self, job: &mut GenRequest) -> Result<ActiveRequest> {
        start_job(&self.model, &self.text, job, &mut self.cache)
    }

    fn open(&mut self, job: &GenRequest, work: &mut ActiveRequest, row: usize, may_wait: bool) -> Result<bool> {
        open_job(&mut self.model, job, work, row, may_wait)
    }

    fn advance(&mut self, job: &mut GenRequest, work: &mut ActiveRequest, stop: &AtomicBool, stats: &SchedStats) -> Result<Option<Finish>> {
        advance_job(&mut self.model, &mut self.suffix, job, work, stop, stats)
    }

    fn advance_batch(&mut self, jobs: &mut ActiveSteps<ActiveRequest>, stop: &AtomicBool, stats: &SchedStats) -> (usize, Result<()>) {
        advance_batch(&mut self.model, &self.suffix, jobs, stop, stats)
    }

    fn on_start(&mut self, job: &GenRequest, work: &mut ActiveRequest, running: usize, waiting: usize, stats: &SchedStats) {
        begin_request(job, work, stats, running, waiting);
    }

    fn on_cancel(&mut self, job: &GenRequest, mut work: ActiveRequest) {
        log_finished(&self.model, job, &mut work, Finish::Cancelled);
    }

    fn step_shape(&self, jobs: &ActiveSteps<ActiveRequest>) -> crate::health::StepShape {
        let decoding = jobs.iter()
            .filter(|(_, _, work)| work.generation.as_ref().is_some_and(|s| s.prompt_elapsed.is_some()))
            .count();
        let prefill = jobs.iter().find_map(|(_, _, work)| {
            work.generation.as_ref().filter(|s| s.prompt_elapsed.is_none()).map(|s| (s.seq.len(), work.input.len()))
        });
        crate::health::StepShape { decoding, prefilling: jobs.len() - decoding, prefill, spec: self.model.draft_limit() > 0 }
    }

    fn cached_prefixes(&self) -> usize {
        self.model.cached_prefixes()
    }

    fn kv_pages(&self) -> (usize, usize) {
        self.model.kv_page_stats()
    }
}

pub(crate) async fn start_worker(
    path: PathBuf, mut options: Options, checkpoint: crate::launch::PreparedCheckpoint, text: Arc<Text>, queue: usize,
) -> Result<Scheduler> {
    options.max_seqs = options.max_seqs.min(queue.max(1));
    Scheduler::start_backend(
        queue,
        options.max_seqs,
        move || {
            let stage = crate::logging::stage("model weights and CUDA buffers");
            let model = Model::with_prepared(&path, options, &checkpoint)?;
            stage.done("ready");
            Ok(RecurrentBackend { model, text, suffix: SuffixCorpus::default(), cache: EmbedCache::default() })
        },
    ).await
}

struct DecodeProgress {
    last: Instant,
    tokens: usize,
    spec: (usize, usize, usize),
}

struct ActiveRequest {
    input: Vec<Input>,
    generation: Option<GenerationState>,
    started: bool,
    cpu_routes: u64,
    batched: bool,
    timing: TokenTiming,
    progress: DecodeProgress,
    prefill_work: usize,
    prefill_secs: f64,
    finished_logged: bool,
}

fn start_job(model: &Model, text: &Text, job: &mut GenRequest, cache: &mut EmbedCache) -> Result<ActiveRequest> {
    ensure!(!job.embed && job.constraint.is_none() && job.think.is_none() && job.params.logprobs.is_none(),
        "generation option is unavailable for this model");
    let ids = std::mem::take(&mut job.tokens).into_iter().map(u32::try_from).collect::<std::result::Result<_, _>>()?;
    let input = inputs_from_tokens(model, text, ids, &std::mem::take(&mut job.images), cache)?;
    Ok(ActiveRequest {
        input, generation: None, started: false, cpu_routes: 0, batched: false, timing: TokenTiming::default(),
        progress: DecodeProgress { last: Instant::now(), tokens: 0, spec: (0, 0, 0) },
        prefill_work: 0, prefill_secs: 0.0, finished_logged: false,
    })
}

fn open_job(model: &mut Model, job: &GenRequest, work: &mut ActiveRequest, row: usize, may_wait: bool) -> Result<bool> {
    let budget = job.max_tokens.min(model.context().saturating_sub(work.input.len()));
    work.generation = GenerationState::open(model, &work.input, budget, &job.params, row, may_wait, &job.cache_points)?;
    Ok(work.generation.is_some())
}

fn advance_batch(model: &mut Model, suffix: &SuffixCorpus, jobs: &mut ActiveSteps<ActiveRequest>, stop: &AtomicBool, stats: &SchedStats) -> (usize, Result<()>) {
    if stop.load(Ordering::Relaxed) {
        return (0, Ok(()));
    }
    let greedy = jobs[0].1.params.greedy();
    let prefill = jobs[0].2.generation.as_ref().unwrap().prompt_elapsed.is_none();
    let rows = if prefill { model.prefill_step } else { model.prefill_chunk() };
    let limits = BatchShape { rows, outputs: model.readout_rows(), sequences: jobs.len() };
    let candidates = jobs.iter().map(|(_, job, work)| {
        let state = work.generation.as_ref().unwrap();
        if state.prompt_elapsed.is_none() != prefill || job.abandoned() || job.params.greedy() != greedy
            || (!greedy && !job.params.uses_device_sampling()) {
            return None;
        }
        let (rows, readout) = if prefill {
            let start = state.seq.len();
            let end = state.prefill_end(start);
            (end - start, if end == work.input.len() { OutputRows::Last } else { OutputRows::None })
        } else {
            if state.ids.len() + 1 >= state.max_tokens || state.stopped
                || state.pending.is_none_or(|id| job.stop_ids.contains(&(id as i32))) {
                return None;
            }
            let remaining = state.max_tokens - state.ids.len() - 1;
            let rows = 1 + model.draft_limit().min(remaining - 1);
            (rows, OutputRows::Verify)
        };
        Some((rows, readout))
    });
    let batch = BatchShape::fitting_prefix(candidates, &limits);
    let count = batch.sequences;
    if count < 2 {
        return (0, Ok(()));
    }
    if !greedy && batch.outputs > 0 {
        match model.reserve_sampling(batch.outputs) {
            Ok(true) => {}
            Ok(false) => return (0, Ok(())),
            Err(err) => return (count, Err(err)),
        }
    }
    let result = if prefill { prefill_batch(model, jobs, count, stats) }
        else { decode_batch(model, suffix, jobs, count, stop, stats) };
    (count, result)
}

fn prefill_batch(model: &mut Model, jobs: &mut ActiveSteps<ActiveRequest>, count: usize, stats: &SchedStats) -> Result<()> {
    let t0 = Instant::now();
    let before = model.cpu_expert_routes();
    let mut shape = BatchShape::default();
    let limits = model.batch_limits(count);
    let mut steps = Vec::with_capacity(count);
    let mut starts = Vec::with_capacity(count);
    for (_, job, work) in jobs.iter_mut().take(count) {
        begin_request(job, work, stats, count, stats.waiting());
        let state = work.generation.as_mut().unwrap();
        let prompt = &work.input;
        let start = state.seq.len();
        starts.push(start);
        let end = state.prefill_end(start);
        let readout = if end == prompt.len() { Readout::next(&job.params, &mut state.rng) } else { Readout::None };
        let skip = model.prefill_skip_features(prompt.len(), start, end - start);
        steps.push(Step::new(&mut shape, &limits, &mut state.seq, &prompt[start..end], readout, skip)?);
    }
    let rows = shape.rows;
    model.forward_steps(&mut steps, shape)?;
    let elapsed = t0.elapsed();
    let step_secs = elapsed.as_secs_f64();
    let picks: Vec<_> = steps.into_iter().map(|step| step.result).collect();
    for (((_, job, work), prediction), start) in jobs.iter_mut().zip(picks).zip(starts) {
        let end = work.generation.as_ref().unwrap().seq.len();
        let chunk = end - start;
        let chunk_secs = step_secs * chunk as f64 / rows.max(1) as f64;
        log_prefill_progress(job, work, end, chunk, chunk_secs);
        let state = work.generation.as_mut().unwrap();
        state.finish_prefill(model, end, end == work.input.len(), prediction)?;
    }
    account_batch_routes(jobs, count, model.cpu_expert_routes() - before);
    stats.record_prefill(rows, elapsed, model.cached_prefixes());
    Ok(())
}

fn decode_batch(model: &mut Model, suffix: &SuffixCorpus, jobs: &mut ActiveSteps<ActiveRequest>, count: usize, stop: &AtomicBool, stats: &SchedStats) -> Result<()> {
    let t0 = Instant::now();
    let before = model.cpu_expert_routes();
    let mut inputs = Vec::with_capacity(count);
    for (_, job, work) in jobs.iter_mut().take(count) {
        let cached_tokens = work.generation.as_ref().unwrap().cached_tokens;
        let (generation, timing, progress, prefill_work, prefill_secs) =
            (&mut work.generation, &mut work.timing, &mut work.progress, work.prefill_work, work.prefill_secs);
        let state = generation.as_mut().unwrap();
        let anchor = state.pending.take().unwrap();
        state.emit(anchor, &|id| job.stop_ids.contains(&(id as i32)),
            &mut |id| publish_token(job, timing, progress, prefill_work, prefill_secs, cached_tokens, stats, id));
        let remaining = state.max_tokens - state.ids.len();
        let draft = state.propose(model, anchor, model.draft_limit().min(remaining - 1), suffix,
            |id| job.stop_ids.contains(&(id as i32)))?;
        inputs.push((anchor, draft));
    }
    if let Some(cost) = &model.spec_cost {
        let max: Vec<_> = inputs.iter().map(|(_, draft)| draft.len()).collect();
        let acc: Vec<_> = jobs.iter().take(count).map(|(_, _, work)| &work.generation.as_ref().unwrap().chain.acceptance).collect();
        let chosen = cost.choose_after_baseline(&max, &acc);
        for (((_, _, work), (_, draft)), length) in jobs.iter_mut().zip(&mut inputs).zip(chosen) {
            work.generation.as_mut().unwrap().chain.trim(draft, length);
        }
    }
    let inputs: Vec<_> = inputs.into_iter().map(|(anchor, draft)| {
        let rows: Vec<_> = crate::speculation::verify_tokens(anchor, &draft).map(Input::Token).collect();
        (rows, draft)
    }).collect();
    let mut shape = BatchShape::default();
    let limits = model.batch_limits(count);
    let mut steps = Vec::with_capacity(count);
    for ((_, job, work), (input, draft)) in jobs.iter_mut().zip(&inputs) {
        let state = work.generation.as_mut().unwrap();
        let readout = if draft.is_empty() { Readout::next(&job.params, &mut state.rng) }
            else {
                Readout::Verify {
                    draft,
                    sample: (!job.params.greedy()).then_some(SampleRow { params: &job.params, rng: &mut state.rng }),
                    cancel: VerifyCancellation::Request(job, stop),
                }
            };
        steps.push(Step::new(&mut shape, &limits, &mut state.seq, input, readout, 0)?);
    }
    let verify_start = Instant::now();
    let verified_rows = shape.rows;
    model.forward_steps(&mut steps, shape)?;
    let verify_elapsed = verify_start.elapsed();
    let picks: Vec<_> = steps.into_iter().map(|step| step.result).collect();
    let mut emitted = count;
    let mut spec_rounds = 0usize;
    let mut spec_emitted = 0usize;
    let mut spec_accepted = 0usize;
    let mut spec_drafted = 0usize;
    for (((_, job, work), (_, draft)), prediction) in jobs.iter_mut().zip(&inputs).zip(picks) {
        let cached_tokens = work.generation.as_ref().unwrap().cached_tokens;
        let (generation, timing, progress, prefill_work, prefill_secs) =
            (&mut work.generation, &mut work.timing, &mut work.progress, work.prefill_work, work.prefill_secs);
        let state = generation.as_mut().unwrap();
        match prediction {
            Some(Prediction::Token(id)) => state.note_decode(id),
            Some(Prediction::Verified(kept, next)) => {
                let prior = state.ids.len();
                let draft_len = draft.len();
                let acc_before = state.chain.accepted;
                let draft_before = state.chain.drafted;
                state.verify_time += verify_elapsed;
                state.accept(draft, kept, next, |id| job.stop_ids.contains(&(id as i32)),
                    || stop.load(Ordering::Relaxed) || job.abandoned(),
                    |id| publish_token(job, timing, progress, prefill_work, prefill_secs, cached_tokens, stats, id));
                let delta = state.ids.len() - prior;
                emitted += delta;
                if draft_len > 0 {
                    spec_rounds += 1;
                    spec_emitted += 1 + delta;
                    spec_accepted += state.chain.accepted - acc_before;
                    spec_drafted += state.chain.drafted - draft_before;
                }
            }
            Some(Prediction::Cancelled) => {}
            None => anyhow::bail!("decode batch returned no prediction"),
        }
        log_decode_progress(model, job, work);
    }
    let elapsed = t0.elapsed();
    if let Some(cost) = &mut model.spec_cost { cost.note_round(count, verified_rows, elapsed.as_secs_f64()); }
    account_batch_routes(jobs, count, model.cpu_expert_routes() - before);
    stats.record_decode(emitted, elapsed);
    stats.record_spec(spec_rounds, spec_emitted, spec_accepted, spec_drafted);
    Ok(())
}

fn account_batch_routes(jobs: &mut ActiveSteps<ActiveRequest>, count: usize, routes: u64) {
    for (i, (_, _, work)) in jobs.iter_mut().take(count).enumerate() {
        work.cpu_routes += routes / count as u64 + u64::from((i as u64) < routes % count as u64);
        work.batched = true;
    }
}

fn begin_request(job: &GenRequest, work: &mut ActiveRequest, stats: &SchedStats, running: usize, waiting: usize) {
    if work.started { return; }
    let prompt_tokens = work.input.len();
    let cached_tokens = work.generation.as_ref().map_or(0, |s| s.cached_tokens);
    let max_tokens = work.generation.as_ref().map_or(job.max_tokens, |s| s.max_tokens);
    stats.record_started(job, prompt_tokens, cached_tokens);
    work.started = true;
    work.progress.last = Instant::now();
    if crate::logging::options().requests {
        crate::logging::event(crate::logging::Level::Info, "request.admitted", serde_json::json!({
            "request_id": job.trace.id,
            "choice": job.trace.choice,
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "max_tokens": max_tokens,
            "queue_ms": job.trace.received.elapsed().as_secs_f64() * 1e3,
            "running": running,
            "waiting": waiting,
            "sampling": job.params,
        }));
    }
}

#[allow(clippy::too_many_arguments)]
fn publish_token(
    job: &GenRequest, timing: &mut TokenTiming, progress: &mut DecodeProgress,
    prefill_work: usize, prefill_secs: f64, cached_tokens: usize, stats: &SchedStats, id: u32,
) -> bool {
    let now = Instant::now();
    if timing.record(now, job.trace.received, stats) {
        if crate::logging::options().requests {
            crate::logging::event(crate::logging::Level::Info, "request.first_token", serde_json::json!({
                "request_id": job.trace.id,
                "choice": job.trace.choice,
                "ttft_ms": now.duration_since(job.trace.received).as_secs_f64() * 1e3,
                "prefill_tokens": prefill_work,
                "cached_tokens": cached_tokens,
                "prefill_tok_s": prefill_work as f64 / prefill_secs.max(1e-9),
            }));
        }
        progress.last = now;
        progress.tokens = 1;
        progress.spec = (0, 0, 0);
    }
    job.events.send(GenEvent::Token(id as i32, None)).is_ok()
}

fn log_prefill_progress(job: &GenRequest, work: &mut ActiveRequest, end: usize, chunk_tokens: usize, chunk_secs: f64) {
    if chunk_tokens == 0 {
        return;
    }
    work.prefill_work += chunk_tokens;
    work.prefill_secs += chunk_secs;
    let every = crate::logging::options().progress_secs;
    if crate::logging::options().requests
        && ((every > 0.0 && work.progress.last.elapsed().as_secs_f64() >= every)
            || crate::logging::enabled(crate::logging::Level::Debug))
    {
        let prompt_tokens = work.input.len();
        let cached_tokens = work.generation.as_ref().map_or(0, |s| s.cached_tokens);
        crate::logging::event(crate::logging::Level::Info, "request.prefill", serde_json::json!({
            "request_id": job.trace.id,
            "choice": job.trace.choice,
            "processed_tokens": end,
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "progress_pct": 100.0 * end as f64 / prompt_tokens.max(1) as f64,
            "chunk_tokens": chunk_tokens,
            "chunk_ms": chunk_secs * 1e3,
            "chunk_tok_s": chunk_tokens as f64 / chunk_secs.max(1e-9),
            "prefill_tok_s": work.prefill_work as f64 / work.prefill_secs.max(1e-9),
        }));
        work.progress.last = Instant::now();
    }
}

fn log_decode_progress(model: &Model, job: &GenRequest, work: &mut ActiveRequest) {
    let interval = crate::logging::options().progress_secs;
    if !crate::logging::options().requests || interval <= 0.0 {
        return;
    }
    let dt = work.progress.last.elapsed().as_secs_f64();
    if dt < interval {
        return;
    }
    let Some(state) = work.generation.as_ref() else { return };
    let output_tokens = state.ids.len();
    let d_acc = state.chain.accepted.saturating_sub(work.progress.spec.0);
    let d_draft = state.chain.drafted.saturating_sub(work.progress.spec.1);
    let d_rounds = state.chain.rounds.saturating_sub(work.progress.spec.2);
    let has_spec = d_rounds > 0 && d_draft > 0;
    crate::logging::event(crate::logging::Level::Info, "request.decode", serde_json::json!({
        "request_id": job.trace.id,
        "choice": job.trace.choice,
        "output_tokens": output_tokens,
        "context_tokens": state.seq.len(),
        "decode_tok_s": output_tokens.saturating_sub(work.progress.tokens) as f64 / dt.max(1e-9),
        "spec_method": has_spec.then_some(model.draft_name()),
        "spec_accepted": has_spec.then_some(d_acc),
        "spec_drafted": has_spec.then_some(d_draft),
        "spec_rounds": has_spec.then_some(d_rounds),
    }));
    work.progress.last = Instant::now();
    work.progress.tokens = output_tokens;
    work.progress.spec = (state.chain.accepted, state.chain.drafted, state.chain.rounds);
}

fn log_finished(model: &Model, job: &GenRequest, work: &mut ActiveRequest, reason: Finish) {
    if work.finished_logged || !work.started || !crate::logging::options().requests {
        return;
    }
    work.finished_logged = true;
    let prompt_tokens = work.input.len();
    let (cached_tokens, output_tokens, spec, draft_ms, verify_ms) = match work.generation.as_ref() {
        Some(state) => (
            state.cached_tokens,
            state.ids.len(),
            state.chain.summary(),
            state.draft_time.as_secs_f64() * 1e3,
            state.verify_time.as_secs_f64() * 1e3,
        ),
        None => (0, 0, None, 0.0, 0.0),
    };
    let decode_secs = work.timing.first.zip(work.timing.last).map_or(0.0, |(first, last)| last.duration_since(first).as_secs_f64());
    let has_prefill = work.prefill_work > 0 && work.prefill_secs > 0.0;
    let has_decode = output_tokens > 1 && decode_secs > 0.0;
    crate::logging::event(crate::logging::Level::Info, "request.finished", serde_json::json!({
        "request_id": job.trace.id,
        "choice": job.trace.choice,
        "finish_reason": format!("{reason:?}"),
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "output_tokens": output_tokens,
        "e2e_ms": job.trace.received.elapsed().as_secs_f64() * 1e3,
        "ttft_ms": work.timing.first.map(|t| t.duration_since(job.trace.received).as_secs_f64() * 1e3),
        "prefill_ms": has_prefill.then_some(work.prefill_secs * 1e3),
        "prefill_tok_s": has_prefill.then(|| work.prefill_work as f64 / work.prefill_secs),
        "decode_ms": has_decode.then_some(decode_secs * 1e3),
        "decode_tok_s": has_decode.then(|| (output_tokens - 1) as f64 / decode_secs),
        "tpot_ms": has_decode.then(|| decode_secs * 1e3 / (output_tokens - 1) as f64),
        "spec_method": spec.map(|_| model.draft_name()),
        "spec_accepted": spec.map(|(acc, _, _)| acc),
        "spec_drafted": spec.map(|(_, draft, _)| draft),
        "spec_rounds": spec.map(|(_, _, rounds)| rounds),
        "spec_draft_ms": spec.map(|_| draft_ms),
        "spec_verify_ms": spec.map(|_| verify_ms),
        "cpu_routes": (work.cpu_routes > 0).then_some(work.cpu_routes),
        "cpu_routes_batched": (work.cpu_routes > 0).then_some(work.batched),
    }));
}

fn advance_job(
    model: &mut Model, suffix: &mut SuffixCorpus, job: &mut GenRequest, work: &mut ActiveRequest, stop: &AtomicBool, stats: &SchedStats,
) -> Result<Option<Finish>> {
    let cancelled = || stop.load(Ordering::Relaxed) || job.abandoned();
    if !work.started {
        if cancelled() {
            return Ok(Some(Finish::Cancelled));
        }
        begin_request(job, work, stats, stats.running.load(Ordering::Relaxed).max(1), stats.waiting());
    }
    let cpu_before = model.cpu_expert_routes();
    let cached_tokens = work.generation.as_ref().unwrap().cached_tokens;
    let prefill_work = work.prefill_work;
    let prefill_secs = work.prefill_secs;
    let (generation, input, timing, progress) = (&mut work.generation, &work.input, &mut work.timing, &mut work.progress);
    let state = generation.as_mut().unwrap();
    let position = state.seq.len();
    let generated = state.ids.len();
    let accepted_before = state.chain.accepted;
    let drafted_before = state.chain.drafted;
    let prefill = state.prompt_elapsed.is_none();
    let start = Instant::now();
    let pending = {
        let mut publish = |id| publish_token(job, timing, progress, prefill_work, prefill_secs, cached_tokens, stats, id);
        state.advance(model, input, &job.params, suffix,
            |id| job.stop_ids.contains(&(id as i32)), cancelled, &mut publish)?
    };
    let elapsed = start.elapsed();
    work.cpu_routes += model.cpu_expert_routes() - cpu_before;
    if prefill {
        let end = work.generation.as_ref().unwrap().seq.len();
        let rows = end - position;
        log_prefill_progress(job, work, end, rows, elapsed.as_secs_f64());
        stats.record_prefill(rows, elapsed, model.cached_prefixes());
    } else {
        let state = work.generation.as_ref().unwrap();
        let tokens = state.ids.len() - generated;
        let d_acc = state.chain.accepted - accepted_before;
        let d_draft = state.chain.drafted - drafted_before;
        stats.record_decode(tokens, elapsed);
        if d_draft > 0 {
            stats.record_spec(1, tokens, d_acc, d_draft);
        }
        log_decode_progress(model, job, work);
    }
    if pending {
        return Ok(None);
    }
    if cancelled() {
        log_finished(model, job, work, Finish::Cancelled);
        return Ok(Some(Finish::Cancelled));
    }
    let prefill_work = work.prefill_work;
    let prefill_secs = work.prefill_secs;
    {
        let (generation, input, timing, progress) = (&mut work.generation, &work.input, &mut work.timing, &mut work.progress);
        let state = generation.as_mut().unwrap();
        if state.prompt_elapsed.is_none() {
            log_finished(model, job, work, Finish::Cancelled);
            return Ok(Some(Finish::Cancelled));
        }
        if let Err(err) = state.cache_completion(model, input) {
            crate::eprintln!("prefix cache: {err:#}");
        }
        stats.cache_entries.store(model.cached_prefixes(), Ordering::Relaxed);
        if state.stopped && let Some(&token) = state.ids.last() {
            publish_token(job, timing, progress, prefill_work, prefill_secs, state.cached_tokens, stats, token);
        }
        if model.suffix_assist > 0 || matches!(model.lookup_draft(), Some(LookupDraft::Suffix(_))) {
            suffix.keep(state.ids.iter().map(|&id| id as i32));
        }
    }
    let reason = if work.generation.as_ref().is_some_and(|s| s.stopped) {
        Finish::Stop
    } else if cancelled() {
        Finish::Cancelled
    } else {
        Finish::Length
    };
    log_finished(model, job, work, reason);
    work.generation = None;
    Ok(Some(reason))
}
