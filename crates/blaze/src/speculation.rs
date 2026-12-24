use crate::execution::Span;
use clap::ValueEnum;
use crate::gpu::{DevBuf, HostMapped, Stream, check};
use anyhow::{Context, Result, ensure};
use blaze_sys as sys;

pub(crate) struct DraftReadback(HostMapped);

impl DraftReadback {
    pub(crate) fn new(tokens: usize) -> Result<Self> {
        let bytes = tokens.checked_mul(size_of::<i64>()).context("draft readback size overflows")?;
        Ok(Self(HostMapped::new(bytes)?))
    }

    pub(crate) fn read(&mut self, source: &DevBuf, tokens: usize, stream: &Stream) -> Result<&[i64]> {
        let result = (|| {
            let bytes = tokens.checked_mul(size_of::<i64>()).context("draft readback size overflows")?;
            ensure!(bytes <= self.0.bytes().min(source.bytes()), "draft token readback exceeds capacity");
            check(unsafe {
                sys::cudaMemcpyAsync(self.0.host_ptr().cast_mut(), source.ptr(), bytes, sys::MEMCPY_D2H, stream.0)
            }, "draft token readback")
        })();
        let waited = stream.sync();
        result?;
        waited?;
        Ok(unsafe { std::slice::from_raw_parts(self.0.host_ptr().cast(), tokens) })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum Method {
    Auto,
    None,
    Ngram,
    Suffix,
    Draft,
    Eagle,
    Dflash,
    Mtp,
}

impl std::fmt::Display for Method {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.to_possible_value().unwrap().get_name())
    }
}

impl Method {
    pub fn uses_external_draft(self) -> bool {
        matches!(self, Self::Auto | Self::Draft | Self::Eagle | Self::Dflash)
    }

    pub(crate) fn needs_checkpoint(self) -> bool {
        matches!(self, Self::Draft | Self::Eagle | Self::Dflash)
    }

    pub(crate) fn lookup(self, limit: usize) -> Option<LookupDraft> {
        match self {
            Self::Ngram if limit > 0 => Some(LookupDraft::Ngram(limit)),
            Self::Suffix if limit > 0 => Some(LookupDraft::Suffix(limit)),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DraftLimits {
    pub verify: usize,
    pub tree_width: usize,
    pub tree_depth: usize,
    pub tokens: usize,
    pub suffix_assist: usize,
}

#[derive(Clone, Copy, Default)]
pub struct DraftOverrides {
    pub verify: Option<usize>,
    pub tree_width: Option<usize>,
    pub tree_depth: Option<usize>,
    pub tokens: Option<usize>,
    pub suffix_assist: Option<usize>,
}

impl DraftOverrides {
    pub fn resolve(self, method: Method, kind: Option<crate::drafter::Kind>, default_tokens: Option<usize>,
                   row_capacity: usize) -> Result<DraftLimits> {
        use crate::drafter::Kind;
        let (verify, width, tokens) = match (method, kind) {
            (Method::None, _) => (0, 0, 0),
            (Method::Mtp, _) => (4, 0, 3),
            (_, Some(Kind::Eagle)) => (16, 4, 15),
            (_, Some(Kind::DFlash)) => (9, 0, 7),
            _ => (9, 0, 8),
        };
        let tree_width = self.tree_width.unwrap_or(width);
        let tree_supported = kind == Some(Kind::Eagle) || method == Method::Mtp;
        ensure!(tree_width <= 1 || tree_supported,
            "--draft-tree-width {tree_width}: only EAGLE-4 or checkpoint MTP can expand a draft frontier");
        ensure!(tree_width <= 8, "--draft-tree-width {tree_width}: at most 8 frontier lanes supported");
        ensure!(self.tree_depth.unwrap_or(0) == 0 || tree_width > 1,
            "--draft-tree-depth: the selected speculation operation emits a chain without tree levels");
        let default_depth = if method == Method::Mtp { 3 } else { 8 };
        let tree_depth = if tree_width > 1 { self.tree_depth.unwrap_or(default_depth) } else { 0 };
        ensure!(tree_width <= 1 || tree_depth >= 2, "--draft-tree-depth: tree expansion needs at least 2 levels");
        let assist_supported = method == Method::Mtp || (tree_width <= 1 && kind.is_some());
        ensure!(self.suffix_assist.unwrap_or(0) == 0 || assist_supported,
            "--suffix-assist: suffix replacement requires an MTP or chain neural drafter");
        let assist = if assist_supported {
            self.suffix_assist.unwrap_or(if method == Method::Mtp { 8 } else { 0 })
        } else { 0 };
        let tokens = self.tokens.or(default_tokens).unwrap_or(tokens);
        let tree_verify = if tree_width > 1 {
            (tree_width + (tree_depth - 1) * tree_width * tree_width + 1).min(16)
        } else {
            0
        };
        let verify = if method == Method::None { 0 } else {
            self.verify.unwrap_or(verify.max(tree_verify).max(tokens.max(assist).saturating_add(1))).min(row_capacity)
        };
        let budget = verify.saturating_sub(1);
        Ok(DraftLimits { verify, tree_width, tree_depth, tokens: tokens.min(budget), suffix_assist: assist.min(budget) })
    }
}

/// Rows of the last target step to extend the draft over, for one sequence.
#[derive(Clone, Debug)]
pub struct DraftItem {
    /// sequence row (the draft's KV ring)
    pub row: usize,
    /// first row of the item in the last target step (its captured hidden states)
    pub aux_row: usize,
    /// the token after each extended row (the target's input at the next position)
    pub tokens: Vec<i64>,
    /// position of the first extended row
    pub pos0: usize,
    /// Absolute position of the first target activation written to this sequence's draft KV.
    pub history_start: usize,
    /// Optional multimodal embeddings for prompt rows that overlap an image.
    pub mm: Option<std::sync::Arc<crate::mm::MmInput>>,
}

impl DraftItem {
    pub(crate) fn history_offset(&self) -> Result<usize> {
        self.pos0.checked_sub(self.history_start).context("draft rows precede their sequence history")
    }
}

/// One draft call: extend every item, then draft `k` tokens after each (0: extend only), or with `tree` = (K, D) a
/// tree of depth D with K frontier rows per item instead of the chain.
#[derive(Clone, Debug, Default)]
pub struct DraftPlan {
    pub items: Vec<DraftItem>,
    pub k: usize,
    pub tree: Option<(usize, usize)>,
    /// MTP head: per item the token ids its draft head may propose (ascending; empty: the whole vocabulary). Parallel to
    /// `items` or empty.
    pub cands: Vec<Vec<i32>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LookupDraft {
    Ngram(usize),
    Suffix(usize),
}

impl LookupDraft {
    pub(crate) fn limit(self) -> usize {
        match self {
            Self::Ngram(limit) | Self::Suffix(limit) => limit,
        }
    }

    pub(crate) fn draft<T: Copy + Into<i64>>(
        self, prompt: &[i64], output: &[T], room: usize,
        corpus: &crate::suffix::SuffixCorpus, index: &mut Option<crate::suffix::SuffixIndex>,
    ) -> Vec<i64> {
        let limit = room.min(self.limit());
        if limit == 0 {
            return Vec::new();
        }
        let mut draft = match self {
            Self::Ngram(_) => ngram_draft(prompt, output, limit),
            Self::Suffix(_) => {
                let output = output.iter().map(|&id| i32::try_from(id.into()).unwrap_or(-1));
                corpus.propose(index, prompt, output, limit).0
            }
        };
        truncate_at_non_token(&mut draft);
        draft
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Ngram(_) => "n-gram",
            Self::Suffix(_) => "suffix",
        }
    }
}

/// Prompt-lookup draft: the longest suffix of `ctx` of max_n .. min_n tokens that occurred earlier (most recent
/// occurrence, within the last 64K tokens), and up to k tokens that followed it.
pub fn propose(ctx: &[i64], max_n: usize, min_n: usize, k: usize) -> Vec<i64> {
    let len = ctx.len();
    let lo = len.saturating_sub(1 << 16);
    for n in (min_n..=max_n).rev() {
        if len <= n {
            continue;
        }
        let tail = &ctx[len - n..];
        // most recent earlier occurrence whose continuation exists
        let mut i = len - n;
        while i > lo {
            i -= 1;
            if ctx[i..i + n] == *tail {
                let start = i + n;
                let end = (start + k).min(len);
                if start < end {
                    return ctx[start..end].to_vec();
                }
            }
        }
    }
    Vec::new()
}

fn ngram_draft<T: Copy + Into<i64>>(prompt: &[i64], output: &[T], limit: usize) -> Vec<i64> {
    let skip = (prompt.len() + output.len()).saturating_sub(1 << 16);
    let tail: Vec<_> = prompt[skip.min(prompt.len())..].iter().copied().chain(
        output[skip.saturating_sub(prompt.len())..].iter().copied().map(Into::into),
    ).collect();
    propose(&tail, 4, 1, limit)
}

/// Suffix assist: the suffix draft replaces the drafter's from this many expected accepted tokens; BLAZE_SUFFIX_ASSIST_SCORE
/// overrides it. 27B MTP (`spec_bench.py`, chars/s of code / essay / essay again, tok/s of 2 sessions): none 759 / 611 /
/// 586, 256; from 2: 1109 / 542 / 928, 240 (a two-token match drafts on prose); 3 and 4: 1221 / 635 / 611, 241; 6: 1250 /
/// 610 / 861, 265.
const SUFFIX_ASSIST_SCORE: f32 = 6.0;

fn suffix_assist_score() -> f32 {
    static V: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BLAZE_SUFFIX_ASSIST_SCORE").ok().and_then(|v| v.parse().ok()).unwrap_or(SUFFIX_ASSIST_SCORE))
}

pub(crate) fn suffix_assist((mut proposal, score): (Vec<i64>, f32), neural_len: usize) -> Option<Vec<i64>> {
    truncate_at_non_token(&mut proposal);
    (score >= suffix_assist_score() && proposal.len() > neural_len).then_some(proposal)
}

pub(crate) fn truncate_at_non_token(draft: &mut Vec<i64>) {
    if let Some(end) = draft.iter().position(|&id| id < 0 || crate::mm::is_image_key(id)) {
        draft.truncate(end);
    }
}

pub(crate) fn verify_tokens<T: Copy>(anchor: T, draft: &[T]) -> impl Iterator<Item = T> + '_ {
    std::iter::once(anchor).chain(draft.iter().copied())
}

pub(crate) fn match_picks<T: Eq + Copy>(
    draft: &[T],
    picks: impl IntoIterator<Item = T>,
) -> (usize, T) {
    let mut picks = picks.into_iter();
    let mut last = None;
    let emitted = visit_verified_chain(draft, || {
        let pick = picks.next().expect("one target prediction per row");
        last = Some(pick);
        Some((pick, false))
    });
    (emitted - 1, last.expect("verification always reads the anchor prediction"))
}

pub(crate) fn visit_verified_chain<T: Eq>(draft: &[T], mut read: impl FnMut() -> Option<(T, bool)>) -> usize {
    let mut emitted = 0;
    while let Some((token, finished)) = read() {
        let matched = draft.get(emitted) == Some(&token);
        emitted += 1;
        if finished || !matched {
            break;
        }
    }
    emitted
}

#[derive(Clone, Copy)]
pub(crate) struct Verification {
    span: Span,
}

impl Verification {
    pub(crate) fn new(span: Span) -> Self {
        Self { span }
    }

    pub(crate) fn span(self) -> Span {
        self.span
    }

    pub(crate) fn position_after(self, rows: usize) -> usize {
        debug_assert!(rows <= self.span.len);
        self.span.start() + rows
    }

    pub(crate) fn resolve(self, selection: CommitRows<'_>, parents: Option<&[i32]>) -> Result<VerifiedCommit> {
        selection.validate(self.span.len, parents)?;
        let len = selection.len();
        let kv_len = self.position_after(len);
        Ok(VerifiedCommit { accepted: Span { len, kv_len, ..self.span } })
    }
}

#[derive(Clone, Copy)]
pub(crate) struct VerifiedCommit {
    accepted: Span,
}

impl VerifiedCommit {
    pub(crate) fn new(row: usize, offset: usize, start: usize, len: usize) -> Result<Self> {
        let kv_len = start.checked_add(len).context("verified commit position overflows")?;
        Ok(Self { accepted: Span { row, offset, len, kv_len } })
    }

    pub(crate) fn accepted(self) -> Span {
        self.accepted
    }

    pub(crate) fn apply<T>(self, write: impl FnOnce(Span) -> T) -> T {
        write(self.accepted)
    }
}

#[derive(Clone, Copy)]
pub(crate) enum CommitRows<'a> {
    Prefix(usize),
    Path(&'a [usize]),
}

impl CommitRows<'_> {
    pub(crate) fn accepted_drafts(matched: usize) -> Self {
        Self::Prefix(matched + 1)
    }

    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Prefix(n) => *n,
            Self::Path(rows) => rows.len(),
        }
    }

    pub(crate) fn validate(&self, available: usize, parents: Option<&[i32]>) -> Result<()> {
        ensure!(self.len() <= available, "commit has {} rows, only {available} were verified", self.len());
        if let Self::Path(rows) = self {
            ensure!(rows.last().is_none_or(|&end| end < available)
                && rows.first().is_none_or(|&first| first == 0)
                && rows.windows(2).all(|p| p[0] < p[1]),
                "tree path {rows:?} must start at 0 and increase within {available} rows");
        }
        let row = |index| match self { Self::Prefix(_) => index, Self::Path(rows) => rows[index] };
        if let Some(parents) = parents {
            ensure!(parents.len() == available, "parent count must match verification rows");
            ensure!((1..self.len()).all(|j| parents[row(j)] == row(j - 1) as i32),
                "commit rows must be an ancestor path of the verified tree");
        } else if let Self::Path(rows) = self {
            ensure!(rows.iter().enumerate().all(|(j, &r)| r == j), "a verified chain can only commit a prefix");
        }
        Ok(())
    }
}

/// Draft acceptance of one request by depth: decayed counts of the draft tokens at depth j that were compared (all
/// before them accepted) and accepted. Copying is bursty (a draft that starts right tends to stay right), so the
/// chance at depth j given j - 1 is tracked per depth, shrunk towards the depth before when j has few samples.
#[derive(Default)]
pub(crate) struct Acceptance {
    reached: [f64; 16],
    accepted: [f64; 16],
}

impl Acceptance {
    /// A round: the first `matched` of `tried` compared draft tokens were accepted.
    pub(crate) fn note(&mut self, matched: usize, tried: usize) {
        let tried = tried.min(16);
        for j in 0..tried {
            self.reached[j] = 0.9 * self.reached[j] + 1.0;
            self.accepted[j] = 0.9 * self.accepted[j] + (j < matched) as u8 as f64;
        }
        // Gently decay unprobed deeper depths back toward the conditional prior so trimmed lengths do not stay frozen.
        for j in tried..16 {
            self.reached[j] *= 0.97;
            self.accepted[j] *= 0.97;
        }
    }

    /// Chance that the draft token at depth d (from 1) is accepted given the ones before were; `prev`: the estimate
    /// at depth d - 1 (0.5 before depth 1).
    fn conditional(&self, d: usize, prev: f64) -> f64 {
        let j = (d - 1).min(15);
        (self.accepted[j] + prev) / (self.reached[j] + 1.0)
    }
}

/// Shared chain-speculation tracker used by every scheduler backend: owns depth acceptance,
/// shadow-draft scoring when adaptive cost trims a draft to zero, and cumulative counts.
pub(crate) struct ChainTracker<T> {
    pub(crate) acceptance: Acceptance,
    shadow: Option<T>,
    pub(crate) drafted: usize,
    pub(crate) accepted: usize,
    pub(crate) rounds: usize,
}

impl<T> Default for ChainTracker<T> {
    fn default() -> Self {
        Self { acceptance: Acceptance::default(), shadow: None, drafted: 0, accepted: 0, rounds: 0 }
    }
}

impl<T: Copy + Eq> ChainTracker<T> {
    pub(crate) fn trim(&mut self, draft: &mut Vec<T>, limit: usize) {
        self.shadow = draft.first().copied().filter(|_| limit == 0);
        draft.truncate(limit);
    }

    pub(crate) fn set_shadow(&mut self, token: Option<T>) {
        self.shadow = token;
    }

    pub(crate) fn note_decode(&mut self, next: T) {
        if let Some(draft) = self.shadow.take() {
            self.acceptance.note(usize::from(draft == next), 1);
        }
    }

    pub(crate) fn note_verified(&mut self, drafted: usize, matched: usize, stopped_early: bool) {
        if drafted == 0 {
            return;
        }
        let tried = if stopped_early { matched } else { (matched + 1).min(drafted) };
        self.acceptance.note(matched, tried);
        self.drafted += drafted;
        self.accepted += matched;
        self.rounds += 1;
    }

    pub(crate) fn note_tree(&mut self, max_depth: usize, matched: usize) {
        if max_depth == 0 {
            return;
        }
        self.rounds += 1;
        self.drafted += max_depth;
        self.accepted += matched.min(max_depth);
    }

    pub(crate) fn summary(&self) -> Option<(usize, usize, usize)> {
        (self.rounds > 0 && self.drafted > 0).then_some((self.accepted, self.drafted, self.rounds))
    }

    pub(crate) fn truncate_at_stop(draft: &mut Vec<T>, is_stop: impl Fn(T) -> bool) {
        if let Some(first_stop) = draft.iter().position(|&token| is_stop(token)) {
            draft.truncate(first_stop);
        }
    }
}

const NARROW_BATCH: usize = 16;

/// Online cost model of speculation: seconds of a one-token decode step and of a verify round of `(sequences, rows)`
/// (verify + commit and the next draft), as decayed means. A round with a draft of d tokens emits
/// `1 + sum_{j=1..d} prod_{i<=j} c_i` tokens on average (c_i: the request's acceptance at depth i); the draft is cut to
/// the length with the most tokens per second, and a plain step runs instead when it is faster.
#[derive(Default)]
pub(crate) struct SpecCost {
    /// seconds of a plain decode step including the next draft, by batch size
    decode: Vec<f64>,
    /// sample counts per decode batch size (#1: eager warmup, #2: CUDA graph capture/instantiate, #3: anchors EMA)
    decode_n: Vec<u32>,
    /// seconds of a verify round (verify + commit + next draft), indexed by `[sequences][rows]`
    verify: Vec<Vec<f64>>,
    /// sample counts per `[sequences][rows]` verify shape
    verify_n: Vec<Vec<u32>>,
    /// total recorded rounds, used for periodic +1 draft exploration so stale buckets can recover
    rounds: u64,
}

impl SpecCost {
    pub(crate) fn choose_after_baseline(&self, max: &[usize], acc: &[&Acceptance]) -> Vec<usize> {
        if self.decode.get(max.len()).copied().unwrap_or(0.0) <= 0.0 {
            return vec![0; max.len()];
        }
        self.choose(max, acc)
    }

    pub(crate) fn note_round(&mut self, sequences: usize, rows: usize, seconds: f64) {
        if rows == sequences { self.note_decode(sequences, seconds); } else { self.note_verify(sequences, rows, seconds); }
    }

    pub(crate) fn note_decode(&mut self, sequences: usize, seconds: f64) {
        self.rounds = self.rounds.wrapping_add(1);
        Self::note(&mut self.decode, &mut self.decode_n, sequences, seconds);
    }

    pub(crate) fn note_verify(&mut self, sequences: usize, rows: usize, seconds: f64) {
        self.rounds = self.rounds.wrapping_add(1);
        if self.verify.len() <= sequences {
            self.verify.resize_with(sequences + 1, Vec::new);
            self.verify_n.resize_with(sequences + 1, Vec::new);
        }
        Self::note(&mut self.verify[sequences], &mut self.verify_n[sequences], rows, seconds);
    }

    fn note(table: &mut Vec<f64>, counts: &mut Vec<u32>, n: usize, t: f64) {
        if table.len() <= n {
            table.resize(n + 1, 0.0);
            counts.resize(n + 1, 0);
        }
        let c = &mut counts[n];
        let x = &mut table[n];
        *c = c.saturating_add(1);
        if *c <= 2 {
            // StageGraphs executes call #1 eagerly (warmup) and call #2 with stream.sync() + graph capture/instantiate
            // (30-100 ms spike). Wait for call #3 (first steady-state graph replay) before anchoring the bucket.
            return;
        }
        if *c == 3 || *x == 0.0 {
            *x = t;
        } else {
            // Clamp transient spikes (e.g. cold page fault or swap jitter) so a single outlier never locks out deeper drafts.
            let clamped = t.min(*x * 1.5);
            *x = 0.8 * *x + 0.2 * clamped;
        }
    }

    /// Measured value at n, else interpolated between the nearest measured sizes (constant beyond them).
    fn lookup(table: &[f64], n: usize) -> Option<f64> {
        if let Some(&t) = table.get(n).filter(|&&t| t > 0.0) {
            return Some(t);
        }
        let measured = |(_, value): &(usize, f64)| *value > 0.0;
        let split = n.min(table.len());
        let lower = table[..split].iter().copied().enumerate().rev().find(measured);
        let upper = table[split..].iter().copied().enumerate()
            .map(|(i, value)| (i + split, value)).find(measured);
        match (lower, upper) {
            (Some((lo, a)), Some((hi, b))) => Some(a + (b - a) * (n as f64 - lo as f64) / (hi as f64 - lo as f64)),
            (Some((_, value)), None) | (None, Some((_, value))) => Some(value),
            (None, None) => None,
        }
    }

    /// Verify seconds of `rows` rows in a batch of `n`: measured for this concurrency `n`, interpolated within the
    /// same narrow-MoE chunk bucket (`NARROW_BATCH = 16` rows), or extrapolated with a step penalty when crossing a
    /// narrow-batch boundary (16 -> 17 forces a second narrow MoE pass) until directly measured.
    fn verify_time(&self, n: usize, rows: usize, decode: f64) -> f64 {
        let row_table = self.verify.get(n).map(Vec::as_slice).unwrap_or(&[]);
        if let Some(&t) = row_table.get(rows).filter(|&&t| t > 0.0) {
            return t;
        }
        let chunk_of = |r: usize| r.saturating_sub(1) / NARROW_BATCH;
        let target_chunk = chunk_of(rows);
        let measured = |(_, value): &(usize, f64)| *value > 0.0;
        let split = rows.min(row_table.len());
        let lower = row_table[..split].iter().copied().enumerate().rev().find(measured)
            .filter(|&(lo, _)| lo > n)
            .or(Some((n, decode)));
        let upper = row_table[split..].iter().copied().enumerate()
            .map(|(i, value)| (i + split, value)).find(measured);
        match (lower, upper) {
            (Some((lo, a)), Some((hi, b))) if hi > lo && chunk_of(lo) == target_chunk && chunk_of(hi) == target_chunk => {
                a + (b - a) * (rows as f64 - lo as f64) / (hi as f64 - lo as f64)
            }
            (Some((lo, a)), _) if chunk_of(lo) == target_chunk => {
                a * (1.0 + 0.05 * rows.saturating_sub(lo) as f64)
            }
            (Some((lo, a)), _) => {
                // Crossing into an unmeasured higher narrow-batch chunk (e.g. 16 -> 17 rows): penalize by the extra
                // narrow pass until the periodic +1 probe records a real sample above the boundary.
                let extra_chunks = target_chunk.saturating_sub(chunk_of(lo)) as f64;
                let base = a * (1.0 + 0.55 * extra_chunks);
                base * (1.0 + 0.03 * rows.saturating_sub(target_chunk * NARROW_BATCH + 1) as f64)
            }
            _ => decode * (1.0 + 0.05 * rows.saturating_sub(n) as f64),
        }
    }

    /// Draft lengths of a batch (requests with drafts of up to `max[i]` tokens, acceptance `acc[i]`); all zero: a
    /// plain step. Draft tokens go one at a time to the request whose next token adds the most expected tokens; the
    /// prefix of that order with the most tokens per second wins.
    pub(crate) fn choose(&self, max: &[usize], acc: &[&Acceptance]) -> Vec<usize> {
        let n = max.len();
        let Some(decode) = Self::lookup(&self.decode, n) else { return max.to_vec() };
        let (mut d, mut p, mut c) = (vec![0usize; n], vec![1.0f64; n], vec![0.5f64; n]);
        let mut tokens = n as f64;
        let (mut best, mut rate) = (d.clone(), n as f64 / decode);
        let mut probe_idx = None;
        loop {
            let next = (0..n)
                .filter(|&i| d[i] < max[i])
                .map(|i| (i, p[i] * acc[i].conditional(d[i] + 1, c[i])))
                .max_by(|a, b| a.1.total_cmp(&b.1));
            let Some((i, gain)) = next else { break };
            c[i] = acc[i].conditional(d[i] + 1, c[i]);
            p[i] = gain;
            d[i] += 1;
            tokens += gain;
            let r = tokens / self.verify_time(n, n + d.iter().sum::<usize>(), decode);
            if r > rate {
                (best, rate) = (d.clone(), r);
                probe_idx = None;
            } else if probe_idx.is_none() {
                probe_idx = Some(i);
            }
        }
        if self.rounds > 0 && self.rounds.is_multiple_of(32) && let Some(i) = probe_idx {
            best[i] += 1;
        }
        best
    }

    /// Draft-tree nodes per request of a batch: `gains[i]` the expected accepted tokens each further node of request i
    /// adds, best first. Nodes go one at a time to the request whose next node adds the most; the prefix of that order
    /// with the most tokens per second wins (all zero: a plain step).
    pub(crate) fn choose_gains(&self, gains: &[Vec<f64>]) -> Vec<usize> {
        let n = gains.len();
        // no plain step timed yet (tree rounds never run one): a plain step now, so that the model has its base
        let Some(decode) = Self::lookup(&self.decode, n) else { return vec![0; n] };
        let mut d = vec![0usize; n];
        let mut tokens = n as f64;
        let (mut best, mut rate) = (d.clone(), n as f64 / decode);
        let mut probe_idx = None;
        loop {
            let next = (0..n).filter(|&i| d[i] < gains[i].len()).map(|i| (i, gains[i][d[i]])).max_by(|a, b| a.1.total_cmp(&b.1));
            let Some((i, g)) = next else { break };
            d[i] += 1;
            tokens += g;
            let r = tokens / self.verify_time(n, n + d.iter().sum::<usize>(), decode);
            if r > rate {
                (best, rate) = (d.clone(), r);
                probe_idx = None;
            } else if probe_idx.is_none() {
                probe_idx = Some(i);
            }
        }
        if self.rounds > 0 && self.rounds.is_multiple_of(32) && let Some(i) = probe_idx {
            best[i] += 1;
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires CUDA"]
    fn draft_readback_orders_copy_and_fences_on_rejected_size() -> Result<()> {
        crate::gpu::set_device(0)?;
        let stream = Stream::new()?;
        let source = DevBuf::new(3 * size_of::<i64>())?;
        let mut readback = DraftReadback::new(2)?;
        let tokens = [19i64, 41, 67];
        source.upload_async(&tokens, &stream)?;
        assert!(readback.read(&source, 3, &stream).is_err());
        assert_eq!(readback.read(&source, 2, &stream)?, [19, 41]);
        Ok(())
    }

    #[test]
    fn speculation_cost_interpolates_between_observed_shapes() {
        let table = [0.0, 1.0, 0.0, 3.0];
        assert_eq!(SpecCost::lookup(&[], 1), None);
        assert_eq!(SpecCost::lookup(&table, 0), Some(1.0));
        assert_eq!(SpecCost::lookup(&table, 1), Some(1.0));
        assert_eq!(SpecCost::lookup(&table, 2), Some(2.0));
        assert_eq!(SpecCost::lookup(&table, 4), Some(3.0));
    }

    #[test]
    fn speculation_cost_ignores_graph_capture_spike() {
        let mut cost = SpecCost::default();
        // Call #1: eager warmup; call #2: CUDA graph capture/instantiate spike.
        cost.note_decode(1, 0.025);
        cost.note_decode(1, 0.060);
        cost.note_verify(1, 5, 0.030);
        cost.note_verify(1, 5, 0.080);
        // Neither bucket is anchored until call #3 (first steady-state graph replay).
        assert_eq!(SpecCost::lookup(&cost.decode, 1), None);
        assert_eq!(cost.verify.get(1).and_then(|t| SpecCost::lookup(t, 5)), None);
        cost.note_decode(1, 0.010);
        cost.note_verify(1, 5, 0.012);
        let mut acc = Acceptance::default();
        for _ in 0..8 {
            acc.note(3, 4);
        }
        // With linear interpolation from (1, 0.010) to (5, 0.012), d=3 avoids the 0%-accepted 4th token rather than collapsing to 0.
        assert_eq!(cost.choose(&[4], &[&acc]), vec![3]);
        let mut acc4 = Acceptance::default();
        for _ in 0..8 {
            acc4.note(4, 4);
        }
        assert_eq!(cost.choose(&[4], &[&acc4]), vec![4]);
        // Unprobed deeper depths slowly decay back toward the parent prior rather than staying frozen.
        let mut trimmed = Acceptance::default();
        for _ in 0..10 {
            trimmed.note(1, 2);
        }
        let cold = trimmed.conditional(2, 0.8);
        for _ in 0..40 {
            trimmed.note(1, 1);
        }
        assert!(trimmed.conditional(2, 0.8) > cold);
        // verify_time interpolates down to (n, decode) instead of clamping flat to the sole higher verify sample.
        let mut interp = SpecCost::default();
        for _ in 0..3 {
            interp.note_decode(4, 0.010);
            interp.note_verify(4, 16, 0.034);
        }
        assert!((interp.verify_time(4, 8, 0.010) - 0.018).abs() < 1e-9);
        // Concurrency isolation: C=1 measurements must not pollute C=4 buckets, and 16 -> 17 applies chunk cliff penalty.
        for _ in 0..3 {
            interp.note_verify(1, 8, 0.011);
        }
        assert!((interp.verify_time(4, 8, 0.010) - 0.018).abs() < 1e-9);
        assert!(interp.verify_time(4, 17, 0.010) > 0.050);
        // Once rows=17 is actually measured (e.g., on an all-GPU model), the measured value wins directly.
        for _ in 0..3 {
            interp.note_verify(4, 17, 0.036);
        }
        assert!((interp.verify_time(4, 17, 0.010) - 0.036).abs() < 1e-9);
    }

    #[test]
    fn lookup_preserves_the_budget_and_stops_at_media_rows() {
        let corpus = crate::suffix::SuffixCorpus::default();
        let prompt = [10, 11, 20, 1 << 62, 21];
        for lookup in [LookupDraft::Ngram(4), LookupDraft::Suffix(4)] {
            assert_eq!(lookup.draft(&prompt, &[10u32, 11], 3, &corpus, &mut None), [20]);
            assert!(lookup.draft(&prompt, &[10i32, 11], 0, &corpus, &mut None).is_empty());
        }
    }

    #[test]
    fn verified_prefix_includes_a_target_prediction_on_match_and_rejection() {
        for (draft, picks, expected) in [
            (&[2, 3][..], &[2, 3, 4][..], (2, 4)),
            (&[2, 3][..], &[2, 4, 5][..], (1, 4)),
            (&[2, 3][..], &[9, 4, 5][..], (0, 9)),
        ] {
            let mut sampled = 0;
            let picks = picks.iter().copied().inspect(|_| sampled += 1);
            assert_eq!(match_picks(draft, picks), expected);
            assert_eq!(sampled, expected.0 + 1);
        }
    }

    #[test]
    fn finished_request_does_not_read_the_rest_of_the_verified_chain() {
        let mut reads = 0;
        let emitted = visit_verified_chain(&[2, 3], || {
            reads += 1;
            Some((2, true))
        });
        assert_eq!((emitted, reads), (1, 1));
    }

    #[test]
    fn chain_tracker_scores_shadow_drafts_and_stop_truncation() {
        let mut tracker = ChainTracker::<i64>::default();
        let mut draft = vec![10, 20, 30, 99, 40];
        ChainTracker::truncate_at_stop(&mut draft, |t| t == 99);
        assert_eq!(draft, [10, 20, 30]);
        tracker.trim(&mut draft, 0);
        assert!(draft.is_empty());
        tracker.note_decode(10);
        assert!(tracker.acceptance.conditional(1, 0.5) > 0.5);
        tracker.note_verified(3, 2, false);
        assert_eq!((tracker.drafted, tracker.accepted), (3, 2));
        tracker.note_verified(3, 1, true);
        assert_eq!((tracker.drafted, tracker.accepted), (6, 3));
        assert_eq!(tracker.summary(), Some((3, 6, 2)));

        let mut tree_tracker = ChainTracker::<i64>::default();
        assert_eq!(tree_tracker.summary(), None);
        tree_tracker.note_verified(0, 0, false);
        tree_tracker.note_tree(0, 2);
        assert_eq!(tree_tracker.summary(), None);
        tree_tracker.note_tree(4, 3);
        tree_tracker.note_tree(4, 6);
        assert_eq!(tree_tracker.summary(), Some((7, 8, 2)));
    }

    #[test]
    fn verification_counts_accepted_positions_independently_of_reserved_rows() -> Result<()> {
        let span = Span::append(6, 1, 59, 5, 64)?;
        let verification = Verification::new(span);
        assert_eq!(verification.position_after(1), 60);
        let rollback = verification.resolve(CommitRows::Prefix(0), None)?.accepted();
        assert_eq!((rollback.row, rollback.offset, rollback.kv_len, rollback.len), (1, 6, 59, 0));
        let parents = [-1, 0, 0, 2, 3];
        let accepted = verification.resolve(CommitRows::Path(&[0, 2, 3]), Some(&parents))?.accepted();
        assert_eq!((accepted.start(), accepted.kv_len, accepted.len), (59, 62, 3));
        assert!(verification.resolve(CommitRows::Path(&[0, 1, 3]), Some(&parents)).is_err());
        assert!(verification.resolve(CommitRows::Prefix(6), None).is_err());
        Ok(())
    }

    #[test]
    fn spec_cost_clamps_swap_spikes_and_probes_at_32_rounds() {
        let mut cost = SpecCost::default();
        // Anchor decode(1) = 18 ms and verify(4) = 19 ms (3 calls to pass warmup + graph capture).
        for _ in 0..3 {
            cost.note_decode(1, 0.018);
            cost.note_verify(1, 4, 0.019);
        }
        // Single 45 ms swap spike must be clamped at 1.5x (28.5 ms), keeping EMA <= 20.9 ms.
        cost.note_verify(1, 4, 0.045);
        assert!(cost.verify[1][4] < 0.0215, "verify EMA poisoned by spike: {}", cost.verify[1][4]);
        // Probe triggers at rounds % 32 == 0 when a deeper draft was trimmed.
        let mut acc = Acceptance::default();
        for _ in 0..4 {
            acc.note(0, 1);
        }
        cost.verify[1][2] = 0.040; // artificially slow verify(1, 2) so normal choose picks 0
        cost.rounds = 32;
        assert_eq!(cost.choose(&[3], &[&acc]), vec![1]);
        assert_eq!(cost.choose_gains(&[vec![0.05, 0.02, 0.01]]), vec![1]);
        cost.rounds = 31;
        assert_eq!(cost.choose(&[3], &[&acc]), vec![0]);
        assert_eq!(cost.choose_gains(&[vec![0.05, 0.02, 0.01]]), vec![0]);
    }
}
