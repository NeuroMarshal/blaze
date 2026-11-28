use clap::ValueEnum;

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

pub(crate) fn truncate_at_non_token(draft: &mut Vec<i64>) {
    if let Some(end) = draft.iter().position(|&id| id < 0 || crate::mm::is_image_key(id)) {
        draft.truncate(end);
    }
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
