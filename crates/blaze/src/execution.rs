use anyhow::{Context, Result, ensure};
use std::ops::Range;
use crate::layer_walk::BoundVisit;

pub(crate) trait ForwardOps {
    type MixerOutput;

    fn visits(&self) -> &[BoundVisit];
    fn begin(&mut self) -> Result<()>;
    fn stages(&self) -> Option<&[Range<usize>]> { None }
    fn enter_stage(&mut self, _first: BoundVisit) -> Result<()> { Ok(()) }
    fn run_stage(&mut self, visits: Range<usize>) -> Result<()> {
        for index in visits {
            let visit = self.visits()[index];
            let mixed = self.mix(visit)?;
            self.feed_forward(index, visit, mixed)?;
        }
        Ok(())
    }
    fn mix(&mut self, visit: BoundVisit) -> Result<Self::MixerOutput>;
    fn feed_forward(&mut self, index: usize, visit: BoundVisit, mixed: Self::MixerOutput) -> Result<()>;
    fn finish(&mut self) -> Result<()>;
}

pub(crate) fn forward(ops: &mut impl ForwardOps) -> Result<()> {
    ops.begin()?;
    if let Some(count) = ops.stages().map(|stages| stages.len()) {
        for stage in 0..count {
            let visits = ops.stages().unwrap()[stage].clone();
            ops.enter_stage(ops.visits()[visits.start])?;
            ops.run_stage(visits)?;
        }
    } else {
        ops.run_stage(0..ops.visits().len())?;
    }
    ops.finish()
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Readout {
    None,
    Last,
    Verify,
}

impl Readout {
    pub(crate) fn count(self, rows: usize) -> usize {
        match self {
            Self::None => 0,
            Self::Last => 1,
            Self::Verify => rows,
        }
    }
}

#[derive(Default)]
pub(crate) struct BatchShape {
    pub(crate) rows: usize,
    pub(crate) outputs: usize,
    pub(crate) sequences: usize,
}

impl BatchShape {
    pub(crate) fn try_push(&mut self, rows: usize, readout: Readout, limits: &Self) -> Option<usize> {
        let offset = self.rows;
        let total = offset.checked_add(rows)?;
        let outputs = self.outputs.checked_add(readout.count(rows))?;
        if rows == 0 || total > limits.rows || outputs > limits.outputs || self.sequences >= limits.sequences {
            return None;
        }
        self.rows = total;
        self.outputs = outputs;
        self.sequences += 1;
        Some(offset)
    }

    pub(crate) fn select<T>(
        candidates: impl IntoIterator<Item = (T, usize, Readout)>,
        limits: &Self,
        mut accept: impl FnMut(T),
    ) -> Self {
        let mut batch = Self::default();
        for (id, rows, readout) in candidates {
            if batch.try_push(rows, readout, limits).is_none() {
                break;
            }
            accept(id);
        }
        batch
    }

    pub(crate) fn fitting_prefix(
        candidates: impl IntoIterator<Item = Option<(usize, Readout)>>, limits: &Self,
    ) -> Self {
        Self::select(candidates.into_iter().map_while(|candidate| candidate).map(|(rows, readout)| ((), rows, readout)),
            limits, |_| {})
    }

    pub(crate) fn decode_then_prefill(
        pending: impl IntoIterator<Item = bool>, target: usize, limits: &Self,
    ) -> (Vec<usize>, Option<(usize, usize)>) {
        let mut order = Vec::new();
        let mut prefill = None;
        let decode = pending.into_iter().enumerate().filter_map(|(index, ready)| {
            if ready {
                Some((index, 1, Readout::Last))
            } else {
                prefill.get_or_insert(index);
                None
            }
        });
        let batch = Self::select(decode, limits, |index| order.push(index));
        let budget = batch.prefill_budget(target, limits);
        (order, prefill.filter(|_| budget > 0).map(|index| (index, budget)))
    }

    pub(crate) fn prefill_budget(&self, target: usize, limits: &Self) -> usize {
        if self.sequences >= limits.sequences {
            return 0;
        }
        target.saturating_sub(self.rows).max(1).min(limits.rows.saturating_sub(self.rows))
    }

    pub(crate) fn append(
        &mut self, row: usize, position: usize, rows: usize, context: usize, readout: Readout, limits: &Self,
    ) -> Result<Span> {
        let span = Span::append(self.rows, row, position, rows, context)?;
        ensure!(self.try_push(span.len, readout, limits).is_some(),
            "execution exceeds step capacity of {} rows, {} outputs and {} sequences",
            limits.rows, limits.outputs, limits.sequences);
        Ok(span)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Span {
    pub offset: usize,
    pub len: usize,
    pub kv_len: usize,
    pub row: usize,
}

impl Span {
    pub(crate) fn append(offset: usize, row: usize, position: usize, rows: usize, context: usize) -> Result<Self> {
        Ok(Self { offset, len: rows, row, kv_len: span_end(position, rows, context)? })
    }

    pub(crate) fn start(self) -> usize {
        self.kv_len - self.len
    }

    pub(crate) fn output_rows(self, readout: Readout) -> std::ops::Range<usize> {
        let end = self.offset + self.len;
        match readout {
            Readout::None => end..end,
            Readout::Last => end - 1..end,
            Readout::Verify => self.offset..end,
        }
    }
}

pub(crate) fn span_end(position: usize, rows: usize, context: usize) -> Result<usize> {
    ensure!(rows > 0, "execution span must contain at least one row");
    let end = position.checked_add(rows).context("execution position overflows")?;
    ensure!(end <= context, "sequence of {end} tokens exceeds the context ({context})");
    Ok(end)
}

pub(crate) fn prefill_chunks<T>(
    prompt: &[T], max_rows: usize, min_rows: usize, alignment: usize,
) -> impl Iterator<Item = &[T]> {
    let layout = PrefillLayout::new(prompt.len(), max_rows, min_rows, alignment);
    prompt[..layout.split].chunks(max_rows).chain(prompt[layout.split..].chunks(layout.tail_rows))
}

pub(crate) struct PrefillLayout {
    len: usize,
    split: usize,
    wide_rows: usize,
    tail_rows: usize,
}

impl PrefillLayout {
    pub(crate) fn new(len: usize, wide_rows: usize, min_rows: usize, alignment: usize) -> Self {
        let (split, tail_rows) = prefill_split(len, wide_rows, min_rows, alignment);
        Self { len, split, wide_rows, tail_rows }
    }

    pub(crate) fn end(&self, start: usize) -> usize {
        if start < self.split {
            start.saturating_add(self.wide_rows).min(self.split)
        } else {
            start.saturating_add(self.tail_rows).min(self.len)
        }
    }

    pub(crate) fn cache_boundary(&self, remaining: usize) -> usize {
        let usable = self.len.saturating_sub(remaining).min(self.split);
        usable / self.wide_rows * self.wide_rows
    }
}

fn prefill_split(len: usize, max_rows: usize, min_rows: usize, alignment: usize) -> (usize, usize) {
    let tail = len % max_rows;
    if len > max_rows && tail > 0 && tail < min_rows {
        let pair = max_rows + tail;
        let split_size = pair.div_ceil(2).next_multiple_of(alignment);
        if split_size < max_rows && pair - split_size >= min_rows {
            return (len - pair, split_size);
        }
    }
    (len, max_rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_execution_positions_before_appending() -> Result<()> {
        assert_eq!(span_end(63, 1, 64)?, 64);
        assert!(span_end(63, 2, 64).is_err());
        assert!(span_end(0, 0, 64).is_err());
        assert!(span_end(usize::MAX, 2, usize::MAX).is_err());
        Ok(())
    }

    #[test]
    fn step_counts_output_rows_and_leaves_rejected_spans_unreserved() -> Result<()> {
        let limits = BatchShape { rows: 10, outputs: 4, sequences: 3 };
        let mut batch = BatchShape::default();
        let prefill = batch.append(2, 3, 2, 10, Readout::None, &limits)?;
        assert_eq!((prefill.offset, prefill.start(), prefill.kv_len, prefill.row), (0, 3, 5, 2));
        assert!(prefill.output_rows(Readout::None).is_empty());
        assert_eq!(batch.try_push(5, Readout::Verify, &limits), None);
        assert!(batch.append(1, 10, 1, 10, Readout::Last, &limits).is_err());
        assert_eq!(batch.try_push(1, Readout::Last, &limits), Some(2));
        let verify = batch.append(0, 4, 3, 10, Readout::Verify, &limits)?;
        assert_eq!(verify.output_rows(Readout::Verify), 3..6);
        assert_eq!(batch.try_push(1, Readout::None, &limits), None);
        assert_eq!((batch.rows, batch.outputs, batch.sequences), (6, 4, 3));
        Ok(())
    }

    #[test]
    fn batch_leaves_incompatible_requests_for_the_next_step() {
        let limits = BatchShape { rows: 6, outputs: 3, sequences: 4 };
        let batch = BatchShape::fitting_prefix([
            Some((1, Readout::Last)), Some((2, Readout::Verify)), None, Some((1, Readout::None)),
        ], &limits);
        assert_eq!((batch.rows, batch.outputs, batch.sequences), (3, 3, 2));
        assert_eq!(batch.prefill_budget(3, &limits), 1);

        let batch = BatchShape::fitting_prefix([
            Some((1, Readout::Last)), Some((4, Readout::Verify)), Some((1, Readout::None)),
        ], &limits);
        assert_eq!((batch.rows, batch.outputs, batch.sequences), (1, 1, 1));
    }

    #[test]
    fn prefill_chunk_tail_preserves_order_and_leaves_two_wide_batches() {
        let prompt: Vec<_> = (0..16_387).collect();
        let chunks: Vec<_> = prefill_chunks(&prompt, 2048, 256, 16).collect();
        assert_eq!(chunks.iter().map(|c| c.len()).collect::<Vec<_>>(),
            [2048, 2048, 2048, 2048, 2048, 2048, 2048, 1040, 1011]);
        assert!(chunks.into_iter().flatten().eq(&prompt));
        assert_eq!(prefill_chunks(&prompt[..42], 2048, 256, 16).next(), Some(&prompt[..42]));
        assert!(prefill_chunks(&prompt, 2048, 1, 1).eq(prompt.chunks(2048)));
        let layout = PrefillLayout::new(prompt.len(), 2048, 256, 16);
        assert_eq!(layout.cache_boundary(1), 14_336);
        let aligned = PrefillLayout::new(16_384, 2048, 256, 16);
        assert_eq!(aligned.cache_boundary(1), 14_336);
        assert_eq!(aligned.cache_boundary(4097), 10_240);
        assert_eq!(layout.end(4096), 6144);
        assert_eq!(layout.end(14_336), 15_376);
        assert_eq!(layout.end(15_376), prompt.len());
    }
}
