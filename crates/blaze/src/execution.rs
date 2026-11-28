use anyhow::{Context, Result, ensure};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Readout {
    None,
    Last,
    Verify,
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
    let (split, last_size) = prefill_split(prompt.len(), max_rows, min_rows, alignment);
    prompt[..split].chunks(max_rows).chain(prompt[split..].chunks(last_size))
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

pub(crate) fn full_prefill_rows(len: usize, max_rows: usize, min_rows: usize, alignment: usize) -> usize {
    prefill_split(len, max_rows, min_rows, alignment).0 / max_rows * max_rows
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
    fn prefill_chunk_tail_preserves_order_and_leaves_two_wide_batches() {
        let prompt: Vec<_> = (0..16_387).collect();
        let chunks: Vec<_> = prefill_chunks(&prompt, 2048, 256, 16).collect();
        assert_eq!(chunks.iter().map(|c| c.len()).collect::<Vec<_>>(),
            [2048, 2048, 2048, 2048, 2048, 2048, 2048, 1040, 1011]);
        assert!(chunks.into_iter().flatten().eq(&prompt));
        assert_eq!(prefill_chunks(&prompt[..42], 2048, 256, 16).next(), Some(&prompt[..42]));
        assert!(prefill_chunks(&prompt, 2048, 1, 1).eq(prompt.chunks(2048)));
        assert_eq!(full_prefill_rows(16_387, 2048, 256, 16), 14_336);
        assert_eq!(full_prefill_rows(16_384, 2048, 256, 16), 16_384);
    }
}
