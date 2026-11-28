use crate::execution::Span;
use crate::gpu::{Stream, check};
use anyhow::Result;
use blaze_sys as sys;

pub(crate) const PREFILL_KERNEL_ROWS: usize = 64;

#[derive(Clone, Copy)]
pub(crate) struct PagedAttention<'a> {
    pub stream: &'a Stream,
    pub query: *const u16,
    pub output: *mut u16,
    pub heads: usize,
    pub dim: usize,
    pub partial_output: *mut f32,
    pub partial_stats: *mut f32,
}

#[derive(Clone, Copy)]
pub(crate) struct Pages {
    pub pool: sys::blz_nvfp4_pool,
    pub table: *const i32,
    pub stride: usize,
}

pub(crate) struct QueryGroup {
    pub rows: sys::blz_index_ptr,
    pub lengths: sys::blz_index_ptr,
    pub sequences: usize,
    pub query_len: usize,
    pub splits: usize,
}

pub(crate) struct PagedStep {
    pub pages: Pages,
    pub request_ids: *const i32,
    pub lengths: *const i32,
    pub tree_mask: Option<*const u64>,
    pub flash_prefill: bool,
    pub fp16_accumulate: bool,
    pub verify_mode: i32,
}

impl PagedAttention<'_> {
    pub(crate) fn at(self, offset: usize) -> Self {
        let offset = offset * self.heads * self.dim;
        Self {
            query: self.query.wrapping_add(offset),
            output: self.output.wrapping_add(offset),
            ..self
        }
    }

    /// `pages`, `group` and `tree_mask` must refer to buffers valid on this stream.
    pub(crate) unsafe fn split(self, pages: Pages, group: QueryGroup, tree_mask: Option<*const u64>) -> Result<()> {
        let stride = (self.heads * self.dim) as i64;
        let dim = self.dim as i64;
        let scale = 1.0 / (self.dim as f32).sqrt();
        let heads = self.heads as i32;
        let sequences = group.sequences as i32;
        let query_len = group.query_len as i32;
        let splits = group.splits as i32;
        if let Some(mask) = tree_mask {
            return check(unsafe {
                sys::blz_nvfp4_mha_tree(self.query.cast(), stride, dim, heads, pages.pool, pages.table,
                    pages.stride as i64, group.rows, group.lengths, sequences, query_len, splits, scale, mask,
                    self.partial_output, self.partial_stats, sys::BLZ_BF16, self.output.cast(), stride, dim, self.stream.0)
            }, "paged tree attention");
        }
        check(unsafe {
            sys::blz_nvfp4_mha_decode(self.query.cast(), stride, dim, heads, pages.pool, pages.table,
                pages.stride as i64, group.rows, group.lengths, sequences, query_len, splits, scale,
                self.partial_output, self.partial_stats, sys::BLZ_BF16, self.output.cast(), stride, dim, self.stream.0)
        }, "paged split attention")
    }

    /// `pages` must contain the live KV and page indices for the span.
    pub(crate) unsafe fn prefill(self, pages: Pages, span: Span, fp16_accumulate: bool) -> Result<()> {
        let stride = (self.heads * self.dim) as i64;
        let dim = self.dim as i64;
        check(unsafe {
            sys::blz_nvfp4_mha_prefill(self.query.cast(), stride, dim, self.heads as i32, pages.pool,
                pages.table, pages.stride as i64, span.row as i64, span.kv_len as i32, span.len as i32,
                1.0 / (self.dim as f32).sqrt(), i32::from(fp16_accumulate), sys::BLZ_BF16,
                self.output.cast(), stride, dim, self.stream.0)
        }, "paged FlashAttention")
    }

    /// All step buffers must be valid on this stream for the entire set of spans.
    pub(crate) unsafe fn run(
        self, step: PagedStep, spans: &[Span],
        mut splits: impl FnMut(usize, usize, bool) -> Result<usize>,
        mut mode: impl FnMut(usize) -> Option<i32>,
    ) -> Result<()> {
        for (first, count, query_len, offset) in query_groups(spans) {
            let rows = self.at(offset);
            if step.flash_prefill && step.tree_mask.is_none() && query_len >= PREFILL_KERNEL_ROWS {
                unsafe { rows.prefill(step.pages, spans[first], step.fp16_accumulate) }?;
                continue;
            }
            let mask = step.tree_mask.filter(|_| query_len > 1).map(|mask| mask.wrapping_add(offset));
            let group = QueryGroup {
                rows: sys::blz_index_ptr { ptr: step.request_ids.wrapping_add(first).cast(), kind: sys::BLZ_I32 },
                lengths: sys::blz_index_ptr { ptr: step.lengths.wrapping_add(first).cast(), kind: sys::BLZ_I32 },
                sequences: count, query_len, splits: splits(count, query_len, mask.is_some())?,
            };
            let tuned = if mask.is_some() { None } else { mode(query_len) };
            if let Some(mode) = tuned {
                unsafe { sys::blz_mha_set_verify(mode) };
            }
            let launched = unsafe { rows.split(step.pages, group, mask) };
            if tuned.is_some() {
                unsafe { sys::blz_mha_set_verify(step.verify_mode) };
            }
            launched?;
        }
        Ok(())
    }
}

fn query_groups(spans: &[Span]) -> impl Iterator<Item = (usize, usize, usize, usize)> {
    let decode = spans.iter().take_while(|span| span.len == 1).count();
    (decode > 0).then_some((0, decode, 1, 0)).into_iter()
        .chain(spans.iter().enumerate().skip(decode).map(|(index, span)| (index, 1, span.len, span.offset)))
}
