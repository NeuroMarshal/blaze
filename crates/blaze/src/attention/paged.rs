use super::{AttentionOperation, PrefillAttention, PrefillKernel};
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
    pub prefill: PrefillKernel,
    pub fp16_accumulate: bool,
    pub verify_mode: i32,
}

pub(crate) struct PagedBatch<'a, Splits, Mode> {
    pub step: PagedStep,
    pub spans: &'a [Span],
    pub splits: Splits,
    pub mode: Mode,
}

impl<'a, Splits, Mode> AttentionOperation<PagedBatch<'a, Splits, Mode>> for PagedAttention<'_>
where
    Splits: FnMut(usize, usize, bool) -> Result<usize>,
    Mode: FnMut(usize) -> Option<i32>,
{
    unsafe fn enqueue(self, batch: PagedBatch<'a, Splits, Mode>) -> Result<()> {
        unsafe { self.run(batch.step, batch.spans, batch.splits, batch.mode) }
    }
}

impl PagedAttention<'_> {
    pub(crate) fn bind_prefill(mode: PrefillAttention, dtype: crate::kv::KvDtype, dim: usize, heads: usize, kv_heads: usize) -> PrefillKernel {
        mode.bind(mode == PrefillAttention::Auto
            && dtype.format() == sys::BLZ_KV_NVFP4
            && dim == 256
            && unsafe { sys::blz_nvfp4_mha_prefill_group_ok(heads as i32, kv_heads as i32) } != 0)
    }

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
    unsafe fn run(
        self, step: PagedStep, spans: &[Span],
        mut splits: impl FnMut(usize, usize, bool) -> Result<usize>,
        mut mode: impl FnMut(usize) -> Option<i32>,
    ) -> Result<()> {
        for (first, count, query_len, offset) in query_groups(spans) {
            let rows = self.at(offset);
            let kernel = step.prefill.for_step(step.tree_mask.is_none() && query_len >= PREFILL_KERNEL_ROWS);
            if kernel == PrefillKernel::Flash {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::DevBuf;
    use crate::kv::{KvDtype, KvPosition, SequenceKv, pool_view};

    #[test]
    #[ignore = "requires CUDA"]
    fn standard_attention_reads_a_wrapped_ring_through_its_slot_table() -> Result<()> {
        let (rows, capacity, dim, heads) = (75, 83, 256, 2);
        let stream = Stream::new()?;
        let dtype = KvDtype::Nvfp4FourOverSix;
        let scale = DevBuf::from_slice(&[1.0f32])?;
        let data = |count: usize, salt: usize| -> Result<DevBuf> {
            let values: Vec<u16> = (0..count).map(|i| {
                half::bf16::from_f32((((i * salt + i / 17) % 127) as f32 - 63.0) / 128.0).to_bits()
            }).collect();
            DevBuf::from_slice(&values)
        };
        let keys = data(rows * dim, 17)?;
        let values = data(rows * dim, 29)?;
        let query = data(rows * heads * dim, 37)?;
        let output = DevBuf::new(rows * heads * dim * size_of::<u16>())?;
        let parts = unsafe { sys::blz_nvfp4_mha_parts(heads as i32, 1, 1, 1) } as usize;
        let partial_output = DevBuf::new(parts * heads * dim * size_of::<f32>())?;
        let partial_stats = DevBuf::new(parts * heads * 2 * size_of::<f32>())?;
        let table = DevBuf::new(rows * size_of::<i32>())?;
        let req = DevBuf::from_slice(&[0i32])?;
        let lengths = DevBuf::from_slice(&[rows as i32])?;
        let span = Span::append(0, 0, 0, rows, rows)?;
        let attention = PagedAttention {
            stream: &stream, query: query.ptr(), output: output.ptr(), heads, dim,
            partial_output: partial_output.ptr(), partial_stats: partial_stats.ptr(),
        };
        let run = |first| -> Result<(Vec<u16>, Vec<u16>)> {
            let kv = SequenceKv::new(capacity, rows, 1, dim, false, dtype)?;
            unsafe { kv.enqueue_slots(table.ptr(), KvPosition::Host(first), rows, &stream) }?;
            kv.store_rows(0, keys.ptr(), values.ptr(), table.ptr(), rows, &scale, &stream)?;
            let pages = Pages {
                pool: pool_view(kv.read_view().planes, scale.ptr(), 1, dim, dtype.format()),
                table: table.ptr(), stride: rows,
            };
            unsafe { attention.prefill(pages, span, false) }?;
            stream.sync()?;
            let prefill = output.download::<u16>(rows * heads * dim)?;
            let index = |b: &DevBuf| sys::blz_index_ptr { ptr: b.ptr::<i32>().cast(), kind: sys::BLZ_I32 };
            let group = QueryGroup { rows: index(&req), lengths: index(&lengths), sequences: 1, query_len: 1, splits: 1 };
            unsafe { attention.at(rows - 1).split(pages, group, None) }?;
            stream.sync()?;
            let decode = output.download::<u16>(rows * heads * dim)?.split_off((rows - 1) * heads * dim);
            Ok((prefill, decode))
        };
        assert_eq!(run(0)?, run(41)?);
        Ok(())
    }
}
