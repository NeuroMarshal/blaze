use crate::gpu::{Stream, check};
use crate::kv::RingKv;
use anyhow::Result;
use blaze_sys as sys;

pub(crate) const MAX_TILES: usize = 256;

pub(crate) struct RelativeAttention<'a> {
    pub stream: &'a Stream,
    pub kv: &'a RingKv,
    pub heads: usize,
    pub kv_heads: usize,
    pub extent: usize,
    pub scale: f32,
    pub partial: *mut f32,
}

pub(crate) struct RelativeRows {
    pub query: *const u16,
    pub gate: *const u16,
    pub sink: *const u16,
    pub bias: *const u16,
    pub output: *mut u16,
}

impl RelativeAttention<'_> {
    /// The projected rows, logits bias, and workspace must be valid on the attention stream.
    pub(crate) unsafe fn decode(&self, rows: RelativeRows, position: usize) -> Result<()> {
        let tiles = self.kv.window().min(position + 1).div_ceil(64).clamp(1, MAX_TILES);
        let [keys, values, ks, vs] = self.kv.pointers(0);
        check(unsafe {
            sys::blz_inkling_attention(rows.query, keys, values, ks, vs, rows.bias, rows.sink, rows.gate,
                rows.output, self.partial, self.heads as i32, self.kv_heads as i32, self.kv.capacity() as i32,
                self.kv.window() as i32, position as i32, self.extent as i32, tiles as i32, self.scale, self.stream.0)
        }, "relative decode attention")
    }

    /// The projected rows, logits bias, and workspace must be valid on the attention stream.
    pub(crate) unsafe fn prefill(&self, rows: RelativeRows, start: usize, count: usize, tensor: bool) -> Result<()> {
        let [keys, values, ks, vs] = self.kv.pointers(0);
        check(unsafe {
            sys::blz_inkling_prefill_attention(rows.query, keys, values, ks, vs, rows.bias, rows.sink, rows.gate,
                rows.output, self.partial, self.heads as i32, self.kv_heads as i32, self.kv.capacity() as i32,
                self.kv.window() as i32, start as i32, self.extent as i32, count as i32, self.scale,
                i32::from(tensor && !self.kv.is_host()), self.stream.0)
        }, "relative prefill attention")
    }
}
