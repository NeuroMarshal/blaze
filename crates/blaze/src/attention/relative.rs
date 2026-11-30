use super::{AttentionOperation, PrefillKernel};
use crate::gpu::{Stream, check};
use crate::kv::KvRead;
use anyhow::Result;
use blaze_sys as sys;

pub(crate) const MAX_TILES: usize = 256;

pub(crate) struct RelativeAttention<'a> {
    pub stream: &'a Stream,
    pub kv: KvRead,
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

pub(crate) enum RelativeStep {
    Decode { position: usize },
    DecodeWindow { position: *const i32, tile_limit: usize },
    VerifyWindow { position: *const i32, count: usize, tile_limit: usize },
    Prefill { start: usize, count: usize, kernel: PrefillKernel },
}

impl AttentionOperation<(RelativeRows, RelativeStep)> for RelativeAttention<'_> {
    unsafe fn enqueue(self, (rows, step): (RelativeRows, RelativeStep)) -> Result<()> {
        unsafe {
            match step {
                RelativeStep::Decode { position } => self.decode(rows, position),
                RelativeStep::DecodeWindow { position, tile_limit } => self.decode_window(rows, position, tile_limit),
                RelativeStep::VerifyWindow { position, count, tile_limit } => self.verify_window(rows, position, count, tile_limit),
                RelativeStep::Prefill { start, count, kernel } => self.prefill(rows, start, count, kernel),
            }
        }
    }
}

impl RelativeAttention<'_> {
    /// The projected rows, logits bias, and workspace must be valid on the attention stream.
    pub(crate) unsafe fn decode(&self, rows: RelativeRows, position: usize) -> Result<()> {
        let tiles = self.kv.window.min(position + 1).div_ceil(64).clamp(1, MAX_TILES);
        let [keys, values, ks, vs] = self.kv.planes;
        check(unsafe {
            sys::blz_inkling_attention(rows.query, keys, values, ks, vs, rows.bias, rows.sink, rows.gate,
                rows.output, self.partial, self.heads as i32, self.kv_heads as i32, self.kv.capacity as i32,
                self.kv.window as i32, position as i32, self.extent as i32, tiles as i32, self.scale, self.kv.slots, self.stream.0)
        }, "relative decode attention")
    }

    /// Position is a device scalar. The tile limit must cover the live window on every replay.
    pub(crate) unsafe fn decode_window(&self, rows: RelativeRows, position: *const i32, tile_limit: usize) -> Result<()> {
        let [keys, values, ks, vs] = self.kv.planes;
        check(unsafe {
            sys::blz_relative_decode_window(rows.query, keys, values, ks, vs, rows.bias, rows.sink, rows.gate,
                rows.output, self.partial, self.heads as i32, self.kv_heads as i32, self.kv.capacity as i32,
                self.kv.window as i32, position, self.extent as i32, tile_limit as i32, self.scale, self.kv.slots, self.stream.0)
        }, "relative window decode")
    }

    /// Position is a device scalar. The tile limit must cover the live window of every row on replay.
    pub(crate) unsafe fn verify_window(&self, rows: RelativeRows, position: *const i32, count: usize, tile_limit: usize) -> Result<()> {
        let [keys, values, ks, vs] = self.kv.planes;
        check(unsafe {
            sys::blz_relative_verify_window(rows.query, keys, values, ks, vs, rows.bias, rows.sink, rows.gate,
                rows.output, self.partial, self.heads as i32, self.kv_heads as i32, self.kv.capacity as i32,
                self.kv.window as i32, position, self.extent as i32, count as i32, tile_limit as i32, self.scale, self.kv.slots, self.stream.0)
        }, "relative window verify")
    }

    /// The projected rows, logits bias, and workspace must be valid on the attention stream.
    pub(crate) unsafe fn prefill(&self, rows: RelativeRows, start: usize, count: usize, kernel: PrefillKernel) -> Result<()> {
        let [keys, values, ks, vs] = self.kv.planes;
        check(unsafe {
            sys::blz_inkling_prefill_attention(rows.query, keys, values, ks, vs, rows.bias, rows.sink, rows.gate,
                rows.output, self.partial, self.heads as i32, self.kv_heads as i32, self.kv.capacity as i32,
                self.kv.window as i32, start as i32, self.extent as i32, count as i32, self.scale,
                i32::from(kernel.for_step(!self.kv.is_host) == PrefillKernel::Flash), self.kv.slots, self.stream.0)
        }, "relative prefill attention")
    }
}
