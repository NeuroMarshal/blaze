use crate::gpu::{DevBuf, Stream, check};
use anyhow::{Context, Result, bail, ensure};
use blaze_sys as sys;
use std::ffi::c_int;

#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum KvLayout {
    #[default]
    Paged,
    Ring,
}

impl KvLayout {
    pub(crate) fn visit_bytes(self, row: KvRow, slots: usize, positions: usize, host_rows: bool) -> Result<(usize, usize)> {
        let rows = row.pools(slots)?.paired_bytes()?;
        let table = match self {
            Self::Paged => positions.checked_mul(size_of::<i32>()).context("KV slot table size overflows")?,
            Self::Ring => 0,
        };
        let total = rows.checked_add(table).context("KV visit size overflows")?;
        Ok(if host_rows { (table, total) } else { (total, table) })
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Paged => "paged",
            Self::Ring => "ring",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum SequenceStorage {
    SharedPages,
    VisitRings,
}

impl SequenceStorage {
    pub(crate) fn validate(self, layout: KvLayout) -> Result<()> {
        match (self, layout) {
            (Self::SharedPages | Self::VisitRings, KvLayout::Paged | KvLayout::Ring) => Ok(()),
        }
    }
}

enum FreePages {
    Stack(Vec<u32>),
    Ring { bits: Vec<u64>, cursor: usize, count: usize, pages: usize },
}

impl FreePages {
    fn new(pages: usize, layout: KvLayout) -> Self {
        match layout {
            KvLayout::Paged => Self::Stack((0..pages as u32).rev().collect()),
            KvLayout::Ring => {
                let mut bits = vec![u64::MAX; pages.div_ceil(64)];
                if let Some(last) = bits.last_mut() && pages % 64 != 0 {
                    *last = (1 << (pages % 64)) - 1;
                }
                Self::Ring { bits, cursor: 0, count: pages, pages }
            }
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Stack(pages) => pages.len(),
            Self::Ring { count, .. } => *count,
        }
    }

    fn take(&mut self) -> u32 {
        match self {
            Self::Stack(pages) => pages.pop().expect("reserved KV page"),
            Self::Ring { bits, cursor, count, pages } => {
                assert!(*count > 0 && *pages > 0, "reserved KV ring slot");
                let start = *cursor % *pages;
                let mut word = start / 64;
                let mut available = bits[word] & (u64::MAX << (start % 64));
                while available == 0 {
                    word = (word + 1) % bits.len();
                    available = bits[word];
                }
                let bit = available.trailing_zeros() as usize;
                bits[word] &= !(1 << bit);
                let page = word * 64 + bit;
                *cursor = (page + 1) % *pages;
                *count -= 1;
                page as u32
            }
        }
    }

    fn release(&mut self, page: usize) {
        match self {
            Self::Stack(pages) => pages.push(page as u32),
            Self::Ring { bits, count, .. } => {
                bits[page / 64] |= 1 << (page % 64);
                *count += 1;
            }
        }
    }
}

pub(crate) struct PagePool {
    page: usize,
    free: FreePages,
    refs: Vec<u32>,
}

impl PagePool {
    pub(crate) fn new(slots: usize, page: usize) -> Result<Self> {
        Self::with_layout(slots, page, KvLayout::Paged)
    }

    pub(crate) fn with_layout(slots: usize, page: usize, layout: KvLayout) -> Result<Self> {
        ensure!(page > 0 && slots >= page && slots <= i32::MAX as usize, "invalid KV page capacity");
        let pages = slots / page;
        Ok(Self { page, free: FreePages::new(pages, layout), refs: vec![0; pages] })
    }

    pub(crate) fn free_pages(&self) -> usize {
        self.free.len()
    }

    pub(crate) fn free_slots(&self) -> usize {
        self.free_pages() * self.page
    }

    pub(crate) fn pages_for(&self, position: usize, rows: usize) -> usize {
        (position + rows).div_ceil(self.page) - position.div_ceil(self.page)
    }

    pub(crate) fn extend<'a>(&mut self, slots: &'a mut Vec<u32>, rows: usize) -> &'a [u32] {
        let start = slots.len();
        let end = start + rows;
        slots.reserve(rows);
        while slots.len() < end {
            let offset = slots.len() % self.page;
            let first = if offset == 0 {
                let page = self.free.take();
                self.refs[page as usize] = 1;
                page * self.page as u32
            } else {
                let last = slots[slots.len() - 1];
                debug_assert_eq!(self.refs[last as usize / self.page], 1);
                last + 1
            };
            let count = (self.page - offset).min(end - slots.len()) as u32;
            slots.extend(first..first + count);
        }
        &slots[start..]
    }

    pub(crate) fn share(&mut self, slots: &[u32]) -> Vec<u32> {
        let owned = slots.to_vec();
        debug_assert!(slots.len().is_multiple_of(self.page));
        for &slot in slots.iter().step_by(self.page) {
            self.refs[slot as usize / self.page] += 1;
        }
        owned
    }

    pub(crate) fn truncate(&mut self, slots: &mut Vec<u32>, keep: usize) {
        self.release_tail(slots, keep);
        slots.truncate(keep);
    }

    pub(crate) fn release(&mut self, slots: Vec<u32>) {
        self.release_tail(&slots, 0);
    }

    fn release_tail(&mut self, slots: &[u32], keep: usize) {
        let boundary = keep.div_ceil(self.page) * self.page;
        if let Some(tail) = slots.get(boundary..) {
            for &slot in tail.iter().step_by(self.page).rev() {
                let page = slot as usize / self.page;
                self.refs[page] -= 1;
                if self.refs[page] == 0 {
                    self.free.release(page);
                }
            }
        }
    }
}

pub(crate) struct TokenBudget {
    free: std::rc::Rc<std::cell::Cell<usize>>,
}

pub(crate) struct TokenLease {
    free: std::rc::Rc<std::cell::Cell<usize>>,
    tokens: usize,
}

impl TokenBudget {
    pub(crate) fn new(tokens: usize) -> Self {
        Self { free: std::rc::Rc::new(std::cell::Cell::new(tokens)) }
    }

    pub(crate) fn fits(&self, tokens: usize) -> bool {
        tokens <= self.free.get()
    }

    pub(crate) fn reserve(&self, tokens: usize) -> Result<TokenLease> {
        let free = self.free.get().checked_sub(tokens).context("--kv-tokens: KV reservation exceeds available slots")?;
        self.free.set(free);
        Ok(TokenLease { free: self.free.clone(), tokens })
    }
}

impl Drop for TokenLease {
    fn drop(&mut self) {
        self.free.set(self.free.get() + self.tokens);
    }
}

pub(crate) fn reclaim<T>(
    cache: &mut T, mut fits: impl FnMut(&T) -> Result<bool>, mut evict: impl FnMut(&mut T) -> bool,
) -> Result<bool> {
    while !fits(cache)? {
        if !evict(cache) {
            return Ok(false);
        }
    }
    Ok(true)
}

/// KV cache format of the softmax layers (vLLM's --kv-cache-dtype).
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum KvDtype {
    /// NVFP4 with the block scale searched per block (max/6, max/4 and E4M3 steps around: four over six)
    Nvfp4FourOverSix,
    /// NVFP4 with the block maximum mapped to 6
    Nvfp4,
    /// FP8 E4M3, per-layer scale 1
    Fp8,
    #[default]
    Bf16,
    /// TurboQuant-style 3 bits a value (blaze/tq3.h): the rotated rows' Lloyd-Max codes of N(0, 1) and a least-squares
    /// FP16 scale per row; 98 bytes a head vector against NVFP4's 144 (KV 32% smaller), coarser (MSE 0.035 of the
    /// variance against NVFP4's ~0.008); needs --kv-rotate (Hadamard unless another kind is given), the register
    /// attention kernel only (no FA2 / shared verify)
    Tq3,
}

impl std::str::FromStr for KvDtype {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        Ok(match s {
            "nvfp4_4over6" | "nvfp4-4over6" => Self::Nvfp4FourOverSix,
            "nvfp4" => Self::Nvfp4,
            "fp8" | "fp8_e4m3" => Self::Fp8,
            "bf16" | "auto" | "bfloat16" => Self::Bf16,
            "tq3" | "turboquant3" => Self::Tq3,
            _ => bail!("unknown KV cache dtype {s} (nvfp4_4over6, nvfp4, fp8, bf16, tq3)"),
        })
    }
}

impl KvDtype {
    pub fn name(self) -> &'static str {
        match self {
            Self::Nvfp4FourOverSix => "nvfp4_4over6",
            Self::Nvfp4 => "nvfp4",
            Self::Fp8 => "fp8",
            Self::Bf16 => "bf16",
            Self::Tq3 => "tq3",
        }
    }

    pub(crate) fn format(self) -> c_int {
        match self {
            Self::Nvfp4FourOverSix | Self::Nvfp4 => sys::BLZ_KV_NVFP4,
            Self::Fp8 => sys::BLZ_KV_FP8,
            Self::Bf16 => sys::BLZ_KV_BF16,
            Self::Tq3 => sys::BLZ_KV_TQ3,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct KvRow {
    pub codes: usize,
    pub scales: usize,
}

impl KvRow {
    pub(crate) fn new(dtype: KvDtype, heads: usize, dim: usize) -> Result<Self> {
        let values = heads.checked_mul(dim).context("KV row size overflows")?;
        let (codes, scales) = match dtype {
            KvDtype::Nvfp4FourOverSix | KvDtype::Nvfp4 => {
                ensure!(dim.is_multiple_of(16), "NVFP4 KV needs a head dimension divisible by 16");
                (values / 2, values / 16)
            }
            KvDtype::Fp8 => (values, 0),
            KvDtype::Bf16 => (values.checked_mul(2).context("BF16 KV row size overflows")?, 0),
            KvDtype::Tq3 => {
                ensure!(dim == 256, "TQ3 KV needs a head dimension of 256");
                (values / 8 * 3, heads * 2)
            }
        };
        Ok(Self { codes, scales })
    }

    pub(crate) fn pools(self, slots: usize) -> Result<Self> {
        Ok(Self {
            codes: self.codes.checked_mul(slots).context("KV code pool size overflows")?,
            scales: self.scales.checked_mul(slots).context("KV scale pool size overflows")?,
        })
    }

    pub(crate) fn paired_bytes(self) -> Result<usize> {
        self.codes.checked_add(self.scales).and_then(|n| n.checked_mul(2)).context("K/V storage size overflows")
    }

    pub(crate) fn offsets(self, capacity: usize, slot: usize) -> [usize; 4] {
        let code_pool = capacity * self.codes;
        let scale_pool = capacity * self.scales;
        let codes = slot * self.codes;
        let scales = slot * self.scales;
        [codes, code_pool + codes, 2 * code_pool + scales, 2 * code_pool + scale_pool + scales]
    }
}

pub(crate) struct WindowReservation {
    pub slots: usize,
    pub visible: usize,
}

impl WindowReservation {
    pub(crate) fn new(context: usize, window: Option<usize>, pending: usize) -> Self {
        let visible = context.min(window.unwrap_or(context));
        Self { slots: context.min(visible.saturating_add(pending)), visible }
    }
}

pub(crate) struct SharedVisitPool {
    storage: std::sync::Arc<DevBuf>,
    pool: std::sync::Arc<std::sync::Mutex<PagePool>>,
    capacity: usize,
    page: usize,
    heads: usize,
    dim: usize,
    dtype: KvDtype,
    row: KvRow,
}

struct SharedLease {
    pool: std::sync::Arc<std::sync::Mutex<PagePool>>,
    owned: Vec<u32>,
}

impl Drop for SharedLease {
    fn drop(&mut self) {
        let owned = std::mem::take(&mut self.owned);
        if !owned.is_empty()
            && let Ok(mut guard) = self.pool.lock()
        {
            guard.release(owned);
        }
    }
}

impl SharedVisitPool {
    pub(crate) fn new(slots: usize, page: usize, heads: usize, dim: usize, dtype: KvDtype, host: bool) -> Result<Self> {
        ensure!(page > 0, "KV page size must be positive");
        let capacity = slots / page * page;
        ensure!(capacity >= page, "shared KV pool must hold at least one page");
        let row = KvRow::new(dtype, heads, dim)?;
        let bytes = row.pools(capacity)?.paired_bytes()?;
        let storage = if host { DevBuf::host_mapped(bytes)? } else { DevBuf::new(bytes)? };
        Ok(Self {
            storage: std::sync::Arc::new(storage),
            pool: std::sync::Arc::new(std::sync::Mutex::new(PagePool::new(capacity, page)?)),
            capacity,
            page,
            heads,
            dim,
            dtype,
            row,
        })
    }

    pub(crate) fn free_pages(&self) -> usize {
        self.pool.lock().unwrap().free_pages()
    }

    pub(crate) fn total_pages(&self) -> usize {
        self.capacity / self.page
    }

    pub(crate) fn allocate(&self, context: usize, shared: Option<(&SequenceKv, usize)>, stream: &Stream) -> Result<Option<SequenceKv>> {
        ensure!(context > 0, "KV sequence context must be positive");
        let total_slots = context.div_ceil(self.page) * self.page;
        if total_slots > self.capacity {
            return Ok(None);
        }
        let (prefix_ref, full, tail) = match shared {
            Some((prefix, pos)) if pos > 0 && pos <= context && std::sync::Arc::ptr_eq(&prefix.storage, &self.storage) => {
                let full = (pos / self.page) * self.page;
                (Some((prefix, pos)), full, pos - full)
            }
            _ => (None, 0, 0),
        };
        let need_pages = (total_slots - full) / self.page;
        let owned = {
            let mut pool = self.pool.lock().unwrap();
            if pool.free_pages() < need_pages {
                return Ok(None);
            }
            let mut owned = if full > 0 {
                let (prefix, _) = prefix_ref.unwrap();
                let slots = prefix.slots.as_ref().context("missing indexed slot table for CoW KV prefix")?;
                anyhow::ensure!(slots.host.len() >= full, "CoW KV prefix slot table shorter than shared boundary");
                let u32_slots: Vec<u32> = slots.host[..full].iter().map(|&s| s as u32).collect();
                pool.share(&u32_slots)
            } else {
                Vec::with_capacity(total_slots)
            };
            pool.extend(&mut owned, need_pages * self.page);
            owned
        };
        let positions: Vec<i32> = owned[..context].iter().map(|&s| s as i32).collect();
        let _lease = Some(SharedLease { pool: self.pool.clone(), owned });
        let mut seq = SequenceKv {
            storage: self.storage.clone(),
            _lease,
            reserved: context,
            slots: None,
            capacity: self.capacity,
            window: context,
            heads: self.heads,
            dim: self.dim,
            dtype: self.dtype,
            row: self.row,
        }.bind_slots(positions)?;
        if tail > 0 {
            let (prefix, pos) = prefix_ref.unwrap();
            seq.copy_range(prefix, full, pos, stream)?;
        }
        Ok(Some(seq))
    }
}

pub(crate) struct VisitPages {
    storage: std::sync::Arc<DevBuf>,
    pool: PagePool,
    capacity: usize,
    heads: usize,
    dim: usize,
    dtype: KvDtype,
    row: KvRow,
}

impl VisitPages {
    pub(crate) fn new(capacity: usize, heads: usize, dim: usize, dtype: KvDtype, host: bool) -> Result<Self> {
        let row = KvRow::new(dtype, heads, dim)?;
        let bytes = row.pools(capacity)?.paired_bytes()?;
        let storage = if host { DevBuf::host_mapped(bytes)? } else { DevBuf::new(bytes)? };
        Ok(Self { storage: std::sync::Arc::new(storage), pool: PagePool::new(capacity, 1)?,
            capacity, heads, dim, dtype, row })
    }

    pub(crate) fn reserve(&mut self, reservation: WindowReservation, context: usize) -> Result<SequenceKv> {
        ensure!(reservation.slots > 0 && reservation.slots <= self.pool.free_slots(), "KV visit exceeds page reservation");
        let mut allocated = Vec::with_capacity(reservation.slots);
        self.pool.extend(&mut allocated, reservation.slots);
        let positions = (0..context).map(|p| allocated[p % reservation.slots] as i32).collect();
        SequenceKv { storage: self.storage.clone(), _lease: None, reserved: reservation.slots, slots: None,
            capacity: self.capacity, window: reservation.visible, heads: self.heads, dim: self.dim,
            dtype: self.dtype, row: self.row }.bind_slots(positions)
    }
}

struct IndexedSlots {
    host: Vec<i32>,
    device: DevBuf,
}

#[derive(Clone, Copy)]
struct SlotView<'a> {
    table: Option<&'a [i32]>,
    capacity: usize,
}

impl SlotView<'_> {
    fn physical(self, position: usize) -> usize {
        self.table.map_or_else(|| position % self.capacity, |slots| slots[position] as usize)
    }

    fn run(self, position: usize, maximum: usize) -> (usize, usize) {
        let first = self.physical(position);
        let limit = maximum.min(self.capacity - first);
        let length = self.table.map_or(limit, |slots| {
            slots[position..position + limit].iter().enumerate()
                .position(|(i, &slot)| slot as usize != first + i).unwrap_or(limit)
        });
        (first, length)
    }

    fn covers(self, end: usize) -> bool {
        self.table.is_none_or(|slots| end <= slots.len())
    }
}

pub(crate) struct SequenceKv {
    slots: Option<IndexedSlots>,
    storage: std::sync::Arc<DevBuf>,
    _lease: Option<SharedLease>,
    reserved: usize,
    capacity: usize,
    window: usize,
    heads: usize,
    dim: usize,
    dtype: KvDtype,
    row: KvRow,
}

pub(crate) enum KvPosition {
    Host(usize),
    Device(*const i32),
}

/// A row pool and the address mapping for one sequence. Indexed slots use absolute token positions.
#[derive(Clone, Copy)]
pub(crate) struct KvRead {
    pub(crate) planes: [*mut u8; 4],
    pub(crate) capacity: usize,
    pub(crate) window: usize,
    pub(crate) slots: *const i32,
    pub(crate) is_host: bool,
}

pub(crate) fn pool_view(
    [k_data, v_data, k_scale, v_scale]: [*mut u8; 4], scale: *const f32, heads: usize, dim: usize, format: c_int,
) -> sys::blz_nvfp4_pool {
    sys::blz_nvfp4_pool {
        k_data, v_data, k_scale, v_scale, k_g: scale, v_g: scale,
        heads: heads as c_int, dim: dim as c_int, format,
    }
}

impl SequenceKv {
    pub(crate) fn new(capacity: usize, window: usize, heads: usize, dim: usize, host: bool, dtype: KvDtype) -> Result<Self> {
        ensure!(window > 0 && window <= capacity, "invalid KV window {window} for capacity {capacity}");
        let row = KvRow::new(dtype, heads, dim)?;
        let bytes = row.pools(capacity)?.paired_bytes()?;
        let alloc = if host { DevBuf::host_mapped } else { DevBuf::new };
        Ok(Self {
            slots: None,
            storage: std::sync::Arc::new(alloc(bytes)?),
            _lease: None,
            reserved: capacity,
            capacity,
            window,
            heads,
            dim,
            dtype,
            row,
        })
    }

    pub(crate) fn bind_slots(mut self, positions: Vec<i32>) -> Result<Self> {
        ensure!(!positions.is_empty() && positions.iter().all(|&slot| slot >= 0 && (slot as usize) < self.capacity),
            "indexed KV table contains a slot outside the row pool");
        let device = DevBuf::from_slice(&positions)?;
        self.slots = Some(IndexedSlots { host: positions, device });
        Ok(self)
    }

    fn slot_view(&self) -> SlotView<'_> {
        SlotView { table: self.slots.as_ref().map(|s| s.host.as_slice()), capacity: self.capacity }
    }

    pub(crate) fn slot(&self, position: usize) -> usize {
        self.slot_view().physical(position)
    }

    pub(crate) fn capacity(&self) -> usize {
        self.reserved
    }

    pub(crate) fn check_span(&self, start: usize, rows: usize) -> Result<()> {
        let oldest = (start + 1).saturating_sub(self.window);
        ensure!(start + rows - oldest <= self.reserved, "KV span would overwrite live entries");
        ensure!(self.slot_view().covers(start + rows), "KV write exceeds its slot table");
        Ok(())
    }

    pub(crate) fn window(&self) -> usize {
        self.window
    }

    pub(crate) fn is_host(&self) -> bool {
        self.storage.is_host()
    }

    pub(crate) fn shares_storage(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.storage, &other.storage)
    }

    pub(crate) fn read_view(&self) -> KvRead {
        KvRead {
            planes: self.pointers(0), capacity: self.capacity, window: self.window,
            slots: self.slots.as_ref().map_or(std::ptr::null(), |table| table.device.ptr()), is_host: self.is_host(),
        }
    }

    /// The output and optional device position must live on the stream until the kernel completes.
    pub(crate) unsafe fn enqueue_slots(&self, slots: *mut i32, position: KvPosition, rows: usize, stream: &Stream) -> Result<()> {
        if let (Some(table), KvPosition::Host(start)) = (&self.slots, &position) {
            ensure!(start.checked_add(rows).is_some_and(|end| end <= table.host.len()), "KV write exceeds its slot table");
            return check(unsafe { sys::cudaMemcpyAsync(slots.cast(), table.device.at::<i32>(*start).cast(),
                rows * size_of::<i32>(), sys::MEMCPY_D2D, stream.0) }, "indexed KV write slots");
        }
        let (start, device) = match position {
            KvPosition::Host(start) => (c_int::try_from(start)?, std::ptr::null()),
            KvPosition::Device(position) => (0, position),
        };
        let capacity = c_int::try_from(self.capacity)?;
        let rows = c_int::try_from(rows)?;
        check(unsafe { sys::blz_kv_sequence_slots(slots, start, capacity, rows, device, self.read_view().slots, stream.0) }, "KV write slots")
    }

    pub(crate) fn pointers(&self, slot: usize) -> [*mut u8; 4] {
        let [k, v, ks, vs] = self.row.offsets(self.capacity, slot);
        let scales = self.row.scales != 0;
        [
            self.storage.at(k),
            self.storage.at(v),
            if scales { self.storage.at(ks) } else { std::ptr::null_mut() },
            if scales { self.storage.at(vs) } else { std::ptr::null_mut() },
        ]
    }

    pub(crate) fn copy_prefix(&mut self, source: &Self, position: usize, stream: &Stream) -> Result<()> {
        let rows = position.min(self.window).min(source.window);
        self.copy_range(source, position - rows, position, stream)
    }

    pub(crate) fn copy_range(&mut self, source: &Self, start: usize, end: usize, stream: &Stream) -> Result<()> {
        ensure!(self.dtype == source.dtype && self.heads == source.heads && self.dim == source.dim, "KV cache layouts differ");
        if start >= end {
            return Ok(());
        }
        let mut first = start;
        let destination_capacity = self.capacity;
        let row = self.row;
        let src_map = source.slot_view();
        let dst_map = SlotView { table: self.slots.as_ref().map(|s| s.host.as_slice()), capacity: destination_capacity };
        ensure!(src_map.covers(end) && dst_map.covers(end), "prefix exceeds indexed KV reservation");
        let widths = [row.codes, row.codes, row.scales, row.scales];
        let ranges = std::iter::from_fn(|| {
            if first == end {
                return None;
            }
            let (src, count) = src_map.run(first, end - first);
            let (dst, count) = dst_map.run(first, count);
            first += count;
            let destination = row.offsets(destination_capacity, dst);
            Some(row.offsets(source.capacity, src).into_iter().zip(destination).zip(widths)
                .map(move |((src, dst), width)| (src, dst, count * width)))
        }).flatten();
        unsafe { self.storage.copy_regions(&source.storage, ranges, stream) }
    }

    pub(crate) fn store(
        &self,
        position: usize,
        key: *const u16,
        value: *const u16,
        zero: &DevBuf,
        scale: &DevBuf,
        stream: &Stream,
    ) -> Result<()> {
        ensure!(position.checked_add(1).is_some_and(|end| self.slot_view().covers(end)),
            "KV write at position {position} exceeds its slot table");
        self.store_rows(self.slot(position), key, value, zero.ptr(), 1, scale, stream)
    }

    pub(crate) fn store_rows(&self, base: usize, key: *const u16, value: *const u16, slots: *const i32,
                  count: usize, scale: &DevBuf, stream: &Stream) -> Result<()> {
        self.store_strided(base, key, value, self.heads * self.dim, slots, count, scale, stream)
    }

    pub(crate) fn store_strided(&self, base: usize, key: *const u16, value: *const u16, stride: usize,
        slots: *const i32, count: usize, scale: &DevBuf, stream: &Stream) -> Result<()> {
        unsafe {
            store(
                self.dtype, [key, value], stride,
                sys::blz_index_ptr { ptr: slots.cast(), kind: sys::BLZ_I32 },
                count, self.heads, self.dim, self.pointers(base), scale.ptr(), stream,
            )
        }
    }
}

#[inline]
pub(crate) unsafe fn store(
    dtype: KvDtype,
    src: [*const u16; 2],
    stride: usize,
    slots: sys::blz_index_ptr,
    rows: usize,
    heads: usize,
    dim: usize,
    pool: [*mut u8; 4],
    scale: *const f32,
    stream: &Stream,
) -> Result<()> {
    let [k, v] = src.map(|p| p.cast());
    let [kc, vc, ks, vs] = pool;
    let stride = stride as i64;
    let (rows, heads, dim) = (rows as i64, heads as c_int, dim as c_int);
    let status = unsafe {
        match dtype {
            KvDtype::Nvfp4FourOverSix | KvDtype::Nvfp4 => sys::blz_nvfp4_kv_store(
                k, v, stride, stride, sys::BLZ_BF16, slots.ptr, slots.kind, rows, heads, dim,
                kc, vc, ks, vs, scale, scale, c_int::from(dtype == KvDtype::Nvfp4FourOverSix), stream.0,
            ),
            KvDtype::Tq3 => sys::blz_tq3_kv_store(
                k, v, stride, stride, slots.ptr, slots.kind, rows, heads, dim, kc, vc, ks, vs, stream.0,
            ),
            KvDtype::Fp8 | KvDtype::Bf16 => sys::blz_kv_store_dense(
                k, v, stride, stride, slots.ptr, slots.kind, rows, heads, dim, dtype.format(),
                kc, vc, scale, scale, stream.0,
            ),
        }
    };
    check(status, "kv_store")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paged_and_ring_prefixes_survive_rollback_and_reuse_released_pages() -> Result<()> {
        for layout in [KvLayout::Paged, KvLayout::Ring] {
            let mut pool = PagePool::with_layout(12, 4, layout)?;
            let mut sequence = Vec::new();
            for _ in 0..4 {
                pool.extend(&mut sequence, 1);
            }
            let prefix = pool.share(&sequence);
            assert_eq!(pool.pages_for(sequence.len(), 5), 2);
            for _ in 0..5 {
                pool.extend(&mut sequence, 1);
            }
            assert_eq!(pool.free_pages(), 0);
            pool.truncate(&mut sequence, 5);
            assert_eq!(pool.free_pages(), 1);
            let next = pool.extend(&mut sequence, 1)[0];
            assert_eq!(next, sequence[4] + 1);
            pool.release(sequence);
            assert_eq!(pool.free_pages(), 2);
            let mut other = Vec::new();
            pool.extend(&mut other, 4);
            assert_eq!(pool.free_pages(), 1);
            pool.release(other);
            pool.release(prefix);
            assert_eq!(pool.free_pages(), 3);
        }
        Ok(())
    }

    #[test]
    fn shared_visit_pool_shares_full_pages_and_copies_only_tail() -> Result<()> {
        let mut pool = PagePool::new(64, 16)?;
        assert_eq!(pool.free_pages(), 4);
        // Simulate sequence of 35 tokens (2 full 16-token pages + 3 tail tokens -> 3 pages reserved).
        let mut seq_pages = Vec::new();
        pool.extend(&mut seq_pages, 48);
        assert_eq!(pool.free_pages(), 1);
        // Snapshot at pos=35 shares first 32 tokens (2 pages) and allocates 1 private tail page for tokens 32..35.
        let mut snap_pages = pool.share(&seq_pages[..32]);
        pool.extend(&mut snap_pages, 16);
        assert_eq!(pool.free_pages(), 0);
        // Releasing sequence frees only its private 3rd page (16..32 remain pinned by snapshot).
        pool.release(seq_pages);
        assert_eq!(pool.free_pages(), 1);
        // Releasing snapshot frees all remaining 3 pages cleanly.
        pool.release(snap_pages);
        assert_eq!(pool.free_pages(), 4);
        Ok(())
    }

    #[test]
    fn ring_page_pool_wraps_across_partial_word_boundaries() -> Result<()> {
        let mut pool = PagePool::with_layout(65 * 4, 4, KvLayout::Ring)?;
        let mut seq = Vec::new();
        pool.extend(&mut seq, 64 * 4);
        assert_eq!(pool.free_pages(), 1);
        let prefix = pool.share(&seq[..4]);
        pool.release(seq);
        assert_eq!(pool.free_pages(), 64);
        let mut next = Vec::new();
        // Cursor sits at page 64 (the single bit in word 1), then wraps cleanly back to word 0.
        let last_word = pool.extend(&mut next, 4)[0];
        assert_eq!(last_word, 64 * 4);
        // Page 0 is still referenced by `prefix`, so wrap lands on page 1.
        let wrapped = pool.extend(&mut next, 4)[0];
        assert_eq!(wrapped, 4);
        pool.release(next);
        pool.release(prefix);
        assert_eq!(pool.free_pages(), 65);
        Ok(())
    }

    #[test]
    fn cross_layout_prefix_copy_handles_paged_and_ring_visits() -> Result<()> {
        let table = [10, 11, 12, 4, 5, 6, 10, 11, 12, 4];
        let paged = SlotView { table: Some(&table), capacity: 16 };
        let ring = SlotView { table: None, capacity: 6 };
        assert!(paged.covers(10) && !paged.covers(11));
        assert_eq!(paged.run(0, 6), (10, 3));
        assert_eq!(paged.run(3, 6), (4, 3));
        assert_eq!(ring.run(4, 5), (4, 2));
        assert_eq!(ring.run(6, 5), (0, 5));
        for storage in [SequenceStorage::SharedPages, SequenceStorage::VisitRings] {
            for layout in [KvLayout::Paged, KvLayout::Ring] {
                storage.validate(layout)?;
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn ring_slot_indices_wrap_for_host_and_replayed_device_positions() -> Result<()> {
        let stream = Stream::new()?;
        let kv = SequenceKv::new(7, 5, 1, 128, false, KvDtype::Bf16)?;
        let indices = DevBuf::new(4 * size_of::<i32>())?;
        let position = DevBuf::from_slice(&[0i32])?;
        let graphs = crate::graph::GraphCache::new(1);
        for first in [5, 7, 20, i32::MAX - 1] {
            let expected = std::array::from_fn::<_, 4, _>(|i| ((i64::from(first) + i as i64) % 7) as i32);
            unsafe { kv.enqueue_slots(indices.ptr(), KvPosition::Host(first as usize), 4, &stream) }?;
            stream.sync()?;
            assert_eq!(indices.download::<i32>(4)?, expected);

            position.upload(&[first])?;
            graphs.launch_required((), &stream, || unsafe {
                kv.enqueue_slots(indices.ptr(), KvPosition::Device(position.ptr()), 4, &stream)
            })?;
            stream.sync()?;
            assert_eq!(indices.download::<i32>(4)?, expected);
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn prefix_copy_preserves_wrapped_kv_and_scale_planes() -> Result<()> {
        let stream = Stream::new()?;
        for dtype in [KvDtype::Bf16, KvDtype::Nvfp4FourOverSix] {
            let dim = 256;
            let row = KvRow::new(dtype, 1, dim)?;
            let widths = [row.codes, row.codes, row.scales, row.scales];
            let mut data = Vec::new();
            for (plane, width) in widths.into_iter().enumerate() {
                for slot in 0..5 {
                    data.resize(data.len() + width, (plane * 16 + slot + 1) as u8);
                }
            }
            let seed = DevBuf::from_slice(&data)?;
            for (from_host, to_host) in [(false, false), (false, true), (true, false), (true, true)] {
                let source = SequenceKv::new(5, 4, 1, dim, from_host, dtype)?;
                let mut restored = SequenceKv::new(7, 4, 1, dim, to_host, dtype)?;
                let result = DevBuf::new(restored.storage.bytes())?;
                unsafe { source.storage.copy_regions(&seed, [(0, 0, seed.bytes())], &stream) }?;
                if !to_host {
                    restored.storage.zero(&stream)?;
                }
                restored.copy_prefix(&source, 17, &stream)?;
                unsafe { result.copy_regions(&restored.storage, [(0, 0, restored.storage.bytes())], &stream) }?;
                stream.sync()?;
                let values = result.download::<u8>(result.bytes())?;
                for slot in 0..restored.capacity {
                    let offsets = row.offsets(restored.capacity, slot);
                    for (plane, (offset, width)) in offsets.into_iter().zip(widths).enumerate() {
                        let expected = (13..17).find(|pos| pos % 7 == slot)
                            .map_or(0, |pos| (plane * 16 + pos % 5 + 1) as u8);
                        assert!(values[offset..][..width].iter().all(|&x| x == expected));
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn visit_pages_preserves_wrapped_prefix_and_replayed_slots() -> Result<()> {
        let stream = Stream::new()?;
        let dim = 256;
        let dtype = KvDtype::Nvfp4FourOverSix;
        let row = KvRow::new(dtype, 1, dim)?;
        let widths = [row.codes, row.codes, row.scales, row.scales];
        let mut src_pool = VisitPages::new(10, 1, dim, dtype, false)?;
        let mut dst_pool = VisitPages::new(14, 1, dim, dtype, false)?;
        let source = src_pool.reserve(WindowReservation::new(20, Some(4), 1), 20)?;
        let mut restored = dst_pool.reserve(WindowReservation::new(20, Some(4), 3), 20)?;
        let mut seed_bytes = vec![0u8; src_pool.storage.bytes()];
        for pos in 13..17 {
            let slot = source.slot(pos);
            let offsets = row.offsets(source.capacity, slot);
            for (plane, (offset, width)) in offsets.into_iter().zip(widths).enumerate() {
                seed_bytes[offset..][..width].fill((plane * 16 + pos % 5 + 1) as u8);
            }
        }
        let seed = DevBuf::from_slice(&seed_bytes)?;
        unsafe { source.storage.copy_regions(&seed, [(0, 0, seed.bytes())], &stream) }?;
        restored.storage.zero(&stream)?;
        restored.copy_prefix(&source, 17, &stream)?;
        let indices = DevBuf::new(2 * size_of::<i32>())?;
        let position = DevBuf::from_slice(&[15i32])?;
        let graphs = crate::graph::GraphCache::new(1);
        graphs.launch_required((), &stream, || unsafe {
            restored.enqueue_slots(indices.ptr(), KvPosition::Device(position.ptr()), 2, &stream)
        })?;
        stream.sync()?;
        assert_eq!(indices.download::<i32>(2)?, [restored.slot(15) as i32, restored.slot(16) as i32]);
        let values = restored.storage.download::<u8>(restored.storage.bytes())?;
        for pos in 13..17 {
            let slot = restored.slot(pos);
            let offsets = row.offsets(restored.capacity, slot);
            for (plane, (offset, width)) in offsets.into_iter().zip(widths).enumerate() {
                let expected = (plane * 16 + pos % 5 + 1) as u8;
                assert!(values[offset..][..width].iter().all(|&x| x == expected));
            }
        }
        Ok(())
    }

    #[test]
    fn kv_planes_match_kernel_layouts() -> Result<()> {
        for (dtype, dim, codes, scales) in [
            (KvDtype::Bf16, 128, 256, 0),
            (KvDtype::Fp8, 128, 128, 0),
            (KvDtype::Nvfp4, 128, 64, 8),
            (KvDtype::Nvfp4FourOverSix, 128, 64, 8),
            (KvDtype::Tq3, 256, 96, 2),
        ] {
            let row = KvRow::new(dtype, 3, dim)?;
            let pool = row.pools(7)?;
            assert_eq!((pool.codes, pool.scales), (21 * codes, 21 * scales));
            assert_eq!(pool.paired_bytes()?, 42 * (codes + scales));
        }
        assert!(KvRow::new(KvDtype::Nvfp4, 4, 15).is_err());
        assert!(KvRow::new(KvDtype::Tq3, 4, 128).is_err());
        assert!(KvRow::new(KvDtype::Bf16, usize::MAX, 2).is_err());
        assert!(KvRow::new(KvDtype::Bf16, 1, 128)?.pools(usize::MAX).is_err());
        Ok(())
    }
}
