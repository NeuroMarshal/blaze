//! CUDA capture, replay and cache lifetimes. Executors supply compatible graph keys.

use crate::gpu::{Stream, check};
use anyhow::{Result, ensure};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::hash::Hash;
use blaze_sys as sys;
use std::ptr::null_mut;

pub(crate) struct Capture(sys::cudaGraph_t);

impl Capture {
    pub fn record(stream: &Stream, enqueue: impl FnOnce() -> Result<()>) -> Result<Self> {
        check(
            unsafe { sys::cudaStreamBeginCapture(stream.0, sys::CAPTURE_MODE_THREAD_LOCAL) },
            "cudaStreamBeginCapture",
        )?;
        let recorded = enqueue();
        let mut capture = Self(null_mut());
        let ended = unsafe { sys::cudaStreamEndCapture(stream.0, &mut capture.0) };
        if let Err(err) = recorded {
            if ended != sys::CUDA_SUCCESS {
                unsafe { sys::cudaGetLastError() };
            }
            return Err(err);
        }
        check(ended, "cudaStreamEndCapture")?;
        ensure!(!capture.0.is_null(), "CUDA capture produced no graph");
        Ok(capture)
    }

    pub fn instantiate(&self) -> Result<CudaGraph> {
        let mut graph = CudaGraph(null_mut());
        check(
            unsafe { sys::cudaGraphInstantiate(&mut graph.0, self.0, 0) },
            "cudaGraphInstantiate",
        )?;
        Ok(graph)
    }
}

impl Drop for Capture {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { sys::cudaGraphDestroy(self.0) };
        }
    }
}

pub(crate) struct CudaGraph(sys::cudaGraphExec_t);

impl CudaGraph {
    pub fn launch(&self, stream: &Stream) -> Result<()> {
        check(
            unsafe { sys::cudaGraphLaunch(self.0, stream.0) },
            "cudaGraphLaunch",
        )
    }
}

impl Drop for CudaGraph {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { sys::cudaGraphExecDestroy(self.0) };
        }
    }
}

pub(crate) struct GraphCache<K> {
    graphs: RefCell<HashMap<K, Option<CudaGraph>>>,
    limit: usize,
}

impl<K: Eq + Hash> GraphCache<K> {
    pub(crate) fn new(limit: usize) -> Self {
        Self { graphs: RefCell::new(HashMap::new()), limit }
    }

    pub(crate) fn launch(&self, key: K, stream: &Stream, enqueue: impl Fn() -> Result<()>) -> Result<()> {
        self.launch_inner(key, stream, &enqueue, &enqueue, false)
    }

    pub(crate) fn launch_required(&self, key: K, stream: &Stream, enqueue: impl Fn() -> Result<()>) -> Result<()> {
        self.launch_inner(key, stream, &enqueue, &enqueue, true)
    }

    pub(crate) fn launch_or(
        &self, key: K, stream: &Stream, capture: impl FnOnce() -> Result<()>, eager: impl FnOnce() -> Result<()>,
    ) -> Result<()> {
        self.launch_inner(key, stream, capture, eager, false)
    }

    fn launch_inner(
        &self, key: K, stream: &Stream, capture: impl FnOnce() -> Result<()>, eager: impl FnOnce() -> Result<()>, required: bool,
    ) -> Result<()> {
        if self.limit == 0 {
            return eager();
        }
        let mut graphs = self.graphs.borrow_mut();
        if let Some(graph) = graphs.get(&key) {
            return graph.as_ref().map_or_else(eager, |graph| graph.launch(stream));
        }
        if graphs.len() >= self.limit {
            return eager();
        }
        let captured = Capture::record(stream, capture).and_then(|c| c.instantiate());
        let graph = if required { Some(captured?) } else { captured.ok() };
        let result = graph.as_ref().map_or_else(eager, |graph| graph.launch(stream));
        if !required || result.is_ok() {
            graphs.insert(key, graph);
        }
        result
    }

    #[cfg(test)]
    pub(crate) fn has_graphs(&self) -> bool {
        self.graphs.borrow().values().any(Option::is_some)
    }
}

const MIN_VRAM_FLOOR: usize = 64 << 20;
const MAX_VRAM_FLOOR: usize = 256 << 20;

fn vram_floor(initial_free: usize) -> usize {
    (initial_free / 4).clamp((initial_free / 2).min(MIN_VRAM_FLOOR), MAX_VRAM_FLOOR)
}

/// One eager run per key, then capture and replay under a VRAM budget with LRU eviction and
/// OOM-safe eager fallback. New shapes run eagerly once `limit` is reached.
pub(crate) struct WarmGraphCache<K> {
    inner: RefCell<StageGraphs<K>>,
}

impl<K: Eq + Hash + Clone> WarmGraphCache<K> {
    pub(crate) fn new(limit: usize) -> Self {
        Self { inner: RefCell::new(StageGraphs::with_limit(limit, 4)) }
    }

    pub(crate) fn launch(&self, key: K, stream: &Stream, enqueue: impl Fn() -> Result<()>) -> Result<()> {
        self.inner.borrow_mut().launch(key, stream, enqueue)
    }
}

pub(crate) struct StageGraphs<K> {
    graphs: HashMap<K, CudaGraph>,
    warmed: HashSet<K>,
    no_graph: HashSet<K>,
    bytes: HashMap<K, (usize, u64)>,
    budget: Option<usize>,
    floor: Option<usize>,
    budget_div: usize,
    limit: Option<usize>,
    tick: u64,
    logged_oom: bool,
}

impl<K> Default for StageGraphs<K> {
    fn default() -> Self {
        Self {
            graphs: HashMap::new(),
            warmed: HashSet::new(),
            no_graph: HashSet::new(),
            bytes: HashMap::new(),
            budget: None,
            floor: None,
            budget_div: 2,
            limit: None,
            tick: 0,
            logged_oom: false,
        }
    }
}

impl<K: Eq + Hash + Clone> StageGraphs<K> {
    pub(crate) fn with_limit(limit: usize, budget_div: usize) -> Self {
        Self { budget_div: budget_div.max(1), limit: Some(limit), ..Self::default() }
    }

    pub(crate) fn contains(&self, key: &K) -> bool { self.graphs.contains_key(key) }
    pub(crate) fn warmed(&self, key: &K) -> bool { self.warmed.contains(key) }
    pub(crate) fn keys(&self) -> impl Iterator<Item = &K> { self.graphs.keys() }

    fn evict_lru(&mut self, keep: Option<&K>) -> Option<usize> {
        let old = self.bytes.iter()
            .filter(|(k, _)| keep.is_none_or(|kept| *k != kept))
            .min_by_key(|(_, b)| b.1)
            .map(|(k, _)| k.clone())?;
        let bytes = self.bytes.remove(&old).map_or(0, |b| b.0);
        self.graphs.remove(&old);
        self.warmed.remove(&old);
        Some(bytes)
    }

    fn evict_for_headroom(&mut self, floor: usize, keep: Option<&K>) -> Result<()> {
        let mut stale_evictions = 0usize;
        loop {
            let free = crate::gpu::mem_info()?.0;
            if free >= floor {
                break;
            }
            if self.evict_lru(keep).is_none() {
                break;
            }
            let mut free_after = crate::gpu::mem_info()?.0;
            if free_after <= free {
                let _ = crate::gpu::trim_graph_mem();
                free_after = crate::gpu::mem_info()?.0;
            }
            if free_after <= free {
                stale_evictions += 1;
                // CUDA may hold destroyed graph execs in its driver pool before returning slabs to
                // cudaMemGetInfo; stop after releasing a couple of cold entries so the hot working
                // set is not wiped out while pooled slabs are already reusable.
                if stale_evictions >= 2 {
                    break;
                }
            } else {
                stale_evictions = 0;
            }
        }
        Ok(())
    }

    pub(crate) fn launch(&mut self, key: K, stream: &Stream, enqueue: impl Fn() -> Result<()>) -> Result<()> {
        if self.limit == Some(0) {
            return enqueue();
        }
        self.tick += 1;
        if let Some(g) = self.graphs.get(&key) {
            if let Some(b) = self.bytes.get_mut(&key) {
                b.1 = self.tick;
            }
            return g.launch(stream);
        }
        if self.no_graph.contains(&key) || self.warmed.insert(key.clone()) {
            return enqueue();
        }
        // The step's own metadata copy is already enqueued; capture after it completes (and earlier replays: graphs
        // may go below).
        stream.sync()?;
        if let Some(limit) = self.limit {
            while self.graphs.len() >= limit {
                if self.evict_lru(None).is_none() {
                    return enqueue();
                }
            }
        }
        let mut free0 = crate::gpu::mem_info()?.0;
        let floor = *self.floor.get_or_insert_with(|| vram_floor(free0));
        // Allow graphs to occupy VRAM down to `floor`, avoiding artificial 1-graph caps when free0 is modest.
        let budget = *self.budget.get_or_insert_with(|| free0.saturating_sub(floor).max(free0 / self.budget_div.max(1)));
        // Only evict before capture when critically low (< floor / 2); otherwise let CUDA reuse its internal graph
        // pool first and fall back to eviction only on genuine OOM or post-capture growth.
        if free0 < floor / 2 {
            self.evict_for_headroom(floor, None)?;
            free0 = crate::gpu::mem_info()?.0;
        }
        let Ok(capture) = Capture::record(stream, &enqueue) else {
            return enqueue();
        };
        let instantiated = capture.instantiate().or_else(|_| {
            let _ = self.evict_lru(None);
            let _ = self.evict_for_headroom(floor, None);
            let _ = crate::gpu::trim_graph_mem();
            capture.instantiate()
        });
        let Ok(graph) = instantiated else {
            if !self.logged_oom {
                self.logged_oom = true;
                eprintln!(
                    "blaze: a CUDA graph did not instantiate ({:.0} MiB free): its step shape runs eagerly",
                    free0 as f64 / 1048576.0
                );
            }
            self.no_graph.insert(key);
            return enqueue();
        };
        let free1 = crate::gpu::mem_info()?.0;
        let used = free0.saturating_sub(free1);
        graph.launch(stream)?;
        self.graphs.insert(key.clone(), graph);
        self.bytes.insert(key.clone(), (used, self.tick));
        // Only evict when this instantiation actually grew CUDA's device allocation (`used > 0`); when CUDA reused
        // slabs inside its internal graph pool (`used == 0`), evicting hot graphs frees zero VRAM and only thrashes.
        if used > 0 {
            let mut total: usize = self.bytes.values().map(|b| b.0).sum();
            while total > budget {
                let Some(evicted) = self.evict_lru(Some(&key)) else { break };
                total -= evicted;
            }
            if free1 < floor {
                self.evict_for_headroom(floor, Some(&key))?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::{DevBuf, set_device};
    use std::cell::Cell;

    #[test]
    fn vram_floor_bounds_stay_monotonic_and_safe() {
        assert_eq!(vram_floor(32 << 20), 16 << 20);
        assert_eq!(vram_floor(128 << 20), 64 << 20);
        assert_eq!(vram_floor(256 << 20), 64 << 20);
        assert_eq!(vram_floor(512 << 20), 128 << 20);
        assert_eq!(vram_floor(820 << 20), 205 << 20);
        assert_eq!(vram_floor(4096 << 20), 256 << 20);
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn warmed_caches_replay_against_current_device_data() -> Result<()> {
        set_device(0)?;
        let stream = Stream::new()?;
        let input = DevBuf::from_slice(&[0u32])?;
        let output = DevBuf::from_slice(&[0u32])?;
        let enqueues = Cell::new(0);
        let enqueue = || {
            enqueues.set(enqueues.get() + 1);
            check(unsafe { sys::cudaMemcpyAsync(output.ptr(), input.ptr(), size_of::<u32>(), sys::MEMCPY_D2D, stream.0) },
                "test graph device copy")
        };

        let draft = WarmGraphCache::new(1);
        let mut stage = StageGraphs::default();
        for index in 0..3 {
            let value = index + 1u32;
            input.upload(&[value])?;
            draft.launch(0, &stream, enqueue)?;
            stream.sync()?;
            assert_eq!(output.download::<u32>(1)?, [value]);
            input.upload(&[value + 3])?;
            stage.launch(0, &stream, enqueue)?;
            stream.sync()?;
            assert_eq!(output.download::<u32>(1)?, [value + 3]);
        }
        assert_eq!(enqueues.get(), 4);
        draft.launch(1, &stream, enqueue)?;
        draft.launch(1, &stream, enqueue)?;
        stream.sync()?;
        assert_eq!(enqueues.get(), 6);
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn check_clears_recoverable_cuda_last_error_for_later_kernels() -> Result<()> {
        set_device(0)?;
        // Force a recoverable cudaErrorMemoryAllocation via an impossibly large cudaMalloc.
        let mut ptr = null_mut();
        let err = unsafe { sys::cudaMalloc(&mut ptr, usize::MAX / 2) };
        assert_ne!(err, sys::CUDA_SUCCESS);
        assert!(check(err, "oversized malloc").is_err());
        // The error must already be consumed so a following kernel's cudaGetLastError() stays clean.
        assert_eq!(unsafe { sys::cudaGetLastError() }, sys::CUDA_SUCCESS);
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn warm_graph_cache_falls_back_cleanly_on_instantiate_oom() -> Result<()> {
        set_device(0)?;
        let stream = Stream::new()?;
        let input = DevBuf::from_slice(&[42u32])?;
        let output = DevBuf::from_slice(&[0u32])?;
        let draft = WarmGraphCache::new(8);
        let enqueue = || {
            check(
                unsafe { sys::cudaMemcpyAsync(output.ptr(), input.ptr(), size_of::<u32>(), sys::MEMCPY_D2D, stream.0) },
                "test graph device copy",
            )
        };
        // First run warms key 0 eagerly.
        draft.launch(0, &stream, enqueue)?;
        stream.sync()?;
        assert_eq!(output.download::<u32>(1)?, [42]);

        // Exhaust almost all remaining VRAM so cudaGraphInstantiate fails with OOM if attempted.
        let mut ballast = Vec::new();
        let mut chunk = 256usize << 20;
        while chunk >= (1 << 20) {
            match DevBuf::new(chunk) {
                Ok(buf) => ballast.push(buf),
                Err(_) => chunk /= 2,
            }
        }
        // Regardless of whether CUDA can still fit a tiny 1-node graph in driver slabs or hits OOM,
        // WarmGraphCache must succeed without error and leave cudaGetLastError() clean.
        input.upload(&[99u32])?;
        draft.launch(0, &stream, enqueue)?;
        stream.sync()?;
        assert_eq!(unsafe { sys::cudaGetLastError() }, sys::CUDA_SUCCESS);
        assert_eq!(output.download::<u32>(1)?, [99]);
        drop(ballast);
        Ok(())
    }
}
