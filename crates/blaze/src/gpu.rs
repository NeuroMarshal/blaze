//! Owned CUDA buffers, pinned host allocations and streams for the blaze-sys C ABI.

use anyhow::{Result, bail, ensure};
use blaze_sys as sys;
use std::ffi::{CStr, CString, c_int, c_void};
use std::ptr::null_mut;
use std::rc::Rc;

pub fn check(err: sys::cudaError_t, what: &str) -> Result<()> {
    if err == sys::CUDA_SUCCESS {
        return Ok(());
    }
    // Consume any non-sticky error recorded in CUDA's per-thread last-error slot (e.g.
    // cudaErrorMemoryAllocation from cudaGraphInstantiate) so a later kernel launch's
    // cudaGetLastError() does not spuriously fail with this already-reported error.
    // Sticky context errors remain sticky across cudaGetLastError().
    unsafe { sys::cudaGetLastError() };
    // SAFETY: cudaGetErrorString returns a static string.
    let msg = unsafe { CStr::from_ptr(sys::cudaGetErrorString(err)) }.to_string_lossy();
    bail!("{what}: {msg} ({err})")
}

fn map_host_allocation(host: *mut c_void) -> Result<*mut c_void> {
    let mut dev = null_mut();
    let status = unsafe { sys::cudaHostGetDevicePointer(&mut dev, host, 0) };
    if let Err(err) = check(status, "cudaHostGetDevicePointer") {
        unsafe { sys::cudaFreeHost(host) };
        return Err(err);
    }
    Ok(dev)
}

pub fn set_device(device: i32) -> Result<()> {
    check(unsafe { sys::cudaSetDevice(device) }, "cudaSetDevice")
}

pub(crate) fn rank_devices(first: i32, ranks: usize, remote: &[(usize, std::string::String)]) -> Result<Vec<i32>> {
    use anyhow::{Context, ensure};
    let overrides = match std::env::var("BLAZE_RANK_GPUS") {
        Ok(list) if !list.trim().is_empty() => list.split(',').enumerate()
            .map(|(rank, value)| value.trim().parse::<i32>().with_context(|| format!("invalid GPU for rank {rank} in BLAZE_RANK_GPUS")))
            .collect::<Result<Vec<_>>>()?,
        _ => Vec::new(),
    };
    let devices = (0..ranks)
        .map(|rank| overrides.get(rank).copied().or_else(|| i32::try_from(rank).ok().and_then(|rank| first.checked_add(rank)))
            .context("GPU id overflows"))
        .collect::<Result<Vec<_>>>()?;
    let mut count = 0;
    check(unsafe { sys::cudaGetDeviceCount(&mut count) }, "CUDA device inventory")?;
    for (rank, &device) in devices.iter().enumerate() {
        if !remote.iter().any(|(r, _)| *r == rank) {
            ensure!((0..count).contains(&device), "CUDA device {device} for rank {rank} is unavailable ({count} visible devices)");
        }
    }
    Ok(devices)
}

pub(crate) fn validate_vram(requirements: impl IntoIterator<Item = (i32, usize)>) -> Result<()> {
    use anyhow::{Context, ensure};
    let mut devices = std::collections::BTreeMap::<i32, usize>::new();
    for (device, bytes) in requirements {
        if bytes != 0 {
            let total = devices.entry(device).or_default();
            *total = total.checked_add(bytes).with_context(|| format!("GPU {device} memory budget overflows"))?;
        }
    }
    if devices.is_empty() {
        return Ok(());
    }
    let status = unsafe { sys::cuInit(0) };
    ensure!(status == 0, "initializing CUDA memory inventory failed ({status})");
    for (ordinal, required) in devices {
        let (mut device, mut capacity) = (0, 0);
        let status = unsafe { sys::cuDeviceGet(&mut device, ordinal) };
        ensure!(status == 0, "querying CUDA GPU {ordinal} failed ({status})");
        let status = unsafe { sys::cuDeviceTotalMem(&mut capacity, device) };
        ensure!(status == 0, "querying memory capacity of CUDA GPU {ordinal} failed ({status})");
        ensure!(required <= capacity,
            "GPU {ordinal} needs at least {} for KV, with {} total VRAM; lower the context or KV pool, use a smaller KV format or change rank placement",
            crate::logging::bytes(required as f64), crate::logging::bytes(capacity as f64));
    }
    Ok(())
}

/// The current device.
pub fn device() -> Result<i32> {
    let mut d = 0;
    check(unsafe { sys::cudaGetDevice(&mut d) }, "cudaGetDevice")?;
    Ok(d)
}

/// (free, total) bytes of the current device.
pub fn mem_info() -> Result<(usize, usize)> {
    let (mut free, mut total) = (0usize, 0usize);
    check(unsafe { sys::cudaMemGetInfo(&mut free, &mut total) }, "cudaMemGetInfo")?;
    Ok((free, total))
}

/// Release unused memory slabs cached by the CUDA graph runtime on the current device.
pub fn trim_graph_mem() -> Result<()> {
    let dev = device()?;
    check(unsafe { sys::cudaDeviceGraphMemTrim(dev) }, "cudaDeviceGraphMemTrim")
}

struct HostReduction(*mut sys::blz_host_ar);

impl Drop for HostReduction {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { sys::blz_host_ar_close(self.0) };
        }
    }
}

#[derive(Clone, Default)]
pub(crate) struct Collective(Option<Rc<HostReduction>>);

impl Collective {
    pub(crate) fn open(rank: usize, world: usize, group: usize, bytes: usize, mut wait: impl FnMut() -> Result<()>) -> Result<Self> {
        if world == 1 {
            return Ok(Self::default());
        }
        let name = CString::new(format!("/blaze_ar_{}_{group}", std::process::id()))?;
        let mut handle = HostReduction(null_mut());
        let mut status = sys::CUDA_SUCCESS;
        if rank == 0 {
            status = unsafe { sys::blz_host_ar_open(name.as_ptr(), 0, world as i32, bytes as i64, 1, &mut handle.0) };
        }
        let joined = (|| {
            wait()?;
            if rank != 0 {
                status = unsafe { sys::blz_host_ar_open(name.as_ptr(), rank as i32, world as i32, bytes as i64, 0, &mut handle.0) };
            }
            wait()
        })();
        if rank == 0 {
            unsafe { sys::blz_host_ar_unlink(name.as_ptr()) };
        }
        joined?;
        check(status, "host all-reduce buffer")?;
        Ok(Self(Some(Rc::new(handle))))
    }

    pub(crate) fn sum_bf16(&self, data: *mut u16, elems: usize, stream: &Stream) -> Result<()> {
        self.sum(data.cast(), elems * size_of::<u16>(), sys::BLZ_AR_BF16, stream)
    }

    pub(crate) fn sum_f32(&self, data: *mut f32, bytes: usize, stream: &Stream) -> Result<()> {
        self.sum(data.cast(), bytes, sys::BLZ_AR_FP32, stream)
    }

    fn sum(&self, data: *mut c_void, bytes: usize, dtype: c_int, stream: &Stream) -> Result<()> {
        if let Some(handle) = &self.0 {
            check(unsafe { sys::blz_host_ar_all_reduce(handle.0, data, bytes as i64, dtype, stream.0) }, "all-reduce")?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sum_rmsnorm(&self, x: *mut u16, residual: *mut u16, weight: *const u16, eps: f32,
        rows: usize, width: usize, add_one: bool, out: *mut u16, stream: &Stream) -> Result<()> {
        let add_one = i32::from(add_one);
        if let Some(handle) = &self.0 && rows <= 64 {
            return check(unsafe { sys::blz_host_ar_rmsnorm(handle.0, x, residual, weight, eps,
                rows as i32, width as i32, add_one, out, stream.0) }, "all-reduce + rmsnorm");
        }
        self.sum_bf16(x, rows * width, stream)?;
        check(unsafe { sys::blz_rmsnorm(x, residual, weight, eps, rows as i32, width as i32,
            add_one, out, stream.0) }, "rmsnorm")
    }

    pub(crate) fn set_dma_min(&self, bytes: i64) {
        if let Some(handle) = &self.0 {
            unsafe { sys::blz_host_ar_set_dma_min(handle.0, bytes) };
        }
    }
}

pub(crate) fn host_available_bytes() -> Option<usize> {
    let stats = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kib: usize = stats.lines().find(|line| line.starts_with("MemAvailable:"))?
        .split_whitespace().nth(1)?.parse().ok()?;
    kib.checked_mul(1024)
}

/// L2 cache size of GPU 0 in bytes.
pub fn l2_bytes() -> Option<usize> {
    let mut v = 0;
    let e = unsafe { sys::cudaDeviceGetAttribute(&mut v, sys::ATTR_L2_CACHE_SIZE, 0) };
    (e == 0 && v > 0).then_some(v as usize)
}

/// (major, minor) compute capability of the current device.
pub fn compute_capability() -> (i32, i32) {
    let (mut major, mut minor, mut dev) = (0, 0, 0);
    unsafe {
        let _ = sys::cudaGetDevice(&mut dev);
        sys::cudaDeviceGetAttribute(&mut major, sys::ATTR_COMPUTE_CAPABILITY_MAJOR, dev);
        sys::cudaDeviceGetAttribute(&mut minor, sys::ATTR_COMPUTE_CAPABILITY_MINOR, dev);
    }
    (major, minor)
}

/// Streaming multiprocessors of the current device.
pub fn multiprocessors() -> usize {
    let (mut sms, mut dev) = (0, 0);
    unsafe {
        let _ = sys::cudaGetDevice(&mut dev);
        sys::cudaDeviceGetAttribute(&mut sms, sys::ATTR_MULTIPROCESSOR_COUNT, dev);
    }
    sms.max(1) as usize
}

/// GeForce-class tensor cores: FP16 accumulation runs at twice the rate of FP32 accumulation (SM 8.6, 8.9, 12.x;
/// the data-centre parts 8.0, 9.0, 10.x run both at one rate).
pub fn fast_f16_accumulate() -> bool {
    matches!(compute_capability(), (8, 6) | (8, 9) | (12, _))
}

/// Start or stop the CUDA profiler's capture range (all GPUs of the process).
pub fn profiler(start: bool) -> Result<()> {
    unsafe extern "C" {
        fn cudaProfilerStart() -> c_int;
        fn cudaProfilerStop() -> c_int;
    }
    check(unsafe { if start { cudaProfilerStart() } else { cudaProfilerStop() } }, "cudaProfiler")
}

pub fn synchronize() -> Result<()> {
    check(unsafe { sys::cudaDeviceSynchronize() }, "cudaDeviceSynchronize")
}

pub struct Stream(pub sys::cudaStream_t);

impl Stream {
    pub fn new() -> Result<Self> {
        let mut s = null_mut();
        check(unsafe { sys::cudaStreamCreateWithFlags(&mut s, sys::STREAM_NON_BLOCKING) }, "cudaStreamCreate")?;
        Ok(Self(s))
    }

    pub fn sync(&self) -> Result<()> {
        check(unsafe { sys::cudaStreamSynchronize(self.0) }, "cudaStreamSynchronize")
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        unsafe { sys::cudaStreamDestroy(self.0) };
    }
}

/// An event for stream ordering (no timing).
pub struct Event(pub sys::cudaEvent_t);

impl Event {
    pub fn new() -> Result<Self> {
        let mut e = null_mut();
        check(unsafe { sys::cudaEventCreateWithFlags(&mut e, sys::EVENT_DISABLE_TIMING) }, "cudaEventCreate")?;
        Ok(Self(e))
    }
}

/// A pair of timing events around work on a stream.
pub struct Timer(sys::cudaEvent_t, sys::cudaEvent_t);

impl Timer {
    pub fn new() -> Result<Self> {
        let (mut a, mut b) = (null_mut(), null_mut());
        check(unsafe { sys::cudaEventCreateWithFlags(&mut a, 0) }, "cudaEventCreate")?;
        check(unsafe { sys::cudaEventCreateWithFlags(&mut b, 0) }, "cudaEventCreate")?;
        Ok(Self(a, b))
    }

    pub fn start(&self, s: &Stream) -> Result<()> {
        check(unsafe { sys::cudaEventRecord(self.0, s.0) }, "cudaEventRecord")
    }

    /// Milliseconds since `start`, waiting for the work in between.
    pub fn stop(&self, s: &Stream) -> Result<f32> {
        check(unsafe { sys::cudaEventRecord(self.1, s.0) }, "cudaEventRecord")?;
        check(unsafe { sys::cudaEventSynchronize(self.1) }, "cudaEventSynchronize")?;
        let mut ms = 0.0f32;
        check(unsafe { sys::cudaEventElapsedTime(&mut ms, self.0, self.1) }, "cudaEventElapsedTime")?;
        Ok(ms)
    }
}

impl Drop for Timer {
    fn drop(&mut self) {
        unsafe {
            sys::cudaEventDestroy(self.0);
            sys::cudaEventDestroy(self.1);
        }
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        unsafe { sys::cudaEventDestroy(self.0) };
    }
}

/// An event with timing, read without waiting for it (the forward's phase profile).
pub struct TimedEvent(sys::cudaEvent_t);

impl TimedEvent {
    pub fn new() -> Result<Self> {
        let mut e = null_mut();
        check(unsafe { sys::cudaEventCreateWithFlags(&mut e, 0) }, "cudaEventCreate")?;
        Ok(Self(e))
    }

    pub fn record(&self, s: &Stream) -> Result<()> {
        check(unsafe { sys::cudaEventRecord(self.0, s.0) }, "cudaEventRecord")
    }

    /// The GPU has passed it.
    pub fn done(&self) -> bool {
        unsafe { sys::cudaEventQuery(self.0) == 0 }
    }

    /// Milliseconds from `start` to this one (both done).
    pub fn ms_since(&self, start: &TimedEvent) -> f32 {
        let mut ms = 0.0f32;
        unsafe { sys::cudaEventElapsedTime(&mut ms, start.0, self.0) };
        ms
    }
}

impl Drop for TimedEvent {
    fn drop(&mut self) {
        unsafe { sys::cudaEventDestroy(self.0) };
    }
}

/// Make `waiter` wait for the work enqueued on `on` so far (through `ev`).
pub fn stream_after(waiter: &Stream, on: &Stream, ev: &Event) -> Result<()> {
    check(unsafe { sys::cudaEventRecord(ev.0, on.0) }, "cudaEventRecord")?;
    check(unsafe { sys::cudaStreamWaitEvent(waiter.0, ev.0, 0) }, "cudaStreamWaitEvent")
}

/// Device memory of `bytes` bytes, freed on drop.
pub struct DevBuf {
    ptr: *mut c_void,
    bytes: usize,
    /// false: a view of another buffer's memory (not freed)
    owned: bool,
    /// pinned host memory mapped into the device (host_mapped): its host address, freed with cudaFreeHost; ptr is
    /// its device address
    host: *mut c_void,
}

// SAFETY: a device allocation is not tied to a host thread.
unsafe impl Send for DevBuf {}
unsafe impl Sync for DevBuf {}

impl DevBuf {
    pub fn new(bytes: usize) -> Result<Self> {
        let mut ptr = null_mut();
        check(unsafe { sys::cudaMalloc(&mut ptr, bytes.max(1)) }, &format!("cudaMalloc({bytes} B)"))?;
        Ok(Self { ptr, bytes, owned: true, host: null_mut() })
    }

    /// Zeroed pinned host memory mapped into the device address space: kernels read and write it over PCIe through
    /// ptr() (KV pools kept in RAM).
    pub fn host_mapped(bytes: usize) -> Result<Self> {
        let mut host = null_mut();
        check(
            unsafe { sys::cudaHostAlloc(&mut host, bytes.max(1), sys::HOST_ALLOC_MAPPED | sys::HOST_ALLOC_PORTABLE) },
            &format!("cudaHostAlloc({bytes} B)"),
        )?;
        let ptr = map_host_allocation(host)?;
        unsafe { std::ptr::write_bytes(host.cast::<u8>(), 0, bytes) };
        Ok(Self { ptr, bytes, owned: true, host })
    }

    /// Whether this buffer is host memory (host_mapped).
    pub fn is_host(&self) -> bool {
        !self.host.is_null()
    }

    pub fn zeroed(bytes: usize, s: &Stream) -> Result<Self> {
        let b = Self::new(bytes)?;
        b.zero(s)?;
        Ok(b)
    }

    pub fn from_slice<T: Copy>(data: &[T]) -> Result<Self> {
        let b = Self::new(std::mem::size_of_val(data))?;
        b.upload(data)?;
        Ok(b)
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// The first `bytes` of this buffer as a buffer that does not own them (scratch reuse between buffers that are
    /// never live at once); the caller keeps this buffer alive longer than the view.
    pub fn view(&self, bytes: usize) -> Option<Self> {
        self.slice(0, bytes)
    }

    /// `bytes` starting at `offset` in this device buffer as a non-owning view (disjoint lifetime scratch);
    /// the caller keeps the backing buffer alive longer than the view.
    pub fn slice(&self, offset: usize, bytes: usize) -> Option<Self> {
        (self.host.is_null() && offset.checked_add(bytes).is_some_and(|end| end <= self.bytes)).then(|| Self {
            ptr: unsafe { self.ptr.cast::<u8>().add(offset).cast() },
            bytes,
            owned: false,
            host: null_mut(),
        })
    }

    /// Device bytes this buffer owns (0 for a view or host memory).
    pub fn owned_bytes(&self) -> usize {
        if self.owned && self.host.is_null() { self.bytes } else { 0 }
    }

    pub fn ptr<T>(&self) -> *mut T {
        self.ptr.cast()
    }

    /// Element `index` of a buffer of `T`s (pointer arithmetic, no bounds check beyond a debug assertion).
    pub fn at<T>(&self, index: usize) -> *mut T {
        debug_assert!((index + 1) * std::mem::size_of::<T>() <= self.bytes.max(std::mem::size_of::<T>()));
        unsafe { self.ptr.cast::<T>().add(index) }
    }

    pub fn upload<T: Copy>(&self, data: &[T]) -> Result<()> {
        self.upload_at(0, data)
    }

    pub fn upload_at<T: Copy>(&self, byte_offset: usize, data: &[T]) -> Result<()> {
        let n = std::mem::size_of_val(data);
        if byte_offset + n > self.bytes {
            bail!("upload of {n} B at {byte_offset} into a {} B buffer", self.bytes);
        }
        check(
            unsafe { sys::cudaMemcpy(self.ptr.cast::<u8>().add(byte_offset).cast(), data.as_ptr().cast(), n, sys::MEMCPY_H2D) },
            "cudaMemcpy H2D",
        )
    }

    pub fn upload_async<T: Copy>(&self, data: &[T], s: &Stream) -> Result<()> {
        let n = std::mem::size_of_val(data);
        if n > self.bytes {
            bail!("upload of {n} B into a {} B buffer", self.bytes);
        }
        check(unsafe { sys::cudaMemcpyAsync(self.ptr, data.as_ptr().cast(), n, sys::MEMCPY_H2D, s.0) }, "cudaMemcpyAsync H2D")
    }

    pub fn download<T: Copy + Default>(&self, count: usize) -> Result<Vec<T>> {
        let mut out = vec![T::default(); count];
        let n = count * std::mem::size_of::<T>();
        if n > self.bytes {
            bail!("download of {n} B from a {} B buffer", self.bytes);
        }
        check(unsafe { sys::cudaMemcpy(out.as_mut_ptr().cast(), self.ptr, n, sys::MEMCPY_D2H) }, "cudaMemcpy D2H")?;
        Ok(out)
    }

    pub fn zero(&self, s: &Stream) -> Result<()> {
        check(unsafe { sys::cudaMemsetAsync(self.ptr, 0, self.bytes, s.0) }, "cudaMemsetAsync")
    }

    /// Source and destination regions must be disjoint and ordered with all other accesses until stream completion.
    pub(crate) unsafe fn copy_regions(
        &self, src: &Self, regions: impl IntoIterator<Item = (usize, usize, usize)>, stream: &Stream,
    ) -> Result<()> {
        let (from, to, kind) = match (src.is_host(), self.is_host()) {
            (true, true) => {
                stream.sync()?;
                (src.host, self.host, None)
            }
            (true, false) => (src.host, self.ptr, Some(sys::MEMCPY_H2D)),
            (false, true) => (src.ptr, self.host, Some(sys::MEMCPY_D2H)),
            (false, false) => (src.ptr, self.ptr, Some(sys::MEMCPY_D2D)),
        };
        for (source, destination, bytes) in regions {
            if bytes == 0 {
                continue;
            }
            anyhow::ensure!(source.checked_add(bytes).is_some_and(|end| end <= src.bytes)
                && destination.checked_add(bytes).is_some_and(|end| end <= self.bytes), "copy exceeds buffer");
            let from = from.cast::<u8>().wrapping_add(source);
            let to = to.cast::<u8>().wrapping_add(destination);
            if let Some(kind) = kind {
                check(unsafe { sys::cudaMemcpyAsync(to.cast(), from.cast(), bytes, kind, stream.0) }, "copy buffer region")?;
            } else {
                unsafe { std::ptr::copy(from, to, bytes) };
            }
        }
        Ok(())
    }
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        if !self.host.is_null() {
            unsafe { sys::cudaFreeHost(self.host) };
        } else if self.owned {
            unsafe { sys::cudaFree(self.ptr) };
        }
    }
}

/// Pinned host memory mapped into the device address space (the GPU reads it over PCIe).
pub struct HostMapped {
    host: *mut c_void,
    dev: *mut c_void,
    bytes: usize,
}

unsafe impl Send for HostMapped {}
unsafe impl Sync for HostMapped {}

impl HostMapped {
    pub fn new(bytes: usize) -> Result<Self> {
        let mut host = null_mut();
        check(
            unsafe { sys::cudaHostAlloc(&mut host, bytes.max(1), sys::HOST_ALLOC_MAPPED | sys::HOST_ALLOC_PORTABLE) },
            &format!("cudaHostAlloc({bytes} B)"),
        )?;
        let dev = map_host_allocation(host)?;
        unsafe { std::ptr::write_bytes(host.cast::<u8>(), 0, bytes) };
        Ok(Self { host, dev, bytes })
    }

    pub fn host_slice_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.host.cast(), self.bytes) }
    }

    pub fn dev_ptr<T>(&self) -> *const T {
        self.dev.cast()
    }

    pub fn host_ptr(&self) -> *const std::ffi::c_void {
        self.host
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// The caller must keep both buffers alive and leave the host regions unchanged until the stream passes the upload.
    pub(crate) unsafe fn upload_regions(
        &self, dst: &DevBuf, regions: impl IntoIterator<Item = (usize, usize)>, stream: &Stream,
    ) -> Result<()> {
        let capacity = self.bytes.min(dst.bytes());
        let src = self.host_ptr().cast::<u8>();
        let dst = dst.ptr::<u8>();
        let queued = (|| {
            for (offset, bytes) in regions.into_iter().filter(|&(_, bytes)| bytes > 0) {
                ensure!(offset <= capacity && bytes <= capacity - offset, "pinned upload exceeds buffer capacity");
                check(unsafe {
                    sys::cudaMemcpyAsync(dst.add(offset).cast(), src.add(offset).cast(), bytes, sys::MEMCPY_H2D, stream.0)
                }, "pinned upload")?;
            }
            Ok(())
        })();
        if queued.is_err() {
            let _ = stream.sync();
        }
        queued
    }
}

impl Drop for HostMapped {
    fn drop(&mut self) {
        unsafe { sys::cudaFreeHost(self.host) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires CUDA"]
    fn pinned_upload_fences_valid_regions_before_reporting_an_invalid_one() -> Result<()> {
        set_device(0)?;
        let stream = Stream::new()?;
        let mut host = HostMapped::new(8)?;
        host.host_slice_mut().copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let device = DevBuf::from_slice(&[0u8; 8])?;
        let result = unsafe { host.upload_regions(&device, [(2, 3), (7, 2)], &stream) };
        assert!(result.is_err());
        host.host_slice_mut().fill(0);
        assert_eq!(device.download::<u8>(8)?, [0, 0, 3, 4, 5, 0, 0, 0]);
        Ok(())
    }
}

pub(crate) struct DeviceTransfer {
    source: i32,
    destination: i32,
    ready: Event,
    staging: Option<(Stream, Event, HostMapped)>,
}

impl DeviceTransfer {
    pub(crate) fn new(source: i32, destination: i32, bytes: usize) -> Result<Self> {
        const PEER_ALREADY_ENABLED: i32 = 704;
        let mut available = 0;
        check(unsafe { sys::cudaDeviceCanAccessPeer(&mut available, destination, source) }, "query CUDA peer access")?;
        let peer = if available != 0 {
            set_device(destination)?;
            let status = unsafe { sys::cudaDeviceEnablePeerAccess(source, 0) };
            if status != sys::CUDA_SUCCESS {
                unsafe { sys::cudaGetLastError() };
            }
            matches!(status, sys::CUDA_SUCCESS | PEER_ALREADY_ENABLED)
        } else {
            false
        };
        set_device(source)?;
        let staging = if peer { None } else { Some((Stream::new()?, Event::new()?, HostMapped::new(bytes)?)) };
        Ok(Self { source, destination, ready: Event::new()?, staging })
    }

    /// Enqueue a transfer. The source and destination buffers must remain live until the destination stream is done.
    /// The caller orders the next use of the source and staging after that completion.
    pub(crate) fn enqueue(&self, from: &Stream, to: &Stream, ranges: &[(&DevBuf, &DevBuf, usize)]) -> Result<()> {
        anyhow::ensure!(ranges.iter().all(|(src, dst, bytes)| *bytes <= src.bytes().min(dst.bytes())),
            "CUDA transfer exceeds a device buffer");
        set_device(self.source)?;
        if let Some((copy, begin, host)) = &self.staging {
            let bytes = ranges.iter().map(|(_, _, bytes)| bytes).sum::<usize>();
            anyhow::ensure!(bytes <= host.bytes(), "CUDA transfer exceeds staging");
            stream_after(copy, from, begin)?;
            let mut offset = 0;
            for &(src, _, bytes) in ranges {
                if bytes == 0 { continue; }
                let slot = host.host_ptr().cast_mut().cast::<u8>().wrapping_add(offset).cast();
                check(unsafe { sys::cudaMemcpyAsync(slot, src.ptr(), bytes, sys::MEMCPY_D2H, copy.0) }, "CUDA device export")?;
                offset += bytes;
            }
            check(unsafe { sys::cudaEventRecord(self.ready.0, copy.0) }, "CUDA export event")?;
            set_device(self.destination)?;
            check(unsafe { sys::cudaStreamWaitEvent(to.0, self.ready.0, 0) }, "CUDA transfer wait")?;
            let mut offset = 0;
            for &(_, dst, bytes) in ranges {
                if bytes == 0 { continue; }
                let slot = host.host_ptr().cast::<u8>().wrapping_add(offset).cast();
                check(unsafe { sys::cudaMemcpyAsync(dst.ptr(), slot, bytes, sys::MEMCPY_H2D, to.0) }, "CUDA device import")?;
                offset += bytes;
            }
        } else {
            check(unsafe { sys::cudaEventRecord(self.ready.0, from.0) }, "CUDA peer event")?;
            set_device(self.destination)?;
            check(unsafe { sys::cudaStreamWaitEvent(to.0, self.ready.0, 0) }, "CUDA peer wait")?;
            for &(src, dst, bytes) in ranges {
                if bytes == 0 { continue; }
                check(unsafe { sys::cudaMemcpyPeerAsync(dst.ptr(), self.destination, src.ptr(), self.source, bytes, to.0) },
                    "CUDA peer transfer")?;
            }
        }
        Ok(())
    }

    pub(crate) fn drain(&self) {
        if let Some((copy, _, _)) = &self.staging
            && set_device(self.source).is_ok() {
            let _ = copy.sync();
        }
    }
}
