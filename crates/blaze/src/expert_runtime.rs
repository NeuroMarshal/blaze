use crate::gpu::{Stream, check};
use anyhow::{Result, bail, ensure};
use blaze_sys as sys;
use std::ptr::null_mut;
use std::{ffi::CString, ops::Range, path::Path};

/// Stage `stage` of `stages`'s share of a CPU list ("3-4,6,9-17"): a contiguous part of its cores, as a list.
pub(crate) fn stage_cores(list: &str, stage: usize, stages: usize) -> Result<String> {
    ensure!(stage < stages, "invalid HybridMoE CPU stage {stage}/{stages}");
    if list.is_empty() {
        return Ok(String::new());
    }
    let mut ranges = Vec::new();
    let mut count = 0usize;
    for item in list.split(',') {
        let part = item.trim();
        let (first, last) = part.split_once('-').unwrap_or((part, part));
        let id = |s: &str| s.trim().parse::<u32>()
            .map_err(|_| anyhow::anyhow!("--expert-cores {part}: HybridMoE needs nonnegative CPU indices"));
        let (first, last) = (id(first)?, id(last)?);
        ensure!(first <= last && last <= i32::MAX as u32, "--expert-cores {part}: invalid HybridMoE CPU range");
        let length = (last - first) as usize + 1;
        ranges.push((count, first, length));
        count = count.checked_add(length).ok_or_else(|| anyhow::anyhow!("--expert-cores: CPU list overflows"))?;
    }
    let width = count / stages;
    let extra = count % stages;
    let start = (stage * width + stage.min(extra)).min(count - 1);
    let end = start + (width + usize::from(stage < extra)).max(1);
    let mut cores = Vec::new();
    for (offset, first, length) in ranges {
        let lo = start.max(offset);
        let hi = end.min(offset + length);
        if lo < hi {
            let begin = first + (lo - offset) as u32;
            let last = first + (hi - offset - 1) as u32;
            cores.push(if begin == last { begin.to_string() } else { format!("{begin}-{last}") });
        }
    }
    Ok(cores.join(","))
}

#[derive(Clone, Debug)]
pub struct ExpertOptions {
    pub threads: usize,
    pub cores: String,
    pub ram_gib: f64,
    pub gpu1_gib: Option<f64>,
    pub heat: Option<String>,
    pub defer: i32,
    pub options: Option<String>,
}

impl Default for ExpertOptions {
    fn default() -> Self {
        Self { threads: 0, cores: String::new(), ram_gib: -1.0, gpu1_gib: None, heat: None,
            defer: -1, options: None }
    }
}

pub(crate) fn default_heat(model: &Path) -> Option<std::path::PathBuf> {
    let home = std::env::var_os("HOME").filter(|home| !home.is_empty())?;
    let dir = Path::new(&home).join(".cache/blaze");
    std::fs::create_dir_all(&dir).ok()?;
    Some(dir.join(format!("heat-{}.bin", model.file_name()?.to_string_lossy())))
}

impl ExpertOptions {
    pub(crate) fn stage_workers(&self, stage: usize, stages: usize) -> Result<(usize, String)> {
        ensure!(stage < stages, "invalid HybridMoE CPU stage {stage}/{stages}");
        if self.threads == 0 {
            return Ok((0, stage_cores(&self.cores, stage, stages)?));
        }
        ensure!(self.threads >= stages,
            "--expert-threads {}: HybridMoE requires at least one CPU worker for each of {stages} pipeline stages", self.threads);
        let threads = self.threads / stages + usize::from(stage < self.threads % stages);
        Ok((threads, stage_cores(&self.cores, stage, stages)?))
    }

    pub(crate) fn heat_path(&self, default: impl FnOnce() -> Option<std::path::PathBuf>) -> Result<Option<CString>> {
        let path = match self.heat.as_deref() {
            Some("none") => None,
            Some(path) => Some(path.into()),
            None => default(),
        };
        Ok(path.map(|p| CString::new(p.as_os_str().as_encoded_bytes())).transpose()?)
    }

    pub(crate) fn config_options(raw: &str, cli_defer: bool, cli_options: Option<&str>) -> String {
        let cli = cli_options.unwrap_or_default();
        if cli_options == Some("") {
            return String::new();
        }
        let cli_keys: Vec<_> = cli.split(',').filter_map(|part| part.split_once('=').map(|(key, _)| key)).collect();
        let mut options: Vec<_> = raw.split(',').filter(|part| {
            if part.is_empty() { return false; }
            let Some((key, _)) = part.split_once('=') else { return true };
            !cli_keys.contains(&key) && !(cli_defer && matches!(key, "defer" | "defer_last" | "defer_min_rank"))
        }).collect();
        if !cli.is_empty() {
            options.push(cli);
        }
        options.join(",")
    }

    pub(crate) fn engine_options(&self, defaults: &str, bindings: &[String]) -> Result<CString> {
        let mut options = vec![defaults.to_owned()];
        for (env, key) in [("BLAZE_MOE_WIDE_A8", "wide_a8"), ("BLAZE_MOE_WIDE_FP4", "wide_fp4")] {
            if let Some(value) = std::env::var_os(env) {
                options.push(format!("{key}={}", i32::from(value == "1")));
            }
        }
        if self.defer >= 0 {
            options.push(format!("defer={}", self.defer));
        }
        for option in self.options.as_deref().unwrap_or("").split(',').filter(|o| !o.is_empty()) {
            if let Some((key, _)) = option.split_once('=') {
                ensure!(!bindings.iter().any(|b| b.split_once('=').is_some_and(|(k, _)| k == key) && b != option),
                    "--expert-options {option}: HybridMoE checkpoint binding requires {}", bindings.join(","));
            }
            options.push(option.to_owned());
        }
        options.extend_from_slice(bindings);
        Ok(CString::new(options.join(","))?)
    }
}

pub(crate) struct ExpertPlacement<'a> {
    pub primary: (i32, f64),
    pub secondary: Option<(i32, f64)>,
    pub threads: usize,
    pub cores: &'a str,
    pub all_resident: bool,
}

pub struct MoeEngine(*mut sys::blz_moe_engine);

unsafe impl Send for MoeEngine {}

impl MoeEngine {
    pub(crate) fn bind(
        directory: &Path, top_k: usize, caps: (f32, f32), settings: &ExpertOptions,
        placement: ExpertPlacement<'_>, defaults: &str, bindings: &[String],
        default_heat: impl FnOnce() -> Option<std::path::PathBuf>,
    ) -> Result<Self> {
        let model_dir = CString::new(directory.as_os_str().as_encoded_bytes())?;
        let heat = settings.heat_path(default_heat)?;
        let cores = CString::new(placement.cores)?;
        let options = settings.engine_options(defaults, bindings)?;
        let (gpu1, gpu1_gib) = placement.secondary.unwrap_or((-1, 0.0));
        let swap_env = if placement.all_resident {
            None
        } else {
            std::env::var("BLAZE_SWAP_OPTIONS").ok().filter(|s| !s.is_empty()).map(CString::new).transpose()?
        };
        let swap_options = if placement.all_resident {
            c"enabled=0".as_ptr()
        } else {
            swap_env.as_ref().map_or(std::ptr::null(), |s| s.as_ptr())
        };
        let config = sys::blz_moe_engine_config {
            model_dir: model_dir.as_ptr(),
            topk: i32::try_from(top_k)?,
            gpu0: placement.primary.0,
            gpu0_gib: placement.primary.1,
            gpu1,
            gpu1_gib,
            ram_gib: settings.ram_gib,
            cpu_threads: i32::try_from(placement.threads)?,
            cpu_cores: cores.as_ptr(),
            heat_path: heat.as_ref().map_or(std::ptr::null(), |p| p.as_ptr()),
            swap_options,
            options: options.as_ptr(),
            group_routes: Some(crate::expert_routes::group_route_ids),
            rank_experts: Some(crate::expert_cache::rank_expert_ids),
            gate_cap: caps.0,
            up_cap: caps.1,
        };
        let mut engine = null_mut();
        let mut error = [0 as std::ffi::c_char; 1024];
        if unsafe { sys::blz_moe_engine_create(&config, &mut engine, error.as_mut_ptr(), error.len()) } != 0 {
            let message = unsafe { std::ffi::CStr::from_ptr(error.as_ptr()) }.to_string_lossy();
            bail!("MoE engine: {message}");
        }
        ensure!(!engine.is_null(), "MoE engine returned a null handle");
        Ok(Self(engine))
    }

    pub(crate) fn resident_only(&self) -> bool {
        unsafe { sys::blz_moe_engine_resident_only(self.0) != 0 }
    }

    pub(crate) fn wide_min_tokens(&self) -> usize {
        unsafe { sys::blz_moe_engine_wide_min_tokens(self.0) as usize }
    }

    pub(crate) fn capture_rows(&self) -> usize {
        if self.resident_only() { self.wide_min_tokens().saturating_sub(1) } else { 0 }
    }

    pub(crate) fn layers(&self) -> i32 {
        unsafe { sys::blz_moe_engine_layers(self.0) }
    }

    pub(crate) fn cpu_routes(&self) -> u64 {
        unsafe { sys::blz_moe_engine_cpu_routes(self.0) }
    }

    pub(crate) fn use_idle_kv_budget(&self, requested: usize, maximum: usize, headroom: usize, stream: &Stream) -> Result<()> {
        let (free, _) = crate::gpu::mem_info()?;
        let previous = unsafe { sys::blz_moe_engine_extra_gpu_bytes(self.0) };
        let budget = free.saturating_add(previous).saturating_sub(requested).saturating_sub(headroom)
            .min(maximum.saturating_sub(requested));
        check(unsafe { sys::blz_moe_engine_reserve_extra_gpu(self.0, budget, stream.0) }, "resize expert cache")
    }

    pub(crate) fn packed(
        directory: &Path, layers: Range<usize>, device: i32, budget: usize, secondary: Option<(i32, usize)>, top_k: usize,
        settings: &ExpertOptions, threads: usize, cores: &str, chunk: usize, all_resident: bool, device_routes: bool, caps: (f32, f32),
    ) -> Result<Self> {
        let wide_min = chunk.clamp(32, 256);
        let wide_a8 = i32::from(crate::gpu::compute_capability() == (8, 9));
        let wide_fp4 = i32::from(device_routes);
        let resident_fast = i32::from(all_resident);
        let device_routes = i32::from(device_routes);
        let defaults = format!("wide_tokens={chunk},wide_min_tokens={wide_min},wide_a8={wide_a8},wide_fp4={wide_fp4},resident_fast={resident_fast},device_routes={device_routes}");
        let gib = |bytes: usize| bytes as f64 / (1u64 << 30) as f64;
        let placement = ExpertPlacement {
            primary: (device, gib(budget)), secondary: secondary.map(|(id, bytes)| (id, gib(bytes))),
            threads, cores, all_resident,
        };
        Self::bind(directory, top_k, caps, settings, placement, &defaults,
            &[format!("layers={}-{}", layers.start, layers.end)],
            || Some(directory.join(format!("heat-{}-{}.bin", layers.start, layers.end))))
    }

    pub(crate) unsafe fn forward(&self, layer: usize, x: *const u16, tokens: usize, ids: *const i32,
        weights: *const f32, out: *mut u16, stream: &Stream) -> Result<()> {
        check(unsafe {
            sys::blz_moe_engine_forward(self.0, layer as i32, x, tokens as i32, ids, weights, out, stream.0)
        }, "moe")
    }

    pub(crate) fn can_split_narrow(&self, tokens: usize, stream: &Stream) -> bool {
        tokens > 0 && unsafe { sys::blz_moe_engine_can_split_narrow(self.0, tokens as i32, stream.0) != 0 }
    }

    pub(crate) unsafe fn forward_begin(&self, layer: usize, x: *const u16, tokens: usize, ids: *const i32,
        weights: *const f32, stream: &Stream) -> Result<()> {
        check(unsafe {
            sys::blz_moe_engine_forward_begin(self.0, layer as i32, x, tokens as i32, ids, weights, stream.0)
        }, "moe begin")
    }

    pub(crate) unsafe fn forward_end(&self, layer: usize, tokens: usize, weights: *const f32,
        out: *mut u16, stream: &Stream) -> Result<()> {
        check(unsafe {
            sys::blz_moe_engine_forward_end(self.0, layer as i32, tokens as i32, weights, out, stream.0)
        }, "moe end")
    }
}

impl Drop for MoeEngine {
    fn drop(&mut self) {
        unsafe { sys::blz_moe_engine_destroy(self.0) };
    }
}
