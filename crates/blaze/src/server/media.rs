//! Chat image fetching, size/domain limits, processor settings and encoder submission.

use super::*;
use crate::mm::{EmbedCache, ImageEmbeds, MmInput, hash_bytes, image_hash};
use crate::vision::{ImageSettings, Overrides, RgbImage, Vision, decode_image, preprocess};
use base64::Engine as _;
use std::collections::HashMap;
use std::io::Read;
use std::sync::atomic::{AtomicI32, Ordering};
use std::time::{Duration, Instant};

type EncodeResult = std::result::Result<Arc<Vec<u16>>, String>;

struct InFlightEntry {
    waiters: usize,
    cancel: Arc<AtomicI32>,
    rx: tokio::sync::watch::Receiver<Option<EncodeResult>>,
}

struct InFlightTicket {
    key: u64,
    cancel: Arc<AtomicI32>,
    rx: tokio::sync::watch::Receiver<Option<EncodeResult>>,
}

enum InFlightAcquire {
    Cached(Arc<Vec<u16>>),
    Joined(InFlightTicket),
    Started(InFlightTicket, tokio::sync::watch::Sender<Option<EncodeResult>>),
}

#[derive(Default)]
struct InFlightTable {
    map: std::sync::Mutex<HashMap<u64, InFlightEntry>>,
}

impl InFlightTable {
    /// Lock order is always `in_flight` -> `cache` so cache hits and in-flight registration are atomic.
    fn lookup(&self, cache: &std::sync::Mutex<EmbedCache>, key: u64) -> Option<InFlightAcquire> {
        let mut map = self.map.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(emb) = cache.lock().ok().and_then(|mut c| c.get(key)) {
            return Some(InFlightAcquire::Cached(emb));
        }
        if let Some(entry) = map.get_mut(&key) {
            entry.waiters += 1;
            return Some(InFlightAcquire::Joined(InFlightTicket {
                key,
                cancel: entry.cancel.clone(),
                rx: entry.rx.clone(),
            }));
        }
        None
    }

    fn acquire(&self, cache: &std::sync::Mutex<EmbedCache>, key: u64) -> InFlightAcquire {
        let mut map = self.map.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(emb) = cache.lock().ok().and_then(|mut c| c.get(key)) {
            return InFlightAcquire::Cached(emb);
        }
        if let Some(entry) = map.get_mut(&key) {
            entry.waiters += 1;
            return InFlightAcquire::Joined(InFlightTicket {
                key,
                cancel: entry.cancel.clone(),
                rx: entry.rx.clone(),
            });
        }
        let cancel = Arc::new(AtomicI32::new(0));
        let (tx, rx) = tokio::sync::watch::channel(None);
        map.insert(key, InFlightEntry { waiters: 1, cancel: cancel.clone(), rx: rx.clone() });
        InFlightAcquire::Started(InFlightTicket { key, cancel, rx }, tx)
    }

    fn complete(
        &self,
        cache: &std::sync::Mutex<EmbedCache>,
        key: u64,
        cancel: &Arc<AtomicI32>,
        tx: &tokio::sync::watch::Sender<Option<EncodeResult>>,
        res: EncodeResult,
    ) {
        let mut map = self.map.lock().unwrap_or_else(|e| e.into_inner());
        if let Ok(emb) = &res {
            if let Ok(mut c) = cache.lock() {
                c.put(key, emb.clone());
            }
        }
        if map.get(&key).is_some_and(|e| Arc::ptr_eq(&e.cancel, cancel)) {
            map.remove(&key);
        }
        drop(map);
        let _ = tx.send(Some(res));
    }

    fn release_waiter(&self, key: u64, cancel: &Arc<AtomicI32>) {
        let mut map = self.map.lock().unwrap_or_else(|e| e.into_inner());
        let remove = if let Some(entry) = map.get_mut(&key) {
            if Arc::ptr_eq(&entry.cancel, cancel) {
                entry.waiters = entry.waiters.saturating_sub(1);
                if entry.waiters == 0 {
                    entry.cancel.store(1, Ordering::Release);
                    true
                } else {
                    false
                }
            } else {
                false
            }
        } else {
            false
        };
        if remove {
            map.remove(&key);
        }
    }

    fn abort_entry(&self, key: u64, cancel: &Arc<AtomicI32>) {
        let mut map = self.map.lock().unwrap_or_else(|e| e.into_inner());
        if map.get(&key).is_some_and(|e| Arc::ptr_eq(&e.cancel, cancel)) {
            map.remove(&key);
        }
    }
}

struct CancelOnDrop(Arc<AtomicI32>);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(1, Ordering::Release);
    }
}

struct WaiterGuard {
    table: Arc<InFlightTable>,
    entries: Vec<(u64, Arc<AtomicI32>)>,
}

impl WaiterGuard {
    fn new(table: Arc<InFlightTable>) -> Self {
        Self { table, entries: Vec::new() }
    }

    fn track(&mut self, key: u64, cancel: Arc<AtomicI32>) {
        self.entries.push((key, cancel));
    }
}

impl Drop for WaiterGuard {
    fn drop(&mut self) {
        for (key, cancel) in self.entries.drain(..) {
            self.table.release_waiter(key, &cancel);
        }
    }
}

struct OwnedEncode {
    key: u64,
    patches: crate::vision::Patches,
    cancel: Arc<AtomicI32>,
    tx: tokio::sync::watch::Sender<Option<EncodeResult>>,
}

struct WorkerCleanup {
    table: Arc<InFlightTable>,
    items: Vec<(u64, Arc<AtomicI32>)>,
}

impl Drop for WorkerCleanup {
    fn drop(&mut self) {
        for (key, cancel) in self.items.drain(..) {
            self.table.abort_entry(key, &cancel);
        }
    }
}

/// Most image downloads of one request at a time.
const FETCH_PARALLEL: usize = 8;
/// Most redirects an image URL may take.
const FETCH_REDIRECTS: usize = 5;

/// Server-side image settings (command line).
pub struct MmConfig {
    pub vision: Option<Arc<Vision>>,
    /// `--mm-processor-kwargs`: defaults over the checkpoint's processor config, under the request's
    pub kwargs: Overrides,
    /// `--limit-mm-per-prompt` image: most images in one request (vLLM's default: 999)
    pub limit_images: usize,
    /// `image_url.detail` "low": the image's max_pixels is capped to this (0: `detail` is ignored, as vLLM does)
    pub low_detail_pixels: u64,
    /// http(s) image URLs: total time (vLLM's VLLM_IMAGE_FETCH_TIMEOUT: 5 s) and size limit of one image
    pub fetch_timeout: Duration,
    pub fetch_max_bytes: usize,
    /// vLLM's --allowed-media-domains: hosts http(s) image URLs may name (empty: any)
    pub allowed_domains: Vec<String>,
    /// embeddings of recent images (one entry per image content and settings), so that a conversation that sends its
    /// image again does not run the encoder again
    pub cache: std::sync::Mutex<EmbedCache>,
    /// in-flight encodes keyed like `cache`, so concurrent requests/retries share one pass and cancel together on 499
    in_flight: Arc<InFlightTable>,
}

impl MmConfig {
    pub fn new(vision: Option<Arc<Vision>>, kwargs: Overrides, limit_images: usize, low_detail_pixels: u64, fetch_timeout: Duration,
               fetch_max_bytes: usize, allowed_domains: Vec<String>) -> Self {
        Self {
            vision,
            kwargs,
            limit_images,
            low_detail_pixels,
            fetch_timeout,
            fetch_max_bytes,
            allowed_domains,
            cache: Default::default(),
            in_flight: Arc::new(InFlightTable::default()),
        }
    }
}

/// One image of the request: its bytes, the settings it is processed with and the size it will have.
pub(super) struct Part {
    bytes: Vec<u8>,
    settings: ImageSettings,
    /// merged grid (rows, columns of the image's tokens)
    pub grid: (usize, usize),
}

impl Part {
    pub fn tokens(&self) -> usize {
        self.grid.0 * self.grid.1
    }

    pub fn prompt_tokens(&self, row_breaks: bool) -> usize {
        if row_breaks { self.grid.0 * (self.grid.1 + 1) } else { self.tokens() }
    }
}

/// `--limit-mm-per-prompt`: JSON ({"image": 4} or {"image": {"count": 4}}) or `image=4` pairs; 999 for what it leaves out.
pub fn parse_limit(s: &str) -> std::result::Result<usize, String> {
    let s = s.trim();
    if s.is_empty() {
        return Ok(999);
    }
    let count = |v: &Value| v.as_u64().or_else(|| v.get("count").and_then(Value::as_u64)).map(|n| n as usize);
    if s.starts_with('{') {
        let v: Value = serde_json::from_str(s).map_err(|e| format!("--limit-mm-per-prompt: {e}"))?;
        return match v.get("image") {
            None => Ok(999),
            Some(x) => count(x).ok_or_else(|| "--limit-mm-per-prompt: image needs a count".to_string()),
        };
    }
    for pair in s.split(',') {
        if let Some(("image", n)) = pair.split_once('=').map(|(k, v)| (k.trim(), v.trim())) {
            return n.parse().map_err(|_| format!("--limit-mm-per-prompt: bad count '{n}'"));
        }
    }
    Ok(999)
}

/// The image content parts of a body's messages, in prompt order: (url, detail). Other media are rejected here.
pub(super) fn image_parts(body: &Value) -> Checked<Vec<(String, Option<String>)>> {
    const OTHER: [&str; 6] = ["video_url", "video", "input_audio", "audio_url", "audio", "input_video"];
    let mut out = Vec::new();
    let parts = body.get("messages").and_then(Value::as_array).into_iter().flatten().filter_map(|m| m.get("content")?.as_array());
    for part in parts.flatten() {
        let Some(t) = part.get("type").and_then(Value::as_str) else { continue };
        match t {
            "image_url" | "input_image" | "image" => {
                let src = part.get("image_url").or_else(|| part.get("image")).or_else(|| part.get("url"));
                let (url, detail) = match src {
                    Some(Value::String(u)) => (Some(u.clone()), part.get("detail").and_then(Value::as_str).map(str::to_string)),
                    Some(o) if o.is_object() => (
                        o.get("url").and_then(Value::as_str).map(str::to_string),
                        o.get("detail").or_else(|| part.get("detail")).and_then(Value::as_str).map(str::to_string),
                    ),
                    _ => (None, None),
                };
                let Some(url) = url else { return Err(bad_param("messages", format!("an '{t}' content part needs a url"))) };
                if let Some(d) = detail.as_deref().filter(|d| !["auto", "high", "low"].contains(d)) {
                    return Err(bad_param("messages", format!("image_url.detail must be auto, low or high, not '{d}'")));
                }
                out.push((url, detail));
            }
            t if OTHER.contains(&t) => {
                return Err(bad_param("messages", format!("content part '{t}' is not supported: this server reads images only")));
            }
            _ => {}
        }
    }
    Ok(out)
}

/// The URL's host against --allowed-media-domains (empty: any host): the host as the HTTP client reads it (WHATWG:
/// `\` is a `/`, user info and percent-encoding resolved), lower case, without a trailing dot.
fn host_allowed(cfg: &MmConfig, u: &url::Url) -> std::result::Result<(), String> {
    if cfg.allowed_domains.is_empty() {
        return Ok(());
    }
    let host = u.host_str().unwrap_or("").trim_end_matches('.').to_ascii_lowercase();
    if cfg.allowed_domains.iter().any(|d| d.trim_end_matches('.').eq_ignore_ascii_case(&host)) {
        Ok(())
    } else {
        Err(format!("the URL's domain '{host}' is not allowed: allowed domains are {:?}", cfg.allowed_domains))
    }
}

/// An http(s) image: every redirect target checked like the URL itself, the request's `deadline` over all its
/// downloads.
fn fetch_url(cfg: &MmConfig, url: &str, deadline: Instant) -> std::result::Result<Vec<u8>, String> {
    let mut u = url::Url::parse(url).map_err(|e| format!("invalid image URL: {e}"))?;
    for _ in 0..=FETCH_REDIRECTS {
        if !matches!(u.scheme(), "http" | "https") {
            return Err(format!("the image URL must be a data: URL (base64) or an http(s) URL, not {}:", u.scheme()));
        }
        host_allowed(cfg, &u)?;
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err("the request's image downloads took longer than their time limit".into());
        }
        let agent = ureq::AgentBuilder::new().timeout(cfg.fetch_timeout.min(left)).redirects(0).build();
        let resp = agent.request_url("GET", &u).call().map_err(|e| format!("cannot fetch the image: {e}"))?;
        if (300..400).contains(&resp.status()) {
            let to = resp.header("location").ok_or("cannot fetch the image: a redirect without a Location")?;
            u = u.join(to).map_err(|e| format!("cannot fetch the image: redirect to '{to}': {e}"))?;
            continue;
        }
        let mut bytes = Vec::new();
        resp.into_reader().take(cfg.fetch_max_bytes as u64 + 1).read_to_end(&mut bytes).map_err(|e| format!("cannot fetch the image: {e}"))?;
        if bytes.len() > cfg.fetch_max_bytes {
            return Err(format!("the image is larger than the limit of {} bytes", cfg.fetch_max_bytes));
        }
        return Ok(bytes);
    }
    Err(format!("cannot fetch the image: more than {FETCH_REDIRECTS} redirects"))
}

/// The bytes behind an image URL.
pub(super) fn load_url(cfg: &MmConfig, url: &str, deadline: Instant) -> std::result::Result<Vec<u8>, String> {
    if let Some(rest) = url.strip_prefix("data:") {
        let (meta, data) = rest.split_once(',').ok_or("malformed data URL: no comma")?;
        if !meta.split(';').any(|p| p.eq_ignore_ascii_case("base64")) {
            return Err("data URLs of images must be base64".into());
        }
        let too_large = || format!("the image is larger than the limit of {} bytes", cfg.fetch_max_bytes);
        let max_encoded = cfg.fetch_max_bytes.div_ceil(3).saturating_mul(4);
        let data: String = data.chars().filter(|c| !c.is_whitespace()).take(max_encoded.saturating_add(1)).collect();
        if data.len() > max_encoded {
            return Err(too_large());
        }
        let e = &base64::engine::general_purpose::STANDARD;
        let bytes = e.decode(&data).or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(&data))
            .map_err(|e| format!("invalid base64 image: {e}"))?;
        return if bytes.len() <= cfg.fetch_max_bytes { Ok(bytes) } else { Err(too_large()) };
    }
    let lower = url.get(..8).unwrap_or(url).to_ascii_lowercase();
    if lower.starts_with("http://") || lower.starts_with("https://") {
        return fetch_url(cfg, url, deadline);
    }
    Err("the image URL must be a data: URL (base64) or an http(s) URL".into())
}

struct DownloadedImage {
    bytes: Vec<u8>,
    detail: Option<String>,
}

async fn load_for_prompt<T: Send + 'static>(
    st: &Arc<AppState>,
    urls: Vec<(String, Option<String>)>,
    timeout: Duration,
    prepare: impl FnOnce(&AppState, Vec<DownloadedImage>) -> Checked<T> + Send + 'static,
) -> Checked<T> {
    let st = st.clone();
    tokio::task::spawn_blocking(move || {
        let deadline = Instant::now() + timeout;
        let mut loaded = Vec::with_capacity(urls.len());
        for batch in urls.chunks(FETCH_PARALLEL) {
            std::thread::scope(|scope| {
                let reads: Vec<_> = batch.iter().map(|(url, detail)| {
                    let cfg = &st.mm;
                    (detail, scope.spawn(move || load_url(cfg, url, deadline)))
                }).collect();
                for (detail, read) in reads {
                    let bytes = read.join().map_err(|_| "image download failed".to_string())??;
                    loaded.push(DownloadedImage { bytes, detail: detail.clone() });
                }
                Ok::<_, String>(())
            }).map_err(|err| bad_param("messages", err))?;
        }
        prepare(&st, loaded)
    }).await.map_err(|err| error(StatusCode::INTERNAL_SERVER_ERROR, format!("image loading failed: {err}")))?
}

fn processor_options(cfg: &MmConfig, body: &Value) -> Checked<Overrides> {
    let request = body.get("mm_processor_kwargs").filter(|v| !v.is_null())
        .map(Overrides::parse).transpose().map_err(|e| bad_param("mm_processor_kwargs", e))?;
    Ok(cfg.kwargs.clone().over(request.unwrap_or_default()))
}

pub(crate) type ImageDecoder = fn(&[u8]) -> Result<RgbImage>;

pub(super) async fn decode_for_prompt(
    st: &Arc<AppState>,
    body: &Value,
    decode: Option<ImageDecoder>,
) -> Checked<Vec<RgbImage>> {
    let urls = image_parts(body)?;
    if urls.is_empty() {
        return Ok(Vec::new());
    }
    let decode = decode.ok_or_else(|| bad_param("messages", "vision is disabled"))?;
    let cfg = &st.mm;
    if urls.len() > cfg.limit_images {
        return Err(bad_param("messages", format!("at most {} images per request", cfg.limit_images)));
    }
    if cfg.allowed_domains.is_empty() && urls.iter().any(|(url, _)| !url.starts_with("data:")) {
        return Err(bad_param("messages", "remote images require --allowed-media-domains"));
    }
    let options = processor_options(cfg, body)?;
    options.validate_native_patches().map_err(|e| bad_param("mm_processor_kwargs", e))?;
    let low = cfg.low_detail_pixels;
    load_for_prompt(st, urls, cfg.fetch_timeout, move |_, images| {
        images.iter().map(|image| {
            let img = decode(&image.bytes).map_err(|err| bad_param("messages", err.to_string()))?;
            let cap = if low > 0 && image.detail.as_deref() == Some("low") {
                Some(low.min(options.max_pixels.unwrap_or(low)))
            } else { options.max_pixels };
            match cap {
                Some(cap) if options.do_resize == Some(false) && img.w as u64 * img.h as u64 > cap =>
                    Err(bad_param("mm_processor_kwargs", "image exceeds max_pixels with do_resize disabled")),
                Some(cap) => Ok(img.limit_pixels(cap)),
                None => Ok(img),
            }
        }).collect()
    }).await
}

/// The images of a request body: counted against the per-prompt limit, loaded, sized. Empty for a text-only request.
/// The tokens the images will take are checked against the context before anything is decoded.
pub(super) async fn gather(st: &Arc<AppState>, body: &Value) -> Checked<Vec<Part>> {
    let urls = image_parts(body)?;
    if urls.is_empty() {
        return Ok(Vec::new());
    }
    let cfg = &st.mm;
    let Some(vision) = cfg.vision.clone() else {
        return Err(bad_param("messages", "this server takes no image input (it was started with --vision off, or the model has no vision tower)"));
    };
    if urls.len() > cfg.limit_images {
        return Err(bad_param("messages", format!("At most {} image(s) may be provided in one prompt.", cfg.limit_images)));
    }
    // request kwargs over the server's over the checkpoint's
    let base = vision.settings.apply(&processor_options(cfg, body)?);
    if base.min_pixels > base.max_pixels {
        return Err(bad_param("mm_processor_kwargs", format!("min_pixels {} is above max_pixels {}", base.min_pixels, base.max_pixels)));
    }
    let row_breaks = vision.cfg.has_row_breaks();
    load_for_prompt(st, urls, cfg.fetch_timeout * 4, move |st, loaded| {
        let cfg = &st.mm;
        let mut parts = Vec::new();
        let mut tokens = 0usize;
        for DownloadedImage { bytes, detail } in loaded {
            let (w, h) = image::ImageReader::new(std::io::Cursor::new(&bytes))
                .with_guessed_format()
                .map_err(|e| bad_param("messages", format!("cannot read the image: {e}")))?
                .into_dimensions()
                .map_err(|e| bad_param("messages", format!("cannot decode the image: {e}")))?;
            let mut settings = base.clone();
            // OpenAI's detail: auto and high are the processor's own limits (vLLM ignores the field); low is the small
            // fixed-size reading, a cap on max_pixels
            if detail.as_deref() == Some("low") && cfg.low_detail_pixels > 0 {
                settings.max_pixels = settings.max_pixels.min(cfg.low_detail_pixels);
                settings.min_pixels = settings.min_pixels.min(settings.max_pixels);
            }
            let grid = settings.merged_grid(w as usize, h as usize).map_err(|e| bad_param("messages", e))?;
            let part = Part { bytes, settings, grid };
            tokens += part.prompt_tokens(row_breaks);
            // the image tokens alone must fit the context: refuse before decoding
            if tokens + 1 > st.max_context {
                return Err(too_long(tokens, st.max_context));
            }
            parts.push(part);
        }
        Ok(parts)
    }).await
}

/// Expand the template's one image placeholder per image into the rows of its tokens: the token list and the first
/// row of each image. The count of placeholders must match the images.
pub(super) fn expand(st: &AppState, tokens: Vec<i64>, parts: &[Part]) -> Checked<(Vec<i64>, Vec<usize>)> {
    if parts.is_empty() {
        return Ok((tokens, Vec::new()));
    }
    let vis_cfg = st.mm.vision.as_ref().map(|v| &v.cfg);
    let pad = vis_cfg.map(|c| c.image_token_id).filter(|&id| id >= 0)
        .or_else(|| st.text.image_placeholder.map(i64::from)).unwrap_or(-1);
    let row_breaks = vis_cfg.is_some_and(|c| c.has_row_breaks());
    let brk = vis_cfg.map_or(-1, |c| c.image_break_token_id);
    let end = vis_cfg.map_or(-1, |c| c.image_end_token_id);
    let found = tokens.iter().filter(|&&t| t == pad).count();
    if found != parts.len() {
        return Err(bad_param("messages", format!("the chat template wrote {found} image placeholders for {} images", parts.len())));
    }
    let mut out = Vec::with_capacity(tokens.len() + parts.iter().map(|p| p.prompt_tokens(row_breaks)).sum::<usize>());
    let mut starts = Vec::with_capacity(parts.len());
    for t in tokens {
        if t == pad {
            let p = &parts[starts.len()];
            starts.push(out.len());
            if row_breaks {
                let (gh, gw) = p.grid;
                for r in 0..gh {
                    out.extend(std::iter::repeat_n(pad, gw));
                    out.push(if r + 1 < gh { brk } else { end });
                }
            } else {
                out.extend(std::iter::repeat_n(pad, p.tokens()));
            }
        } else {
            out.push(t);
        }
    }
    Ok((out, starts))
}

/// Decode, process and encode the images (on a blocking thread: the encoder owns the GPU or the CPU cores for the
/// image); recent images come from the cache, concurrent identical images share one in-flight pass, and disconnecting
/// cancels any in-flight encode whose last waiter left.
pub(super) async fn encode(st: &Arc<AppState>, parts: Vec<Part>, starts: Vec<usize>) -> Checked<Arc<MmInput>> {
    enum Slot {
        Ready(u64, Arc<Vec<u16>>),
        Pending(u64, tokio::sync::watch::Receiver<Option<EncodeResult>>),
    }

    let vision = st.mm.vision.clone().ok_or_else(|| bad_param("messages", "no vision tower"))?;
    let req_cancel = Arc::new(AtomicI32::new(0));
    let _req_guard = CancelOnDrop(req_cancel.clone());
    let parts_meta: Vec<(usize, (usize, usize))> = parts.iter().map(|p| (p.tokens(), p.grid)).collect();

    let st_prep = st.clone();
    let prep_cancel = req_cancel.clone();
    let (slots, owned, _waiters) = tokio::task::spawn_blocking(
        move || -> std::result::Result<(Vec<Slot>, Vec<OwnedEncode>, WaiterGuard), String> {
            let mut slots = Vec::with_capacity(parts.len());
            let mut owned = Vec::new();
            let mut waiters = WaiterGuard::new(st_prep.mm.in_flight.clone());
            for p in &parts {
                if prep_cancel.load(Ordering::Acquire) != 0 {
                    return Err("image encoding cancelled".into());
                }
                let img: RgbImage = decode_image(&p.bytes)?;
                // the embeddings depend on the pixels and on how they were processed
                let key = image_hash(&img) ^ hash_bytes(format!("{:?}", p.settings).as_bytes()).rotate_left(17);
                if let Some(hit) = st_prep.mm.in_flight.lookup(&st_prep.mm.cache, key) {
                    match hit {
                        InFlightAcquire::Cached(emb) => slots.push(Slot::Ready(key, emb)),
                        InFlightAcquire::Joined(t) => {
                            waiters.track(t.key, t.cancel);
                            slots.push(Slot::Pending(key, t.rx));
                        }
                        InFlightAcquire::Started(_, _) => unreachable!(),
                    }
                    continue;
                }
                if prep_cancel.load(Ordering::Acquire) != 0 {
                    return Err("image encoding cancelled".into());
                }
                let patches = preprocess(&img, &p.settings)?;
                if prep_cancel.load(Ordering::Acquire) != 0 {
                    return Err("image encoding cancelled".into());
                }
                match st_prep.mm.in_flight.acquire(&st_prep.mm.cache, key) {
                    InFlightAcquire::Cached(emb) => slots.push(Slot::Ready(key, emb)),
                    InFlightAcquire::Joined(t) => {
                        waiters.track(t.key, t.cancel);
                        slots.push(Slot::Pending(key, t.rx));
                    }
                    InFlightAcquire::Started(t, tx) => {
                        waiters.track(t.key, t.cancel.clone());
                        slots.push(Slot::Pending(key, t.rx));
                        owned.push(OwnedEncode { key: t.key, patches, cancel: t.cancel, tx });
                    }
                }
            }
            Ok((slots, owned, waiters))
        },
    )
    .await
    .map_err(|e| error(StatusCode::INTERNAL_SERVER_ERROR, format!("image encoding failed: {e}")))?
    .map_err(|e| bad_param("messages", e))?;

    if !owned.is_empty() {
        let st_work = st.clone();
        let vis_work = vision.clone();
        tokio::task::spawn_blocking(move || {
            let mut cleanup = WorkerCleanup {
                table: st_work.mm.in_flight.clone(),
                items: owned.iter().map(|o| (o.key, o.cancel.clone())).collect(),
            };
            if vis_work.on_gpu && owned.len() > 1 {
                let mut live = Vec::with_capacity(owned.len());
                for item in owned {
                    if item.cancel.load(Ordering::Acquire) != 0 {
                        st_work.mm.in_flight.complete(&st_work.mm.cache, item.key, &item.cancel, &item.tx, Err("vision encoder: cancelled".into()));
                    } else {
                        live.push(item);
                    }
                }
                if !live.is_empty() {
                    let refs: Vec<&crate::vision::Patches> = live.iter().map(|o| &o.patches).collect();
                    let single_cancel = (live.len() == 1).then(|| live[0].cancel.as_ref());
                    match vis_work.encode_many_cancellable(&refs, single_cancel) {
                        Ok(embs) => {
                            for (item, emb) in live.into_iter().zip(embs) {
                                st_work.mm.in_flight.complete(&st_work.mm.cache, item.key, &item.cancel, &item.tx, Ok(Arc::new(emb)));
                            }
                        }
                        Err(e) => {
                            let msg = format!("{e:#}");
                            for item in live {
                                st_work.mm.in_flight.complete(&st_work.mm.cache, item.key, &item.cancel, &item.tx, Err(msg.clone()));
                            }
                        }
                    }
                }
            } else {
                for item in owned {
                    let res = if item.cancel.load(Ordering::Acquire) != 0 {
                        Err("vision encoder: cancelled".into())
                    } else {
                        vis_work.encode_cancellable(&item.patches, &item.cancel).map(Arc::new).map_err(|e| format!("{e:#}"))
                    };
                    st_work.mm.in_flight.complete(&st_work.mm.cache, item.key, &item.cancel, &item.tx, res);
                }
            }
            cleanup.items.clear();
        });
    }

    let mut images = Vec::with_capacity(slots.len());
    for (((tokens, grid), start), slot) in parts_meta.into_iter().zip(starts).zip(slots) {
        let (key, emb) = match slot {
            Slot::Ready(key, emb) => (key, emb),
            Slot::Pending(key, mut rx) => {
                let res = match rx.wait_for(|v| v.is_some()).await {
                    Ok(v) => v.as_ref().unwrap().clone(),
                    Err(_) => Err("image encoding cancelled".into()),
                };
                (key, res.map_err(|e| bad_param("messages", e))?)
            }
        };
        if emb.len() != tokens * vision.cfg.out_hidden {
            return Err(bad_param("messages", format!("the encoder returned {} values for {} tokens", emb.len(), tokens)));
        }
        images.push(ImageEmbeds { start, grid_h: grid.0, grid_w: grid.1, hash: key, emb });
    }
    Ok(Arc::new(MmInput::with_layout(images, vision.cfg.out_hidden, vision.cfg.has_row_breaks(), vision.cfg.uses_mrope())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::net::TcpListener;

    fn cfg(timeout_ms: u64, max: usize, domains: &[&str]) -> MmConfig {
        MmConfig::new(None, Overrides::default(), 999, 0, Duration::from_millis(timeout_ms), max, domains.iter().map(|s| s.to_string()).collect())
    }

    fn load(c: &MmConfig, url: &str) -> std::result::Result<Vec<u8>, String> {
        load_url(c, url, Instant::now() + Duration::from_secs(60))
    }

    /// A one-shot HTTP server on a free port answering with a redirect to `to`.
    fn redirect_once(to: String) -> u16 {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        std::thread::spawn(move || {
            if let Ok((mut s, _)) = l.accept() {
                let mut buf = [0u8; 2048];
                let _ = s.read(&mut buf);
                let _ = write!(s, "HTTP/1.1 302 Found\r\nLocation: {to}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
            }
        });
        port
    }

    /// A one-shot HTTP server on a free port answering with `body` after `delay_ms`.
    fn serve_once(body: Vec<u8>, delay_ms: u64) -> u16 {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        std::thread::spawn(move || {
            if let Ok((mut s, _)) = l.accept() {
                let mut buf = [0u8; 2048];
                let _ = s.read(&mut buf);
                std::thread::sleep(Duration::from_millis(delay_ms));
                let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
                let _ = s.write_all(&body);
            }
        });
        port
    }

    #[test]
    fn data_urls() {
        let c = cfg(1000, 1 << 20, &[]);
        assert_eq!(load(&c, "data:image/png;base64,aGk=").unwrap(), b"hi");
        assert_eq!(load(&c, "data:image/png;base64,aGk").unwrap(), b"hi");
        assert!(load(&c, "data:image/png,hi").is_err());
        assert!(load(&c, "file:///etc/passwd").is_err());
        assert!(load(&cfg(1000, 1, &[]), "data:image/png;base64,aGk=").unwrap_err().contains("larger"));
    }

    #[test]
    fn http_fetch_limits() {
        let body = vec![7u8; 1000];
        let port = serve_once(body.clone(), 0);
        assert_eq!(load(&cfg(2000, 4096, &[]), &format!("http://127.0.0.1:{port}/a.png")).unwrap(), body);
        // larger than the limit
        let port = serve_once(body.clone(), 0);
        assert!(load(&cfg(2000, 500, &[]), &format!("http://127.0.0.1:{port}/a.png")).unwrap_err().contains("larger"));
        // too slow
        let port = serve_once(body.clone(), 1500);
        assert!(load(&cfg(300, 4096, &[]), &format!("http://127.0.0.1:{port}/a.png")).is_err());
        // domain list
        let port = serve_once(body, 0);
        let e = load(&cfg(2000, 4096, &["example.com"]), &format!("http://127.0.0.1:{port}/a.png")).unwrap_err();
        assert!(e.contains("not allowed"), "{e}");
    }

    #[test]
    fn allowed_domains_as_the_client_reads_the_host() {
        let c = cfg(500, 4096, &["allowed.com", "Example.ORG."]);
        // WHATWG: a backslash ends the authority, the host is evil.internal (not the text after '@')
        let e = load(&c, "http://evil.internal\\@allowed.com/x.png").unwrap_err();
        assert!(e.contains("not allowed"), "{e}");
        assert!(load(&c, "http://user@evil.internal/x.png").unwrap_err().contains("not allowed"));
        // case and a trailing dot do not matter; an allowed host gets as far as the fetch
        let e = load(&c, "http://EXAMPLE.org./x.png").unwrap_err();
        assert!(!e.contains("not allowed"), "{e}");
        assert!(load(&c, "ftp://allowed.com/x.png").is_err());
    }

    #[test]
    fn redirects_are_checked_and_followed() {
        let body = vec![5u8; 100];
        // a redirect from an allowed host to one that is not: refused
        let target = serve_once(body.clone(), 0);
        let port = redirect_once(format!("http://localhost:{target}/b.png"));
        let e = load(&cfg(2000, 4096, &["127.0.0.1"]), &format!("http://127.0.0.1:{port}/a.png")).unwrap_err();
        assert!(e.contains("not allowed") && e.contains("localhost"), "{e}");
        // a redirect within the allowed hosts: followed
        let target = serve_once(body.clone(), 0);
        let port = redirect_once(format!("http://127.0.0.1:{target}/b.png"));
        assert_eq!(load(&cfg(2000, 4096, &["127.0.0.1"]), &format!("http://127.0.0.1:{port}/a.png")).unwrap(), body);
        // a relative Location
        let port = redirect_once("/c.png".into());
        assert!(load(&cfg(500, 4096, &[]), &format!("http://127.0.0.1:{port}/a.png")).is_err());
    }

    #[test]
    fn the_request_deadline_bounds_every_download() {
        let port = serve_once(vec![1u8; 10], 0);
        let e = load_url(&cfg(2000, 4096, &[]), &format!("http://127.0.0.1:{port}/a.png"), Instant::now()).unwrap_err();
        assert!(e.contains("time limit"), "{e}");
    }

    #[test]
    fn limit_option() {
        assert_eq!(parse_limit("").unwrap(), 999);
        assert_eq!(parse_limit("image=4").unwrap(), 4);
        assert_eq!(parse_limit("video=1,image=2").unwrap(), 2);
        assert_eq!(parse_limit("{\"image\": 3}").unwrap(), 3);
        assert_eq!(parse_limit("{\"image\": {\"count\": 5, \"width\": 512}}").unwrap(), 5);
        assert_eq!(parse_limit("{\"video\": 1}").unwrap(), 999);
        assert!(parse_limit("image=x").is_err());
    }

    #[test]
    fn in_flight_dedup_and_cancel_when_last_waiter_drops() {
        let table = Arc::new(InFlightTable::default());
        let cache = std::sync::Mutex::new(EmbedCache::default());

        // First requester starts key 42; second requester joins the same in-flight entry.
        let (t1, tx1) = match table.acquire(&cache, 42) {
            InFlightAcquire::Started(t, tx) => (t, tx),
            _ => panic!("expected Started"),
        };
        let t2 = match table.acquire(&cache, 42) {
            InFlightAcquire::Joined(t) => t,
            _ => panic!("expected Joined"),
        };
        assert!(Arc::ptr_eq(&t1.cancel, &t2.cancel));

        let mut g1 = WaiterGuard::new(table.clone());
        g1.track(t1.key, t1.cancel.clone());
        let mut g2 = WaiterGuard::new(table.clone());
        g2.track(t2.key, t2.cancel.clone());

        // Dropping the first waiter must keep the encode alive for the second waiter.
        drop(g1);
        assert_eq!(t1.cancel.load(Ordering::Acquire), 0);

        // Dropping the last waiter cancels the in-flight pass and removes the entry so a retry starts fresh.
        drop(g2);
        assert_eq!(t1.cancel.load(Ordering::Acquire), 1);

        let (t3, tx3) = match table.acquire(&cache, 42) {
            InFlightAcquire::Started(t, tx) => (t, tx),
            _ => panic!("expected fresh Started after cancellation"),
        };
        assert!(!Arc::ptr_eq(&t1.cancel, &t3.cancel));

        // The old cancelled worker finishing with Err must not clobber the fresh entry.
        table.complete(&cache, 42, &t1.cancel, &tx1, Err("cancelled".into()));
        assert!(matches!(table.lookup(&cache, 42), Some(InFlightAcquire::Joined(_))));

        // Completing the fresh worker populates the cache and serves subsequent callers directly.
        let emb = Arc::new(vec![1u16, 2, 3]);
        table.complete(&cache, 42, &t3.cancel, &tx3, Ok(emb.clone()));
        match table.acquire(&cache, 42) {
            InFlightAcquire::Cached(got) => assert_eq!(*got, *emb),
            _ => panic!("expected Cached"),
        }
    }
}
