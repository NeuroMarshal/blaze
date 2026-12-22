//! Image preprocessing and vision towers (Qwen3.5/Qwen4 ViT and Mistral Pixtral) with BF16 checkpoint weights.
//! The GPU path uses CUDA/cuBLAS; the CPU path uses AVX2/FMA with FP32 activations.

use crate::gpu::{self, DevBuf, Stream, check};
use crate::weights::{Checkpoint, Dtype, TensorInfo};
use anyhow::{Context, Result, anyhow, bail};
use blaze_sys as sys;
use serde_json::Value;
use std::path::Path;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Condvar, Mutex};
use std::time::{Duration, Instant};

// configuration

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionKind {
    Qwen,
    Pixtral,
}

/// The vision tower's shape (`vision_config` of config.json or `vision_encoder` of params.json).
#[derive(Clone, Debug)]
pub struct VisionConfig {
    pub kind: VisionKind,
    pub depth: usize,
    pub hidden: usize,
    pub heads: usize,
    pub intermediate: usize,
    pub patch: usize,
    pub temporal: usize,
    pub merge: usize,
    pub channels: usize,
    pub num_pos: usize,
    /// longest-edge cap for Pixtral resizing (0 for Qwen)
    pub max_image_size: usize,
    /// width of the merged embeddings: the language model's hidden size
    pub out_hidden: usize,
    /// Qwen block MLP / Pixtral projector activation: GELU with the tanh approximation (else exact)
    pub act_tanh: bool,
    pub eps: f32,
    pub theta: f32,
    /// tensor name prefix ("model.visual." for Qwen, "vision_encoder." for Pixtral)
    pub prefix: String,
    pub image_token_id: i64,
    /// Pixtral row break / end token IDs (-1 when unused, e.g. Qwen)
    pub image_break_token_id: i64,
    pub image_end_token_id: i64,
    pub pre_projector_norm: bool,
    pub adapter_bias: bool,
}

impl VisionConfig {
    /// Parse a Pixtral `vision_encoder` block from consolidated `params.json` (or a root JSON carrying `vision_encoder`).
    pub fn from_pixtral_json(root: &Value) -> Result<Option<Self>> {
        let Some(v) = root.get("vision_encoder").filter(|x| x.is_object()) else {
            return Ok(None);
        };
        let n = |k: &str| v.get(k).and_then(Value::as_u64).map(|x| x as usize).ok_or_else(|| anyhow!("vision_encoder: missing `{k}`"));
        let depth = n("num_hidden_layers")?;
        let hidden = n("hidden_size")?;
        let heads = n("num_attention_heads")?;
        let intermediate = n("intermediate_size")?;
        let patch = n("patch_size")?;
        let merge = v.get("spatial_merge_size").and_then(Value::as_u64).unwrap_or(1) as usize;
        let channels = v.get("num_channels").and_then(Value::as_u64).unwrap_or(3) as usize;
        let max_image_size = v.get("max_image_size").or_else(|| v.get("image_size")).and_then(Value::as_u64)
            .map(|x| x as usize).ok_or_else(|| anyhow!("vision_encoder: missing `image_size`"))?;
        let out_hidden = root.get("dim").or_else(|| root.pointer("/text_config/hidden_size")).or_else(|| root.get("hidden_size"))
            .and_then(Value::as_u64).map(|x| x as usize)
            .ok_or_else(|| anyhow!("vision_encoder: missing language model hidden dimension `dim`"))?;
        let mm_proj = v.get("mm_projector_id").and_then(Value::as_str).unwrap_or("");
        if merge > 1 && mm_proj != "patch_merge" {
            bail!("vision_encoder: spatial_merge_size {merge} requires mm_projector_id='patch_merge', got '{mm_proj}'");
        }
        if heads == 0 || hidden % heads != 0 || !matches!(hidden / heads, 64 | 72 | 128) {
            bail!("vision_encoder: unsupported head geometry hidden={hidden} heads={heads}");
        }
        if merge == 0 || patch == 0 || max_image_size < patch * merge {
            bail!("vision_encoder: invalid patch={patch}, merge={merge}, image_size={max_image_size}");
        }
        let eps = root.get("norm_eps").or_else(|| root.pointer("/text_config/rms_norm_eps"))
            .and_then(Value::as_f64).unwrap_or(1e-5) as f32;
        let theta = v.get("rope_theta").and_then(Value::as_f64).unwrap_or(10000.0) as f32;
        Ok(Some(Self {
            kind: VisionKind::Pixtral,
            depth,
            hidden,
            heads,
            intermediate,
            patch,
            temporal: 1,
            merge,
            channels,
            num_pos: 0,
            max_image_size,
            out_hidden,
            act_tanh: v.get("projector_gelu_tanh_approximate").and_then(Value::as_bool).unwrap_or(false),
            eps,
            theta,
            prefix: "vision_encoder.".into(),
            image_token_id: v.get("image_token_id").and_then(Value::as_i64).unwrap_or(-1),
            image_break_token_id: v.get("image_break_token_id").and_then(Value::as_i64).unwrap_or(-1),
            image_end_token_id: v.get("image_end_token_id").and_then(Value::as_i64).unwrap_or(-1),
            pre_projector_norm: v.get("add_pre_mm_projector_layer_norm").and_then(Value::as_bool).unwrap_or(false),
            adapter_bias: v.get("adapter_bias").and_then(Value::as_bool).unwrap_or(true),
        }))
    }

    /// None for a checkpoint without a vision tower.
    pub fn load(dir: &Path) -> Result<Option<Self>> {
        let config_path = dir.join("config.json");
        if config_path.is_file() {
            let root: Value = serde_json::from_str(&std::fs::read_to_string(&config_path).with_context(|| format!("reading {}", config_path.display()))?)?;
            if let Some(v) = root.get("vision_config") {
                let kind = v.get("model_type").and_then(Value::as_str).unwrap_or("");
                // Qwen3.5 / 3.6 / 3.8 (qwen3_5_vision) and Qwen4 / Qwen4-Exp (qwen4_moe_vision, qwen4_exp_vision, qwen4_vision)
                // carry the same tower: patch embedding of temporal pairs, learned position table, pre-norm ViT blocks, 2x2 patch merger
                if !(kind.starts_with("qwen3_5") || matches!(kind, "qwen4_exp_vision" | "qwen4_moe_vision" | "qwen4_vision")) {
                    bail!("vision tower of type '{kind}' is not supported (qwen3_5_vision, qwen4_moe_vision, qwen4_exp_vision)");
                }
                if v.get("deepstack_visual_indexes").and_then(Value::as_array).is_some_and(|a| !a.is_empty()) {
                    bail!("vision tower with deepstack features is not supported");
                }
                let n = |k: &str| v.get(k).and_then(Value::as_u64).map(|x| x as usize).ok_or_else(|| anyhow!("vision_config: missing `{k}`"));
                let act_tanh = match v.get("hidden_act").and_then(Value::as_str).unwrap_or("gelu_pytorch_tanh") {
                    "gelu_pytorch_tanh" | "gelu_tanh" | "gelu_new" => true,
                    "gelu" => false,
                    other => bail!("vision_config: activation '{other}' is not supported"),
                };
                let theta = v.pointer("/rope_parameters/rope_theta").and_then(Value::as_f64).unwrap_or(10000.0) as f32;
                let ckpt_prefix = if std::fs::read_dir(dir)?.filter_map(|e| e.ok()).any(|e| e.path().extension().is_some_and(|x| x == "safetensors")) {
                    // both layouts exist in the wild: "model.visual." (transformers 5) and "visual."
                    let c = Checkpoint::open(dir)?;
                    if c.tensors.contains_key("model.visual.patch_embed.proj.weight") { "model.visual." } else { "visual." }
                } else {
                    "model.visual."
                };
                return Ok(Some(Self {
                    kind: VisionKind::Qwen,
                    depth: n("depth")?,
                    hidden: n("hidden_size")?,
                    heads: n("num_heads")?,
                    intermediate: n("intermediate_size")?,
                    patch: n("patch_size")?,
                    temporal: n("temporal_patch_size")?,
                    merge: n("spatial_merge_size")?,
                    channels: n("in_channels").unwrap_or(3),
                    num_pos: n("num_position_embeddings")?,
                    max_image_size: 0,
                    out_hidden: n("out_hidden_size")?,
                    act_tanh,
                    eps: 1e-6,
                    theta,
                    prefix: ckpt_prefix.into(),
                    image_token_id: root.get("image_token_id").and_then(Value::as_i64).unwrap_or(-1),
                    image_break_token_id: -1,
                    image_end_token_id: -1,
                    pre_projector_norm: false,
                    adapter_bias: false,
                }));
            }
            if root.get("vision_encoder").is_some() {
                return Self::from_pixtral_json(&root);
            }
            return Ok(None);
        }
        let params_path = dir.join("params.json");
        if params_path.is_file() {
            let root: Value = serde_json::from_str(&std::fs::read_to_string(&params_path).with_context(|| format!("reading {}", params_path.display()))?)?;
            return Self::from_pixtral_json(&root);
        }
        Ok(None)
    }

    pub fn has_row_breaks(&self) -> bool {
        self.image_break_token_id >= 0 && self.image_end_token_id >= 0
    }

    pub fn uses_mrope(&self) -> bool {
        self.kind == VisionKind::Qwen
    }

    /// Values per patch row of the encoder's input.
    pub fn patch_dim(&self) -> usize {
        self.channels * self.temporal * self.patch * self.patch
    }

    /// Bytes of the tower's weights (BF16).
    pub fn weight_bytes(&self) -> usize {
        let (h, i) = (self.hidden, self.intermediate);
        match self.kind {
            VisionKind::Qwen => {
                let block = 3 * h * h + 3 * h + h * h + h + h * i + i + i * h + h + 4 * h;
                let merger = 2 * h + 4 * h * 4 * h + 4 * h + self.out_hidden * 4 * h + self.out_hidden;
                2 * (self.depth * block + merger + self.patch_dim() * h + h + self.num_pos * h)
            }
            VisionKind::Pixtral => {
                let block = 2 * h + 4 * h * h + 3 * h * i;
                let pre_norm = if self.pre_projector_norm { h } else { 0 };
                let merger = if self.merge > 1 { h * h * self.merge * self.merge } else { 0 };
                let adapter = self.out_hidden * h + self.out_hidden * self.out_hidden + if self.adapter_bias { 2 * self.out_hidden } else { 0 };
                2 * (self.patch_dim() * h + h + self.depth * block + pre_norm + merger + adapter)
            }
        }
    }
}

/// How the image processor sizes and normalizes (preprocessor_config.json / processor_config.json of the checkpoint, with
/// the request's `mm_processor_kwargs` on top).
#[derive(Clone, Debug)]
pub struct ImageSettings {
    pub kind: VisionKind,
    pub max_image_size: usize,
    pub min_pixels: u64,
    pub max_pixels: u64,
    pub patch: usize,
    pub merge: usize,
    pub temporal: usize,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub rescale: f64,
    pub do_resize: bool,
    pub do_rescale: bool,
    pub do_normalize: bool,
}

/// The processor fields a request or the server can override (vLLM's `mm_processor_kwargs`): `min_pixels` / `max_pixels`
/// and their aliases `size.shortest_edge` / `size.longest_edge`, `do_resize`, `do_rescale`, `do_normalize`,
/// `rescale_factor`, `image_mean`, `image_std`; also nested in `images_kwargs`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Overrides {
    pub min_pixels: Option<u64>,
    pub max_pixels: Option<u64>,
    pub do_resize: Option<bool>,
    pub do_rescale: Option<bool>,
    pub do_normalize: Option<bool>,
    pub rescale_factor: Option<f64>,
    pub mean: Option<[f32; 3]>,
    pub std: Option<[f32; 3]>,
}

impl Overrides {
    pub(crate) fn validate_native_patches(&self) -> std::result::Result<(), String> {
        if self.min_pixels.is_some() || self.do_rescale.is_some() || self.rescale_factor.is_some()
            || self.do_normalize.is_some() || self.mean.is_some() || self.std.is_some() {
            return Err("native patch Vision uses fixed RGB normalization and does not upscale to a minimum pixel count".into());
        }
        Ok(())
    }


    /// One scope of kwargs. As in vLLM's Qwen-VL processor info, `size` holds the edges as pixel counts, `min_pixels` /
    /// `max_pixels` are equivalent and win over them; a null value overrides nothing.
    fn level(v: &Value, what: &str) -> std::result::Result<Self, String> {
        let obj = v.as_object().ok_or_else(|| format!("{what} must be an object"))?;
        let pixels = |key: &str, edge: &str| -> std::result::Result<Option<u64>, String> {
            let direct = obj.get(key).filter(|x| !x.is_null());
            let size = obj.get("size").and_then(|s| s.get(edge)).filter(|x| !x.is_null());
            match direct.or(size) {
                None => Ok(None),
                Some(x) => match x.as_u64().filter(|&n| n > 0) {
                    Some(n) => Ok(Some(n)),
                    None => Err(format!("{what}.{key} must be a positive integer")),
                },
            }
        };
        let flag = |key: &str| -> std::result::Result<Option<bool>, String> {
            match obj.get(key).filter(|x| !x.is_null()) {
                None => Ok(None),
                Some(x) => x.as_bool().map(Some).ok_or_else(|| format!("{what}.{key} must be a boolean")),
            }
        };
        let triple = |key: &str| -> std::result::Result<Option<[f32; 3]>, String> {
            match obj.get(key).filter(|x| !x.is_null()) {
                None => Ok(None),
                Some(x) => {
                    let a: Vec<f32> = x.as_array().map(|a| a.iter().filter_map(Value::as_f64).map(|f| f as f32).collect()).unwrap_or_default();
                    <[f32; 3]>::try_from(a).map(Some).map_err(|_| format!("{what}.{key} must be a list of 3 numbers"))
                }
            }
        };
        Ok(Self {
            min_pixels: pixels("min_pixels", "shortest_edge")?,
            max_pixels: pixels("max_pixels", "longest_edge")?,
            do_resize: flag("do_resize")?,
            do_rescale: flag("do_rescale")?,
            do_normalize: flag("do_normalize")?,
            rescale_factor: obj.get("rescale_factor").and_then(Value::as_f64),
            mean: triple("image_mean")?,
            std: triple("image_std")?,
        })
    }

    /// A `mm_processor_kwargs` object: flat keys, with `images_kwargs` (the image scope) winning on conflicts.
    pub fn parse(v: &Value) -> std::result::Result<Self, String> {
        let flat = Self::level(v, "mm_processor_kwargs")?;
        match v.get("images_kwargs").filter(|x| !x.is_null()) {
            Some(nested) => Ok(flat.over(Self::level(nested, "mm_processor_kwargs.images_kwargs")?)),
            None => Ok(flat),
        }
    }

    /// `self` with the fields `hi` sets taken from `hi` (request over server over checkpoint).
    pub fn over(self, hi: Self) -> Self {
        Self {
            min_pixels: hi.min_pixels.or(self.min_pixels),
            max_pixels: hi.max_pixels.or(self.max_pixels),
            do_resize: hi.do_resize.or(self.do_resize),
            do_rescale: hi.do_rescale.or(self.do_rescale),
            do_normalize: hi.do_normalize.or(self.do_normalize),
            rescale_factor: hi.rescale_factor.or(self.rescale_factor),
            mean: hi.mean.or(self.mean),
            std: hi.std.or(self.std),
        }
    }
}

impl ImageSettings {
    /// The checkpoint's processor config: `size` edges (`shortest_edge` / `longest_edge`, pixel counts) or
    /// `min_pixels` / `max_pixels`, patch and merge sizes, mean and std. What the config leaves out takes the values of
    /// the Hugging Face Qwen2VLImageProcessor class (the processor's own defaults, as vLLM uses them).
    pub fn load(dir: &Path, cfg: &VisionConfig) -> Result<Self> {
        let read = |name: &str| -> Option<Value> { serde_json::from_str(&std::fs::read_to_string(dir.join(name)).ok()?).ok() };
        let j = read("preprocessor_config.json")
            .or_else(|| read("processor_config.json").and_then(|p| p.get("image_processor").cloned()))
            .unwrap_or(Value::Null);
        let size = j.get("size");
        let pick = |edge: &str, pixels: &str, default: u64| -> u64 {
            size.and_then(|s| s.get(edge)).and_then(Value::as_u64).or_else(|| j.get(pixels).and_then(Value::as_u64)).unwrap_or(default)
        };
        let arr3 = |key: &str, default: [f32; 3]| -> [f32; 3] {
            let a: Vec<f32> = j.get(key).and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_f64).map(|f| f as f32).collect()).unwrap_or_default();
            <[f32; 3]>::try_from(a).unwrap_or(default)
        };
        let us = |key: &str, d: usize| j.get(key).and_then(Value::as_u64).map(|x| x as usize).unwrap_or(d);
        let factor = (cfg.patch * cfg.merge) as u64;
        let (default_min, default_max) = match cfg.kind {
            VisionKind::Qwen => (56 * 56, 28 * 28 * 1280),
            VisionKind::Pixtral => (factor * factor, (cfg.max_image_size as u64).saturating_mul(cfg.max_image_size as u64)),
        };
        let s = Self {
            kind: cfg.kind,
            max_image_size: cfg.max_image_size,
            min_pixels: pick("shortest_edge", "min_pixels", default_min),
            max_pixels: pick("longest_edge", "max_pixels", default_max),
            patch: us("patch_size", cfg.patch),
            merge: us("merge_size", cfg.merge),
            temporal: us("temporal_patch_size", cfg.temporal),
            mean: arr3("image_mean", [0.481_454_66, 0.457_827_5, 0.408_210_73]),
            std: arr3("image_std", [0.268_629_54, 0.261_302_58, 0.275_777_11]),
            rescale: j.get("rescale_factor").and_then(Value::as_f64).unwrap_or(1.0 / 255.0),
            do_resize: j.get("do_resize").and_then(Value::as_bool).unwrap_or(true),
            do_rescale: j.get("do_rescale").and_then(Value::as_bool).unwrap_or(true),
            do_normalize: j.get("do_normalize").and_then(Value::as_bool).unwrap_or(true),
        };
        if s.patch != cfg.patch || s.merge != cfg.merge || s.temporal != cfg.temporal {
            bail!("the image processor's patch / merge / temporal sizes disagree with vision_config");
        }
        Ok(s)
    }

    pub fn apply(&self, o: &Overrides) -> Self {
        Self {
            min_pixels: o.min_pixels.unwrap_or(self.min_pixels),
            max_pixels: o.max_pixels.unwrap_or(self.max_pixels),
            do_resize: o.do_resize.unwrap_or(self.do_resize),
            do_rescale: o.do_rescale.unwrap_or(self.do_rescale),
            do_normalize: o.do_normalize.unwrap_or(self.do_normalize),
            rescale: o.rescale_factor.unwrap_or(self.rescale),
            mean: o.mean.unwrap_or(self.mean),
            std: o.std.unwrap_or(self.std),
            ..self.clone()
        }
    }

    /// The size an image of `w` x `h` is resized to: `smart_resize` for Qwen, or longest-edge cap + ceil-to-grid for Pixtral.
    pub fn target_size(&self, w: usize, h: usize) -> std::result::Result<(usize, usize), String> {
        let factor = self.patch.checked_mul(self.merge).filter(|&n| n > 0).ok_or("invalid image patch size")?;
        if w == 0 || h == 0 {
            return Err("the image is empty".into());
        }
        if !self.do_resize {
            if h % factor != 0 || w % factor != 0 {
                return Err(format!("with do_resize false the image size {w}x{h} must be a multiple of {factor}"));
            }
            return Ok((h, w));
        }
        if self.max_pixels < (factor as u64).saturating_mul(factor as u64) {
            return Err("max_pixels is smaller than one merged patch".into());
        }
        if self.kind == VisionKind::Pixtral {
            let max_edge = self.max_image_size.max(factor);
            let ratio = (w as f64 / max_edge as f64).max(h as f64 / max_edge as f64);
            let (mut sw, mut sh) = if ratio > 1.0 {
                (((w as f64 / ratio).floor() as usize).max(1), ((h as f64 / ratio).floor() as usize).max(1))
            } else {
                (w, h)
            };
            let mut th = sh.div_ceil(factor) * factor;
            let mut tw = sw.div_ceil(factor) * factor;
            if (th as u64).saturating_mul(tw as u64) > self.max_pixels {
                let beta = ((sh as f64 * sw as f64) / self.max_pixels as f64).sqrt().max(1.0);
                sh = ((sh as f64 / beta).floor() as usize).max(1);
                sw = ((sw as f64 / beta).floor() as usize).max(1);
                th = factor.max((sh / factor) * factor);
                tw = factor.max((sw / factor) * factor);
            }
            if (th as u64).saturating_mul(tw as u64) > MAX_DECODE_PIXELS {
                return Err("resized image exceeds the maximum pixel count".into());
            }
            return Ok((th, tw));
        }
        if w.max(h) as f64 / w.min(h) as f64 > 200.0 {
            return Err(format!("absolute aspect ratio must be smaller than 200, got {}", w.max(h) as f64 / w.min(h) as f64));
        }
        let f = factor as f64;
        let (hf, wf) = (h as f64, w as f64);
        let mut hb = ((hf / f).round_ties_even() * f) as u64;
        let mut wb = ((wf / f).round_ties_even() * f) as u64;
        if hb.saturating_mul(wb) > self.max_pixels {
            let beta = (hf * wf / self.max_pixels as f64).sqrt();
            hb = factor.max(((hf / beta / f).floor() * f) as usize) as u64;
            wb = factor.max(((wf / beta / f).floor() * f) as usize) as u64;
        } else if hb.saturating_mul(wb) < self.min_pixels || hb == 0 || wb == 0 {
            let beta = (self.min_pixels as f64 / (hf * wf)).sqrt();
            hb = ((hf * beta / f).ceil() * f) as u64;
            wb = ((wf * beta / f).ceil() * f) as u64;
        }
        if hb.saturating_mul(wb) > MAX_DECODE_PIXELS {
            return Err("resized image exceeds the maximum pixel count".into());
        }
        Ok((hb as usize, wb as usize))
    }

    /// Merged tokens (rows of the encoder's output) of an image of `w` x `h`: (grid_h, grid_w) of the merged grid.
    pub fn merged_grid(&self, w: usize, h: usize) -> std::result::Result<(usize, usize), String> {
        let (th, tw) = self.target_size(w, h)?;
        Ok((th / self.patch / self.merge, tw / self.patch / self.merge))
    }
}

// image processor

/// A decoded image: RGB8, rows top to bottom.
pub struct RgbImage {
    pub w: usize,
    pub h: usize,
    pub data: Vec<u8>,
}

impl RgbImage {
    pub(crate) fn limit_pixels(self, limit: u64) -> Self {
        let pixels = self.w as u64 * self.h as u64;
        if pixels <= limit || limit == 0 {
            return self;
        }
        let scale = (limit as f64 / pixels as f64).sqrt();
        let w = ((self.w as f64 * scale) as usize).max(1).min(limit as usize);
        let h = ((self.h as f64 * scale) as usize).max(1).min(limit as usize / w);
        Self { data: resize_bicubic(&self, w, h), w, h }
    }
}

/// vLLM's VLLM_MAX_IMAGE_PIXELS: the largest decoded image.
pub const MAX_DECODE_PIXELS: u64 = 178_956_970;

/// Decode PNG, JPEG, GIF (first frame), WebP or BMP. Transparency is composited over white (vLLM's default
/// `rgba_background_color`).
pub fn decode_image(bytes: &[u8]) -> std::result::Result<RgbImage, String> {
    decode_rgb(bytes, MAX_DECODE_PIXELS, |_, _| 255)
}

pub(crate) fn decode_rgb(bytes: &[u8], max_pixels: u64, background: impl Fn(usize, usize) -> u32) -> std::result::Result<RgbImage, String> {
    let open = || image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format().map_err(|e| format!("cannot read the image: {e}"));
    let (w, h) = open()?.into_dimensions().map_err(|e| format!("cannot decode the image: {e}"))?;
    if w == 0 || h == 0 || u64::from(w) * u64::from(h) > max_pixels {
        return Err(format!("image dimensions {w}x{h} are invalid for a maximum of {max_pixels} pixels"));
    }
    let decoded = open()?.decode().map_err(|e| format!("cannot decode the image: {e}"))?;
    if !decoded.color().has_alpha() {
        return Ok(RgbImage { w: w as usize, h: h as usize, data: decoded.into_rgb8().into_raw() });
    }
    let rgba = decoded.into_rgba8();
    let mut data = Vec::with_capacity(rgba.len() / 4 * 3);
    for (i, px) in rgba.as_raw().chunks_exact(4).enumerate() {
        let a = u32::from(px[3]);
        if a == 255 {
            data.extend_from_slice(&px[..3]);
        } else {
            let bg = background(i / w as usize, i % w as usize);
            data.extend(px[..3].iter().map(|&c| ((u32::from(c) * a + bg * (255 - a) + 127) / 255) as u8));
        }
    }
    Ok(RgbImage { w: w as usize, h: h as usize, data })
}

/// Taps of one output sample per axis: first input index and normalized weights (Pillow's / torch's antialiased bicubic,
/// a = -0.5, support widened by the shrink factor).
fn axis_taps(input: usize, output: usize) -> Vec<(usize, Vec<f32>)> {
    let scale = input as f64 / output as f64;
    let filter_scale = scale.max(1.0);
    let support = 2.0 * filter_scale;
    let cubic = |x: f64| {
        let a = -0.5;
        let x = x.abs();
        if x < 1.0 {
            ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
        } else if x < 2.0 {
            (((x - 5.0) * x + 8.0) * x - 4.0) * a
        } else {
            0.0
        }
    };
    (0..output)
        .map(|o| {
            let center = (o as f64 + 0.5) * scale;
            let lo = ((center - support + 0.5) as i64).max(0) as usize;
            let hi = (((center + support + 0.5) as i64).max(0) as usize).min(input);
            let mut w: Vec<f64> = (lo..hi).map(|i| cubic((i as f64 - center + 0.5) / filter_scale)).collect();
            let total: f64 = w.iter().sum();
            if total != 0.0 {
                w.iter_mut().for_each(|x| *x /= total);
            }
            (lo, w.into_iter().map(|x| x as f32).collect())
        })
        .collect()
}

/// Resize RGB8 with the antialiased bicubic of the HF fast image processor (torchvision resize of a uint8 tensor: float
/// separable filter, rounded to the nearest integer).
fn resize_bicubic(src: &RgbImage, dw: usize, dh: usize) -> Vec<u8> {
    if src.w == dw && src.h == dh {
        return src.data.clone();
    }
    let (tx, ty) = (axis_taps(src.w, dw), axis_taps(src.h, dh));
    // horizontal pass: [h][dw][3] in f32
    let mut mid = vec![0f32; src.h * dw * 3];
    for y in 0..src.h {
        let row = &src.data[y * src.w * 3..(y + 1) * src.w * 3];
        for (x, (lo, w)) in tx.iter().enumerate() {
            let mut acc = [0f32; 3];
            for (k, &wk) in w.iter().enumerate() {
                let p = (lo + k) * 3;
                acc[0] += f32::from(row[p]) * wk;
                acc[1] += f32::from(row[p + 1]) * wk;
                acc[2] += f32::from(row[p + 2]) * wk;
            }
            mid[(y * dw + x) * 3..(y * dw + x) * 3 + 3].copy_from_slice(&acc);
        }
    }
    let mut out = vec![0u8; dh * dw * 3];
    let stride = dw * 3;
    let mut acc = vec![0.0; stride];
    for (dst, (lo, weights)) in out.chunks_exact_mut(stride).zip(ty) {
        acc.fill(0.0);
        for (row, wk) in mid[lo * stride..].chunks_exact(stride).zip(weights) {
            for (a, &v) in acc.iter_mut().zip(row) {
                *a += v * wk;
            }
        }
        for (v, &a) in dst.iter_mut().zip(&acc) {
            *v = a.round_ties_even().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

fn to_bf16(f: f32) -> u16 {
    let u = f.to_bits();
    if u & 0x7fff_ffff > 0x7f80_0000 {
        return ((u >> 16) | 0x40) as u16;
    }
    ((u + 0x7fff + ((u >> 16) & 1)) >> 16) as u16
}

/// The encoder's input of one image.
pub struct Patches {
    /// [grid_h * grid_w, channels * temporal * patch * patch] bf16, normalized; patches in spatial-merge order (each
    /// merge x merge window of the grid consecutive); every row is laid out [channel][temporal][y][x] with the still
    /// image repeated over the temporal patch
    pub pixels: Vec<u16>,
    pub grid_h: usize,
    pub grid_w: usize,
}

impl Patches {
    pub fn tokens(&self, merge: usize) -> usize {
        self.grid_h * self.grid_w / (merge * merge)
    }
}

/// Resize, rescale, normalize and patchify one image (HF Qwen2VLImageProcessor).
pub fn preprocess(img: &RgbImage, s: &ImageSettings) -> std::result::Result<Patches, String> {
    let (th, tw) = s.target_size(img.w, img.h)?;
    let px = if (img.h, img.w) == (th, tw) {
        std::borrow::Cow::Borrowed(img.data.as_slice())
    } else {
        std::borrow::Cow::Owned(resize_bicubic(img, tw, th))
    };
    let (p, m, t) = (s.patch, s.merge, s.temporal);
    let (gh, gw) = (th / p, tw / p);
    // x -> (x * rescale - mean) / std with rescale and mean fused as torchvision's fast path does:
    // (x - mean / rescale) / (std / rescale)
    let (rescale, mean, std) = (s.rescale, s.mean, s.std);
    let (m_f, s_f): ([f32; 3], [f32; 3]) = if s.do_rescale && s.do_normalize {
        let r = 1.0 / rescale;
        ([0, 1, 2].map(|c| (f64::from(mean[c]) * r) as f32), [0, 1, 2].map(|c| (f64::from(std[c]) * r) as f32))
    } else if s.do_normalize {
        (mean, std)
    } else {
        ([0.0; 3], [1.0; 3])
    };
    let rescale_only = s.do_rescale && !s.do_normalize;
    let norm = |v: u8, c: usize| -> f32 {
        if rescale_only { (f64::from(v) * rescale) as f32 } else { (f32::from(v) - m_f[c]) / s_f[c] }
    };
    if s.do_rescale && (!rescale.is_finite() || rescale <= 0.0) || s.do_normalize
        && (!mean.iter().all(|v| v.is_finite()) || !std.iter().all(|v| v.is_finite() && *v > 0.0))
    {
        return Err("invalid image rescale factor, mean or standard deviation".into());
    }
    let table: [[u16; 256]; 3] = std::array::from_fn(|c| std::array::from_fn(|v| to_bf16(norm(v as u8, c))));
    let dim = s.temporal * p * p * 3;
    let mut out = vec![0u16; gh * gw * dim];
    let bw = gw / m;
    for i in 0..gh * gw {
        let (row, col) = match s.kind {
            VisionKind::Qwen => {
                let (blk, j) = (i / (m * m), i % (m * m));
                ((blk / bw) * m + j / m, (blk % bw) * m + j % m)
            }
            VisionKind::Pixtral => (i / gw, i % gw),
        };
        let dst = &mut out[i * dim..(i + 1) * dim];
        for c in 0..3 {
            for y in 0..p {
                for x in 0..p {
                    let v = table[c][px[((row * p + y) * tw + col * p + x) * 3 + c] as usize];
                    for tt in 0..t {
                        dst[((c * t + tt) * p + y) * p + x] = v;
                    }
                }
            }
        }
    }
    Ok(Patches { pixels: out, grid_h: gh, grid_w: gw })
}

// weights

fn tensor<'a>(ckpt: &'a Checkpoint, name: &str, numel: usize) -> Result<(&'a TensorInfo, &'a [u8])> {
    let info = ckpt.info(name)?;
    if info.dtype != Dtype::Bf16 {
        bail!("{name}: the vision tower needs BF16 weights");
    }
    if info.numel() != numel {
        bail!("{name}: {} values, expected {numel}", info.numel());
    }
    let b = ckpt.bytes(name)?;
    if b.as_ptr() as usize % 2 != 0 {
        bail!("{name}: tensor data is not 2-byte aligned");
    }
    Ok((info, b))
}

/// Tensor names of one block and the merger: (name, values) in a fixed order.
struct Names {
    patch_w: String,
    patch_b: String,
    pos: String,
    blocks: Vec<[String; 12]>,
    merger: [String; 6],
}

impl Names {
    fn new(c: &VisionConfig) -> Self {
        let p = &c.prefix;
        let blocks = (0..c.depth)
            .map(|i| {
                [
                    "norm1.weight", "norm1.bias", "attn.qkv.weight", "attn.qkv.bias", "attn.proj.weight", "attn.proj.bias",
                    "norm2.weight", "norm2.bias", "mlp.linear_fc1.weight", "mlp.linear_fc1.bias", "mlp.linear_fc2.weight",
                    "mlp.linear_fc2.bias",
                ]
                .map(|n| format!("{p}blocks.{i}.{n}"))
            })
            .collect();
        let merger = ["norm.weight", "norm.bias", "linear_fc1.weight", "linear_fc1.bias", "linear_fc2.weight", "linear_fc2.bias"].map(|n| format!("{p}merger.{n}"));
        Self { patch_w: format!("{p}patch_embed.proj.weight"), patch_b: format!("{p}patch_embed.proj.bias"), pos: format!("{p}pos_embed.weight"), blocks, merger }
    }

    /// Element counts of the block tensors (same order as `blocks`) and of the merger's.
    fn block_numel(c: &VisionConfig) -> [usize; 12] {
        let (h, i) = (c.hidden, c.intermediate);
        [h, h, 3 * h * h, 3 * h, h * h, h, h, h, i * h, i, h * i, h]
    }

    fn merger_numel(c: &VisionConfig) -> [usize; 6] {
        let m = c.hidden * c.merge * c.merge;
        [c.hidden, c.hidden, m * m, m, c.out_hidden * m, c.out_hidden]
    }
}

// GPU encoder

struct QwenGpuLayer {
    w: [DevBuf; 12],
}

struct QwenGpuWeights {
    patch_w: DevBuf,
    patch_b: DevBuf,
    pos: DevBuf,
    layers: Vec<QwenGpuLayer>,
    merger: [DevBuf; 6],
}

struct PixtralGpuLayer {
    n1_w: DevBuf,
    qkv_w: DevBuf,
    wo_w: DevBuf,
    n2_w: DevBuf,
    w13_w: DevBuf,
    w2_w: DevBuf,
}

struct PixtralGpuWeights {
    patch_w: DevBuf,
    ln_pre_w: DevBuf,
    layers: Vec<PixtralGpuLayer>,
    pre_proj_norm_w: Option<DevBuf>,
    merging_w: Option<DevBuf>,
    w_in_w: DevBuf,
    w_in_b: Option<DevBuf>,
    w_out_w: DevBuf,
    w_out_b: Option<DevBuf>,
}

enum GpuWeights {
    Qwen(QwenGpuWeights),
    Pixtral(PixtralGpuWeights),
}

/// The tower on one GPU: BF16 weights resident, activations allocated per image.
pub struct GpuEncoder {
    cfg: VisionConfig,
    device: i32,
    weights: GpuWeights,
    gemm: *mut sys::blz_gemm,
    stream: Stream,
    /// activation bytes of the last image
    pub scratch_bytes: std::cell::Cell<usize>,
    /// activation buffers kept between images (a cudaFree per image would wait for the whole device, the language model's
    /// kernels included); a big image's are released after it
    work: std::cell::RefCell<Option<Work>>,
}

/// Activation buffers for up to `cap` patches.
struct Work {
    cap: usize,
    x: DevBuf,
    xn: DevBuf,
    /// 4 * cap * h (q, k, v, o in attention; also SwiGLU act / unfolded patches in Pixtral when sized >= cap * inter)
    aux: DevBuf,
    big: DevBuf,
    out: DevBuf,
}

/// Largest image (patches) whose buffers stay allocated.
const KEEP_PATCHES: usize = 8192;

// SAFETY: used only behind the Vision mutex; the raw cuBLAS handle is not tied to a thread.
unsafe impl Send for GpuEncoder {}

impl GpuEncoder {
    pub fn load(ckpt: &Checkpoint, cfg: &VisionConfig, device: i32) -> Result<Self> {
        gpu::set_device(device)?;
        let up = |name: &str, numel: usize| -> Result<DevBuf> { DevBuf::from_slice::<u8>(tensor(ckpt, name, numel)?.1) };
        let stack = |parts: &[(&str, usize)]| -> Result<DevBuf> {
            let total: usize = parts.iter().map(|&(_, n)| n * 2).sum();
            let buf = DevBuf::new(total)?;
            let mut off = 0;
            for &(name, numel) in parts {
                let bytes = tensor(ckpt, name, numel)?.1;
                buf.upload_at(off, bytes)?;
                off += bytes.len();
            }
            Ok(buf)
        };
        let (h, i, k) = (cfg.hidden, cfg.intermediate, cfg.patch_dim());
        let weights = match cfg.kind {
            VisionKind::Qwen => {
                let names = Names::new(cfg);
                let patch_w = up(&names.patch_w, h * k)?;
                let patch_b = up(&names.patch_b, h)?;
                let pos = up(&names.pos, cfg.num_pos * h)?;
                let numel = Names::block_numel(cfg);
                let mut layers = Vec::with_capacity(cfg.depth);
                for b in &names.blocks {
                    let w = std::array::from_fn::<_, 12, _>(|j| up(&b[j], numel[j]));
                    let mut it = Vec::with_capacity(12);
                    for x in w {
                        it.push(x?);
                    }
                    layers.push(QwenGpuLayer { w: it.try_into().map_err(|_| anyhow!("block tensors"))? });
                }
                let mn = Names::merger_numel(cfg);
                let mut m = Vec::with_capacity(6);
                for j in 0..6 {
                    m.push(up(&names.merger[j], mn[j])?);
                }
                GpuWeights::Qwen(QwenGpuWeights {
                    patch_w,
                    patch_b,
                    pos,
                    layers,
                    merger: m.try_into().map_err(|_| anyhow!("merger tensors"))?,
                })
            }
            VisionKind::Pixtral => {
                let p = &cfg.prefix;
                let patch_w = up(&format!("{p}patch_conv.weight"), h * k)?;
                let ln_pre_w = up(&format!("{p}ln_pre.weight"), h)?;
                let mut layers = Vec::with_capacity(cfg.depth);
                for l in 0..cfg.depth {
                    let lp = format!("{p}transformer.layers.{l}");
                    let wq = format!("{lp}.attention.wq.weight");
                    let wk = format!("{lp}.attention.wk.weight");
                    let wv = format!("{lp}.attention.wv.weight");
                    let w1 = format!("{lp}.feed_forward.w1.weight");
                    let w3 = format!("{lp}.feed_forward.w3.weight");
                    layers.push(PixtralGpuLayer {
                        n1_w: up(&format!("{lp}.attention_norm.weight"), h)?,
                        qkv_w: stack(&[(&wq, h * h), (&wk, h * h), (&wv, h * h)])?,
                        wo_w: up(&format!("{lp}.attention.wo.weight"), h * h)?,
                        n2_w: up(&format!("{lp}.ffn_norm.weight"), h)?,
                        w13_w: stack(&[(&w1, i * h), (&w3, i * h)])?,
                        w2_w: up(&format!("{lp}.feed_forward.w2.weight"), h * i)?,
                    });
                }
                let pre_proj_norm_w = if cfg.pre_projector_norm {
                    Some(up("pre_mm_projector_norm.weight", h)?)
                } else {
                    None
                };
                let merging_w = if cfg.merge > 1 {
                    Some(up("patch_merger.merging_layer.weight", h * h * cfg.merge * cfg.merge)?)
                } else {
                    None
                };
                let w_in_w = up("vision_language_adapter.w_in.weight", cfg.out_hidden * h)?;
                let w_in_b = if cfg.adapter_bias { Some(up("vision_language_adapter.w_in.bias", cfg.out_hidden)?) } else { None };
                let w_out_w = up("vision_language_adapter.w_out.weight", cfg.out_hidden * cfg.out_hidden)?;
                let w_out_b = if cfg.adapter_bias { Some(up("vision_language_adapter.w_out.bias", cfg.out_hidden)?) } else { None };
                GpuWeights::Pixtral(PixtralGpuWeights {
                    patch_w,
                    ln_pre_w,
                    layers,
                    pre_proj_norm_w,
                    merging_w,
                    w_in_w,
                    w_in_b,
                    w_out_w,
                    w_out_b,
                })
            }
        };
        let mut gemm = std::ptr::null_mut();
        if unsafe { sys::blz_gemm_create(&mut gemm) } != 0 {
            bail!("cuBLAS handle for the vision tower");
        }
        gpu::synchronize()?;
        Ok(Self {
            cfg: cfg.clone(),
            device,
            weights,
            gemm,
            stream: Stream::new()?,
            scratch_bytes: std::cell::Cell::new(0),
            work: Default::default(),
        })
    }

    fn aux_cols(cfg: &VisionConfig) -> usize {
        match cfg.kind {
            VisionKind::Qwen => 4 * cfg.hidden,
            VisionKind::Pixtral => (4 * cfg.hidden).max(cfg.intermediate),
        }
    }

    fn big_cols(cfg: &VisionConfig) -> usize {
        match cfg.kind {
            VisionKind::Qwen => (3 * cfg.hidden).max(cfg.intermediate).max(cfg.patch_dim()),
            VisionKind::Pixtral => (3 * cfg.hidden).max(2 * cfg.intermediate).max(cfg.patch_dim()).max(cfg.out_hidden),
        }
    }

    /// Allocated activation bytes for `n` patches, including the workspace's minimum capacity.
    pub fn scratch_for(cfg: &VisionConfig, n: usize) -> usize {
        let cap = n.max(1024);
        cap * (2 * cfg.hidden + Self::aux_cols(cfg) + Self::big_cols(cfg)) * 2
            + cap / (cfg.merge * cfg.merge) * cfg.out_hidden * 2
    }

    pub fn encode(&self, px: &[u16], gh: usize, gw: usize) -> Result<Vec<u16>> {
        self.encode_stages(px, gh, gw, None)
    }

    /// `stages`: receives the activations after the position embedding / ln_pre, the first block and the last block (bf16, debugging).
    pub fn encode_stages(&self, px: &[u16], gh: usize, gw: usize, stages: Option<&mut Vec<Vec<u16>>>) -> Result<Vec<u16>> {
        Ok(self.encode_batch(&[(px, gh, gw)], stages)?.pop().unwrap())
    }

    /// Images in one pass of the tower: their patches one after the other, every row operation (GEMMs, norms, MLP,
    /// merger) over all of them at once, the position embedding, rotary and attention per image on its rows.
    pub fn encode_batch(&self, items: &[(&[u16], usize, usize)], mut stages: Option<&mut Vec<Vec<u16>>>) -> Result<Vec<Vec<u16>>> {
        let c = &self.cfg;
        gpu::set_device(self.device)?;
        let (h, i) = (c.hidden, c.intermediate);
        let mm = c.merge * c.merge;
        let mut rows = Vec::with_capacity(items.len());
        let mut n = 0;
        for &(px, gh, gw) in items {
            let ni = gh * gw;
            if px.len() != ni * c.patch_dim() || ni % mm != 0 || gh % c.merge != 0 || gw % c.merge != 0 {
                bail!("{} pixel values for {gh}x{gw} patches", px.len());
            }
            rows.push((n, ni, gh, gw));
            n += ni;
        }
        let need = Self::scratch_for(c, n);
        self.scratch_bytes.set(need);
        let s = self.stream.0;
        let nm = n / mm;
        let mh = h * mm;
        let mut slot = self.work.borrow_mut();
        if slot.as_ref().is_none_or(|w| w.cap < n) {
            *slot = None;
            let free = gpu::mem_info()?.0;
            if free < need + (64 << 20) {
                bail!("not enough free VRAM for {n} patches: {:.0} MiB needed, {:.0} MiB free", need as f64 / 1048576.0, free as f64 / 1048576.0);
            }
            let b = |elems: usize| DevBuf::new(elems * 2);
            let cap = n.max(1024);
            *slot = Some(Work {
                cap,
                x: b(cap * h)?,
                xn: b(cap * h)?,
                aux: b(cap * Self::aux_cols(c))?,
                big: b(cap * Self::big_cols(c))?,
                out: b(cap / mm * c.out_hidden)?,
            });
        }
        let w_ = slot.as_ref().unwrap();
        let (x, xn, aux, big, out) = (&w_.x, &w_.xn, &w_.aux, &w_.big, &w_.out);
        let cap = w_.cap;
        let q_at = |r0: usize| aux.at::<u16>(r0 * h);
        let k_at = |r0: usize| aux.at::<u16>((cap + r0) * h);
        let v_at = |r0: usize| aux.at::<u16>((2 * cap + r0) * h);
        let o_at = |r0: usize| aux.at::<u16>((3 * cap + r0) * h);
        for (&(px, ..), &(r0, ..)) in items.iter().zip(&rows) {
            big.upload_at(r0 * c.patch_dim() * 2, px)?;
        }
        let g = |a: *const u16, lda: usize, w: &DevBuf, dst: *mut u16, ldo: usize, m: usize, nn: usize, kk: usize| -> Result<()> {
            check(unsafe { sys::blz_gemm_bf16(self.gemm, a, lda as i64, w.ptr(), dst, ldo as i64, m as i32, nn as i32, kk as i32, s) }, "vision gemm")
        };
        let snap = |x: &DevBuf, stages: &mut Option<&mut Vec<Vec<u16>>>| -> Result<()> {
            if let Some(st) = stages.as_deref_mut() {
                self.stream.sync()?;
                st.push(x.download::<u16>(n * h)?);
            }
            Ok(())
        };
        let hd = h / c.heads;
        match &self.weights {
            GpuWeights::Qwen(qw) => {
                g(big.ptr(), c.patch_dim(), &qw.patch_w, x.ptr(), h, n, h, c.patch_dim())?;
                for &(r0, _, gh, gw) in &rows {
                    check(
                        unsafe {
                            sys::blz_vis_embed_pos(x.at::<u16>(r0 * h), qw.patch_b.ptr(), qw.pos.ptr(), (c.num_pos as f64).sqrt() as i32, gh as i32,
                                                   gw as i32, c.merge as i32, h as i32, s)
                        },
                        "vision pos embed",
                    )?;
                }
                snap(x, &mut stages)?;
                for (li, l) in qw.layers.iter().enumerate() {
                    let w = &l.w;
                    check(unsafe { sys::blz_vis_layernorm(x.ptr(), w[0].ptr(), w[1].ptr(), c.eps, n as i32, h as i32, xn.ptr(), s) }, "vision ln1")?;
                    g(xn.ptr(), h, &w[2], big.ptr(), 3 * h, n, 3 * h, h)?;
                    for &(r0, ni, gh, gw) in &rows {
                        check(
                            unsafe {
                                sys::blz_vis_qkv_rope(big.at::<u16>(r0 * 3 * h), w[3].ptr(), gh as i32, gw as i32, c.merge as i32, c.heads as i32, hd as i32,
                                                      c.theta, q_at(r0), k_at(r0), v_at(r0), s)
                            },
                            "vision qkv",
                        )?;
                        check(
                            unsafe {
                                sys::blz_vis_attention(q_at(r0), k_at(r0), v_at(r0), ni as i32, c.heads as i32, hd as i32,
                                                       o_at(r0), s)
                            },
                            "vision attention",
                        )?;
                    }
                    g(o_at(0), h, &w[4], xn.ptr(), h, n, h, h)?;
                    check(unsafe { sys::blz_vis_bias_residual(xn.ptr(), w[5].ptr(), x.ptr(), n as i32, h as i32, x.ptr(), s) }, "vision proj residual")?;
                    check(unsafe { sys::blz_vis_layernorm(x.ptr(), w[6].ptr(), w[7].ptr(), c.eps, n as i32, h as i32, xn.ptr(), s) }, "vision ln2")?;
                    g(xn.ptr(), h, &w[8], big.ptr(), i, n, i, h)?;
                    check(unsafe { sys::blz_vis_bias_act(big.ptr(), w[9].ptr(), n as i32, i as i32, if c.act_tanh { 1 } else { 2 }, s) }, "vision gelu")?;
                    g(big.ptr(), i, &w[10], xn.ptr(), h, n, h, i)?;
                    check(unsafe { sys::blz_vis_bias_residual(xn.ptr(), w[11].ptr(), x.ptr(), n as i32, h as i32, x.ptr(), s) }, "vision mlp residual")?;
                    if li == 0 || li + 1 == qw.layers.len() {
                        snap(x, &mut stages)?;
                    }
                }
                let m = &qw.merger;
                check(unsafe { sys::blz_vis_layernorm(x.ptr(), m[0].ptr(), m[1].ptr(), c.eps, n as i32, h as i32, xn.ptr(), s) }, "vision merger norm")?;
                g(xn.ptr(), mh, &m[2], big.ptr(), mh, nm, mh, mh)?;
                check(unsafe { sys::blz_vis_bias_act(big.ptr(), m[3].ptr(), nm as i32, mh as i32, 2, s) }, "vision merger gelu")?;
                g(big.ptr(), mh, &m[4], out.ptr(), c.out_hidden, nm, c.out_hidden, mh)?;
                check(unsafe { sys::blz_vis_bias_act(out.ptr(), m[5].ptr(), nm as i32, c.out_hidden as i32, 0, s) }, "vision merger bias")?;
            }
            GpuWeights::Pixtral(pw) => {
                g(big.ptr(), c.patch_dim(), &pw.patch_w, xn.ptr(), h, n, h, c.patch_dim())?;
                check(unsafe { sys::blz_rmsnorm(xn.ptr(), std::ptr::null_mut(), pw.ln_pre_w.ptr(), c.eps, n as i32, h as i32, 0, x.ptr(), s) }, "pixtral ln_pre")?;
                snap(x, &mut stages)?;
                for (li, l) in pw.layers.iter().enumerate() {
                    check(unsafe { sys::blz_rmsnorm(x.ptr(), std::ptr::null_mut(), l.n1_w.ptr(), c.eps, n as i32, h as i32, 0, xn.ptr(), s) }, "pixtral attn norm")?;
                    g(xn.ptr(), h, &l.qkv_w, big.ptr(), 3 * h, n, 3 * h, h)?;
                    for &(r0, ni, gh, gw) in &rows {
                        check(
                            unsafe {
                                sys::blz_vis_pixtral_qkv_rope(big.at::<u16>(r0 * 3 * h), gh as i32, gw as i32, c.heads as i32, hd as i32,
                                                              c.theta, q_at(r0), k_at(r0), v_at(r0), s)
                            },
                            "pixtral qkv rope",
                        )?;
                        check(
                            unsafe { sys::blz_vis_attention(q_at(r0), k_at(r0), v_at(r0), ni as i32, c.heads as i32, hd as i32, o_at(r0), s) },
                            "pixtral attention",
                        )?;
                    }
                    g(o_at(0), h, &l.wo_w, xn.ptr(), h, n, h, h)?;
                    check(unsafe { sys::blz_add(x.ptr(), xn.ptr(), (n * h) as i64, x.ptr(), s) }, "pixtral attn residual")?;
                    check(unsafe { sys::blz_rmsnorm(x.ptr(), std::ptr::null_mut(), l.n2_w.ptr(), c.eps, n as i32, h as i32, 0, xn.ptr(), s) }, "pixtral ffn norm")?;
                    g(xn.ptr(), h, &l.w13_w, big.ptr(), 2 * i, n, 2 * i, h)?;
                    check(unsafe { sys::blz_silu_mul(big.ptr(), (2 * i) as i64, big.at::<u16>(i), (2 * i) as i64, n as i32, i as i32, aux.ptr(), s) }, "pixtral swiglu")?;
                    g(aux.ptr(), i, &l.w2_w, xn.ptr(), h, n, h, i)?;
                    check(unsafe { sys::blz_add(x.ptr(), xn.ptr(), (n * h) as i64, x.ptr(), s) }, "pixtral mlp residual")?;
                    if li == 0 || li + 1 == pw.layers.len() {
                        snap(x, &mut stages)?;
                    }
                }
                let feat: *const u16 = if let Some(norm) = &pw.pre_proj_norm_w {
                    check(unsafe { sys::blz_rmsnorm(x.ptr(), std::ptr::null_mut(), norm.ptr(), c.eps, n as i32, h as i32, 0, xn.ptr(), s) }, "pixtral pre_proj_norm")?;
                    xn.ptr()
                } else {
                    x.ptr()
                };
                let merged: *const u16 = if let Some(mw) = &pw.merging_w {
                    for &(r0, _, gh, gw) in &rows {
                        check(
                            unsafe { sys::blz_vis_pixtral_merge(feat.add(r0 * h), gh as i32, gw as i32, c.merge as i32, h as i32, aux.at::<u16>((r0 / mm) * mh), s) },
                            "pixtral patch merge",
                        )?;
                    }
                    g(aux.ptr(), mh, mw, x.ptr(), h, nm, h, mh)?;
                    x.ptr()
                } else {
                    feat
                };
                g(merged, h, &pw.w_in_w, big.ptr(), c.out_hidden, nm, c.out_hidden, h)?;
                check(
                    unsafe {
                        sys::blz_vis_bias_act(big.ptr(), pw.w_in_b.as_ref().map_or(std::ptr::null(), |b| b.ptr::<u16>().cast_const()), nm as i32, c.out_hidden as i32, if c.act_tanh { 1 } else { 2 }, s)
                    },
                    "pixtral adapter gelu",
                )?;
                g(big.ptr(), c.out_hidden, &pw.w_out_w, out.ptr(), c.out_hidden, nm, c.out_hidden, c.out_hidden)?;
                if let Some(b) = &pw.w_out_b {
                    check(unsafe { sys::blz_vis_bias_act(out.ptr(), b.ptr(), nm as i32, c.out_hidden as i32, 0, s) }, "pixtral adapter bias")?;
                }
            }
        }
        self.stream.sync()?;
        let all = out.download::<u16>(nm * c.out_hidden)?;
        if n > KEEP_PATCHES {
            *slot = None;
        }
        Ok(rows.iter().map(|&(r0, ni, ..)| all[r0 / mm * c.out_hidden..(r0 + ni) / mm * c.out_hidden].to_vec()).collect())
    }
}

impl Drop for GpuEncoder {
    fn drop(&mut self) {
        unsafe { sys::blz_gemm_destroy(self.gemm) };
    }
}

// CPU encoder

enum CpuWeights {
    Qwen { w: sys::blz_vis_weights, _layers: Vec<sys::blz_vis_layer> },
    Pixtral { w: sys::blz_vis_pixtral_weights, _layers: Vec<sys::blz_vis_pixtral_layer> },
}

/// The tower on the CPU: reads the checkpoint's BF16 tensors in place.
pub struct CpuEncoder {
    cfg: VisionConfig,
    threads: usize,
    // the weight table points into `_ckpt`'s maps and `_layers`' heap buffer
    weights: CpuWeights,
    _ckpt: Checkpoint,
}

// SAFETY: read-only pointers into a memory map owned by the struct.
unsafe impl Send for CpuEncoder {}

impl CpuEncoder {
    pub fn load(dir: &Path, cfg: &VisionConfig, threads: usize) -> Result<Self> {
        let ckpt = Checkpoint::open(dir)?;
        let p = |name: &str, numel: usize| -> Result<*const u16> { Ok(tensor(&ckpt, name, numel)?.1.as_ptr().cast()) };
        let (h, i, k) = (cfg.hidden, cfg.intermediate, cfg.patch_dim());
        let weights = match cfg.kind {
            VisionKind::Qwen => {
                let names = Names::new(cfg);
                let numel = Names::block_numel(cfg);
                let mut layers = Vec::with_capacity(cfg.depth);
                for b in &names.blocks {
                    let t: Vec<*const u16> = (0..12).map(|j| p(&b[j], numel[j])).collect::<Result<_>>()?;
                    layers.push(sys::blz_vis_layer {
                        n1_w: t[0], n1_b: t[1], qkv_w: t[2], qkv_b: t[3], proj_w: t[4], proj_b: t[5], n2_w: t[6], n2_b: t[7],
                        fc1_w: t[8], fc1_b: t[9], fc2_w: t[10], fc2_b: t[11],
                    });
                }
                let mn = Names::merger_numel(cfg);
                let m: Vec<*const u16> = (0..6).map(|j| p(&names.merger[j], mn[j])).collect::<Result<_>>()?;
                let w = sys::blz_vis_weights {
                    cfg: sys::blz_vis_cfg {
                        depth: cfg.depth as i32,
                        hidden: h as i32,
                        heads: cfg.heads as i32,
                        intermediate: i as i32,
                        patch: cfg.patch as i32,
                        temporal: cfg.temporal as i32,
                        merge: cfg.merge as i32,
                        channels: cfg.channels as i32,
                        side: (cfg.num_pos as f64).sqrt() as i32,
                        out_hidden: cfg.out_hidden as i32,
                        eps: cfg.eps,
                        theta: cfg.theta,
                        act_tanh: cfg.act_tanh as i32,
                    },
                    patch_w: p(&names.patch_w, h * k)?,
                    patch_b: p(&names.patch_b, h)?,
                    pos_table: p(&names.pos, cfg.num_pos * h)?,
                    layers: layers.as_ptr(),
                    mrg_norm_w: m[0], mrg_norm_b: m[1], mrg_fc1_w: m[2], mrg_fc1_b: m[3], mrg_fc2_w: m[4], mrg_fc2_b: m[5],
                };
                CpuWeights::Qwen { w, _layers: layers }
            }
            VisionKind::Pixtral => {
                let pr = &cfg.prefix;
                let mut layers = Vec::with_capacity(cfg.depth);
                for l in 0..cfg.depth {
                    let lp = format!("{pr}transformer.layers.{l}");
                    layers.push(sys::blz_vis_pixtral_layer {
                        n1_w: p(&format!("{lp}.attention_norm.weight"), h)?,
                        wq_w: p(&format!("{lp}.attention.wq.weight"), h * h)?,
                        wk_w: p(&format!("{lp}.attention.wk.weight"), h * h)?,
                        wv_w: p(&format!("{lp}.attention.wv.weight"), h * h)?,
                        wo_w: p(&format!("{lp}.attention.wo.weight"), h * h)?,
                        n2_w: p(&format!("{lp}.ffn_norm.weight"), h)?,
                        w1_w: p(&format!("{lp}.feed_forward.w1.weight"), i * h)?,
                        w3_w: p(&format!("{lp}.feed_forward.w3.weight"), i * h)?,
                        w2_w: p(&format!("{lp}.feed_forward.w2.weight"), h * i)?,
                    });
                }
                let w = sys::blz_vis_pixtral_weights {
                    cfg: sys::blz_vis_pixtral_cfg {
                        depth: cfg.depth as i32,
                        hidden: h as i32,
                        heads: cfg.heads as i32,
                        intermediate: i as i32,
                        patch: cfg.patch as i32,
                        merge: cfg.merge as i32,
                        channels: cfg.channels as i32,
                        out_hidden: cfg.out_hidden as i32,
                        eps: cfg.eps,
                        theta: cfg.theta,
                        act_tanh: cfg.act_tanh as i32,
                    },
                    patch_w: p(&format!("{pr}patch_conv.weight"), h * k)?,
                    ln_pre_w: p(&format!("{pr}ln_pre.weight"), h)?,
                    layers: layers.as_ptr(),
                    pre_proj_norm_w: if cfg.pre_projector_norm { p("pre_mm_projector_norm.weight", h)? } else { std::ptr::null() },
                    merging_w: if cfg.merge > 1 { p("patch_merger.merging_layer.weight", h * h * cfg.merge * cfg.merge)? } else { std::ptr::null() },
                    w_in_w: p("vision_language_adapter.w_in.weight", cfg.out_hidden * h)?,
                    w_in_b: if cfg.adapter_bias { p("vision_language_adapter.w_in.bias", cfg.out_hidden)? } else { std::ptr::null() },
                    w_out_w: p("vision_language_adapter.w_out.weight", cfg.out_hidden * cfg.out_hidden)?,
                    w_out_b: if cfg.adapter_bias { p("vision_language_adapter.w_out.bias", cfg.out_hidden)? } else { std::ptr::null() },
                };
                CpuWeights::Pixtral { w, _layers: layers }
            }
        };
        Ok(Self { cfg: cfg.clone(), threads: threads.max(1), weights, _ckpt: ckpt })
    }

    pub fn encode(&self, px: &[u16], gh: usize, gw: usize) -> Result<Vec<u16>> {
        self.encode_inner(px, gh, gw, None, None)
    }

    pub fn encode_cancellable(&self, px: &[u16], gh: usize, gw: usize, cancel: &AtomicI32) -> Result<Vec<u16>> {
        self.encode_inner(px, gh, gw, None, Some(cancel))
    }

    /// `stages`: receives the activations after the position embedding / ln_pre, the first block and the last block (fp32).
    pub fn encode_stages(&self, px: &[u16], gh: usize, gw: usize, stages: Option<&mut Vec<f32>>) -> Result<Vec<u16>> {
        self.encode_inner(px, gh, gw, stages, None)
    }

    fn encode_inner(
        &self,
        px: &[u16],
        gh: usize,
        gw: usize,
        stages: Option<&mut Vec<f32>>,
        cancel: Option<&AtomicI32>,
    ) -> Result<Vec<u16>> {
        let c = &self.cfg;
        if px.len() != gh * gw * c.patch_dim() {
            bail!("{} pixel values for {} patches", px.len(), gh * gw);
        }
        let mut out = vec![0u16; gh * gw / (c.merge * c.merge) * c.out_hidden];
        let dbg = match stages {
            Some(v) => {
                v.resize(3 * gh * gw * c.hidden, 0.0);
                v.as_mut_ptr()
            }
            None => std::ptr::null_mut(),
        };
        let cancel_ptr = cancel.map_or(std::ptr::null(), |flag| flag.as_ptr() as *const std::ffi::c_int);
        let rc = match &self.weights {
            CpuWeights::Qwen { w, .. } => unsafe {
                sys::blz_vis_cpu_encode_cancel(w, px.as_ptr(), gh as i32, gw as i32, self.threads as i32, out.as_mut_ptr(), dbg, cancel_ptr)
            },
            CpuWeights::Pixtral { w, .. } => unsafe {
                sys::blz_vis_pixtral_cpu_encode_cancel(w, px.as_ptr(), gh as i32, gw as i32, self.threads as i32, out.as_mut_ptr(), dbg, cancel_ptr)
            },
        };
        if rc == 2 {
            bail!("CPU vision encoder: cancelled");
        }
        if rc != 0 {
            bail!("CPU vision encoder: unsupported shape (code {rc})");
        }
        Ok(out)
    }
}

// the handle

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VisionMode {
    Off,
    Gpu,
    Cpu,
    /// the GPU when the weights and a margin fit in its free memory after the model is loaded, else the CPU
    Auto,
}

impl std::str::FromStr for VisionMode {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, String> {
        match s {
            "off" => Ok(Self::Off),
            "gpu" => Ok(Self::Gpu),
            "cpu" => Ok(Self::Cpu),
            "auto" => Ok(Self::Auto),
            _ => Err(format!("'{s}': expected off, gpu, cpu or auto")),
        }
    }
}

enum Encoder {
    Gpu(GpuEncoder),
    Cpu(CpuEncoder),
}

/// Interruptible mutual-exclusion gate around `Vision::enc` so cancelled HTTP requests stop waiting before acquiring
/// the encoder instead of piling up behind a multi-second CPU pass.
struct EncoderGate {
    busy: Mutex<bool>,
    ready: Condvar,
}

struct GateGuard<'a>(&'a EncoderGate);

impl Drop for GateGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut busy) = self.0.busy.lock() {
            *busy = false;
        }
        self.0.ready.notify_one();
    }
}

impl EncoderGate {
    fn new() -> Self {
        Self { busy: Mutex::new(false), ready: Condvar::new() }
    }

    fn acquire(&self, cancel: Option<&dyn Fn() -> bool>) -> Result<GateGuard<'_>> {
        let mut busy = self.busy.lock().map_err(|_| anyhow!("vision encoder gate poisoned"))?;
        loop {
            if cancel.is_some_and(|f| f()) {
                bail!("vision encoder: cancelled");
            }
            if !*busy {
                *busy = true;
                return Ok(GateGuard(self));
            }
            busy = match cancel {
                Some(_) => self.ready.wait_timeout(busy, Duration::from_millis(25))
                    .map_err(|_| anyhow!("vision encoder gate poisoned"))?.0,
                None => self.ready.wait(busy)
                    .map_err(|_| anyhow!("vision encoder gate poisoned"))?,
            };
        }
    }
}

/// Image input of a served model: the processor settings of its checkpoint and the tower, serialized (one image at a
/// time through the encoder).
pub struct Vision {
    pub cfg: VisionConfig,
    pub settings: ImageSettings,
    gate: EncoderGate,
    enc: Mutex<Encoder>,
    pub on_gpu: bool,
    /// one pass of the tower takes images up to this many patches together (an image above it alone), and at most
    /// `batch_images` of them
    pub batch_patches: usize,
    pub batch_images: usize,
}

/// How many images one pass of the tower encodes (`--mm-encoder-patches`, `--mm-encoder-batch`; 0: auto).
#[derive(Clone, Copy, Debug, Default)]
pub struct EncoderBatch {
    pub patches: usize,
    pub images: usize,
}


/// Pixels of the largest image the memory plan keeps activations for when the server sets no max_pixels of its own
/// (2048 x 2048, above a screenshot; a larger image takes the VRAM free at that moment, or gets a clear 400).
const PLAN_PIXELS: u64 = 2048 * 2048;

/// VRAM the tower takes on its GPU in `mode`, for the memory plan of the load: its BF16 weights and the activations of
/// an image of `max_pixels` (the server's --mm-processor-kwargs), else of the processor's limit up to PLAN_PIXELS; 0 on
/// the CPU or without a tower.
pub fn vram_need(dir: &Path, mode: VisionMode, max_pixels: Option<u64>) -> usize {
    TowerPlan::prepare(dir, mode, max_pixels).ok().flatten().map_or(0, |plan| plan.vram())
}

pub(crate) struct TowerPlan {
    cfg: VisionConfig,
    settings: ImageSettings,
    patches: usize,
    mode: VisionMode,
}

impl TowerPlan {
    pub(crate) fn prepare(dir: &Path, mode: VisionMode, max_pixels: Option<u64>) -> Result<Option<Self>> {
        if mode == VisionMode::Off {
            return Ok(None);
        }
        let cfg = match VisionConfig::load(dir) {
            Ok(Some(cfg)) => cfg,
            Ok(None) if mode == VisionMode::Auto => return Ok(None),
            Ok(None) => bail!("--vision {mode:?}: checkpoint has no vision tower"),
            Err(e) if mode == VisionMode::Auto => {
                eprintln!("blaze: image input off: {e:#}");
                return Ok(None);
            }
            Err(e) => return Err(e.context(format!("--vision {mode:?}: cannot bind the vision tower"))),
        };
        let settings = ImageSettings::load(dir, &cfg)?;
        let pixels = max_pixels.unwrap_or(settings.max_pixels.min(PLAN_PIXELS));
        let patches = (pixels / (cfg.patch * cfg.patch).max(1) as u64) as usize;
        Ok(Some(Self { cfg, settings, patches, mode }))
    }

    pub(crate) fn vram(&self) -> usize {
        if self.mode == VisionMode::Cpu { return 0; }
        self.cfg.weight_bytes() + GpuEncoder::scratch_for(&self.cfg, self.patches) + (64 << 20)
    }

    pub(crate) fn load(self, dir: &Path, threads: usize, device: i32, batch: EncoderBatch) -> Result<Vision> {
        let need = self.vram();
        let Self { cfg, settings, patches: planned, mode } = self;
        let gpu_fits = || -> bool { gpu::set_device(device).is_ok() && gpu::mem_info().map(|(free, _)| free > need).unwrap_or(false) };
        let on_gpu = match mode {
            VisionMode::Gpu => true,
            VisionMode::Cpu => false,
            _ => gpu_fits(),
        };
        let enc = if on_gpu {
            let ckpt = Checkpoint::open(dir)?;
            let t0 = Instant::now();
            let free0 = gpu::mem_info()?.0;
            let e = GpuEncoder::load(&ckpt, &cfg, device)?;
            eprintln!(
                "blaze: vision tower on GPU {device}: {:.0} MiB of weights in {:.1} s",
                free0.saturating_sub(gpu::mem_info()?.0) as f64 / 1048576.0,
                t0.elapsed().as_secs_f64()
            );
            Encoder::Gpu(e)
        } else {
            eprintln!("blaze: vision tower on the CPU ({threads} threads){}", if mode == VisionMode::Auto { ": not enough free VRAM" } else { "" });
            Encoder::Cpu(CpuEncoder::load(dir, &cfg, threads)?)
        };
        // auto: as many patches per pass as the memory plan keeps activations for (its largest image), so batching
        // small images never needs more than one large one; the CPU tower, a few large images' worth (its memory
        // is RAM)
        let batch_patches = if batch.patches > 0 { batch.patches } else if on_gpu { planned } else { 4 * planned };
        let batch_images = if batch.images > 0 { batch.images } else { usize::MAX };
        eprintln!(
            "blaze: vision tower: up to {batch_patches} patches{} in one pass",
            if batch_images < usize::MAX { format!(" and {batch_images} images") } else { String::new() }
        );
        Ok(Vision { cfg, settings, gate: EncoderGate::new(), enc: Mutex::new(enc), on_gpu, batch_patches, batch_images })
    }
}

impl Vision {
    pub fn load(dir: &Path, mode: VisionMode, threads: usize, device: i32, max_pixels: Option<u64>, batch: EncoderBatch) -> Result<Option<Self>> {
        TowerPlan::prepare(dir, mode, max_pixels)?.map(|plan| plan.load(dir, threads, device, batch)).transpose()
    }

    /// The embeddings of several images in passes of the tower within its batch limits, in order.
    pub fn encode_many(&self, ps: &[&Patches]) -> Result<Vec<Vec<u16>>> {
        self.encode_many_cancellable(ps, None)
    }

    /// Like `encode_many`, aborting before acquiring the encoder (and inside the CPU encoder) when `cancel` fires.
    pub fn encode_many_cancellable(&self, ps: &[&Patches], cancel: Option<&AtomicI32>) -> Result<Vec<Vec<u16>>> {
        let mut out = Vec::with_capacity(ps.len());
        let check = || cancel.is_some_and(|c| c.load(Ordering::Acquire) != 0);
        let gate_cancel = cancel.map(|_| &check as &dyn Fn() -> bool);
        let mut i = 0;
        while i < ps.len() {
            if check() {
                bail!("vision encoder: cancelled");
            }
            // the images that fit one pass (at least one)
            let mut j = i + 1;
            let mut patches = ps[i].grid_h * ps[i].grid_w;
            while j < ps.len() && j - i < self.batch_images {
                let p = ps[j].grid_h * ps[j].grid_w;
                if patches + p > self.batch_patches {
                    break;
                }
                patches += p;
                j += 1;
            }
            let _gate = self.gate.acquire(gate_cancel)?;
            let enc = self.enc.lock().map_err(|_| anyhow!("vision encoder poisoned"))?;
            match &*enc {
                Encoder::Gpu(e) => {
                    if check() {
                        bail!("vision encoder: cancelled");
                    }
                    let items: Vec<(&[u16], usize, usize)> = ps[i..j].iter().map(|p| (p.pixels.as_slice(), p.grid_h, p.grid_w)).collect();
                    out.extend(e.encode_batch(&items, None)?);
                }
                Encoder::Cpu(e) => {
                    for p in &ps[i..j] {
                        out.push(e.encode_inner(&p.pixels, p.grid_h, p.grid_w, None, cancel)?);
                    }
                }
            }
            i = j;
        }
        Ok(out)
    }

    /// The embeddings of one image: [tokens, out_hidden] bf16.
    pub fn encode(&self, p: &Patches) -> Result<Vec<u16>> {
        self.encode_inner(p, None)
    }

    /// Like `encode`, aborting before acquiring the encoder (and inside the CPU encoder) when `cancel` becomes nonzero.
    pub fn encode_cancellable(&self, p: &Patches, cancel: &AtomicI32) -> Result<Vec<u16>> {
        self.encode_inner(p, Some(cancel))
    }

    fn encode_inner(&self, p: &Patches, cancel: Option<&AtomicI32>) -> Result<Vec<u16>> {
        let check = || cancel.is_some_and(|c| c.load(Ordering::Acquire) != 0);
        let gate_cancel = cancel.map(|_| &check as &dyn Fn() -> bool);
        let _gate = self.gate.acquire(gate_cancel)?;
        let enc = self.enc.lock().map_err(|_| anyhow!("vision encoder poisoned"))?;
        match &*enc {
            Encoder::Gpu(e) => {
                if check() {
                    bail!("vision encoder: cancelled");
                }
                e.encode(&p.pixels, p.grid_h, p.grid_w)
            }
            Encoder::Cpu(e) => e.encode_inner(&p.pixels, p.grid_h, p.grid_w, None, cancel),
        }
    }

    /// Activation VRAM the GPU path needs for an image of `n` patches (0 on the CPU).
    pub fn scratch_bytes(&self, n: usize) -> usize {
        if self.on_gpu { GpuEncoder::scratch_for(&self.cfg, n) } else { 0 }
    }
}

// check against a reference

fn f32_tensor(c: &Checkpoint, name: &str) -> Result<Vec<f32>> {
    let b = c.bytes(name)?;
    Ok(b.chunks_exact(4).map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect())
}

/// (mean cosine, min cosine, max abs difference, relative L2 error) of `a` (bf16 rows of `width`) against `b`.
fn compare(a: &[u16], b: &[f32], width: usize) -> (f64, f64, f64, f64) {
    let (mut cs, mut mn, mut mx, mut num, mut den) = (0.0f64, 1.0f64, 0.0f64, 0.0f64, 0.0f64);
    let rows = b.len() / width;
    for r in 0..rows {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for i in 0..width {
            let (x, y) = (f64::from(f32::from_bits(u32::from(a[r * width + i]) << 16)), f64::from(b[r * width + i]));
            dot += x * y;
            na += x * x;
            nb += y * y;
            mx = mx.max((x - y).abs());
            num += (x - y) * (x - y);
            den += y * y;
        }
        let c = dot / (na.sqrt() * nb.sqrt()).max(1e-30);
        cs += c;
        mn = mn.min(c);
    }
    (cs / rows as f64, mn, mx, (num / den.max(1e-30)).sqrt())
}

/// `blaze vision-check`: the encoder (GPU and / or CPU) on the reference's pixel values against its embeddings (the HF
/// tower in bf16 and fp32, scripts/vision_ref.py), with timings; with `image`, also this crate's own preprocessing against the
/// reference's pixel values and the whole path from the file.
pub fn check_reference(model: &Path, refdir: &Path, gpu: bool, cpu: bool, threads: usize, image: Option<&Path>) -> Result<()> {
    let cfg = VisionConfig::load(model)?.ok_or_else(|| anyhow!("{} has no vision tower", model.display()))?;
    let settings = ImageSettings::load(model, &cfg)?;
    let r = Checkpoint::open(refdir)?;
    let pv = f32_tensor(&r, "pixel_values")?;
    let grid = r.bytes("grid_thw")?;
    let (gh, gw) = (i64::from_le_bytes(grid[8..16].try_into()?) as usize, i64::from_le_bytes(grid[16..24].try_into()?) as usize);
    let pixels: Vec<u16> = pv.iter().map(|&f| to_bf16(f)).collect();
    let (hf_bf16, hf_f32) = (f32_tensor(&r, "embeds")?, r.get("embeds_f32").map(|_| f32_tensor(&r, "embeds_f32")).transpose()?);
    let w = cfg.out_hidden;
    println!("grid {gh} x {gw} = {} patches, {} tokens of {w}", gh * gw, gh * gw / 4);
    if let Some(f) = &hf_f32 {
        let a: Vec<u16> = hf_bf16.iter().map(|&x| to_bf16(x)).collect();
        let (c, mn, mx, rl) = compare(&a, f, w);
        println!("HF bf16 vs HF fp32 (the noise floor of a bf16 tower): cos mean {c:.5} min {mn:.4}, max abs {mx:.4}, rel L2 {rl:.4}");
    }
    let report = |label: &str, out: &[u16], secs: f64| {
        let (c, mn, mx, rl) = compare(out, &hf_bf16, w);
        print!("{label}: vs HF bf16: cos mean {c:.5} min {mn:.4}, max abs {mx:.4}, rel L2 {rl:.4}");
        if let Some(f) = &hf_f32 {
            let (c, mn, mx, rl) = compare(out, f, w);
            print!(" | vs HF fp32: cos mean {c:.5} min {mn:.4}, max abs {mx:.4}, rel L2 {rl:.4}");
        }
        println!(" | {:.0} ms", secs * 1e3);
    };
    let run = |label: &str, enc: &dyn Fn(&[u16]) -> Result<Vec<u16>>| -> Result<()> {
        let _ = enc(&pixels)?; // warm-up (kernel load, thread pool, page-ins)
        let t0 = Instant::now();
        let out = enc(&pixels)?;
        report(label, &out, t0.elapsed().as_secs_f64());
        Ok(())
    };
    // intermediate activations of the HF bf16 tower: after the position embedding, the first block, the last block
    let stage_ref: Vec<(&str, Vec<f32>)> = ["pos_embed", "block0", "last_hidden"].iter().filter_map(|n| f32_tensor(&r, n).ok().map(|v| (*n, v))).collect();
    let hh = cfg.hidden;
    let report_stages = |label: &str, got: Vec<Vec<f32>>| {
        for ((name, want), g) in stage_ref.iter().zip(got) {
            let a: Vec<u16> = g.iter().map(|&x| to_bf16(x)).collect();
            let (c, mn, mx, rl) = compare(&a, want, hh);
            println!("  {label} stage {name}: cos mean {c:.5} min {mn:.4}, max abs {mx:.4}, rel L2 {rl:.4}");
        }
    };
    if gpu {
        let ckpt = Checkpoint::open(model)?;
        let free0 = gpu::mem_info()?.0;
        let e = GpuEncoder::load(&ckpt, &cfg, 0)?;
        let loaded = free0.saturating_sub(gpu::mem_info()?.0);
        run("GPU", &|p| e.encode(p, gh, gw))?;
        let mut st = Vec::new();
        e.encode_stages(&pixels, gh, gw, Some(&mut st))?;
        report_stages("GPU", st.iter().map(|v| v.iter().map(|&b| f32::from_bits(u32::from(b) << 16)).collect()).collect());
        println!(
            "GPU VRAM: weights {:.0} MiB, activations of this image {:.0} MiB (the cuBLAS workspace and context come on top)",
            loaded as f64 / 1048576.0,
            e.scratch_bytes.get() as f64 / 1048576.0
        );
        if let Some(path) = image {
            check_image(path, &settings, &pv, gh, gw, &|p: &Patches| e.encode(&p.pixels, p.grid_h, p.grid_w), &hf_bf16, w)?;
        }
    }
    if cpu {
        let e = CpuEncoder::load(model, &cfg, threads)?;
        run(&format!("CPU ({threads} threads)"), &|p| e.encode(p, gh, gw))?;
        let mut st = Vec::new();
        e.encode_stages(&pixels, gh, gw, Some(&mut st))?;
        let n = gh * gw * hh;
        report_stages("CPU", st.chunks(n).map(<[f32]>::to_vec).collect());
        if let (Some(path), false) = (image, gpu) {
            check_image(path, &settings, &pv, gh, gw, &|p: &Patches| e.encode(&p.pixels, p.grid_h, p.grid_w), &hf_bf16, w)?;
        }
    }
    Ok(())
}

fn check_image(path: &Path, s: &ImageSettings, ref_pixels: &[f32], gh: usize, gw: usize, enc: &dyn Fn(&Patches) -> Result<Vec<u16>>, hf: &[f32], w: usize) -> Result<()> {
    let img = decode_image(&std::fs::read(path)?).map_err(|e| anyhow!(e))?;
    let t0 = Instant::now();
    let p = preprocess(&img, s).map_err(|e| anyhow!(e))?;
    println!("preprocess of {}x{}: {:.0} ms, grid {} x {} (reference {gh} x {gw})", img.w, img.h, t0.elapsed().as_secs_f64() * 1e3, p.grid_h, p.grid_w);
    if (p.grid_h, p.grid_w) != (gh, gw) {
        bail!("grid differs from the reference");
    }
    let (mut same, mut maxd) = (0usize, 0f32);
    for (a, &b) in p.pixels.iter().zip(ref_pixels) {
        let x = f32::from_bits(u32::from(*a) << 16);
        let d = (x - f32::from_bits(u32::from(to_bf16(b)) << 16)).abs();
        same += (d == 0.0) as usize;
        maxd = maxd.max(d);
    }
    println!("pixel values vs the reference processor: {:.4}% identical, max abs diff {maxd:.4} (one 8-bit level is 0.0078)", 100.0 * same as f64 / p.pixels.len() as f64);
    let out = enc(&p)?;
    let (c, mn, mx, rl) = compare(&out, hf, w);
    println!("embeddings from the file through this crate's preprocessing vs HF bf16: cos mean {c:.5} min {mn:.4}, max abs {mx:.4}, rel L2 {rl:.4}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_workspace_plan_includes_minimum_capacity_and_patch_staging() {
        let cfg = VisionConfig { kind: VisionKind::Qwen, depth: 1, hidden: 32, heads: 4, intermediate: 64, patch: 16,
            temporal: 2, merge: 2, channels: 3, num_pos: 1024, max_image_size: 0, out_hidden: 128,
            act_tanh: true, eps: 1e-6, theta: 10000.0, prefix: String::new(), image_token_id: 1,
            image_break_token_id: -1, image_end_token_id: -1, pre_projector_norm: false, adapter_bias: false };
        // Six hidden buffers, the larger pixel staging buffer, and the merged output.
        let bytes_per_patch = (6 * 32 + 1536) * 2 + 128 * 2 / 4;
        assert_eq!(GpuEncoder::scratch_for(&cfg, 16), 1024 * bytes_per_patch);
        assert_eq!(GpuEncoder::scratch_for(&cfg, 1024), 1024 * bytes_per_patch);
        assert_eq!(GpuEncoder::scratch_for(&cfg, 2048), 2048 * bytes_per_patch);
    }

    fn settings() -> ImageSettings {
        ImageSettings {
            kind: VisionKind::Qwen,
            max_image_size: 0,
            min_pixels: 65536,
            max_pixels: 16777216,
            patch: 16,
            merge: 2,
            temporal: 2,
            mean: [0.5; 3],
            std: [0.5; 3],
            rescale: 1.0 / 255.0,
            do_resize: true,
            do_rescale: true,
            do_normalize: true,
        }
    }

    #[test]
    fn smart_resize_matches_the_reference_sizes() {
        let s = settings();
        // sizes printed by the HF processor for the test images (grids 14x20, 20x28, 30x40, 48x64 patches)
        assert_eq!(s.target_size(200, 150), Ok((224, 320)));
        assert_eq!(s.target_size(448, 336), Ok((320, 448)));
        assert_eq!(s.target_size(640, 480), Ok((480, 640)));
        assert_eq!(s.target_size(1024, 768), Ok((768, 1024)));
        // above max_pixels: scaled down; below min_pixels: scaled up
        let big = s.target_size(8000, 6000).unwrap();
        assert!(big.0 * big.1 <= 16777216 && big.0 % 32 == 0 && big.1 % 32 == 0);
        assert!(s.target_size(1, 1).is_err() || s.target_size(1, 1).unwrap().0 % 32 == 0);
        assert!(s.target_size(5000, 20).is_err());
    }

    #[test]
    fn kwargs_aliases_and_precedence() {
        let a = Overrides::parse(&serde_json::json!({"size": {"shortest_edge": 100, "longest_edge": 200}})).unwrap();
        assert_eq!((a.min_pixels, a.max_pixels), (Some(100), Some(200)));
        // min_pixels / max_pixels win over size within a level
        let b = Overrides::parse(&serde_json::json!({"min_pixels": 7, "size": {"shortest_edge": 100}})).unwrap();
        assert_eq!(b.min_pixels, Some(7));
        // images_kwargs wins over flat keys; null overrides nothing
        let c = Overrides::parse(&serde_json::json!({"max_pixels": 5, "min_pixels": null, "images_kwargs": {"max_pixels": 9}})).unwrap();
        assert_eq!((c.min_pixels, c.max_pixels), (None, Some(9)));
        assert!(Overrides::parse(&serde_json::json!({"max_pixels": -3})).is_err());
        let merged = a.over(Overrides { max_pixels: Some(5), ..Default::default() });
        assert_eq!((merged.min_pixels, merged.max_pixels), (Some(100), Some(5)));
    }

    #[test]
    fn patch_layout() {
        // 64 x 64 gradient: grid 4 x 4, merge order; the first window's patches are (0,0) (0,1) (1,0) (1,1)
        let img = RgbImage { w: 64, h: 64, data: (0..64 * 64 * 3).map(|i| (i / 3 % 64 + i / 3 / 64) as u8).collect() };
        let mut s = settings();
        s.do_resize = false;
        let p = preprocess(&img, &s).unwrap();
        assert_eq!((p.grid_h, p.grid_w), (4, 4));
        let dim = 2 * 16 * 16 * 3;
        // patch 1 is grid column 1: its first pixel is x = 16
        let first = |i: usize| f32::from_bits(u32::from(p.pixels[i * dim]) << 16);
        let expect = |v: f32| (v - 127.5) / 127.5;
        assert!((first(1) - expect(16.0)).abs() < 0.01);
        // patch 2 is grid row 1: y = 16
        assert!((first(2) - expect(16.0)).abs() < 0.01);
        // patch 4 starts the second window (grid column 2)
        assert!((first(4) - expect(32.0)).abs() < 0.01);
        // the temporal pair repeats
        assert_eq!(p.pixels[0], p.pixels[16 * 16]);
    }

    #[test]
    fn bicubic_of_a_constant_is_constant() {
        let img = RgbImage { w: 100, h: 80, data: vec![200; 100 * 80 * 3] };
        let out = resize_bicubic(&img, 64, 64);
        assert!(out.iter().all(|&v| v == 200));
    }

    #[test]
    fn encoder_gate_aborts_when_cancelled_while_waiting() {
        use std::sync::Arc;
        let gate = Arc::new(EncoderGate::new());
        let cancel = Arc::new(AtomicI32::new(0));
        let hold = gate.acquire(None).unwrap();
        let g2 = gate.clone();
        let c2 = cancel.clone();
        let handle = std::thread::spawn(move || {
            let check = || c2.load(Ordering::Acquire) != 0;
            g2.acquire(Some(&check)).is_err()
        });
        std::thread::sleep(Duration::from_millis(20));
        cancel.store(1, Ordering::Release);
        assert!(handle.join().unwrap(), "waiter should abort when cancelled");
        drop(hold);
        // Gate remains usable after a waiter cancels.
        let _reacquired = gate.acquire(None).unwrap();
    }

    #[test]
    fn cpu_vision_encode_respects_cancel_flag() {
        let h = 16usize;
        let inter = 16usize;
        let out_h = 16usize;
        let merge = 2usize;
        let patch = 2usize;
        let temporal = 1usize;
        let channels = 3usize;
        let kpatch = channels * temporal * patch * patch;
        let mh = h * merge * merge;
        let gh = 2usize;
        let gw = 2usize;

        let zeros = vec![0u16; mh * mh.max(out_h).max(3 * h).max(inter).max(kpatch).max(4 * h)];
        let layer = sys::blz_vis_layer {
            n1_w: zeros.as_ptr(), n1_b: zeros.as_ptr(),
            qkv_w: zeros.as_ptr(), qkv_b: zeros.as_ptr(),
            proj_w: zeros.as_ptr(), proj_b: zeros.as_ptr(),
            n2_w: zeros.as_ptr(), n2_b: zeros.as_ptr(),
            fc1_w: zeros.as_ptr(), fc1_b: zeros.as_ptr(),
            fc2_w: zeros.as_ptr(), fc2_b: zeros.as_ptr(),
        };
        let w = sys::blz_vis_weights {
            cfg: sys::blz_vis_cfg {
                depth: 1,
                hidden: h as i32,
                heads: 4,
                intermediate: inter as i32,
                patch: patch as i32,
                temporal: temporal as i32,
                merge: merge as i32,
                channels: channels as i32,
                side: 2,
                out_hidden: out_h as i32,
                eps: 1e-6,
                theta: 10000.0,
                act_tanh: 1,
            },
            patch_w: zeros.as_ptr(),
            patch_b: zeros.as_ptr(),
            pos_table: zeros.as_ptr(),
            layers: &layer,
            mrg_norm_w: zeros.as_ptr(),
            mrg_norm_b: zeros.as_ptr(),
            mrg_fc1_w: zeros.as_ptr(),
            mrg_fc1_b: zeros.as_ptr(),
            mrg_fc2_w: zeros.as_ptr(),
            mrg_fc2_b: zeros.as_ptr(),
        };
        let pixels = vec![0u16; gh * gw * kpatch];
        let mut out = vec![0u16; (gh * gw / (merge * merge)) * out_h];

        let cancel_on = AtomicI32::new(1);
        let rc_cancel = unsafe {
            sys::blz_vis_cpu_encode_cancel(&w, pixels.as_ptr(), gh as i32, gw as i32, 2, out.as_mut_ptr(), std::ptr::null_mut(), cancel_on.as_ptr() as *const i32)
        };
        assert_eq!(rc_cancel, 2);

        let cancel_off = AtomicI32::new(0);
        let rc_ok = unsafe {
            sys::blz_vis_cpu_encode_cancel(&w, pixels.as_ptr(), gh as i32, gw as i32, 2, out.as_mut_ptr(), std::ptr::null_mut(), cancel_off.as_ptr() as *const i32)
        };
        assert_eq!(rc_ok, 0);
    }

    #[test]
    fn pixtral_config_resize_preprocess_and_cpu_cancel() {
        let root: Value = serde_json::from_str(include_str!("../tests/fixtures/nano-params.json")).unwrap();
        let cfg = VisionConfig::from_pixtral_json(&root).unwrap().unwrap();
        assert_eq!(cfg.kind, VisionKind::Pixtral);
        assert_eq!((cfg.depth, cfg.hidden, cfg.heads, cfg.intermediate), (30, 2048, 16, 6144));
        assert_eq!((cfg.patch, cfg.merge, cfg.temporal, cfg.out_hidden), (14, 2, 1, 3072));
        assert_eq!((cfg.image_token_id, cfg.image_break_token_id, cfg.image_end_token_id), (10, 12, 13));
        assert!(cfg.has_row_breaks() && !cfg.uses_mrope() && cfg.act_tanh && cfg.pre_projector_norm && !cfg.adapter_bias);
        assert!(cfg.weight_bytes() > 3_300_000_000 && cfg.weight_bytes() < 3_400_000_000);

        // Pixtral target_size: longest edge <= 1540, ceil to 28, respects low-detail max_pixels.
        let s = ImageSettings {
            kind: VisionKind::Pixtral,
            max_image_size: 1540,
            min_pixels: 28 * 28,
            max_pixels: 1540 * 1540,
            patch: 14,
            merge: 2,
            temporal: 1,
            mean: [0.481_454_66, 0.457_827_5, 0.408_210_73],
            std: [0.268_629_54, 0.261_302_58, 0.275_777_11],
            rescale: 1.0 / 255.0,
            do_resize: true,
            do_rescale: true,
            do_normalize: true,
        };
        assert_eq!(s.target_size(100, 100), Ok((112, 112)));
        assert_eq!(s.target_size(3080, 1540), Ok((784, 1540)));
        let low = s.apply(&Overrides { max_pixels: Some(512 * 512), ..Default::default() });
        let (lh, lw) = low.target_size(1540, 1540).unwrap();
        assert!(lh * lw <= 512 * 512 && lh % 28 == 0 && lw % 28 == 0);

        // Row-major patch layout for 56x56 (4x4 patches of 14x14): patch 1 is col=1 (x=14), patch 4 is row=1 (y=14).
        let img = RgbImage { w: 56, h: 56, data: (0..56 * 56 * 3).map(|i| (i / 3 % 56 + i / 3 / 56) as u8).collect() };
        let mut s_raw = s.clone();
        s_raw.do_resize = false;
        s_raw.do_normalize = false;
        s_raw.do_rescale = false;
        let p = preprocess(&img, &s_raw).unwrap();
        assert_eq!((p.grid_h, p.grid_w), (4, 4));
        let dim = 3 * 14 * 14;
        let at = |idx: usize| f32::from_bits(u32::from(p.pixels[idx * dim]) << 16);
        assert!((at(0) - 0.0).abs() < 1e-3);
        assert!((at(1) - 14.0).abs() < 1e-3);
        assert!((at(4) - 14.0).abs() < 1e-3);

        // Pixtral CPU encoder smoke & cancellation check.
        let (h, inter, out_h, merge, patch, gh, gw) = (16usize, 16usize, 16usize, 2usize, 2usize, 2usize, 2usize);
        let kpatch = 3 * patch * patch;
        let zeros = vec![0u16; (h * merge * merge).max(out_h) * (h * merge * merge).max(out_h)];
        let layer = sys::blz_vis_pixtral_layer {
            n1_w: zeros.as_ptr(), wq_w: zeros.as_ptr(), wk_w: zeros.as_ptr(), wv_w: zeros.as_ptr(),
            wo_w: zeros.as_ptr(), n2_w: zeros.as_ptr(), w1_w: zeros.as_ptr(), w3_w: zeros.as_ptr(), w2_w: zeros.as_ptr(),
        };
        let pw = sys::blz_vis_pixtral_weights {
            cfg: sys::blz_vis_pixtral_cfg {
                depth: 1, hidden: h as i32, heads: 4, intermediate: inter as i32,
                patch: patch as i32, merge: merge as i32, channels: 3, out_hidden: out_h as i32,
                eps: 1e-5, theta: 10000.0, act_tanh: 1,
            },
            patch_w: zeros.as_ptr(), ln_pre_w: zeros.as_ptr(), layers: &layer,
            pre_proj_norm_w: zeros.as_ptr(), merging_w: zeros.as_ptr(),
            w_in_w: zeros.as_ptr(), w_in_b: std::ptr::null(),
            w_out_w: zeros.as_ptr(), w_out_b: std::ptr::null(),
        };
        let pixels = vec![0u16; gh * gw * kpatch];
        let mut out = vec![0u16; (gh * gw / (merge * merge)) * out_h];
        let cancel_on = AtomicI32::new(1);
        let rc_cancel = unsafe {
            sys::blz_vis_pixtral_cpu_encode_cancel(&pw, pixels.as_ptr(), gh as i32, gw as i32, 2, out.as_mut_ptr(), std::ptr::null_mut(), cancel_on.as_ptr() as *const i32)
        };
        assert_eq!(rc_cancel, 2);
        let cancel_off = AtomicI32::new(0);
        let rc_ok = unsafe {
            sys::blz_vis_pixtral_cpu_encode_cancel(&pw, pixels.as_ptr(), gh as i32, gw as i32, 2, out.as_mut_ptr(), std::ptr::null_mut(), cancel_off.as_ptr() as *const i32)
        };
        assert_eq!(rc_ok, 0);
    }
}
