//! Per-module storage formats and activation calibration read from checkpoint tensors and configuration.

use crate::weights::{Checkpoint, Dtype};
use anyhow::{Result, anyhow, bail};
use regex::Regex;
use serde_json::Value;

/// How a quantized layer expects its input activations (what the checkpoint was calibrated for).
#[derive(Debug, Clone, PartialEq)]
pub enum ActQuant {
    /// 16-bit activations (weight-only quantization).
    None,
    /// FP8 E4M3 per token group, scales computed on the fly.
    Fp8Dynamic { group: Option<usize> },
    /// FP8 E4M3 with a calibrated per-tensor scale (`input_scale`).
    Fp8Static,
    /// NVFP4 activations with a calibrated global scale (`input_scale` / `input_global_scale`).
    Nvfp4,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Format {
    /// Unquantized weight in its stored 16-bit dtype.
    Dense(Dtype),
    /// FP8 E4M3 weight with one scale per `[block_n, block_k]` block (`weight_scale` or `weight_scale_inv`).
    Fp8Block { block_n: usize, block_k: usize, scale_dtype: Dtype, inverse: bool },
    /// FP8 E4M3 weight with one scale per output channel or per tensor.
    Fp8Channel { per_tensor: bool },
    /// MXFP8 (OCP microscaling, ModelOpt MXFP8): E4M3 codes with an E8M0 scale (uint8) per 32 values of a row.
    Mxfp8,
    /// E2M1 nibbles (low nibble first) with a UE8M0 scale per 32 values.
    Mxfp4,
    /// BF16 values with explicit FP32 power-of-two scales for MXFP8 conversion.
    ScaledBf16,
    /// MXFP6 codes packed low-bit first, with an E8M0 scale per 32 values.
    Mxfp6(Mxfp6),
    /// NVFP4: E2M1 codes two per byte, an E4M3 scale per `group` values, an FP32 global scale.
    /// `global_inverse`: compressed-tensors stores the reciprocal (`weight_global_scale`), ModelOpt the factor
    /// itself (`weight_scale_2`).
    Nvfp4 { group: usize, global_inverse: bool },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mxfp6 {
    E2M3,
    E3M2,
}

impl Mxfp6 {
    /// All finite FP6 element codes are exactly representable in E4M3.
    pub(crate) fn widen(self, packed: &[u8]) -> Vec<u8> {
        let (bits, bias) = match self {
            Self::E2M3 => (3, 1),
            Self::E3M2 => (2, 3),
        };
        let convert = |code: u8| {
            let sign = (code & 32) << 2;
            let exponent = i32::from((code & 31) >> bits);
            let mantissa = code & ((1 << bits) - 1);
            if exponent == 0 && mantissa == 0 {
                return sign;
            }
            let (exponent, fraction) = if exponent == 0 {
                let top = mantissa.ilog2();
                (1 - bias + top as i32 - bits, (mantissa << (3 - top)) & 7)
            } else {
                (exponent - bias, mantissa << (3 - bits))
            };
            sign | ((exponent + 7) as u8) << 3 | fraction
        };
        packed.chunks_exact(3).flat_map(|word| {
            let bits = u32::from_le_bytes([word[0], word[1], word[2], 0]);
            [0, 6, 12, 18].map(|shift| convert(((bits >> shift) & 63) as u8))
        }).collect()
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Scheme {
    pub format: Format,
    pub act: ActQuant,
}

/// Names of a module's tensors in the checkpoint.
#[derive(Debug, Clone)]
pub struct WeightNames {
    pub weight: String,
    pub scale: Option<String>,
    pub global: Option<String>,
    pub input_scale: Option<String>,
}

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

pub struct QuantConfig {
    method: String,
    /// FP8 block checkpoints: `weight_block_size` [rows, columns] of one scale
    block: Option<(usize, usize)>,
    rules: Vec<(Vec<Matcher>, ActQuant)>,
    ignore: Vec<Matcher>,
    default_act: ActQuant,
    mxfp6: Option<Mxfp6>,
    /// Quantize eligible large plain-BF16 linear weights to OCP MXFP8 on GPU at load time.
    bf16_as_mxfp8: bool,
    bf16_quantized_count: AtomicUsize,
    bf16_quantized_bytes: AtomicU64,
}

enum Matcher {
    Regex(Regex),
    Glob(Regex),
    Exact(String),
    /// A module class name ("Linear"): matches every linear layer.
    AnyLinear,
}

impl Matcher {
    fn parse(s: &str) -> Result<Self> {
        Ok(if let Some(re) = s.strip_prefix("re:") {
            Self::Regex(Regex::new(re)?)
        } else if s.contains('*') {
            let pattern = format!("^{}$", regex::escape(s).replace(r"\*", ".*"));
            Self::Glob(Regex::new(&pattern)?)
        } else if s == "Linear" {
            Self::AnyLinear
        } else {
            Self::Exact(s.to_string())
        })
    }

    fn matches(&self, module: &str) -> bool {
        match self {
            Self::Regex(r) => r.is_match(module),
            Self::Glob(r) => r.is_match(module),
            Self::Exact(s) => module == s || module.ends_with(&format!(".{s}")),
            Self::AnyLinear => true,
        }
    }
}

fn act_of(group: &Value) -> ActQuant {
    let Some(a) = group.get("input_activations").filter(|a| !a.is_null()) else {
        return ActQuant::None;
    };
    let bits = a.get("num_bits").and_then(Value::as_u64).unwrap_or(16);
    let dynamic = a.get("dynamic").and_then(Value::as_bool).unwrap_or(false);
    match (bits, a.get("type").and_then(Value::as_str)) {
        (4, _) => ActQuant::Nvfp4,
        (8, Some("float")) if dynamic => ActQuant::Fp8Dynamic { group: a.get("group_size").and_then(Value::as_u64).map(|g| g as usize) },
        (8, Some("float")) => ActQuant::Fp8Static,
        _ => ActQuant::None,
    }
}

impl QuantConfig {
    pub fn from_model_config(root: &Value, hf_quant: Option<&Value>) -> Result<Self> {
        let q = root.get("quantization_config").cloned().or_else(|| hf_quant.and_then(|h| h.get("quantization").cloned()));
        let mx = &root["quantization"];
        if q.is_none() && mx["qformat_weight"] == "fp8_e4m3" && mx["use_ue8m0_for_qscales"] == true {
            if mx["block_size_out"] != 1 || mx["block_size_in"] != 32 || mx["qdynamic_act"] != true
                || mx["qformat_act"] != "fp8_e4m3" { bail!("unsupported MXFP8 block or activation configuration"); }
            return Ok(Self { method: "mxfp8".into(), block: None, rules: vec![], ignore: vec![],
                default_act: ActQuant::Fp8Dynamic { group: Some(32) }, mxfp6: None,
                bf16_as_mxfp8: false, bf16_quantized_count: AtomicUsize::new(0), bf16_quantized_bytes: AtomicU64::new(0) });
        }
        let Some(q) = q else {
            return Ok(Self { method: "none".into(), block: None, rules: vec![], ignore: vec![], default_act: ActQuant::None, mxfp6: None,
                bf16_as_mxfp8: false, bf16_quantized_count: AtomicUsize::new(0), bf16_quantized_bytes: AtomicU64::new(0) });
        };
        let method = q
            .get("quant_method")
            .and_then(Value::as_str)
            .unwrap_or(if hf_quant.is_some() { "modelopt" } else { "unknown" })
            .to_string();
        let mut rules = Vec::new();
        let mut default_act = ActQuant::None;
        if let Some(groups) = q.get("config_groups").and_then(Value::as_object) {
            for g in groups.values() {
                let targets = g
                    .get("targets")
                    .and_then(Value::as_array)
                    .map(|t| t.iter().filter_map(Value::as_str).map(Matcher::parse).collect::<Result<Vec<_>>>())
                    .transpose()?
                    .unwrap_or_default();
                rules.push((targets, act_of(g)));
            }
        } else {
            // ModelOpt: one algorithm for every quantized layer.
            let algo = q.get("quant_algo").and_then(Value::as_str).unwrap_or("");
            default_act = match algo {
                "NVFP4" | "NVFP4_AWQ" => ActQuant::Nvfp4,
                "FP8" => ActQuant::Fp8Static,
                "FP8_PB_WO" | "W4A16_NVFP4" | "W4A16_AWQ" | "MXFP8" | "MXFP6_E2M3" | "MXFP6_E3M2" | "" => ActQuant::None,
                other => bail!("ModelOpt quant_algo {other} is not supported yet"),
            };
        }
        let ignore = q
            .get("ignore")
            .or_else(|| q.get("exclude_modules"))
            .and_then(Value::as_array)
            .map(|t| t.iter().filter_map(Value::as_str).map(Matcher::parse).collect::<Result<Vec<_>>>())
            .transpose()?
            .unwrap_or_default();
        let block = q.get("weight_block_size").and_then(Value::as_array).and_then(|b| match b.as_slice() {
            [n, k] => Some((n.as_u64()? as usize, k.as_u64()? as usize)),
            _ => None,
        });
        let mxfp6 = match q.get("quant_algo").and_then(Value::as_str) {
            Some("MXFP6_E2M3") => Some(Mxfp6::E2M3),
            Some("MXFP6_E3M2") => Some(Mxfp6::E3M2),
            _ => None,
        };
        Ok(Self {
            method, block, rules, ignore, default_act, mxfp6,
            bf16_as_mxfp8: false,
            bf16_quantized_count: AtomicUsize::new(0),
            bf16_quantized_bytes: AtomicU64::new(0),
        })
    }

    pub fn method(&self) -> &str {
        &self.method
    }

    pub fn set_bf16_as_mxfp8(&mut self, on: bool) {
        self.bf16_as_mxfp8 = on;
    }

    pub fn bf16_as_mxfp8(&self) -> bool {
        self.bf16_as_mxfp8
    }

    pub(crate) fn record_bf16_quantized(&self, bf16_bytes: u64) {
        self.bf16_quantized_count.fetch_add(1, Ordering::Relaxed);
        self.bf16_quantized_bytes.fetch_add(bf16_bytes, Ordering::Relaxed);
    }

    /// `(modules_converted, original_bf16_bytes)` converted on load via `--bf16-weights mxfp8`.
    pub fn bf16_quantized_stats(&self) -> (usize, u64) {
        (self.bf16_quantized_count.load(Ordering::Relaxed), self.bf16_quantized_bytes.load(Ordering::Relaxed))
    }

    fn act_for(&self, module: &str) -> ActQuant {
        if self.ignore.iter().any(|m| m.matches(module)) {
            return ActQuant::None;
        }
        for (targets, act) in &self.rules {
            if targets.iter().any(|m| m.matches(module)) {
                return act.clone();
            }
        }
        self.default_act.clone()
    }

    /// The scheme and tensor names of the linear module `module` (its name without `.weight`).
    pub fn resolve(&self, ckpt: &Checkpoint, module: &str) -> Result<(Scheme, WeightNames)> {
        let has = |suffix: &str| ckpt.get(&format!("{module}.{suffix}")).map(|t| t.dtype);
        let name = |suffix: &str| format!("{module}.{suffix}");
        let input_scale = ["input_scale", "input_global_scale"].iter().find(|s| has(s).is_some()).map(|s| name(s));
        let matrix = |suffix| -> Result<(usize, usize)> {
            let tensor = ckpt.info(&name(suffix))?;
            match *tensor.shape.as_slice() {
                [n, k] if n > 0 && k > 0 => Ok((n, k)),
                _ => bail!("{module}.{suffix}: expected a nonempty matrix, found {:?}", tensor.shape),
            }
        };
        let nvfp4_group = |weight| -> Result<usize> {
            let (rows, packed) = matrix(weight)?;
            let (scale_rows, scales) = matrix("weight_scale")?;
            let width = packed.checked_mul(2).ok_or_else(|| anyhow!("{module}: NVFP4 width overflows"))?;
            if rows != scale_rows || !width.is_multiple_of(scales) {
                bail!("{module}: NVFP4 scale matrix [{scale_rows}, {scales}] cannot cover [{rows}, {width}] values");
            }
            Ok(width / scales)
        };
        let (format, names) = if has("weight_packed") == Some(Dtype::U8) && has("weight_global_scale").is_some() {
            let group = nvfp4_group("weight_packed")?;
            (
                Format::Nvfp4 { group, global_inverse: true },
                WeightNames { weight: name("weight_packed"), scale: Some(name("weight_scale")), global: Some(name("weight_global_scale")), input_scale },
            )
        } else if has("weight") == Some(Dtype::U8) && has("weight_scale_2").is_some() {
            let group = nvfp4_group("weight")?;
            (
                Format::Nvfp4 { group, global_inverse: false },
                WeightNames { weight: name("weight"), scale: Some(name("weight_scale")), global: Some(name("weight_scale_2")), input_scale },
            )
        } else if let Some(encoding) = self.mxfp6
            && has("weight") == Some(Dtype::U8) && has("weight_scale") == Some(Dtype::U8) {
            let (n, packed) = matrix("weight")?;
            let (scale_n, scale_k) = matrix("weight_scale")?;
            if n != scale_n || scale_k.checked_mul(24) != Some(packed) {
                bail!("{module}: MXFP6 expects 24 packed bytes for every 32-value scale");
            }
            (Format::Mxfp6(encoding), WeightNames { weight: name("weight"), scale: Some(name("weight_scale")), global: None, input_scale })
        } else if has("weight") == Some(Dtype::U8) && has("weight_scale") == Some(Dtype::U8) {
            let (n, packed) = matrix("weight")?;
            let (sn, sk) = matrix("weight_scale")?;
            if sn != n || sk.checked_mul(16) != Some(packed) {
                bail!("{module}: MXFP4 requires 16 packed bytes per UE8M0 scale");
            }
            (Format::Mxfp4, WeightNames { weight: name("weight"), scale: Some(name("weight_scale")), global: None, input_scale })
        } else if has("weight") == Some(Dtype::Bf16) && has("qscale_weight").is_some() {
            let (n, k) = matrix("weight")?;
            let (sn, sk) = matrix("qscale_weight")?;
            if sn != n || sk.checked_mul(32) != Some(k) || has("qscale_weight") != Some(Dtype::F32) {
                bail!("{module}: expected FP32 qscale_weight with block size 1x32");
            }
            (Format::ScaledBf16, WeightNames { weight: name("weight"), scale: Some(name("qscale_weight")), global: None, input_scale })
        } else if has("weight") == Some(Dtype::F8E4m3) && has("weight_scale") == Some(Dtype::U8) {
            let (n, k) = matrix("weight")?;
            let (scale_n, scale_k) = matrix("weight_scale")?;
            if scale_n != n || scale_k.checked_mul(32) != Some(k) {
                bail!("{module}: MXFP8 scales [{scale_n}, {scale_k}] for a [{n}, {k}] weight");
            }
            (Format::Mxfp8, WeightNames { weight: name("weight"), scale: Some(name("weight_scale")), global: None, input_scale })
        } else if has("weight") == Some(Dtype::F8E4m3) {
            let (n, k) = matrix("weight")?;
            let (scale_name, inverse) = if has("weight_scale_inv").is_some() { (name("weight_scale_inv"), true) } else { (name("weight_scale"), false) };
            let s = ckpt.info(&scale_name)?;
            let format = if s.shape.len() == 2 && s.shape[1] > 1 {
                // the block from the config, else the power of two the scale grid implies (a 200-row weight with two
                // scale rows has blocks of 128, not 100); either must give the stored grid
                let (scale_n, scale_k) = (s.shape[0], s.shape[1]);
                if scale_n == 0 {
                    bail!("{module}: FP8 block scale rows must be positive");
                }
                let (bn, bk) = self.block.unwrap_or_else(|| (n.div_ceil(scale_n).next_power_of_two(), k.div_ceil(scale_k).next_power_of_two()));
                if bn == 0 || bk == 0 || n.div_ceil(bn) != s.shape[0] || k.div_ceil(bk) != s.shape[1] {
                    bail!("{module}: FP8 scales {:?} do not match {bn}x{bk} blocks of a [{n}, {k}] weight", s.shape);
                }
                Format::Fp8Block { block_n: bn, block_k: bk, scale_dtype: s.dtype, inverse }
            } else {
                if s.numel() != 1 && s.numel() != n {
                    bail!("{module}: expected one FP8 multiplier or {n} row multipliers, found {}", s.numel());
                }
                Format::Fp8Channel { per_tensor: s.numel() == 1 }
            };
            (format, WeightNames { weight: name("weight"), scale: Some(scale_name), global: None, input_scale })
        } else if let Some(d @ (Dtype::Bf16 | Dtype::F16 | Dtype::F32)) = has("weight") {
            (Format::Dense(d), WeightNames { weight: name("weight"), scale: None, global: None, input_scale: None })
        } else {
            return Err(anyhow!("{module}: no weight in a known format"));
        };
        let act = if matches!(format, Format::Dense(_)) { ActQuant::None } else { self.act_for(module) };
        Ok((Scheme { format, act }, names))
    }
}

/// Every E2M1 value is exactly representable in E4M3, including signed zeros.
/// The original UE8M0 scales pass through unchanged.
pub(crate) fn widen_mxfp4(packed: &[u8]) -> Vec<u8> {
    const LEVEL: [u8; 8] = [0, 0x30, 0x38, 0x3c, 0x40, 0x44, 0x48, 0x4c];
    let code = |n: u8| LEVEL[(n & 7) as usize] | ((n & 8) << 4);
    packed.iter().flat_map(|&v| [code(v), code(v >> 4)]).collect()
}

pub(crate) fn scaled_bf16_to_mxfp8(weights: &[u8], scales: &[u8]) -> Result<(Vec<u8>, Vec<u8>)> {
    if !scales.len().is_multiple_of(4) || weights.len() != scales.len() * 16 {
        bail!("invalid BF16 / FP32 scale lengths");
    }
    let mut codes = Vec::with_capacity(weights.len() / 2);
    let mut exponents = Vec::with_capacity(scales.len() / 4);
    for (block, bytes) in weights.chunks_exact(64).zip(scales.chunks_exact(4)) {
        let scale = f32::from_le_bytes(bytes.try_into()?);
        if !scale.is_normal() || scale <= 0.0 || scale.to_bits() & 0x7fffff != 0 {
            bail!("invalid MXFP8 scale {scale} at block {}", exponents.len());
        }
        exponents.push((scale.to_bits() >> 23) as u8);
        for pair in block.chunks_exact(2) {
            let x = half::bf16::from_le_bytes(pair.try_into()?).to_f32();
            if !x.is_finite() { bail!("nonfinite BF16 weight at {}", codes.len()); }
            let v = (x.abs() / scale).min(448.);
            // Normal E4M3 step is 2^(floor(log2(v))-3), subnormals have step 2^-9.
            let exp = (v.to_bits() >> 23).max(121);
            let step = f32::from_bits((exp - 3) << 23);
            let mag = (exp - 121) * 8 + (v / step).round_ties_even() as u32;
            codes.push(mag as u8 | ((x.to_bits() >> 24) as u8 & 128));
        }
    }
    Ok((codes, exponents))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mx_formats_preserve_codes_and_scales() -> Result<()> {
        let codes = widen_mxfp4(&[0x10,0x32,0x54,0x76,0x98,0xba,0xdc,0xfe]);
        assert_eq!(codes, [0,48,56,60,64,68,72,76,128,176,184,188,192,196,200,204]);
        let values = [0., -0., 0.5, 1., 1.0625, 1.1875, 448., -512., 1./512., 1./1024.];
        let mut bytes = values.into_iter().flat_map(|x| half::bf16::from_f32(x * 2.).to_le_bytes()).collect::<Vec<_>>();
        bytes.resize(64, 0);
        let (c,s) = scaled_bf16_to_mxfp8(&bytes, &2f32.to_le_bytes())?;
        assert_eq!(&c[..10], &[0,128,48,56,56,58,126,254,1,0]);
        assert_eq!(s,[128]);
        for v in [0., -1., 3., f32::INFINITY, f32::NAN] {
            assert!(scaled_bf16_to_mxfp8(&bytes,&v.to_le_bytes()).is_err());
        }
        Ok(())
    }

    #[test]
    fn malformed_packed_weight_scale_is_reported() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("blaze-quant-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&dir)?;
        let tested = (|| -> Result<()> {
            let quant = QuantConfig::from_model_config(&Value::Null, None)?;
            for (shape, scalars, valid) in [
                (vec![2, 2], 4, true),
                (vec![2, 0], 0, false),
                (vec![4], 4, false),
                (vec![1, 4], 4, false),
            ] {
                let header = serde_json::to_vec(&serde_json::json!({
                    "proj.weight": {"dtype": "U8", "shape": [2, 16], "data_offsets": [0, 32]},
                    "proj.weight_scale": {"dtype": "F8_E4M3", "shape": shape, "data_offsets": [32, 32 + scalars]},
                    "proj.weight_scale_2": {"dtype": "F32", "shape": [], "data_offsets": [32 + scalars, 36 + scalars]}
                }))?;
                let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
                bytes.extend(header);
                bytes.resize(bytes.len() + 36 + scalars, 0);
                std::fs::write(dir.join("model.safetensors"), bytes)?;
                let ckpt = Checkpoint::open(&dir)?;
                assert_eq!(quant.resolve(&ckpt, "proj").is_ok(), valid);
            }
            Ok(())
        })();
        std::fs::remove_dir_all(dir)?;
        tested
    }

    #[test]
    fn every_fp6_element_widens_to_e4m3_exactly() {
        let packed = (0..64u32).step_by(4).flat_map(|at| {
            let word = at | ((at + 1) << 6) | ((at + 2) << 12) | ((at + 3) << 18);
            let bytes = word.to_le_bytes();
            [bytes[0], bytes[1], bytes[2]]
        }).collect::<Vec<_>>();
        for (encoding, mantissa_bits, bias) in [(Mxfp6::E2M3, 3, 1), (Mxfp6::E3M2, 2, 3)] {
            for (code, value) in encoding.widen(&packed).into_iter().enumerate() {
                let exponent = ((code & 31) >> mantissa_bits) as i32;
                let fraction = (code & ((1 << mantissa_bits) - 1)) as f32 / (1 << mantissa_bits) as f32;
                let magnitude = if exponent == 0 { fraction * 2f32.powi(1 - bias) }
                    else { (1.0 + fraction) * 2f32.powi(exponent - bias) };
                let expected = if code & 32 == 0 { magnitude } else { -magnitude };
                let expanded = if value & 127 == 0 { 0.0 } else {
                    (1.0 + f32::from(value & 7) / 8.0) * 2f32.powi(i32::from((value & 127) >> 3) - 7)
                };
                let actual = if value & 128 == 0 { expanded } else { -expanded };
                assert_eq!(actual.to_bits(), expected.to_bits(), "{encoding:?}, code {code}");
            }
        }
    }
}

impl Format {
    pub fn describe(&self) -> String {
        match self {
            Format::Dense(d) => format!("{d:?}").to_lowercase(),
            Format::Fp8Block { block_n, block_k, .. } => format!("fp8 block {block_n}x{block_k}"),
            Format::Fp8Channel { per_tensor: true } => "fp8 per-tensor".into(),
            Format::Fp8Channel { per_tensor: false } => "fp8 per-channel".into(),
            Format::Mxfp4 => "mxfp4".into(),
            Format::ScaledBf16 => "bf16 -> mxfp8".into(),
            Format::Mxfp8 => "mxfp8".into(),
            Format::Mxfp6(encoding) => format!("mxfp6 {encoding:?}"),
            Format::Nvfp4 { group, .. } => format!("nvfp4 g{group}"),
        }
    }
}
