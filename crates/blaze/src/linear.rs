//! Checkpoint linear layers, grouped by shared input and storage format.
//! Tensor-parallel shards are cut before upload.

use crate::gpu::{DevBuf, Stream, check};
use crate::matmul::{Matmul, Nvfp4Rows};
use crate::quant::{Format, QuantConfig, WeightNames};
use crate::weights::{Checkpoint, Dtype};
use anyhow::{Context, Result, bail, ensure};
use blaze_sys as sys;
use std::borrow::Cow;
use std::ffi::c_int;
use std::ops::Range;

/// The part of a module this rank keeps.
#[derive(Clone, Debug)]
pub enum Cut {
    All,
    /// Output rows (column parallel), several ranges concatenated in order.
    Rows(Vec<Range<usize>>),
    /// Input columns (row parallel: the outputs are partial sums to all-reduce).
    Cols(Range<usize>),
}

impl Cut {
    fn regions(&self, name: &str, rows: usize, cols: usize) -> Result<(Vec<Range<usize>>, Range<usize>)> {
        let (output, input) = match self {
            Self::All => (vec![0..rows], 0..cols),
            Self::Rows(ranges) => (ranges.clone(), 0..cols),
            Self::Cols(range) => (vec![0..rows], range.clone()),
        };
        ensure!(output.iter().all(|r| r.start <= r.end && r.end <= rows)
            && input.start <= input.end && input.end <= cols,
            "{name}: cut {self:?} outside [{rows}, {cols}]");
        Ok((output, input))
    }
}

pub(crate) struct Bf16Matrix {
    pub(crate) weight: DevBuf,
    pub(crate) rows: usize,
    pub(crate) cols: usize,
}

impl Bf16Matrix {
    fn allocate(rows: usize, cols: usize) -> Result<Self> {
        let bytes = rows.checked_mul(cols).and_then(|n| n.checked_mul(2)).context("BF16 matrix size overflows")?;
        Ok(Self { weight: DevBuf::new(bytes)?, rows, cols })
    }

    fn tensor<'a>(ckpt: &'a Checkpoint, name: &str, rows: usize, cols: usize) -> Result<&'a [u8]> {
        let info = ckpt.info(name)?;
        ensure!(info.dtype == Dtype::Bf16 && info.shape == [rows, cols],
            "{name}: expected BF16 [{rows}, {cols}], found {:?} {:?}", info.dtype, info.shape);
        ckpt.bytes(name)
    }

    pub(crate) fn load(ckpt: &Checkpoint, name: &str, rows: usize, cols: usize) -> Result<Self> {
        let weight = DevBuf::from_slice(Self::tensor(ckpt, name, rows, cols)?)?;
        Ok(Self { weight, rows, cols })
    }

    pub(crate) fn stack(ckpt: &Checkpoint, names: &[(&str, usize)], cols: usize) -> Result<Self> {
        Self::stack_cuts(ckpt, names.iter().map(|&(name, rows)| (name, rows, Cut::All)), cols)
    }

    pub(crate) fn stack_cuts<'a>(
        ckpt: &Checkpoint, tensors: impl IntoIterator<Item = (&'a str, usize, Cut)>, cols: usize,
    ) -> Result<Self> {
        let tensors = tensors.into_iter().map(|(name, rows, cut)| {
            let raw = Self::tensor(ckpt, name, rows, cols)?;
            let (rows, cols) = cut.regions(name, rows, cols)?;
            Ok((raw, rows, cols))
        }).collect::<Result<Vec<_>>>()?;
        let width = tensors.first().context("BF16 projection needs at least one tensor")?.2.len();
        ensure!(width > 0 && tensors.iter().all(|(_, _, cols)| cols.len() == width),
            "stacked BF16 projections must have the same nonzero input width");
        let rows = tensors.iter().flat_map(|(_, rows, _)| rows).try_fold(0usize, |sum, rows| sum.checked_add(rows.len()))
            .context("stacked BF16 rows overflow")?;
        let matrix = Self::allocate(rows, width)?;
        let mut offset = 0;
        for (raw, rows, input) in tensors {
            let bytes = cut_rows(raw, cols * 2, &rows, input.start * 2..input.end * 2);
            matrix.weight.upload_at(offset, &bytes)?;
            offset += bytes.len();
        }
        Ok(matrix)
    }

    pub(crate) fn from_bf16(weight: &[u16], rows: usize, cols: usize) -> Result<Self> {
        ensure!(rows.checked_mul(cols) == Some(weight.len()), "invalid BF16 matrix shape");
        Ok(Self { weight: DevBuf::from_slice(weight)?, rows, cols })
    }
}

#[cfg(test)]
mod bf16_tests {
    use super::*;

    #[test]
    #[ignore = "requires CUDA"]
    fn packed_bf16_weights_keep_rank_local_rows_and_columns() -> Result<()> {
        crate::gpu::set_device(0)?;
        let dir = std::env::temp_dir().join(format!("blaze-linear-test-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&dir)?;
        let test = (|| -> Result<()> {
            let header = serde_json::to_vec(&serde_json::json!({
                "q": {"dtype": "BF16", "shape": [4, 4], "data_offsets": [0, 32]},
                "gate": {"dtype": "BF16", "shape": [4, 4], "data_offsets": [32, 64]}
            }))?;
            let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
            bytes.extend(header);
            bytes.extend((0..32u16).flat_map(u16::to_le_bytes));
            std::fs::write(dir.join("model.safetensors"), bytes)?;
            let ckpt = Checkpoint::open(&dir)?;
            let packed = Bf16Matrix::stack_cuts(&ckpt, [
                ("q", 4, Cut::Rows(vec![2..4])),
                ("gate", 4, Cut::Rows(vec![2..4])),
            ], 4)?;
            assert_eq!((packed.rows, packed.cols), (4, 4));
            assert_eq!(packed.weight.download::<u16>(16)?, (8..16).chain(24..32).collect::<Vec<_>>());
            let output = Bf16Matrix::stack_cuts(&ckpt, [("q", 4, Cut::Cols(2..4))], 4)?;
            assert_eq!((output.rows, output.cols), (4, 2));
            assert_eq!(output.weight.download::<u16>(8)?, [2, 3, 6, 7, 10, 11, 14, 15]);
            Ok(())
        })();
        std::fs::remove_dir_all(&dir)?;
        test
    }

    #[test]
    fn fp8_e4m3fn_encoding_bounds_and_accuracy() {
        assert_eq!(f32_to_e4m3fn(0.0), 0x00);
        assert_eq!(f32_to_e4m3fn(-0.0), 0x80);
        assert_eq!(f32_to_e4m3fn(1.0), 0x38);
        assert_eq!(f32_to_e4m3fn(-1.0), 0xB8);
        assert_eq!(f32_to_e4m3fn(448.0), 0x7E);
        assert_eq!(f32_to_e4m3fn(1000.0), 0x7E);
        assert_eq!(f32_to_e4m3fn(-1000.0), 0xFE);
        assert_eq!(f32_to_e4m3fn(f32::NAN), 0x00);
        // Never emit NaN codes 0x7F / 0xFF
        for i in -5000..=5000 {
            let c = f32_to_e4m3fn(i as f32 * 0.12345);
            assert_ne!(c & 0x7F, 0x7F);
        }
    }

    #[test]
    fn bf16_to_mxfp8_eligibility_keeps_heads_routers_and_small_gates_exact() {
        // Large eligible projections
        assert!(bf16_to_mxfp8_eligible("layers.0.attention.wq", 3072, 3072));
        assert!(bf16_to_mxfp8_eligible("layers.0.attention.wk", 9216, 3072));
        assert!(bf16_to_mxfp8_eligible("layers.0.attention.wo", 3072, 1536));
        assert!(bf16_to_mxfp8_eligible("layers.5.routed_expert_down_proj", 768, 3072));
        assert!(bf16_to_mxfp8_eligible("layers.5.routed_expert_up_proj", 3072, 768));
        assert!(bf16_to_mxfp8_eligible("model.layers.0.mlp.gate_proj", 4096, 2048));
        // Vocabulary heads, embeddings, routers stay BF16
        assert!(!bf16_to_mxfp8_eligible("lm_head", 262144, 3072));
        assert!(!bf16_to_mxfp8_eligible("output", 262144, 3072));
        assert!(!bf16_to_mxfp8_eligible("tok_embeddings", 262144, 3072));
        assert!(!bf16_to_mxfp8_eligible("model.embed_tokens", 151936, 4096));
        assert!(!bf16_to_mxfp8_eligible("layers.5.gate", 512, 3072));
        assert!(!bf16_to_mxfp8_eligible("model.layers.0.mlp.gate", 512, 2048));
        assert!(!bf16_to_mxfp8_eligible("layers.0.mlp.router", 512, 2048));
        // Small/sensitive gates and unaligned shapes stay BF16
        assert!(!bf16_to_mxfp8_eligible("layers.0.attention.w_decay", 24, 3072));
        assert!(!bf16_to_mxfp8_eligible("layers.0.attention.w_beta", 72, 3072));
        assert!(!bf16_to_mxfp8_eligible("layers.4.attention.indexer.wk", 128, 3072));
        assert!(!bf16_to_mxfp8_eligible("layers.4.attention.indexer.weights_proj", 4, 3072));
        assert!(!bf16_to_mxfp8_eligible("layers.0.bad_k", 1024, 1000));
        assert!(!bf16_to_mxfp8_eligible("layers.0.bad_n", 1000, 1024));
    }
}

/// Load-time storage format for eligible large plain-BF16 linear weights (`--bf16-weights`).
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default, clap::ValueEnum)]
pub enum Bf16Weights {
    /// Keep BF16 weights in exact BF16 as stored in the checkpoint (default).
    #[default]
    Bf16,
    /// Quantize large eligible BF16 linear weights (excluding LM head, embeddings, routers, and small gates)
    /// to OCP MXFP8 on GPU at load time (~47% smaller VRAM footprint, W8A16 decode & native MXFP8 prefill on SM120a).
    Mxfp8,
}

impl Bf16Weights {
    pub fn name(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Mxfp8 => "mxfp8",
        }
    }
}

/// Whether a plain BF16 linear module `[n, k]` (local shard dimensions) is eligible for load-time OCP MXFP8
/// quantization under `--bf16-weights mxfp8`. Keeps vocabulary heads, embeddings, MoE routers, and small/sensitive
/// control projections (e.g. recurrent decay/beta gates, indexer keys/weights) in exact BF16.
pub(crate) fn bf16_to_mxfp8_eligible(name: &str, n: usize, k: usize) -> bool {
    if n < 512 || k < 512 || !n.is_multiple_of(64) || !k.is_multiple_of(128) {
        return false;
    }
    let tail = name.rsplit('.').next().unwrap_or(name);
    !matches!(
        tail,
        "lm_head" | "output" | "embed_tokens" | "tok_embeddings" | "gate" | "router" | "shared_expert_gate"
    )
}

enum Store {
    Bf16(Bf16Matrix),
    /// `f16`: the FP16-accumulate GEMV may take it (no NaN scale), its block scales times 2^-wshift (the largest to <= 1);
    /// `act4`: the checkpoint is calibrated for NVFP4 activations of it (W4A4)
    Nvfp4 { codes: DevBuf, scales: DevBuf, alpha: DevBuf, f16: bool, wshift: i32, act4: bool },
    /// E4M3 codes [n, k], optional FP32 scales per [block_n, 128] block, FP32 multiplier per row.
    Fp8 { codes: DevBuf, block_scale: Option<DevBuf>, block_n: usize, alpha: DevBuf },
    /// MXFP8: E4M3 codes [n, k], E8M0 scales [n, k / 32].
    Mxfp8 { codes: DevBuf, scales: DevBuf },
}

/// How a module is kept on the GPU; consecutive modules of one kind share a part.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Nvfp4,
    Fp8Channel,
    Fp8Block(usize),
    Mxfp8,
    Bf16,
}

struct Part {
    store: Store,
    /// First output column of the part.
    col: usize,
    n: usize,
}

pub struct Linear {
    parts: Vec<Part>,
    pub n: usize,
    pub k: usize,
    /// NVFP4 parts the W4A16 GEMM takes (their scales fit FP16) keep 16-bit inputs on many rows whatever the route: a
    /// projection whose output persists (the KV cache, a recurrent state) is computed without the activations' FP4
    /// rounding (Options::prefill_a16); other parts stay W4A4, since widening them every chunk costs far more
    pub a16: bool,
}

/// What every linear launch needs: the cuBLAS handle and the scratch matrix NVFP4 weights are widened into for
/// inputs longer than the GEMV serves.
pub struct LinCtx {
    pub gemm: *mut sys::blz_gemm,
    pub scratch: *mut u16,
    pub scratch_elems: usize,
    /// launch configurations of the tensor-core GEMVs measured for this device (tune.rs)
    pub tune: std::sync::Arc<crate::tune::Tuning>,
    /// how NVFP4 weights compute inputs of more rows than the GEMV takes (prefill), and whether this GPU and build
    /// have the FP4 tensor cores (W4A4)
    pub route: GemmRoute,
    pub w4a4: bool,
    /// whether this GPU and build have native block-scaled MXFP8 tensor cores (SM120a)
    pub mxfp8_gemm: bool,
}

/// The compute of NVFP4 linear layers on many rows (`--gemm`), chosen from the GPU's tensor cores and the checkpoint.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum GemmRoute {
    /// W4A4 on FP4 tensor cores where the GPU has them and the checkpoint is calibrated for NVFP4 activations, else
    /// BF16
    #[default]
    Auto,
    /// W4A4 wherever the GPU has FP4 tensor cores (activations quantized whatever the calibration)
    Nvfp4,
    /// W4A16 on FP16 tensor cores (FP16 accumulation within 128 values of K), every GPU since SM80
    Fp16,
    /// weights widened to BF16, cuBLAS (exact for the stored weight)
    Bf16,
}

impl std::str::FromStr for GemmRoute {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, String> {
        match s {
            "auto" => Ok(Self::Auto),
            "nvfp4" | "w4a4" => Ok(Self::Nvfp4),
            "fp16" | "w4a16" => Ok(Self::Fp16),
            "bf16" => Ok(Self::Bf16),
            other => Err(format!("--gemm {other}: auto, nvfp4, fp16 or bf16")),
        }
    }
}

impl LinCtx {
    pub(crate) fn bind(gemm: *mut sys::blz_gemm, scratch: *mut u16, scratch_elems: usize, rank: usize, route: GemmRoute) -> Self {
        Self { gemm, scratch, scratch_elems, route, tune: std::sync::Arc::new(crate::tune::Tuning::open(rank)),
            w4a4: crate::matmul::Nvfp4Rows::supported(),
            mxfp8_gemm: unsafe { sys::blz_mxfp8_gemm_supported() != 0 } }
    }

    /// Native SM120a block-scaled MXFP8 GEMM for shape [n, k]: enabled when the GPU supports it and either the
    /// per-GPU tuner measured it faster than dequant+cuBLAS BF16 or tuning has no cached entry yet (--gemm bf16 disables).
    fn use_mxfp8_gemm(&self, n: usize, k: usize) -> bool {
        self.mxfp8_gemm && k % 64 == 0 && self.route != GemmRoute::Bf16
            && (!self.tune.has(crate::tune::Kernel::Mxfp8Gemm, n, k, 0)
                || self.tune.get(crate::tune::Kernel::Mxfp8Gemm, n, k, 0).0 == 1)
    }


    /// W4A4 for a weight (`act4`: its checkpoint calibrated NVFP4 activations).
    fn use_w4a4(&self, act4: bool) -> bool {
        self.w4a4 && match self.route {
            GemmRoute::Auto => act4,
            GemmRoute::Nvfp4 => true,
            GemmRoute::Fp16 | GemmRoute::Bf16 => false,
        }
    }

    /// The W4A16 GEMM for an NVFP4 weight of shape [n, k] (`f16`: its scales allow it): asked for, or measured faster
    /// than widening (tune.rs) under auto, or the fallback of nvfp4 on a GPU without FP4 tensor cores.
    fn use_gemm16(&self, f16: bool, n: usize, k: usize) -> bool {
        f16 && k % 128 == 0 && match self.route {
            GemmRoute::Fp16 => true,
            GemmRoute::Bf16 => false,
            GemmRoute::Auto | GemmRoute::Nvfp4 => self.tune.get(crate::tune::Kernel::Nvfp4Gemm16, n, k, 0).0 == 1,
        }
    }

    /// The route in words, for the load log.
    pub fn describe(&self) -> String {
        match (self.route, self.w4a4) {
            (GemmRoute::Bf16, _) => "BF16 (weights widened, cuBLAS): --gemm bf16".into(),
            (GemmRoute::Fp16, _) => "W4A16 on the FP16 tensor cores: --gemm fp16".into(),
            (_, false) => "W4A16 on the FP16 tensor cores where the tuner measured it faster than BF16 (no FP4 tensor cores: SM120a)".into(),
            (GemmRoute::Nvfp4, true) => "W4A4 on the FP4 tensor cores for every NVFP4 weight: --gemm nvfp4".into(),
            (GemmRoute::Auto, true) => {
                "W4A4 on the FP4 tensor cores where the checkpoint calibrated NVFP4 activations, else W4A16 or BF16 as measured".into()
            }
        }
    }
}

/// Rows `rows` of a row-major tensor with `row_bytes` per row, bytes `cols` of each.
fn cut_rows<'a>(raw: &'a [u8], row_bytes: usize, rows: &[Range<usize>], cols: Range<usize>) -> Cow<'a, [u8]> {
    if cols.start == 0 && cols.end == row_bytes && rows.len() == 1 {
        return Cow::Borrowed(&raw[rows[0].start * row_bytes..rows[0].end * row_bytes]);
    }
    let mut v = Vec::with_capacity(rows.iter().map(|r| r.len()).sum::<usize>() * cols.len());
    for r in rows {
        for i in r.clone() {
            v.extend_from_slice(&raw[i * row_bytes + cols.start..i * row_bytes + cols.end]);
        }
    }
    Cow::Owned(v)
}

struct Module {
    name: String,
    format: Format,
    names: WeightNames,
    rows: Vec<Range<usize>>,
    cols: Range<usize>,
    /// Rows kept.
    n: usize,
    /// calibrated for NVFP4 activations
    act4: bool,
    /// plain BF16 weight quantized to OCP MXFP8 at load time (`--bf16-weights mxfp8`)
    bf16_as_mxfp8: bool,
}

impl Module {
    fn kind(&self) -> Kind {
        if self.bf16_as_mxfp8 {
            return Kind::Mxfp8;
        }
        match &self.format {
            Format::Nvfp4 { .. } => Kind::Nvfp4,
            Format::Fp8Channel { .. } => Kind::Fp8Channel,
            Format::Fp8Block { block_n, block_k: 128, inverse: false, .. } => Kind::Fp8Block(*block_n),
            Format::Mxfp4 | Format::ScaledBf16 | Format::Mxfp8 | Format::Mxfp6(_) => Kind::Mxfp8,
            _ => Kind::Bf16,
        }
    }
}

fn to_f32(raw: &[u8], dtype: Dtype) -> Result<Vec<f32>> {
    Ok(match dtype {
        Dtype::F32 => raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
        Dtype::Bf16 => raw.chunks_exact(2).map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
        Dtype::F16 => raw.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
        other => bail!("scales in {other:?}"),
    })
}

/// An NVFP4 weight part for the tensor-core GEMV.
pub(crate) struct Nvfp4Ref {
    pub codes: *const u8,
    pub scales: *const u8,
    pub alpha: *const f32,
    pub f16: bool,
    pub wshift: i32,
    pub n: usize,
    pub k: usize,
}

/// `m` <= BLZ_NVFP4_MMA_MAX_ROWS rows through the tensor-core GEMV the tuner picked for them (FP16 or FP32
/// accumulation); `x16`: the FP16 inputs if an earlier call already made them for the same rows.
#[allow(clippy::too_many_arguments)]
pub(crate) fn nvfp4_mma(ctx: &LinCtx, w: &Nvfp4Ref, x: *const u16, ldx: usize, m: usize, o: *mut u16, ldo: usize, s: &Stream,
                        x16: &mut Option<(*const u16, usize, *mut u16, *mut i32)>) -> Result<()> {
    let (n, k) = (w.n, w.k);
    let (s16, t16) = if w.f16 && crate::tune::f16_enabled() { ctx.tune.get(crate::tune::Kernel::Nvfp4F16, n, k, m) } else { (0, 0) };
    if s16 > 0 && m * k + 2 * m + 8 <= ctx.scratch_elems {
        let (xh, sh) = match *x16 {
            Some((key, rows, xh, sh)) if key == x && rows == m => (xh, sh),
            _ => {
                let v = (ctx.scratch, unsafe { ctx.scratch.add((m * k).next_multiple_of(8)) }.cast::<i32>());
                check(unsafe { sys::blz_nvfp4_f16_rows(x, ldx as i64, m as c_int, k as c_int, v.0, v.1, s.0) }, "f16 rows")?;
                *x16 = Some((x, m, v.0, v.1));
                v
            }
        };
        return check(
            unsafe {
                sys::blz_nvfp4_gemv_mma_f16_cfg(xh, sh, w.codes, w.scales, w.alpha, o, ldo as i64, m as c_int, n as c_int, k as c_int, w.wshift,
                                                s16, t16, s.0)
            },
            "blz_nvfp4_gemv_mma_f16",
        );
    }
    let (split, tiles) = ctx.tune.get(crate::tune::Kernel::Nvfp4, n, k, m);
    let product = Matmul { input: x, output: o, rows: m, columns: n, inner: k, input_stride: ldx, output_stride: ldo };
    unsafe { product.nvfp4(w.codes, w.scales, w.alpha, split, tiles, s) }
}

/// Round-to-nearest-even finite float to IEEE FP8 E4M3FN (max 448.0, never emits NaN 0x7F/0xFF).
fn f32_to_e4m3fn(v: f32) -> u8 {
    if !v.is_finite() {
        return 0;
    }
    let sign = if v.is_sign_negative() { 0x80u8 } else { 0u8 };
    let a = v.abs().min(448.0f32);
    if a == 0.0 {
        return sign;
    }
    let bits = a.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let mant = bits & 0x7F_FFFF;
    if exp < -9 {
        return sign;
    }
    if exp < -6 {
        // Subnormal in E4M3FN: value = m * 2^-9, m in 0..8
        let shift = -6 - exp; // 1..=3
        let sig = (1u32 << 23) | mant; // 1.mant * 2^23
        let total_shift = 20 + shift; // 21..=23
        let half_lsb = 1u32 << (total_shift - 1);
        let q = sig >> total_shift;
        let rem = sig & ((1u32 << total_shift) - 1);
        let rounded = if rem > half_lsb || (rem == half_lsb && (q & 1) != 0) { q + 1 } else { q };
        return sign | (rounded as u8);
    }
    // Normal in E4M3FN: unbiased exp in -6..=8, biased e in 1..=15
    let mut e = (exp + 7) as u32;
    let q = mant >> 20;
    let rem = mant & 0xF_FFFF;
    let mut m = if rem > 0x8_0000 || (rem == 0x8_0000 && (q & 1) != 0) { q + 1 } else { q };
    if m == 8 {
        m = 0;
        e += 1;
    }
    if e > 15 || (e == 15 && m >= 7) {
        return sign | 0x7Eu8; // max finite = 448.0
    }
    sign | ((e as u8) << 3) | (m as u8)
}

impl Linear {
    /// A layer with no weights (`run` writes nothing): a part of the model another pipeline stage computes.
    pub fn empty(n: usize, k: usize) -> Self {
        Self { parts: Vec::new(), n, k, a16: false }
    }

    /// Load BF16 `modules` quantized on-the-fly to per-row FP8 E4M3FN (halves VRAM & GEMV bandwidth for drafters).
    /// Falls back to standard `Linear::load` if any module is not BF16 or `k` is not a multiple of 128.
    pub fn load_bf16_as_fp8(ckpt: &Checkpoint, quant: &QuantConfig, modules: &[(String, Cut)], s: &Stream) -> Result<Self> {
        ensure!(!modules.is_empty(), "a linear projection needs at least one tensor");
        let mut specs = Vec::with_capacity(modules.len());
        let mut k_local = None;
        let mut total_n = 0usize;
        for (name, cut) in modules {
            let wname = format!("{name}.weight");
            let Ok(info) = ckpt.info(&wname) else {
                return Self::load(ckpt, quant, modules, s);
            };
            if info.dtype != Dtype::Bf16 || info.shape.len() < 2 {
                return Self::load(ckpt, quant, modules, s);
            }
            let full_n = info.shape[0];
            let full_k: usize = info.shape[1..].iter().product();
            let (rows, cols) = cut.regions(name, full_n, full_k)?;
            let k = cols.len();
            if !k.is_multiple_of(128) || *k_local.get_or_insert(k) != k {
                return Self::load(ckpt, quant, modules, s);
            }
            let n: usize = rows.iter().map(|r| r.len()).sum();
            total_n += n;
            specs.push((wname, full_k, rows, cols, n));
        }
        let k = k_local.unwrap();
        let mut codes_host = vec![0u8; total_n * k];
        let mut alpha_host = vec![0f32; total_n];
        let mut out_row = 0usize;
        for (wname, full_k, rows, cols, _n) in specs {
            let raw = ckpt.bytes(&wname)?;
            for rr in rows {
                for r in rr {
                    let row_off = (r * full_k + cols.start) * 2;
                    let slice = &raw[row_off..row_off + k * 2];
                    let mut amax = 0.0f32;
                    for c in slice.chunks_exact(2) {
                        let v = half::bf16::from_le_bytes([c[0], c[1]]).to_f32().abs();
                        if v > amax {
                            amax = v;
                        }
                    }
                    let scale = if amax > 0.0 { amax / 448.0f32 } else { 1.0f32 };
                    let inv = 1.0f32 / scale;
                    alpha_host[out_row] = scale;
                    let dst = &mut codes_host[out_row * k..(out_row + 1) * k];
                    for (d, c) in dst.iter_mut().zip(slice.chunks_exact(2)) {
                        let v = half::bf16::from_le_bytes([c[0], c[1]]).to_f32();
                        *d = f32_to_e4m3fn(v * inv);
                    }
                    out_row += 1;
                }
            }
        }
        let codes = DevBuf::from_slice(&codes_host)?;
        let alpha = DevBuf::from_slice(&alpha_host)?;
        let part = Part {
            store: Store::Fp8 { codes, block_scale: None, block_n: 1, alpha },
            col: 0,
            n: total_n,
        };
        Ok(Self { parts: vec![part], n: total_n, k, a16: false })
    }

    /// Load `modules` (name without `.weight`, cut) stacked in order.
    pub fn load(ckpt: &Checkpoint, quant: &QuantConfig, modules: &[(String, Cut)], s: &Stream) -> Result<Self> {
        Self::load_with_quant(ckpt, quant, modules, s, true)
    }

    /// Load `modules` preserving exact checkpoint BF16 precision (ignoring `--bf16-weights mxfp8`),
    /// used by precision-sensitive recurrent mixers (GDN / GDP / SSM) whose rolling state accumulates error.
    pub fn load_exact(ckpt: &Checkpoint, quant: &QuantConfig, modules: &[(String, Cut)], s: &Stream) -> Result<Self> {
        Self::load_with_quant(ckpt, quant, modules, s, false)
    }

    fn load_with_quant(
        ckpt: &Checkpoint, quant: &QuantConfig, modules: &[(String, Cut)], s: &Stream, allow_bf16_quant: bool,
    ) -> Result<Self> {
        ensure!(!modules.is_empty(), "a linear projection needs at least one tensor");
        let mut mods = Vec::with_capacity(modules.len());
        let mut k_local = None;
        for (name, cut) in modules {
            let (scheme, names) = quant.resolve(ckpt, name)?;
            let info = ckpt.info(&names.weight)?;
            ensure!(info.shape.len() >= 2, "{name}: expected a weight matrix, found {:?}", info.shape);
            let full_n = info.shape[0];
            let full_k = match scheme.format {
                Format::Nvfp4 { group, .. } => {
                    if group != 16 {
                        bail!("{name}: NVFP4 group {group} (16 supported)");
                    }
                    info.shape[1] * 2
                }
                Format::Mxfp4 => info.shape[1] * 2,
                Format::Mxfp6(_) => info.shape[1] / 3 * 4,
                _ => info.shape[1..].iter().product(),
            };
            let (rows, cols) = cut.regions(name, full_n, full_k)?;
            let k = cols.len();
            if *k_local.get_or_insert(k) != k {
                bail!("stacked modules {modules:?} have different input sizes");
            }
            let n = rows.iter().map(|r| r.len()).sum();
            let act4 = scheme.act == crate::quant::ActQuant::Nvfp4;
            let bf16_as_mxfp8 = allow_bf16_quant
                && quant.bf16_as_mxfp8()
                && matches!(scheme.format, Format::Dense(Dtype::Bf16))
                && bf16_to_mxfp8_eligible(name, n, k);
            if bf16_as_mxfp8 {
                quant.record_bf16_quantized((n * k * 2) as u64);
            }
            mods.push(Module { name: name.clone(), format: scheme.format, names, rows, cols, n, act4, bf16_as_mxfp8 });
        }
        let k = k_local.unwrap();
        let mut parts = Vec::new();
        let mut col = 0;
        let mut i = 0;
        while i < mods.len() {
            let mut j = i + 1;
            while j < mods.len() && mods[j].kind() == mods[i].kind() {
                j += 1;
            }
            let group = &mods[i..j];
            let n: usize = group.iter().map(|m| m.n).sum();
            let store = match mods[i].kind() {
                Kind::Nvfp4 => Self::load_nvfp4(ckpt, group, n, k)?,
                Kind::Fp8Channel | Kind::Fp8Block(_) if k % 128 == 0 => Self::load_fp8(ckpt, group, n, k, mods[i].kind())?,
                Kind::Mxfp8 =>
                    Self::load_mxfp8(ckpt, group, n, k, s)?,
                _ => Self::load_16bit(ckpt, group, n, k, s)?,
            };
            parts.push(Part { store, col, n });
            col += n;
            i = j;
        }
        Ok(Self { parts, n: col, k, a16: false })
    }

    fn load_nvfp4(ckpt: &Checkpoint, group: &[Module], n: usize, k: usize) -> Result<Store> {
        if k % 32 != 0 {
            bail!("{}: NVFP4 input size {k} is not a multiple of 32", group[0].name);
        }
        let codes = DevBuf::new(n * k / 2)?;
        let scales = DevBuf::new(n * k / 16)?;
        let mut alpha = Vec::with_capacity(n);
        let mut row = 0;
        let (mut f16, mut smax) = (true, 0u8);
        for m in group {
            let Format::Nvfp4 { global_inverse, .. } = m.format else { unreachable!() };
            if m.cols.start % 32 != 0 {
                bail!("{}: column cut {:?} is not aligned to 32", m.name, m.cols);
            }
            let full_k = ckpt.info(&m.names.weight)?.shape[1] * 2;
            let c = cut_rows(ckpt.bytes(&m.names.weight)?, full_k / 2, &m.rows, m.cols.start / 2..m.cols.end / 2);
            let sc = cut_rows(ckpt.bytes(m.names.scale.as_ref().unwrap())?, full_k / 16, &m.rows, m.cols.start / 16..m.cols.end / 16);
            codes.upload_at(row * k / 2, &c)?;
            scales.upload_at(row * k / 16, &sc)?;
            // positive E4M3 bytes order as their values (0x7f: NaN)
            f16 &= sc.iter().all(|&b| b & 0x7f != 0x7f);
            smax = smax.max(sc.iter().map(|&b| b & 0x7f).max().unwrap_or(0));
            let g_name = m.names.global.as_ref().unwrap();
            let g = f32::from_le_bytes(ckpt.bytes(g_name)?[..4].try_into()?);
            let a = if global_inverse { 1.0 / g } else { g };
            alpha.extend(std::iter::repeat_n(a, m.n));
            row += m.n;
        }
        // the power of two that takes the largest block scale to <= 1 (E4M3: exponent bits 6..3, bias 7)
        let wshift = if smax > 0x38 { ((smax >> 3) as i32 - 7) + i32::from(smax & 7 != 0) } else { 0 };
        let act4 = group.iter().all(|m| m.act4);
        Ok(Store::Nvfp4 { codes, scales, alpha: DevBuf::from_slice(&alpha)?, f16, wshift, act4 })
    }

    fn load_fp8(ckpt: &Checkpoint, group: &[Module], n: usize, k: usize, kind: Kind) -> Result<Store> {
        let codes = DevBuf::new(n * k)?;
        let block_n = if let Kind::Fp8Block(bn) = kind { bn } else { 0 };
        let mut alpha = Vec::with_capacity(n);
        let mut blocks = Vec::new();
        let mut row = 0;
        for m in group {
            let info = ckpt.info(&m.names.weight)?;
            let full_k = info.shape[1];
            let raw = cut_rows(ckpt.bytes(&m.names.weight)?, full_k, &m.rows, m.cols.clone());
            codes.upload_at(row * k, &raw)?;
            let si = ckpt.info(m.names.scale.as_ref().unwrap())?;
            let sc = to_f32(ckpt.bytes(m.names.scale.as_ref().unwrap())?, si.dtype)?;
            match m.format {
                Format::Fp8Channel { per_tensor: true } => alpha.extend(std::iter::repeat_n(sc[0], m.n)),
                Format::Fp8Channel { per_tensor: false } => {
                    for r in &m.rows {
                        alpha.extend_from_slice(&sc[r.clone()]);
                    }
                }
                _ => {
                    // [ceil(N / block_n), ceil(K / 128)] scales: whole blocks of rows and columns only
                    if m.rows.iter().any(|r| r.start % block_n != 0 || r.end % block_n != 0) || m.cols.start % 128 != 0 {
                        bail!("{}: FP8 block cut {:?} / {:?} not aligned to the {}x128 blocks", m.name, m.rows, m.cols, block_n);
                    }
                    let kb_full = full_k.div_ceil(128);
                    for r in &m.rows {
                        for br in r.start / block_n..r.end / block_n {
                            blocks.extend_from_slice(&sc[br * kb_full + m.cols.start / 128..br * kb_full + m.cols.end.div_ceil(128)]);
                        }
                    }
                    alpha.extend(std::iter::repeat_n(1.0f32, m.n));
                }
            }
            row += m.n;
        }
        let block_scale = if block_n > 0 { Some(DevBuf::from_slice(&blocks)?) } else { None };
        Ok(Store::Fp8 { codes, block_scale, block_n: block_n.max(1), alpha: DevBuf::from_slice(&alpha)? })
    }

    fn load_mxfp8(ckpt: &Checkpoint, group: &[Module], n: usize, k: usize, s: &Stream) -> Result<Store> {
        let codes = DevBuf::new(n * k)?;
        let scales = DevBuf::new(n * k / 32)?;
        let mut row = 0;
        for m in group {
            if m.cols.start % 32 != 0 || m.cols.end % 32 != 0 {
                bail!("{}: MXFP8 column cut {:?} not aligned to the 32-value blocks", m.name, m.cols);
            }
            let info = ckpt.info(&m.names.weight)?;
            let stored_k = info.shape[1];
            let source = ckpt.bytes(&m.names.weight)?;
            if m.format == Format::Dense(Dtype::Bf16) {
                let full_k: usize = info.shape[1..].iter().product();
                let raw = cut_rows(source, full_k * 2, &m.rows, m.cols.start * 2..m.cols.end * 2);
                let tmp = DevBuf::from_slice(&raw)?;
                check(
                    unsafe {
                        sys::blz_mxfp8_quant_rows(
                            tmp.ptr(),
                            k as i64,
                            m.n as c_int,
                            k as c_int,
                            codes.at(row * k),
                            scales.at(row * k / 32),
                            s.0,
                        )
                    },
                    "blz_mxfp8_quant_rows (bf16 weight)",
                )?;
                s.sync()?;
                row += m.n;
                continue;
            }
            if m.format == Format::ScaledBf16 {
                let w = cut_rows(source, stored_k * 2, &m.rows, m.cols.start * 2..m.cols.end * 2);
                let sc = cut_rows(ckpt.bytes(m.names.scale.as_ref().unwrap())?, stored_k / 8,
                    &m.rows, m.cols.start / 8..m.cols.end / 8);
                let (q, e) = crate::quant::scaled_bf16_to_mxfp8(&w, &sc)?;
                codes.upload_at(row * k, &q)?;
                scales.upload_at(row * k / 32, &e)?;
                row += m.n;
                continue;
            }
            let full_k = if m.format == Format::Mxfp4 {
                let packed = cut_rows(source, stored_k, &m.rows, m.cols.start / 2..m.cols.end / 2);
                codes.upload_at(row * k, &crate::quant::widen_mxfp4(&packed))?;
                stored_k * 2
            } else if let Format::Mxfp6(encoding) = m.format {
                let packed = cut_rows(source, stored_k, &m.rows, m.cols.start / 4 * 3..m.cols.end / 4 * 3);
                codes.upload_at(row * k, &encoding.widen(&packed))?;
                stored_k / 3 * 4
            } else {
                codes.upload_at(row * k, &cut_rows(source, stored_k, &m.rows, m.cols.clone()))?;
                stored_k
            };
            let sc = cut_rows(ckpt.bytes(m.names.scale.as_ref().unwrap())?, full_k / 32, &m.rows, m.cols.start / 32..m.cols.end / 32);
            ensure!(!sc.contains(&255), "{}: invalid UE8M0 exponent", m.name);
            scales.upload_at(row * k / 32, &sc)?;
            row += m.n;
        }
        Ok(Store::Mxfp8 { codes, scales })
    }

    fn load_16bit(ckpt: &Checkpoint, group: &[Module], n: usize, k: usize, s: &Stream) -> Result<Store> {
        let matrix = Bf16Matrix::allocate(n, k)?;
        let w = &matrix.weight;
        let mut row = 0;
        for m in group {
            let info = ckpt.info(&m.names.weight)?;
            let full_k: usize = info.shape[1..].iter().product();
            let dst: *mut u16 = w.at(row * k);
            match &m.format {
                Format::Dense(d @ (Dtype::Bf16 | Dtype::F16 | Dtype::F32)) => {
                    let es = d.size();
                    let raw = cut_rows(ckpt.bytes(&m.names.weight)?, full_k * es, &m.rows, m.cols.start * es..m.cols.end * es);
                    match d {
                        Dtype::Bf16 => w.upload_at(row * k * 2, &raw)?,
                        Dtype::F16 => {
                            let v: Vec<u16> = raw
                                .chunks_exact(2)
                                .map(|c| half::bf16::from_f32(half::f16::from_le_bytes([c[0], c[1]]).to_f32()).to_bits())
                                .collect();
                            w.upload_at(row * k * 2, &v)?
                        }
                        _ => {
                            let v: Vec<u16> =
                                raw.chunks_exact(4).map(|c| half::bf16::from_f32(f32::from_le_bytes(c.try_into().unwrap())).to_bits()).collect();
                            w.upload_at(row * k * 2, &v)?
                        }
                    }
                }
                Format::Fp8Block { block_n, block_k, scale_dtype, inverse } => {
                    if m.rows.len() != 1 || m.rows[0] != (0..info.shape[0]) || m.cols != (0..full_k) {
                        bail!("{}: FP8 block weights cannot be cut for tensor parallelism yet", m.name);
                    }
                    if *inverse {
                        bail!("{}: weight_scale_inv checkpoints are not supported yet", m.name);
                    }
                    let scale_name = m.names.scale.as_ref().unwrap();
                    let (wq, sc) = (DevBuf::from_slice(ckpt.bytes(&m.names.weight)?)?, DevBuf::from_slice(ckpt.bytes(scale_name)?)?);
                    let is_f32 = match scale_dtype {
                        Dtype::F32 => 1,
                        Dtype::Bf16 => 0,
                        other => bail!("{}: fp8 block scales in {other:?}", m.name),
                    };
                    check(
                        unsafe {
                            sys::blz_fp8_block_dequant(wq.ptr(), sc.ptr(), is_f32, m.n as c_int, k as c_int, *block_n as c_int,
                                                       *block_k as c_int, dst, s.0)
                        },
                        "blz_fp8_block_dequant",
                    )?;
                    s.sync()?;
                }
                Format::Fp8Channel { per_tensor } => {
                    if m.rows.len() != 1 || m.rows[0] != (0..info.shape[0]) || m.cols != (0..full_k) {
                        bail!("{}: FP8 weights cannot be cut for tensor parallelism yet", m.name);
                    }
                    let scale_name = m.names.scale.as_ref().unwrap();
                    let si = ckpt.info(scale_name)?;
                    let (wq, sc) = (DevBuf::from_slice(ckpt.bytes(&m.names.weight)?)?, DevBuf::from_slice(ckpt.bytes(scale_name)?)?);
                    let (bn, is_f32) = (if *per_tensor { m.n } else { 1 }, (si.dtype == Dtype::F32) as c_int);
                    check(
                        unsafe { sys::blz_fp8_block_dequant(wq.ptr(), sc.ptr(), is_f32, m.n as c_int, k as c_int, bn as c_int, k as c_int, dst, s.0) },
                        "blz_fp8_block_dequant",
                    )?;
                    s.sync()?;
                }
                other => bail!("{}: {} weights in a 16-bit part", m.name, other.describe()),
            }
            row += m.n;
        }
        Ok(Store::Bf16(matrix))
    }

    /// The parts the tensor-core GEMVs serve, for the tuner (tune.rs).
    /// The weights as one row-major BF16 matrix [n, k] on the device, if that is how they are kept.
    pub fn bf16_rows(&self) -> Option<*const u16> {
        match self.parts.as_slice() {
            [Part { store: Store::Bf16(w), col: 0, .. }] => Some(w.weight.ptr()),
            _ => None,
        }
    }

    pub fn tune_weights(&self) -> Vec<crate::tune::Weight> {
        let mut v = Vec::new();
        for p in &self.parts {
            match &p.store {
                Store::Nvfp4 { codes, scales, alpha, f16, wshift, .. } => v.push(crate::tune::Weight {
                    f16: *f16,
                    wshift: *wshift,
                    kernel: crate::tune::Kernel::Nvfp4,
                    n: p.n,
                    k: self.k,
                    codes: codes.ptr::<u8>() as *const u8,
                    scales: scales.ptr::<u8>() as *const u8,
                    alpha: alpha.ptr::<f32>() as *const f32,
                }),
                Store::Mxfp8 { codes, scales } => v.push(crate::tune::Weight {
                    f16: false,
                    wshift: 0,
                    kernel: crate::tune::Kernel::Mxfp8,
                    n: p.n,
                    k: self.k,
                    codes: codes.ptr::<u8>() as *const u8,
                    scales: scales.ptr::<u8>() as *const u8,
                    alpha: std::ptr::null(),
                }),
                Store::Bf16(w) => v.push(crate::tune::Weight {
                    f16: false,
                    wshift: 0,
                    kernel: crate::tune::Kernel::Bf16,
                    n: p.n,
                    k: self.k,
                    codes: w.weight.ptr::<u8>() as *const u8,
                    scales: std::ptr::null(),
                    alpha: std::ptr::null(),
                }),
                _ => {}
            }
        }
        v
    }

    /// Device memory the layer reads, in reading order: (address, bytes).
    pub fn regions(&self) -> Vec<(*const u8, usize)> {
        let mut v = Vec::new();
        for p in &self.parts {
            match &p.store {
                Store::Nvfp4 { codes, scales, .. } => {
                    v.push((codes.ptr::<u8>() as *const u8, codes.bytes()));
                    v.push((scales.ptr::<u8>() as *const u8, scales.bytes()));
                }
                Store::Bf16(w) => v.push((w.weight.ptr::<u8>() as *const u8, w.weight.bytes())),
                Store::Fp8 { codes, .. } => v.push((codes.ptr::<u8>() as *const u8, codes.bytes())),
                Store::Mxfp8 { codes, scales } => {
                    v.push((codes.ptr::<u8>() as *const u8, codes.bytes()));
                    v.push((scales.ptr::<u8>() as *const u8, scales.bytes()));
                }
            }
        }
        v
    }

    /// Whether --prefill-a16 changes this projection: some NVFP4 part the W4A16 GEMM can take.
    pub fn a16_applies(&self) -> bool {
        self.a16 && self.parts.iter().any(|p| matches!(p.store, Store::Nvfp4 { f16: true, .. }) && self.k % 128 == 0)
    }

    /// Elements of the widest NVFP4 part (the scratch an input longer than the GEMV needs).
    pub fn scratch_elems(&self) -> usize {
        self.parts.iter().filter(|p| !matches!(p.store, Store::Bf16(_))).map(|p| p.n * self.k).max().unwrap_or(0)
    }

    /// If every part of this `Linear` will execute `m` rows via native SM120a MXFP8 GEMM in one scratch-resident pass,
    /// return `(codes, scales)` scratch pointers so a fused producer (RMSNorm / ReLU² / SiLU*up) can quantize directly
    /// into scratch without an intermediate BF16 round-trip.
    pub fn mxfp8_prequant_buf(&self, ctx: &LinCtx, m: usize) -> Option<(*mut u8, *mut u8)> {
        if m <= sys::BLZ_MXFP8_MMA_MAX_ROWS || self.k % 64 != 0 || self.parts.is_empty() {
            return None;
        }
        if !self.parts.iter().all(|p| matches!(p.store, Store::Mxfp8 { .. }) && ctx.use_mxfp8_gemm(p.n, self.k)) {
            return None;
        }
        let xc_bytes = (m * self.k).next_multiple_of(256);
        let xs_bytes = m * (self.k / 32);
        if xc_bytes + xs_bytes > ctx.scratch_elems * 2 {
            return None;
        }
        let xc = ctx.scratch.cast::<u8>();
        let xs = unsafe { xc.add(xc_bytes) };
        Some((xc, xs))
    }

    /// Execute all native MXFP8 parts from pre-quantized `(xc, xs)` produced into `mxfp8_prequant_buf`.
    pub fn run_mxfp8_prequant(&self, ctx: &LinCtx, xc: *const u8, xs: *const u8, m: usize, out: *mut u16, ldo: usize,
                              s: &Stream) -> Result<()> {
        let _ = ctx;
        for p in &self.parts {
            let Store::Mxfp8 { codes, scales } = &p.store else {
                bail!("run_mxfp8_prequant called on non-MXFP8 part");
            };
            let o = unsafe { out.add(p.col) };
            check(
                unsafe {
                    sys::blz_mxfp8_gemm(xc, xs, codes.ptr(), scales.ptr(), o, ldo as i64, m as c_int, p.n as c_int,
                                        self.k as c_int, s.0)
                },
                "blz_mxfp8_gemm",
            )?;
        }
        Ok(())
    }

    /// out[m, 0..n] (row stride ldo) = x[m, 0..k] (row stride ldx) . W^T.
    pub fn run(&self, ctx: &LinCtx, x: *const u16, ldx: usize, m: usize, out: *mut u16, ldo: usize, s: &Stream) -> Result<()> {
        let k = self.k;
        // the FP16 inputs of the FP16-accumulate GEMV, made once per input rows for every part that takes it (in the
        // scratch the prefill's widened weights use; tensor-core calls never widen)
        let mut x16: Option<(*const u16, usize, *mut u16, *mut i32)> = None;
        // the NVFP4 rows of x for the W4A4 GEMM, quantized once for every part (in the scratch)
        let mut xq = None;
        // the FP16 rows of all of x for the W4A16 GEMM (key, rows, values, shifts)
        let mut x16g: Option<(*const u16, usize, *mut u16, *mut i32)> = None;
        // the MXFP8 rows of x for the native MXFP8 GEMM, quantized once for every part (in the scratch)
        let mut xmx: Option<(*mut u8, *mut u8)> = None;
        for p in &self.parts {
            let o = unsafe { out.add(p.col) };
            match &p.store {
                Store::Nvfp4 { codes, scales, alpha, act4, f16, .. }
                    if m > sys::BLZ_NVFP4_MMA_MAX_ROWS && k % 128 == 0 && !(self.a16 && *f16) && ctx.use_w4a4(*act4)
                        && Nvfp4Rows::bytes(m, k) <= ctx.scratch_elems * 2 =>
                {
                    let quantized = match xq {
                        Some(q) => q,
                        None => {
                            x16 = None;
                            x16g = None;
                            let q = unsafe { Nvfp4Rows::from_scratch(ctx.scratch.cast(), m, k) };
                            unsafe { q.quantize(x, ldx, m, k, s) }?;
                            xq = Some(q);
                            q
                        }
                    };
                    let product = Matmul { input: x, output: o, rows: m, columns: p.n, inner: k,
                        input_stride: ldx, output_stride: ldo };
                    unsafe { product.nvfp4_native(quantized, codes.ptr(), scales.ptr(), alpha.ptr(), s) }?;
                }
                Store::Nvfp4 { codes, scales, alpha, f16, wshift, .. } => {
                    // its FP16 inputs or widened weights take the scratch (the W4A16 rows stay for its own GEMM)
                    xq = None;
                    let w = Nvfp4Ref { codes: codes.ptr(), scales: scales.ptr(), alpha: alpha.ptr(), f16: *f16, wshift: *wshift, n: p.n, k };
                    let passes = m > sys::BLZ_NVFP4_MMA_MAX_ROWS
                        && k % 128 == 0
                        && m <= crate::tune::PASS_MAX_ROWS
                        && ctx.tune.get(crate::tune::Kernel::Nvfp4Pass, p.n, k, m).0 == 1;
                    if x16.is_none() && (passes || m <= sys::BLZ_NVFP4_MMA_MAX_ROWS && k % 128 == 0) {
                        x16g = None; // the tensor-core GEMV's FP16 rows go to the scratch
                    }
                    if m <= sys::BLZ_NVFP4_MMA_MAX_ROWS && k % 128 == 0 {
                        nvfp4_mma(ctx, &w, x, ldx, m, o, ldo, s, &mut x16)?;
                    } else if passes {
                        // more rows than one launch takes: passes of the tensor-core GEMV, each reading the weights
                        // once (0.5 byte a value) where widening them reads and writes 4.5 (the tuner measured both)
                        let step = sys::BLZ_NVFP4_MMA_MAX_ROWS;
                        for r0 in (0..m).step_by(step) {
                            let rows = step.min(m - r0);
                            nvfp4_mma(ctx, &w, unsafe { x.add(r0 * ldx) }, ldx, rows, unsafe { o.add(r0 * ldo) }, ldo, s, &mut x16)?;
                        }
                    } else if m <= sys::BLZ_NVFP4_GEMV_MAX_ROWS {
                        check(
                            unsafe {
                                sys::blz_nvfp4_gemv(x, ldx as i64, codes.ptr(), scales.ptr(), alpha.ptr(), o, ldo as i64, m as c_int,
                                                    p.n as c_int, k as c_int, s.0)
                            },
                            "blz_nvfp4_gemv",
                        )?;
                    } else if (ctx.use_gemm16(*f16, p.n, k) || self.a16 && *f16) && m * k + 2 * m + 8 <= ctx.scratch_elems {
                        // W4A16: the FP16 rows of x once for every part (x16 keyed by x and its rows)
                        let (xh, sh) = match x16g {
                            Some((key, rows, xh, sh)) if key == x && rows == m => (xh, sh),
                            _ => {
                                x16 = None;
                                let v = (ctx.scratch, unsafe { ctx.scratch.add((m * k).next_multiple_of(8)) }.cast::<i32>());
                                check(unsafe { sys::blz_nvfp4_f16_rows(x, ldx as i64, m as c_int, k as c_int, v.0, v.1, s.0) }, "f16 rows")?;
                                x16g = Some((x, m, v.0, v.1));
                                v
                            }
                        };
                        check(
                            unsafe {
                                sys::blz_nvfp4_gemm_f16(xh, sh, codes.ptr(), scales.ptr(), alpha.ptr(), *wshift, o, ldo as i64, m as c_int,
                                                        p.n as c_int, k as c_int, s.0)
                            },
                            "blz_nvfp4_gemm_f16",
                        )?;
                    } else {
                        if p.n * k > ctx.scratch_elems {
                            bail!("NVFP4 scratch of {} elements for a {}x{} part", ctx.scratch_elems, p.n, k);
                        }
                        // the widened weights overwrite the FP16 or NVFP4 inputs an earlier part left in the scratch
                        x16 = None;
                        xq = None;
                        x16g = None;
                        xmx = None;
                        check(
                            unsafe {
                                sys::blz_nvfp4_weight_dequant(codes.ptr(), scales.ptr(), alpha.ptr(), p.n as c_int, k as c_int,
                                                              ctx.scratch, s.0)
                            },
                            "blz_nvfp4_weight_dequant",
                        )?;
                        check(
                            unsafe {
                                sys::blz_gemm_bf16(ctx.gemm, x, ldx as i64, ctx.scratch, o, ldo as i64, m as c_int, p.n as c_int,
                                                   k as c_int, s.0)
                            },
                            "blz_gemm_bf16",
                        )?;
                    }
                }
                Store::Fp8 { codes, block_scale, block_n, alpha } => {
                    let bs: *const f32 = block_scale.as_ref().map_or(std::ptr::null(), |b| b.ptr::<f32>() as *const f32);
                    if m <= sys::BLZ_FP8_MMA_MAX_ROWS {
                        check(
                            unsafe {
                                sys::blz_fp8_gemv_mma(x, ldx as i64, codes.ptr(), bs, *block_n as c_int, alpha.ptr(), o, ldo as i64,
                                                      m as c_int, p.n as c_int, k as c_int, s.0)
                            },
                            "blz_fp8_gemv_mma",
                        )?;
                    } else {
                        if p.n * k > ctx.scratch_elems {
                            bail!("FP8 scratch of {} elements for a {}x{} part", ctx.scratch_elems, p.n, k);
                        }
                        // the widened weights overwrite the FP16 or NVFP4 inputs an earlier part left in the scratch
                        x16 = None;
                        xq = None;
                        x16g = None;
                        xmx = None;
                        check(
                            unsafe {
                                sys::blz_fp8_weight_dequant(codes.ptr(), bs, *block_n as c_int, alpha.ptr(), p.n as c_int, k as c_int,
                                                            ctx.scratch, s.0)
                            },
                            "blz_fp8_weight_dequant",
                        )?;
                        check(
                            unsafe {
                                sys::blz_gemm_bf16(ctx.gemm, x, ldx as i64, ctx.scratch, o, ldo as i64, m as c_int, p.n as c_int,
                                                   k as c_int, s.0)
                            },
                            "blz_gemm_bf16",
                        )?;
                    }
                }
                Store::Mxfp8 { codes, scales } => {
                    if m <= sys::BLZ_MXFP8_MMA_MAX_ROWS && k.is_multiple_of(128) {
                        let (split, tiles) = ctx.tune.get(crate::tune::Kernel::Mxfp8, p.n, k, m);
                        let product = Matmul {
                            input: x, output: o, rows: m, columns: p.n, inner: k,
                            input_stride: ldx, output_stride: ldo,
                        };
                        unsafe { product.mxfp8(codes.ptr(), scales.ptr(), split, tiles, s) }?;
                    } else if ctx.use_mxfp8_gemm(p.n, k) {
                        let scratch_bytes = ctx.scratch_elems * 2;
                        let row_bytes = k + k / 32;
                        let max_rows = scratch_bytes.saturating_sub(256) / row_bytes;
                        if max_rows >= m {
                            let (xc, xs) = match xmx {
                                Some(pair) => pair,
                                None => {
                                    x16 = None;
                                    xq = None;
                                    x16g = None;
                                    let xc = ctx.scratch.cast::<u8>();
                                    let xs = unsafe { xc.add((m * k).next_multiple_of(256)) };
                                    check(unsafe { sys::blz_mxfp8_quant_rows(x, ldx as i64, m as c_int, k as c_int, xc, xs, s.0) },
                                          "blz_mxfp8_quant_rows")?;
                                    xmx = Some((xc, xs));
                                    (xc, xs)
                                }
                            };
                            check(unsafe { sys::blz_mxfp8_gemm(xc, xs, codes.ptr(), scales.ptr(), o, ldo as i64,
                                                               m as c_int, p.n as c_int, k as c_int, s.0) },
                                  "blz_mxfp8_gemm")?;
                        } else if max_rows >= 128 {
                            x16 = None;
                            xq = None;
                            x16g = None;
                            xmx = None;
                            let step = (max_rows / 128) * 128;
                            let xc = ctx.scratch.cast::<u8>();
                            for r0 in (0..m).step_by(step) {
                                let rows = step.min(m - r0);
                                let xs = unsafe { xc.add((rows * k).next_multiple_of(256)) };
                                check(unsafe { sys::blz_mxfp8_quant_rows(x.add(r0 * ldx), ldx as i64, rows as c_int, k as c_int, xc, xs, s.0) },
                                      "blz_mxfp8_quant_rows")?;
                                check(unsafe { sys::blz_mxfp8_gemm(xc, xs, codes.ptr(), scales.ptr(), o.add(r0 * ldo), ldo as i64,
                                                                   rows as c_int, p.n as c_int, k as c_int, s.0) },
                                      "blz_mxfp8_gemm")?;
                            }
                        } else {
                            if p.n * k > ctx.scratch_elems {
                                bail!("MXFP8 scratch of {} elements for a {}x{} part", ctx.scratch_elems, p.n, k);
                            }
                            x16 = None;
                            xq = None;
                            x16g = None;
                            xmx = None;
                            check(unsafe { sys::blz_mxfp8_weight_dequant(codes.ptr(), scales.ptr(), p.n as c_int, k as c_int, ctx.scratch, s.0) },
                                  "blz_mxfp8_weight_dequant")?;
                            check(unsafe { sys::blz_gemm_bf16(ctx.gemm, x, ldx as i64, ctx.scratch, o, ldo as i64, m as c_int, p.n as c_int,
                                                              k as c_int, s.0) },
                                  "blz_gemm_bf16")?;
                        }
                    } else {
                        if p.n * k > ctx.scratch_elems {
                            bail!("MXFP8 scratch of {} elements for a {}x{} part", ctx.scratch_elems, p.n, k);
                        }
                        // the widened weights overwrite the FP16 or NVFP4 inputs an earlier part left in the scratch
                        x16 = None;
                        xq = None;
                        x16g = None;
                        xmx = None;
                        check(unsafe { sys::blz_mxfp8_weight_dequant(codes.ptr(), scales.ptr(), p.n as c_int, k as c_int, ctx.scratch, s.0) },
                              "blz_mxfp8_weight_dequant")?;
                        check(
                            unsafe {
                                sys::blz_gemm_bf16(ctx.gemm, x, ldx as i64, ctx.scratch, o, ldo as i64, m as c_int, p.n as c_int,
                                                   k as c_int, s.0)
                            },
                            "blz_gemm_bf16",
                        )?;
                    }
                }
                Store::Bf16(w) => {
                    let product = Matmul {
                        input: x, output: o, rows: m, columns: p.n, inner: k,
                        input_stride: ldx, output_stride: ldo,
                    };
                    let kernel = product.tuned_bf16(&ctx.tune);
                    unsafe { product.bf16(ctx.gemm, w.weight.ptr(), kernel, s) }?;
                }
            }
        }
        Ok(())
    }
}
