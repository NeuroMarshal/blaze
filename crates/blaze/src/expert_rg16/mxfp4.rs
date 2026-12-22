//! E2M1 with one UE8M0 exponent per 32 weights. Repack one row group at a time.
use super::{FP4_LEVELS, UNIT, e4m3, matrix_bytes, nearest};
use crate::weights::{Checkpoint, Dtype};
use anyhow::{Context, Result, ensure};
use std::sync::OnceLock;

pub(crate) struct Matrix<'a> {
    codes: &'a [u8],
    scales: &'a [u8],
    rows: usize,
    cols: usize,
    peak: u8,
}

struct Rebase {
    scale: u8,
    bytes: [u8; 256],
}

fn table() -> &'static [Rebase] {
    static TABLE: OnceLock<Vec<Rebase>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let levels: [f32; 127] = std::array::from_fn(e4m3);
        // d>=22 rounds even 6 to zero. Preserve the sign bit, including negative zero.
        (0..=22)
            .map(|d| {
                let scale = nearest(&levels, 2.0f32.powi(8 - d.min(17))) as u8;
                let rebase = |n: usize| {
                    let v = FP4_LEVELS[n & 7] * 2.0f32.powi((17 - d).min(0));
                    (n as u8 & 8) | nearest(&FP4_LEVELS, v) as u8
                };
                Rebase {
                    scale,
                    bytes: std::array::from_fn(|b| rebase(b & 15) | rebase(b >> 4) << 4),
                }
            })
            .collect()
    })
}

impl<'a> Matrix<'a> {
    pub(crate) fn read(ckpt: &'a Checkpoint, stem: &str, rows: usize, cols: usize) -> Result<Self> {
        let name = format!("{stem}.weight");
        let scale = format!("{stem}.weight_scale");
        let (w, s) = (ckpt.info(&name)?, ckpt.info(&scale)?);
        ensure!(
            w.dtype == Dtype::U8
                && w.shape == [rows, cols / 2]
                && s.dtype == Dtype::U8
                && s.shape == [rows, cols / 32],
            "{stem}: invalid MXFP4 tensors"
        );
        Self::new(ckpt.bytes(&name)?, ckpt.bytes(&scale)?, rows, cols).with_context(|| name)
    }

    pub(crate) fn new(codes: &'a [u8], scales: &'a [u8], rows: usize, cols: usize) -> Result<Self> {
        ensure!(
            cols > 0
                && cols.is_multiple_of(32)
                && rows > 0
                && rows.is_multiple_of(16)
                && rows.checked_mul(cols / 2) == Some(codes.len())
                && codes.len() / 16 == scales.len(),
            "invalid MXFP4 matrix dimensions"
        );
        let peak = *scales.iter().max().context("missing MXFP4 scales")?;
        ensure!(peak < 255, "invalid UE8M0 exponent 255");
        // Canonical A16 kernels require a normal FP32 multiplier. Tiny blocks in
        // matrices with a normal multiplier are handled by the table above.
        ensure!(peak >= 9, "MXFP4 multiplier is subnormal in RG16");
        if peak >= 253 {
            for (&e, block) in scales.iter().zip(codes.chunks_exact(16)) {
                if e >= 253 {
                    let limit = if e == 253 { 5 } else { 3 };
                    ensure!(
                        block
                            .iter()
                            .all(|b| b & 7 <= limit && (b >> 4) & 7 <= limit),
                        "MXFP4 weight overflows FP32"
                    );
                }
            }
        }
        Ok(Self {
            codes,
            scales,
            rows,
            cols,
            peak,
        })
    }

    pub(crate) fn pack(&self, out: &mut [u8]) -> Result<f32> {
        self.pack_rows(out, 1, 0)
    }

    // row_step=2 interleaves separate gate and up projections without an intermediate matrix.
    pub(super) fn pack_rows(&self, out: &mut [u8], row_step: usize, offset: usize) -> Result<f32> {
        ensure!(
            matches!(row_step, 1 | 2)
                && offset < row_step
                && out.len() == matrix_bytes(self.rows * row_step, self.cols),
            "invalid RG16 destination"
        );
        let lookup = table();
        let stride = self.cols / 32;
        for (group, dst) in out.chunks_exact_mut(stride * 2 * UNIT).enumerate() {
            for (block, pair) in dst.chunks_exact_mut(2 * UNIT).enumerate() {
                for r in (offset..8).step_by(row_step) {
                    let lo = ((group * 16 + r) / row_step) * stride + block;
                    let hi = lo + 8 / row_step * stride;
                    let book = |i: usize| &lookup[usize::from(self.peak - self.scales[i]).min(22)];
                    let (a, b) = (book(lo), book(hi));
                    for (half, unit) in pair.chunks_exact_mut(UNIT).enumerate() {
                        unit[128 + r] = a.scale;
                        unit[136 + r] = b.scale;
                        for j in 0..8 {
                            let l = a.bytes[self.codes[16 * lo + half * 8 + j] as usize];
                            let h = b.bytes[self.codes[16 * hi + half * 8 + j] as usize];
                            let at = j / 2 * 32 + r * 4 + j % 2 * 2;
                            unit[at] = (l & 15) | (h << 4);
                            unit[at + 1] = (l >> 4) | (h & 240);
                        }
                    }
                }
            }
        }
        Ok(f32::from_bits(u32::from(self.peak - 8) << 23))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn signs_ties_and_extremes() -> Result<()> {
        let mut scales = [122; 16];
        scales[..5].copy_from_slice(&[0, 105, 104, 103, 100]);
        let mut codes = [0x91; 256];
        let mut dst = [0; 2 * UNIT];
        let m = Matrix::new(&codes, &scales, 16, 32)?;
        assert_eq!(m.pack(&mut dst)?, 2.0f32.powi(-13));
        for unit in dst.chunks_exact(UNIT) {
            assert_eq!(unit[128..133], [1; 5]);
            assert_eq!(unit[133], 0x78);
            for (r, byte) in [0x80, 0x91, 0x80, 0x80, 0x80].into_iter().enumerate() {
                assert_eq!((unit[4 * r] & 15) | ((unit[4 * r + 1] & 15) << 4), byte);
            }
        }
        for d in 0..=17 {
            for b in 0..256 {
                assert_eq!(table()[d].bytes[b], b as u8);
            }
        }
        assert_eq!(table()[18].bytes[0x35], 0x23);
        assert_eq!(table()[19].bytes[0x77], 0x33);
        scales[0] = 255;
        assert!(Matrix::new(&codes, &scales, 16, 32).is_err());
        scales[0] = 254;
        Matrix::new(&codes, &scales, 16, 32)?;
        codes[0] = 0x40;
        assert!(Matrix::new(&codes, &scales, 16, 32).is_err());
        assert!(Matrix::new(&codes, &[0; 16], 16, 32).is_err());
        Ok(())
    }
}

impl Matrix<'_> {
    pub(crate) fn gaps(&self) -> [u64; 256] {
        let mut counts = [0; 256];
        for &s in self.scales {
            counts[usize::from(self.peak - s)] += 1;
        }
        counts
    }

    /// Compare a packed matrix to the original, in logical row/column order.
    pub(crate) fn error(&self, packed: &[u8], g: f32) -> (f64, f64) {
        let (mut sq, mut norm, mut max) = (0., 0., 0f64);
        let level =
            |n: u8| f64::from(FP4_LEVELS[(n & 7) as usize]) * if n & 8 != 0 { -1. } else { 1. };
        for r in 0..self.rows {
            for b in 0..self.cols / 16 {
                let idx = r * (self.cols / 16) + b;
                let unit = &packed[((r / 16) * (self.cols / 16) + b) * UNIT..];
                let s = f64::from(e4m3(unit[128 + r % 16] as usize)) * f64::from(g);
                let old = 2f64.powi(i32::from(self.scales[idx / 2]) - 127);
                for k in 0..16 {
                    let byte = unit[k / 4 * 32 + r % 8 * 4 + k % 4];
                    let w = level(byte >> (4 * ((r % 16) / 8))) * s;
                    let original = level(self.codes[idx * 8 + k / 2] >> (4 * (k % 2))) * old;
                    norm += original * original;
                    sq += (w - original).powi(2);
                    max = max.max((w - original).abs());
                }
            }
        }
        ((sq / norm.max(f64::MIN_POSITIVE)).sqrt(), max)
    }
}
