use crate::gpu::{Stream, check};
use anyhow::{Context, Result, bail, ensure};
use blaze_sys as sys;
use std::ffi::c_int;

/// KV cache format of the softmax layers (vLLM's --kv-cache-dtype).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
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
