use anyhow::{Result, bail};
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

    /// Bytes of codes and of block scales per value.
    pub(crate) fn bytes(self) -> (f64, f64) {
        match self {
            Self::Nvfp4FourOverSix | Self::Nvfp4 => (0.5, 1.0 / 16.0),
            Self::Fp8 => (1.0, 0.0),
            Self::Bf16 => (2.0, 0.0),
            Self::Tq3 => (3.0 / 8.0, 2.0 / 256.0),
        }
    }
}
