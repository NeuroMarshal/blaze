pub(crate) mod paged;
pub(crate) mod relative;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum PrefillAttention {
    #[default]
    #[value(alias = "tensor")]
    Auto,
    #[value(alias = "scalar")]
    Split,
}

impl PrefillAttention {
    pub(crate) fn permits_optimized(self) -> bool {
        self == Self::Auto
    }

    pub(crate) fn paged_flash(self, dtype: crate::kv::KvDtype, dim: usize, heads: usize, kv_heads: usize) -> bool {
        self.permits_optimized()
            && dtype.format() == blaze_sys::BLZ_KV_NVFP4
            && dim == 256
            && unsafe { blaze_sys::blz_nvfp4_mha_prefill_group_ok(heads as i32, kv_heads as i32) } != 0
    }
}
