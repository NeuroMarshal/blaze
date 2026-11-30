use anyhow::{Context, Result, ensure};

#[derive(Clone, Copy, Default)]
pub(crate) struct SparseOptions {
    prefill: bool,
    decode: bool,
    pub splits: Option<usize>,
}

impl SparseOptions {
    pub(crate) fn load() -> Result<Self> {
        let phases = std::env::var("BLAZE_QSA_SPARSE_ALWAYS").ok();
        let splits = std::env::var("BLAZE_QSA_SPLITS").ok().map(|value| value.parse::<usize>())
            .transpose().context("BLAZE_QSA_SPLITS: sparse Attention needs an integer split count")?;
        ensure!(splits.is_none_or(|n| (1..=64).contains(&n)),
            "BLAZE_QSA_SPLITS: sparse Attention supports 1..=64 splits");
        Ok(Self {
            prefill: phases.as_deref().is_some_and(|s| s != "decode"),
            decode: phases.as_deref().is_some_and(|s| s != "prefill"),
            splits,
        })
    }

    pub(crate) fn force(self, prefill: bool) -> bool {
        if prefill { self.prefill } else { self.decode }
    }
}
