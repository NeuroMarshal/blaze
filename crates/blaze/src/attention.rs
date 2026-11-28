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
}
