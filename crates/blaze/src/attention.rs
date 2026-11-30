pub(crate) mod sparse;
pub(crate) mod paged;
pub(crate) mod relative;

// Each implementation binds its own buffers. The executor submits the bound operation on its stream.
pub(crate) trait AttentionOperation<Step> {
    /// The bound buffers and the step's metadata must remain live until the stream completes.
    unsafe fn enqueue(self, step: Step) -> anyhow::Result<()>;
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum Accumulation {
    #[default]
    Auto,
    #[value(alias = "true", alias = "1")]
    On,
    #[value(alias = "false", alias = "0")]
    Off,
}

impl Accumulation {
    pub fn fp16(self) -> Option<bool> {
        match self { Self::Auto => None, Self::On => Some(true), Self::Off => Some(false) }
    }
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum PrefillAttention {
    #[default]
    #[value(alias = "tensor")]
    Auto,
    #[value(alias = "scalar")]
    Split,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum PrefillKernel {
    #[default]
    Split,
    Flash,
}

impl PrefillKernel {
    #[inline]
    pub(crate) fn for_step(self, supports_flash: bool) -> Self {
        if supports_flash { self } else { Self::Split }
    }
}

impl PrefillAttention {
    pub(crate) fn bind(self, supports_flash: bool) -> PrefillKernel {
        match self {
            Self::Auto if supports_flash => PrefillKernel::Flash,
            Self::Auto | Self::Split => PrefillKernel::Split,
        }
    }
}
