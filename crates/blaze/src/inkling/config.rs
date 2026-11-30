use crate::config::need;
use anyhow::{Context, Result};
use serde_json::Value;
use std::ops::Range;

#[derive(Debug, Clone)]
pub struct InklingLoop {
    pub core: Range<usize>,
    pub passes: usize,
    pub gate_rank: usize,
    pub variable: bool,
    pub window: usize,
    local: Vec<bool>,
}

impl InklingLoop {
    pub(crate) fn parse(t: &Value, layers: usize) -> Result<Self> {
        let c = t.get("loop_config").context("Inkling: missing loop_config")?;
        let core = need(c, "core_start")?..need(c, "core_end")?;
        let passes = need(c, "num_passes")?;
        let gate_rank = need(c, "gate_rank")?;
        let window = need(t, "sliding_window_size")?;
        anyhow::ensure!(core.start < core.end && core.end <= layers, "Inkling: invalid core layer range {core:?}");
        anyhow::ensure!(passes > 0 && gate_rank > 0 && window > 0, "Inkling: loop passes, gate rank and sliding window must be positive");
        let ids = t.get("local_layer_ids").and_then(Value::as_array).context("Inkling: missing local_layer_ids")?;
        let mut local = vec![false; layers];
        for id in ids {
            let id = id.as_u64().and_then(|id| usize::try_from(id).ok()).context("Inkling: invalid local attention layer ID")?;
            let slot = local.get_mut(id).with_context(|| format!("Inkling: local attention layer {id} is out of range"))?;
            anyhow::ensure!(!*slot, "Inkling: duplicate local attention layer {id}");
            *slot = true;
        }
        Ok(Self { core, passes, gate_rank, variable: c["is_varloop"].as_bool().unwrap_or(false), window, local })
    }

    pub fn is_local(&self, layer: usize) -> bool {
        self.local[layer]
    }
}
