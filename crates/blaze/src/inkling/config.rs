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
        let (core, passes, gate_rank, variable) = match t.get("loop_config").filter(|v| !v.is_null()) {
            Some(c) => {
                let core = need(c, "core_start")?..need(c, "core_end")?;
                let passes = need(c, "num_passes")?;
                let gate_rank = if passes == 1 { 0 } else { need(c, "gate_rank")? };
                let variable = c["is_varloop"].as_bool().unwrap_or(false);
                (core, passes, gate_rank, variable)
            }
            None => (0..layers, 1, 0, false),
        };
        let window = need(t, "sliding_window_size")?;
        anyhow::ensure!(
            core.start < core.end && core.end <= layers,
            "relative decoder: invalid core layer range {core:?}"
        );
        anyhow::ensure!(
            passes > 0 && (passes == 1 || gate_rank > 0) && window > 0,
            "relative decoder: loop passes, gate rank and sliding window must be positive"
        );
        let mut local = vec![false; layers];
        if let Some(ids) = t.get("local_layer_ids").filter(|v| !v.is_null()) {
            let ids = ids.as_array().context("relative decoder: local_layer_ids must be an array")?;
            for id in ids {
                let id = id
                    .as_u64()
                    .and_then(|id| usize::try_from(id).ok())
                    .context("relative decoder: invalid local attention layer ID")?;
                let slot = local
                    .get_mut(id)
                    .with_context(|| format!("relative decoder: local attention layer {id} is out of range"))?;
                anyhow::ensure!(!*slot, "relative decoder: duplicate local attention layer {id}");
                *slot = true;
            }
        }
        Ok(Self {
            core,
            passes,
            gate_rank,
            variable,
            window,
            local,
        })
    }

    pub fn is_local(&self, layer: usize) -> bool {
        self.local[layer]
    }
}

pub(crate) fn compose_sequential(
    root: &Value,
    t: &Value,
    n: usize,
    attention: crate::config::LayerKind,
    attn: &crate::config::AttnConfig,
) -> Result<crate::architecture::Composition> {
    let composition = compose(root, t, n, attention, attn)?;
    anyhow::ensure!(
        composition.walk.visits.len() == n,
        "relative_decoder runs a single sequential pass without repeated loop visits"
    );
    Ok(composition)
}

pub(crate) fn compose(
    root: &Value,
    t: &Value,
    n: usize,
    attention: crate::config::LayerKind,
    _: &crate::config::AttnConfig,
) -> Result<crate::architecture::Composition> {
    use crate::config::{LayerKind, MlpConfig, RopeConfig, RopeScaling, usize_of};
    let repeated = InklingLoop::parse(t, n)?;
    let layers = crate::architecture::layer_types(t, n, attention)?;
    anyhow::ensure!(
        layers.iter().all(|&kind| kind == LayerKind::Relative),
        "recurrent residual mixing requires relative attention at each visit"
    );
    let walk =
        crate::layer_walk::LayerWalk::new(n, (repeated.passes > 1).then(|| (repeated.core.clone(), repeated.passes)))?;
    let experts = need(t, "n_routed_experts")?;
    let top_k = need(t, "num_experts_per_tok")?;
    anyhow::ensure!(
        top_k > 0 && top_k <= experts,
        "Inkling: invalid top-k {top_k} for {experts} experts"
    );
    let mlp = MlpConfig::Moe {
        experts,
        top_k,
        intermediate: need(t, "intermediate_size")?,
        shared_intermediate: 0,
        norm_topk: true,
    };
    Ok(crate::architecture::Composition {
        mistral: None,
        layers,
        walk,
        mlp,
        inkling_loop: Some(repeated),
        gdn: None, hc: None, ple: None, qsa: None,
        rope: RopeConfig { theta: 0.0, rotary_dim: 0, mrope_section: Vec::new(), mrope_interleaved: false, scaling: RopeScaling::None },
        max_positions: usize_of(t, "max_position_embeddings").or_else(|| usize_of(t, "model_max_length")).unwrap_or(32768),
        mtp_layers: usize_of(t, "mtp_num_hidden_layers").or_else(|| usize_of(&root["mtp_config"], "num_hidden_layers")).unwrap_or(0),
    })
}
