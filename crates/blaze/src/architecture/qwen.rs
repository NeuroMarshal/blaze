use super::{Composition, layer_types};
use crate::config::{AttnConfig, GdnConfig, HcConfig, LayerKind, MlpConfig, PleConfig, QsaConfig, QSA_TABLE_STRIDE, RopeConfig, RopeScaling, need, usize_of};
use crate::layer_walk::LayerWalk;
use anyhow::{Context, Result, anyhow, bail, ensure};
use serde_json::Value;

pub(super) fn looped_decoder(root: &Value, t: &Value, n: usize, attention: LayerKind, attn: &AttnConfig) -> Result<Composition> {
    let composition = decoder(root, t, n, attention, attn)?;
    ensure!(composition.walk.visits.len() > n,
        "standard_loop requires a fixed loop_config with num_passes > 1");
    Ok(composition)
}

pub(super) fn decoder(_: &Value, t: &Value, n: usize, attention: LayerKind, attn: &AttnConfig) -> Result<Composition> {
    let layers = layer_types(t, n, attention)?;
    let repeat = t
        .get("loop_config")
        .filter(|v| !v.is_null())
        .map(|v| -> Result<_> {
            let fields = v.as_object().context("loop_config must be an object")?;
            ensure!(
                fields
                    .keys()
                    .all(|key| matches!(key.as_str(), "core_start" | "core_end" | "num_passes")),
                "this checkpoint layout supports a fixed repeated core without custom loop state"
            );
            Ok((
                need(v, "core_start")?..need(v, "core_end")?,
                need(v, "num_passes")?,
            ))
        })
        .transpose()?;
    let walk = LayerWalk::new(n, repeat)?.ordered_stages();
    let mlp = match usize_of(t, "num_experts") {
        Some(experts) if experts > 0 => MlpConfig::Moe {
            experts,
            top_k: need(t, "num_experts_per_tok")?,
            intermediate: need(t, "moe_intermediate_size")?,
            shared_intermediate: usize_of(t, "shared_expert_intermediate_size").unwrap_or(0),
            norm_topk: t
                .get("norm_topk_prob")
                .and_then(Value::as_bool)
                .unwrap_or(true),
        },
        _ => MlpConfig::Dense {
            intermediate: need(t, "intermediate_size")?,
        },
    };
    let gdn = if layers.contains(&LayerKind::Linear) {
        Some(GdnConfig {
            k_heads: need(t, "linear_num_key_heads")?,
            v_heads: need(t, "linear_num_value_heads")?,
            k_dim: need(t, "linear_key_head_dim")?,
            v_dim: need(t, "linear_value_head_dim")?,
            conv_kernel: usize_of(t, "linear_conv_kernel_dim").unwrap_or(4),
            sigmoid_gate: t.get("output_gate_type").and_then(Value::as_str) == Some("sigmoid"),
        })
    } else {
        None
    };
    let rope = rope(t, attn.head_dim)?;
    let hc = usize_of(t, "hc_count").filter(|&c| c > 1).map(|count| HcConfig {
        count,
        lowrank: usize_of(t, "hc_lowrank").unwrap_or(16),
    });
    let ple = match t.get("ple_layer_ids").and_then(Value::as_array) {
        Some(ids) if !ids.is_empty() => Some(PleConfig {
            // SGLang's _has_ple: layer_id + 1 in ple_layer_ids
            layers: ids.iter().map(|value| {
                let id = value.as_u64().and_then(|id| usize::try_from(id).ok())
                    .filter(|id| (1..=n).contains(id)).context("PLE layer ID outside decoder layers")?;
                Ok(id - 1)
            }).collect::<Result<_>>()?,
            ngram_size: need(t, "ngram_size")?,
            heads_per_ngram: need(t, "heads_per_ngram")?,
            embed_dim: usize_of(t, "ple_embed_dim").unwrap_or_else(|| usize_of(t, "hidden_size").unwrap_or(0)),
            conv_kernel: usize_of(t, "ple_conv_kernel_size").unwrap_or(4),
            vocab_size_base: usize_of(t, "ngram_vocab_size_base").unwrap_or(10_000_000),
            seed: t.get("seed").and_then(Value::as_u64).unwrap_or(1234),
        }),
        _ => None,
    };
    if let Some(ple) = &ple {
        ensure!(hc.is_some(), "PLE requires hyper-connection streams in the layered forward pass");
        ensure!(ple.layers.len() == 1, "PLE row reader supports one layer per checkpoint");
        ensure!(walk.visits.iter().all(|visit| visit.pass == 0 || !ple.layers.contains(&visit.layer)),
            "a repeated PLE layer needs separate n-gram and convolution state per visit");
    }
    let qsa = usize_of(t, "indexer_n_heads").map(|heads| -> Result<QsaConfig> {
        let (budget, ratio) = (need(t, "indexer_budget")?, need(t, "indexer_compress_ratio")?);
        // a select row holds up to (budget / ratio) * ratio + ratio - 1 slots (blz_qsa_select: top blocks of
        // `ratio` keys and the trailing partial block) in a table row of QSA_TABLE_STRIDE
        let blocks = budget / ratio.max(1);
        if ratio == 0 || blocks == 0 || blocks > 2048 || (blocks * ratio).checked_add(ratio - 1).is_none_or(|slots| slots > QSA_TABLE_STRIDE) {
            anyhow::bail!("indexer_budget {budget} / indexer_compress_ratio {ratio}: a selection of at most 2048 blocks and \
                           {QSA_TABLE_STRIDE} slots is supported");
        }
        Ok(QsaConfig { heads, head_dim: need(t, "indexer_head_dim")?, budget, compress_ratio: ratio })
    }).transpose()?;
    Ok(Composition {
        mistral: None,
        layers,
        walk,
        mlp,
        inkling_loop: None,
        gdn, rope, hc, ple, qsa,
        max_positions: usize_of(t, "max_position_embeddings").unwrap_or(32768),
        mtp_layers: usize_of(t, "mtp_num_hidden_layers").unwrap_or(0),
    })
}

fn rope(t: &Value, head_dim: usize) -> Result<RopeConfig> {
    // Newer configs nest everything in rope_parameters; older ones use rope_theta / rope_scaling.
    let p = t.get("rope_parameters").or_else(|| t.get("rope_scaling")).cloned().unwrap_or(Value::Null);
    let f = |k: &str| p.get(k).and_then(Value::as_f64).or_else(|| t.get(k).and_then(Value::as_f64));
    let theta = f("rope_theta").unwrap_or(10000.0);
    let partial = f("partial_rotary_factor").unwrap_or(1.0);
    let mrope_section = p
        .get("mrope_section")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_u64).map(|x| x as usize).collect())
        .unwrap_or_default();
    let scaling = match p.get("rope_type").or_else(|| p.get("type")).and_then(Value::as_str) {
        Some("yarn") => RopeScaling::Yarn {
            factor: f("factor").ok_or_else(|| anyhow!("yarn rope without factor"))?,
            original_max: p
                .get("original_max_position_embeddings")
                .and_then(Value::as_u64)
                .ok_or_else(|| anyhow!("yarn rope without original_max_position_embeddings"))? as usize,
            beta_fast: f("beta_fast").unwrap_or(32.0),
            beta_slow: f("beta_slow").unwrap_or(1.0),
        },
        None | Some("default") => RopeScaling::None,
        Some(other) => bail!("rope type {other} is not supported yet"),
    };
    Ok(RopeConfig {
        theta,
        rotary_dim: ((head_dim as f64) * partial).round() as usize,
        mrope_section,
        mrope_interleaved: p.get("mrope_interleaved").and_then(Value::as_bool).unwrap_or(false),
        scaling,
    })
}

pub(super) fn routed_layers(weights: &crate::weights::Checkpoint, layers: usize) -> Result<Vec<usize>> {
    let prefix = weights.text_prefix();
    let has = |prefix: String| weights.tensors.range(prefix.clone()..).next()
        .is_some_and(|(key, _)| key.starts_with(&prefix));
    let mut routed = Vec::new();
    for layer in 0..layers {
        let mlp = format!("{prefix}layers.{layer}.mlp.");
        let expert = has(format!("{mlp}gate.")) || has(format!("{mlp}experts."));
        let dense = has(format!("{mlp}gate_proj."));
        ensure!(expert != dense, "{mlp} needs exactly one feed-forward layout (dense or routed experts)");
        if expert {
            routed.push(layer);
        }
    }
    ensure!(!routed.is_empty(), "checkpoint config specifies routed experts but no routed layers were found");
    Ok(routed)
}
