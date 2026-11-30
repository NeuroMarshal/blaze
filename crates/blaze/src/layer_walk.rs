use crate::config::LayerKind;
use anyhow::{Context, Result, ensure};
use std::ops::Range;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerVisit {
    pub layer: usize,
    pub pass: usize,
}

#[derive(Debug, Clone)]
pub(crate) struct LayerWalk {
    pub(crate) visits: Vec<LayerVisit>,
    layers: usize,
    co_located: Option<Range<usize>>,
    ordered_stages: bool,
}

impl LayerWalk {
    pub(crate) fn new(layers: usize, repeat: Option<(Range<usize>, usize)>) -> Result<Self> {
        ensure!(layers > 0, "model requires at least one layer");
        let (visits, co_located) = match repeat {
            Some((range, passes)) => (repeated_layers(layers, range.clone(), passes)?, Some(range)),
            None => ((0..layers).map(|layer| LayerVisit { layer, pass: 0 }).collect(), None),
        };
        Ok(Self { visits, layers, co_located, ordered_stages: false })
    }

    pub(crate) fn ordered_stages(mut self) -> Self {
        self.ordered_stages = true;
        self
    }

    pub(crate) fn pipeline(&self, stages: usize, tp: usize) -> Result<PipelineLayout> {
        PipelineLayout::new(self.layers, stages, tp, self.co_located.clone(), self.ordered_stages)
    }

    pub(crate) fn bind(&self, layout: &PipelineLayout, layers: &[LayerKind], taps: &[usize]) -> BoundWalk {
        let (inputs, handoffs) = layout.visit_handoffs(&self.visits);
        let mut state = vec![StateSlots::default(); layout.layers_by_stage.len()];
        let visits: Vec<_> = self.visits.iter().zip(inputs).enumerate().map(|(index, (visit, handoff))| {
            let stage = layout.stage_by_layer[visit.layer];
            let count = if layers[visit.layer].uses_kv() { &mut state[stage].kv } else { &mut state[stage].recurrent };
            let slot = *count;
            *count += 1;
            BoundVisit {
                index, layer: visit.layer, pass: visit.pass, stage, slot, handoff,
                weight: layout.weight_by_layer[visit.layer],
                capture: taps.iter().position(|&tap| tap == index),
            }
        }).collect();
        let mut stages = Vec::new();
        let mut start = 0;
        for (index, visit) in visits.iter().enumerate().skip(1) {
            if visit.stage != visits[start].stage {
                stages.push(start..index);
                start = index;
            }
        }
        stages.push(start..visits.len());
        BoundWalk { visits, stages, handoffs, state }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct BoundVisit {
    pub(crate) weight: usize,
    pub(crate) index: usize,
    pub(crate) layer: usize,
    pub(crate) pass: usize,
    pub(crate) stage: usize,
    pub(crate) slot: usize,
    pub(crate) handoff: Option<usize>,
    pub(crate) capture: Option<usize>,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct StateSlots {
    pub(crate) kv: usize,
    pub(crate) recurrent: usize,
}

pub(crate) struct BoundWalk {
    pub(crate) visits: Vec<BoundVisit>,
    pub(crate) stages: Vec<Range<usize>>,
    pub(crate) handoffs: Vec<(usize, usize)>,
    pub(crate) state: Vec<StateSlots>,
}

impl BoundWalk {
    pub(crate) fn on_stage(&self, stage: usize) -> impl Iterator<Item = &BoundVisit> {
        self.visits.iter().filter(move |visit| visit.stage == stage)
    }

    pub(crate) fn input_stage(&self) -> usize {
        self.visits[0].stage
    }

    pub(crate) fn output_stage(&self) -> usize {
        self.visits.last().unwrap().stage
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LoopEntry {
    Save,
    Rewind {
        first_message: usize,
        previous_blocks: usize,
    },
}

#[derive(Clone, Copy)]
pub(crate) struct ResidualVisit {
    pub depth: usize,
    pub bank_slot: Option<usize>,
    pub loop_entry: Option<LoopEntry>,
    pub messages: usize,
}

/// Plan the residual bank independently of where the tensors live.
pub(crate) fn residual_visits(
    visits: &[LayerVisit],
    core_start: Option<usize>,
    layers_per_block: usize,
) -> Result<Vec<ResidualVisit>> {
    ensure!(layers_per_block > 0, "residual blocks must contain layers");
    let mut depth = 0usize;
    let mut entry_depth = None;
    let mut messages = 0;
    visits
        .iter()
        .map(|visit| {
            let loop_entry = if Some(visit.layer) != core_start {
                None
            } else if visit.pass == 0 {
                entry_depth = Some(depth);
                Some(LoopEntry::Save)
            } else {
                let entry = entry_depth.context("loop pass has no entry state")?;
                messages = depth
                    .checked_sub(entry)
                    .filter(|&n| n > 0)
                    .context("loop pass has no residual blocks")?;
                depth = entry;
                Some(LoopEntry::Rewind {
                    first_message: entry + 1,
                    previous_blocks: messages - 1,
                })
            };
            let bank_slot = visit
                .layer
                .is_multiple_of(layers_per_block)
                .then_some(depth);
            let state = ResidualVisit {
                depth,
                bank_slot,
                loop_entry,
                messages,
            };
            depth += usize::from(bank_slot.is_some());
            Ok(state)
        })
        .collect()
}

fn repeated_layers(
    layers: usize,
    core: Range<usize>,
    passes: usize,
) -> Result<Vec<LayerVisit>> {
    ensure!(
        core.start < core.end && core.end <= layers,
        "invalid repeated layer range {core:?}"
    );
    ensure!(passes > 0, "layer walk requires at least one pass");
    let count = core
        .len()
        .checked_mul(passes)
        .and_then(|n| n.checked_add(layers - core.len()))
        .context("layer visit count overflows")?;
    let mut visits = Vec::new();
    visits
        .try_reserve_exact(count)
        .context("allocating layer visits")?;
    let visit = |layer| LayerVisit { layer, pass: 0 };
    visits.extend((0..core.start).map(visit));
    for pass in 0..passes {
        visits.extend(core.clone().map(|layer| LayerVisit { layer, pass }));
    }
    visits.extend((core.end..layers).map(visit));
    Ok(visits)
}

pub(crate) fn capture_visits(targets: &[usize], visits: usize) -> Result<[usize; 3]> {
    let &[a, b, c, final_output] = targets else {
        anyhow::bail!("draft features require three visits and the final readout");
    };
    ensure!(final_output == visits && [a, b, c].iter().all(|&tap| tap < visits),
        "draft feature visits exceed the target's {visits}-visit layout");
    ensure!(a != b && a != c && b != c, "draft feature visits must be distinct");
    Ok([a, b, c])
}

fn pipeline_ranges(layers: usize, stages: usize, co_located: Option<Range<usize>>, ordered: bool) -> Result<Vec<Vec<Range<usize>>>> {
    ensure!(stages > 0 && layers >= stages, "{layers} layers for {stages} pipeline stages");
    let even = |layer_count: usize, parts: usize| {
        (0..parts).map(move |stage| stage * layer_count / parts..(stage + 1) * layer_count / parts)
    };
    if let Some(group) = co_located {
        ensure!(group.start < group.end && group.end <= layers, "invalid co-located range {group:?}");
        if stages == 1 {
            return Ok(vec![vec![0..layers]]);
        }
        let outside = layers - group.len();
        ensure!(outside >= stages - 1, "{outside} layers outside the co-located range {group:?} for {} pipeline stages", stages - 1);
        if ordered {
            let expand = |boundary| if boundary <= group.start { boundary } else { boundary + group.len() - 1 };
            return Ok(even(outside + 1, stages).map(|range| vec![expand(range.start)..expand(range.end)]).collect());
        }
        let mut ranges = Vec::with_capacity(stages);
        for range in even(outside, stages - 1) {
            let before = range.start..range.end.min(group.start);
            let after = range.start.max(group.start) + group.len()..range.end + group.len();
            ranges.push([before, after].into_iter().filter(|r| !r.is_empty()).collect());
        }
        ranges.insert(0, vec![group]);
        return Ok(ranges);
    }
    Ok(even(layers, stages).map(|range| vec![range]).collect())
}

pub(crate) struct PipelineLayout {
    pub(crate) layers_by_stage: Vec<Vec<Range<usize>>>,
    pub(crate) stage_by_layer: Vec<usize>,
    weight_by_layer: Vec<usize>,
    packed_weights: Vec<Range<usize>>,
    ranks_per_stage: usize,
}

impl PipelineLayout {
    fn new(layers: usize, stages: usize, tp: usize, co_located: Option<Range<usize>>, ordered: bool) -> Result<Self> {
        ensure!(tp > 0 && stages.checked_mul(tp).is_some(), "invalid {stages}-stage pipeline with {tp} tensor ranks per stage");
        let layers_by_stage = pipeline_ranges(layers, stages, co_located, ordered)?;
        let mut stage_by_layer = vec![0; layers];
        let mut weight_by_layer = vec![0; layers];
        let mut packed_weights = Vec::with_capacity(stages);
        let mut packed = 0;
        for (stage, ranges) in layers_by_stage.iter().enumerate() {
            let start = packed;
            for layer in ranges.iter().cloned().flatten() {
                stage_by_layer[layer] = stage;
                weight_by_layer[layer] = packed - start;
                packed += 1;
            }
            packed_weights.push(start..packed);
        }
        Ok(Self { layers_by_stage, stage_by_layer, weight_by_layer, packed_weights, ranks_per_stage: tp })
    }

    pub(crate) fn weights(&self, stage: usize) -> Range<usize> {
        self.packed_weights[stage].clone()
    }

    pub(crate) fn ranks(&self, stage: usize) -> Range<usize> {
        stage * self.ranks_per_stage..(stage + 1) * self.ranks_per_stage
    }

    pub(crate) fn validate_shape(&self, stages: usize, ranks_per_stage: usize) -> Result<()> {
        ensure!(self.layers_by_stage.len() == stages && self.ranks_per_stage == ranks_per_stage,
            "prepared device placement does not match {stages} pipeline stages with {ranks_per_stage} tensor ranks");
        Ok(())
    }

    pub(crate) fn rank_location(&self, rank: usize) -> (usize, usize) {
        (rank / self.ranks_per_stage, rank % self.ranks_per_stage)
    }

    pub(crate) fn visit_handoffs(&self, visits: &[LayerVisit]) -> (Vec<Option<usize>>, Vec<(usize, usize)>) {
        let mut edges = Vec::new();
        let mut previous = None;
        let inputs = visits.iter().map(|visit| {
            let stage = self.stage_by_layer[visit.layer];
            let source = previous.replace(stage).filter(|&from| from != stage)?;
            let edge = (source, stage);
            Some(edges.iter().position(|&known| known == edge).unwrap_or_else(|| {
                edges.push(edge);
                edges.len() - 1
            }))
        }).collect();
        (inputs, edges)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TensorPartition {
    Decoder,
    AttentionOnly,
}

impl TensorPartition {
    pub(crate) fn decoder_axis(self, axis: &str, width: usize, rank: usize, ranks: usize) -> Result<Range<usize>> {
        match self {
            Self::Decoder => tensor_slice(axis, width, rank, ranks),
            Self::AttentionOnly => Ok(0..if rank == 0 { width } else { 0 }),
        }
    }
}

pub(crate) fn tensor_slice(axis: &str, width: usize, rank: usize, ranks: usize) -> Result<Range<usize>> {
    ensure!(rank < ranks, "tensor rank {rank} is outside a {ranks}-rank group");
    ensure!(width.is_multiple_of(ranks), "{axis} ({width}) does not split {ranks} ways");
    let per_rank = width / ranks;
    Ok(rank * per_rank..(rank + 1) * per_rank)
}

pub(crate) fn attention_shards(heads: usize, kv_heads: usize, rank: usize, ranks: usize) -> Result<(Range<usize>, Range<usize>)> {
    ensure!(kv_heads > 0 && heads >= kv_heads && heads.is_multiple_of(kv_heads),
        "{heads} query heads cannot form equal groups for {kv_heads} KV heads");
    let query = tensor_slice("attention heads", heads, rank, ranks)?;
    let kv = if kv_heads >= ranks {
        tensor_slice("KV heads", kv_heads, rank, ranks)?
    } else {
        ensure!(ranks.is_multiple_of(kv_heads), "{kv_heads} KV heads cannot replicate evenly across {ranks} ranks");
        let head = rank / (ranks / kv_heads);
        head..head + 1
    };
    Ok((query, kv))
}

pub(crate) fn tensor_channels(groups: &Range<usize>, width: usize) -> Range<usize> {
    groups.start * width..groups.end * width
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capture_visits_preserve_feature_order_from_the_checkpoint() -> Result<()> {
        assert_eq!(capture_visits(&[5, 23, 41, 48], 48)?, [5, 23, 41]);
        assert_eq!(capture_visits(&[10, 1, 4, 12], 12)?, [10, 1, 4]);
        assert!(capture_visits(&[10, 1, 1, 12], 12).is_err());
        assert!(capture_visits(&[12, 1, 4, 12], 12).is_err());
        assert!(capture_visits(&[10, 1, 4, 11], 12).is_err());
        Ok(())
    }

    #[test]
    fn pipeline_keeps_repeated_layers_together() -> Result<()> {
        assert_eq!(pipeline_ranges(10, 3, None, false)?, [vec![0..3], vec![3..6], vec![6..10]]);
        assert_eq!(pipeline_ranges(24, 2, Some(6..18), false)?, [vec![6..18], vec![0..6, 18..24]]);
        assert_eq!(pipeline_ranges(24, 2, Some(6..18), true)?, [vec![0..6], vec![6..24]]);
        assert!(pipeline_ranges(24, 2, Some(0..24), false).is_err());
        assert!(pipeline_ranges(24, 1, Some(24..25), false).is_err());
        Ok(())
    }

    #[test]
    fn pipeline_schedules_transfers_in_visit_order() -> Result<()> {
        let walk = LayerWalk::new(8, Some((2..6, 3)))?;
        let two = walk.pipeline(2, 1)?;
        let bound = walk.bind(&two, &[LayerKind::Full; 8], &[]);
        assert_eq!(bound.stages, [0..2, 2..14, 14..16]);
        let (inputs, edges) = two.visit_handoffs(&walk.visits);
        assert_eq!(edges, [(1, 0), (0, 1)]);
        assert_eq!(inputs.iter().enumerate().filter_map(|(i, &edge)| edge.map(|e| (i, e))).collect::<Vec<_>>(),
            [(2, 0), (14, 1)]);

        let three = walk.pipeline(3, 1)?;
        assert_eq!(three.layers_by_stage, [vec![2..6], vec![0..2], vec![6..8]]);
        assert_eq!(three.stage_by_layer, [1, 1, 0, 0, 0, 0, 2, 2]);
        assert_eq!(three.visit_handoffs(&walk.visits).1, [(1, 0), (0, 2)]);
        assert!(walk.pipeline(6, 1).is_err());

        let layered = LayerWalk::new(8, None)?;
        let sharded = layered.pipeline(3, 2)?;
        assert_eq!(sharded.ranks(2), 4..6);
        assert_eq!(sharded.rank_location(3), (1, 1));
        assert_eq!(sharded.visit_handoffs(&layered.visits).1, [(0, 1), (1, 2)]);
        assert!(layered.pipeline(3, usize::MAX).is_err());

        let mut layers = [LayerKind::Full; 8];
        layers[3] = LayerKind::Linear;
        let plan = walk.bind(&two, &layers, &[6, 2]);
        assert_eq!(plan.handoffs, [(1, 0), (0, 1)]);
        assert_eq!((plan.input_stage(), plan.output_stage()), (1, 1));
        assert_eq!((plan.state[0].kv, plan.state[0].recurrent), (9, 3));
        let expected = [(2, 0, Some(1), Some(0)), (6, 3, Some(0), None), (10, 6, None, None)];
        for (index, slot, capture, handoff) in expected {
            let visit = &plan.visits[index];
            assert_eq!((visit.layer, visit.slot, visit.capture, visit.handoff), (2, slot, capture, handoff));
        }
        assert_eq!(plan.on_stage(1).map(|visit| visit.slot).collect::<Vec<_>>(), [0, 1, 2, 3]);
        Ok(())
    }

    #[test]
    fn attention_shards_preserve_the_global_query_to_kv_mapping() -> Result<()> {
        for (heads, kv_heads, ranks) in [(24, 6, 3), (24, 2, 4), (8, 1, 8)] {
            for rank in 0..ranks {
                let (query, kv) = attention_shards(heads, kv_heads, rank, ranks)?;
                for (local, global) in query.clone().enumerate() {
                    assert_eq!(kv.start + local / (query.len() / kv.len()), global / (heads / kv_heads));
                }
            }
        }
        assert!(attention_shards(24, 3, 4, 6).is_ok());
        assert!(attention_shards(24, 3, 2, 4).is_err());
        assert!(attention_shards(8, 0, 0, 1).is_err());
        Ok(())
    }

    #[test]
    fn tensor_slices_keep_packed_channels_aligned() -> Result<()> {
        let query = tensor_slice("query heads", 24, 1, 3)?;
        let kv = tensor_slice("KV heads", 6, 1, 3)?;
        assert_eq!(query, 8..16);
        assert_eq!(tensor_channels(&query, 2 * 128), 2048..4096);
        assert_eq!(tensor_channels(&kv, 128), 256..512);
        assert_eq!(tensor_slice("unused", 0, 1, 3)?, 0..0);
        assert!(tensor_slice("KV heads", 6, 1, 4).is_err());
        assert!(tensor_slice("query heads", 24, 3, 3).is_err());
        assert!(tensor_slice("query heads", 24, 0, 0).is_err());
        Ok(())
    }

    #[test]
    fn loop_rewinds_to_entry_and_addresses_only_previous_pass_messages() -> Result<()> {
        let visits = repeated_layers(8, 2..6, 3)?;
        let plan = residual_visits(&visits, Some(2), 2)?;
        assert_eq!(plan[2].loop_entry, Some(LoopEntry::Save));
        for i in [6, 10] {
            assert_eq!(
                plan[i].loop_entry,
                Some(LoopEntry::Rewind {
                    first_message: 2,
                    previous_blocks: 1
                })
            );
            assert_eq!(
                (plan[i].depth, plan[i].messages, plan[i].bank_slot),
                (1, 2, Some(1))
            );
        }
        assert_eq!(plan.last().unwrap().depth, 4);
        Ok(())
    }
}
