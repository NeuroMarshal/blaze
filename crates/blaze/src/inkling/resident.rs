use super::super::cpu;
use super::super::cuda::{AttentionClip, AttentionConv, AttentionGraph, AttentionOutput, AttentionResidual, AttentionScratch, Compute, DeviceGraph, copy_device, save_history};
use super::{Controller, Input, Layer, Model, Prediction, Readout, RelativeAttention, Sequence, Shape, from_bf16};
use crate::execution::{self, BatchShape, ForwardOps, Readout as OutputRows, Span};
use std::cell::Cell;
use std::ops::Range;
use crate::gpu::{self, DevBuf, DeviceTransfer, HostMapped, Stream, check};
use crate::kv::SequenceKv;
use crate::layer_walk::{BoundVisit, LoopEntry};
use crate::sampler::SamplingRow;
use crate::speculation::{CommitRows, Verification, VerifiedCommit};
use anyhow::{Context, Result, ensure};
use blaze_sys as sys;
use std::ptr::{null, null_mut};

struct LayerWeights {
    qkv_norm: DevBuf,
    mlp_norm: DevBuf,
    qkv_query: DevBuf,
    mlp_query: DevBuf,
    messages: Option<DevBuf>,
    relative: AttentionWeights,
    attention: DevBuf,
    mlp: DevBuf,
    route_bias: DevBuf,
}

pub(super) struct AttentionWeights {
    kv: DevBuf,
    clip: DevBuf,
}

impl AttentionWeights {
    pub(super) fn new(attention: &RelativeAttention) -> Result<Self> {
        let clip: Vec<_> = attention.q_clip.iter().chain(&attention.rel_clip).copied().collect();
        let kv: Vec<_> = attention.k_conv.taps.iter().chain(&attention.v_conv.taps).flatten().copied().collect();
        Ok(Self { kv: DevBuf::from_slice(&kv)?, clip: DevBuf::from_slice(&clip)? })
    }
}

impl RelativeAttention {
    fn project<'a>(
        &self, weights: &AttentionWeights, shape: &Shape, local: bool, scratch: &AttentionScratch, gpu: &Compute,
        input: &DevBuf, offsets: [usize; 5], destination: AttentionOutput<'_>, decode: bool, graph: AttentionGraph<'_>,
        segments: impl ExactSizeIterator<Item = (Span, &'a SequenceKv, &'a [DevBuf; 4], Option<&'a [DevBuf; 4]>)>,
    ) -> Result<()> {
        let conv = AttentionConv {
            weights: &weights.kv,
            #[cfg(test)]
            history: [&[], &[]],
            #[cfg(test)]
            dynamic: None,
            taps: shape.conv, scale: self.k_conv.scale, clip: shape.qk_clip, eps: shape.eps,
        };
        let clip = AttentionClip {
            weights: &weights.clip, relative: shape.relative,
            threshold: shape.qk_clip, relative_threshold: shape.rel_clip,
            log_floor: shape.log_floor, log_alpha: if local { 0.0 } else { shape.log_alpha },
        };
        if let (Some(k), Some(v)) = (&self.k_conv.dynamic, &self.v_conv.dynamic) {
            scratch.project_attention_segments(gpu, [&self.query, &self.key, &self.value, k, v],
                input, offsets, &self.bias, &self.output, &conv, &clip, destination, decode, graph, segments)
        } else {
            scratch.project_attention_segments(gpu, [&self.query, &self.key, &self.value],
                input, offsets, &self.bias, &self.output, &conv, &clip, destination, decode, graph, segments)
        }
    }
}

impl LayerWeights {
    fn new(layer: &Layer) -> Result<Self> {
        let qkv_norm: Vec<_> = if layer.local {
            layer.norm_q.repeat(3)
        } else {
            layer
                .norm_q
                .iter()
                .chain(&layer.norm_k)
                .chain(&layer.norm_v)
                .copied()
                .collect()
        };
        let taps = |kernel: &super::Conv| kernel.taps.iter().flatten().copied().collect::<Vec<_>>();
        Ok(Self {
            qkv_norm: DevBuf::from_slice(&qkv_norm)?,
            mlp_norm: DevBuf::from_slice(&layer.norm_mlp)?,
            qkv_query: DevBuf::from_slice(&layer.res_query)?,
            mlp_query: DevBuf::from_slice(&layer.res_mlp)?,
            messages: layer
                .loop_inputs
                .as_ref()
                .map(|c| {
                    DevBuf::from_slice(&c.queries.iter().flatten().copied().collect::<Vec<_>>())
                })
                .transpose()?,
            relative: AttentionWeights::new(&layer.attention)?,
            attention: DevBuf::from_slice(&taps(&layer.attn_conv))?,
            mlp: DevBuf::from_slice(&taps(&layer.mlp_conv))?,
            route_bias: DevBuf::from_slice(&layer.route_bias)?,
        })
    }
}

struct Workspace {
    position: DevBuf,
    hidden: DevBuf,
    bank: DevBuf,
    entry: DevBuf,
    messages: DevBuf,
    current: DevBuf,
    mixed: DevBuf,
    message: DevBuf,
    residual: DevBuf,
    rounded: DevBuf,
    input: DevBuf,
    raw_moe: DevBuf,
    routes: DevBuf,
    route_weights: DevBuf,
}

impl Workspace {
    fn new(s: &Shape, chunk: usize, depth: usize, messages: usize) -> Result<Self> {
        let values = s.hidden * chunk;
        Ok(Self {
            position: DevBuf::new(size_of::<i32>())?,
            hidden: DevBuf::new(values * 4)?,
            bank: DevBuf::new(values * depth * 4)?,
            entry: DevBuf::new(usize::from(messages > 0) * values * 4)?,
            messages: DevBuf::new(values * messages * 4)?,
            current: DevBuf::new(values * 4)?,
            mixed: DevBuf::new(values * 4)?,
            message: DevBuf::new(usize::from(messages > 0) * values * 4)?,
            residual: DevBuf::new(values * 4)?,
            rounded: DevBuf::new(values * 2)?,
            input: DevBuf::new(values * 3 * 2)?,
            raw_moe: DevBuf::new((values + (s.conv - 1) * s.hidden) * 2)?,
            routes: DevBuf::new(chunk * s.top_k * 4)?,
            route_weights: DevBuf::new(chunk * s.top_k * 4)?,
        })
    }
}

pub(super) enum CapturePlacement {
    None,
    Host([usize; 3]),
    Drafter([usize; 3]),
}

impl CapturePlacement {
    pub(super) fn visits(&self) -> &[usize] {
        match self {
            Self::None => &[],
            Self::Host(visits) | Self::Drafter(visits) => visits,
        }
    }
}

enum FeatureBuffer {
    Local(DevBuf),
    Remote(HostMapped),
}

impl FeatureBuffer {
    fn capture(&self, stream: &Stream, source: *const f32, values: usize) -> Result<()> {
        match self {
            Self::Local(buffer) => queue_copy(stream, buffer.ptr(), source, values, sys::MEMCPY_D2D),
            Self::Remote(buffer) => queue_copy(
                stream, buffer.host_ptr().cast_mut().cast(), source, values, sys::MEMCPY_D2H,
            ),
        }
    }

    fn device_ptr(&self) -> *const f32 {
        match self {
            Self::Local(buffer) => buffer.ptr(),
            Self::Remote(buffer) => buffer.dev_ptr(),
        }
    }
}

enum CapturedFeatures {
    Host(HostMapped),
    Drafter([FeatureBuffer; 4]),
}

impl CapturedFeatures {
    fn capture(
        &self, stream: &Stream, tap: usize, source: *const f32, values: usize, pitch: usize,
    ) -> Result<()> {
        match self {
            Self::Host(buffer) => queue_copy(
                stream, feature_ptr(buffer, pitch, tap), source, values, sys::MEMCPY_D2H,
            ),
            Self::Drafter(buffers) => buffers[tap].capture(stream, source, values),
        }
    }
}

pub(super) struct Executor {
    layers: Vec<LayerWeights>,
    workspace: Vec<Workspace>,
    handoff: Vec<DeviceTransfer>,
    staging: HostMapped,
    position: HostMapped,
    features: Option<CapturedFeatures>,
    norm_embed: DevBuf,
    norm_final: DevBuf,
    query_final: DevBuf,
}

impl Executor {
    pub(super) fn supports(s: &Shape, layers: usize) -> bool {
        layers.div_ceil(s.block) < 32
            && s.hidden.is_multiple_of(32)
            && s.hidden <= 4096
            && s.experts <= 512
            && s.relative < 32
            && s.hidden <= s.q_width()
            && s.heads.is_multiple_of(8)
    }

    pub(super) fn new(
        devices: &[i32],
        layout: &crate::layer_walk::PipelineLayout,
        layers: &[Layer],
        s: &Shape,
        chunk: usize,
        capture: CapturePlacement,
        walk: &crate::layer_walk::BoundWalk,
        residual: &[crate::layer_walk::ResidualVisit],
        norm_embed: &[f32],
        norm_final: &[f32],
        query_final: &[f32],
    ) -> Result<Self> {
        let mut depths = vec![0; devices.len()];
        let mut messages = vec![0; devices.len()];
        for (visit, state) in walk.visits.iter().zip(residual) {
            let depth = state.depth + usize::from(state.bank_slot.is_some());
            depths[visit.stage] = depths[visit.stage].max(depth);
            if visit.pass > 0 {
                messages[visit.stage] = messages[visit.stage].max(state.messages);
            }
        }
        let placement = &layout.stage_by_layer;
        let mut weights = Vec::with_capacity(layers.len());
        for (layer, &rank) in layers.iter().zip(placement) {
            gpu::set_device(devices[rank])?;
            weights.push(LayerWeights::new(layer)?);
        }
        let mut workspace = Vec::with_capacity(devices.len());
        for (stage, &device) in devices.iter().enumerate() {
            gpu::set_device(device)?;
            workspace.push(Workspace::new(s, chunk, depths[stage], messages[stage])?);
        }
        let handoff = walk.handoffs.iter().map(|&(source, destination)| {
            DeviceTransfer::new(devices[source], devices[destination], 4 * (depths[source].min(depths[destination]) + 1) * chunk * s.hidden)
        }).collect::<Result<_>>()?;
        gpu::set_device(devices[walk.input_stage()])?;
        let norm_embed = DevBuf::from_slice(norm_embed)?;
        let final_rank = walk.output_stage();
        gpu::set_device(devices[final_rank])?;
        let feature_bytes = chunk * s.hidden * size_of::<f32>();
        let features = match capture {
            CapturePlacement::None => None,
            CapturePlacement::Host(_) => Some(CapturedFeatures::Host(HostMapped::new(4 * feature_bytes)?)),
            CapturePlacement::Drafter([first, middle, last]) => {
                let tap = |visit: usize| -> Result<FeatureBuffer> {
                    if walk.visits[visit].stage == final_rank {
                        Ok(FeatureBuffer::Local(DevBuf::new(feature_bytes)?))
                    } else {
                        Ok(FeatureBuffer::Remote(HostMapped::new(feature_bytes)?))
                    }
                };
                let final_output = FeatureBuffer::Local(DevBuf::new(feature_bytes)?);
                Some(CapturedFeatures::Drafter([tap(first)?, tap(middle)?, tap(last)?, final_output]))
            }
        };
        Ok(Self {
            layers: weights,
            workspace,
            handoff,
            staging: HostMapped::new(chunk * (2 * s.hidden + 1))?,
            position: HostMapped::new(size_of::<i32>())?,
            features,
            norm_embed,
            norm_final: DevBuf::from_slice(norm_final)?,
            query_final: DevBuf::from_slice(query_final)?,
        })
    }
}

pub(super) fn histories([key, value, attention, mlp]: [usize; 4], rows: usize) -> Result<[DevBuf; 4]> {
    let size = |width| rows * width * 2;
    Ok([
        DevBuf::new(size(key))?,
        DevBuf::new(size(value))?,
        DevBuf::new(size(attention))?,
        DevBuf::new(size(mlp))?,
    ])
}

fn queue_copy<T>(
    stream: &Stream,
    dst: *mut T,
    src: *const T,
    count: usize,
    kind: i32,
) -> Result<()> {
    if count == 0 {
        return Ok(());
    }
    check(
        unsafe {
            sys::cudaMemcpyAsync(
                dst.cast(),
                src.cast(),
                count * size_of::<T>(),
                kind,
                stream.0,
            )
        },
        "Inkling activation transfer",
    )
}

fn feature_ptr(buffer: &HostMapped, values: usize, tap: usize) -> *mut f32 {
    buffer
        .host_ptr()
        .cast_mut()
        .cast::<f32>()
        .wrapping_add(tap * values)
}

#[derive(Clone, Copy)]
struct Chunk {
    rows: usize,
    width: usize,
    eps: f32,
}

impl Chunk {
    fn values(&self) -> usize {
        self.rows * self.width
    }

    fn normalize(
        &self,
        stream: &Stream,
        input: *const f32,
        weight: *const f32,
        full: *mut f32,
        rounded: *mut u16,
    ) -> Result<()> {
        check(
            unsafe {
                sys::blz_inkling_norm_rows(
                    input,
                    weight,
                    full,
                    rounded,
                    self.rows as i32,
                    self.width as i32,
                    self.eps,
                    stream.0,
                )
            },
            "Inkling resident RMSNorm",
        )
    }

    fn mix(
        &self,
        stream: &Stream,
        bank: *const f32,
        depth: usize,
        current: *const f32,
        query: *const f32,
        output: *mut f32,
    ) -> Result<()> {
        check(
            unsafe {
                sys::blz_mix_normalized_rows(
                    bank,
                    current,
                    query,
                    output,
                    depth as i32,
                    self.rows as i32,
                    self.width as i32,
                    stream.0,
                )
            },
            "Inkling resident residual mix",
        )
    }

    fn expand(&self, stream: &Stream, input: *const u16, output: *mut f32) -> Result<()> {
        check(
            unsafe { sys::blz_inkling_expand_bf16(input, output, self.values(), stream.0) },
            "Inkling residual expansion",
        )
    }

    fn activate(
        &self,
        compute: &Compute,
        w: &Workspace,
        controller: Option<(&Controller, *const f32)>,
        message_depth: usize,
        input: *const f32,
        norm: *const f32,
        output: *mut u16,
        capture: bool,
        windows: &[std::ops::Range<usize>],
    ) -> Result<()> {
        if let Some((controller, query)) = controller {
            self.mix(
                &compute.stream,
                w.messages.ptr(),
                message_depth,
                null(),
                query,
                w.message.ptr(),
            )?;
            for window in windows {
                let offset = window.start * self.width;
                compute.enqueue_controller(
                    &controller.down, &controller.up, norm, input.wrapping_add(offset),
                    w.message.at(offset), output.wrapping_add(offset), self.width,
                    window.len(), self.eps, capture,
                )?;
            }
            Ok(())
        } else {
            self.normalize(&compute.stream, input, norm, null_mut(), output)
        }
    }
}

pub(in crate::inkling) struct Step<'a> {
    span: Span,
    seq: &'a mut Sequence,
    input: &'a [Input],
    readout: Readout<'a>,
    output_offset: usize,
    verified: Option<VerifiedCommit>,
    skip_features: usize,
    pub(in crate::inkling) result: Option<Prediction>,
}

impl<'a> Step<'a> {
    pub(in crate::inkling) fn new(shape: &mut BatchShape, limits: &BatchShape, seq: &'a mut Sequence, input: &'a [Input], readout: Readout<'a>, skip_features: usize) -> Result<Self> {
        if let Readout::Verify { draft, .. } = &readout {
            ensure!(!draft.is_empty() && draft.len() + 1 == input.len(), "verification requires one row per draft plus its anchor");
        }
        let output_offset = shape.outputs;
        let span = shape.append(seq.row, seq.position, input.len(), seq.capacity, readout.kind(), limits)?;
        Ok(Self { span, seq, input, readout, output_offset, verified: None, skip_features, result: None })
    }

    fn set_result(&mut self, mut result: Option<Prediction>) -> Result<()> {
        if let Some(Prediction::Verified(kept, _)) = result {
            let Readout::Verify { cancel, .. } = &self.readout else {
                anyhow::bail!("unexpected verification verdict");
            };
            let selection = if cancel.requested() {
                result = Some(Prediction::Cancelled);
                CommitRows::Prefix(0)
            } else {
                CommitRows::accepted_drafts(kept)
            };
            self.verified = Some(Verification::new(self.span).resolve(selection, None)?);
        }
        self.result = result;
        Ok(())
    }

    fn committed(&self) -> Span {
        self.verified.map_or(self.span, VerifiedCommit::accepted)
    }

    fn sample(&mut self) -> Option<&mut super::SampleRow<'a>> {
        match &mut self.readout {
            Readout::Verify { sample, .. } => sample.as_mut(),
            Readout::Sample(sample) => Some(sample),
            _ => None,
        }
    }
}


struct RecurrentStep<'a, 'b, 'input> {
    model: &'a mut Model,
    steps: &'b mut [Step<'input>],
    windows: Vec<std::ops::Range<usize>>,
    chunk: Chunk,
    decode: bool,
    capture: bool,
    output_rows: usize,
    skip_features: usize,
    active: usize,
    depth: usize,
    position_stage: Cell<Option<usize>>,
}

impl ForwardOps for RecurrentStep<'_, '_, '_> {
    fn visits(&self) -> &[BoundVisit] {
        &self.model.walk.visits
    }

    fn begin(&mut self) -> Result<()> {
        let model = &mut *self.model;
        let s = &model.cfg;
        let steps = &*self.steps;
        let active = self.active;
        let rows = self.chunk.rows;
        let values = self.chunk.values();
        gpu::set_device(model.devices[active].id)?;
        let width_bytes = 2 * s.hidden;
        let embedding = model.ckpt.bytes("model.llm.embed.weight")?;
        if steps.len() == 1 {
            model.executor.position.host_slice_mut().copy_from_slice(&(steps[0].span.start() as i32).to_ne_bytes());
        }
        let (staging, image_flags) = model.executor.staging.host_slice_mut().split_at_mut(values * 2);
        for ((item, row), flag) in steps.iter().flat_map(|step| step.input)
            .zip(staging.chunks_exact_mut(width_bytes))
            .zip(image_flags)
        {
            match item {
                Input::Token(id) => {
                    let id = *id as usize;
                    ensure!(
                        id < s.unpadded_vocab,
                        "Inkling: token {id} outside vocabulary"
                    );
                    row.copy_from_slice(&embedding[id * width_bytes..][..width_bytes]);
                    *flag = 0;
                }
                Input::Image { values, offset, .. } => {
                    let data = values.get(*offset..offset.saturating_add(s.hidden)).context("image embedding width mismatch")?;
                    for (dst, word) in row.chunks_exact_mut(2).zip(data) {
                        dst.copy_from_slice(&word.to_ne_bytes());
                    }
                    *flag = 1;
                }
            }
        }
        let executor = &model.executor;
        let workspace = &executor.workspace[active];
        let stream = &model.devices[active].compute.stream;
        // Completing the step or draining it on error fences reuse of the staging buffer.
        unsafe { executor.staging.upload_regions(&workspace.input, [(0, values * 2 + rows)], stream) }?;
        check(
            unsafe {
                sys::blz_inkling_embed_rows(
                    workspace.input.ptr(),
                    workspace.input.at(values * 2),
                    executor.norm_embed.ptr(),
                    workspace.hidden.ptr(),
                    rows as i32,
                    s.hidden as i32,
                    s.eps,
                    stream.0,
                )
            },
            "Inkling device embeddings",
        )?;
        Ok(())
    }

    fn stages(&self) -> &[Range<usize>] {
        &self.model.walk.stages
    }

    fn enter_stage(&mut self, visit: BoundVisit) -> Result<()> {
        let model = &*self.model;
        let executor = &model.executor;
        let rank = visit.stage;
        let values = self.chunk.values();
        if let Some(handoff) = visit.handoff {
            let source = &executor.workspace[self.active];
            let destination = &executor.workspace[rank];
            executor.handoff[handoff].enqueue(
                &model.devices[self.active].compute.stream,
                &model.devices[rank].compute.stream,
                &[
                    (&source.hidden, &destination.hidden, values * 4),
                    (&source.bank, &destination.bank, values * self.depth * 4),
                ],
            )?;
            self.active = rank;
        }
        Ok(())
    }

    fn run_stage(&mut self, visits: Range<usize>) -> Result<()> {
        let first = self.model.walk.visits[visits.start];
        let device = &self.model.devices[first.stage];
        let rows = self.chunk.rows;
        let position = self.steps[0].span.start();
        let verify_single = self.steps.len() == 1
            && self.steps[0].readout.kind() == OutputRows::Verify
            && rows <= sys::BLZ_MOE_MAX_TOKENS as usize
            && rows <= device.scratch.batch();
        let can_graph = (rows == 1 || verify_single)
            && self.skip_features == 0
            && device.compute.graphs
            && device.capture_moe
            && device.parallel.is_none()
            && position >= self.model.cfg.conv - 1
            && visits.len() > 1;
        if !can_graph {
            self.enqueue_visits(visits.clone(), None)?;
            self.depth = self.depth_after(visits.end - 1);
            return Ok(());
        }

        for index in visits.clone() {
            let visit = self.model.walk.visits[index];
            self.steps[0].seq.visits[device.rank][visit.slot].kv.check_span(position, rows)?;
        }
        let max_tiles = crate::attention::relative::MAX_TILES;
        let (local_tiles, global_tiles) = if rows > 1 {
            (8, if position + rows <= 2048 { 8 } else { 32 })
        } else {
            (
                self.model.loops.window.div_ceil(64).clamp(1, max_tiles),
                (position + rows).div_ceil(64).next_power_of_two().clamp(16, max_tiles),
            )
        };
        self.upload_position(first.stage)?;
        let state = &self.steps[0].seq.visits[device.rank][first.slot];
        state.stage_graph.launch_or(
            (visits.end, rows, local_tiles, global_tiles, self.capture), &device.compute.stream,
            || self.enqueue_visits(visits.clone(), Some((local_tiles, global_tiles))),
            || self.enqueue_visits(visits.clone(), None),
        )?;
        self.depth = self.depth_after(visits.end - 1);
        Ok(())
    }

    fn finish(&mut self) -> Result<()> {
        self.finish_step()
    }
}

impl RecurrentStep<'_, '_, '_> {
    fn enqueue_visits(&self, visits: Range<usize>, recording: Option<(usize, usize)>) -> Result<()> {
        execution::run_visits(&self.model.walk.visits, visits, |_, visit| {
            let depth = self.mix_visit(visit, recording)?;
            self.feed_visit(visit, depth, recording.is_some())
        })
    }

    fn depth_after(&self, visit: usize) -> usize {
        let residual = self.model.residual_walk[visit];
        residual.depth + usize::from(residual.bank_slot.is_some())
    }

    fn upload_position(&self, stage: usize) -> Result<()> {
        if self.position_stage.get() != Some(stage) {
            let executor = &self.model.executor;
            let stream = &self.model.devices[stage].compute.stream;
            // A step completes before the host scalar can be overwritten.
            unsafe { executor.position.upload_regions(&executor.workspace[stage].position, [(0, size_of::<i32>())], stream) }?;
            self.position_stage.set(Some(stage));
        }
        Ok(())
    }

    fn mix_visit(&self, visit: BoundVisit, recording: Option<(usize, usize)>) -> Result<usize> {
        let model = &*self.model;
        let s = &model.cfg;
        let steps = &*self.steps;
        let windows = &self.windows;
        let chunk = self.chunk;
        let rows = chunk.rows;
        let values = chunk.values();
        let decode = self.decode;
        let skip_values = self.skip_features * s.hidden;
        let feature_values = values - skip_values;
        let executor = &model.executor;
        let features = executor.features.as_ref().filter(|_| self.capture);
        let index = visit.index;
        let id = visit.layer;
        let step = &model.residual_walk[index];
        let rank = visit.stage;
        let device = &model.devices[rank];
        let compute = &device.compute;
        let stream = &compute.stream;
        let workspace = &executor.workspace[rank];
        let weights = &executor.layers[id];
        let layer = &model.layers[id];
        if let Some(features) = features
            && let Some(tap) = visit.capture
        {
            features.capture(
                stream, tap, workspace.hidden.at(skip_values), feature_values, values,
            )?;
        }
        let depth = step.depth;
        let controller = (visit.pass > 0).then(|| layer.loop_inputs.as_ref().unwrap());
        let block_start = step.bank_slot.is_some();
        let graph_input = rows == 1 && id != 0 && device.capture_moe;
        let is_recording = recording.is_some();
        let normalize_current = || -> Result<()> {
            if id != 0 {
                chunk.normalize(stream, workspace.hidden.ptr(), null(), workspace.current.ptr(), null_mut())?;
            }
            Ok(())
        };
        let groups = if (id == 0 || layer.local) && controller.is_none() {
            1
        } else {
            3
        };
        let controller_batch = compute.qkv_controller_rows(s.hidden)
            .min(workspace.mixed.bytes() / (3 * s.hidden * size_of::<f32>()));
        let batched_controller = controller.filter(|_| controller_batch > 0 && (rows <= 16 || compute.wide_controller));
        let offsets = if groups == 3 || batched_controller.is_some() {
            [0, values, 2 * values, values, 2 * values]
        } else {
            [0; 5]
        };
        // Loop entry and input projections use stable stage buffers. Sequence-specific KV starts after this region.
        let prepare_input = || -> Result<()> {
            match step.loop_entry {
                Some(LoopEntry::Save) => {
                    copy_device(
                        stream,
                        workspace.entry.ptr::<f32>(),
                        workspace.hidden.ptr(),
                        values,
                    )?;
                }
                Some(LoopEntry::Rewind {
                    first_message,
                    previous_blocks,
                }) => {
                    if previous_blocks > 0 {
                        copy_device(stream, workspace.messages.ptr(), workspace.bank.at::<f32>(first_message * values),
                            previous_blocks * values)?;
                    }
                    chunk.normalize(
                        stream,
                        workspace.hidden.ptr(),
                        null(),
                        workspace.messages.at(previous_blocks * values),
                        null_mut(),
                    )?;
                    copy_device(
                        stream,
                        workspace.hidden.ptr::<f32>(),
                        workspace.entry.ptr(),
                        values,
                    )?;
                }
                None => {}
            }
            normalize_current()?;
            if let Some(c) = batched_controller {
                let queries = weights.messages.as_ref().unwrap();
                let down = std::array::from_fn(|i| &c.controllers[i].down);
                let up = std::array::from_fn(|i| &c.controllers[i].up);
                let mix_inputs = |offset, count| -> Result<()> {
                    check(unsafe {
                        sys::blz_mix_normalized_batch(workspace.bank.at::<f32>(offset),
                            workspace.current.at::<f32>(offset), weights.qkv_query.ptr(), workspace.mixed.ptr(),
                            depth as i32, rows as i32, count as i32, s.hidden as i32, 3,
                            if layer.local { 0 } else { s.hidden as i32 }, stream.0)
                    }, "Inkling batched QKV residual mix")?;
                    check(unsafe {
                        sys::blz_mix_normalized_batch(workspace.messages.at::<f32>(offset), null(),
                            queries.ptr(), workspace.message.ptr(), step.messages as i32, rows as i32,
                            count as i32, s.hidden as i32, 3, s.hidden as i32, stream.0)
                    }, "Inkling batched QKV message mix")?;
                    Ok(())
                };
                let controller_ops = |offset, count| {
                    compute.enqueue_qkv_controller_ops(down, up, workspace.mixed.ptr(), workspace.message.ptr(),
                        weights.qkv_norm.ptr(), workspace.input.at(offset), s.hidden, count, rows, s.eps)
                };
                if graph_input {
                    mix_inputs(0, 1)?;
                    controller_ops(0, 1)?;
                } else {
                    for (first, count) in windows.iter().flat_map(|window| window.clone().step_by(controller_batch)
                        .map(move |first| (first, (window.end - first).min(controller_batch)))) {
                        let offset = first * s.hidden;
                        mix_inputs(offset, count)?;
                        if rows == 1 && !is_recording {
                            compute.attention_input_graphs.launch(index, stream, || controller_ops(offset, count))?;
                        } else {
                            controller_ops(offset, count)?;
                        }
                    }
                }
            } else {
                for group in 0..groups {
                    let input = if id == 0 {
                        workspace.hidden.ptr()
                    } else {
                        let q = if layer.local { 0 } else { group };
                        chunk.mix(
                            stream,
                            workspace.bank.ptr(),
                            depth,
                            workspace.current.ptr(),
                            weights.qkv_query.at(q * s.hidden),
                            workspace.mixed.ptr(),
                        )?;
                        workspace.mixed.ptr()
                    };
                    let control = controller.map(|c| {
                        (
                            &c.controllers[group],
                            weights
                                .messages
                                .as_ref()
                                .unwrap()
                                .at::<f32>(group * s.hidden)
                                .cast_const(),
                        )
                    });
                    chunk.activate(
                        compute,
                        workspace,
                        control,
                        step.messages,
                        input,
                        weights.qkv_norm.at(group * s.hidden),
                        workspace.input.at(offsets[group]),
                        !graph_input, windows,
                    )?;
                }
            }
            Ok(())
        };
        if graph_input && !is_recording {
            compute.attention_input_graphs.launch(index, stream, prepare_input)?;
        } else {
            prepare_input()?;
        }
        let residual = AttentionResidual {
            weights: &weights.attention,
            scale: layer.attn_conv.scale,
            previous: if block_start { null() } else { workspace.hidden.ptr::<f32>().cast_const() },
            output: workspace.residual.ptr(),
        };
        let mut attention_graph = None;
        if let Some((local_tiles, global_tiles)) = recording {
            self.upload_position(rank)?;
            let tile_limit = if layer.local { local_tiles } else { global_tiles };
            attention_graph = Some(DeviceGraph {
                cache: None,
                position: workspace.position.ptr::<i32>().cast_const(),
                tile_limit,
            });
        } else if rows == 1 && layer.local && device.parallel.is_none() && compute.graphs && device.capture_moe {
            let item = &steps[0];
            let state = &item.seq.visits[device.rank][visit.slot];
            let pos = item.span.start();
            if pos + 1 >= state.kv.window() && pos >= s.conv - 1 {
                self.upload_position(rank)?;
                attention_graph = Some(DeviceGraph {
                    cache: Some(&state.decode_graph),
                    position: workspace.position.ptr::<i32>().cast_const(),
                    tile_limit: state.kv.window().div_ceil(64).min(crate::attention::relative::MAX_TILES),
                });
            }
        }
        model.attention_step(&visit, steps, &workspace.input, offsets, rows, decode, residual, attention_graph)?;
        Ok(depth + usize::from(block_start))
    }

    fn feed_visit(&self, visit: BoundVisit, depth: usize, recording: bool) -> Result<()> {
        let model = &*self.model;
        let s = &model.cfg;
        let steps = &*self.steps;
        let windows = &self.windows;
        let chunk = self.chunk;
        let rows = chunk.rows;
        let decode = self.decode;
        let batch = steps.len() > 1;
        let id = visit.layer;
        let step = &model.residual_walk[visit.index];
        let device = &model.devices[visit.stage];
        let compute = &device.compute;
        let stream = &compute.stream;
        let workspace = &model.executor.workspace[visit.stage];
        let weights = &model.executor.layers[id];
        let layer = &model.layers[id];
        let controller = (visit.pass > 0).then(|| layer.loop_inputs.as_ref().unwrap());
        let index = visit.index;
        let control = controller.map(|c| {
            (
                &c.controllers[3],
                weights
                    .messages
                    .as_ref()
                    .unwrap()
                    .at::<f32>(3 * s.hidden)
                    .cast_const(),
            )
        });
        let prefix = if decode { 0 } else if batch { (s.conv - 1) * s.hidden }
            else { (s.conv - 1).min(steps[0].span.start()) * s.hidden };
        let raw = workspace.raw_moe.at::<u16>(prefix);
        let graph_moe = rows == 1 && device.capture_moe;
        let enqueue = || {
            if let Some(slot) = step.bank_slot {
                chunk.normalize(stream, workspace.hidden.ptr(), null(), workspace.bank.at(slot * chunk.values()), null_mut())?;
            }
            chunk.normalize(stream, workspace.residual.ptr(), null(), workspace.current.ptr(), null_mut())?;
            chunk.mix(stream, workspace.bank.ptr(), depth, workspace.current.ptr(),
                weights.mlp_query.ptr(), workspace.mixed.ptr())?;
            chunk.activate(compute, workspace, control, step.messages, workspace.mixed.ptr(),
                weights.mlp_norm.ptr(), workspace.input.ptr(), !graph_moe, windows)?;
            compute.enqueue_routes(&layer.router, workspace.input.ptr(), &weights.route_bias, rows, s.top_k,
                s.route_scale, workspace.routes.ptr(), workspace.route_weights.ptr())?;
            for window in windows {
                let input = window.start * s.hidden;
                let route = window.start * s.top_k;
                compute.enqueue_experts(model.expert_offsets[visit.stage] + visit.weight, workspace.input.at(input), window.len(),
                    workspace.routes.at(route), workspace.route_weights.at(route), raw.wrapping_add(input))?;
            }
            Ok(())
        };
        if graph_moe && !recording {
            compute.moe_graphs.launch(index, stream, enqueue)?;
        } else {
            enqueue()?;
        }
        for item in steps.iter() {
            let span = item.span;
            let state = &item.seq.visits[device.rank][visit.slot];
            let history = (s.conv - 1).min(span.start());
            let offset = span.offset * s.hidden;
            let raw = raw.wrapping_add(offset);
            if span.len == 1 {
                check(unsafe {
                    sys::blz_inkling_decode_mlp_residual(
                        raw, workspace.residual.at(offset), weights.mlp.ptr(),
                        workspace.rounded.at(offset), state.history[3].ptr(), s.hidden as i32, s.conv as i32,
                        history as i32, layer.mlp_conv.scale, stream.0,
                    )
                }, "Inkling decode MLP residual")?;
                continue;
            }
            let candidate = (item.readout.kind() == OutputRows::Verify).then(|| state.verification.as_ref().unwrap());
            let prefix = history * s.hidden;
            // Earlier spans have consumed their raw expert output, so these rows can hold the history.
            let window = raw.wrapping_sub(prefix);
            copy_device(
                stream,
                window,
                state.history[3].ptr::<u16>(),
                prefix,
            )?;
            check(
                unsafe {
                    sys::blz_inkling_mlp_residual_conv(
                        raw,
                        workspace.residual.at(offset),
                        window,
                        weights.mlp.ptr(),
                        workspace.rounded.at(offset),
                        null_mut(),
                        s.hidden as i32,
                        s.conv as i32,
                        history as i32,
                        span.len as i32,
                        0,
                        layer.mlp_conv.scale,
                        stream.0,
                    )
                },
                "Inkling resident MLP residual",
            )?;
            save_history(
                stream,
                &state.history[3],
                candidate.map(|buffers| &buffers[3]),
                window,
                prefix,
                span.len * s.hidden,
                (s.conv - 1) * s.hidden,
            )?;
        }
        chunk.expand(stream, workspace.rounded.ptr(), workspace.hidden.ptr())?;
        Ok(())
    }

    fn finish_step(&mut self) -> Result<()> {
        let model = &mut *self.model;
        let s = &model.cfg;
        let steps = &mut *self.steps;
        let chunk = self.chunk;
        let values = chunk.values();
        let output_rows = self.output_rows;
        let skip_features = self.skip_features;
        let skip_values = skip_features * s.hidden;
        let feature_values = values - skip_values;
        let active = self.active;
        let depth = self.depth;
        let executor = &model.executor;
        let features = executor.features.as_ref().filter(|_| self.capture);
        let device = &model.devices[active];
        let w = &executor.workspace[active];
        let stream = &device.compute.stream;
        if features.is_some() || output_rows > 0 {
            chunk.normalize(stream, w.hidden.ptr(), null(), w.current.ptr(), null_mut())?;
            chunk.mix(
                stream,
                w.bank.ptr(),
                depth,
                w.current.ptr(),
                executor.query_final.ptr(),
                w.mixed.ptr(),
            )?;
        }
        if let Some(features) = features {
            chunk.normalize(
                stream,
                w.mixed.ptr(),
                executor.norm_final.ptr(),
                w.current.ptr(),
                null_mut(),
            )?;
            features.capture(stream, 3, w.current.at(skip_values), feature_values, values)?;
        }
        model.read_outputs(steps, chunk, w, device, output_rows)?;
        if let Some(features) = features {
            let async_append = steps.len() == 1 && steps[0].readout.kind() != OutputRows::None;
            for item in steps.iter_mut() {
                let span = item.committed();
                let consumed = span.len;
                let skip = item.skip_features.min(consumed);
                if skip == consumed {
                    continue;
                }
                let first = span.offset + skip - skip_features;
                match features {
                    CapturedFeatures::Drafter(buffers) => {
                        let pointers = std::array::from_fn(|tap| buffers[tap].device_ptr().wrapping_add(first * s.hidden));
                        model.dflash.as_mut().unwrap().append(
                            &device.compute, pointers, span.row, span.start() + skip, consumed - skip, !async_append,
                        )?;
                        model.dflash_pending = async_append;
                    }
                    CapturedFeatures::Host(buffer) => {
                        let data = (first..first + consumed - skip).map(|index| {
                            std::array::from_fn(|tap| {
                                let row = feature_ptr(buffer, values, tap).wrapping_add(index * s.hidden);
                                unsafe { std::slice::from_raw_parts(row, s.hidden) }.to_vec()
                            })
                        }).collect::<Vec<_>>();
                        model.draft.as_ref().unwrap().append(
                            &device.compute, item.seq.draft.as_mut().unwrap(), span.start() + skip, &data,
                        )?;
                    }
                }
            }
        }
        for item in steps.iter() {
            if let Some(commit) = item.verified && commit.accepted().len > 0 {
                commit.apply(|span| model.commit_verified_history(item.seq, span.len))?;
            }
        }
        for item in steps {
            let accepted = item.committed();
            let draws = item.readout.kind().count(accepted.len);
            if let Some(sample) = item.sample() {
                for _ in 0..draws { sample.rng.next_f32(); }
            }
            item.seq.position = accepted.kv_len;
        }
        Ok(())
    }
}

impl Model {
    fn attention_step(
        &self, visit: &crate::layer_walk::BoundVisit, steps: &[Step<'_>], input: &DevBuf, offsets: [usize; 5],
        rows: usize, decode: bool, residual: AttentionResidual<'_>, graph: AttentionGraph<'_>,
    ) -> Result<()> {
        let shape = &self.cfg;
        let stage = &self.devices[visit.stage];
        let layer = &self.layers[visit.layer];
        let weights = &self.executor.layers[visit.layer].relative;
        let segments = |rank: usize| steps.iter().map(move |item| {
            let state = &item.seq.visits[rank][visit.slot];
            let candidate = (item.readout.kind() == OutputRows::Verify).then(|| state.verification.as_ref().unwrap());
            (item.span, &state.kv, &state.history, candidate)
        });
        let Some(group) = &stage.parallel else {
            return layer.attention.project(weights, shape, layer.local, &stage.scratch, &stage.compute,
                input, offsets, AttentionOutput::Residual(residual), decode, graph, segments(stage.rank));
        };
        let elements = rows * shape.hidden;
        let input_bytes = (elements + offsets[..3].iter().copied().max().unwrap_or(0)) * 2;
        for peer in &group.peers {
            peer.send_input.enqueue(&stage.compute.stream, &peer.compute.stream, &[(input, &peer.input, input_bytes)])?;
        }
        gpu::set_device(stage.id)?;
        layer.attention.project(weights, shape, layer.local, &stage.scratch, &stage.compute, input, offsets,
            AttentionOutput::Partial(group.partial.ptr()), decode, None, segments(stage.rank))?;
        for peer in &group.peers {
            let (attention, weights) = &peer.layers[&visit.layer];
            gpu::set_device(peer.id)?;
            attention.project(weights, shape, layer.local, &peer.scratch, &peer.compute, &peer.input, offsets,
                AttentionOutput::Partial(peer.partial.ptr()), decode, None, segments(peer.rank))?;
        }
        for (index, peer) in group.peers.iter().enumerate() {
            peer.receive_partial.enqueue(&peer.compute.stream, &stage.compute.stream, &[(&peer.partial, &group.incoming, elements * 4)])?;
            let round = if index + 1 == group.peers.len() { group.rounded.ptr() } else { null_mut() };
            check(unsafe {
                sys::blz_accumulate_f32(group.partial.ptr(), group.incoming.ptr(), elements as i64, round, stage.compute.stream.0)
            }, "reduce attention output projection")?;
        }
        for (span, _, history, candidate) in segments(stage.rank) {
            let offset = span.offset * shape.hidden;
            AttentionScratch::finish_attention(&stage.compute, group.rounded.at(offset), shape.hidden, shape.conv,
                span.start(), span.len, history, candidate, residual.at(offset))?;
        }
        Ok(())
    }

    fn commit_verified_history(&self, seq: &Sequence, consumed: usize) -> Result<()> {
        let taps = self.cfg.conv - 1;
        let history = taps.min(seq.position);
        let total = history + consumed;
        let keep = total.min(taps);
        if keep == 0 {
            return Ok(());
        }
        for rank in self.attention_ranks() {
            let (copies, count) = seq.history_copies.get(rank.rank).context("missing verification history table")?;
            gpu::set_device(rank.device)?;
            check(unsafe {
                sys::blz_copy_row_windows(copies.ptr(), *count, (total - keep) as i32,
                    keep as i32, rank.compute.stream.0)
            }, "commit verified convolution history")?;
        }
        Ok(())
    }

    pub(super) fn drain_resident(&self) {
        for rank in self.attention_ranks() {
            if gpu::set_device(rank.device).is_ok() {
                let _ = rank.compute.stream.sync();
            }
        }
        for group in self.devices.iter().filter_map(|device| device.parallel.as_ref()) {
            for peer in &group.peers {
                peer.send_input.drain();
                peer.receive_partial.drain();
            }
        }
        for handoff in &self.executor.handoff {
            handoff.drain();
        }
    }

    pub(super) fn forward_gpu<'a>(
        &mut self,
        seq: &'a mut Sequence,
        input: &'a [Input],
        readout: Readout<'a>,
        skip_features: usize,
    ) -> Result<Option<Prediction>> {
        let mut shape = BatchShape::default();
        let mut step = Step::new(&mut shape, &self.batch_limits(1), seq, input, readout, skip_features)?;
        self.forward_steps(std::slice::from_mut(&mut step), shape)?;
        Ok(step.result)
    }

    pub(in crate::inkling) fn forward_steps(&mut self, steps: &mut [Step<'_>], shape: BatchShape) -> Result<()> {
        let result = self.enqueue_forward(steps, shape);
        if result.is_err() {
            self.drain_resident();
        }
        result
    }

    pub(in crate::inkling) fn readout_rows(&self) -> usize {
        self.devices[self.walk.output_stage()].compute.readout_rows(self.cfg.unpadded_vocab)
    }

    pub(in crate::inkling) fn reserve_sampling(&self, rows: usize) -> Result<bool> {
        let device = &self.devices[self.walk.output_stage()];
        gpu::set_device(device.id)?;
        Ok(device.compute.reserve_sampling(self.cfg.unpadded_vocab, rows))
    }

    pub(in crate::inkling) fn batch_limits(&self, sequences: usize) -> BatchShape {
        BatchShape { rows: self.prefill_chunk, outputs: self.prefill_chunk, sequences }
    }

    fn enqueue_forward(&mut self, steps: &mut [Step<'_>], shape: BatchShape) -> Result<()> {
        ensure!(shape.sequences > 0, "an execution step needs at least one span");
        if self.dflash_pending {
            let output = &self.devices[self.walk.output_stage()];
            gpu::set_device(output.id)?;
            output.compute.stream.sync()?;
            self.dflash_pending = false;
        }
        let rows = shape.rows;
        let batch = shape.sequences > 1;
        let decode = steps.iter().all(|item| item.span.len == 1);
        let windows = if decode {
            std::iter::once(0..rows).collect()
        } else {
            steps.iter().map(|step| step.span.offset..step.span.offset + step.span.len).collect()
        };
        let chunk = Chunk { rows, width: self.cfg.hidden, eps: self.cfg.eps };
        let skip_features = if batch { 0 } else { steps[0].skip_features };
        let capture = steps.iter().any(|item| item.skip_features < item.span.len);
        let active = self.walk.input_stage();
        execution::forward(&mut RecurrentStep {
            model: self, steps, windows, chunk, decode, capture, output_rows: shape.outputs, skip_features, active, depth: 0, position_stage: Cell::new(None),
        })
    }

    fn read_outputs(&self, steps: &mut [Step<'_>], chunk: Chunk, w: &Workspace, device: &super::Device, rows: usize) -> Result<()> {
        let stream = &device.compute.stream;
        if rows == 0 {
            return stream.sync();
        }
        let norm = self.executor.norm_final.ptr();
        if rows == chunk.rows {
            chunk.normalize(stream, w.mixed.ptr(), norm, null_mut(), w.input.ptr())?;
        } else {
            for item in steps.iter() {
                let range = item.span.output_rows(item.readout.kind());
                if range.is_empty() { continue; }
                let part = Chunk { rows: range.len(), ..chunk };
                part.normalize(stream, w.mixed.at(range.start * chunk.width), norm, null_mut(),
                    w.input.at(item.output_offset * chunk.width))?;
            }
        }
        let s = &self.cfg;
        let cpu_draft = match &steps[0].readout { Readout::Verify { draft, .. } => Some(*draft), _ => None };
        if let [item] = steps
            && let Some(sample) = item.sample()
            && (!sample.params.uses_device_sampling() || !device.compute.reserve_sampling(s.unpadded_vocab, rows))
        {
            let scores = device.compute.read_device_scores(&self.head, w.input.ptr(), s.unpadded_vocab, rows)?;
            let mut rng = sample.rng.clone();
            let mut logits = Vec::with_capacity(s.unpadded_vocab);
            let mut picks = scores.chunks_exact(s.unpadded_vocab).map(|row| {
                logits.clear();
                logits.extend(row.iter().copied().map(from_bf16));
                cpu::softcap(&mut logits, s.logit_cap);
                crate::sampler::sample_logits(&logits, sample.params, &mut rng)
            });
            let result = if let Some(draft) = cpu_draft {
                let (kept, next) = crate::speculation::match_picks(draft, picks);
                Prediction::Verified(kept, next)
            } else {
                Prediction::Token(picks.next().unwrap())
            };
            return item.set_result(Some(result));
        }
        let mut programs = Vec::<SamplingRow>::new();
        for item in steps.iter_mut() {
            let rows = item.readout.kind().count(item.span.len);
            if let Some(sample) = item.sample() {
                let mut rng = sample.rng.clone();
                programs.extend((0..rows).map(|_| sample.params.row(rng.next_f32())));
            }
        }
        ensure!(programs.is_empty() || programs.len() == rows, "GPU batch mixes greedy and sampled output rows");
        let picks = if programs.is_empty() {
            device.compute.read_device_picks(&self.head, w.input.ptr(), s.unpadded_vocab, rows)?
        } else {
            device.compute.sample_device_programs(&self.head, w.input.ptr(), s.unpadded_vocab, &programs, s.logit_cap)?
        };
        for item in steps {
            let count = item.readout.kind().count(item.span.len);
            let offset = item.output_offset;
            let next = &picks[offset..offset + count];
            let result = match &item.readout {
                Readout::None => None,
                Readout::Greedy | Readout::Sample(_) => Some(Prediction::Token(next[0])),
                Readout::Verify { draft, .. } => {
                    let (kept, next) = crate::speculation::match_picks(draft, next.iter().copied());
                    Some(Prediction::Verified(kept, next))
                }
            };
            item.set_result(result)?;
        }
        Ok(())
    }

}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires CUDA"]
    fn rank_projection_sum_rounds_only_after_the_last_partial() -> Result<()> {
        gpu::set_device(0)?;
        let stream = Stream::new()?;
        let sum = DevBuf::from_slice(&[1.0f32, -1.0])?;
        let partial = DevBuf::from_slice(&[1.0f32 / 256.0, -1.0 / 256.0])?;
        let rounded = DevBuf::new(2 * size_of::<u16>())?;
        for output in [null_mut(), rounded.ptr()] {
            check(unsafe { sys::blz_accumulate_f32(sum.ptr(), partial.ptr(), 2, output, stream.0) },
                "accumulate rank projection")?;
        }
        stream.sync()?;
        let expected = [1.0 + 1.0 / 128.0, -1.0 - 1.0 / 128.0];
        assert_eq!(rounded.download::<u16>(2)?.into_iter().map(from_bf16).collect::<Vec<_>>(), expected);
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn rejected_rows_cannot_replace_committed_convolution_history() -> Result<()> {
        gpu::set_device(0)?;
        let stream = Stream::new()?;
        let committed = DevBuf::from_slice(&[10u16, 11, 12])?;
        let pending = DevBuf::new(7 * size_of::<u16>())?;
        let source = DevBuf::from_slice(&[10u16, 11, 12, 20, 21, 22, 23])?;
        save_history(&stream, &committed, Some(&pending), source.ptr(), 3, 4, 3)?;
        stream.sync()?;
        assert_eq!(committed.download::<u16>(3)?, [10, 11, 12]);
        let keep = 3;
        let consumed = 2;
        let wider = DevBuf::new(keep * 2 * size_of::<u16>())?;
        let wider_pending = DevBuf::from_slice(&[0u16, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13])?;
        let copies = DevBuf::from_slice(&[
            sys::blz_row_copy { dst: committed.ptr(), src: pending.ptr(), width: 1 },
            sys::blz_row_copy { dst: wider.ptr(), src: wider_pending.ptr(), width: 2 },
        ])?;
        check(unsafe { sys::blz_copy_row_windows(copies.ptr(), 2, consumed, keep as i32, stream.0) }, "copy history")?;
        stream.sync()?;
        assert_eq!(committed.download::<u16>(3)?, [12, 20, 21]);
        assert_eq!(wider.download::<u16>(6)?, [4, 5, 6, 7, 8, 9]);
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn sigmoid_routes_use_bias_only_for_ordering_and_preserve_expert_order() -> Result<()> {
        gpu::set_device(0)?;
        let stream = Stream::new()?;
        let logits = DevBuf::from_slice(&[0.0f32, 0.0, 2.0, -2.0, 0.0, 0.0, 0.0, 0.0])?;
        let bias = DevBuf::from_slice(&[0.0f32, 0.0, -1.0, 1.0])?;
        let ids = DevBuf::new(6 * size_of::<i32>())?;
        let weights = DevBuf::new(6 * size_of::<f32>())?;
        check(
            unsafe {
                sys::blz_router_sigmoid_topk(
                    logits.ptr(),
                    bias.ptr(),
                    2,
                    4,
                    3,
                    2.0,
                    ids.ptr(),
                    weights.ptr(),
                    stream.0,
                )
            },
            "sigmoid top-k test",
        )?;
        stream.sync()?;
        assert_eq!(ids.download::<i32>(6)?, [0, 1, 3, 0, 1, 3]);
        let actual = weights.download::<f32>(6)?;
        let tail = (1.0 + 2.0f32.exp()).recip();
        let scale = 2.0 / (1.0 + tail);
        let expected = [
            0.5 * scale,
            0.5 * scale,
            tail * scale,
            2.0 / 3.0,
            2.0 / 3.0,
            2.0 / 3.0,
        ];
        for (a, b) in actual.into_iter().zip(expected) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
        Ok(())
    }
}
