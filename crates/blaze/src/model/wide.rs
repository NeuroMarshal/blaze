//! Wide residual stream connections and optional shortcut-routed feed-forward blocks.
use super::*;
use crate::architecture::mistral::{Block, Ffn, Plan};

pub struct Reader {
    factors: DevBuf,
    norm: DevBuf,
    count: usize,
}
struct Connection {
    read: Reader,
    write: DevBuf,
}
struct Routed {
    shortcut: Reader,
    down: Linear,
    up: Linear,
    norm: DevBuf,
    bias: DevBuf,
    scale: f32,
}
pub struct Wide {
    mixer: Connection,
    ffn: Option<Connection>,
    routed: Option<Routed>,
    cap: f32,
}

fn factors(c: &Checkpoint, key: &str) -> Result<Vec<f32>> {
    let t = c.info(key)?;
    ensure!(
        t.dtype == Dtype::Bf16 && t.shape.len() == 1,
        "{key}: expected BF16 vector"
    );
    Ok(c.bytes(key)?
        .chunks_exact(2)
        .map(|p| half::bf16::from_le_bytes([p[0], p[1]]).to_f32())
        .collect())
}
fn sigmoid(v: f32) -> f32 {
    1. / (1. + (-v).exp())
}
impl Reader {
    fn load(c: &Checkpoint, stem: &str, norm: &str) -> Result<Self> {
        let v = factors(c, &format!("{stem}.read_logit"))?
            .into_iter()
            .map(sigmoid)
            .collect::<Vec<_>>();
        Ok(Self {
            factors: DevBuf::from_slice(&v)?,
            norm: load_vec(c, norm)?,
            count: v.len(),
        })
    }
    pub(super) fn final_read(c: &Checkpoint) -> Result<Self> {
        Self::load(c, "wide_residual_readout", "norm.weight")
    }
    pub(super) fn run_into(&self, m: &Model, rows: usize, out: *mut u16) -> Result<()> {
        let w = &m.work;
        let h = m.cfg.hidden as i32;
        let s = m.stream.0;
        check(
            unsafe {
                sys::blz_stream_read_rmsnorm(
                    w.streams.as_ref().unwrap().ptr(),
                    self.factors.ptr(),
                    self.norm.ptr(),
                    m.cfg.rms_eps,
                    rows as i32,
                    self.count as i32,
                    h,
                    0,
                    out,
                    s,
                )
            },
            "wide residual read + RMSNorm",
        )
    }
    pub(super) fn run(&self, m: &Model, rows: usize) -> Result<()> {
        self.run_into(m, rows, m.work.normed.ptr())
    }
    pub(super) fn write_and_run_into(&self, m: &Model, rows: usize, w_coeff: *const f32, out: *mut u16) -> Result<()> {
        let w = &m.work;
        check(
            unsafe {
                sys::blz_stream_write_read_rmsnorm(
                    w.streams.as_ref().unwrap().ptr(),
                    w.x.ptr(),
                    w_coeff,
                    self.factors.ptr(),
                    self.norm.ptr(),
                    m.cfg.rms_eps,
                    rows as i32,
                    self.count as i32,
                    m.cfg.hidden as i32,
                    0,
                    out,
                    m.stream.0,
                )
            },
            "wide residual write + read + RMSNorm",
        )
    }
}
impl Connection {
    fn load(c: &Checkpoint, p: &str, forget: f32) -> Result<Self> {
        let stem = format!("{p}_connection");
        let read = Reader::load(c, &format!("{stem}.reader"), &format!("{p}_norm.weight"))?;
        let mut v = factors(c, &format!("{stem}.writer.write_logit"))?
            .into_iter()
            .map(|x| 2. * sigmoid(x))
            .collect::<Vec<_>>();
        v.extend(
            factors(c, &format!("{stem}.writer.discount.retention_logit"))?
                .into_iter()
                .map(|x| 1. - forget * sigmoid(-x)),
        );
        Ok(Self {
            read,
            write: DevBuf::from_slice(&v)?,
        })
    }
    fn update(&self, m: &Model, rows: usize) -> Result<()> {
        let w = &m.work;
        check(
            unsafe {
                sys::blz_stream_write(
                    w.streams.as_ref().unwrap().ptr(),
                    w.x.ptr(),
                    self.write.ptr(),
                    rows as i32,
                    self.read.count as i32,
                    m.cfg.hidden as i32,
                    m.stream.0,
                )
            },
            "wide residual update",
        )
    }
    fn update_and_read(&self, m: &Model, rows: usize, next: &Reader, round_mx: bool) -> Result<()> {
        let w = &m.work;
        check(
            unsafe {
                sys::blz_stream_write_read_rmsnorm(
                    w.streams.as_ref().unwrap().ptr(),
                    w.x.ptr(),
                    self.write.ptr(),
                    next.factors.ptr(),
                    next.norm.ptr(),
                    m.cfg.rms_eps,
                    rows as i32,
                    self.read.count as i32,
                    m.cfg.hidden as i32,
                    i32::from(round_mx),
                    w.normed.ptr(),
                    m.stream.0,
                )
            },
            "wide residual update + read + RMSNorm",
        )
    }
}

pub(super) fn load(
    c: &Checkpoint,
    q: &QuantConfig,
    cfg: &ModelConfig,
    plan: &Plan,
    b: &Block,
    tp: &Tp,
    shards: &crate::config::TensorShards,
    s: &Stream,
) -> Result<Layer> {
    use crate::layer_walk::{tensor_channels, tensor_slice};
    let p = format!("layers.{}", b.raw);
    let a = format!("{p}.attention");
    let (r, w) = (tp.rank, tp.world);
    let all_proj = |base: &str, names: &[&str]| {
        Linear::load(
            c,
            q,
            &names
                .iter()
                .map(|n| (format!("{base}.{n}"), Cut::All))
                .collect::<Vec<_>>(),
            s,
        )
    };
    let rows_cut = |range: Range<usize>| if w == 1 { Cut::All } else { Cut::Rows(vec![range]) };
    let cols_cut = |range: Range<usize>| if w == 1 { Cut::All } else { Cut::Cols(range) };
    let slice_bf16 = |key: &str, range: Range<usize>, row_elems: usize| -> Result<DevBuf> {
        let bytes = c.bytes(key)?;
        let start = range.start * row_elems * 2;
        let end = range.end * row_elems * 2;
        ensure!(end <= bytes.len(), "{key}: slice {start}..{end} exceeds {} bytes", bytes.len());
        DevBuf::from_slice(&bytes[start..end])
    };
    let mixer = match b.mixer {
        LayerKind::Linear => {
            let g = cfg.gdn.as_ref().context("missing GDP config")?;
            let (u, kd, vd, ker) = (plan.updates, g.k_dim, g.v_dim, g.conv_kernel);
            let q_rows = tensor_channels(&shards.gdn_keys, kd);
            let k_rows = tensor_channels(&shards.gdn_keys, u * kd);
            let v_rows = tensor_channels(&shards.gdn_values, u * vd);
            let o_rows = tensor_channels(&shards.gdn_values, vd);
            let decay_rows = shards.gdn_values.clone();
            let beta_rows = tensor_channels(&shards.gdn_values, u);
            let mut conv = Vec::new();
            for (side, range) in [("q", &q_rows), ("k", &k_rows), ("v", &v_rows)] {
                let raw = c.bytes(&format!("{a}.{side}_conv1d.weight"))?;
                conv.extend_from_slice(&raw[range.start * ker * 2..range.end * ker * 2]);
            }
            let in_proj = Linear::load_exact(
                c,
                q,
                &[
                    (format!("{a}.wq"), rows_cut(q_rows)),
                    (format!("{a}.wk"), rows_cut(k_rows)),
                    (format!("{a}.wv"), rows_cut(v_rows)),
                    (format!("{a}.wo_gate"), rows_cut(o_rows.clone())),
                    (format!("{a}.w_decay"), rows_cut(decay_rows.clone())),
                    (format!("{a}.w_beta"), rows_cut(beta_rows)),
                ],
                s,
            )?;
            let out = Linear::load_exact(c, q, &[(format!("{a}.wo"), cols_cut(o_rows.clone()))], s)?;
            Mixer::Gdn(Gdn {
                in_proj,
                out,
                conv_w: DevBuf::from_slice(&conv)?,
                a_log: slice_bf16(&format!("{a}.decay.A_log"), decay_rows.clone(), 1)?,
                dt_bias: slice_bf16(&format!("{a}.decay.dt_bias"), decay_rows, 1)?,
                norm: slice_bf16(&format!("{a}.o_norm.weight"), o_rows, 1)?,
            })
        }
        LayerKind::Full => {
            let hd = cfg.attn.head_dim;
            let q_ch = tensor_channels(&shards.query, hd);
            let kv_ch = tensor_channels(&shards.kv, hd);
            let qkv = Linear::load(
                c,
                q,
                &[
                    (format!("{a}.wq"), rows_cut(q_ch.clone())),
                    (format!("{a}.wk"), rows_cut(kv_ch.clone())),
                    (format!("{a}.wv"), rows_cut(kv_ch)),
                ],
                s,
            )?;
            let o = Linear::load(c, q, &[(format!("{a}.wo"), cols_cut(q_ch))], s)?;
            Mixer::Attention(Attn {
                qkv,
                o,
                prep: AttentionPrep::Plain(dsa::Index::load(c, q, &a, plan.index_eps, s)?),
                index: None,
            })
        }
        _ => bail!("unsupported wide mixer"),
    };
    let mut routed = None;
    let (mlp, ffn) = match b.ffn {
        None => (Mlp::Absent, None),
        Some(Ffn::Dense(raw)) => {
            let base = format!("layers.{raw}.ffn");
            let stem = format!("{base}.ffn");
            let dense_inter = crate::config::need(&cfg.raw, "hidden_dim")?;
            let d_slice = tensor_slice("dense FFN rows", dense_inter, r, w)?;
            (
                Mlp::Dense {
                    gu: Linear::load(c, q, &[(format!("{stem}.w1"), rows_cut(d_slice.clone()))], s)?,
                    down: Linear::load(c, q, &[(format!("{stem}.w2"), cols_cut(d_slice))], s)?,
                },
                Some(Connection::load(c, &base, plan.forget)?),
            )
        }
        Some(Ffn::Routed(expert_slot)) => {
            let shared_gu = Linear::load(
                c,
                q,
                &[(format!("{p}.shared_experts.w1"), rows_cut(shards.intermediate.clone()))],
                s,
            )?;
            let shared_down = Linear::load(
                c,
                q,
                &[(format!("{p}.shared_experts.w2"), cols_cut(shards.intermediate.clone()))],
                s,
            )?;
            let mlp = if r == 0 {
                // Rank 0 alone owns HybridMoE and computes the routed latent contribution;
                // other TP ranks run only their shared-expert shard and merge in one all-reduce.
                routed = Some(Routed {
                    shortcut: Reader::load(
                        c,
                        &format!("{p}.shortcut_moe_reader"),
                        &format!("{p}.shortcut_moe_pre_norm.weight"),
                    )?,
                    down: all_proj(&p, &["routed_expert_down_proj"])?,
                    up: all_proj(&p, &["routed_expert_up_proj"])?,
                    norm: load_vec(c, &format!("{p}.routed_expert_norm.weight"))?,
                    bias: DevBuf::from_slice(c.bytes(&format!("{p}.router_biases"))?)?,
                    scale: plan.routed_scale,
                });
                let shared = SharedExpert {
                    gu: shared_gu,
                    down: shared_down,
                    gated: false,
                };
                Mlp::Moe {
                    expert_slot,
                    gate: all_proj(&p, &["gate"])?,
                    shared: Some(shared),
                }
            } else {
                Mlp::Dense {
                    gu: shared_gu,
                    down: shared_down,
                }
            };
            (mlp, Some(Connection::load(c, &format!("{p}.ffn"), plan.forget)?))
        }
    };
    let wide = Wide {
        mixer: Connection::load(c, &a, plan.forget)?,
        ffn,
        routed,
        cap: plan.cap,
    };
    Ok(Layer {
        mixer,
        mix: Mixing::Wide(Box::new(wide)),
        mlp,
        ple: None,
    })
}

pub(super) fn round_mx(x: *mut u16, n: usize, s: &Stream) -> Result<()> {
    check(
        unsafe { sys::blz_round_mxfp8(x, i32::try_from(n)?, s.0) },
        "MXFP8 activation",
    )
}
impl Wide {
    pub(super) fn routed_projections(&self) -> [Option<&Linear>; 2] {
        match &self.routed {
            Some(r) => [Some(&r.down), Some(&r.up)],
            None => [None, None],
        }
    }

    pub(super) fn run(&self, step: &mut LayeredStep<'_>, visit: BoundVisit) -> Result<()> {
        let m = step.model;
        let (w, s, t, h) = (&m.work, &m.stream, step.rows, m.cfg.hidden);
        let layer = &m.layers[visit.weight];
        if visit.index == 0 {
            check(
                unsafe {
                    sys::blz_hc_widen(
                        w.residual.ptr(),
                        t as i32,
                        self.mixer.read.count as i32,
                        h as i32,
                        w.streams.as_ref().unwrap().ptr(),
                        s.0,
                    )
                },
                "widen",
            )?;
        }
        // Fused cross-layer entry seam: flush previous layer's stream write (if deferred) + read shortcut & mixer
        // norms in a single HBM pass over `w.streams`. `w.residual` is free after visit 0 widens it into `w.streams`,
        // so the routed shortcut uses `w.residual` while the mixer reads `w.normed` directly.
        let pending = step.pending_wide_write.take();
        let mut moe_split: Option<usize> = None;
        let mut moe_deferred: Option<usize> = None;
        if let (Some(r), Mlp::Moe { gate, expert_slot, .. }) = (&self.routed, &layer.mlp) {
            if let Some((w_coeff, _)) = pending {
                check(
                    unsafe {
                        sys::blz_stream_write_read2_rmsnorm(
                            w.streams.as_ref().unwrap().ptr(),
                            w.x.ptr(),
                            w_coeff,
                            r.shortcut.factors.ptr(),
                            r.shortcut.norm.ptr(),
                            self.mixer.read.factors.ptr(),
                            self.mixer.read.norm.ptr(),
                            m.cfg.rms_eps,
                            t as i32,
                            self.mixer.read.count as i32,
                            h as i32,
                            w.residual.ptr(),
                            w.normed.ptr(),
                            s.0,
                        )
                    },
                    "wide residual write + dual read + RMSNorm",
                )?;
            } else {
                check(
                    unsafe {
                        sys::blz_stream_read2_rmsnorm(
                            w.streams.as_ref().unwrap().ptr(),
                            r.shortcut.factors.ptr(),
                            r.shortcut.norm.ptr(),
                            self.mixer.read.factors.ptr(),
                            self.mixer.read.norm.ptr(),
                            m.cfg.rms_eps,
                            t as i32,
                            self.mixer.read.count as i32,
                            h as i32,
                            w.residual.ptr(),
                            w.normed.ptr(),
                            s.0,
                        )
                    },
                    "wide residual dual read + RMSNorm",
                )?;
            }
            let MlpConfig::Moe { experts, top_k, .. } = m.cfg.mlp else {
                unreachable!()
            };
            let logits = w.proj.ptr::<f32>();
            check(
                unsafe {
                    sys::blz_gemm_bf16_f32(
                        m.lin.gemm,
                        w.residual.ptr(),
                        h as i64,
                        gate.bf16_rows().context("expected BF16 router")?,
                        logits,
                        experts as i64,
                        t as i32,
                        experts as i32,
                        h as i32,
                        s.0,
                    )
                },
                "router logits",
            )?;
            check(
                unsafe {
                    sys::blz_router_sigmoid_topk(
                        logits,
                        r.bias.ptr(),
                        t as i32,
                        experts as i32,
                        top_k as i32,
                        r.scale,
                        w.ids.ptr(),
                        w.weights.ptr(),
                        s.0,
                    )
                },
                "sigmoid routing",
            )?;
            let latent = w.moe_latent.as_ref().context("missing MoE latent buffer")?;
            r.down
                .run(&m.lin, w.residual.ptr(), h, t, latent.ptr(), r.down.n, s)?;
            round_mx(latent.ptr(), t * r.down.n, s)?;
            if m.moe_can_split_narrow(t) {
                m.moe_forward_begin(*expert_slot, latent.ptr(), t, w.ids.ptr(), w.weights.ptr())?;
                moe_split = Some(*expert_slot);
            } else {
                moe_deferred = Some(*expert_slot);
            }
        } else if let Some((w_coeff, _)) = pending {
            self.mixer.read.write_and_run_into(m, t, w_coeff, w.normed.ptr())?;
        } else {
            self.mixer.read.run(m, t)?;
        }
        match &layer.mixer {
            Mixer::Gdn(g) => m.gdn(g, visit.slot, t, step.spans.len(), step.verify, step.tree)?,
            Mixer::Attention(a) => m.attention(
                a,
                visit.slot,
                t,
                step.spans,
                step.sparse,
                step.verify,
                step.tree,
            )?,
        }
        m.all_reduce(w.x.ptr(), t * h)?;
        step.lap(if matches!(layer.mixer, Mixer::Gdn(_)) {
            2
        } else {
            1
        })?;
        let Some(ffn) = &self.ffn else {
            if m.dump_dir.is_some() {
                self.mixer.update(m, t)?;
            } else {
                step.pending_wide_write = Some((self.mixer.write.ptr(), self.mixer.read.count));
            }
            return Ok(());
        };
        let (up, down) = match &layer.mlp {
            Mlp::Dense { gu, down } => (gu, down),
            Mlp::Moe { shared: Some(shared), .. } => (&shared.gu, &shared.down),
            _ => bail!("missing wide FFN projections"),
        };
        // Fused seam: mixer stream_write + ffn stream_read + ffn RMSNorm + MXFP8 (directly to scratch when `up`
        // runs native MXFP8 GEMM, eliminating the intermediate BF16 round-trip and separate quant launch).
        if let Some((xc, xs)) = up.mxfp8_prequant_buf(&m.lin, t) {
            check(
                unsafe {
                    sys::blz_stream_write_read_rmsnorm_mxfp8(
                        w.streams.as_ref().unwrap().ptr(),
                        w.x.ptr(),
                        self.mixer.write.ptr(),
                        ffn.read.factors.ptr(),
                        ffn.read.norm.ptr(),
                        m.cfg.rms_eps,
                        t as i32,
                        self.mixer.read.count as i32,
                        h as i32,
                        xc,
                        xs,
                        s.0,
                    )
                },
                "wide residual update + read + RMSNorm -> MXFP8",
            )?;
            up.run_mxfp8_prequant(&m.lin, xc, xs, t, w.shared_act.ptr(), up.n, s)?;
        } else {
            self.mixer.update_and_read(m, t, &ffn.read, true)?;
            up.run(&m.lin, w.normed.ptr(), h, t, w.shared_act.ptr(), up.n, s)?;
        }
        if let Some((xc, xs)) = down.mxfp8_prequant_buf(&m.lin, t) {
            check(
                unsafe {
                    sys::blz_clamped_relu2_to_mxfp8(w.shared_act.ptr(), t as i32, up.n as i32, self.cap, xc, xs, s.0)
                },
                "clamped ReLU squared -> MXFP8",
            )?;
            down.run_mxfp8_prequant(&m.lin, xc, xs, t, w.x.ptr(), h, s)?;
        } else {
            check(
                unsafe {
                    sys::blz_clamped_relu2_mx(w.shared_act.ptr(), t as i32, up.n as i32, self.cap, s.0)
                },
                "clamped ReLU squared + MXFP8",
            )?;
            down.run(&m.lin, w.shared_act.ptr(), up.n, t, w.x.ptr(), h, s)?;
        }
        if let Some(r) = &self.routed {
            if let Some(slot) = moe_split {
                m.moe_forward_end(slot, t, w.weights.ptr(), w.moe_out.ptr())?;
            } else if let Some(slot) = moe_deferred {
                let latent = w.moe_latent.as_ref().unwrap();
                m.moe_forward(slot, latent.ptr(), t, w.ids.ptr(), w.weights.ptr(), w.moe_out.ptr())?;
            }
            if let Some((xc, xs)) = r.up.mxfp8_prequant_buf(&m.lin, t) {
                check(
                    unsafe {
                        sys::blz_rmsnorm_to_mxfp8(
                            w.moe_out.ptr(),
                            null_mut(),
                            r.norm.ptr(),
                            m.cfg.rms_eps,
                            t as i32,
                            r.up.k as i32,
                            0,
                            xc,
                            xs,
                            s.0,
                        )
                    },
                    "latent RMSNorm -> MXFP8",
                )?;
                r.up.run_mxfp8_prequant(&m.lin, xc, xs, t, w.shared.ptr(), h, s)?;
            } else {
                check(
                    unsafe {
                        sys::blz_rmsnorm(
                            w.moe_out.ptr(),
                            null_mut(),
                            r.norm.ptr(),
                            m.cfg.rms_eps,
                            t as i32,
                            r.up.k as i32,
                            0,
                            w.normed.ptr(),
                            s.0,
                        )
                    },
                    "latent RMSNorm",
                )?;
                r.up.run(&m.lin, w.normed.ptr(), r.up.k, t, w.shared.ptr(), h, s)?;
            }
            check(
                unsafe { sys::blz_add(w.x.ptr(), w.shared.ptr(), (t * h) as i64, w.x.ptr(), s.0) },
                "shared plus routed",
            )?;
        }
        m.all_reduce(w.x.ptr(), t * h)?;
        if m.dump_dir.is_some() {
            ffn.update(m, t)?;
            m.dump(
                format_args!("l{}_streams", visit.weight),
                w.streams.as_ref().unwrap().ptr(),
                t,
                h * self.mixer.read.count,
            )?;
        } else {
            step.pending_wide_write = Some((ffn.write.ptr(), ffn.read.count));
        }
        step.lap(3)
    }
}
