//! Per-token FP8 index shared by paged attention layers. The index lives at the
//! physical KV address, so prefix reuse and page ownership follow the KV table.
use super::*;

const DIM: usize = 128;
const TILE: usize = 16;
pub(super) const ROW_BYTES: usize = DIM + 4;

pub(super) struct Index {
    query: Linear,
    key: Linear,
    weights: Linear,
    q_norm: [DevBuf; 2],
    k_norm: [DevBuf; 2],
    eps: f32,
}

pub(crate) struct Workspace(*mut sys::blz_dsa_workspace);

// Handle is owned by a single Model / Mtp rank and only touched on that rank's ordered CUDA stream.
unsafe impl Send for Workspace {}
unsafe impl Sync for Workspace {}

impl Workspace {
    pub(crate) fn new() -> Result<Self> {
        let mut ptr = std::ptr::null_mut();
        check(unsafe { sys::blz_dsa_workspace_create(&mut ptr) }, "create DSA workspace")?;
        Ok(Self(ptr))
    }

    pub(crate) fn ptr(&self) -> *mut sys::blz_dsa_workspace {
        self.0
    }
}

impl Drop for Workspace {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { sys::blz_dsa_workspace_destroy(self.0) };
        }
    }
}

pub(super) struct Cache {
    layers: Vec<[DevBuf; 2]>,
    normed: DevBuf,
    key: DevBuf,
    query: DevBuf,
    weights: DevBuf,
    scores: DevBuf,
    scores_u32s: usize,
    ws: Workspace,
}

impl Cache {
    /// Bytes scaling linearly with KV token capacity (excluding fixed per-step scratch & score buffers).
    pub(super) fn token_layer_bytes(&self) -> usize {
        self.layers.iter().flatten().map(DevBuf::bytes).sum()
    }

    pub(super) fn append_tree_kv_bufs(&self, kvb: &mut Vec<sys::blz_row_buf>) {
        for [keys, scales] in &self.layers {
            kvb.push(sys::blz_row_buf { ptr: keys.ptr(), row_bytes: DIM as i64 });
            kvb.push(sys::blz_row_buf { ptr: scales.ptr(), row_bytes: 4 });
        }
    }

    #[allow(dead_code)]
    pub(super) fn bytes(&self) -> usize {
        self.token_layer_bytes()
            + self.normed.bytes()
            + self.key.bytes()
            + self.query.bytes()
            + self.weights.bytes()
            + self.scores.bytes()
    }

    pub(super) fn alloc(
        cfg: &ModelConfig,
        rows: usize,
        capacity: usize,
        count: usize,
        s: &Stream,
    ) -> Result<Option<Self>> {
        let Some(p) = &cfg.mistral else {
            return Ok(None);
        };
        let ws = Workspace::new()?;
        let alloc = |n| DevBuf::zeroed(n, s);
        let mut layers = Vec::with_capacity(count);
        for _ in 0..count {
            layers.push([alloc(capacity * DIM)?, alloc(capacity * 4)?]);
        }
        // Keep >= 64 MiB score scratch (same footprint as TILE=16 at 1M) so shorter contexts batch hundreds of prefill rows at once.
        let scores_u32s = (TILE * capacity.min(cfg.max_positions)).max(16 * 1024 * 1024);
        Ok(Some(Self {
            layers,
            normed: alloc(rows * cfg.hidden * 2)?,
            key: alloc(rows * DIM * 2)?,
            query: alloc(rows * p.index_heads * DIM * 2)?,
            weights: alloc(rows * p.index_heads * 2)?,
            scores: alloc(scores_u32s * 4)?,
            scores_u32s,
            ws,
        }))
    }
}

impl Index {
    pub(super) fn projections(&self) -> [&Linear; 3] {
        [&self.query, &self.key, &self.weights]
    }

    pub(super) fn load(
        c: &Checkpoint,
        q: &QuantConfig,
        base: &str,
        eps: f32,
        s: &Stream,
    ) -> Result<Self> {
        let name = |n: &str| format!("{base}.indexer.{n}");
        let projection = |n: &str| Linear::load(c, q, &[(name(n), Cut::All)], s);
        let norm = |n: &str| -> Result<_> {
            Ok([
                load_vec(c, &name(&format!("{n}.weight")))?,
                load_vec(c, &name(&format!("{n}.bias")))?,
            ])
        };
        Ok(Self {
            query: projection("wq_b")?,
            key: projection("wk")?,
            weights: projection("weights_proj")?,
            q_norm: norm("q_input_norm")?,
            k_norm: norm("k_norm")?,
            eps,
        })
    }

    pub(super) fn run(
        &self,
        m: &Model,
        slot: usize,
        t: usize,
        spans: &[Span],
        need_topk: bool,
        need_table: bool,
        verify: bool,
        tree: bool,
    ) -> Result<()> {
        let (w, s, h) = (&m.work, &m.stream, m.cfg.hidden);
        let cache = m.dsa.as_ref().context("missing DSA state")?;
        let [keys, scales] = &cache.layers[slot];
        let norm = |x: *const u16, n: &[DevBuf; 2], dim: usize, y: *mut u16| {
            check(
                unsafe {
                    sys::blz_vis_layernorm(
                        x,
                        n[0].ptr(),
                        n[1].ptr(),
                        self.eps,
                        t as i32,
                        dim as i32,
                        y,
                        s.0,
                    )
                },
                "index layer norm",
            )
        };
        self.key
            .run(&m.lin, w.normed.ptr(), h, t, cache.key.ptr(), DIM, s)?;
        norm(cache.key.ptr(), &self.k_norm, DIM, cache.key.ptr())?;
        check(
            unsafe {
                sys::blz_dsa_store(
                    cache.key.ptr(),
                    keys.ptr(),
                    scales.ptr(),
                    m.meta_ptr(m.meta.locs),
                    t as i32,
                    s.0,
                )
            },
            "store FP8 index",
        )?;
        if !need_table {
            return Ok(());
        }
        let budget = m.qsa_budget();
        let ctx_stride = m.ctx_stride();
        if !need_topk {
            if tree {
                // Short history (<= budget) tree verify: write committed prefix + ancestor tree slots only.
                return check(
                    unsafe {
                        sys::blz_dsa_fill_tree(
                            m.req_to_token.ptr(),
                            ctx_stride as i32,
                            m.meta_ptr::<i32>(m.meta.tok_row),
                            m.meta_ptr::<i32>(m.meta.seq_start),
                            m.meta_ptr::<i32>(m.meta.kv_lens),
                            spans.len() as i32,
                            m.meta_ptr::<u64>(m.meta.tree_mask),
                            budget as i32,
                            0,
                            w.qsa_table.as_ref().unwrap().ptr(),
                            QSA_TABLE_STRIDE as i32,
                            w.qsa_counts.as_ref().unwrap().ptr(),
                            t as i32,
                            s.0,
                        )
                    },
                    "tree physical slot fill",
                );
            }
            // Short history (<= budget) with host KV: every visible token attends causally, so skip query
            // projections, FP8 scoring, and top-k selection and write the exact physical page slots directly.
            return check(
                unsafe {
                    sys::blz_dsa_fill_causal(
                        m.req_to_token.ptr(),
                        ctx_stride as i32,
                        m.meta_ptr::<i32>(m.meta.tok_row),
                        m.meta_ptr::<i64>(m.meta.positions),
                        budget as i32,
                        0,
                        w.qsa_table.as_ref().unwrap().ptr(),
                        QSA_TABLE_STRIDE as i32,
                        w.qsa_counts.as_ref().unwrap().ptr(),
                        t as i32,
                        s.0,
                    )
                },
                "causal physical slot fill",
            );
        }
        norm(w.normed.ptr(), &self.q_norm, h, cache.normed.ptr())?;
        wide::round_mx(cache.normed.ptr(), t * h, s)?;
        let heads = self.weights.n;
        self.query.run(
            &m.lin,
            cache.normed.ptr(),
            h,
            t,
            cache.query.ptr(),
            heads * DIM,
            s,
        )?;
        self.weights
            .run(&m.lin, w.normed.ptr(), h, t, cache.weights.ptr(), heads, s)?;
        // Eager prefill packs score scratch tightly to max kv_len; decode/verify (including CUDA graphs)
        // bucket scratch_stride by qsa_kv_bucket(max_kv_len) (encoded in GraphKey) instead of scanning up to 1M.
        let eager_prefill = t > TILE && !verify && spans.iter().any(|sp| sp.len > 1);
        let max_len = spans
            .iter()
            .map(|sp| sp.kv_len)
            .max()
            .unwrap_or(ctx_stride)
            .clamp(1, ctx_stride);
        let (scratch_stride, tile) = if eager_prefill {
            let rows_fit = ((cache.scores_u32s / max_len) & !15usize).clamp(TILE, t);
            (max_len, rows_fit)
        } else {
            let bucket = qsa_kv_bucket(max_len).min(ctx_stride);
            (bucket, TILE)
        };
        for r in (0..t).step_by(tile) {
            if tree {
                check(
                    unsafe {
                        sys::blz_dsa_select_tree_ws(
                            cache.query.at(r * heads * DIM),
                            cache.weights.at(r * heads),
                            heads as i32,
                            keys.ptr(),
                            scales.ptr(),
                            m.req_to_token.ptr(),
                            ctx_stride as i32,
                            m.meta_ptr::<i32>(m.meta.tok_row).add(r),
                            m.meta_ptr::<i32>(m.meta.seq_start),
                            m.meta_ptr::<i32>(m.meta.kv_lens),
                            spans.len() as i32,
                            m.meta_ptr::<u64>(m.meta.tree_mask),
                            r as i32,
                            budget as i32,
                            0,
                            scratch_stride as i32,
                            cache.scores.ptr(),
                            w.qsa_table.as_ref().unwrap().at(r * QSA_TABLE_STRIDE),
                            QSA_TABLE_STRIDE as i32,
                            w.qsa_counts.as_ref().unwrap().at(r),
                            (t - r).min(tile) as i32,
                            cache.ws.ptr(),
                            s.0,
                        )
                    },
                    "tree top-k token selection",
                )?;
            } else {
                check(
                    unsafe {
                        sys::blz_dsa_select_window_ws(
                            cache.query.at(r * heads * DIM),
                            cache.weights.at(r * heads),
                            heads as i32,
                            keys.ptr(),
                            scales.ptr(),
                            m.req_to_token.ptr(),
                            ctx_stride as i32,
                            m.meta_ptr::<i32>(m.meta.tok_row).add(r),
                            m.meta_ptr::<i64>(m.meta.positions).add(r),
                            budget as i32,
                            0,
                            scratch_stride as i32,
                            cache.scores.ptr(),
                            w.qsa_table.as_ref().unwrap().at(r * QSA_TABLE_STRIDE),
                            QSA_TABLE_STRIDE as i32,
                            w.qsa_counts.as_ref().unwrap().at(r),
                            (t - r).min(tile) as i32,
                            cache.ws.ptr(),
                            s.0,
                        )
                    },
                    "causal top-k token selection",
                )?;
            }
        }
        Ok(())
    }
}
