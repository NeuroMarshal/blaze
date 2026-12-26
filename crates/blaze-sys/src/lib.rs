//! Raw C ABI of the CUDA runtime functions blaze uses and of the blaze kernels (kernels/include/blaze/*.h).
//! Pointers are device memory unless the header says otherwise; every launch takes the caller's CUDA stream.
#![allow(non_camel_case_types)]

use std::ffi::{c_char, c_int, c_void};

pub type cudaStream_t = *mut c_void;
pub type cudaError_t = c_int;
pub type bf16 = u16;

pub const CUDA_SUCCESS: cudaError_t = 0;
pub const MEMCPY_H2D: c_int = 1;
pub const MEMCPY_D2H: c_int = 2;
pub const MEMCPY_D2D: c_int = 3;
pub const HOST_ALLOC_PORTABLE: u32 = 1;
pub const HOST_ALLOC_MAPPED: u32 = 2;
pub const STREAM_NON_BLOCKING: u32 = 1;

// CUDA runtime
unsafe extern "C" {
    pub fn blaze_set_log_callback(callback: Option<unsafe extern "C" fn(message: *const c_char)>);
    /// Load stages (kernels/include/blaze/log.h): op begin 0 (returns the id), progress 1, end 2.
    pub fn blaze_set_stage_callback(
        callback: Option<unsafe extern "C" fn(op: c_int, id: i64, text: *const c_char, done: f64, total: f64, unit: *const c_char, ok: c_int) -> i64>,
    );
    pub fn cudaGetErrorString(err: cudaError_t) -> *const c_char;
    pub fn cudaSetDevice(device: c_int) -> cudaError_t;
    pub fn cudaGetDeviceCount(count: *mut c_int) -> cudaError_t;
    pub fn cudaGetDevice(device: *mut c_int) -> cudaError_t;
    pub fn cudaDeviceSynchronize() -> cudaError_t;
    pub fn cudaDeviceCanAccessPeer(can_access: *mut c_int, device: c_int, peer: c_int) -> cudaError_t;
    pub fn cudaDeviceEnablePeerAccess(peer: c_int, flags: u32) -> cudaError_t;
    pub fn cudaGetLastError() -> cudaError_t;
    pub fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> cudaError_t;
    pub fn cudaMalloc(ptr: *mut *mut c_void, bytes: usize) -> cudaError_t;
    pub fn cudaFree(ptr: *mut c_void) -> cudaError_t;
    pub fn cudaHostAlloc(ptr: *mut *mut c_void, bytes: usize, flags: u32) -> cudaError_t;
    pub fn cudaFreeHost(ptr: *mut c_void) -> cudaError_t;
    pub fn cudaHostGetDevicePointer(dev: *mut *mut c_void, host: *mut c_void, flags: u32) -> cudaError_t;
    pub fn cudaMemcpy(dst: *mut c_void, src: *const c_void, bytes: usize, kind: c_int) -> cudaError_t;
    pub fn cudaMemcpyAsync(dst: *mut c_void, src: *const c_void, bytes: usize, kind: c_int, s: cudaStream_t) -> cudaError_t;
    pub fn cudaMemcpyPeerAsync(dst: *mut c_void, dst_device: c_int, src: *const c_void, src_device: c_int,
        bytes: usize, s: cudaStream_t) -> cudaError_t;
    pub fn cudaMemcpy2DAsync(dst: *mut c_void, dpitch: usize, src: *const c_void, spitch: usize, width: usize,
                             height: usize, kind: c_int, s: cudaStream_t) -> cudaError_t;
    pub fn cudaMemsetAsync(dst: *mut c_void, value: c_int, bytes: usize, s: cudaStream_t) -> cudaError_t;
    pub fn cudaStreamCreateWithFlags(s: *mut cudaStream_t, flags: u32) -> cudaError_t;
    pub fn cudaStreamDestroy(s: cudaStream_t) -> cudaError_t;
    pub fn cudaStreamSynchronize(s: cudaStream_t) -> cudaError_t;
    pub fn cudaStreamBeginCapture(s: cudaStream_t, mode: c_int) -> cudaError_t;
    pub fn cudaStreamEndCapture(s: cudaStream_t, graph: *mut cudaGraph_t) -> cudaError_t;
    pub fn cudaGraphInstantiate(exec: *mut cudaGraphExec_t, graph: cudaGraph_t, flags: u64) -> cudaError_t;
    pub fn cudaGraphLaunch(exec: cudaGraphExec_t, s: cudaStream_t) -> cudaError_t;
    pub fn cudaGraphExecDestroy(exec: cudaGraphExec_t) -> cudaError_t;
    pub fn cudaGraphDestroy(graph: cudaGraph_t) -> cudaError_t;
    pub fn cudaDeviceGraphMemTrim(device: c_int) -> cudaError_t;
    pub fn cudaDeviceGetAttribute(value: *mut c_int, attr: c_int, device: c_int) -> cudaError_t;
    pub fn cudaEventCreateWithFlags(e: *mut cudaEvent_t, flags: u32) -> cudaError_t;
    pub fn cudaEventDestroy(e: cudaEvent_t) -> cudaError_t;
    pub fn cudaEventSynchronize(e: cudaEvent_t) -> cudaError_t;
    pub fn cudaEventElapsedTime(ms: *mut f32, start: cudaEvent_t, end: cudaEvent_t) -> cudaError_t;
    pub fn cudaEventQuery(e: cudaEvent_t) -> cudaError_t;
    pub fn cudaEventRecord(e: cudaEvent_t, s: cudaStream_t) -> cudaError_t;
    pub fn cudaStreamWaitEvent(s: cudaStream_t, e: cudaEvent_t, flags: u32) -> cudaError_t;
}

pub type cudaEvent_t = *mut c_void;
pub const EVENT_DISABLE_TIMING: u32 = 2;

pub type cudaGraph_t = *mut c_void;
pub type cudaGraphExec_t = *mut c_void;
pub const CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
pub const ATTR_MULTIPROCESSOR_COUNT: c_int = 16;
pub const ATTR_L2_CACHE_SIZE: c_int = 38;
pub const ATTR_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const ATTR_COMPUTE_CAPABILITY_MINOR: c_int = 76;

// blaze/ops.h
#[repr(C)]
pub struct blz_gemm {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct blz_row_copy {
    pub dst: *mut bf16,
    pub src: *const bf16,
    pub width: i64,
}

unsafe extern "C" {
    pub fn blz_rmsnorm(x: *const bf16, residual: *mut bf16, w: *const bf16, eps: f32, rows: c_int, dim: c_int,
                       zero_centered: c_int, out: *mut bf16, s: cudaStream_t) -> cudaError_t;
    pub fn blz_gated_rmsnorm(x: *const bf16, ld_x: i64, z: *const bf16, ld_z: i64, w: *const bf16, eps: f32,
                             tokens: c_int, heads: c_int, dim: c_int, act: c_int, out: *mut bf16, s: cudaStream_t)
                             -> cudaError_t;
    pub fn blz_attn_prep(qg: *const bf16, ld_qg: i64, k: *mut bf16, ld_k: i64, positions: *const i64, q_norm: *const bf16, k_norm: *const bf16,
                         eps: f32, zero_centered: c_int, tokens: c_int, heads: c_int, kv_heads: c_int, head_dim: c_int,
                         rotary_dim: c_int, inv_freq: *const f32, rope_scale: f32, q_out: *mut bf16, gate: *mut bf16,
                         s: cudaStream_t) -> cudaError_t;
    pub fn blz_attn_prep_mrope(qg: *const bf16, ld_qg: i64, k: *mut bf16, ld_k: i64, positions: *const i64, pos_h: *const i64,
                               pos_w: *const i64, freq_comp: *const u8, q_norm: *const bf16, k_norm: *const bf16, eps: f32,
                               zero_centered: c_int, tokens: c_int, heads: c_int, kv_heads: c_int, head_dim: c_int,
                               rotary_dim: c_int, inv_freq: *const f32, rope_scale: f32, q_out: *mut bf16, gate: *mut bf16,
                               s: cudaStream_t) -> cudaError_t;
    pub fn blz_mul_sigmoid(x: *mut bf16, gate: *const bf16, n: i64, s: cudaStream_t) -> cudaError_t;
    pub fn blz_silu_mul(gate: *const bf16, ld_gate: i64, up: *const bf16, ld_up: i64, rows: c_int, n: c_int,
                        out: *mut bf16, s: cudaStream_t) -> cudaError_t;
    pub fn blz_add_sigmoid_scaled(a: *const bf16, b: *const bf16, gate_logit: *const bf16, ld_gate: i64, rows: c_int,
                                  dim: c_int, out: *mut bf16, s: cudaStream_t) -> cudaError_t;
    pub fn blz_router_topk(logits: *const bf16, ld: i64, tokens: c_int, experts: c_int, k: c_int, renorm: c_int,
                           ids: *mut i32, w: *mut f32, s: cudaStream_t) -> cudaError_t;
    pub fn blz_router_sigmoid_topk(logits: *const f32, bias: *const f32, tokens: c_int, experts: c_int,
        k: c_int, scale: f32, ids: *mut i32, weights: *mut f32, s: cudaStream_t) -> cudaError_t;
    pub fn blz_add(a: *const bf16, b: *const bf16, n: i64, out: *mut bf16, s: cudaStream_t) -> cudaError_t;
    pub fn blz_accumulate_f32(sum: *mut f32, part: *const f32, n: i64, rounded: *mut bf16, s: cudaStream_t) -> cudaError_t;
    pub fn blz_copy_row_windows(copies: *const blz_row_copy, count: c_int, start: c_int,
        rows: c_int, s: cudaStream_t) -> cudaError_t;
    pub fn blz_gdn_gate(a: *const bf16, ld_a: i64, b: *const bf16, ld_b: i64, a_log: *const bf16, dt_bias: *const bf16,
                        tokens: c_int, v_heads: c_int, g: *mut f32, beta: *mut f32, s: cudaStream_t) -> cudaError_t;
    pub fn blz_gdn_conv(x: *const bf16, ldx: i64, seq_start: *const i32, slots: *const i32, seqs: c_int,
                        channels: c_int, kernel: c_int, weight: *const bf16, state: *mut bf16, out: *mut bf16,
                        s: cudaStream_t) -> cudaError_t;
    pub fn blz_gdn_recurrent(qkv: *const bf16, g: *const f32, beta: *const f32, seq_start: *const i32,
                             slots: *const i32, seqs: c_int, tokens: c_int, k_heads: c_int, v_heads: c_int, dk: c_int,
                             dv: c_int, state: *mut f32, out: *mut bf16, s: cudaStream_t) -> cudaError_t;
    pub fn blz_gdn_conv_prefill(x: *const bf16, ldx: i64, seq_start: *const i32, slots: *const i32, tokens: c_int,
                                channels: c_int, kernel: c_int, weight: *const bf16, state: *mut bf16, out: *mut bf16,
                                stream: cudaStream_t) -> cudaError_t;
    pub fn blz_gdn_conv_ex(x: *const bf16, ldx: i64, seq_start: *const i32, slots: *const i32, seqs: c_int,
                           channels: c_int, kernel: c_int, weight: *const bf16, state: *mut bf16, out: *mut bf16,
                           write_state: c_int, s: cudaStream_t) -> cudaError_t;
    pub fn blz_gdn_recurrent_ex(qkv: *const bf16, g: *const f32, beta: *const f32, seq_start: *const i32,
                                slots: *const i32, seqs: c_int, tokens: c_int, k_heads: c_int, v_heads: c_int, dk: c_int,
                                dv: c_int, state: *mut f32, out: *mut bf16, write_state: c_int, s: cudaStream_t)
                                -> cudaError_t;
    pub fn blz_gdn_prefill_workspace_bytes(max_tokens: c_int, v_heads: c_int, dv: c_int) -> usize;
    pub fn blz_gdn_prefill_workspace_bytes_ex(max_tokens: c_int, v_heads: c_int, dv: c_int, updates: c_int) -> usize;
    pub fn blz_gdn_recurrent_ws(qkv: *const bf16, g: *const f32, beta: *const f32, seq_start: *const i32,
                                slots: *const i32, seqs: c_int, tokens: c_int, k_heads: c_int, v_heads: c_int, dk: c_int,
                                dv: c_int, state: *mut f32, out: *mut bf16, write_state: c_int, workspace: *mut c_void,
                                workspace_bytes: usize, s: cudaStream_t) -> cudaError_t;
    pub fn blz_gdn_conv_commit_batch(qkv_ptrs: *const *mut bf16, weight_ptrs: *const *const bf16,
                                     state_ptrs: *const *mut bf16, layers: c_int, meta: *const i32, channels: c_int,
                                     kernel: c_int, s: cudaStream_t) -> cudaError_t;
    pub fn blz_gdn_recurrent_commit_batch(qkv_ptrs: *const *const bf16, g_ptrs: *const *const f32,
                                          beta_ptrs: *const *const f32, state_ptrs: *const *mut f32, layers: c_int,
                                          meta: *const i32, k_heads: c_int, v_heads: c_int, dk: c_int, dv: c_int,
                                          s: cudaStream_t) -> cudaError_t;
    pub fn blz_gdn_recurrent_commit_batch_ex(qkv_ptrs: *const *const bf16, g_ptrs: *const *const f32,
                                             beta_ptrs: *const *const f32, state_ptrs: *const *mut f32, layers: c_int,
                                             meta: *const i32, k_heads: c_int, v_heads: c_int, dk: c_int, dv: c_int,
                                             updates: c_int, s: cudaStream_t) -> cudaError_t;
    pub fn blz_argmax_bf16(logits: *const bf16, rows: c_int, vocab: c_int, ld: i64, out: *mut i32,
                           s: cudaStream_t) -> cudaError_t;
    pub fn blz_argmax_part(logits: *const bf16, rows: c_int, vocab: c_int, ld: i64, col0: c_int, pairs: *mut f32,
                           s: cudaStream_t) -> cudaError_t;
    pub fn blz_argmax_merge(pairs: *const f32, world: c_int, rows: c_int, out: *mut i32, s: cudaStream_t) -> cudaError_t;
    pub fn blz_set_req_to_token(req_to_token: *mut i32, index: *const i64, slot: *const i64, n: c_int,
                                s: cudaStream_t) -> cudaError_t;
    pub fn blz_l2_prefetch(p: *const c_void, bytes: usize, s: cudaStream_t) -> cudaError_t;
    pub fn blz_gather_rows(src: *const bf16, ld_src: i64, rows: *const i32, n: c_int, dim: c_int, dst: *mut bf16,
                           s: cudaStream_t) -> cudaError_t;
    pub fn blz_fp8_block_dequant(w: *const u8, scale: *const c_void, scale_is_f32: c_int, n: c_int, k: c_int,
                                 block_n: c_int, block_k: c_int, out: *mut bf16, s: cudaStream_t) -> cudaError_t;
    pub fn blz_gemm_create(out: *mut *mut blz_gemm) -> c_int;
    pub fn blz_gemm_destroy(g: *mut blz_gemm);
    pub fn blz_gemm_bf16(g: *mut blz_gemm, x: *const bf16, ldx: i64, w: *const bf16, out: *mut bf16, ldo: i64,
                         m: c_int, n: c_int, k: c_int, s: cudaStream_t) -> cudaError_t;
    pub fn blz_gemm_bf16_f32(g: *mut blz_gemm, x: *const bf16, ldx: i64, w: *const bf16, out: *mut f32, ldo: i64,
                             m: c_int, n: c_int, k: c_int, s: cudaStream_t) -> cudaError_t;
}

// blaze/vision.h
unsafe extern "C" {
    pub fn blz_vis_layernorm(x: *const bf16, gamma: *const bf16, beta: *const bf16, eps: f32, rows: c_int, dim: c_int,
                             out: *mut bf16, s: cudaStream_t) -> cudaError_t;
    pub fn blz_vis_embed_pos(x: *mut bf16, bias: *const bf16, table: *const bf16, side: c_int, grid_h: c_int, grid_w: c_int,
                             merge: c_int, dim: c_int, s: cudaStream_t) -> cudaError_t;
    pub fn blz_vis_qkv_rope(qkv: *const bf16, bias: *const bf16, grid_h: c_int, grid_w: c_int, merge: c_int, heads: c_int,
                            head_dim: c_int, theta: f32, q: *mut bf16, k: *mut bf16, v: *mut bf16, s: cudaStream_t) -> cudaError_t;
    pub fn blz_vis_attention(q: *const bf16, k: *const bf16, v: *const bf16, n: c_int, heads: c_int, head_dim: c_int,
                             o: *mut bf16, s: cudaStream_t) -> cudaError_t;
    pub fn blz_vis_pixtral_qkv_rope(qkv: *const bf16, grid_h: c_int, grid_w: c_int, heads: c_int, head_dim: c_int,
                                    theta: f32, q: *mut bf16, k: *mut bf16, v: *mut bf16, s: cudaStream_t) -> cudaError_t;
    pub fn blz_vis_pixtral_merge(x: *const bf16, grid_h: c_int, grid_w: c_int, merge: c_int, dim: c_int,
                                 out: *mut bf16, s: cudaStream_t) -> cudaError_t;
    pub fn blz_vis_bias_residual(g: *const bf16, bias: *const bf16, res: *const bf16, rows: c_int, dim: c_int, out: *mut bf16,
                                 s: cudaStream_t) -> cudaError_t;
    pub fn blz_vis_bias_act(x: *mut bf16, bias: *const bf16, rows: c_int, dim: c_int, act: c_int, s: cudaStream_t) -> cudaError_t;
}

// blaze/vision_cpu.h
#[repr(C)]
#[derive(Clone, Copy)]
pub struct blz_vis_cfg {
    pub depth: c_int,
    pub hidden: c_int,
    pub heads: c_int,
    pub intermediate: c_int,
    pub patch: c_int,
    pub temporal: c_int,
    pub merge: c_int,
    pub channels: c_int,
    pub side: c_int,
    pub out_hidden: c_int,
    pub eps: f32,
    pub theta: f32,
    pub act_tanh: c_int,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct blz_vis_layer {
    pub n1_w: *const bf16,
    pub n1_b: *const bf16,
    pub qkv_w: *const bf16,
    pub qkv_b: *const bf16,
    pub proj_w: *const bf16,
    pub proj_b: *const bf16,
    pub n2_w: *const bf16,
    pub n2_b: *const bf16,
    pub fc1_w: *const bf16,
    pub fc1_b: *const bf16,
    pub fc2_w: *const bf16,
    pub fc2_b: *const bf16,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct blz_vis_weights {
    pub cfg: blz_vis_cfg,
    pub patch_w: *const bf16,
    pub patch_b: *const bf16,
    pub pos_table: *const bf16,
    pub layers: *const blz_vis_layer,
    pub mrg_norm_w: *const bf16,
    pub mrg_norm_b: *const bf16,
    pub mrg_fc1_w: *const bf16,
    pub mrg_fc1_b: *const bf16,
    pub mrg_fc2_w: *const bf16,
    pub mrg_fc2_b: *const bf16,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct blz_vis_pixtral_cfg {
    pub depth: c_int,
    pub hidden: c_int,
    pub heads: c_int,
    pub intermediate: c_int,
    pub patch: c_int,
    pub merge: c_int,
    pub channels: c_int,
    pub out_hidden: c_int,
    pub eps: f32,
    pub theta: f32,
    pub act_tanh: c_int,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct blz_vis_pixtral_layer {
    pub n1_w: *const bf16,
    pub wq_w: *const bf16,
    pub wk_w: *const bf16,
    pub wv_w: *const bf16,
    pub wo_w: *const bf16,
    pub n2_w: *const bf16,
    pub w1_w: *const bf16,
    pub w3_w: *const bf16,
    pub w2_w: *const bf16,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct blz_vis_pixtral_weights {
    pub cfg: blz_vis_pixtral_cfg,
    pub patch_w: *const bf16,
    pub ln_pre_w: *const bf16,
    pub layers: *const blz_vis_pixtral_layer,
    pub pre_proj_norm_w: *const bf16,
    pub merging_w: *const bf16,
    pub w_in_w: *const bf16,
    pub w_in_b: *const bf16,
    pub w_out_w: *const bf16,
    pub w_out_b: *const bf16,
}

unsafe extern "C" {
    pub fn blz_vis_cpu_encode(w: *const blz_vis_weights, pixels: *const bf16, grid_h: c_int, grid_w: c_int, threads: c_int,
                              out: *mut bf16, stages: *mut f32) -> c_int;
    pub fn blz_vis_cpu_encode_cancel(w: *const blz_vis_weights, pixels: *const bf16, grid_h: c_int, grid_w: c_int,
                                     threads: c_int, out: *mut bf16, stages: *mut f32, cancel: *const c_int) -> c_int;
    pub fn blz_vis_pixtral_cpu_encode_cancel(w: *const blz_vis_pixtral_weights, pixels: *const bf16, grid_h: c_int,
                                             grid_w: c_int, threads: c_int, out: *mut bf16, stages: *mut f32,
                                             cancel: *const c_int) -> c_int;
}

// KV cache, attention
pub const BLZ_BF16: c_int = 0;
pub const BLZ_I32: c_int = 0;
pub const BLZ_I64: c_int = 1;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct blz_index_ptr {
    pub ptr: *const c_void,
    pub kind: c_int,
}

/// A buffer of fixed-size rows (blaze/tree.h).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct blz_row_buf {
    pub ptr: *mut c_void,
    pub row_bytes: i64,
}

/// The draft tree's device buffers and shape (blaze/tree.h).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct blz_draft_tree {
    pub scores: *mut f32,
    pub tokens: *mut i64,
    pub parents: *mut i32,
    pub front_scores: *mut f32,
    pub front_tokens: *mut i64,
    pub front_node: *mut i32,
    pub ancestors: *mut i32,
    pub slot_base: i32,
    pub top_k: i32,
    pub max_depth: i32,
    pub cap: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct blz_nvfp4_pool {
    pub k_data: *const u8,
    pub v_data: *const u8,
    pub k_scale: *const u8,
    pub v_scale: *const u8,
    pub k_g: *const f32,
    pub v_g: *const f32,
    pub heads: c_int,
    pub dim: c_int,
    /// BLZ_KV_NVFP4 / BLZ_KV_FP8 / BLZ_KV_BF16
    pub format: c_int,
}

/// Device cache of the rows of a pool kept in host memory (blaze/qsa.h): row `slot` at line slot % lines when
/// tag[line] == slot.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct blz_nvfp4_row_cache {
    pub tag: *mut i32,
    pub k_data: *mut u8,
    pub v_data: *mut u8,
    pub k_scale: *mut u8,
    pub v_scale: *mut u8,
    pub lines: c_int,
}

unsafe extern "C" {
    pub fn blz_nvfp4_row_cache_invalidate(cache: blz_nvfp4_row_cache, loc: blz_index_ptr, n: i64, s: cudaStream_t) -> cudaError_t;
    pub fn blz_nvfp4_qsa_sparse_prefill_counts(
        q: *const c_void, q_stride_row: i64, q_stride_head: i64, q_heads: c_int, pool: blz_nvfp4_pool,
        req_to_token: *const i32, req_stride: i64, req_indices: blz_index_ptr, indices: *const i32,
        idx_stride_row: i64, idx_stride_group: i64, topk: c_int, counts: *const i32, cu_q: *const i32,
        kv_lens: *const i32, stage_cu: *const i32, batch: c_int, total_q: c_int, scale: f32, dtype: c_int,
        out: *mut c_void, out_stride_row: i64, out_stride_head: i64, s: cudaStream_t,
    ) -> cudaError_t;
    pub fn blz_nvfp4_qsa_stage(pool: blz_nvfp4_pool, req_to_token: *const i32, req_stride: i64, req_indices: blz_index_ptr, cu_k: *const i32,
                               batch: c_int, max_k: i64, out: blz_nvfp4_pool, s: cudaStream_t) -> cudaError_t;
    pub fn blz_kv_host_publish(packed: blz_nvfp4_pool, host: blz_nvfp4_pool, cache: blz_nvfp4_row_cache,
                               slots: *const i64, rows: c_int, s: cudaStream_t) -> cudaError_t;
    pub fn blz_kv_host_gather(pool: blz_nvfp4_pool, cache: blz_nvfp4_row_cache, table: *const i32, ldt: i64, counts: *const i32, rows: c_int,
                              max_count: c_int, out: blz_nvfp4_pool, out_stride: i64, fills: *mut i32, fill_n: *mut i32, fill_cap: c_int,
                              s: cudaStream_t) -> cudaError_t;
    pub fn blz_kv_host_fill(cache: blz_nvfp4_row_cache, out: blz_nvfp4_pool, fills: *const i32, fill_n: *const i32, fill_cap: c_int,
                            s: cudaStream_t) -> cudaError_t;
    pub fn blz_kv_host_dedup_gather(pool: blz_nvfp4_pool, cache: blz_nvfp4_row_cache, table: *const i32, ldt: i64,
                                    counts: *const i32, rows: c_int, max_count: c_int, ht_key: *mut i32, ht_val: *mut i32,
                                    ht_cap: c_int, unique_slots: *mut i32, unique_n: *mut i32, unique_cap: c_int,
                                    remapped: *mut i32, remap_stride: i64, out: blz_nvfp4_pool, fills: *mut i32,
                                    fill_n: *mut i32, fill_cap: c_int, s: cudaStream_t) -> cudaError_t;
}

pub const BLZ_KV_NVFP4: c_int = 0;
pub const BLZ_KV_FP8: c_int = 1;
pub const BLZ_KV_BF16: c_int = 2;
pub const BLZ_KV_TQ3: c_int = 3;
pub const BLZ_KV_FP16: c_int = 4;
pub const BLZ_KV_MXFP8: c_int = 5;
pub const BLZ_KV_MXFP4: c_int = 6;

unsafe extern "C" {
    pub fn blz_kv_sequence_slots(slots: *mut i32, start: c_int, capacity: c_int, rows: c_int, position: *const i32, table: *const i32, stream: cudaStream_t) -> cudaError_t;
    pub fn blz_nvfp4_kv_store(k: *const c_void, v: *const c_void, k_stride: i64, v_stride: i64, dtype: c_int,
                              loc: *const c_void, loc_type: c_int, tokens: i64, heads: c_int, dim: c_int,
                              k_data: *mut u8, v_data: *mut u8, k_scale: *mut u8, v_scale: *mut u8, k_g: *const f32,
                              v_g: *const f32, four_over_six: c_int, s: cudaStream_t) -> cudaError_t;
    pub fn blz_rht_rows(x: *mut bf16, tokens: i64, heads: c_int, tok_stride: i64, head_stride: i64, dim: c_int, inverse: c_int,
                        kind: c_int, s: cudaStream_t) -> cudaError_t;
    pub fn blz_rht_qkv(q: *mut bf16, q_heads: c_int, q_tok_stride: i64, k: *mut bf16, v: *mut bf16, kv_heads: c_int, kv_tok_stride: i64,
                       tokens: i64, dim: c_int, kind: c_int, s: cudaStream_t) -> cudaError_t;
    pub fn blz_rht_inverse_mul_sigmoid(x: *mut bf16, gate: *const bf16, tokens: i64, heads: c_int, dim: c_int, kind: c_int,
                                       s: cudaStream_t) -> cudaError_t;
    pub fn blz_tq3_kv_store(k: *const c_void, v: *const c_void, k_stride: i64, v_stride: i64, loc: *const c_void, loc_type: c_int,
                            tokens: i64, heads: c_int, dim: c_int, k_data: *mut u8, v_data: *mut u8, k_scale: *mut u8, v_scale: *mut u8,
                            s: cudaStream_t) -> cudaError_t;
    pub fn blz_kv_store_dense(k: *const c_void, v: *const c_void, k_stride: i64, v_stride: i64, loc: *const c_void,
                              loc_type: c_int, tokens: i64, heads: c_int, dim: c_int, format: c_int, k_data: *mut u8,
                              v_data: *mut u8, k_g: *const f32, v_g: *const f32, s: cudaStream_t) -> cudaError_t;
    pub fn blz_mxfp8_kv_store(k: *const c_void, v: *const c_void, k_stride: i64, v_stride: i64, loc: *const c_void,
                              loc_type: c_int, tokens: i64, heads: c_int, dim: c_int, k_data: *mut u8, v_data: *mut u8,
                              k_scale: *mut u8, v_scale: *mut u8, k_g: *const f32, v_g: *const f32,
                              s: cudaStream_t) -> cudaError_t;
    pub fn blz_mxfp4_kv_store(k: *const c_void, v: *const c_void, k_stride: i64, v_stride: i64, loc: *const c_void,
                              loc_type: c_int, tokens: i64, heads: c_int, dim: c_int, k_data: *mut u8, v_data: *mut u8,
                              k_scale: *mut u8, v_scale: *mut u8, k_g: *const f32, v_g: *const f32,
                              s: cudaStream_t) -> cudaError_t;
    pub fn blz_nvfp4_mha_decode(q: *const c_void, q_stride_tok: i64, q_stride_head: i64, q_heads: c_int,
                                pool: blz_nvfp4_pool, req_to_token: *const i32, req_stride: i64,
                                req_indices: blz_index_ptr, kv_lens: blz_index_ptr, batch: c_int, q_len: c_int,
                                splits: c_int, scale: f32, partial_o: *mut f32, partial_ml: *mut f32, dtype: c_int,
                                out: *mut c_void, out_stride_tok: i64, out_stride_head: i64,
                                s: cudaStream_t) -> cudaError_t;
    pub fn blz_nvfp4_mha_parts(q_heads: c_int, kv_heads: c_int, q_len: c_int, splits: c_int) -> c_int;
    pub fn blz_nvfp4_mha_prefill(q: *const c_void, q_stride_tok: i64, q_stride_head: i64, q_heads: c_int,
                                 pool: blz_nvfp4_pool, req_to_token: *const i32, req_stride: i64, req: i64, kv_len: c_int,
                                 q_len: c_int, scale: f32, f16_accumulate: c_int, dtype: c_int, out: *mut c_void,
                                 out_stride_tok: i64, out_stride_head: i64, s: cudaStream_t) -> cudaError_t;
    pub fn blz_nvfp4_mha_prefill_group_ok(q_heads: c_int, kv_heads: c_int) -> c_int;
    pub fn blz_mha_set_f16_accumulate(on: c_int);
    pub fn blz_mha_set_verify(mode: c_int);
    pub fn blz_nvfp4_mha_verify_tiles(q_heads: c_int, kv_heads: c_int, q_len: c_int) -> c_int;
    pub fn blz_mha_decode_window(q: *const c_void, q_stride_tok: i64, q_stride_head: i64, q_heads: c_int,
                                 pool: blz_nvfp4_pool, req_to_token: *const i32, req_stride: i64,
                                 req_indices: blz_index_ptr, kv_lens: blz_index_ptr, batch: c_int, q_len: c_int,
                                 splits: c_int, scale: f32, window: c_int, causal: c_int, partial_o: *mut f32, partial_ml: *mut f32,
                                 dtype: c_int, out: *mut c_void, out_stride_tok: i64, out_stride_head: i64,
                                 s: cudaStream_t) -> cudaError_t;
    pub fn blz_mha_decode_tail(q: *const c_void, q_stride_tok: i64, q_stride_head: i64, q_heads: c_int,
                               pool: blz_nvfp4_pool, req_to_token: *const i32, req_stride: i64,
                               req_indices: blz_index_ptr, kv_lens: blz_index_ptr, batch: c_int, splits: c_int, scale: f32,
                               window: c_int, tail: *const i32, tail_len: c_int, tail_stride: c_int, partial_o: *mut f32,
                               partial_ml: *mut f32, dtype: c_int, out: *mut c_void, out_stride_tok: i64,
                               out_stride_head: i64, s: cudaStream_t) -> cudaError_t;
    pub fn blz_nvfp4_mha_tree(q: *const c_void, q_stride_tok: i64, q_stride_head: i64, q_heads: c_int,
                              pool: blz_nvfp4_pool, req_to_token: *const i32, req_stride: i64,
                              req_indices: blz_index_ptr, kv_lens: blz_index_ptr, batch: c_int, q_len: c_int,
                              splits: c_int, scale: f32, tree_mask: *const u64, partial_o: *mut f32, partial_ml: *mut f32,
                              dtype: c_int, out: *mut c_void, out_stride_tok: i64, out_stride_head: i64,
                              s: cudaStream_t) -> cudaError_t;
    // draft trees (blaze/tree.h)
    pub fn blz_gdn_conv_tree(x: *const bf16, ldx: i64, parent: *const i32, seq_start: *const i32, slots: *const i32,
                             seqs: c_int, channels: c_int, kernel: c_int, weight: *const bf16, state: *const bf16,
                             out: *mut bf16, record: *mut bf16, s: cudaStream_t) -> cudaError_t;
    pub fn blz_gdn_conv_rec(x: *const bf16, ldx: i64, seq_start: *const i32, slots: *const i32, seqs: c_int, channels: c_int,
                            kernel: c_int, weight: *const bf16, state: *mut bf16, out: *mut bf16, write_state: c_int,
                            record: *mut bf16, s: cudaStream_t) -> cudaError_t;
    pub fn blz_gdn_recurrent_tree(qkv: *const bf16, g: *const f32, beta: *const f32, prog: *const i32,
                                  seq_start: *const i32, slots: *const i32, seqs: c_int, k_heads: c_int, v_heads: c_int,
                                  dk: c_int, dv: c_int, state: *const f32, scratch: *mut f32, levels: c_int,
                                  out: *mut bf16, s: cudaStream_t) -> cudaError_t;
    pub fn blz_gdn_multi_update_tree(qkv: *const bf16, g: *const f32, beta: *const f32, prog: *const i32,
                                     seq_start: *const i32, slots: *const i32, seqs: c_int, k_heads: c_int,
                                     v_heads: c_int, dk: c_int, dv: c_int, updates: c_int, state: *const f32,
                                     scratch: *mut f32, levels: c_int, out: *mut bf16, s: cudaStream_t) -> cudaError_t;
    pub fn blz_gdn_tree_scratch_floats(seqs: c_int, v_heads: c_int, dv: c_int, levels: c_int) -> usize;
    pub fn blz_move_rows(bufs: *const blz_row_buf, nbuf: c_int, pairs: *const i32, n: c_int, s: cudaStream_t) -> cudaError_t;
    pub fn blz_candidate_topk(logits: *const f32, ids: *const i32, rows: c_int, c: c_int, k: c_int, probs: *mut f32,
                              tokens: *mut i64, s: cudaStream_t) -> cudaError_t;
    pub fn blz_cand_pack(logits: *const f32, ids: *const i32, id_offset: c_int, rows: c_int, c: c_int, rank: c_int,
                         world: c_int, pairs: *mut f32, s: cudaStream_t) -> cudaError_t;
    pub fn blz_cand_merge_topk(pairs: *const f32, world: c_int, rows: c_int, c: c_int, k: c_int, probs: *mut f32,
                               tokens: *mut i64, record: *mut i64, s: cudaStream_t) -> cudaError_t;
    pub fn blz_tree_begin(t: blz_draft_tree, items: c_int, probs: *const f32, tokens: *const i64, root_hidden: *const bf16,
                          dim: c_int, front_hidden: *mut bf16, s: cudaStream_t) -> cudaError_t;
    pub fn blz_tree_step(t: blz_draft_tree, items: c_int, step: c_int, probs: *const f32, tokens: *const i64,
                         hidden: *const bf16, dim: c_int, front_hidden: *mut bf16, s: cudaStream_t) -> cudaError_t;
    // EAGLE-4 draft (blaze/eagle.h)
    pub fn blz_gemv_wide(x: *const c_void, x_stride: i64, w: *const c_void, y: *mut c_void, y_stride: i64, rows: c_int,
                         n: c_int, k: c_int, s: cudaStream_t) -> cudaError_t;
    pub fn blz_rmsnorm_ld(x: *const bf16, ldx: i64, w: *const bf16, eps: f32, rows: c_int, dim: c_int, out: *mut bf16,
                          ldo: i64, s: cudaStream_t) -> cudaError_t;
    pub fn blz_cand_argmax(logits: *const f32, ids: *const i32, rows: c_int, c: c_int, col0: c_int, pairs: *mut f32, s: cudaStream_t)
                           -> cudaError_t;
    pub fn blz_widen_i32(src: *const i32, a: *mut i64, b: *mut i64, n: c_int, s: cudaStream_t) -> cudaError_t;
    pub fn blz_rmsnorm_ld_zc(x: *const bf16, ldx: i64, w: *const bf16, eps: f32, rows: c_int, dim: c_int, out: *mut bf16, ldo: i64,
                             s: cudaStream_t) -> cudaError_t;
    pub fn blz_rope_neox(x: *mut bf16, ld: i64, tokens: c_int, heads: c_int, head_dim: c_int, positions: *const i64,
                         inv_freq: *const f32, s: cudaStream_t) -> cudaError_t;
    pub fn blz_candidate_logits(hidden: *const bf16, ld_hidden: i64, rows: c_int, dim: c_int, table: *const bf16,
                                ids: *const i32, c: c_int, out: *mut f32, s: cudaStream_t) -> cudaError_t;
    pub fn blz_candidate_argmax(hidden: *const bf16, ld_hidden: i64, rows: c_int, dim: c_int, table: *const bf16,
                                ids: *const i32, c: c_int, col0: c_int, scratch: *mut f32, pairs: *mut f32,
                                tok_out: *mut i64, record_out: *mut i64, s: cudaStream_t) -> cudaError_t;
    pub fn blz_binary_lm_head_pack(table: *const bf16, vocab: c_int, dim: c_int, bits_out: *mut u32,
                                   scales_out: *mut f32, s: cudaStream_t) -> cudaError_t;
    pub fn blz_binary_lm_head_cand_stride(vocab: c_int) -> c_int;
    pub fn blz_binary_lm_head_argmax(hidden: *const bf16, ld_hidden: i64, rows: c_int, vocab: c_int, dim: c_int,
                                     bits: *const u32, scales: *const f32, table: *const bf16, col0: c_int,
                                     cand_buf: *mut i32, scratch: *mut f32, pairs: *mut f32, tok_out: *mut i64,
                                     record_out: *mut i64, s: cudaStream_t) -> cudaError_t;
    pub fn blz_candidate_topk_large(logits: *const f32, ids: *const i32, col0: c_int, rows: c_int, c: c_int, k: c_int,
                                    probs: *mut f32, tokens: *mut i64, s: cudaStream_t) -> cudaError_t;
    pub fn blz_binary_lm_head_topk(hidden: *const bf16, ld_hidden: i64, rows: c_int, vocab: c_int, dim: c_int,
                                   bits: *const u32, scales: *const f32, table: *const bf16, col0: c_int,
                                   cand_buf: *mut i32, logits_buf: *mut f32, k: c_int, probs_out: *mut f32,
                                   tokens_out: *mut i64, s: cudaStream_t) -> cudaError_t;
    pub fn blz_bf16_softmax_topk(logits: *const bf16, ld: i64, rows: c_int, cols: c_int, col0: c_int, k: c_int,
                                 probs_out: *mut f32, tokens_out: *mut i64, s: cudaStream_t) -> cudaError_t;
    pub fn blz_cand_merge(pairs: *const f32, world: c_int, rows: c_int, k: c_int, ids: *mut i32, vals: *mut f32,
                          s: cudaStream_t) -> cudaError_t;
    pub fn blz_head_rmsnorm(x: *mut bf16, ld: i64, tokens: c_int, heads: c_int, head_dim: c_int, w: *const bf16, eps: f32,
                            s: cudaStream_t) -> cudaError_t;
    pub fn blz_dflash_grouped_conv(x: *const bf16, ldx: i64, delta: *const bf16, delta_row: i64, delta_tap: i64,
                                   base: *const bf16, out: *mut bf16, ldo: i64, rows: c_int, channels: c_int,
                                   block_size: c_int, group_size: c_int, taps: c_int, s: cudaStream_t) -> cudaError_t;
    pub fn blz_dflash_walk(cand: *const i32, unary: *const f32, hproj: *const bf16, anchor: *const i64, pred: *const bf16,
                           succ: *const bf16, items: c_int, steps: c_int, k: c_int, rank: c_int, out: *mut i64,
                           s: cudaStream_t) -> cudaError_t;
    pub fn blz_candidate_pick(logits: *const f32, ids: *const i32, rows: c_int, c: c_int, token: *mut i64,
                              record: *mut i64, s: cudaStream_t) -> cudaError_t;
    pub fn blz_embed_gather(ids: *const i64, n: i64, table: *const u8, rows: i64, row_bytes: i64, out: *mut u8,
                            s: cudaStream_t) -> cudaError_t;
}

// linear layers
pub const BLZ_NVFP4_GEMV_MAX_ROWS: usize = 8;
pub const BLZ_NVFP4_MMA_MAX_ROWS: usize = 64;
pub const BLZ_SKINNY_MAX_ROWS: usize = 16;
pub const BLZ_SKINNY_EX_MAX_ROWS: usize = 64;
pub const BLZ_FP8_MMA_MAX_ROWS: usize = 16;
pub const BLZ_MXFP8_MMA_MAX_ROWS: usize = 64;
pub const BLZ_TOPK_MAX: usize = 64;
/// largest k of blz_topk
pub const BLZ_TOPK_LIMIT: usize = 128;
pub const BLZ_GEMV_WIDE_MAX_ROWS: usize = 8;
pub const BLZ_GEMV_WIDE_MAX_K: usize = 16384;
pub const BLZ_GEMV_WIDE_MAX_SMEM: usize = 96 * 1024;
pub const BLZ_MOE_MAX_TOKENS: usize = 16;

unsafe extern "C" {
    pub fn blz_nvfp4_gemv(x: *const bf16, ldx: i64, w: *const u8, scale: *const u8, alpha: *const f32, y: *mut bf16,
                          ldy: i64, rows: c_int, n: c_int, k: c_int, s: cudaStream_t) -> cudaError_t;
    pub fn blz_nvfp4_gemv_mma(x: *const bf16, ldx: i64, w: *const u8, scale: *const u8, alpha: *const f32, y: *mut bf16,
                              ldy: i64, rows: c_int, n: c_int, k: c_int, s: cudaStream_t) -> cudaError_t;
    pub fn blz_apply_penalties(logits: *mut bf16, ld: i64, rows: c_int, col0: c_int, ncols: c_int, ids: *const i32,
                               counts: *const i32, off: *const i32, presence: *const f32, frequency: *const f32,
                               s: cudaStream_t) -> cudaError_t;
    pub fn blz_topk(logits: *const bf16, ld: i64, rows: c_int, vocab: c_int, col0: c_int, k: c_int, vals: *mut f32,
                    ids: *mut i32, workspace: *mut c_void, s: cudaStream_t) -> cudaError_t;
    pub fn blz_topk_pack(vals: *const f32, ids: *const i32, lse: *const f32, rows: c_int, k: c_int, pairs: *mut f32,
                         s: cudaStream_t) -> cudaError_t;
    pub fn blz_logit_edits(logits: *mut bf16, ld: i64, rows: c_int, col0: c_int, ncols: c_int, ids: *const i32,
                           coef: *const f32, off: *const i32, s: cudaStream_t) -> cudaError_t;
    pub fn blz_token_mask(logits: *mut bf16, ld: i64, rows: c_int, col0: c_int, ncols: c_int, words: c_int, mask: *const u32,
                          mask_row: *const i32, s: cudaStream_t) -> cudaError_t;
    pub fn blz_row_lse(logits: *const bf16, ld: i64, rows: c_int, ncols: c_int, lse: *mut f32, s: cudaStream_t) -> cudaError_t;
    pub fn blz_fp8_gemv_mma(x: *const bf16, ldx: i64, w: *const u8, block_scale: *const f32, block_n: c_int,
                            alpha: *const f32, y: *mut bf16, ldy: i64, rows: c_int, n: c_int, k: c_int,
                            s: cudaStream_t) -> cudaError_t;
    pub fn blz_nvfp4_gemv_mma_cfg(x: *const bf16, ldx: i64, w: *const u8, scale: *const u8, alpha: *const f32, y: *mut bf16,
                                  ldy: i64, rows: c_int, n: c_int, k: c_int, split: c_int, tiles: c_int,
                                  s: cudaStream_t) -> cudaError_t;
    pub fn blz_nvfp4_mma_cfg_valid(rows: c_int, split: c_int, tiles: c_int) -> c_int;
    pub fn blz_mxfp8_gemv_mma_cfg(x: *const bf16, ldx: i64, w: *const u8, scale: *const u8, y: *mut bf16, ldy: i64, rows: c_int,
                                  n: c_int, k: c_int, split: c_int, tiles: c_int, s: cudaStream_t) -> cudaError_t;
    pub fn blz_mxfp8_mma_cfg_valid(rows: c_int, split: c_int, tiles: c_int) -> c_int;
    pub fn blz_mxfp8_gemv_mma(x: *const bf16, ldx: i64, w: *const u8, scale: *const u8, y: *mut bf16, ldy: i64, rows: c_int,
                              n: c_int, k: c_int, s: cudaStream_t) -> cudaError_t;
    pub fn blz_mxfp8_weight_dequant(w: *const u8, scale: *const u8, n: c_int, k: c_int, out: *mut bf16, s: cudaStream_t) -> cudaError_t;
    pub fn blz_mxfp8_gemm_supported() -> c_int;
    pub fn blz_mxfp8_quant_rows(x: *const bf16, ldx: i64, m: c_int, k: c_int, codes: *mut u8, scales: *mut u8,
                                s: cudaStream_t) -> cudaError_t;
    pub fn blz_mxfp8_gemm(xc: *const u8, xs: *const u8, wc: *const u8, ws: *const u8, y: *mut bf16, ldy: i64,
                          m: c_int, n: c_int, k: c_int, s: cudaStream_t) -> cudaError_t;
    pub fn blz_fp8_weight_dequant(w: *const u8, block_scale: *const f32, block_n: c_int, alpha: *const f32, n: c_int,
                                  k: c_int, out: *mut bf16, s: cudaStream_t) -> cudaError_t;
    pub fn blz_nvfp4_weight_dequant(w: *const u8, scale: *const u8, alpha: *const f32, n: c_int, k: c_int,
                                    out: *mut bf16, s: cudaStream_t) -> cudaError_t;
    // pp_link.h
    pub fn blz_pp_set(counters: *mut u64, v: u64, s: cudaStream_t) -> cudaError_t;
    pub fn blz_pp_ack(flag: *mut u64, counter: *const u64, receiver: c_int, s: cudaStream_t) -> cudaError_t;
    pub fn blz_pp_wait_ack(flag: *const u64, counter: *const u64, receivers: c_int, s: cudaStream_t) -> cudaError_t;
    pub fn blz_pp_copy(flag: *mut u64, slot_bytes: i64, counter: *const u64, send: c_int, offset: i64, dev: *mut c_void, bytes: i64,
                       s: cudaStream_t) -> cudaError_t;
    pub fn blz_pp_signal(flag: *mut u64, counter: *mut u64, bytes: u64, s: cudaStream_t) -> cudaError_t;
    pub fn blz_pp_wait(flag: *const u64, counter: *mut u64, s: cudaStream_t) -> cudaError_t;
    // nvfp4_gemm.h
    pub fn blz_nvfp4_quant_rows(x: *const u16, ldx: i64, m: c_int, k: c_int, codes: *mut u8, scales: *mut u8, row_scale: *mut f32,
                                s: cudaStream_t) -> cudaError_t;
    pub fn blz_nvfp4_gemm_w4a4_supported() -> c_int;
    pub fn blz_nvfp4_gemm_f16(x16: *const u16, shift: *const i32, w_codes: *const u8, w_scales: *const u8, w_alpha: *const f32,
                              wshift: c_int, y: *mut u16, ldy: i64, m: c_int, n: c_int, k: c_int, s: cudaStream_t) -> cudaError_t;
    pub fn blz_nvfp4_gemm_w4a4(x_codes: *const u8, x_scales: *const u8, x_row_scale: *const f32, w_codes: *const u8, w_scales: *const u8,
                               w_alpha: *const f32, y: *mut u16, ldy: i64, m: c_int, n: c_int, k: c_int, s: cudaStream_t) -> cudaError_t;
    pub fn blz_skinny_gemm(x: *const c_void, x_stride: i64, w: *const c_void, y: *mut c_void, rows: c_int, n: c_int,
                           k: c_int, dtype: c_int, s: cudaStream_t) -> cudaError_t;
    pub fn blz_skinny_gemm_bf16_tiled(x: *const u16, x_stride: i64, w: *const u16, y: *mut u16,
        y_stride: i64, rows: c_int, n: c_int, k: c_int, stream: cudaStream_t) -> cudaError_t;
    pub fn blz_skinny_gemm_ex(x: *const c_void, x_stride: i64, w: *const c_void, y: *mut c_void, y_stride: i64, rows: c_int,
                              n: c_int, k: c_int, dtype: c_int, s: cudaStream_t) -> cudaError_t;
    pub fn blz_nvfp4_f16_rows(x: *const u16, ldx: i64, rows: c_int, k: c_int, x16: *mut u16, shift: *mut i32, s: cudaStream_t) -> cudaError_t;
    pub fn blz_nvfp4_gemv_mma_f16_cfg(x16: *const u16, shift: *const i32, w: *const u8, scale: *const u8, alpha: *const f32, y: *mut u16,
                                      ldy: i64, rows: c_int, n: c_int, k: c_int, wshift: c_int, split: c_int, tiles: c_int,
                                      s: cudaStream_t) -> cudaError_t;
    pub fn blz_bf16_gemv_mma_cfg(x: *const u16, ldx: i64, w: *const u16, y: *mut u16, ldy: i64, rows: c_int, n: c_int, k: c_int,
                                 split: c_int, tiles: c_int, s: cudaStream_t) -> cudaError_t;
    pub fn blz_skinny_gemm_cfg(x: *const c_void, x_stride: i64, w: *const c_void, y: *mut c_void, y_stride: i64, rows: c_int,
                               n: c_int, k: c_int, dtype: c_int, cols_per_block: c_int, s: cudaStream_t) -> cudaError_t;
}

// host all-reduce
#[repr(C)]
pub struct blz_host_ar {
    _private: [u8; 0],
}

pub const BLZ_AR_BF16: c_int = 0;
pub const BLZ_AR_FP32: c_int = 2;

unsafe extern "C" {
    pub fn blz_host_ar_open(name: *const c_char, rank: c_int, world: c_int, max_bytes: i64, create: c_int,
                            out: *mut *mut blz_host_ar) -> cudaError_t;
    pub fn blz_host_ar_unlink(name: *const c_char);
    pub fn blz_host_ar_close(ar: *mut blz_host_ar);
    pub fn blz_host_ar_rmsnorm(ar: *mut blz_host_ar, x: *const bf16, residual: *mut bf16, w: *const bf16, eps: f32,
                               rows: c_int, dim: c_int, zero_centered: c_int, out: *mut bf16, s: cudaStream_t)
                               -> cudaError_t;
    pub fn blz_host_ar_set_dma_min(ar: *mut blz_host_ar, bytes: i64);
    pub fn blz_host_ar_all_reduce(ar: *mut blz_host_ar, data: *mut c_void, bytes: i64, dtype: c_int,
                                  s: cudaStream_t) -> cudaError_t;
}

// MoE engine
#[repr(C)]
pub struct blz_moe_engine {
    _private: [u8; 0],
}

#[repr(C)]
pub struct blz_moe_engine_config {
    pub model_dir: *const c_char,
    pub topk: c_int,
    pub gpu0: c_int,
    pub gpu1: c_int,
    pub gpu0_gib: f64,
    pub gpu1_gib: f64,
    pub ram_gib: f64,
    pub cpu_threads: c_int,
    pub cpu_cores: *const c_char,
    pub heat_path: *const c_char,
    pub swap_options: *const c_char,
    pub options: *const c_char,
    pub group_routes: Option<unsafe extern "C" fn(*const i32, usize, usize, *mut i32, *mut i32, *mut i32) -> c_int>,
    pub rank_experts: Option<unsafe extern "C" fn(*mut usize, usize, *const f64, usize, usize, c_int) -> usize>,
    pub gate_cap: f32,
    pub up_cap: f32,
}

unsafe extern "C" {
    pub fn blz_moe_engine_create(cfg: *const blz_moe_engine_config, out: *mut *mut blz_moe_engine, err: *mut c_char,
                                 err_len: usize) -> c_int;
    pub fn blz_moe_engine_destroy(e: *mut blz_moe_engine);
    pub fn blz_moe_engine_resident_only(e: *const blz_moe_engine) -> c_int;
    pub fn blz_moe_engine_wide_min_tokens(e: *const blz_moe_engine) -> c_int;
    pub fn blz_moe_engine_layers(e: *const blz_moe_engine) -> c_int;
    pub fn blz_moe_engine_cpu_routes(e: *const blz_moe_engine) -> u64;
    pub fn blz_moe_engine_extra_gpu_bytes(e: *const blz_moe_engine) -> usize;
    pub fn blz_moe_engine_reserve_extra_gpu(e: *mut blz_moe_engine, bytes: usize, stream: cudaStream_t) -> cudaError_t;
    pub fn blz_moe_engine_forward(e: *mut blz_moe_engine, layer: c_int, x: *const bf16, tokens: c_int, ids: *const i32,
                                  w: *const f32, out: *mut bf16, s: cudaStream_t) -> cudaError_t;
    pub fn blz_moe_engine_can_split_narrow(e: *const blz_moe_engine, tokens: c_int, s: cudaStream_t) -> c_int;
    pub fn blz_moe_engine_forward_begin(e: *mut blz_moe_engine, layer: c_int, x: *const bf16, tokens: c_int, ids: *const i32,
                                        w: *const f32, s: cudaStream_t) -> cudaError_t;
    pub fn blz_moe_engine_forward_end(e: *mut blz_moe_engine, layer: c_int, tokens: c_int, w: *const f32, out: *mut bf16,
                                      s: cudaStream_t) -> cudaError_t;
}

// Hyper-connections and per-layer n-gram embeddings
#[repr(C)]
pub struct blz_ple {
    _private: [u8; 0],
}

unsafe extern "C" {
    pub fn blz_grouped_rmsnorm(x: *const bf16, w: *const bf16, eps: f32, rows: c_int, groups: c_int, dim: c_int,
                               out: *mut bf16, s: cudaStream_t) -> cudaError_t;
    pub fn blz_hc_combine(streams: *mut bf16, normed: *const bf16, inject: *const bf16, y: *const bf16, ld_y: i64,
                          rows: c_int, hc: c_int, dim: c_int, s: cudaStream_t) -> cudaError_t;
    pub fn blz_hc_combine_split(streams: *mut bf16, normed: *const bf16, inject: *const bf16, y: *const bf16, ld_y: i64,
                                rows: c_int, hc: c_int, dim: c_int, partial: *mut f32, s: cudaStream_t) -> cudaError_t;
    pub fn blz_hc_combine_norm(streams: *mut bf16, normed: *const bf16, inject: *const bf16, y: *const bf16, ld_y: i64,
                               next_w: *const bf16, eps: f32, rows: c_int, hc: c_int, dim: c_int, next_normed: *mut bf16,
                               s: cudaStream_t) -> cudaError_t;
    pub fn blz_hc_combine_split_norm(streams: *mut bf16, normed: *const bf16, inject: *const bf16, y: *const bf16, ld_y: i64,
                                     next_w: *const bf16, eps: f32, rows: c_int, hc: c_int, dim: c_int, partial: *mut f32,
                                     next_normed: *mut bf16, s: cudaStream_t) -> cudaError_t;
    pub fn blz_hc_widen(x: *const bf16, rows: c_int, hc: c_int, dim: c_int, streams: *mut bf16, s: cudaStream_t)
                        -> cudaError_t;
    pub fn blz_hc_mix_supported(rows: c_int, hc: c_int, hs: c_int, lowrank: c_int) -> c_int;
    pub fn blz_hc_mix_workspace_bytes(rows: c_int, hc: c_int, hs: c_int, lowrank: c_int) -> usize;
    pub fn blz_hc_mix(x: *const bf16, w_down: *const bf16, w_up: *const bf16, t: *mut bf16, out: *mut bf16, rows: c_int,
                      hc: c_int, hs: c_int, lowrank: c_int, workspace: *mut c_void, s: cudaStream_t) -> cudaError_t;
    pub fn blz_ngram_hash(tokens: *const i64, seq_start: *const i32, slots: *const i32, seqs: c_int, max_tokens: c_int,
                          hist: *mut i64, update_hist: c_int, multipliers: *const i64, sizes: *const i64,
                          offsets: *const i64, heads_per_ngram: c_int, eos: i64, ids: *mut i64, s: cudaStream_t)
                          -> cudaError_t;
    pub fn blz_ple_gate(key_n: *const bf16, query_n: *const bf16, value: *const bf16, rows: c_int, hc: c_int, dim: c_int,
                        gated: *mut bf16, s: cudaStream_t) -> cudaError_t;
    pub fn blz_ple_gate_norm(key_n: *const bf16, query_n: *const bf16, value: *const bf16, norm_conv: *const bf16,
                             eps: f32, rows: c_int, hc: c_int, dim: c_int, gated: *mut bf16, gated_n: *mut bf16,
                             s: cudaStream_t) -> cudaError_t;
    pub fn blz_ngram_commit(hist: *mut i64, previous: i64, last: i64, single: c_int, stream: cudaStream_t) -> cudaError_t;
    pub fn blz_qsa_commit_ring(buffers: *const *mut u16, layers: c_int, ratio: c_int, dim: c_int, row: usize, slot: usize,
                               start: usize, accepted: usize, offset: usize, save: c_int, stream: cudaStream_t) -> cudaError_t;
    pub fn blz_ple_conv(gated_n: *const bf16, gated: *const bf16, seq_start: *const i32, slots: *const i32, seqs: c_int,
                        channels: c_int, kernel: c_int, dilation: c_int, weight: *const bf16, state: *mut bf16,
                        write_state: c_int, streams: *mut bf16, s: cudaStream_t) -> cudaError_t;
    pub fn blz_ple_create(path: *const c_char, max_ids: c_int, threads: c_int, cache_gib: f64, out: *mut *mut blz_ple,
                          err: *mut c_char, err_len: usize) -> c_int;
    pub fn blz_ple_destroy(p: *mut blz_ple);
    pub fn blz_ple_row_dim(p: *const blz_ple) -> c_int;
    pub fn blz_ple_request(p: *mut blz_ple, ids: *const i64, n: c_int, s: cudaStream_t) -> cudaError_t;
    pub fn blz_ple_fetch(p: *mut blz_ple, out: *mut bf16, n: c_int, s: cudaStream_t) -> cudaError_t;
    pub fn blz_ple_warm(p: *mut blz_ple, host_ids: *const i64, n: c_int);
}

// QSA indexer (qsa_index.h)
unsafe extern "C" {
    pub fn blz_qsa_index_q(proj: *const bf16, ld: i64, col: c_int, positions: *const i64, norm_w: *const bf16, eps: f32,
                           tokens: c_int, heads: c_int, dim: c_int, rotary_dim: c_int, inv_freq: *const f32, rope_scale: f32,
                           out: *mut bf16, s: cudaStream_t) -> cudaError_t;
    pub fn blz_qsa_compress(proj: *const bf16, ld: i64, kcol: c_int, positions: *const i64, rt_index: *const i64,
                            tok_row: *const i32, tok_kv_len: *const i32, tokens: c_int, dim: c_int, ratio: c_int,
                            norm_w: *const bf16, eps: f32, rotary_dim: c_int, inv_freq: *const f32, rope_scale: f32,
                            req_to_token: *const i32, rt_stride: i64, ring: *mut bf16, comp: *mut bf16, s: cudaStream_t)
                            -> cudaError_t;
    pub fn blz_qsa_scores(q: *const bf16, heads: c_int, dim: c_int, positions: *const i64, rt_index: *const i64,
                          tok_row: *const i32, row0: c_int, rows: c_int, same_seq: c_int, ratio: c_int,
                          req_to_token: *const i32, rt_stride: i64, comp: *const bf16, max_blocks: c_int,
                          scores: *mut f32, ld_scores: i64, s: cudaStream_t) -> cudaError_t;
    pub fn blz_qsa_select(scores: *const f32, ld_scores: i64, positions: *const i64, rt_index: *const i64, kv_stride: i64,
                          tok_row: *const i32, row0: c_int, rows: c_int, ratio: c_int, block_topk: c_int,
                          req_to_token: *const i32, rt_stride: i64, table: *mut i32, table_stride: i64, counts: *mut i32,
                          s: cudaStream_t) -> cudaError_t;
}

// CUDA driver API: a context of a rank's own (ranks that share a GPU, BLAZE_RANK_GPUS)
pub type CUcontext = *mut c_void;
unsafe extern "C" {
    pub fn cuInit(flags: u32) -> c_int;
    pub fn cuDeviceGet(device: *mut c_int, ordinal: c_int) -> c_int;
    #[link_name = "cuDeviceTotalMem_v2"]
    pub fn cuDeviceTotalMem(bytes: *mut usize, device: c_int) -> c_int;
    #[link_name = "cuCtxCreate_v2"]
    pub fn cuCtxCreate(ctx: *mut CUcontext, flags: u32, device: c_int) -> c_int;
    #[link_name = "cuCtxDestroy_v2"]
    pub fn cuCtxDestroy(ctx: CUcontext) -> c_int;
}

unsafe extern "C" {
    pub fn blz_sampling_workspace_bytes(rows: c_int, vocab: c_int) -> usize;
    pub fn blz_sampling_pack(local: *const bf16, local_vocab: c_int, vocab: c_int, rank: c_int, rows: c_int, full: *mut f32, s: cudaStream_t) -> cudaError_t;
    pub fn blz_sampling_pack_softcap(logits: *const bf16, vocab: c_int, rows: c_int, cap: f32,
        out: *mut f32, s: cudaStream_t) -> cudaError_t;
    pub fn blz_sampling_run(raw: *const f32, rows: c_int, vocab: c_int, true_vocab: c_int, valid_ids: *const u32, programs: *const std::ffi::c_void,
        edit_ids: *const i32, edits: *const f32, offsets: *const i32, masks: *const u32, mask_rows: *const i32,
        mask_words: c_int, execution: u32, logprobs: bool, workspace: *mut std::ffi::c_void, bytes: usize,
        results: *mut f32, s: cudaStream_t) -> cudaError_t;
}

unsafe extern "C" {
    pub fn blz_inkling_norm_rows(input: *const f32, weight: *const f32, full: *mut f32, rounded: *mut u16,
        rows: c_int, width: c_int, eps: f32, stream: cudaStream_t) -> cudaError_t;
    pub fn blz_inkling_expand_bf16(input: *const u16, output: *mut f32, values: usize, stream: cudaStream_t) -> cudaError_t;
    pub fn blz_pack_spec_features(tap0: *const f32, tap1: *const f32, tap2: *const f32, tap3: *const f32,
        output: *mut u16, rows: c_int, width: c_int, stream: cudaStream_t) -> cudaError_t;
    pub fn blz_inkling_decode_conv(key: *const u16, value: *const u16, key_dynamic: *const u16, value_dynamic: *const u16,
        weights: *const f32, keys: *mut u16, values: *mut u16, heads: c_int, taps: c_int, history: c_int,
        past_keys: *mut u16, past_values: *mut u16, scale: f32, clip: f32, eps: f32, stream: cudaStream_t) -> cudaError_t;
    pub fn blz_inkling_decode_attention_residual(raw: *const u16, previous: *const f32, weights: *const f32,
        output: *mut f32, history: *mut u16, width: c_int, taps: c_int, past: c_int, scale: f32, stream: cudaStream_t) -> cudaError_t;
    pub fn blz_inkling_prefill_attention_residual(raw: *const u16, previous: *const f32, weights: *const f32, output: *mut f32,
        width: c_int, taps: c_int, past: c_int, rows: c_int, scale: f32, stream: cudaStream_t) -> cudaError_t;
    pub fn blz_inkling_decode_mlp_residual(raw: *const u16, residual: *const f32, weights: *const f32,
        output: *mut u16, history: *mut u16, width: c_int, taps: c_int, past: c_int, scale: f32, stream: cudaStream_t) -> cudaError_t;
    pub fn blz_inkling_embed_rows(input: *const u16, image: *const u8, weight: *const f32, output: *mut f32,
        rows: c_int, width: c_int, eps: f32, stream: cudaStream_t) -> cudaError_t;
    pub fn blz_mix_normalized_rows(bank: *const f32, current: *const f32, query: *const f32,
        output: *mut f32, depth: c_int, rows: c_int, width: c_int, stream: cudaStream_t) -> cudaError_t;
    pub fn blz_mix_normalized_batch(bank: *const f32, current: *const f32, queries: *const f32,
        output: *mut f32, depth: c_int, bank_rows: c_int, rows: c_int, width: c_int, groups: c_int,
        query_stride: c_int, stream: cudaStream_t) -> cudaError_t;
    pub fn blz_inkling_controller_qkv(gates: *const f32, x: *const f32, msg: *const f32, norms: *const f32,
                                      out: *mut u16, width: c_int, tokens: c_int, projection_stride: c_int, eps: f32,
                                      stream: cudaStream_t) -> cudaError_t;
    pub fn blz_inkling_controller_inputs(x: *const f32, msg: *const f32, out: *mut u16, width: c_int,
                                        rows: c_int, eps: f32, stream: cudaStream_t) -> cudaError_t;
    pub fn blz_inkling_controller_message_mix(bank: *const f32, queries: *const f32, out: *mut f32,
                                             width: c_int, rows: c_int, stream: cudaStream_t) -> cudaError_t;
    pub fn blz_inkling_controller_norm(gates: *const f32, x: *const f32, msg: *const f32, norm: *const f32,
                                     out: *mut u16, width: c_int, eps: f32, tokens: c_int, stream: cudaStream_t) -> cudaError_t;
    pub fn blz_inkling_router_logits(w: *const u16, x: *const u16, out: *mut f32, rows: c_int,
                                     cols: c_int, tokens: c_int, stream: cudaStream_t) -> cudaError_t;
    pub fn blz_inkling_controller_up(hidden: *const u16, w0: *const u16, w1: *const u16, w2: *const u16,
                                     out: *mut f32, rows: c_int, groups: c_int, tokens: c_int, stream: cudaStream_t) -> cudaError_t;
}

unsafe extern "C" {
    pub fn blz_inkling_attention(q: *const u16, keys: *const u8, values: *const u8, key_scales: *const u8,
                                 value_scales: *const u8, relative: *const u16, sinks: *const u16,
                                 gate: *const u16, out: *mut u16, scratch: *mut f32, heads: c_int,
                                 kv_heads: c_int, capacity: c_int, window: c_int, position: c_int, extent: c_int,
                                 tiles: c_int, global_scale: f32, slots: *const i32, stream: cudaStream_t) -> cudaError_t;
    pub fn blz_relative_decode_window(q: *const u16, keys: *const u8, values: *const u8, ks: *const u8,
        vs: *const u8, bias: *const u16, sinks: *const u16, gate: *const u16, out: *mut u16,
        scratch: *mut f32, heads: c_int, kv_heads: c_int, capacity: c_int, window: c_int,
        position: *const i32, extent: c_int, tiles: c_int, scale: f32, slots: *const i32, stream: cudaStream_t) -> cudaError_t;
    pub fn blz_relative_verify_window(q: *const u16, keys: *const u8, values: *const u8, ks: *const u8,
        vs: *const u8, bias: *const u16, sinks: *const u16, gate: *const u16, out: *mut u16,
        scratch: *mut f32, heads: c_int, kv_heads: c_int, capacity: c_int, window: c_int,
        position: *const i32, extent: c_int, rows: c_int, tiles: c_int, scale: f32, slots: *const i32,
        stream: cudaStream_t) -> cudaError_t;
    pub fn blz_inkling_prefill_attention(q: *const u16, keys: *const u8, values: *const u8, ks: *const u8,
                                         vs: *const u8, relative: *const u16, sinks: *const u16, gate: *const u16,
                                         out: *mut u16, scratch: *mut f32, heads: c_int, kv_heads: c_int,
                                         capacity: c_int, window: c_int, start: c_int, extent: c_int, rows: c_int,
                                         scale: f32, tensor: c_int, slots: *const i32, stream: cudaStream_t) -> cudaError_t;
    pub fn blz_inkling_prefill_conv(key: *const u16, value: *const u16, key_dynamic: *const u16,
                                    value_dynamic: *const u16, weights: *const f32, keys: *mut u16,
                                    values: *mut u16, heads: c_int, taps: c_int, history: c_int,
                                    rows: c_int, scale: f32, clip: f32, eps: f32, stream: cudaStream_t) -> cudaError_t;
    pub fn blz_inkling_split_projection(projected: *const u16, weights: *const f32, query: *mut u16,
        gate: *mut u16, relative: *mut u16, sink: *mut u16, rows: c_int, heads: c_int,
        rel_width: c_int, start: c_int, clip: f32, rel_clip: f32, log_floor: f32, log_alpha: f32,
        position: *const i32, stream: cudaStream_t) -> cudaError_t;
    pub fn blz_inkling_residual_conv(raw: *const u16, previous: *const u16, weights: *const f32, out: *mut f32,
        width: c_int, taps: c_int, history: c_int, rows: c_int, scale: f32, stream: cudaStream_t) -> cudaError_t;
    pub fn blz_inkling_mlp_residual_conv(routed: *const u16, residual: *const f32, history: *const u16,
        weights: *const f32, output: *mut u16, tail: *mut u16, width: c_int, taps: c_int,
        history_rows: c_int, rows: c_int, tail_rows: c_int, scale: f32, stream: cudaStream_t) -> cudaError_t;
    pub fn blz_dspark_attention(q: *const u16, stride: c_int, rows: c_int, keys: *const u8, values: *const u8,
                                ks: *const u8, vs: *const u8, sinks: *const u16, gate: *const u16,
                                out: *mut u16, scratch: *mut f32, heads: c_int, kv_heads: c_int, capacity: c_int,
                                position: c_int, tiles: c_int, scale: f32, stream: cudaStream_t) -> cudaError_t;
    pub fn blz_dspark_norm_rope(x: *mut u16, stride: c_int, rows: c_int, heads: c_int, norm: *const u16,
                                freq: *const f32, start: c_int, slots: *mut c_int, capacity: c_int,
                                stream: cudaStream_t) -> cudaError_t;
}

unsafe extern "C" {
    pub fn blz_inkling_vision_pos(x: *mut u16, table: *const u16, h: c_int, w: c_int, merge: c_int, side: c_int,
                                  hidden: c_int, stream: cudaStream_t) -> cudaError_t;
    pub fn blz_inkling_vision_qkv(x: *const u16, bias: *const u16, q: *mut u16, k: *mut u16, v: *mut u16,
                                  w: c_int, merge: c_int, heads: c_int, rows: c_int, dim: c_int, stream: cudaStream_t) -> cudaError_t;
    pub fn blz_inkling_vision_residual(state: *mut u16, x: *const u16, bias: *const u16, scale: *const u16,
                                       rows: c_int, hidden: c_int, stream: cudaStream_t) -> cudaError_t;
}

#[repr(C)]
pub struct blz_dsa_workspace {
    _private: [u8; 0],
}

unsafe extern "C" {
    pub fn blz_dsa_workspace_create(out: *mut *mut blz_dsa_workspace) -> cudaError_t;
    pub fn blz_dsa_workspace_destroy(ws: *mut blz_dsa_workspace);
    pub fn blz_dsa_prepare() -> cudaError_t;
    pub fn blz_dsa_store(x:*mut bf16, keys:*mut u8, scales:*mut f32, slots:*const i64,rows:i32,s:cudaStream_t)->cudaError_t;
    pub fn blz_dsa_fill_causal(table:*const i32, stride:i32, owners:*const i32, pos:*const i64,
        budget:i32, window:i32, out:*mut i32, ld:i32, counts:*mut i32, rows:i32, s:cudaStream_t)->cudaError_t;
    pub fn blz_dsa_fill_tree(table:*const i32, stride:i32, owners:*const i32, seq_start:*const i32,
        kv_lens:*const i32, seqs:i32, tree_mask:*const u64, budget:i32, window:i32, out:*mut i32, ld:i32,
        counts:*mut i32, rows:i32, s:cudaStream_t)->cudaError_t;
    pub fn blz_dsa_append_tail(out:*mut i32, ld:i32, counts:*mut i32, tail:*const i32, tail_len:i32,
        tail_stride:i32, rows:i32, s:cudaStream_t)->cudaError_t;
    pub fn blz_dsa_select(q:*mut bf16, weights:*const bf16, heads:i32,keys:*const u8,scales:*const f32,
        table:*const i32,stride:i32,owners:*const i32,pos:*const i64,budget:i32,scratch:*mut u32,
        out:*mut i32,ld:i32,counts:*mut i32,rows:i32,s:cudaStream_t)->cudaError_t;
    pub fn blz_dsa_select_window(q:*mut bf16, weights:*const bf16, heads:i32,keys:*const u8,scales:*const f32,
        table:*const i32,stride:i32,owners:*const i32,pos:*const i64,budget:i32,window:i32,scratch_stride:i32,
        scratch:*mut u32,out:*mut i32,ld:i32,counts:*mut i32,rows:i32,s:cudaStream_t)->cudaError_t;
    pub fn blz_dsa_select_window_ws(q:*mut bf16, weights:*const bf16, heads:i32,keys:*const u8,scales:*const f32,
        table:*const i32,stride:i32,owners:*const i32,pos:*const i64,budget:i32,window:i32,scratch_stride:i32,
        scratch:*mut u32,out:*mut i32,ld:i32,counts:*mut i32,rows:i32,ws:*mut blz_dsa_workspace,s:cudaStream_t)->cudaError_t;
    pub fn blz_dsa_select_tree_ws(q:*mut bf16, weights:*const bf16, heads:i32,keys:*const u8,scales:*const f32,
        table:*const i32,stride:i32,owners:*const i32,seq_start:*const i32,kv_lens:*const i32,seqs:i32,
        tree_mask:*const u64,row_offset:i32,budget:i32,window:i32,scratch_stride:i32,scratch:*mut u32,
        out:*mut i32,ld:i32,counts:*mut i32,rows:i32,ws:*mut blz_dsa_workspace,s:cudaStream_t)->cudaError_t;
    pub fn blz_stream_read(x:*const bf16, coeff:*const f32, t:i32,c:i32,h:i32,out:*mut bf16,s:cudaStream_t)->cudaError_t;
    pub fn blz_stream_write(x:*mut bf16, update:*const bf16, coeff:*const f32,t:i32,c:i32,h:i32,s:cudaStream_t)->cudaError_t;
    pub fn blz_stream_read_rmsnorm(streams:*const bf16, r_coeff:*const f32, norm_w:*const bf16, eps:f32,
        t:i32, c:i32, h:i32, round_mx:i32, out:*mut bf16, s:cudaStream_t)->cudaError_t;
    pub fn blz_stream_write_read_rmsnorm(streams:*mut bf16, update:*const bf16, w_coeff:*const f32,
        r_coeff:*const f32, norm_w:*const bf16, eps:f32, t:i32, c:i32, h:i32, round_mx:i32, out:*mut bf16,
        s:cudaStream_t)->cudaError_t;
    pub fn blz_stream_write_read_rmsnorm_mxfp8(streams:*mut bf16, update:*const bf16, w_coeff:*const f32,
        r_coeff:*const f32, norm_w:*const bf16, eps:f32, t:i32, c:i32, h:i32, codes:*mut u8, scales:*mut u8,
        s:cudaStream_t)->cudaError_t;
    pub fn blz_stream_read2_rmsnorm(streams:*const bf16, r1_coeff:*const f32, norm1_w:*const bf16,
        r2_coeff:*const f32, norm2_w:*const bf16, eps:f32, t:i32, c:i32, h:i32, out1:*mut bf16, out2:*mut bf16,
        s:cudaStream_t)->cudaError_t;
    pub fn blz_stream_write_read2_rmsnorm(streams:*mut bf16, update:*const bf16, w_coeff:*const f32,
        r1_coeff:*const f32, norm1_w:*const bf16, r2_coeff:*const f32, norm2_w:*const bf16, eps:f32,
        t:i32, c:i32, h:i32, out1:*mut bf16, out2:*mut bf16, s:cudaStream_t)->cudaError_t;
    pub fn blz_delta_gates(x:*const bf16, ld:i32,a:*const bf16,bias:*const bf16,t:i32,h:i32,u:i32,g:*mut f32,beta:*mut f32,s:cudaStream_t)->cudaError_t;
    pub fn blz_gdn_multi_update(qkv:*const bf16,g:*const f32,beta:*const f32,starts:*const i32,slots:*const i32,
        seqs:i32,kh:i32,vh:i32,dk:i32,dv:i32,updates:i32,state:*mut f32,out:*mut bf16,commit:i32,s:cudaStream_t)->cudaError_t;
    pub fn blz_gdn_multi_update_ws(qkv:*const bf16,g:*const f32,beta:*const f32,starts:*const i32,slots:*const i32,
        seqs:i32,tokens:i32,kh:i32,vh:i32,dk:i32,dv:i32,updates:i32,state:*mut f32,out:*mut bf16,commit:i32,
        workspace:*mut c_void,workspace_bytes:usize,s:cudaStream_t)->cudaError_t;
    pub fn blz_clamped_relu2(x:*mut bf16,t:i32,h:i32,cap:f32,s:cudaStream_t)->cudaError_t;
    pub fn blz_clamped_relu2_mx(x:*mut bf16,t:i32,h:i32,cap:f32,s:cudaStream_t)->cudaError_t;
    pub fn blz_clamped_relu2_to_mxfp8(x:*const bf16,t:i32,h:i32,cap:f32,codes:*mut u8,scales:*mut u8,s:cudaStream_t)->cudaError_t;
    pub fn blz_rmsnorm_to_mxfp8(x:*const bf16,residual:*mut bf16,w:*const bf16,eps:f32,rows:i32,dim:i32,zero_centered:i32,
        codes:*mut u8,scales:*mut u8,s:cudaStream_t)->cudaError_t;
    pub fn blz_silu_mul_to_mxfp8(gate:*const bf16,ld_gate:i64,up:*const bf16,ld_up:i64,rows:i32,n:i32,
        codes:*mut u8,scales:*mut u8,s:cudaStream_t)->cudaError_t;
    pub fn blz_gate_silu(x:*mut bf16,gate:*const bf16,ld:i32,t:i32,h:i32,s:cudaStream_t)->cudaError_t;
    pub fn blz_round_mxfp8(x:*mut bf16,n:i32,s:cudaStream_t)->cudaError_t;
}
