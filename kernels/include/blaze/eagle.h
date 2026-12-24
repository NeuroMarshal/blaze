// Kernels of the drafters: EAGLE-4 (one Llama-style layer over the target's hidden states and the next token, a
// low-rank candidate head, a full LM head read only at the candidates' rows) and DFlash2 (a block of mask tokens
// drafted in one pass: grouped convolutions over the block's positions, a candidate selector walking pairwise scores).
// Raw device pointers (the LM head may be mapped host memory), caller's stream.
#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// \brief RMSNorm of `rows` rows of `dim` bf16 values with row strides: out[r * ldo + i] = x[r * ldx + i] / rms * w[i]
/// (FP32, one rounding).
cudaError_t blz_rmsnorm_ld(const uint16_t* x, int64_t ldx, const uint16_t* w, float eps, int rows, int dim,
                           uint16_t* out, int64_t ldo, cudaStream_t stream);

/// \brief The best candidate of every row: pairs[r] = (max logit, id + col0) over logits[r][0..c) with ids[r][j] >= 0 (ties:
/// the lower id; no candidate: (-3e38, 0)), the (value, index) pairs of blz_argmax_merge.
cudaError_t blz_cand_argmax(const float* logits, const int32_t* ids, int rows, int c, int col0, float* pairs, cudaStream_t stream);

/// \brief a[i] = b[i] = (int64) src[i] for i < n (a greedy pick as the next draft input and as the call's record).
cudaError_t blz_widen_i32(const int32_t* src, int64_t* a, int64_t* b, int n, cudaStream_t stream);

/// \brief blz_rmsnorm_ld with a zero-centered weight, out = x / rms * (1 + w).
cudaError_t blz_rmsnorm_ld_zc(const uint16_t* x, int64_t ldx, const uint16_t* w, float eps, int rows, int dim,
                              uint16_t* out, int64_t ldo, cudaStream_t stream);

/// \brief Rotary embedding in place, halves rotated (neox / Llama): for every token t and head h of
/// x[t * ld + h * head_dim ...], pairs (i, i + head_dim / 2) rotate by positions[t] * inv_freq[i].
cudaError_t blz_rope_neox(uint16_t* x, int64_t ld, int tokens, int heads, int head_dim, const int64_t* positions,
                          const float* inv_freq, cudaStream_t stream);

/// \brief Exact logits of the candidates: out[r, j] = hidden[r] . table[ids[r, j]] in FP32, for `c` candidates per row
/// (ids < 0: -inf). `table` [vocab, dim] bf16 may be mapped host memory (only the candidates' rows are read).
cudaError_t blz_candidate_logits(const uint16_t* hidden, int64_t ld_hidden, int rows, int dim, const uint16_t* table,
                                 const int32_t* ids, int c, float* out, cudaStream_t stream);

/// \brief Fused streaming candidate logits + 2-stage argmax across all SMs: computes hidden[r] . table[ids[r, j]]
/// (with streaming loads to avoid L2 thrashing) and reduces per-row (max logit, id + col0) into `pairs` (ties: lower
/// id; no valid candidate: (-3e38, 0)). When `tok_out` is non-null (single-rank), also writes the chosen int64 token id
/// to `tok_out[r]` and (if non-null) `record_out[r]`. `scratch` holds at least `rows * 280` floats.
cudaError_t blz_candidate_argmax(const uint16_t* hidden, int64_t ld_hidden, int rows, int dim, const uint16_t* table,
                                 const int32_t* ids, int c, int col0, float* scratch, float* pairs,
                                 int64_t* tok_out, int64_t* record_out, cudaStream_t stream);

/// \brief Pack a BF16 LM-head weight table [vocab, dim] (dim % 32 == 0) into a warp-coalesced 1-bit sign sketch
/// `bits_out` [ceil(vocab/32) * (dim/32) * 32] u32 and L2-optimal per-row scales `scales_out` [vocab] f32.
cudaError_t blz_binary_lm_head_pack(const uint16_t* table, int vocab, int dim, uint32_t* bits_out, float* scales_out,
                                    cudaStream_t stream);

/// \brief Number of int32 candidate slots required per row in `cand_buf` for `blz_binary_lm_head_argmax`.
int blz_binary_lm_head_cand_stride(int vocab);

/// \brief 2-stage full-vocabulary draft argmax: Stage 1 streams the 1-bit sign sketch (~61 MiB for 248K x 2048) across
/// all SMs via a 4-bit FP32 LUT in SMEM to select up to 2240 candidates per row; Stage 2 evaluates the exact BF16
/// `table` on those candidates and outputs exact `pairs` (and directly `tok_out`/`record_out` when non-null).
/// `cand_buf` holds `rows * blz_binary_lm_head_cand_stride(vocab)` int32s; `scratch` holds `rows * 280` floats.
cudaError_t blz_binary_lm_head_argmax(const uint16_t* hidden, int64_t ld_hidden, int rows, int vocab, int dim,
                                      const uint32_t* bits, const float* scales, const uint16_t* table, int col0,
                                      int32_t* cand_buf, float* scratch, float* pairs, int64_t* tok_out,
                                      int64_t* record_out, cudaStream_t stream);

/// \brief Top-k of every row's softmax over `c` candidates (arbitrary c >= 1, 1 <= k <= 16): probs [rows][k] f32
/// (descending, ties: lower global id), tokens [rows][k] int64 (ids[r,j] + col0). ids < 0 are padding.
cudaError_t blz_candidate_topk_large(const float* logits, const int32_t* ids, int col0, int rows, int c, int k,
                                     float* probs, int64_t* tokens, cudaStream_t stream);

/// \brief 2-stage full-vocabulary draft top-k (tree drafting with --mtp-head binary): Stage 1 screens via 1-bit sign
/// sketch into `cand_buf`, Stage 2 computes exact BF16 candidate logits into `logits_buf` [rows * cand_stride], then
/// extracts top-k softmax probabilities and global token ids (1 <= k <= 16).
cudaError_t blz_binary_lm_head_topk(const uint16_t* hidden, int64_t ld_hidden, int rows, int vocab, int dim,
                                    const uint32_t* bits, const float* scales, const uint16_t* table, int col0,
                                    int32_t* cand_buf, float* logits_buf, int k, float* probs_out, int64_t* tokens_out,
                                    cudaStream_t stream);

/// \brief Top-k of every row's softmax over dense BF16 logits [rows, cols] (row stride `ld`, 1 <= k <= 16):
/// probs [rows][k] f32 and global tokens [rows][k] int64 (col0 + idx).
cudaError_t blz_bf16_softmax_topk(const uint16_t* logits, int64_t ld, int rows, int cols, int col0, int k,
                                  float* probs_out, int64_t* tokens_out, cudaStream_t stream);

/// \brief Greedy pick per row: the candidate with the largest logit (ties: lower id) as token[r] (int64), and, with
/// `record` non-null, also record[r] = token (a chain step's draft output).
cudaError_t blz_candidate_pick(const float* logits, const int32_t* ids, int rows, int c, int64_t* token,
                               int64_t* record, cudaStream_t stream);

/// \brief RMSNorm of every head in place: x[t * ld + h * head_dim + i] for heads h < heads, the same weight w[head_dim]
/// for every head (q_norm / k_norm).
cudaError_t blz_head_rmsnorm(uint16_t* x, int64_t ld, int tokens, int heads, int head_dim, const uint16_t* w, float eps,
                             cudaStream_t stream);

/// \brief DFlash2 grouped convolution over the positions of each query block (rows of a request's block are
/// consecutive; position = row % block_size): out[r, c] = sum over taps t <= position of
/// (base[t, c] + delta[r, t, c / group]) * x[r - t, c], FP32 sums. delta [rows, taps, groups] bf16 with the given row
/// and tap strides (elements); base [taps, channels] bf16.
cudaError_t blz_dflash_grouped_conv(const uint16_t* x, int64_t ldx, const uint16_t* delta, int64_t delta_row,
                                    int64_t delta_tap, const uint16_t* base, uint16_t* out, int64_t ldo, int rows,
                                    int channels, int block_size, int group_size, int taps, cudaStream_t stream);

/// \brief DFlash2 candidate walk (greedy): for every item, step s picks the candidate c maximizing
/// unary[s, c] + sum_r pred[prev, r] * hproj[s, r] * succ[cand[s, c], r], where prev is the anchor token at step 0 and
/// the token picked at step s - 1 after it; ties: the lower candidate index.
/// \param cand    [items, steps, k] int32 token ids (k <= 32)
/// \param unary   [items, steps, k] f32 (the candidates' logits)
/// \param hproj   [items * steps, rank] bf16 (the hidden states through the selector's projection)
/// \param anchor  [items] int64: the token before each block's first drafted position
/// \param pred, succ  [vocab, rank] bf16 codebooks
/// \param out     [items, steps] int64 drafted tokens
cudaError_t blz_dflash_walk(const int32_t* cand, const float* unary, const uint16_t* hproj, const int64_t* anchor,
                            const uint16_t* pred, const uint16_t* succ, int items, int steps, int k, int rank,
                            int64_t* out, cudaStream_t stream);

/// \brief Merge the ranks' top-k lists of every row (pairs [world][rows][k + 1][2] floats as blz_topk_pack writes them,
/// all-reduced) into the row's best k: ids [rows][k] int32 and values [rows][k] f32 (ties: lower id); unused entries
/// when fewer than k candidates are valid are (-1, -inf). world * k <= 64.
cudaError_t blz_cand_merge(const float* pairs, int world, int rows, int k, int32_t* ids, float* vals,
                           cudaStream_t stream);

#ifdef __cplusplus
}
#endif
