#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime_api.h>
#include <stdint.h>

typedef struct blz_dsa_workspace blz_dsa_workspace;

// Allocate / free an independent per-caller multi-block top-k workspace on the current CUDA device.
extern "C" cudaError_t blz_dsa_workspace_create(blz_dsa_workspace** out);
extern "C" void blz_dsa_workspace_destroy(blz_dsa_workspace* ws);
// Pre-allocate the fallback per-device multi-block top-k workspace before CUDA graph capture.
extern "C" cudaError_t blz_dsa_prepare(void);
// Keys and queries are normalized BF16 vectors of dimension 128. Store writes a
// 128-byte E4M3 row and one FP32 scale per physical slot. Negative slots skip.
extern "C" cudaError_t blz_dsa_store(__nv_bfloat16* x, void* keys, float* scales, const int64_t* slots, int rows, cudaStream_t s);
// Short-history fast path (all visible positions <= budget): fills physical KV slots in causal order
// without computing indexer query projections, FP8 scores, or top-k radix selection.
extern "C" cudaError_t blz_dsa_fill_causal(const int* table, int stride, const int* owners, const int64_t* pos,
    int budget, int window, int* out, int ld, int* counts, int rows, cudaStream_t s);
// Short-history tree-verify fast path: fills committed prefix physical slots plus each row's ancestor tree slots
// according to `tree_mask` (bit j set iff tree row j of its span is an ancestor of this row), never exposing siblings.
extern "C" cudaError_t blz_dsa_fill_tree(const int* table, int stride, const int* owners, const int* seq_start,
    const int* kv_lens, int seqs, const uint64_t* tree_mask, int budget, int window, int* out, int ld, int* counts,
    int rows, cudaStream_t s);
// Append `tail_len` extra physical KV slots per row (e.g. draft-tree ancestor slots) onto an existing DSA selection
// table `out[r][counts[r] .. counts[r] + tail_len)` and advance `counts[r]`.
extern "C" cudaError_t blz_dsa_append_tail(int* out, int ld, int* counts, const int32_t* tail, int tail_len,
    int tail_stride, int rows, cudaStream_t s);
// pos is the last visible logical position, inclusive. q is rounded in place.
// scratch holds rows * stride unsigned words. Only counts[r] entries of out[r] are valid.
extern "C" cudaError_t blz_dsa_select(__nv_bfloat16* q, const __nv_bfloat16* weights, int heads,
    const void* keys, const float* scales, const int* table, int stride, const int* owners,
    const int64_t* pos, int budget, unsigned* scratch, int* out, int ld, int* counts, int rows, cudaStream_t s);
// Same as blz_dsa_select, restricted to the last `window` logical positions (when window > 0)
// with per-row scratch stride `scratch_stride` (>= window when window > 0, else >= stride).
extern "C" cudaError_t blz_dsa_select_window(__nv_bfloat16* q, const __nv_bfloat16* weights, int heads,
    const void* keys, const float* scales, const int* table, int stride, const int* owners,
    const int64_t* pos, int budget, int window, int scratch_stride, unsigned* scratch, int* out, int ld,
    int* counts, int rows, cudaStream_t s);
// Same as blz_dsa_select_window using an explicit caller-owned workspace (safe across concurrent streams/graphs).
extern "C" cudaError_t blz_dsa_select_window_ws(__nv_bfloat16* q, const __nv_bfloat16* weights, int heads,
    const void* keys, const float* scales, const int* table, int stride, const int* owners,
    const int64_t* pos, int budget, int window, int scratch_stride, unsigned* scratch, int* out, int ld,
    int* counts, int rows, blz_dsa_workspace* ws, cudaStream_t s);
// Tree-verify variant of blz_dsa_select_window_ws: masks out non-ancestor tree siblings (score = 0u < -inf)
// using `seq_start`, `kv_lens`, `seqs`, `tree_mask` (indexed by `row_offset + row`).
extern "C" cudaError_t blz_dsa_select_tree_ws(__nv_bfloat16* q, const __nv_bfloat16* weights, int heads,
    const void* keys, const float* scales, const int* table, int stride, const int* owners,
    const int* seq_start, const int* kv_lens, int seqs, const uint64_t* tree_mask, int row_offset,
    int budget, int window, int scratch_stride, unsigned* scratch, int* out, int ld, int* counts, int rows,
    blz_dsa_workspace* ws, cudaStream_t s);
