// C ABI of the routed-expert engine (blaze::HybridMoe): experts placed over GPU0 / GPU1 VRAM, pinned RAM (served by
// the CPU) and the SSD, moved between tiers by routing heat. One engine per process and model.
#pragma once

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct blz_moe_engine blz_moe_engine;

typedef int (*blz_group_expert_routes)(const int32_t* ids, size_t routes, size_t experts, int32_t* offsets,
                                      int32_t* cursors, int32_t* grouped);
typedef size_t (*blz_rank_experts)(size_t* ids, size_t count, const double* scores, size_t experts,
                                  size_t limit, int hottest);

typedef struct {
  const char* model_dir;      // checkpoint directory (NVFP4 experts read as stored)
  int topk;                   // routed experts per token
  int gpu0;                   // device of the model
  int gpu1;                   // helper device for expert slots, -1: none
  double gpu0_gib;            // VRAM for expert slots on gpu0
  double gpu1_gib;            // VRAM for expert slots on gpu1
  double ram_gib;             // pinned RAM for experts; < 0: every expert not in VRAM (no SSD tier)
  int cpu_threads;            // CPU expert workers
  const char* cpu_cores;      // worker affinity ("3-4,6,9-17"; NULL or "": none)
  const char* heat_path;      // routing profile file (initial placement, saved periodically); NULL: none
  const char* swap_options;   // "key=value,..." of the swap engine (blaze/hybrid.h); NULL: defaults
  const char* options;        // "key=value,..." runtime options (blaze/hybrid.h); NULL: defaults
  blz_group_expert_routes group_routes;
  blz_rank_experts rank_experts;
  float gate_cap, up_cap;
} blz_moe_engine_config;

/// \brief Build the engine (loads every expert into its tier). On failure returns nonzero and writes a message.
int blz_moe_engine_create(const blz_moe_engine_config* cfg, blz_moe_engine** out, char* err, size_t err_len);
void blz_moe_engine_destroy(blz_moe_engine* e);
int blz_moe_engine_resident_only(const blz_moe_engine* e);
int blz_moe_engine_wide_min_tokens(const blz_moe_engine* e);
int blz_moe_engine_layers(const blz_moe_engine* e);
int blz_moe_engine_hidden(const blz_moe_engine* e);
uint64_t blz_moe_engine_cpu_routes(const blz_moe_engine* e);
size_t blz_moe_engine_extra_gpu_bytes(const blz_moe_engine* e);
cudaError_t blz_moe_engine_reserve_extra_gpu(blz_moe_engine* e, size_t bytes, cudaStream_t stream);

/// \brief out[t] = sum_k w[t][k] * expert_{ids[t][k]}(x[t]) for one MoE layer of `tokens` tokens.
/// x, out: [tokens, hidden] bf16; ids: [tokens, topk] int32; w: [tokens, topk] float; device pointers on gpu0.
/// Long inputs outside CUDA-graph capture take the wide (tensor-core, every tier) route and return when done;
/// otherwise chunks of BLZ_MOE_MAX_TOKENS run asynchronously on `stream` (graph capturable).
/// The resident_fast option allows an asynchronous wide pass when every expert is on one GPU and swap is disabled.
cudaError_t blz_moe_engine_forward(blz_moe_engine* e, int layer, const uint16_t* x, int tokens, const int32_t* ids,
                                   const float* w, uint16_t* out, cudaStream_t stream);
/// \brief Split narrow MoE forward (tokens <= BLZ_MOE_MAX_TOKENS): begin kicks off GPU0/CPU/GPU1 route computation
/// and returns immediately so independent GPU0 ops (e.g. shared_expert) can run on the same stream before end() waits
/// and combines.
int blz_moe_engine_can_split_narrow(const blz_moe_engine* e, int tokens, cudaStream_t stream);
cudaError_t blz_moe_engine_forward_begin(blz_moe_engine* e, int layer, const uint16_t* x, int tokens, const int32_t* ids,
                                         const float* w, cudaStream_t stream);
cudaError_t blz_moe_engine_forward_end(blz_moe_engine* e, int layer, int tokens, const float* w, uint16_t* out,
                                       cudaStream_t stream);

#ifdef __cplusplus
}
#endif
