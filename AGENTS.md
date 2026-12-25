# Extending Blaze

Build each model from the runtime's existing operations. Checkpoint code maps metadata and tensors to a model's layer order, shapes, and math. The runtime owns serving, request scheduling, device placement, memory, and execution.

## Declarative composition

Blaze supports architectures with an explicit implementation. The checkpoint's architecture identifier selects a registered implementation. That implementation defines how the model runs and binds the checkpoint tensors to its operations. Checkpoints with the same architecture can share the implementation when their layouts and math match. Report an unsupported architecture at load time when the identifier has no implementation.

Describe the forward pass as a composition of operations such as attention, GDN, MoE, and looped visits. The runtime applies compatible optimizations and features automatically through the operations and sequence state the model uses. Keep feature options and compatibility rules with the subsystem that owns the feature so improvements there reach every compatible caller.

Build the execution plan from the operation graph, tensor layouts, state dependencies, launch options, and available devices. The runtime plans TP and PP against the operations' partitioning rules and the device topology. Resolve kernel implementations and prepare scratch buffers and graphs before the hot loop where their shapes and lifetimes allow it.

When a model needs special math or a tuned implementation, bind the replacement at that operation. Describe its numerical rules, state, and partitioning constraints through the same interfaces so the surrounding execution plan can reuse shared scheduling, placement, and memory management.

## Launch options and defaults

At load time, an explicit launch flag takes priority over the launch configuration. The launch configuration takes priority over the architecture default, which takes priority over the runtime default. An architecture can supply defaults for shared options such as KV layout and prefill attention. The subsystem that owns each option validates the resulting value against the operations, tensor layouts, and devices in the plan. If an explicitly requested layout is unavailable, report the operation that lacks support when loading the model.

A shared operation owns its options and compatible optimizations. A model that binds the standard attention operation gets its FlashAttention path through the same prefill attention option as other callers. If a model needs a tuned FlashAttention kernel, bind that kernel within the attention operation. If its attention math differs, bind a full replacement through the attention interface. Use the same launch options and execution plan for either specialization.

## Add a model

1. Register the architecture identifier and its implementation. Map checkpoint tensor names, formats, layouts, and stage dependencies in the model loader.
2. Write the forward pass as an ordered composition of existing operations. Bind the weights and model-specific inputs through each operation's interface. Reuse its math, kernels, and state management.
3. For a missing operation, describe its inputs, outputs, numerical rules, and state across tokens. Extend the closest shared operation when the new behavior has a concrete second caller. Keep formulas specific to the architecture with that architecture.
4. Reuse each operation's partitioning rules. For a new operation, describe its safe partition axes, required reductions, and state that must stay together.
5. Declare any architecture defaults through the runtime's launch options. Connect to the existing serving and generation interfaces, preserving the checkpoint's tokenizer, template, and output protocol.

## Examples

- A routed model can compute its own top-k IDs and coefficients. Pass those to HybridMoE through `expert_runtime`. HybridMoE already owns expert placement, CPU offload, and execution.
- A decoder with attention followed by routed experts binds standard Attention and HybridMoE in that order. Its loader supplies the attention geometry, weights, window, and bias. With `prefill-attention=auto`, the standard attention block uses FlashAttention when compatible. If the architecture defaults to `kv-layout=ring` and the launch config requests `paged`, the plan uses `paged` when supported. An explicit `--kv-layout ring` takes priority over that config.
- A recurrent model uses `layer_walk` to describe repeated visits and their dependencies. Visits can share weights and retain separate KV and convolution history.
- Keep committed KV, recurrent history, and draft state with the sequence that owns them. Radix prefix reuse comes from the sequence cache when the committed state can open an independent continuation. Include image content and token positions in multimodal cache keys.
- A model can connect DFlash2 by supplying the target embeddings, activation taps, and readout to `dflash::Target`. MTP and n-gram also supply drafts to a target-side verification and commit step. Keep draft acceptance and state rollback in the generation path.
- Use the shared CUDA graph primitives for repeated steps and the shared GPU transfer primitives for dependencies that cross devices.

## Review a change

- List the existing blocks the model calls. For each new server path, queue, sampler, cache, transfer, or kernel, identify the behavior the existing implementation lacks.
- Check that a model using a shared operation gets its compatible features through the existing options. When an operation is specialized, verify that it still composes with the shared execution plan.
- Keep reusable changes small. Move a shared operation together with its callers and preserve their math, data layout, and resource lifetimes.
- Compare tokens or logits, including seeded sampling when relevant. For stateful changes, check reuse, cancellation, and speculative rollback. Measure prefill and decode on a current model that calls the changed block as well as on the new model.
- Profile and bound expected impact before implementing optimizations. Skip invasive changes, format splits, or special-case workarounds when the measured ceiling is marginal (~1% or less); keep only clean, general improvements verified by controlled A/B measurements without quality regressions.
