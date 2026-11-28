# Extending Blaze

Build each model from the runtime's existing operations. Checkpoint code maps metadata and tensors to a model's layer order, shapes, and math. The runtime owns serving, request scheduling, device placement, memory, and execution.

## Declarative composition

Describe the forward pass as a composition of operations such as attention, GDN, MoE, and looped visits. The runtime applies compatible optimizations and features automatically through the operations and sequence state the model uses. Keep feature options and compatibility rules with the subsystem that owns the feature so improvements there reach every compatible caller.

Build the execution plan from the operation graph, tensor layouts, state dependencies, launch options, and available devices. The runtime plans TP and PP against the operations' partitioning rules and the device topology. Resolve kernel implementations and prepare scratch buffers and graphs before the hot loop where their shapes and lifetimes allow it.

When a model needs special math or a tuned implementation, bind the replacement at that operation. Describe its numerical rules, state, and partitioning constraints through the same interfaces so the surrounding execution plan can reuse shared scheduling, placement, and memory management.

## Add a model

1. Identify the architecture from the checkpoint configuration. Map tensor names, formats, layout, and stage dependencies in the model loader.
2. Walk the model's forward pass against the existing operations. Reuse the implementation that owns each operation and pass model-specific inputs through its interface.
3. For a missing operation, describe the inputs, outputs, numerical rules, and state it carries across tokens. Extend the closest shared operation when the new behavior has a concrete second caller. Keep formulas specific to the architecture with that architecture.
4. Reuse each operation's partitioning rules. For a new operation, describe its safe partition axes, required reductions, and state that must stay together.
5. Connect the model to the existing serving entry point and generation interfaces. Preserve the checkpoint's tokenizer, template, and output protocol.

## Examples

- A routed model can compute its own top-k IDs and coefficients. Pass those to HybridMoE through `expert_runtime`. HybridMoE already owns expert placement, CPU offload, and execution.
- An attention layer describes heads, masks or windows, KV format, and any bias its math requires. The shared attention operation provides FlashAttention when the geometry, device, and launch options allow it.
- A recurrent model uses `layer_walk` to describe repeated visits and their dependencies. Visits can share weights and retain separate KV and convolution history.
- Keep committed KV, recurrent history, and draft state with the sequence that owns them. Radix prefix reuse comes from the sequence cache when the committed state can open an independent continuation. Include image content and token positions in multimodal cache keys.
- A model can connect DFlash2 by supplying the target embeddings, activation taps, and readout to `dflash::Target`. MTP and n-gram also supply drafts to a target-side verification and commit step. Keep draft acceptance and state rollback in the generation path.
- Use the shared CUDA graph primitives for repeated steps and the shared GPU transfer primitives for dependencies that cross devices.

## Review a change

- List the existing blocks the model calls. For each new server path, queue, sampler, cache, transfer, or kernel, identify the behavior the existing implementation lacks.
- Check that a model using a shared operation gets its compatible features through the existing options. When an operation is specialized, verify that it still composes with the shared execution plan.
- Keep reusable changes small. Move a shared operation together with its callers and preserve their math, data layout, and resource lifetimes.
- Compare tokens or logits, including seeded sampling when relevant. For stateful changes, check reuse, cancellation, and speculative rollback. Measure prefill and decode on a current model that calls the changed block as well as on the new model.
