# Blaze

Developed with extensive AI assistance. The code and its tests are the reference.

Blaze is an inference runtime I built for my own workloads and hardware, using Rust and C++/CUDA.
Reads local safetensors checkpoints with BF16, FP8, MXFP8 and NVFP4 weights.
Includes tensor/pipeline parallelism, prefix caching, speculative decoding and an HTTP API.

It may not fit your setup. You may need to add and test support for your GPU or model yourself.

Linux x86-64, AVX2/FMA, Rust (edition 2024), CMake 3.28+ and a CUDA toolkit supporting the target GPU
are required. Development hardware: RTX 5070 Ti (SM120) and RTX 4060 (SM89).

In my own comparisons on the 2 × RTX 5070 Ti server, Blaze ran faster than vLLM, SGLang and llama.cpp
for my workloads. These results apply to the tested models, settings and hardware.

## Build

```sh
export CUDA_HOME=/usr/local/cuda
export BLAZE_CUDA_ARCH=120a       # 89 for SM89; unset for native detection
export CMAKE_BUILD_PARALLEL_LEVEL=8
cargo build --release --locked -p blaze --bins
```

## Run

```sh
MODEL=/path/to/checkpoint
./target/release/server --model "$MODEL" --tp 2 --host 127.0.0.1 --port 8000 --vision off
```

Use `--tp 1` for one GPU. `server` and `blaze serve` share the same implementation.
`server --help` lists serving options; `blaze --help` lists inspection, generation and scoring commands.

- `--draft-model PATH`: EAGLE-4 or DFlash2 checkpoint; `--spec-method mtp`: the target's MTP head.
- `--kv-tokens auto`: size KV from available VRAM. `--kv-host`: keep KV in pinned RAM.
- `--gemm`, `--kv-cache-dtype`, `--kv-rotate`: compute and cache precision choices.
- `--config FILE`: flat JSON configuration; explicit flags take precedence.
- `--log-format json`: structured logs. `/health`, `/server_info` and `/metrics` expose runtime state.

`--mixed-prefill-chunk` caps the number of prompt tokens in a batch that also decodes.
It defaults to `0`, which uses the regular batch limit. Prefill-only batches use the full chunk budget.
Smaller mixed chunks favor decode latency and can increase the time to the first token of a long prompt.
The following configuration was tested with Qwen4-35B-A3B NVFP4 on two RTX 5070 Ti GPUs.

```json
{
  "pp": 2,
  "max-seqs": 4,
  "mixed-prefill-chunk": 12
}
```

HTTP endpoints include chat/completions, Responses, Messages, embeddings and tokenization.
Discover the model id at `/v1/models`. Configure `BLAZE_API_KEY` or `--api-key-file` for authentication;
without keys, the service is unauthenticated.

Sampling covers the eligible vocabulary; API logprob alternatives are limited to 20.
Quantized compute, FP16 accumulation, TQ3 KV and expert deferral can change outputs.
Pipeline-parallel stages currently run without a drafter. Check the intended model/configuration.

Sampling stages run in order. The default is `penalties,logit_bias,temperature,top_k,top_p,min_p`.
Set `--samplers penalties,logit_bias,top_nsigma,temperature` on the server, or send
`"samplers": ["penalties", "logit_bias", "top_nsigma", "temperature"]` in a request.
An empty array samples without these transforms; grammar, bad-word and EOS masks still apply.
A scalar only affects its listed stage. Explicit active parameters for omitted stages are rejected.

`top_nsigma` (default 1.0, nonnegative) keeps logits within that many population standard deviations
of the current maximum. `top_h` (default 0.4, in (0, 1]) keeps the largest sorted prefix whose
renormalized entropy fits that fraction of the current entropy. Both operate on the currently
eligible tokens. Temperature zero keeps one token at its position in the chain; later stages cannot
restore removed tokens. Logprobs describe the canonical penalties-then-bias distribution before
sampling filters. Neither sampler establishes factual correctness.

Methods: [Top-nσ](https://arxiv.org/abs/2411.07641),
[Top-H](https://arxiv.org/abs/2509.02510).

## Check

Run on the target GPU server:

```sh
cargo test --release --locked --workspace
cmake -S kernels -B kernels/build -DCMAKE_CUDA_ARCHITECTURES=120a -DBLAZE_BUILD_TESTS=ON
cmake --build kernels/build -j 8
flock /tmp/blaze-gpu.lock ctest --test-dir kernels/build --output-on-failure
```

External API checks need a Python environment with `openai` installed:

```sh
PY=/path/to/python scripts/check.sh "$MODEL" --tp 2 --vision off
```

`blaze-bench` measures requests against a running server. `scripts` also contains compatibility clients,
reference computations, prefix-cache, KV-pressure and soak tests.

`crates/blaze` contains the host/server; `crates/blaze-sys` provides the native C ABI;
`kernels` contains native implementations and tests. `crates/blaze-chat` contains chat frontend code
copied from SGLang and adapted for Blaze; see its [origin](crates/blaze-chat/ORIGIN).

Original Blaze code is dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your
option. Copied third-party code retains its original terms: `blaze-chat` remains
[Apache-2.0](crates/blaze-chat/LICENSE). The MIT option does not apply to that copied code.
Checkpoints and dependencies retain their own licenses.
