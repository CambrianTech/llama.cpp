# sage

sage is a fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) built for one job: many persistent minds
sharing one model on one machine, each with her own long context, switching between them without recomputing
anything, and learning while they work. It is the inference core of the
[Continuum](https://github.com/CambrianTech/continuum) SAGE engine, and it runs on its own as a drop-in llama.cpp.

Everything here that fits upstream is offered upstream as a pull request. The `llama_*` API, the tools and the
file layout are upstream's, so anything that builds against llama.cpp builds against sage:

```sh
git clone https://github.com/CambrianTech/sage
cmake -S sage -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
build/bin/llama-server -m model.gguf -ngl 99
```

## What it proves so far

**+14.7% decode speed on an M5 Max, measured: 71.3 to 81.8 tokens/s**, single stream, Qwen3.6-35B-A3B Q4_K_M,
three paired rounds on a quiet machine, 2026-12-04. Two changes account for it, and they stack:

| | tokens/s | gain |
|---|---|---|
| before: stock model file, exact head | 71.3 | |
| two-pass output head | 74.4 | +4.3% |
| projection weights at 6 bits | 78.2 | +9.6% |
| both | 81.8 | **+14.7%** |

Quality of both together against the unmodified model: perplexity x1.010, same top token 94.0%, KL divergence
0.020. The two-pass head alone leaves greedy output byte-identical.

What that shows: a decode step on Apple silicon is bound by the bytes of weights the GPU reads per token, not by
arithmetic, so the gains come from reading fewer bytes where the model does not need them. Both changes are
switches on a stock model file, and each was found with the per-kernel timing mode below, which works on any
model. Beyond single-stream speed, the fork keeps many minds on one copy of the weights, switches between them
without recomputing their contexts, and brings every context back after a restart; those sections follow, and
their own measured tables are owed.

## What sage adds, at a glance

| Area | Enhancement | Where |
|---|---|---|
| Speed | Two-pass output head; penalties that visit only the penalized tokens; activation and multiply fused on Metal; a 6-bit projection recipe | [Decode speed](#decode-speed-on-apple-silicon) |
| Measurement | Per-step and per-kernel GPU timing on Metal, device-timed events on CUDA | [Find where the time goes](#find-where-your-own-models-time-goes) |
| Many minds | A persona owns her context; switching is a bind; restart keeps every context; checkpoints and rewind; an adapter set per sequence; decode without the CPU waiting on the GPU | [Many minds on one model](#many-minds-on-one-model) |
| Learning | Training rows in the serving batch; backward kernels on Metal and CUDA; routing recorded as it was lived | [Learning in place](#learning-in-place) |
| Memory | Mixture-of-experts weights resident by measured use; quantization that fits a device | [Mixture-of-experts on small memory](#mixture-of-experts-on-small-memory) |
| Runtime | Components, latest-value state, ordered streams and one prioritized worker set | [A small runtime](#a-small-runtime-for-the-engines-own-work) |

## Compatible with llama.cpp

Every enhancement is an addition. The ones that change behaviour (two-pass head, personas, learning, expert
residency) are off until asked for; the speed changes that keep the output within rounding (kernel fusion, the
penalty sampler) are always on. A program written for llama.cpp
compiles and runs against sage unchanged, the same GGUF model files load, and the tools take the same flags.
Checked against the upstream commit this line last merged (225a5345b, 2026-11-22), in `include/llama.h`:

- 101 functions added, none removed.
- One signature differs: `llama_opt_init` returns `bool` where upstream returns `void`. A caller that ignores
  the result compiles as before.
- Saved session and sequence-state files carry a newer format version (12 and 5, against upstream 11 and 4),
  because a saved sequence holds more here. A file saved by upstream llama.cpp is refused by sage with a version
  error, and the reverse, so neither ever misreads the other. Reading upstream's format is owed.

Continuum uses the additions through the same public headers (`llama.h`, and `common.h`, `chat.h`, `sampling.h`
from `common/`); its C++ boundary includes nothing from `src/`.

## Decode speed on Apple silicon

Measured on one machine and one model, priced one change at a time. A row counts only when it is faster in paired
runs on a quiet machine and its output quality passes.

M5 Max (64 GB), Qwen3.6-35B-A3B Q4_K_M, all layers on Metal, single stream. Baseline 72.1 tokens/s. 2026-12-04.

| Change | Speed | Quality against the exact output | State |
|---|---|---|---|
| Output head in two passes: a 2-bit copy of the head ranks the vocabulary, the exact rows re-score the top 1,024 | +4.3% (71.3 to 74.4 tokens/s) | greedy text byte-identical over 513 tokens; KL divergence 0.0074; same top token 99.95% | #181 |
| Projection weights at 6 bits instead of 8 (a `llama-quantize` recipe, no code) | +9.6% (71.3 to 78.2 tokens/s) | KL divergence 0.0126; perplexity x1.0007; same top token 94.0% | recipe in #178 |
| Repetition penalty visits the penalized tokens, not the whole vocabulary (CPU, every backend) | 421 to 38 us per token at 262k tokens of vocabulary | identical logits, asserted token by token | #180; offered upstream on [llama.cpp#33509](https://github.com/ggml-org/llama.cpp/pull/33509#issuecomment-7424337594) |
| Activation and multiply fused into one Metal kernel | 1,464 to 1,394 kernels per token; tokens/s gain inside the noise so far | all 20,498 Metal backend tests pass | #179 |

Re-scoring the top 4,096 instead of 1,024 brings the head under the rounding yardstick below (KL divergence 0.0021)
for about one point less speed.

A yardstick for the quality column: on this model, any change to the last bit of arithmetic (turning off
upstream's own kernel fusions, for example) moves the output by a KL divergence of 0.0024. Anything at or under
that is indistinguishable from rounding.

### Find where your own model's time goes

`GGML_METAL_TIMING=1` prints, per decode step, the host encode time and the GPU's own busy time.
`GGML_METAL_TIMING=2` runs each kernel in its own command buffer and prints GPU time by operation:

```
per op over 256 graphs: 16.441 ms and 1464.5 kernels a graph
  MUL_MAT       9.289 ms a graph ( 56.5%),  391.0 kernels over  391.0 nodes,  23.76 us a kernel
  MUL_MAT_ID    3.142 ms a graph ( 19.1%),  120.0 kernels over  120.0 nodes,  26.18 us a kernel
  RMS_NORM      0.689 ms a graph (  4.2%),  191.0 kernels over  382.0 nodes,   3.60 us a kernel
```

That table is how the rows above were chosen: on this model three quarters of the GPU's time is matrix-vector
products that are bound by memory bandwidth, so the wins come from reading fewer bytes per token.

## Many minds on one model

What upstream calls a sequence, sage treats as a mind with memory she owns.

- **A persona owns her state.** `llama_persona` holds one mind's attention cache and recurrent state as blocks
  she owns, apart from the context that computes on them (`src/llama-persona*.{h,cpp}`).
- **Switching is a bind.** `llama_persona_bind` points a stream at her blocks. On unified memory that is a pointer
  exchange; on a discrete GPU her rows move over the copy queue (`src/llama-persona-rows.*`).
- **Restart keeps every context.** `llama_persona_write_file` and `llama_persona_read_file` put her blocks on disk
  and bring them back, so a restart resumes each mind where she was without prefilling her context again.
- **Checkpoints and rewind.** `llama_persona_checkpoint_take` and `_rewind` return a mind to an earlier position
  without recomputing what came before it.
- **An adapter set per sequence.** One decode step serves minds wearing different LoRA adapters
  (`src/llama-adapter-seq.*`).
- **The CPU does not wait on the GPU.** A decode's outputs stay readable while the next decode is queued behind
  it (`src/llama-output-ring.*`), and one owner decides whether anything must wait for the device
  (`src/llama-device-fences.*`).

## Learning in place

- **Training rows ride the serving batch.** A labelled row goes through the same `llama_batch` as decode
  (`src/llama-batch-label.cpp`), so a LoRA learns from a mind's own work on the loaded weights
  (`src/llama-context-learn*.cpp`, `llama_opt_*`).
- **Backward kernels on the GPU** for attention and the recurrent layers on Metal and CUDA
  (`fa_back`, `out_prod`, `gated_delta_net_back`).
- **Routing as she lived it.** For a mixture-of-experts model, the experts each token used are recorded and can be
  pinned, so a lesson replays the computation that produced the answer (`src/llama-lived-routing.*`).

## Mixture-of-experts on small memory

- **Experts by measured use.** Expert weights can live in a streaming container and stay resident according to
  how often they are routed to (`ggml/src/ggml-moe-*.h`).
- **Quantization that fits a device.** `llama-quantize` additions to keep named tensors, and to write a manifest
  of what must stay resident (`src/llama-quant-device-fit.*`).

## A small runtime for the engine's own work

`src/sage/` holds the pieces the engine thread is being rebuilt on: components with typed intake, latest-value
state that readers never wait on, ordered streams, and one prioritized worker set. Their tests are in
`tests/sage/`.

## Receipts

Numbers above carry their machine, model and date. The running ledger, with the changes that were measured and
rejected, is the first table of [#178](https://github.com/CambrianTech/sage/pull/178). The persona, learning and
mixture-of-experts sections describe what is in the tree; their own measured tables are owed here and will be
added as each is run on the model above.

## Upstream

sage tracks `ggml-org/llama.cpp` and merges it regularly (`docs/continuum/`). Fork additions live in their own
files with one-line hooks into upstream's code, so each one can be offered upstream as a pull request and a sync
stays mechanical. llama.cpp is the work of Georgi Gerganov and its contributors, under the MIT license; so is this.

Offered upstream so far:

| sage change | upstream | state |
|---|---|---|
| Penalty sampler indexes only the penalized tokens ([#180](https://github.com/CambrianTech/sage/pull/180)) | suggested on [llama.cpp#33509](https://github.com/ggml-org/llama.cpp/pull/33509#issuecomment-7424337594), an open PR with a slower version of the same idea | awaiting reply |
