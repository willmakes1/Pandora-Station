# Dory 2.0 for Strata

Pandora Station has two local Strata engines for Dory. Both use the same Strata request queue, chat template, reasoning budgets, streaming and NemoChonk sampler.

* **Strata · Dory CUDA** runs Pandora Station's own Dory graph on one NVIDIA GPU. All layer projections, loop conditioning, recurrent updates, attention and output logits execute on CUDA. The host handles tokenization and the sampling RNG. With spare VRAM, LoopDraft also keeps the embedding lookup on the GPU so consecutive draft tokens need no host round trip. Greedy selection and the common top-p sampling path run on the GPU, with the reference sampler retained for other filters, ties and numerical boundaries. There is no llama.cpp or ggml inference dependency.
* **Strata · llama.cpp graph** uses the pinned llama.cpp fork on CUDA or CPU. This is the original Strata choice in saved profiles. Standalone llama.cpp remains available separately.

Dory takes text. Select a separate observer for images. Existing trials retain their runtime choice.

## Setup

**Windows v2.2 installer:** the Dory native engine, bridge, pinned llama.cpp/CUDA
dependencies and tokenizer package are prebuilt and installed with the software.
No compiler or CUDA toolkit is needed. Approve/cache the Dory model separately,
select Dory and its engine in Agent Config, and choose the reasoning GPU. The
Strata frontend must also be installed by the normal setup flow. Start with step
3 below for runtime controls; steps 1–2 are for source builds.

**Source builds:** first run `scripts/build_dory_llama.py` to prepare the pinned
Dory llama.cpp build and CUDA 12.9 dependencies if they are absent. Source/CUDA
downloads require that script's explicit fetch flags; an existing local toolkit
can be supplied instead. Then build the native engine as described below. These
custom backends are Windows x64 only; other platforms use their supported engines.

1. Keep the existing Strata v0.2.26 frontend installed. The Windows runtime uses the verified cuBLAS libraries from the dedicated Dory package installed by `scripts/build_dory_llama.py`. The Qwen runtime stays separate.
2. Cache the Dory 2.0 Q8_0 GGUF in Pandora Station. For the native engine, run `python scripts/build_dory_native.py` from the project directory using the app's Python environment. This offline build uses VS 2022 x64, 64-bit Python, CUDA 12.9 and the local sampler headers. Supply `--cuda-root` if the CUDA 12.9 toolkit is outside the shared Dory runtime. Other toolkit versions are rejected to keep the build compatible with the packaged cuBLAS libraries. Restart the app, select Dory in Agent Config, then select **Strata · Dory CUDA** and the reasoning GPU.
3. Open **Agent Config → Advanced → Runtime and cache → Dory loops**. Fixed depth is the default (4 for new profiles); select 1–4 for your workflow. In **Basic**, **Enable thinking** controls reasoning before answers. **Routine thinking** lets eligible lookups, confirmations and read continuations skip that reasoning independently. Neither switch changes a fixed loop depth. Existing profiles keep their saved choices; isolated formatting repairs still skip thinking.
4. Choose **Auto** to follow the existing reasoning controls on each call. Off uses one loop, Low uses two, and High or XHigh uses four. For four-loop planning and two-loop lookups, choose **High**, **Auto switching** and **Routine level → Low**. Routine effort cannot exceed your main level. **Routine level → Off** disables thinking on eligible routine steps and uses one loop. To use the same effort throughout ordinary reasoning passes, select **User setting only**; isolated formatting repairs still skip thinking.

When Auto changes depth, both Strata workers keep the weights resident and discard incompatible history. The CUDA worker recomputes the loop constants and captures a new decode graph. Standalone llama.cpp restarts its worker when the depth changes.

The first switch to Dory keeps your current context length. Later switches restore the context you last chose for Dory. The CUDA engine always uses Q8_0 keys and values with separate attention history per loop. At four loops and 98,304 tokens this cache uses 3,060 MiB in addition to about 3,768 MiB of GPU weights, recurrent state, workspace and driver overhead.

For multi-loop runs the CUDA engine can use up to 2 GiB of spare VRAM for preconverted recurrent weights. It allocates the full context first, leaves at least 2 GiB of reported free memory outside this optional allocation, and converts any remaining matrices as needed. The local health response reports the allocation in `prefill_weights_mib`. This cache accelerates prompt processing even when prompts differ. It contains model weights only and disappears with the worker.

### LoopDraft (Experimental)

In **Agent Config → Advanced → Runtime and cache**, enable **LoopDraft (Experimental)** and set **Draft tokens (Experimental)** to 1–4 (default 2). **Fixed 3** means three consecutive one-loop proposals followed by one batched verification at the selected **Dory loops** depth. With Dory loops set to 4, verification still uses all four loops. A one-loop target skips drafting. LoopDraft uses the existing model; it is not a learned MTP head.

The draft and verifier share the first 14 layers. Only the verifier samples the answer. At the first mismatch the engine keeps its sampled token and discards the remaining guesses. Try 1 if guesses often miss. Longer drafts can help on predictable output.

Draft sizes 1–4 use the same optimized path. Target sampling prepares a block of choices with one GPU transfer, but consumes each choice and RNG step only as streaming reaches it. Rejected later rows have no effect. The optional GPU embedding table costs 408 MiB and is allocated after the complete context and state, before disposable prefill weight caching. If it cannot fit while preserving the memory reserve, the existing host lookup remains available; context and draft settings are never reduced automatically.

At 98,304 tokens drafting adds 816 MiB of attention history plus recurrent state and rollback buffers. Prompt reuse works with drafting enabled. The worker keeps up to two checkpoints at 512-token boundaries in RAM and uses the matching live attention history on the GPU. Reuse requires an exact token prefix and the same loop count. Changing draft length while drafting is active reloads the worker on the next request.

### Parallel drafting (Experimental)

In **Agent Config → Advanced → Runtime and cache**, enable **LoopDraft (Experimental)**, then **Parallel drafting (Experimental)**. Choose a **Window ceiling** of 16, 32 or 64; the default ceiling is 64. The experimental mode is off by default.

Parallel mode starts with four-position probes. Two fully consumed windows allow growth, up to the ceiling. Surviving guesses are reused without another refinement while the verified prefix matches. Poor probes shrink the window and switch temporarily to fixed drafting; repeated poor probes use fixed drafting for the rest of that generation. Decisions use small counters, without extra model calls or per-token logging.

The one-loop model refines probes using Jacobi-style updates, without a trained MTP head. **Verify batch (Experimental)** (1–4) sets the target check size and the fixed fallback draft length. Exact shared activations are reused to advance the draft only through inputs accepted by the target; rejected inputs do not need another draft pass. A 64-token ceiling does not allocate 64 rollback states or reduce context. Only a valid contiguous prefix can be committed.

The target loop depth and sampler still determine every emitted token. Proposal guesses never bypass target verification. This preserves the target sampling contract, but wider drafting is experimental and can be slower when guesses miss. Turning **Parallel drafting** off restores fixed self-drafting and the **Draft tokens** label. CPU settings are unchanged.

Changes apply on the next worker load; existing trials retain their saved settings. The controls also appear in the Kanban runtime node and portable harness settings. The earlier sequential Adaptive Draft Window remains readable in old profiles, but its GUI controls are replaced by parallel drafting; saving the current GUI or changing the parallel switch in Kanban turns that legacy mode off.

Pandora launches `server.py` with isolated Python, a process-local authentication key, explicit local model and library paths, and one visible GPU or CPU mode. The only HTTP routes are the health check, model list and chat completions. The server binds to 127.0.0.1 with offline mode enabled. No key or model path belongs in a shared workflow.

## Build details

### Release paths

Use a neutral build/cache directory when redistributing binaries, for example
`python scripts/build_dory_llama.py --runtime-root C:\PandoraStationBuild\dory --cuda-root C:\PandoraStationBuild\dory\cuda129 --architectures 75 86 --native-only`.
Prepare the pinned source checkout at that root first. The selected root owns
source, build and temporary files; the existing application runtime is not replaced.
Place the toolkit outside user-profile directories too: compiler assertions and
diagnostics can embed source/header paths even in Release binaries. Scan the
finished binaries before staging; do not exempt or redact personal path strings.

An isolated software cache can then be staged with
`python distribution/prepare_dory_runtime.py --cache C:\PandoraStationBuild\dory --strata-runtime <verified-Strata-v0.2.26-folder>`.
Its existing verified native/bridge receipts and DLLs must be present under
`native` and `strata`; the packager validates them and the required dependency
hashes. This operation copies release software only and never changes the live cache.
If `vcomp140.dll` is absent from the isolated cache, pass `--openmp-runtime`
pointing at the official x64 Microsoft OpenMP redistributable. Its bytes must
match `assets/runtime/dory-msvc-openmp.json`; a system-installed DLL is not an
implicit substitute. The complete runtime preparation command accepts the same
inputs as `--dory-cache`, `--dory-strata-runtime` and `--dory-openmp-runtime`.

### Hardware coverage

This backend runs on **Windows x64 with NVIDIA CUDA** and the supported Dory Q8_0 checkpoint. It does not require a particular CPU brand, core count or 128 GB of system RAM. Select the reasoning GPU in Agent Config; production code does not select a GPU by a hardcoded model name or identifier. Apple Metal and Linux-native builds of this backend are separate work.

Default builds include native GPU targets `75`, `80`, `86`, `89` and `120`, covering Turing, Ampere, Ada and consumer Blackwell, plus generic `compute_80` PTX for forward compatibility. Builders may narrow the native set with `--architectures 86 89 120`; PTX remains included. The build reports actual coverage and records it in `manifest.json` without personal paths. Use a current NVIDIA driver compatible with CUDA 12.9; old CUDA 12.x minor-compatibility minimums do not guarantee newer PTX can be compiled by the driver. See NVIDIA's [Ada](https://docs.nvidia.com/cuda/ada-compatibility-guide/index.html) and [Blackwell](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html) compatibility guides.

**Execution and numerical checks have been run on an RTX 3060.** Other targets are build coverage, not claims of physical testing or optimal performance. GPU capability and resource checks run at startup. The engine checks space for sequence state before allocating it and reports memory failures with the selected context, loops and draft length. It never silently changes those settings. An 8 GB newer card is not guaranteed to fit a configuration that uses a 12 GB card; optional prefill caching adapts to available VRAM.

### Execution

The CUDA engine shares KV reads across three-to-five-position verification batches without changing the causal mask, context window or per-loop histories. On GPUs with a recognized INT8 tensor-core capability, selected short-batch Q8 projections use those units with the original block scales and FP32 accumulation order. Other capabilities and smaller shapes retain DP4A. Capability checks happen once at startup, without profiling each generation. These choices are internal; no additional model settings are needed. Sampling reuses the existing GPU workspace and returns a small result to the host, preserving its RNG and falling back before consuming a draw when needed.

**Strata prompt reuse** keeps up to two recurrent checkpoints in worker RAM (up to 256 MiB total). They pair with attention data already on the device. Only identical leading tokens at the same loop depth qualify. A changed suffix is evaluated again. Depth changes, cancellations, failed restores and disabling reuse discard the previous checkpoints. Nothing is saved to disk. Within a single request the engine can also continue after a thinking budget closes.

Fixed LoopDraft continuations retain the exact delivered prefix, including when streaming closes inside a verified batch. The final delivered token is evaluated again with any appended instructions; earlier reasoning is reused. This requires the same request, loop depth and token prefix. A failed settlement, older engine binary or experimental parallel mode retains the conservative checkpoint path.

Pandora receives prompt and generation times plus the numbers of reused and processed input tokens through Strata's normal response. The local bridge skips terminal progress logging. Rebuild the bridge alongside the Python adapter when updating an older installation.

The hybrid graph uses [shan18/llama.cpp](https://github.com/shan18/llama.cpp/tree/c7a2009584dce855eb7dece379010e89f1ceb521) with `dory_loops.patch`. The added API changes the active loop count only while the caller owns the model exclusively and has no live context. Standard llama-server does not call this API.

The sampler in `vendor/nc_sampling.hpp` is from [Strata](https://github.com/Niko1221/Strata/blob/b931c30634583e5db46bb8ef95433b13d588c249/engine/src/nemochonk/nc_sampling.hpp). The MIT licenses and upstream notices are in `vendor`. Keep them with shared builds.
