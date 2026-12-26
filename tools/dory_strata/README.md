# Dory 2.0 for Strata

Pandora Station has two local Strata engines for Dory. Both use the same Strata request queue, chat template, reasoning budgets, streaming and NemoChonk sampler.

* **Strata · Dory CUDA** runs Pandora Station's own Dory graph on one NVIDIA GPU. All layer projections, loop conditioning, recurrent updates, attention and output logits execute on CUDA. The host handles tokenization and the sampling RNG. Greedy selection and the common top-p sampling path run on the GPU, with the reference sampler retained for other filters, ties and numerical boundaries. Lookup Drafting and Shared Q4 lanes are optional experimental controls. There is no llama.cpp or ggml inference dependency.
* **Strata · llama.cpp graph** uses the pinned llama.cpp fork on CUDA or CPU. This is the original Strata choice in saved profiles. Standalone llama.cpp remains available separately.

Dory takes text. Select a separate observer for images. Existing trials retain their runtime choice. This guide describes the v2.3.0 source and runtime.

## Setup

**Windows v2.3.0 installer:** the Dory native engine, bridge, pinned llama.cpp/CUDA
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
2. Cache the Dory 2.0 Q8_0 or Q4_K_M GGUF in Pandora Station. For the native engine, run `python scripts/build_dory_native.py` from the project directory using the app's Python environment. This offline build uses VS 2022 x64, 64-bit Python, CUDA 12.9 and the local sampler headers. Supply `--cuda-root` if the CUDA 12.9 toolkit is outside the shared Dory runtime. Other toolkit versions are rejected to keep the build compatible with the packaged cuBLAS libraries. Restart the app, select Dory in Agent Config, then select **Strata · Dory CUDA** and the reasoning GPU.
3. Open **Agent Config → Advanced → Runtime and cache → Dory loops**. Select a fixed depth of 1–4 for your workflow; Recommended uses 1. In **Basic**, **Enable thinking** controls reasoning before answers. **Routine thinking** lets eligible lookups, confirmations and read continuations skip that reasoning independently. Neither switch changes a fixed loop depth. Existing profiles keep their saved choices; isolated formatting repairs still skip thinking.
4. Choose **Auto** to follow the existing reasoning controls on each call. Off uses one loop, Low uses two, and High or XHigh uses four. For four-loop planning and two-loop lookups, choose **High**, **Auto switching** and **Routine level → Low**. Routine effort cannot exceed your main level. **Routine level → Off** disables thinking on eligible routine steps and uses one loop. To use the same effort throughout ordinary reasoning passes, select **User setting only**; isolated formatting repairs still skip thinking.

When Auto changes depth, both Strata workers keep the weights resident and discard incompatible history. The CUDA worker recomputes the loop constants and captures a new decode graph. Standalone llama.cpp restarts its worker when the depth changes.

The first new Dory selection applies the Recommended speed preset when Windows Dory CUDA is available and a GPU is selected. It sets context to 98,304 only when the selected NVIDIA GPU has at least 12 GiB of known VRAM; smaller or unknown devices retain the prior context. Existing Dory settings are preserved. Later switches restore Dory tuning; Q8/Q4 source changes share it. The CUDA engine always uses Q8_0 keys and values with separate attention history per loop. At four loops and 98,304 tokens this cache uses 3,060 MiB in addition to model weights (about 3,768 MiB for Q8_0), recurrent state, workspace and driver overhead. Choose a smaller context when needed for available VRAM.

For multi-loop runs the CUDA engine can use up to 2 GiB of spare VRAM for preconverted recurrent weights. It allocates the full context first, leaves at least 2 GiB of reported free memory outside this optional allocation, and converts any remaining matrices as needed. The local health response reports the allocation in `prefill_weights_mib`. This cache accelerates prompt processing even when prompts differ. It contains model weights only and disappears with the worker.

### Legacy compatibility

LoopDraft, adaptive and parallel drafting controls are hidden. Their backend paths and saved profile/harness values remain supported for compatibility. Current public controls are **Lookup Drafting** and **Shared Q4 lanes**, described below. Selecting Lookup Drafting clears incompatible legacy modes. Settings take effect on the next worker load; existing trials retain their captured configuration.

Pandora launches `server.py` with isolated Python, a process-local authentication key, explicit local model and library paths, and one visible GPU or CPU mode. The only HTTP routes are the health check, model list and chat completions. The server binds to 127.0.0.1 with offline mode enabled. No key or model path belongs in a shared workflow.

### Direct Q4_K_M source

Select **Nemotron Labs Dory 2.0 4B · Q4_K_M** in Models, approve its **2.694 GB**
download, then select it in Agent Config. The pinned `ai-laboratories/Dory2.0-4B-GGUF`
file is a community quantization of the stock NVIDIA checkpoint, with unchanged
architecture and no additional fine-tuning. Native CUDA reads its original
Q4_K/Q6_K matrices and vector precision; it does not requantize every tensor to Q4_0.

Inference uses the verified cached file only. Native health reports `q4_k_m`;
the derived-Q8 option reports `q4_0-derived`. The direct model uses Q4_K_M even
with the derived-Q4 checkbox off; that checkbox is hidden for this source.
Lookup Drafting and Shared Q4 lanes remain optional. Q8 and its existing paths
remain available. Source precision and drafting are separate choices.

Native CUDA packs direct K-quants into aligned code/metadata planes at load time,
preserving the original Q4_K/Q6_K values and scales. Mixed projections reuse one
activation preparation; Q6-only projections skip unused sums. Exact verification
uses dedicated 1–8-token batches with the same accumulation order as direct decode.
The packing adds four metadata bytes per Q4_K block (about 34 MiB for this model),
leaves Q6_K storage size unchanged, and does not lower the selected context.

For comparisons, keep the prompt, sampling and a context that fits your GPU fixed;
test one and four loops separately. Restart the worker/app between cold-cache runs
to clear prompt history. Current manual one-loop Shared Q4 observations were
**105.9 tokens/s** at lookahead 4, **106.6** at lookahead 8 and **106.7** with
lookahead 8 plus Lookup batch 2, versus **88.2** before optimization. These runs
used RTX 3060 12 GB, four shared lanes and 98,304-token configured capacity,
not a filled context. The four-loop K-quant path has not been remeasured after
optimization. See the [measurement scope and short procedure](../../docs/guide/Dory2-Engine.md#performance-scope).

### Q4 weights (Experimental)

With Q8_0 input, `--native --plain-q4` selects the same derived Q4 target as Shared Q4 lanes.
In Agent Config, select **Q4 weights (Experimental)** under **Advanced → Runtime
and cache**. With Lookup Drafting off, it uses ordinary direct decoding without
speculative branch buffers. Add `--lookup-draft --draft-tokens N` for optional
Lookup Drafting. Shared Q4 is a separate selection and already uses Q4 weights.
The cached Q8 model remains the source; nothing is downloaded or rewritten.
Loops, context and sampling are retained. Compare plain Q4 against Shared Q4
with the same inputs to isolate drafting; comparing against Q8 also changes precision.
The Q8 source label alone does not mean the engine is executing at Q8 precision.

### Lookup Drafting (Experimental)

Enable **Lookup Drafting** with Q8, Q4 weights, or Shared Q4 lanes. Exact token
matches in the prompt and current generation supply candidate continuations;
there is no neural draft pass or second model. Target verification supports
1–4 loops. **Lookup batch** selects 1–4 proposals, independently of target loops
and the Shared lookahead ceiling. With Shared Q4, lookup candidates enter the
existing lane verifier; no separate verification pass is added. Speedup depends
on useful matches and verification cost and is not guaranteed.

## Shared Q4 lanes (Experimental)

Select **Shared Q4 lanes (Experimental)** under **Agent Config → Advanced → Runtime
and cache**. **Max lanes** selects a ceiling of 2–4 alternative continuations;
**Max lookahead tokens** sets their maximum depth (1–128). The existing **Dory loops** control sets
the authoritative target depth, including one loop. The selected context is
retained; 98,304 and 128,000 are supported capacities, subject to available VRAM.

With a Q8 source, the worker derives one resident Q4_0 matrix bank at startup;
there is no converted model file. With the direct Q4_K_M source, it uses the
original mixed Q4_K/Q6_K matrices. Vectors retain their existing precision.
Verification preserves the selected numerical target, not Q8 output equivalence.

Candidate lanes share committed attention history and use private speculative
tails and recurrent state. Their projections are batched. Request-local lookup
and correctly conditioned lookahead predictions provide proposals; one target
sampler chooses the accepted causal path. No match means direct Q4 decoding;
short matches are never padded. Batch size grows only after profitable rounds
and shrinks or backs off when useful output costs more than direct decoding,
even if some guesses match. Display/network pauses are excluded from this
request-local cost feedback. Alternative lanes are not concatenated. No speedup
is guaranteed.

Useful proposals are ranked by request-local prefix survival. Common causal prefixes
reuse projection results when enough rows match; recurrent rollback states remain
separate. Frequently repeated verification shapes use a bounded CUDA graph cache.
Sampling forecasts at most four rows and consumes only reached RNG draws. The
unchanged scalar sampler handles unsupported filters and numerical boundaries.

For a short developer measurement, set `PANDORA_DORY_LANE_METRICS=1` before starting
Pandora. The worker emits one compact JSON receipt per generation segment with
actual batch depths, lanes, accepted-prefix lengths and aggregate timings. It
contains no token text and is never fed to the model. Diagnostics are off by
default; remove the variable after the measurement. These timings exclude UI
pauses, but are host intervals rather than a GPU kernel profiler.

Shared Q4 works alone or with **Lookup Drafting** (`--q4-lanes --lookup-draft`).
It remains incompatible with legacy LoopDraft, adaptive and parallel drafting.
Optional acceleration caches are allocated only after required context and
branch buffers fit.

### Measured speed preset

For the tested RTX 3060 12 GB, an optional speed preset is **Q8 source, native
Dory CUDA, Shared Q4 on, 4 lanes, 4-token lookahead, fixed one loop, Lookup
Drafting off, prompt reuse on, context capacity 98,304 and Q8_0 KV**. This uses
derived Q4_0 precision. A current manual first run reached **143.5 tokens/s**;
matched continuations reached **135.6** and **130.2**, with other continuations
in the **130–141** range. The earlier **143.9** observation is historical.
Eight-token lookahead reached **142.7**, then **134.6** and **129.9** with the
same output token counts; the small differences favor 4 as a starting point,
not as a universal optimum.

This is a workload-specific speed setting, not an overall quality guarantee.
First-use selection applies it only on the supported native GPU path, with the
VRAM guard above. The **Recommended** button applies it explicitly and requests
98,304 context, subject to runtime fit checks; existing saved profiles are not
migrated automatically. Keep a smaller context when needed and compare quality separately.
The [reader guide](../../docs/guide/Dory2-Engine.md#performance-scope) keeps
historical four-loop and true-Q8 results separate and provides short setup and
measurement steps.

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

This backend runs on **Windows x64 with NVIDIA CUDA** and the registered Dory Q8_0 and Q4_K_M checkpoints. It does not require a particular CPU brand, core count or 128 GB of system RAM. Select the reasoning GPU in Agent Config; production code does not select a GPU by a hardcoded model name or identifier. Apple Metal and Linux-native builds of this backend are separate work.

Default builds include native GPU targets `sm_75`, `sm_80`, `sm_86`, `sm_89` and `sm_120`, covering Turing, Ampere, Ada and consumer Blackwell, plus generic `compute_80` PTX for forward compatibility. Builders may narrow the native set with `--architectures 86 89 120`; PTX remains included. The build reports actual coverage and records it in `manifest.json` without personal paths. Use a current NVIDIA driver compatible with CUDA 12.9 and your GPU; old CUDA 12.x minor-compatibility minimums do not guarantee newer PTX can be compiled by the driver. See NVIDIA's [CUDA 12.9 release notes](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-toolkit-release-notes/index.html), [PTX compatibility limits](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html#application-considerations-for-minor-version-compatibility), [Ada](https://docs.nvidia.com/cuda/ada-compatibility-guide/index.html) and [Blackwell](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html) compatibility guides.

**Execution and numerical checks have been run on an RTX 3060 12 GB. RTX 40- and 50-series cards have not been physically tested.** Other targets are build coverage, not claims of physical testing or optimal performance. GPU capability and resource checks run at startup. The engine checks space for sequence state before allocating it and reports memory failures with the selected context, loops and draft length. It never silently changes those settings. An 8 GB newer card is not guaranteed to fit a configuration that uses a 12 GB card; optional prefill caching adapts to available VRAM.

### Execution

The CUDA engine shares KV reads across three-to-five-position verification batches without changing the causal mask, context window or per-loop histories. On GPUs with a recognized INT8 tensor-core capability, selected short-batch Q8 projections use those units with the original block scales and FP32 accumulation order. Other capabilities and smaller shapes retain DP4A. Capability checks happen once at startup, without profiling each generation. These choices are internal; no additional model settings are needed. Sampling reuses the existing GPU workspace and returns a small result to the host, preserving its RNG and falling back before consuming a draw when needed.

**Strata prompt reuse** keeps up to two recurrent checkpoints in worker RAM (up to 256 MiB total). They pair with attention data already on the device. Only identical leading tokens at the same loop depth qualify. A changed suffix is evaluated again. Depth changes, cancellations, failed restores and disabling reuse discard the previous checkpoints. Nothing is saved to disk. Within a single request the engine can also continue after a thinking budget closes.

Pandora receives prompt and generation times plus the numbers of reused and processed input tokens through Strata's normal response. The local bridge skips terminal progress logging. Rebuild the bridge alongside the Python adapter when updating an older installation.

The hybrid graph uses [shan18/llama.cpp](https://github.com/shan18/llama.cpp/tree/c7a2009584dce855eb7dece379010e89f1ceb521) with `dory_loops.patch`. The added API changes the active loop count only while the caller owns the model exclusively and has no live context. Standard llama-server does not call this API.

The sampler in `vendor/nc_sampling.hpp` is from [Strata](https://github.com/Niko1221/Strata/blob/b931c30634583e5db46bb8ef95433b13d588c249/engine/src/nemochonk/nc_sampling.hpp). The MIT licenses and upstream notices are in `vendor`. Keep them with shared builds.
