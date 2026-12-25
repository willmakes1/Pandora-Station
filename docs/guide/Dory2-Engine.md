# Dory 2.0 CUDA engine

**v2.2.0 · Windows x64 with NVIDIA CUDA.** macOS and Linux support for this custom backend is TBD. Pandora Station's existing Mac backends remain available.

## Runtime

Select **Dory 2.0 Q8_0 → Strata · Dory CUDA** in **Agent Config**. The native graph runs projections, recurrent loops, attention and logits on the GPU. It uses INT8 KV storage, CUDA graphs, GPU sampling where supported and exact-prefix prompt reuse. The llama.cpp graph remains a separate runtime option. Dory is text-only; image tasks require a separate vision observer.

The Windows installer includes the native Dory runtime and its dependencies; no compiler is needed. Model weights are downloaded separately with your approval. Source builds require CUDA 12.9 and VS 2022 x64; follow the [engine build instructions](../../tools/dory_strata/README.md#setup).

## Controls

| Location in Agent Config | Setting |
| --- | --- |
| **Basic** | **Enable thinking** and **Routine thinking** control reasoning text independently of fixed loop depth. |
| **Advanced → Runtime and cache** | **Dory loops** selects a fixed depth of 1–4; new profiles default to 4. **Auto** follows per-call effort instead. |
| **Advanced → Runtime and cache** | **LoopDraft (Experimental)** enables self-drafting; **Draft tokens (Experimental)** selects 1–4 proposals. |
| **Advanced → Devices** | Choose the reasoning GPU. The engine does not require a particular GPU model or CPU brand. |

Fixed loops keep the same target depth across planning and routine work. Auto maps Off → 1, Low → 2 and High/XHigh → 4; changing depth invalidates incompatible prompt history. Routine thinking can be off while a fixed four-loop target remains at four loops. Formatting repairs still skip thinking.

Context, loops and drafting need GPU memory. The engine retains the selected context and reports allocation failures rather than silently reducing it. Saved profiles retain their settings; active trials retain their captured configuration.

## LoopDraft (Experimental)

**Fixed 3** means three consecutive **one-loop token proposals**, followed by one **batched verification at the selected target loop depth**. A four-loop target still verifies with four loops. This is self-drafting, not a learned MTP head.

The target samples the output. At the first mismatch, its sampled token is emitted and later proposals are discarded. Draft and target reuse shared computation; proposals cannot bypass verification. A one-loop target skips drafting.

Longer drafts help only when enough proposals survive verification. Start with the fixed path. **Parallel drafting (Experimental)** uses a wider adaptive proposal window and can be slower; it does not guarantee that an entire window will be accepted. Disable it to return to fixed drafting.

## Performance scope

Observed **~70 tokens/s** decoding on an **RTX 3060 12 GB**, with **Dory 2.0 Q8_0 at one target loop** and **98,304-token configured context capacity**. This includes generated reasoning tokens and excludes prefill, tool execution and startup. It is a workload measurement, not a filled-98K-context benchmark or a four-loop/LoopDraft result.

Execution checks have been run on the RTX 3060. Other CUDA targets have build coverage, not equivalent performance or full hardware validation. Context length, target depth, sampling and available VRAM affect throughput.

[Qwen4 settings](Qwen4-Tuning.md) · [Limits and context](Limits-and-Context.md) · [ARC comparisons](ARC-Benchmarks.md#compare-runs)
