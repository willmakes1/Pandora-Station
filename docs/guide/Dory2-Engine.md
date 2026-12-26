# Dory 2.0 CUDA engine

**v2.3.0 · Windows x64 with NVIDIA CUDA.** This custom backend has no Linux or macOS implementation. Pandora Station's existing Mac backends remain available.

## Runtime

Select **Dory 2.0 Q8_0** or **Dory 2.0 Q4_K_M**, then **Strata · Dory CUDA** in **Agent Config**. The native graph runs projections, recurrent loops, attention and logits on the GPU. It uses INT8 KV storage, CUDA graphs, GPU sampling where supported and exact-prefix prompt reuse. The llama.cpp graph remains a separate runtime option. Dory is text-only; image tasks require a separate vision observer.

The Windows installer includes the native Dory runtime and its dependencies; no compiler is needed. Model weights are downloaded separately with your approval. Source builds require the matching runtime, CUDA 12.9 and VS 2022 x64; follow the [engine build instructions](../../tools/dory_strata/README.md#setup).

## Model precision

Cache the model in **Models**, then select it in **Agent Config**. Inference uses only the verified local file.

| Selection | Weight source |
| --- | --- |
| **Q8_0**, Q4 controls off | Existing cached Q8 model, decoded at Q8 precision. |
| **Q4_K_M** | Separate **2.694 GB** GGUF; original mixed Q4_K/Q6_K precision, not uniformly four-bit. |
| **Q4 weights** checkbox with Q8_0 | Q4_0 derived locally from Q8; no additional download. |
| **Shared Q4 lanes** with Q8_0 | The same derived Q4_0 target, with optional candidate lanes. Selecting the Q8 source does not make this Q8 inference. |

The Q4_K_M file is a community quantization of NVIDIA's stock Dory checkpoint, with the same architecture and no additional fine-tuning. Inference uses the verified cached file. Selecting it uses its original precision automatically and hides the derived-Q4 checkbox. Shared Q4 lanes also use this source directly. Quantization can affect output quality; Q4_K_M and derived Q4_0 are distinct numerical targets. **Lookup Drafting** and **Shared Q4 lanes** remain separate native CUDA controls. The Recommended preset enables Shared Q4 and leaves Lookup Drafting off. Q8 stays available with the Q4 controls off.

The direct K-quant engine now shares activation preparation, packs weights losslessly, skips unused Q6 sums and verifies exact small batches. These changes preserve the selected source precision and context capacity.

## Controls

| Location in Agent Config | Setting |
| --- | --- |
| **Basic** | **Enable thinking** and **Routine thinking** control reasoning text independently of fixed loop depth. |
| **Advanced → Runtime and cache** | **Dory loops** selects a fixed depth of 1–4; Recommended uses 1. **Auto** follows per-call effort instead. Saved profiles keep their chosen depth. |
| **Advanced → Runtime and cache** | **Q4 weights (Experimental)** selects the derived Q4 target. **Shared Q4 lanes (Experimental)** adds parallel candidate verification. |
| **Advanced → Runtime and cache** | **Lookup Drafting (Experimental)** proposes repeated token sequences; **Lookup batch (Experimental)** selects 1–4 proposals. |
| **Advanced → Devices** | Choose the reasoning GPU. The engine does not require a particular GPU model or CPU brand. |

Fixed loops keep the same target depth across planning and routine work. Auto maps Off → 1, Low → 2 and High/XHigh → 4; changing depth invalidates incompatible prompt history. Routine thinking can be off while a fixed four-loop target remains at four loops. Formatting repairs still skip thinking.

Context, loops and drafting need GPU memory. Start with a context that fits your GPU; **98,304 is a measured capacity, not a universal default**. The engine retains the selected context and reports allocation failures rather than silently reducing it. Saved profiles retain their settings; active trials retain their captured configuration.

## Legacy drafting

LoopDraft, adaptive and parallel drafting controls are hidden. Their Q8 backends and saved profile values remain supported. Selecting Lookup Drafting clears these incompatible modes; unrelated settings and defaults are unchanged.

## Lookup Drafting (Experimental)

Lookup Drafting finds exact token n-gram matches on the CPU in the prompt and current generation, then proposes their continuations. It uses no neural draft pass. Native CUDA verifies proposals with the target sampler at the selected **Dory loops** depth: fixed 1–4 or the depth chosen by Auto. Lookup Drafting also works with a one-loop target.

**Lookup batch (Experimental)** selects 1–4 token proposals, independently of target loops. Lookup works with Q8, **Q4 weights**, or **Shared Q4 lanes**. With Shared Q4, lookup adds candidates to the existing lane verifier; it does not load another model. The lookup batch limit is separate from the Shared **Max lookahead tokens** ceiling.

This option preserves the model, sampling settings and selected context. Repetition, accepted proposals and verification cost determine whether it helps a workload; larger batches do not guarantee a speedup.

## Q4 weights (Experimental)

In **Agent Config → Advanced → Runtime and cache**, enable **Q4 weights** for the same derived Q4 target used by Shared Q4 lanes. With Lookup Drafting off, this is plain Q4 decoding without draft proposals or speculative lane buffers. Enable Lookup Drafting separately if wanted. Context, target loops and sampling settings stay unchanged; no additional model download is needed.

This checkbox applies only to the Q8 source. For the direct Q4_K_M model, leave Shared Q4 and Lookup Drafting off for its plain baseline. To compare drafting overhead, keep the same source model and toggle drafting separately. Saved profiles and harness bundles retain the selected mode.

## Shared Q4 lanes (Experimental)

In **Agent Config → Advanced → Runtime and cache**, enable **Shared Q4 lanes**. **Max lanes** (2–4) and **Max lookahead tokens** (1–128) are ceilings. Actual batches start small, use only available continuations and shrink or pause when speculation costs too much. No matches means direct Q4 decoding; short matches are never padded. Start with ceilings of 2 lanes and 4 tokens.

Lanes share the selected Q4_K_M weights directly, or a Q4_0 bank derived from the selected Q8 model. Candidates are checked by that target at the selected **Dory loops** depth, including one loop. Only validated output is emitted. Derived Q4 changes Q8 precision; drafting does not turn it back into Q8.

The selected context is retained, including **98,304** and **128,000** tokens when memory permits. Above 16, the loader fits the lookahead ceiling to available GPU memory and batch capacity; startup status shows the loaded limit. Lane count, target loops, context and sampling stay unchanged. Wider lookahead needs more branch memory and is not guaranteed faster. If the required allocation cannot fit, loading fails clearly. Shared Q4 works alone or with Lookup Drafting; it cannot combine with legacy LoopDraft.

Proposals learn from accepted prefixes within the current request. Matching lane prefixes reuse projection work; frequently used batch shapes reuse CUDA graphs. Sampling returns small batches while retaining the target sampler and exact committed state. Wider ceilings still do not guarantee faster generation.

Developer diagnostics: start Pandora with `PANDORA_DORY_LANE_METRICS=1` to record compact batch-depth, lane-count, accepted-prefix and timing summaries in the worker log. Off by default; no prompts or generated text are recorded, and metrics are never inserted into reasoning context.

## Performance scope

The following are manual workload observations on **RTX 3060 12 GB / native Dory CUDA**, with **98,304-token configured context capacity** and Q8_0 KV storage. The context was not filled to 98K. Decode rates include generated reasoning tokens and exclude prefill, tool execution and startup. Outputs and continuation lengths differ; these are not controlled quality benchmarks or guaranteed speedups.

| Numerical target and mode | Target loops | Observed decode tokens/s |
| --- | ---: | --- |
| Q8 source → derived Q4_0; Shared Q4, 4 lanes, lookahead 4, Lookup off | 1 | **143.5** current first run; matched continuations **135.6**, **130.2**, with other continuations in the **130–141** range. Earlier observation: **143.9**. |
| Q8 source → derived Q4_0; Shared Q4, 4 lanes, lookahead 8, Lookup off | 1 | **142.7** first run; **134.6**, **129.9** continuations. |
| Direct Q4_K_M; Shared Q4, 4 lanes, lookahead 4, Lookup off | 1 | **105.9** after the K-quant optimizations; earlier **88.2** before them. |
| Direct Q4_K_M; Shared Q4, 4 lanes, lookahead 8, Lookup off | 1 | **106.6** after optimization. |
| Direct Q4_K_M; Shared Q4, 4 lanes, lookahead 8, Lookup batch 2 | 1 | **106.7** after optimization. |
| Q8 source → derived Q4_0; Shared Q4 | 4 | **59.4**, historical run. |
| True Q8_0; Lookup batch 4, Q4 controls off | 1 | **91.8**, older run with different output. |

Direct Q4_K_M at four loops has **not been remeasured after optimization**. The older v2.2.0 observation of roughly 70 tokens/s was true Q8 at one loop; it remains a historical result. Throughput alone does not establish answer quality or equivalence between loop depths or weight formats.

The latest derived-Q4 lookahead-4 and lookahead-8 runs had matching output token counts. Their small differences support keeping lookahead 4 as the starting point; they do not establish a universal ranking.

### Recommended speed preset

The measured speed configuration on RTX 3060 12 GB is **Q8 source → Strata · Dory CUDA → Shared Q4 on → Max lanes 4 → Max lookahead tokens 4 → fixed Dory loops 1 → Lookup Drafting off → Strata prompt reuse on**, with **98,304 context capacity** and the native engine's **Q8_0 KV**. Shared Q4 supplies the derived Q4 target without separately enabling Q4 weights.

On the first Dory selection, this speed preset applies when the Windows Dory CUDA runtime is available and a GPU is selected. The selected model source is retained, so direct Q4_K_M remains K-quant. Context is automatically set to 98,304 only for a selected NVIDIA GPU with at least 12 GiB of known VRAM; smaller or unknown devices keep the prior context. Existing saved Dory settings are preserved.

The **Recommended** button in **Advanced → Runtime and cache** applies the preset explicitly and requests 98,304 context, subject to runtime fit checks. The action is unavailable on unsupported platforms or CPU-only selections. Choose a smaller context if required. This is a speed starting point, not a claim of best answer quality on all hardware; VRAM, input length, sampling, concurrent applications and output shape all affect results.

### Repeat a short measurement

1. Cache the selected source in **Models**, choose **Strata · Dory CUDA** and your reasoning GPU, then save the settings. Confirm the loaded source, target precision, loop depth, lane/lookahead limits and context in runtime status or the worker health/log output.
2. Use the same prompt, sampling settings and output limit for each comparison. Record both configured context capacity and actual input/generated token counts. Test one and four loops separately.
3. Run a first response and two continuations. Record generation tokens divided by generation seconds, prefill separately, and whether prompt reuse was enabled. For cold-cache comparisons, restart the worker/app between runs; keep warm continuation results separate.
4. Change one control at a time. Compare direct Q4_K_M against its own plain baseline, and derived Q4_0 against its own plain baseline, before comparing source precision. Keep output examples for a separate quality review.

Optional lane diagnostics are described above; no benchmark framework is required.

## Hardware coverage

Default native builds include **sm_75, sm_80, sm_86, sm_89 and sm_120**, plus generic **compute_80 PTX**. This covers build targets for Turing, Ampere, Ada and consumer Blackwell; it is not a claim that each GPU has been tested. **Only the RTX 3060 12 GB has physical execution and numerical validation here. RTX 40- and 50-series cards have not been physically tested.**

Use an NVIDIA driver compatible with CUDA 12.9 and your GPU. CUDA's older minor-compatibility minimum does not guarantee that the driver can compile newer PTX; see NVIDIA's [CUDA 12.9 release notes](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-toolkit-release-notes/index.html) and [PTX compatibility limits](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html#application-considerations-for-minor-version-compatibility). See the [build and hardware details](../../tools/dory_strata/README.md#hardware-coverage) for target selection. Available VRAM still determines which context and lane settings fit.

[Qwen4 settings](Qwen4-Tuning.md) · [Limits and context](Limits-and-Context.md) · [ARC comparisons](ARC-Benchmarks.md#compare-runs)
