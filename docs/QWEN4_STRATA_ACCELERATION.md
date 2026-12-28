# Qwen4 on Strata

Select **Qwen4 35B A3B IQ4_XS** and **Strata** in Agent Config. Under **Advanced**, **Qwen4 MTP accelerator** lets the local draft layer propose 1–3 tokens. A depth of 2 verifies the current position and up to two proposals in a single target pass. The full Qwen4 model checks each proposal. The optional multilingual vocabulary only narrows the draft projection. The host still validates the result.

Strata MTP defaults to off. It uses around 1 GiB of additional GPU memory. Turning it off restores ordinary Strata lookup drafting. The llama.cpp switch is independent. The two engines share the depth control.

## Prepare once

With the pinned Strata runtime, Qwen4 model, projector and Q8_0 MTP sidecar already cached, run `python scripts/prepare_strata_mtp.py` from the project root. This verifies and converts the sidecar locally. The native Q8_0 expert data is preserved. Imported settings still need local weights and the prepared pack.

## Parallel engine · DFlash2 (experimental)

On Windows with CUDA, select **Qwen4 35B A3B IQ4_XS** and **Strata**. Go to **Agent Config → Advanced → Runtime and cache**, enable **Parallel engine · DFlash2 (experimental)** and click **Save settings**. In **Trials → Set up**, select the same model and **Use app settings**, then start a new batch. Look for **DFlash2 active** at startup. Clear the checkbox and save to restore the previous MTP and expert helper preferences.

Start with one reasoning GPU. On the measured system the RTX 3060 handled reasoning and the GTX 1660 handled vision. Use 98,304 context, INT8 KV, 4,096 prefill, 8 CPU workers, 12 batch threads and prompt caching. Keep effort and sampling fixed when comparing engines.

The local drafter proposes up to five tokens alongside the current position. A 0.35 confidence cutoff can shorten the batch. Matching previous text can extend it by up to two tokens. Qwen4 verifies the proposals together. On eligible ranked-cache systems this also enables batched draft projection and fused processing. MTP and the secondary expert helper stay inactive while DFlash2 is selected.

### Prepare DFlash2 once on a new machine

Keep the standard verified Strata runtime, draft vocabulary, target and projector. Extract `strata-q4-lite-0.1.84-windows-x86_64-cuda-cuda12.tar.gz` from [Strata v0.2.34](https://github.com/Niko1221/Strata/releases/tag/v0.2.34). Save the [pinned Qwen4 DFlash2 snapshot](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8) locally. Run from the project root using the Pandora Python environment.

```powershell
python scripts/prepare_strata_parallel.py --component "path/to/extracted/strata-q4-lite" --source "path/to/DFlash2-snapshot"
```

The component folder must contain `engine-component.json`. If you already have the verified converted pack, replace `--source` and its argument with `--pack "path/to/qwen4-dflash2.pack"`. Preparation and inference run locally. Imported settings do not include weights.

## Local comparison

Windows, RTX 3060 12 GB for reasoning, GTX 1660 for the visual encoder, 98,304 context, INT8 KV, 4,096 prefill and 1,024 image tokens. The [GTX 16 reader](../native/strata_gtx_vision/README.md) is optional.

| Configuration | Generated tokens/s | Accepted proposals | Fresh visual request, mean |
|---|---:|---:|---:|
| Original lookup + stock reader | 69.9 | 39 / 93 | 16.33 s |
| MTP depth 1 + updated reader | 88.7 | 811 / 936 | 7.13 s |
| MTP depth 2 + updated reader | 91.5 | 941 / 1,164 | 7.07 s |

Throughput uses total generated tokens divided by generation time on the same three writing and code requests. Each had thinking disabled and a 680-token sample cap. Two responses per configuration reached the cap. Timing excludes startup and prompt processing. Lookup and MTP propose different numbers of tokens.

Visual timing includes encoding, prompt processing, generation and validation for two distinct synthetic classification images after startup. Both decisions passed in each configuration. A separate High reasoning check reused a previous image and is excluded. These small samples measure speed. They do not establish a reasoning score or predict completion time for a whole task.

## Single-decision check

The first isolated local practice decision ran at 89.6 tokens/s and failed the alias format check. After clarifying declaration and reference syntax, a fresh decision with High reasoning and depth 2 passed validation and submitted one action. It generated 3,664 tokens in 40.44 seconds (90.6 tokens/s), with 1,741 of 2,179 proposals accepted. Total time was 118.12 seconds including a 71.13-second worker load. A single successful retry cannot establish reliability or a level completion rate.

## Follow-up on single-stream speed

The completed local run logged 150 measured decisions, counting each distinct decision once even when it executed several actions. Qwen generated 1,713,459 tokens in 19,356.6 seconds (88.52 tokens/s) and accepted 842,244 of 1,078,120 proposals (78.1%). Prompt evaluation took 1,000.4 seconds. Eliminating all of that time would save about 5% of combined prompt and generation time.

79 decisions were rejected. The rejected attempts accounted for about 2 hours 42 minutes of inference. The compact contract now distinguishes creation from revision and marks prediction eligibility in feedback. Validation is unchanged. Only a new trial can establish whether this reduces retries.

### Same inputs on a 12 GB RTX 3060

These are short, sampled comparisons. The short column combines the three requests above. The long column measures generation after a fresh 14,707-token input. The prefill column measures reading that input separately. Model, quantization, context ceiling and vision placement stayed fixed. Both synthetic visual decisions passed for each row.

| Local test | Short tokens/s | Long tokens/s | Prefill seconds |
|---|---:|---:|---:|
| Strata 0.1.74, MTP depth 2 | 92.3 | 90.8 | 8.95 |
| Same engine with elastic KV | 93.3 | 96.1 | 8.87 |
| Installed 0.1.74 with ranked cache, graph priorities and elastic KV | 92.5 | 94.9 | 8.86 |
| Strata 0.1.84, ranked cache, graph priorities, elastic KV, MTP depth 2 | 96.7 | 96.1 | 7.30 |
| Same 0.1.84 configuration with DFlash2 replacing MTP | 95.0 | 103.6 | 7.36 |
| Installed parallel profile with DFlash2 and lookup chaining | 96.1 | 103.1 | 7.38 |

The installed parallel profile reached 125.0 generated tokens/s on two High reasoning questions. One answer included extra explanation. Both synthetic image decisions passed validation. Lookup contributed 6 accepted tokens from 24 extra proposals across eight requests. This sample shows little benefit from chaining alone. It does not measure full trial performance.

The GTX 1660 also ran a separate helper test with 1,392 extra expert slots alongside vision. Strata 0.1.74 with MTP, ranking and graph priorities averaged 50.9 tokens/s on the short set and 54.0 after the long input. It reported 13.27 seconds waiting for helper results across the three short requests. The multi-GPU path has a fixed cache and a different host memory policy. This comparison measures the whole configuration. Other interconnects and cards can behave differently. Helper selection remains manual.

Both High visual replies in that helper-only comparison failed JSON parsing. The encoder stayed live, and validation rejected both responses. Two samples cannot establish whether helper placement affected formatting. The installed single-reasoning-GPU profile passed the same two checks.

The newer executable needs Strata's `strata-q4-lite` component. Both families call their executable `strata.exe`. Check `--geometry` for `q4_lite` before benchmarking. The parallel probe used the [Qwen4 DFlash2 weights](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), block-input taps, a six-position setting and 0.35 confidence. No external inference service was involved.

On two additional synthetic High reasoning questions at temperature 0.99, top-p 0.95 and top-k 20, aggregate generation was 101.3 tokens/s on the control, 105.4 on the installed ranked profile and 128.1 on the parallel probe. Each ended with both expected numbers but gave extra explanation despite a single-integer instruction. Both the ranked and parallel runs passed two High structured image decisions and two retrieval checks at 70,459 tokens. The second retrieval reused 66,555 tokens. These tiny samples provide no evidence of improved reasoning quality, and small differences could be sampling noise.

### Why wider verification has diminishing returns

On the measured workload, the target committed about 1.97 tokens per pass. At that rate 560 tokens/s needs 284 target passes per second. A simple streaming estimate using the logged dense projections (1,500.66 MiB) and output head (417,177,600 bytes) gives about 566 GB/s if each is read once per pass. That already exceeds [the 3060's 360 GB/s peak](https://www.nvidia.com/en-us/geforce/news/game-on-you-asked-we-answered-qa/), before expert, attention and draft traffic. The estimate describes this workload and assumes one read of each weight. Actual traffic depends on caching and kernel choice.

More useful output per weight read is key. [HybridSpec](https://arxiv.org/abs/2611.04055) analyzes why widening verification can increase work on hybrid mixture-of-experts models. The [Qwen4 single-H100 study](https://arxiv.org/abs/2612.17856) distinguishes the latency one user sees from throughput across concurrent users. [Betelgeuse's RTX 3060 results](https://github.com/Betelgeuse-AI/Betelgeuse/blob/main/docs/benchmarks.md) separate adaptive IQ4_XS generation from batched coding. These are different workloads and runtime builds.

### Opt-in expert residency

The standard Strata worker recognizes a verified [Qwen4 expert ranking](https://github.com/Niko1221/Strata/blob/v0.2.34/terminal/data/qwen4_strp_ranks.bin) at `user_data/runtime/alternative/strata/qwen4_strp_ranks.bin`. The file contains placement statistics. It has no model parameters, instructions or user history. Pandora checks its size and SHA-256 before selecting it. Move the file out of that directory before launching to return to the original placement.

The profile applies only to IQ4_XS on a compute capability 8.6 device with 10–16 GiB, context above 32,768, no expert helper and no vision reservation on the primary. Other installations retain the original launch path. A separate vision card is optional. The worker requests CUDA graph priorities and starts with KV storage for 32,768 tokens. As context grows, attention state can reclaim space occupied by lower-priority experts. The maximum context, target weights, selected expert count, sampling policy and VRAM reserve stay unchanged. CPU and GPU kernels can differ in rounding.

With the 98,304 limit, the local cache went from 2,932 to 3,358 resident layer/expert pairs out of 10,240. During the 70,459-token check it returned 272 slots to expand KV capacity to 73,728. Every one of the 40 layers already uses IQ4_XS gate/up and Q4_K down expert matrices. Their combined size is 16.25 GiB. Keeping the entire expert bank in 12 GiB with the same quantization is infeasible. Requantizing the higher-precision nonexpert projections and head would require separate quality evaluation.
