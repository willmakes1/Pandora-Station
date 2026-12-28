# Set up and tune Qwen4

Use this guide for **Local GGUF models** in **Agent Config**. If you already use Qwen4, you can try the new controls with your installed model.

## Choose a download

In **Models → Setup**, check the version of Qwen4-35B-A3B you want. These are two ways to compress the same model. You only need one.

| Model | Weight files | When to choose it |
| --- | ---: | --- |
| **UD-IQ4_XS** | 32.037 GB | Optional smaller download. Select it explicitly. |
| **UD-Q4_K_M** | 35.185 GB | Keep this version if you want to compare settings against earlier runs. |

Setup includes the matching **vision projector** (0.899 GB) if missing. Both versions can reuse it and an identical verified second model file. These sizes describe files on disk. Running the model also needs memory for the context, images and runtime.

1. Review all checked downloads. Clear the other model if you only want one.
2. On Windows, **Prepare Strata locally** asks for a separate conversion. Allow another **25 GB per version** for Strata. Choose **No** if you plan to use native llama.cpp.
3. In **Agent Config → Basic**, set **Provider** to **Local GGUF models**. Click **Refresh models** and choose the installed version.
4. In **Advanced → Runtime and cache**, check **Runtime for selected model**. Save settings and send a short prompt before changing anything else.

Windows offers **llama.cpp** and **Strata** on supported hardware. Both versions share the runtime selection. Experimental RustingStrata is available only for UD-Q4_K_M. On [macOS](macOS.md), use a compatible native llama.cpp build with Metal or CPU.

## Optional Strata acceleration

On Windows with CUDA, choose **Qwen4 IQ4_XS** and **Strata**. In **Agent Config → Advanced → Runtime and cache**, use **Qwen4 MTP accelerator** to propose up to three tokens at a time, or try **Parallel engine · DFlash2 (experimental)**. DFlash2 takes precedence while enabled. Both require separate local model files. [Prepare the files](https://github.com/willmakes1/Pandora-Station/blob/v2.3.2/docs/QWEN4_STRATA_ACCELERATION.md) before enabling either option.

## Tune one setting at a time

Open **Agent Config → Advanced → Runtime and cache**. Save each change and repeat the same prompt. Launch settings take effect on the next model load. A larger batch can use more memory without increasing the context window.

| Runtime | Control | What to try |
| --- | --- | --- |
| Strata | **Prefill batch** | If a long prompt runs out of memory, lower the batch from 4,096 to 2,048 tokens. Prompt reuse has its own switch. |
| llama.cpp | **Prompt batch** and **Microbatch** | Both start at 256. Try a prompt batch of 512 for long inputs. Reduce the microbatch to lower peak memory. It must fit inside the prompt batch. |
| llama.cpp | **VRAM reserve** | Start with **Auto**. Raise the reserve to leave more GPU memory for other work during automatic fitting. |
| llama.cpp | **Qwen4 MTP accelerator** | Optional experimental decoding with a separate 2.007 GB draft model. Start with **MTP depth** 1. Larger drafts take more work to check. |

With **Windows CUDA** and llama.cpp, leave **CPU expert layers** on **Auto** for automatic fitting. Choosing a layer count puts those layers’ expert weights in system memory and disables automatic fitting and VRAM reserve. **MoE expert cache** uses GPU memory for frequently used experts. It starts off. When enabled, **CPU share of misses** sets the fraction handled by the CPU once the cache fills.

For image input on supported Windows hardware, **Advanced → Devices → Vision device** can move image processing to the CPU or a second GPU. Pandora remembers this choice separately for each version across Strata and native llama.cpp.

## Choose reasoning effort

In **Agent Config → Basic → Reasoning model**, choose a **Reasoning level**, then an **Effort mode**.

- **User setting only** keeps your chosen level for reasoning passes, including an extra pass requested during a visual trial.
- **Auto switching** allows a separate **Routine level** for eligible lookups, confirmations and follow-ups. Try **HIGH** for the main level and **LOW** for routine work.

Main **OFF** takes priority in both modes. Routine **OFF** only skips thinking on eligible steps. [Token ceilings and separate review rules](Limits-Reference.md#thinking-and-generation) still apply. Click **Save settings** before starting a [new ARC batch](ARC-Benchmarks.md#compare-runs).

[Model setup](Installation.md) · [Dory 2.0](Dory2-Engine.md) · [Limits and context](Limits-and-Context.md) · [Harness controls](Harness-Quickstart.md#inspect-model-settings)
