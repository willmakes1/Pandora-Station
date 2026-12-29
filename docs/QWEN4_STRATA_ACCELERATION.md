# Qwen4 on Strata

Choose **Qwen4 35B A3B IQ4_XS** and **Strata** in Agent Config. Standard Strata remains available. The optional acceleration path requires additional local components and currently supports **Windows x64 / NVIDIA CUDA sm86**.

## Enable Qwen acceleration

1. Prepare the standard verified Strata runtime, target model and vision projector through the normal model setup.
2. Prepare the DFlash2 component and draft pack below. Install the optional reviewed [acceleration core](../native/strata_lanes/README.md) if available for your hardware.
3. Open **Agent Config → Advanced → Runtime and cache**, enable **Qwen acceleration (experimental)** and save. Start a new worker or trial using **Use app settings**.

The option selects the latest verified compatible core and locally prepared drafter. If optional acceleration artifacts are absent, Pandora uses standard Strata. Changed installed bytes fail verification. No model downloads occur during inference. Target weights, context limit and sampling settings remain unchanged.

Start with one reasoning GPU and leave **Coordinated prefetch (experimental)** off. That separate control enables bounded CPU expert warming and eligible greedy verifier scheduling. More speculation does not guarantee higher speed; memory traffic, acceptance and context length affect the result.

Qwen validates proposed tokens before committing them. The current path uses ordinary DFlash2 with bounded lookup extensions and eligible core optimizations. Former Shared Lanes version/budget controls are no longer GUI options; old preferences do not select those paths. MTP and the secondary expert helper remain inactive while DFlash2 is selected.

## Prepare DFlash2 once

Keep the standard verified Strata runtime, draft vocabulary, target and projector. Extract `strata-q4-lite-0.1.84-windows-x86_64-cuda-cuda12.tar.gz` from [Strata v0.2.34](https://github.com/Niko1221/Strata/releases/tag/v0.2.34). Save the [pinned Qwen4 DFlash2 snapshot](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8) locally. From the project root, using Pandora's Python environment:

```powershell
python scripts/prepare_strata_parallel.py --component "path/to/extracted/strata-q4-lite" --source "path/to/DFlash2-snapshot"
```

The component folder must contain `engine-component.json`. If you already have the verified converted pack, replace `--source` and its argument with `--pack "path/to/qwen4-dflash2.pack"`. Preparation and inference run locally. Imported settings do not include weights.

## Optional agent-trained drafter

The core can use [Dari's agent-trained Qwen4 drafter](https://huggingface.co/dari-ai/Qwen4-35B-A3B-DFlash2-Agent/tree/3c4b6387b3e90fd0bf0cf4b1fbb0a6ae4d26d8f9). Cache that snapshot's `model.safetensors` and `config.json`, then run:

```powershell
python scripts/prepare_strata_parallel.py --agent-draft --source "path/to/Dari-snapshot"
```

This verifies source hashes, converts locally and installs `user_data/models/qwen4-dflash2-agent/draft.pack`. It is selected only after preparation. The original drafter remains available; removing the optional pack restores it. Changed bytes fail verification. The target still validates every proposed continuation.

## Build and portability

The [current core source patch and build instructions](../native/strata_lanes/README.md) are included for local builds. Installation requires an executable matching the reviewed size and SHA-256; an independently compiled artifact is not automatically trusted. Unsupported platforms use their standard compatible runtime. The custom core has no supported macOS or Linux backend.

Vision uses the selected model/projector and device settings. The optional [GTX 16 reader](../native/strata_gtx_vision/README.md) is a separate component. Leave GPU memory for both the reasoner and any observer or fast controller you enable.

[Qwen settings](guide/Qwen4-Tuning.md) · [Model setup](guide/Installation.md)
