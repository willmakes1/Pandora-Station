# Pandora Station 2.3.0

- **[Dory drafting](Dory2-Engine.md):** experimental Lookup Drafting reuses exact token sequences; Shared Q4 lanes checks candidate continuations with one shared target. Fixed loop depth remains independent of thinking controls. Legacy drafting settings remain readable.
- **[Model precision](Dory2-Engine.md#model-precision):** choose direct stock-lineage Q4_K_M or derive Q4_0 locally from the cached Q8 source. A Q8 source with Shared Q4 enabled executes at Q4 precision. Native K-quant execution now shares activation preparation and uses lossless packing and exact small-batch verification.
- **[Recommended speed preset](Dory2-Engine.md#recommended-speed-preset):** one loop, four shared Q4 lanes and four-token lookahead reached 143.5 tokens/s in a manual RTX 3060 12 GB run, with later continuations at 130–141. First Dory setup uses this preset on the supported native GPU path; existing saved Dory settings are preserved. Automatic 98,304-token context requires a selected NVIDIA GPU with at least 12 GiB of known VRAM; smaller or unknown devices retain their prior context. This is capacity, not a filled-context benchmark or a quality ranking.
- **Hardware coverage:** native build targets include sm_75/80/86/89/120 plus compute_80 PTX. Physical validation is on RTX 3060 12 GB; RTX 40- and 50-series hardware has not been tested. Available VRAM determines which settings fit.

The application supports its existing Windows/WSL2 and macOS workflows. The custom Dory native engine is **Windows x64 / NVIDIA CUDA only**. Model downloads are separate. This release retains the v2.2.1 observer image-label correction with strict validation.

[Download v2.3.0](https://github.com/willmakes1/Pandora-Station/releases/tag/v2.3.0) · [Back up before upgrading](Agent-Profiles.md) · [Windows](Installation.md) · [macOS](macOS.md)

## Release history

[2.2.0 · Dory CUDA, visual reasoning and Trials](Release-v2.2.0.md) · [2.2.1 observer hotfix](https://github.com/willmakes1/Pandora-Station/releases/tag/v2.2.1)
