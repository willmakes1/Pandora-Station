# Pandora Station 2.2.0

- **[Dory 2.0 CUDA](Dory2-Engine.md):** Windows/NVIDIA runtime with INT8 KV storage, exact-prefix cache reuse and configurable loop depth. **LoopDraft is experimental.** The Windows installer includes runtime binaries; model weights remain separate.
- **[Visual reasoning](ARC-Benchmarks.md):** paired observer comparisons and compact, source-linked note continuity. Schema, reference and action checks remain enforced.
- **[Trials](ARC-Benchmarks.md#set-up-and-watch-a-run):** smaller status strip, scrollable setup and clearer output labels. The stream distinguishes **Gen**, **Think** and system messages.
- **[Portable agents and workflows](Sharing.md):** import/export regression checks and fresh-install privacy checks. New profiles start with web, email and external knowledge access disabled.

**Observed ~70 tokens/s:** Dory 2.0 Q8_0, **one target loop**, RTX 3060 12 GB; decoding only, excluding prefill and tools. This is not a four-loop or LoopDraft benchmark. [Conditions and limitations](Dory2-Engine.md#performance-scope).

The desktop supports **Windows/WSL2 and macOS 13+**. The custom Dory CUDA backend is Windows-only; its macOS/Linux support is TBD.

[Download v2.2.0](https://github.com/willmakes1/Pandora-Station/releases/tag/v2.2.0) · [Back up before upgrading](Agent-Profiles.md) · [Windows](Installation.md) · [macOS](macOS.md)

## Release history

[2.1.0 · Qwen tuning and effort modes](Release-v2.1.0.md) · [2.0.1 · Swarm preview and fixes](Release-v2.0.1.md) · [2.0.0 · Code and Visual Monitor](Release-v2.0.0.md)
