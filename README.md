<div align="center">

# Pandora Station

**A desktop workbench for local AI agents.**

**[Release v2.2.1](https://github.com/willmakes1/Pandora-Station/releases/tag/v2.2.1)** · **[Windows + WSL2](https://github.com/willmakes1/Pandora-Station/releases/download/v2.2.1/Pandora-Station-Windows-v2.2.1.zip)** · **[macOS](https://github.com/willmakes1/Pandora-Station/releases/download/v2.2.1/Pandora-Station-macOS-v2.2.1.zip)**

[Quick start](docs/guide/Getting-Started.md) · [Visual tour](docs/guide/Feature-Showcase.md) · [Wiki](https://github.com/willmakes1/Pandora-Station/wiki) · [What's new](docs/guide/Release-v2.2.0.md)

</div>

Pandora Station combines local inference, persistent memory, a tool-enabled sandbox and editable workflows. Use **HarleyQwen**, the default agent, or configure your own profile for coding, research, documents and design. Inspect files, tool calls and live previews while the agent works.

**Local by default.** Your model runs on your hardware. Pandora Station stores memory and project files locally. [Web access and email](docs/guide/Connections.md) are off until you enable them separately.

![Pandora Station’s main window with Harley, the prompt panel and the live activity stream](assets/docs/station.png)

<sub>[Open full-size image](assets/docs/station.png)</sub>

**v2.2.1 hotfix:** One correction attempt for inconsistent observer image labels, with strict validation retained.

**v2.2.0** adds the [Dory 2.0 CUDA engine](docs/guide/Dory2-Engine.md), experimental LoopDraft, paired visual observations and a compact Trials interface. [Release notes](docs/guide/Release-v2.2.0.md).

## Dory 2.0 on CUDA

Custom **Windows x64 / NVIDIA CUDA** inference for Dory's looped architecture: GPU execution and sampling, INT8 KV storage, exact-prefix prompt reuse and configurable target depth. **LoopDraft (Experimental)** with Fixed 3 proposes three consecutive tokens at one loop, then verifies them in one batch at the selected target depth. macOS and Linux support for this engine is TBD.

**Observed ~70 tokens/s** decoding on an **RTX 3060 12 GB**, with Dory 2.0 Q8_0 at **one target loop**; excludes prefill and tools. [Measurement conditions and settings](docs/guide/Dory2-Engine.md).

## Get started

| Download | First step |
| --- | --- |
| [Windows x64 + WSL2](https://github.com/willmakes1/Pandora-Station/releases/download/v2.2.1/Pandora-Station-Windows-v2.2.1.zip) | Extract the entire ZIP and open `Pandora.cmd`. [Windows guide](docs/guide/Installation.md) |
| [macOS 13+ · Apple silicon or Intel](https://github.com/willmakes1/Pandora-Station/releases/download/v2.2.1/Pandora-Station-macOS-v2.2.1.zip) | Install native Python 3.12, then run `bash Pandora.command setup` in the extracted folder. [Mac guide](docs/guide/macOS.md) |
| [Source](https://github.com/willmakes1/Pandora-Station/releases/download/v2.2.1/Pandora-Station-Source-v2.2.1.zip) | [Run from source](docs/guide/Installation.md#run-from-source) or [explore the code](docs/guide/Agent-Guide.md). |

Open **Models → Setup** to review hardware recommendations and download sizes. Choose your installed model in **Agent Config**. Upgrading? [Back up your agent first](docs/guide/Agent-Profiles.md).

## Editable Harness and portable workflows

[Kanban](docs/guide/Harness-Quickstart.md) combines the task board with a **Core map** of memory, reasoning and execution. Inspect built-in settings or connect registered operations into reusable workflows.

![Kanban’s node editor with the Reasoning step selected and its controls on the right](assets/docs/harness.png)

<sub>[Open full-size image](assets/docs/harness.png)</sub>

[Export a Harness](docs/guide/Sharing.md) to share workflows, prompts and tuning. A **Project Example** can include files and scripts. Keep full agent backups private. They’re unencrypted and can include conversations, memory and project files.

## Code workspace and live previews

HarleyQwen built **Mothlight**, a playable Godot project. **Code** provides the file tree, editor, console and Run/Play controls for following development.

![Mothlight in Code with the Godot scene, script and symbol outline](assets/docs/code-workspace.png)

<sub>[Open full-size image](assets/docs/code-workspace.png)</sub>

**Visual Monitor** displays the running application, supports manual control and retains captured frames for review.

![Mothlight in Visual Monitor. A tiny moth flies among lights and purple creatures under a starry sky. The counter shows one of twenty.](assets/docs/mothlight.png)

<sub>[Open full-size image](assets/docs/mothlight.png)</sub>

These screenshots show a real project in progress. Your workspace starts empty. [Set up the coding tools](docs/guide/Code-Workspace.md) or import [Orbit Garden](docs/guide/Orbit-Garden.md) for an offline example you can run and change.

## Built-in ARC-AGI trials

[ARC-AGI trials](docs/guide/ARC-Benchmarks.md#compare-runs) record model settings, memory policy, observations, actions and outcomes. Compare runs under the same protocol; technical failures are tracked separately from game progress. [Reasoning effort](docs/guide/Qwen4-Tuning.md#choose-reasoning-effort) can remain fixed or vary for eligible routine steps.

<details>
<summary>See the Trials setup</summary>

![ARC-AGI trial setup with demonstration data](assets/docs/arc-trials.png)

<sub>[Open full-size image](assets/docs/arc-trials.png)</sub>

</details>

## Explore more

[How the agent loop works](docs/guide/Home.md#how-the-pieces-fit) · [Research, documents and 3D design](docs/guide/Workflows.md) · [Project examples](docs/guide/Project-Examples.md) · [Pair a second computer](docs/guide/Swarm.md)

[Report a bug](https://github.com/willmakes1/Pandora-Station/issues) with your OS, model, runtime and steps to reproduce it. Remove private information from logs first.

Original code and documentation use [0BSD](LICENSE). Third-party software, models and assets retain their own terms, including PyQt's GPLv3 obligations for redistribution. [Licenses and notices](LICENSES/).

