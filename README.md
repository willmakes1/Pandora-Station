<div align="center">

# Pandora Station

**Local AI agents for coding, research and design**

[![Release v2.3.4](assets/docs/release.svg)](https://github.com/willmakes1/Pandora-Station/releases/tag/v2.3.4) [![Download for Windows with WSL2](assets/docs/windows.svg)](https://github.com/willmakes1/Pandora-Station/releases/download/v2.3.4/Pandora-Station-Windows-v2.3.4.zip) [![Download for macOS 13+](assets/docs/macos.svg)](https://github.com/willmakes1/Pandora-Station/releases/download/v2.3.4/Pandora-Station-macOS-v2.3.4.zip)

[Quick start](docs/guide/Getting-Started.md) · [Visual tour](docs/guide/Feature-Showcase.md) · [Wiki](https://github.com/willmakes1/Pandora-Station/wiki) · [What’s new](https://github.com/willmakes1/Pandora-Station/releases/tag/v2.3.4)

</div>

Give **HarleyQwen** a project, follow the tool calls and inspect the result as it runs. Your models, files and agent memory stay on your machine by default. [Web access and email](docs/guide/Connections.md) start off.

![Pandora Station with the prompt, agent and live activity stream](assets/docs/station.png)

## Get started

| Platform | First launch |
| --- | --- |
| [Windows x64 + WSL2](docs/guide/Installation.md) | Extract the Windows ZIP and open `Pandora.cmd`. |
| [macOS 13+ · Apple silicon and Intel](docs/guide/macOS.md) | Install native Python 3.12. In the extracted folder, run `bash Pandora.command setup`. |
| [Source ZIP](https://github.com/willmakes1/Pandora-Station/releases/download/v2.3.4/Pandora-Station-Source-v2.3.4.zip) | [Run from source](docs/guide/Installation.md#run-from-source) or [explore the code](docs/guide/Agent-Guide.md). |

Choose a local model in **Models → Setup**. Downloads are separate. Upgrading? [Back up your agent first](docs/guide/Agent-Profiles.md).

## From code to a playable game

HarleyQwen built **Mothlight** in Godot. Follow edits in [Code](docs/guide/Code-Workspace.md), check the console and launch a build with **Run/Play**.

![Mothlight in Code with the project tree, script and symbol outline](assets/docs/code-workspace.png)

Watch in **Visual Monitor** or take control and play. These images show a work in progress. For a hands-on example, import [Orbit Garden](docs/guide/Orbit-Garden.md).

![Mothlight running in Visual Monitor](assets/docs/mothlight.png)

## Build a workflow once and share it

Use [Kanban](docs/guide/Harness-Quickstart.md) to connect tools, review memory settings and adjust how your agent makes decisions. [Export a workflow or a project example](docs/guide/Sharing.md) for another user. Keep full agent backups private. They can contain conversations and files.

![Kanban workflow graph with the controls for the Reasoning step](assets/docs/harness.png)

## Run and compare local models

- **[Qwen4](docs/guide/Qwen4-Tuning.md)** · Run with llama.cpp or Strata. Optional experimental Qwen acceleration supports IQ4_XS on Windows CUDA.
- **[Dory 2.0](docs/guide/Dory2-Engine.md)** · Our Windows CUDA engine supports adjustable loop depth, prompt reuse, Lookup Drafting and Shared Q4 lanes.
- **[Fast controller · experimental](docs/guide/Fast-Controller.md)** · Delegate bounded tasks to a cached local model such as Liquid LFM2.5-350M. Disabled by default.
- **[ARC-AGI trials](docs/guide/ARC-Benchmarks.md)** · Compare settings, observations, actions and outcomes across runs.

<details>
<summary>View the trial setup</summary>

![Visual trials setup with model, observer and memory controls](assets/docs/arc-trials.png)

</details>

[Research and design](docs/guide/Workflows.md) · [Pair a second computer](docs/guide/Swarm.md) · [Report a bug](https://github.com/willmakes1/Pandora-Station/issues)

Original code and documentation use [0BSD](LICENSE). Third-party software, models and assets have [separate terms](LICENSES/), including PyQt’s GPLv3 redistribution requirements.
