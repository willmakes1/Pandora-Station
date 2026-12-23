<div align="center">

# Pandora Station

**A desktop workbench for local AI agents.**

[![Release v2.1.0](assets/docs/release.svg)](https://github.com/willmakes1/Pandora-Station/releases/tag/v2.1.0) [![Download for Windows and WSL2](assets/docs/windows.svg)](https://github.com/willmakes1/Pandora-Station/releases/download/v2.1.0/Pandora-Station-Windows-v2.1.0.zip) [![Download for macOS 13 and later](assets/docs/macos.svg)](https://github.com/willmakes1/Pandora-Station/releases/download/v2.1.0/Pandora-Station-macOS-v2.1.0.zip)

[Quick start](docs/guide/Getting-Started.md) · [Visual tour](docs/guide/Feature-Showcase.md) · [Wiki](https://github.com/willmakes1/Pandora-Station/wiki) · [What's new](docs/guide/Release-v2.1.0.md)

</div>

Ask **Harley**, the built-in agent, to build a game, compare two spreadsheets or turn notes into a report. Watch the files change, inspect tool calls and steer the work as it happens.

**Local by default.** Your model runs on your hardware. Pandora Station stores memory and project files locally. [Web access and email](docs/guide/Connections.md) are off until you enable them separately.

![Pandora Station’s main window with Harley, the prompt panel and the live activity stream](assets/docs/station.png)

**New in [v2.1.0](docs/guide/Release-v2.1.0.md)** · Try the smaller [Qwen4 UD-IQ4_XS](docs/guide/Qwen4-Tuning.md) download or tune your existing model. Keep one reasoning level or let Harley use less effort for routine steps.

## Get started

| Download | First step |
| --- | --- |
| [Windows x64 + WSL2](https://github.com/willmakes1/Pandora-Station/releases/download/v2.1.0/Pandora-Station-Windows-v2.1.0.zip) | Extract the entire ZIP and open `Pandora.cmd`. [Windows guide](docs/guide/Installation.md) |
| [macOS 13+ · Apple silicon or Intel](https://github.com/willmakes1/Pandora-Station/releases/download/v2.1.0/Pandora-Station-macOS-v2.1.0.zip) | Install native Python 3.12, then run `bash Pandora.command setup` in the extracted folder. [Mac guide](docs/guide/macOS.md) |
| [Source](https://github.com/willmakes1/Pandora-Station/releases/download/v2.1.0/Pandora-Station-Source-v2.1.0.zip) | [Run from source](docs/guide/Installation.md#run-from-source) or [explore the code](docs/guide/Agent-Guide.md). |

Open **Models → Setup** to review hardware recommendations and download sizes. Choose your installed model in **Agent Config**. Upgrading? [Back up your agent first](docs/guide/Agent-Profiles.md).

## Inside the agent

Open [Kanban](docs/guide/Harness-Quickstart.md) and follow the **Core map** from working memory through reasoning to execution. Select a step to inspect its settings, or build a reusable workflow.

![Kanban’s node editor with the Reasoning step selected and its controls on the right](assets/docs/harness.png)

[Export a Harness](docs/guide/Sharing.md) to share workflows, prompts and tuning. A **Project Example** can include files and scripts. Keep full agent backups private. They’re unencrypted and can include conversations, memory and project files.

## Mothlight · From code to a playable game

HarleyQwen built **Mothlight** in Godot. In **Code**, you can follow the edits, read the console and run the project. Look for `GOAL_MOTES = 20` in the script.

![Mothlight in Code with the Godot scene, script and symbol outline](assets/docs/code-workspace.png)

Now look at the counter in the top left. The moth has collected its first light. **Visual Monitor** lets you watch the running game, take control or go back through earlier frames.

![Mothlight in Visual Monitor. A tiny moth flies among lights and purple creatures under a starry sky. The counter shows one of twenty.](assets/docs/mothlight.png)

These screenshots show a real project in progress. Your workspace starts empty. [Set up the coding tools](docs/guide/Code-Workspace.md) or import [Orbit Garden](docs/guide/Orbit-Garden.md) for an offline example you can run and change.

## Did the change help? Try ARC-AGI

Run a local [ARC-AGI trial](docs/guide/ARC-Benchmarks.md#compare-runs) with **User setting only**. Switch [Effort mode](docs/guide/Qwen4-Tuning.md#choose-reasoning-effort) to **Auto switching** and start a new batch with the same games and memory policy. Compare levels completed, moves per decision and inference time. Technical errors are tracked separately.

<details>
<summary>See the Trials setup</summary>

![ARC-AGI trial setup with demonstration data](assets/docs/arc-trials.png)

</details>

## Explore more

[How the agent loop works](docs/guide/Home.md#how-the-pieces-fit) · [Research, documents and 3D design](docs/guide/Workflows.md) · [Project examples](docs/guide/Project-Examples.md) · [Pair a second computer](docs/guide/Swarm.md)

[Report a bug](https://github.com/willmakes1/Pandora-Station/issues) with your OS, model, runtime and steps to reproduce it. Remove private information from logs first.

Original code and documentation use [0BSD](LICENSE). Third-party software, models and assets retain their own terms, including PyQt's GPLv3 obligations for redistribution. [Licenses and notices](LICENSES/).

