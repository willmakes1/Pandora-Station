<div align="center">

# Pandora Station

**A desktop workbench for local AI agents.**

[![Release v2.0.1](assets/docs/release.svg)](https://github.com/willmakes1/Pandora-Station/releases/tag/v2.0.1) [![Download for Windows and WSL2](assets/docs/windows.svg)](https://github.com/willmakes1/Pandora-Station/releases/download/v2.0.1/Pandora-Station-Windows-v2.0.1.zip) [![Download for macOS 13 and later](assets/docs/macos.svg)](https://github.com/willmakes1/Pandora-Station/releases/download/v2.0.1/Pandora-Station-macOS-v2.0.1.zip)

[Quick start](docs/guide/Getting-Started.md) · [Visual tour](docs/guide/Feature-Showcase.md) · [Wiki](https://github.com/willmakes1/Pandora-Station/wiki) · [What's new](docs/guide/Release-v2.0.1.md)

</div>

Ask **Harley**, the built-in agent, to build a game, compare two spreadsheets or turn notes into a report. Watch the files change, inspect tool calls and steer the work as it happens.

**Local by default.** Your model runs on your hardware. Pandora Station stores memory and project files locally. [Web access and email](docs/guide/Connections.md) are off until you enable them separately.

![Pandora Station’s main window with Harley, the prompt panel and the live activity stream](assets/docs/station.png)

**New in [v2.0.1](docs/guide/Release-v2.0.1.md)** · [Pair a second computer](docs/guide/Swarm.md) and ask both agents to review the same brief. Compare their answers in **Team**.

## Get started

| Download | First step |
| --- | --- |
| [Windows x64 + WSL2](https://github.com/willmakes1/Pandora-Station/releases/download/v2.0.1/Pandora-Station-Windows-v2.0.1.zip) | Extract the entire ZIP and open `Pandora.cmd`. [Windows guide](docs/guide/Installation.md) |
| [macOS 13+ · Apple silicon or Intel](https://github.com/willmakes1/Pandora-Station/releases/download/v2.0.1/Pandora-Station-macOS-v2.0.1.zip) | Install native Python 3.12, then run `bash Pandora.command setup` in the extracted folder. [Mac guide](docs/guide/macOS.md) |
| [Source](https://github.com/willmakes1/Pandora-Station/releases/download/v2.0.1/Pandora-Station-Source-v2.0.1.zip) | [Run from source](docs/guide/Installation.md#run-from-source) or [explore the code](docs/guide/Agent-Guide.md). |

Open **Models → Setup** to see what fits your hardware. Review the download size, then choose your installed model in **Agent Config**.

You can rename Harley in **Persona Lab** or create another profile in **Manage agents**. Upgrading? [Back up your agent first](docs/guide/Agent-Profiles.md).

## Inside the agent

Open [Kanban](docs/guide/Harness-Quickstart.md) to see how Harley uses tools. Follow the **Core map** from working memory through reasoning to execution. Select a step to inspect its settings, or build your own workflow and connect the steps yourself.

![Kanban’s node editor with the Reasoning step selected and its controls on the right](assets/docs/harness.png)

### What would you like to share?

| Goal | What to export |
| --- | --- |
| Let a teammate run your process on their own data | A [Harness](docs/guide/Sharing.md) with selected workflows, prompts, skills and settings. |
| Give them a working example | A [Project Example](docs/guide/Sharing.md) with the workflow, scripts and files you choose. Review the files before sharing. |
| Move your agent to another computer | A [full agent backup](docs/guide/Agent-Profiles.md) from **Manage agents**. Keep it private. It’s unencrypted and can include conversations, memory and project files. |

## Mothlight · From code to a playable game

HarleyQwen built **Mothlight** in Godot. In **Code**, you can follow the edits, read the console and run the project. Look for `GOAL_MOTES = 20` in the script.

![Mothlight in Code with the Godot scene, script and symbol outline](assets/docs/code-workspace.png)

Now look at the counter in the top left. The moth has collected its first light. **Visual Monitor** lets you watch the running game, take control or go back through earlier frames.

![Mothlight in Visual Monitor. A tiny moth flies among lights and purple creatures under a starry sky. The counter shows one of twenty.](assets/docs/mothlight.png)

These screenshots show a real project in progress. Your workspace starts empty. [Set up the coding tools](docs/guide/Code-Workspace.md) or import [Orbit Garden](docs/guide/Orbit-Garden.md) for an offline example you can run and change.

## Did the change help? Try ARC-AGI

Use the built-in [ARC-AGI trials](docs/guide/ARC-Benchmarks.md) to test a change to your agent. Run a baseline, change one setting in Kanban’s **Visual trials** workflow, then start a fresh batch with the same games and memory policy. Compare levels completed, moves and time. Technical errors are tracked separately.

In a [self-improvement workflow](docs/guide/Improve.md), Harley can use `benchmark_report` to compare saved metrics and settings without seeing game notes or solutions. The report is read-only. You decide which changes to keep.

<details>
<summary>See the Trials setup</summary>

![ARC-AGI trial setup with demonstration data](assets/docs/arc-trials.png)

</details>

## Explore more

[How the agent loop works](docs/guide/Home.md#how-the-pieces-fit) · [Research, documents and 3D design](docs/guide/Workflows.md) · [Project examples](docs/guide/Project-Examples.md)

[Report a bug](https://github.com/willmakes1/Pandora-Station/issues) with your OS, model, runtime and steps to reproduce it. Remove private information from logs first.

Original code and documentation use [0BSD](LICENSE). Third-party software, models and assets retain their own terms, including PyQt's GPLv3 obligations for redistribution. [Licenses and notices](LICENSES/).

