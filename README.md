# Pandora Station

Pandora Station is a desktop workspace for running AI agents on your own hardware. Ask **Harley**, the built-in agent, to write code, analyze a spreadsheet, or build a game. Follow the work as it happens and steer the project from the same window.

**[Download v2.0.0](https://github.com/willmakes1/Pandora-Station/releases/tag/v2.0.0)** · [Quick start](docs/guide/Getting-Started.md) · [Visual tour](docs/guide/Feature-Showcase.md) · [Wiki](https://github.com/willmakes1/Pandora-Station/wiki) · [What's new](docs/guide/Release-v2.0.0.md)

![Pandora Station’s main window with Harley, the prompt panel and the live activity stream](assets/docs/station.png)

Try asking Harley to *“Compare these two sales reports, chart the biggest changes, and flag anything you can’t explain.”* Attach the files in **Prompt**, then follow the tool calls in **Stream**.

## Get started

| Download | First step |
| --- | --- |
| [Windows x64 + WSL2](https://github.com/willmakes1/Pandora-Station/releases/download/v2.0.0/Pandora-Station-Windows-v2.0.0.zip) | Extract the entire ZIP and open `Pandora.cmd`. [Windows guide](docs/guide/Installation.md) |
| [macOS 13+ · Apple silicon or Intel](https://github.com/willmakes1/Pandora-Station/releases/download/v2.0.0/Pandora-Station-macOS-v2.0.0.zip) | Install native Python 3.12, then run `bash Pandora.command setup` in the extracted folder. [Mac guide](docs/guide/macOS.md) |
| [Source](https://github.com/willmakes1/Pandora-Station/releases/download/v2.0.0/Pandora-Station-Source-v2.0.0.zip) | [Run from source](docs/guide/Installation.md#run-from-source) or [explore the code](docs/guide/Agent-Guide.md). |

Open **Models → Setup** to review hardware recommendations and download sizes. Choose an installed model in **Agent Config**. Model weights are separate. Web access and autonomous activity start off.

**Harley** is the starter agent. Rename it in **Persona Lab** or create another profile under **Manage agents**. [Back up an existing agent](docs/guide/Agent-Profiles.md) before upgrading.

## From prompt to playable

![Mothlight in Visual Monitor. A tiny moth flies among lights and purple creatures under a starry sky. The counter shows one of twenty.](assets/docs/mothlight.png)

*HarleyQwen built **Mothlight** in Godot. Guide a moth through a night garden and collect 20 lights. This early playable build appears here as a screenshot. A fresh install starts with an empty workspace.*

Open **Code** to follow edits, read console output and run a saved build in the Linux workspace. **Monitor** lets you watch a supported app, take control or compare snapshots. [Set up the runtimes and try a game](docs/guide/Code-Workspace.md).

![Mothlight in Code with the Godot scene, script and symbol outline](assets/docs/code-workspace.png)

Prefer a ready-made example? Import [Orbit Garden](docs/guide/Orbit-Garden.md), an offline project you can change and run.

## Explore the workbench

- **[Kanban](docs/guide/Harness-Quickstart.md)** shows active tasks and the tools, prompts and checkpoints behind them. [See how the agent loop works](docs/guide/Home.md#how-the-pieces-fit).
- **[Workflows](docs/guide/Workflows.md)** support research, documents, spreadsheets and 3D design. Install the tools your project needs.
- **[Sharing](docs/guide/Sharing.md)** lets you pass along a workflow or a project. Review its files before sharing. Private agent backups include history.
- **[Connections](docs/guide/Connections.md)** controls browsing and email. Review permissions before granting access.

[Report a bug](https://github.com/willmakes1/Pandora-Station/issues) with your OS, model, runtime and steps to reproduce it. Remove private information from logs first.

Original code and documentation use [0BSD](LICENSE). Third-party software, models and assets retain their own terms, including PyQt's GPLv3 obligations for redistribution. [Licenses and notices](LICENSES/).

