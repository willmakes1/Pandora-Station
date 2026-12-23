# Pandora Station v2.0.0

Watch your agent work in the built-in Code workspace and try a running build in Visual Monitor. **Mothlight** is an early playable 2D game that HarleyQwen built during development.

![Mothlight running in Visual Monitor](../../assets/docs/mothlight.png)

## Downloads

| Package | Setup |
| --- | --- |
| [Windows x64 + WSL2](https://github.com/willmakes1/Pandora-Station/releases/download/v2.0.0/Pandora-Station-Windows-v2.0.0.zip) | Extract the ZIP and run `Pandora.cmd`. [Windows guide](Installation.md) |
| [macOS 13+ · Apple silicon or Intel](https://github.com/willmakes1/Pandora-Station/releases/download/v2.0.0/Pandora-Station-macOS-v2.0.0.zip) | Native Python 3.12 and `bash Pandora.command setup`. [Mac guide](macOS.md) |
| [Source](https://github.com/willmakes1/Pandora-Station/releases/download/v2.0.0/Pandora-Station-Source-v2.0.0.zip) | [Run from source](Installation.md#run-from-source) |

[Checksums and release files](https://github.com/willmakes1/Pandora-Station/releases/tag/v2.0.0) · [First session](Getting-Started.md)

A new installation starts with a clean agent. Choose your own local model. Mothlight appears in the documentation only. [Orbit Garden](Orbit-Garden.md) is an example project you can import.

## What's new

- **[Code](Code-Workspace.md)** follows file reads and writes. Inspect the console, review changes and run a saved revision.
- **[Visual Monitor](Code-Workspace.md#visual-monitor)** opens supported live previews and keeps a local history of captures. Take control to try a build yourself.
- **[Harness](Home.md#how-the-pieces-fit)** tracks saved observations and project revisions, checks tool arguments and can retry eligible rejected requests.
- **[Agent workspace](Using-Pandora.md)** gives the model stream a full column. Attachments share a menu and queued updates live beside conversation history in Memory.
- **[Workspace tools](Code-Workspace.md)** include OpenCV for image processing in newly provisioned Linux workspaces.

## Upgrading

[Export a private backup](Agent-Profiles.md) before changing installations. Close the app before setup and keep the existing data folder, workspace and model cache. An existing profile keeps its saved settings. Check **Code → Runtimes** for optional tools your older workspace may need.

## Release history

For a new installation, see the [current packages](Installation.md). The pages below describe older builds. Some controls and setup instructions have changed.

| Version | Reference |
| --- | --- |
| v1.2.1 | [Maintenance update to the 1.2 series](Release-v1.2.0.md#maintenance-update) |
| v1.2.0 | [Code workspace and sharing](Release-v1.2.0.md) |
| v1.1.0 | [Profiles and project management](Release-v1.1.0.md) |
| v1.0.0 | [Independent agents and backups](Release-v1.0.0.md) |
| v0.3.0 | [Hardware profiles and web access](Release-v0.3.0.md) |
| v0.2.1 | [Mac support](Release-v0.2.1.md) |
| v0.2.0 | Early public release |
| v0.2.0-preview.1 | 0.2 preview |
| v0.1.0-preview.1 | 0.1 preview |

[Guide home](Home.md) · [Agent profiles](Agent-Profiles.md) · [Visual tour](Feature-Showcase.md)
