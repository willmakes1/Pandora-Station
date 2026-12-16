# Pandora Station v1.2.0

A practical update for building, inspecting and sharing local agent work.

## What's new

- **Code workspace:** shared source editing and isolated Run/Play previews for Godot, Python/Pygame, web apps and C++ projects.
- **More reliable tool use:** focused argument schemas, consistent project paths, safe new-file handling and cheaper recovery from invalid calls.
- **Better continuity:** compact saved project observations, milestones and visible stop reasons help the agent resume work across turns.
- **Clearer controls:** grouped Limits & Context settings, workflow input forms, import conflict choices and restore checklists.
- **Sharing and research:** updated project-example exports, saved-data retrieval and revision-aware research continuations.

## Downloads

| Package | Start here |
| --- | --- |
| [Windows + WSL2](https://github.com/willmakes1/Pandora-Station/releases/download/v1.2.0/Pandora-Station-Windows-v1.2.0.zip) | Extract, then run `Pandora.cmd`. [Windows guide](Installation.md) |
| [macOS — Apple Silicon or Intel](https://github.com/willmakes1/Pandora-Station/releases/download/v1.2.0/Pandora-Station-macOS-v1.2.0.zip) | Native Python 3.12; `bash Pandora.command setup`. [Mac guide](macOS.md) |
| [Source](https://github.com/willmakes1/Pandora-Station/releases/download/v1.2.0/Pandora-Station-Source-v1.2.0.zip) | The same application code, guides and platform setup scripts. |

Each ZIP has a matching `.zip.sha256` download. Existing release links remain available.

The packages start with a neutral agent and fresh local storage. They contain no maintainer profile, conversations, private projects, credentials, personal integrations or model weights. Software and model acquisition follow the installer/app approval steps. Back up an existing agent before upgrading; do not replace its profile folder.

## Checks and scope

Packaging checks cover the source allowlist, private-data scan, import closure and file checksums. Focused tests cover Code paths and save guards, argument recovery, project continuity, workflow sharing and the UI. Hosted desktop checks cover Windows and native Apple-silicon/Intel macOS startup; the workflow result identifies the exact tested commit. Intel hosted checks exclude avatar rendering.

Model-created 2D/3D game showcases are deferred. The Code tools are included, but no claim is made that an agent completed either game demo. Orbit Garden is clearly labeled authored starter content. No new model weights or inference benchmarks are required for this release. Previous VM/installer validation is described in the platform guides; hosted startup checks are not a claim of full model or GPU testing on every machine.

[Code workspace](Code-Workspace.md) · [Workflows](Workflows.md) · [Sharing](Sharing.md) · [Limits](Limits-and-Context.md)
