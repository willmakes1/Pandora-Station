# Pandora Station v1.2.0

> **Archived release.** These notes describe an earlier version. [Install v2.0.0](Release-v2.0.0.md#downloads) · [Release history](Release-v2.0.0.md#release-history)

A practical update for building, inspecting and sharing local agent work.

## What's new

- **Code workspace:** shared source editing and isolated Run/Play previews for Godot, Python/Pygame, web apps and C++ projects.
- **More reliable tool use:** focused argument schemas, consistent project paths, safe new-file handling and cheaper recovery from invalid calls.
- **Better continuity:** compact saved project observations, milestones and visible stop reasons help the agent resume work across turns.
- **Clearer controls:** grouped Limits & Context settings, workflow input forms, import conflict choices and restore checklists.
- **Sharing and research:** updated project-example exports, saved-data retrieval and revision-aware research continuations.

## Downloads

For current packages and setup instructions, use the [v2.0.0 download guide](Release-v2.0.0.md#downloads).

## Maintenance update

The v1.2.1 patch followed this release with changes to tool execution, research and visual previews. [Use v2.0.0 for new installations](Release-v2.0.0.md#downloads).

## Checks and scope

Packaging checks cover the source allowlist, private-data scan, import closure and file checksums. Focused tests cover Code paths and save guards, argument recovery, project continuity, workflow sharing and the UI. Hosted desktop checks cover Windows and native Apple-silicon/Intel macOS startup; the workflow result identifies the exact tested commit. Intel hosted checks exclude avatar rendering.

The game demonstration was deferred at the time of this release. See [Mothlight](Code-Workspace.md#visual-monitor) for the later 2D game example.

[Code workspace](Code-Workspace.md) · [Workflows](Workflows.md) · [Sharing](Sharing.md) · [Limits](Limits-and-Context.md)
