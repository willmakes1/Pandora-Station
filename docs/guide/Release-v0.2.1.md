# Pandora Station v0.2.1

> **Archived release.** These notes describe an earlier version. [Install the current release](Installation.md) · [Release history](Release-v2.3.4.md#release-history)

**macOS installation support**, with the same desktop workspace, memory and visual Harness.

## Mac setup

This release added the native Mac launcher and an optional Lima workspace. [Use the current Mac guide](macOS.md) for installation.

## Changes and limits

- Native Mac launcher, diagnostics and architecture checks; preserves existing settings/data.
- Native llama.cpp discovery and Metal routing on Apple Silicon; CPU-first Intel profile and optional Ollama.
- Isolated Lima workspace without shared host folders; 32 GiB artifact capacity plus 16 GiB sparse OS allowance, configurable during setup.
- Platform-aware resource recommendations, process cleanup and runtime choices.

This is a **source-based installation, not a notarized `.app`**. Strata/AI3, Windows desktop input control, native image generation and the bundled CUDA speech/mesh installers are not supported on Mac in this release. Images can still be imported, analyzed by compatible vision models, and rendered inside Blender. Some guest CAD/slicer capabilities depend on native architecture packages; unavailable tools are reported explicitly.

Automated Mac checks cover core dependency installation, Qt window construction, app imports, Kuzu/QuickJS, runtime command construction and process shutdown on Apple Silicon and Intel runners. They **do not certify full model inference, Lima provisioning, ARC performance or creative workloads on a physical Mac**. Report setup failures with `bash Pandora.command doctor` output after removing private paths.

No model weights, developer memories, credentials, projects or recordings are included.
