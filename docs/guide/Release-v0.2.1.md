# Pandora Station v0.2.1

**macOS installation support**, with the same desktop workspace, memory and visual Harness.

- [Download the Mac package](https://github.com/willmakes1/Pandora-Station/releases/download/v0.2.1/Pandora-Station-macOS-v0.2.1.zip) · [SHA256](https://github.com/willmakes1/Pandora-Station/releases/download/v0.2.1/Pandora-Station-macOS-v0.2.1.zip.sha256)
- [Mac installation guide](https://github.com/willmakes1/Pandora-Station/blob/main/docs/guide/macOS.md)
- [Existing Windows installer](https://github.com/willmakes1/Pandora-Station/releases/tag/v0.2.0) — its links remain unchanged.

## Mac setup

Requires **macOS 13+** and native **Python 3.11 or 3.12**; Python 3.12 is recommended. Extract the package, open Terminal in its `Pandora-Station` folder and run:

```bash
bash Pandora.command setup
bash Pandora.command runtime
bash Pandora.command workspace
bash Pandora.command launch
```

The runtime step uses Homebrew for llama.cpp. The optional workspace step installs Lima/Ubuntu plus isolated Python, Blender and document tools. Each step asks before installing software. Model weights are separate: review sizes and approve downloads in **Models → Setup**. After setup, `Pandora.command` also opens a menu from Finder.

## Changes and limits

- Native Mac launcher, diagnostics and architecture checks; preserves existing settings/data.
- Native llama.cpp discovery and Metal routing on Apple Silicon; CPU-first Intel profile and optional Ollama.
- Isolated Lima workspace without shared host folders; 32 GiB artifact capacity plus 16 GiB sparse OS allowance, configurable during setup.
- Platform-aware resource recommendations, process cleanup and runtime choices.

This is a **source-based installation, not a notarized `.app`**. Strata/AI3, Windows desktop input control, native image generation and the bundled CUDA speech/mesh installers are not supported on Mac in this release. Images can still be imported, analyzed by compatible vision models, and rendered inside Blender. Some guest CAD/slicer capabilities depend on native architecture packages; unavailable tools are reported explicitly.

Automated Mac checks cover core dependency installation, Qt window construction, app imports, Kuzu/QuickJS, runtime command construction and process shutdown on Apple Silicon and Intel runners. They **do not certify full model inference, Lima provisioning, ARC performance or creative workloads on a physical Mac**. Report setup failures with `bash Pandora.command doctor` output after removing private paths.

No model weights, developer memories, credentials, projects or recordings are included. Existing Windows releases and download URLs remain available.
