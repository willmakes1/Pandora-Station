# Pandora Station on macOS

The desktop app runs natively on **macOS 13 Ventura or newer**, on Apple Silicon or Intel. Apple Silicon is recommended for local inference. The Mac package contains source and setup scripts, not model weights or a signed `.app` bundle.

## Install

1. Download the [v0.3.0 Mac package](https://github.com/willmakes1/Pandora-Station/releases/download/v0.3.0/Pandora-Station-macOS-v0.3.0.zip), or clone the repository. Extract it into a writable local folder and keep that folder: it holds the installation and `user_data`.
2. Install native **Python 3.12** from [python.org](https://www.python.org/downloads/macos/). Python 3.11 is also supported. With [Homebrew](https://brew.sh), `brew install python@3.12` works. On Intel, install Apple's Command Line Tools with `xcode-select --install`; the pinned JavaScript engine builds from source there.
3. Open Terminal in the extracted folder and run:

   ```bash
   bash Pandora.command setup
   ```

   Approve the core Python packages when prompted. Setup creates `.venv`, checks imports and initializes only missing user settings. It does not download models or erase existing data.
4. Install [Ollama](https://ollama.com/download/mac), the hardware planner's recommended local runtime on Mac. In **Models → Setup**, review the suggested model's size before running the displayed `ollama pull …` command. Select **Ollama** in Agent Config and refresh the model list. Apple Silicon can use Metal; Intel can use CPU inference.
5. Launch the app:

   ```bash
   bash Pandora.command launch
   ```

   Choose Auto, CPU only or Low memory in **Models → Setup** and review the proposal before applying it. No model download starts automatically. Select the installed model, open your agent's workspace and click **Activate**.

Alternatively, `bash Pandora.command runtime` offers to install **llama.cpp** through an existing Homebrew installation after approval. You can install it yourself and put `llama-server` on `PATH`. Compatible cached GGUF models require their matching projector for native image input. Windows Strata/CUDA binaries cannot run on macOS.

After setup, double-click **Pandora.command** for its menu. If Finder cannot open the script, use the Terminal commands above; do not disable Gatekeeper globally. If extraction removed executable permissions, `chmod +x Pandora.command` restores them.

## Add the isolated creative workspace

The app and inference run on the Mac. Agent-authored Python, Blender and document work runs inside a separate Linux VM. Setup never substitutes unrestricted host execution for this sandbox.

Workspace setup uses [Lima](https://lima-vm.io/docs/installation/) 2 or newer. With Homebrew installed, setup can install Lima after approval; `brew install lima` also works. Run:

```bash
bash Pandora.command workspace
```

Review the software download prompt. The default artifact allowance is **32 GiB**, plus 16 GiB for the VM operating system and software. The initial VM disk is sparse and grows as data is written. For a larger fresh workspace:

```bash
bash Pandora.command workspace --work-disk-gib 64
```

Blender and document tools are checked in the guest before the workspace is enabled. CadQuery is optional and depends on native wheel availability; the bundled Orca slicing path is unavailable in ARM guests and optional on Intel. Host Metal acceleration is not passed into Blender's Linux guest, so rendering there uses the guest's supported CPU path.

Re-running setup repairs the existing workspace; it does not silently resize or delete disks. The separate **400 GB application allowance** includes models and other app-managed files and is not a reserved VM allocation. Back up `user_data` and the workspace before migrating or resizing.

## Optional ARC environment

After creating the workspace, install the official ARC SDK and cached sample games with:

```bash
bash Pandora.command arc
```

This has its own software/game-download approval. It installs the offline and competition workers without providing an API key or starting a trial. Use a compatible vision model and read [ARC Benchmarks](ARC-Benchmarks.md). Online Competition requires your own official API access; no game solutions or gameplay hints are bundled.

## Supported paths and current limits

| Feature | Mac path |
| --- | --- |
| Desktop, persona, memory and Harness editor | Native Python/Qt application. |
| Text and vision reasoning | Local Ollama or compatible native llama.cpp. Architecture, context and vision support depend on the runtime/model. |
| Agent Python, Blender/CAD and documents | Lima Linux VM with the isolated task executor. |
| ARC visual trials | Optional game environment and compatible vision model/runtime. |
| Speech, image generation and mesh generation | Windows feature installers/native runtimes are unavailable on Mac. Speech stays disabled; reference images and Blender rendering remain useful. |
| Automated email | The supplied SMTP credential backend requires Windows Credential Manager; no plaintext-password fallback is provided. |
| Desktop mouse/keyboard control | Windows host automation is not a supported Mac capability. |

This is a source-based installation. Release notes state which Mac and VM checks were run; import and UI checks do not establish model inference speed or full creative-workload performance.

## Diagnose or upgrade

```bash
bash Pandora.command doctor
```

Doctor reports architecture and runtime paths and imports the application without starting models, a microphone or independent work.

- **Python not found:** install native Python 3.12 and retry. Finder has a smaller `PATH`; the launcher also checks normal Homebrew locations.
- **Rosetta warning:** use native Terminal and arm64/universal2 Python on Apple Silicon. Do not copy `.venv` across architectures.
- **Incompatible `.venv`:** preserve `user_data`, rename `.venv`, then run `setup`. Setup does not delete environments for you.
- **Intel compilation failure:** finish `xcode-select --install` and retry. The pinned `quickjs-ng` release has no Intel Mac wheel.
- **Model will not start:** check runtime support and cached files, then try a smaller model or context.
- **macOS 12 or older:** unsupported by the Qt 6.10 application.

To update, close this installation, update its source and run `setup` again. Keep existing `user_data`, model caches and the Lima VM. Do not overwrite them with another person's installation.

References: [Qt macOS support](https://doc.qt.io/qt-6.10/macos.html), [QuickJS Python package](https://github.com/genotrance/quickjs-ng), [Lima](https://lima-vm.io/docs/), [llama.cpp](https://github.com/ggml-org/llama.cpp).
