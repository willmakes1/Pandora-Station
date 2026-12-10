# Pandora Station on macOS

The desktop app runs natively on **macOS 13 Ventura or newer**, on Apple Silicon or Intel. Apple Silicon is recommended for local inference. The Mac package contains source and setup scripts, not model weights or a signed `.app` bundle. The Windows installer is not a Mac installer.

## Install

1. Download the [v0.2.1 Mac package](https://github.com/willmakes1/Pandora-Station/releases/download/v0.2.1/Pandora-Station-macOS-v0.2.1.zip), or clone the current repository. Extract it into a writable local folder and keep that folder: it holds your installation and `user_data`.
2. Install native **Python 3.12** from [python.org](https://www.python.org/downloads/macos/). Python 3.11 is also supported. If you already use [Homebrew](https://brew.sh), `brew install python@3.12` works. On Intel, install Apple's Command Line Tools with `xcode-select --install`; the pinned JavaScript engine builds from source there.
3. Open Terminal in the extracted folder and run:

   ```bash
   bash Pandora.command setup
   ```

   Approve the core Python packages when prompted. Setup creates `.venv`, checks imports and initializes only missing user settings. It does not download models or erase existing data.
4. Install the local reasoning runtime:

   ```bash
   bash Pandora.command runtime
   ```

   This uses an existing Homebrew installation to install **llama.cpp** after approval. It runs on the host; supported Apple Silicon builds use Metal. Alternatively, install llama.cpp yourself and put `llama-server` on `PATH`, or install [Ollama](https://ollama.com/download/mac) and select it in Agent Config. The Windows Strata/CUDA binaries cannot run on macOS.
5. Open the application:

   ```bash
   bash Pandora.command launch
   ```

   In **Models → Setup**, review the hardware recommendation and download sizes before approving any model files. Start with a model that fits your available unified memory; do not select a large model simply because it is listed. Matching vision projector files are needed for native image input.

After setup, double-click **Pandora.command** for its menu. If Finder cannot open the script, use the Terminal commands above; there is no need to disable Gatekeeper globally. Files extracted by some tools lose executable permissions; `chmod +x Pandora.command` restores them.

## Add the isolated creative workspace

The app and inference run on your Mac. Agent-authored Python, Blender and document work runs inside a separate Linux VM. Setup never substitutes unrestricted host execution for this sandbox.

Workspace setup uses [Lima](https://lima-vm.io/docs/installation/) 2 or newer. With Homebrew installed, setup can install Lima after your approval; `brew install lima` also works. Run:

```bash
bash Pandora.command workspace
```

Review the software download prompt. The default artifact disk is **32 GiB**, with additional space for the VM operating system and software. The disks are sparse; they grow as data is written. To request a larger fresh artifact disk:

```bash
bash Pandora.command workspace --work-disk-gib 64
```

The initial VM is a sparse 48 GiB disk by default: 32 GiB for artifacts plus 16 GiB for its OS/software. Blender and document tools are checked in the guest before the workspace is enabled. CadQuery is optional and depends on native wheel availability; the bundled Orca slicing path is unavailable in ARM guests and optional on Intel.

Re-running workspace setup repairs the existing installation; it does not silently resize or delete existing disks. The separate 400 GB application storage allowance includes model caches and other app-managed files; it is not a reserved VM allocation. Back up `user_data` and the workspace before migrating or resizing.

## Optional ARC environment

After creating the workspace, install the official ARC SDK and cached sample games with:

```bash
bash Pandora.command arc
```

This has its own software/game-download approval; basic setup does not fetch games. The command installs the offline and competition workers, without supplying an API key or starting a trial. Use a compatible vision model, and read [ARC Benchmarks](ARC-Benchmarks.md) for practice versus competition conditions. Online Competition requires your own official API access; no game solutions or gameplay hints are bundled.

## Supported paths and current limits

| Feature | Mac path |
| --- | --- |
| Desktop, persona, memory and Harness editor | Native Python/Qt application. |
| Local text and vision reasoning | Compatible cached GGUF/projector through local llama.cpp; Ollama is an alternative. A runtime still needs to support the selected model architecture. |
| Agent Python, Blender/CAD and document tools | Lima Linux VM with the same isolated task executor. Native host GPU acceleration is not passed into Blender's Linux guest; CPU rendering can be slower. |
| ARC visual trials | Require the optional game environment and a working vision model/runtime; follow [ARC Benchmarks](ARC-Benchmarks.md). |
| Speech, image generation and mesh generation | The Windows feature installers/native runtimes are not supported on Mac in this release. Speech remains disabled; use existing reference images and Blender rendering for creative work. |
| Automated email | The supplied credential backend uses Windows Credential Manager and is unavailable on Mac; no plaintext-password fallback is provided. |
| Desktop mouse/keyboard control | Windows host automation is not a supported Mac capability in this release. |

This is a source-based Mac installation path. Consult the release notes for which native Mac and VM checks were actually run; an import check is not a full model/creative-workload benchmark.

## Diagnose or upgrade

```bash
bash Pandora.command doctor
```

Doctor reports the local architecture and runtime paths and imports the core application without launching models, a microphone or autonomous work. For a visible UI check, use `launch`.

- **Python not found:** install native Python 3.12, then retry. Finder uses a smaller `PATH`; the launcher also checks normal Homebrew locations.
- **Rosetta warning:** use native Terminal and arm64/universal2 Python on Apple Silicon. Do not copy an Intel or Windows `.venv` to a different architecture.
- **Existing `.venv` is incompatible:** preserve `user_data`, rename `.venv`, then run `setup`. Setup deliberately refuses to delete an environment for you.
- **Package compilation fails on Intel:** finish `xcode-select --install` and re-run setup. The pinned `quickjs-ng` release has an arm64 wheel but no Intel Mac wheel.
- **No local model starts:** check the runtime is installed and supports the model, verify cached weights/projector, and choose a smaller model or context size if memory is insufficient.
- **macOS 12 or older:** unsupported by the Qt 6.10 application. The older Mac mini used for earlier helper experiments does not establish compatibility with those operating systems.

For updates, close this installation, update the source, and run `setup` again. Keep your existing `user_data`, model caches and Lima VM; do not overwrite them with another person's installation.

References: [Qt 6.10 macOS support](https://doc.qt.io/qt-6.10/macos.html), [QuickJS Python package platforms](https://github.com/genotrance/quickjs-ng), [Lima documentation](https://lima-vm.io/docs/), [llama.cpp](https://github.com/ggml-org/llama.cpp).
