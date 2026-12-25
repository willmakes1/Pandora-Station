# Pandora Station on macOS

The desktop app runs natively on **macOS 13 Ventura or newer**, on Apple Silicon or Intel. Apple Silicon is recommended for local inference. The Mac package contains source and setup scripts, not model weights or a signed `.app` bundle.

## Install

1. Download the [v2.2.0 Mac package](https://github.com/willmakes1/Pandora-Station/releases/download/v2.2.0/Pandora-Station-macOS-v2.2.0.zip), or clone the repository. Extract it into a writable local folder and keep that folder for the application and its Python environments. New agent profiles live under `~/Library/Application Support/PandoraStation/profiles`; existing installations retain their original `user_data` folder.
2. Install native **Python 3.12** from [python.org](https://www.python.org/downloads/macos/). Python 3.11 is also supported. With [Homebrew](https://brew.sh), `brew install python@3.12` works. On Intel, install Apple's Command Line Tools with `xcode-select --install`; the pinned JavaScript engine builds from source there.
3. Open Terminal in the extracted folder and run:

   ```bash
   bash Pandora.command setup
   ```

   Approve the core Python packages when prompted. Setup creates `.venv`, checks imports and initializes only missing user settings. It does not download models or erase existing data.
4. Install [Ollama](https://ollama.com/download/mac) for local inference. The Mac hardware planner recommends this runtime.
5. Launch the app:

   ```bash
   bash Pandora.command launch
   ```

   In **Models → Setup**, choose Auto, CPU only or Low memory. Review the proposed model size before running the displayed `ollama pull …` command. In **Agent Config**, select **Ollama**, refresh the list and choose the installed model. Ask a short question in **Prompt**. To continue eligible work between chats, enable **Settings → Activity → Run autonomous activity**.

Alternatively, `bash Pandora.command runtime` offers to install **llama.cpp** through an existing Homebrew installation after approval. You can install it yourself and put `llama-server` on `PATH`. Compatible cached GGUF models require their matching projector for native image input. Windows Strata/CUDA binaries cannot run on macOS.

For [Qwen4](Qwen4-Tuning.md), **Models → Setup** offers UD-IQ4_XS and UD-Q4_K_M with a shared projector. Check that your llama.cpp build supports the model. Use native Metal or CPU. Windows CUDA expert controls are unavailable on Mac.

The [Dory 2.0 custom CUDA engine](Dory2-Engine.md) is Windows/NVIDIA-only. Its Mac backend is TBD; use the supported Mac model backends described above.

After setup, double-click **Pandora.command** for its menu. If Finder cannot open the script, use the Terminal commands above; do not disable Gatekeeper globally. If extraction removed executable permissions, `chmod +x Pandora.command` restores them.

The launcher's **Manage agents** entry (or `bash Pandora.command profiles`) creates clean agents and imports private backups. Set up an inactive agent's separate sandbox before choosing **Use next launch**, then reopen Pandora. Imported agents require a permissions/model review and **Settings → Activity → Resume saved work…**; imports never start saved tasks, and Resume does not unarchive parked work. Credentials must be reconnected and model caches are shared. See [agent profiles](Agent-Profiles.md) for the full flow.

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

Blender, CadQuery, document tools and the architecture-matched Orca slicer are checked in the guest before the workspace is enabled. A failed capability check leaves setup incomplete rather than presenting a partially installed workspace as ready. Host Metal acceleration is not passed into Blender's Linux guest, so rendering there uses the guest's supported CPU path.

Re-running setup repairs the existing workspace; it does not silently resize or delete disks. The **400 GB application allowance** is separate from VM allocation; new profiles and shared-cache acquisitions have separate accounting. Back up the active agent and its workspace before migrating or resizing. See [profiles and private backups](Agent-Profiles.md).

## Code and game previews

The standard workspace includes OpenCV. For graphical projects, choose one of these commands instead of the plain workspace command. When adding tools to an existing disk, use the original `--work-disk-gib` value if you changed it.

| What you need | Command |
| --- | --- |
| Godot, Python, Pygame, web, Node.js, C++ and the private display | `bash Pandora.command workspace --project-runtimes` |
| The same tools plus the optional code-server editor | `bash Pandora.command workspace --project-editor` |

In **Code → Runtimes**, check **Window preview**. A guest window uses software rendering. [Watch and play a build](Code-Workspace.md#visual-monitor).

## Optional ARC environment

After creating the workspace, install the official ARC SDK and cached sample games with:

```bash
bash Pandora.command arc
```

This has its own software/game-download approval. It installs the offline and competition workers without providing an API key or starting a trial. Use a compatible vision model and read [ARC Benchmarks](ARC-Benchmarks.md). Online Competition requires your own official API access; no game solutions or gameplay hints are bundled.

## Image generation and speech

These are separate software installations; neither starts autonomous work or downloads the selected image, Whisper or Kokoro inference weights.

```bash
bash Pandora.command images
bash Pandora.command speech
```

**Images:** install Apple's Command Line Tools (`xcode-select --install`) and CMake (`brew install cmake`) first. Setup builds the pinned stable-diffusion.cpp server, checks its actual devices and records local checksums. On Apple silicon, **Auto** uses Metal when a Metal device is exposed and CPU otherwise; Intel uses CPU. Explicit **Metal** reports unavailable when no device is exposed, rather than silently switching. Setup distinguishes compiled backends from detected devices; it does not test image inference. In **Models → Setup**, approve DreamShaper or SDXL weights, then select the model in **Images**. Text-to-image and reference-image requests use the same local job adapter as Windows. Larger images and simultaneous reasoning share system memory; use CPU or a smaller image/model if memory is tight.

**Speech:** setup installs CPU Whisper recognition and an isolated Kokoro environment. The approval includes a 12.806 MB English NLP support package; model weights and stock voices are approved separately in **Models**. Enable speech in **Agent Config**, select CPU and `.venv-kokoro/bin/python` for the voice runtime. Intel uses its last compatible PyTorch wheel in that isolated environment. Microphone access may require macOS approval for Terminal/Python. Speech stays off until you enable it; no recordings or custom voices are supplied.

Earlier desktop checks covered Windows-created backup imports, native image-server builds and offline Whisper/Kokoro library imports on Intel and Apple silicon. The Apple-silicon image server enumerated MTL0 and CPU; Intel verified CPU. Native Apple-silicon avatar rendering also passed first-frame checks and visual inspection. The hosted Intel desktop renders its controls, but its virtual GPU could not create WebGL2 through the default, Metal or OpenGL routes. Physical Intel 3D rendering remains unverified. The bundled Qt WebEngine does not include SwiftShader; forcing software compositing does not provide a CPU 3D stage.

ARM Linux sandbox checks passed real Python isolation, Blender save and CAD export, with document/slicer software available. An actual disposable Intel Lima VM passed those execution checks and restored a synthetic backup: graph data, binary checksum, saved source, executor session and profile/VM ownership, followed by trusted runtime synchronization. Its temporary VM and files were removed after verification. Imported project code was not executed and no models were called. ARM Linux coverage does not establish Apple-silicon VZ/Lima restoration. These checks do not establish real model/image/speech inference, microphone permissions, Metal performance or physical print quality. See [native software evidence](https://github.com/willmakes1/Pandora-Station/actions/runs/49179461770) and [Intel Lima restore evidence](https://github.com/willmakes1/Pandora-Station/actions/runs/49191503775) for tested revisions.

## Supported paths and current limits

| Feature | Mac path |
| --- | --- |
| Desktop, persona, memory and Harness editor | Native Python/Qt application. |
| Text and vision reasoning | Local Ollama or compatible native llama.cpp. Architecture, context and vision support depend on the runtime/model. |
| Agent Python, Blender/CAD and documents | Lima Linux VM with the isolated task executor. |
| ARC visual trials | Optional game environment and compatible vision model/runtime. |
| Image generation | Native stable-diffusion.cpp: Metal on Apple silicon, CPU on either architecture; separate approved weights. |
| Speech input/output | Optional CPU Whisper and Kokoro setup; separate approved weights and stock voices. |
| Image-to-mesh neural models | Optional Hunyuan/CUDA-specific environments are not packaged for Mac. Blender/CadQuery geometry creation remains available in the VM. |
| Automated email | SMTP with a password held in macOS Keychain; configure in Settings → Connections. No plaintext-password fallback. |
| Website research and interaction | Allowed sites, browser actions and session or Keychain credentials. Web access starts off. |
| Desktop mouse/keyboard control | Windows host automation is not a supported Mac capability. |

Strata, RustingStrata, llamAmpere AI3, the custom Windows Gemma package and the two-CUDA-device Omni suite are not Mac backends. Use an architecture supported by native llama.cpp or Ollama instead. These engine-specific differences do not remove the agent's memory, Harness, tools or ARC workflow.

This is a source-based installation. Release notes state which Mac and VM checks were run; import and UI checks do not establish model inference speed or full creative-workload performance.

For v1.1.0, the hosted Intel Mac completed a real Lima installation and disposable graph/binary/source/session restoration, including Python, Blender, CAD, slicer and document capability checks. Its VM and temporary profiles were removed after verification. This is Intel VZ/Lima evidence; it does not establish Apple-silicon VM restoration or model inference performance. See the [v1.1 checks](Release-v1.1.0.md#validation-and-limits).

## Diagnose or upgrade

```bash
bash Pandora.command doctor
```

Doctor reports architecture and runtime paths and imports the application without starting models, a microphone or independent work.

- **Python not found:** install native Python 3.12 and retry. Finder has a smaller `PATH`; the launcher also checks normal Homebrew locations.
- **Rosetta warning:** use native Terminal and arm64/universal2 Python on Apple Silicon. Do not copy `.venv` across architectures.
- **Incompatible `.venv`:** preserve agent profiles and any existing `user_data`, rename `.venv`, then run `setup`. Setup does not delete environments for you.
- **Intel compilation failure:** finish `xcode-select --install` and retry. The pinned `quickjs-ng` release has no Intel Mac wheel.
- **Model will not start:** check runtime support and cached files, then try a smaller model or context.
- **macOS 12 or older:** unsupported by the Qt 6.10 application.

To update, close this installation, update its source and run `setup` again. Keep agent profiles, any existing `user_data`, shared model caches and Lima VMs. Do not overwrite them with another person's installation.

References: [Qt macOS support](https://doc.qt.io/qt-6.10/macos.html), [QuickJS Python package](https://github.com/genotrance/quickjs-ng), [Lima](https://lima-vm.io/docs/), [llama.cpp](https://github.com/ggml-org/llama.cpp), [pinned image runtime build](https://github.com/leejet/stable-diffusion.cpp/blob/5a1ba5d895bec4e07deab80d6d791721cd59d9c2/docs/build.md), [CTranslate2 installation](https://opennmt.net/CTranslate2/installation.html), [Kokoro](https://github.com/hexgrad/kokoro).
