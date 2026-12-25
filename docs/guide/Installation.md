# Installation

Choose a **Pandora Station v2.2.0** package. Model downloads are separate. If you're upgrading, [back up your profile](Agent-Profiles.md) and close the existing installation first.

| Platform | Package and setup |
| --- | --- |
| Windows x64 + WSL2 | [Windows installer](https://github.com/willmakes1/Pandora-Station/releases/download/v2.2.0/Pandora-Station-Windows-v2.2.0.zip); follow the steps below. |
| macOS 13+, Apple Silicon or Intel | [Mac package](https://github.com/willmakes1/Pandora-Station/releases/download/v2.2.0/Pandora-Station-macOS-v2.2.0.zip); native Python 3.12 and `Pandora.command`. Follow the [Mac guide](macOS.md). |
| Linux / app running inside WSL | Manual source configuration with a separately installed local model server. The hardware planner detects Linux/WSL; no complete Linux desktop installer is supplied. |

Use the [source package](https://github.com/willmakes1/Pandora-Station/releases/download/v2.2.0/Pandora-Station-Source-v2.2.0.zip) for development. Internet access is needed for initial software and model downloads; review sizes before approving them. [Release files and SHA-256 checksums](https://github.com/willmakes1/Pandora-Station/releases/tag/v2.2.0).

The Windows package includes the [Dory 2.0 CUDA runtime](Dory2-Engine.md). Approve its model download separately in Models. The custom engine requires an NVIDIA GPU; its macOS and Linux backends are TBD.

## Install the Windows package

1. Download the **Windows installer ZIP** from [v2.2.0 Downloads](https://github.com/willmakes1/Pandora-Station/releases/tag/v2.2.0). GitHub's automatic source ZIP is a different package.
2. Extract the entire ZIP into a normal local folder.
3. Run **Pandora.cmd** and choose **Install Pandora Station and its workspace**. Review and accept the software terms and proposed downloads.
4. If prompted to enable WSL, use **Enable WSL** in the launcher. Windows may request administrator approval and a reboot. Afterwards, choose **Repair an installation**.
5. Open Pandora Station from its desktop shortcut. Open **Models → Setup** to review detected hardware, recommended settings and exact download sizes. Approve the models you want.
6. Choose a compatible cached reasoning model in **Agent Config**, then open your agent's workspace and send a short question. The model loads when needed. Then try [your first task](Using-Pandora.md#complete-a-first-task).

**Harley** is the workspace name for the HarleyQwen starter template. You can change its name and persona and choose other supported models. The workspace name does not determine which model is loaded.

For graphical coding projects, open **Code → Options → Setup…** and choose **Recommended runtimes**. Confirm **Window preview** under **Runtimes** before starting a game. The standard workspace includes OpenCV. [Follow a coding project](Code-Workspace.md).

## Hardware profiles

Open **Models → Setup** and choose a starting profile:

| Profile | Recommendation |
| --- | --- |
| **Auto** | Uses detected RAM and NVIDIA VRAM. Suitable Windows systems receive a cached native model recommendation; other configurations use local Ollama, which manages its own supported GPU or CPU backend. |
| **CPU only** | Uses local Ollama with GPU layers disabled. Recommends a compact model, CPU threads and a smaller context from available RAM. |
| **Low memory** | Starts with a 0.8B model and a 2K–4K context. Ollama can still use supported acceleration. Smaller models can be less reliable at tool use and difficult tasks. |

Review the proposed model, context and memory budget. **Apply recommended model and GPU settings** is optional for an existing installation; saving preferences alone preserves the active configuration. This does not download models or resize a VM. Memory allocation changes require an app restart.

For an Ollama recommendation, Setup shows a model-size review link and a copyable `ollama pull …` command. Install [Ollama](https://ollama.com/download) for your operating system and run that command only after approving the download. Then select **Agent Config → Ollama → Refresh models**. Use the local endpoint by default. Apple Silicon can use Ollama's Metal backend; other hardware uses the backends supported by the installed Ollama version and drivers. CPU-only mode explicitly requests CPU inference.

For **Local GGUF models**, [compare Qwen4 downloads](Qwen4-Tuning.md). Optional UD-IQ4_XS uses 32.037 GB of weights. Allow space for the shared vision projector and any separate Strata conversion.

**Agent Config → Basic** sets the context window. **Advanced** includes CPU threads, sampling and native device controls. The CPU thread setting applies to local Ollama and Pandora-managed reasoning. An external llama.cpp server controls its own threads and context. Ollama manages its own GPU placement. Speech, image generation and mesh generation are optional downloads.

Windows binary packages are not offered as native runtimes on macOS or Linux. Use the matching platform installation and sandbox; running a local model server alone does not provision Blender, a VM or its tools. WSL is detected as Linux when Pandora runs inside it. These configuration paths do not imply every OS/runtime/GPU combination has been tested.

## Choose storage

The default installation location is `%LOCALAPPDATA%\PandoraStation`. New installations default to a 32 GiB private workspace disk; model storage is separate. Repair keeps an existing disk at its recorded size and does not resize it. Larger models and runtime conversions may need substantial additional disk space. Review setup's current estimates before approving them.

The installer asks for the VM disk size: press Enter for **32 GiB**, or enter another whole number. No script editing is needed. For a 64 GiB workspace, run this from the extracted installer:

```bat
Pandora.cmd -Action install -WorkDiskGiB 64
```

Optionally add `-InstallRoot "D:\PandoraStation"` to choose another installation folder. Use the same folder when repairing:

```bat
Pandora.cmd -Action repair -InstallRoot "D:\PandoraStation"
```

**Repair preserves the recorded capacity.** It does not resize an existing disk, and a conflicting `-WorkDiskGiB` is rejected before changing installation records. Choose capacity during a fresh install; back up work before any separate disk migration.

The application's allocation budget defaults to 400 GB. This is an app-managed budget, not an operating-system disk quota. New profiles and shared-cache acquisitions have separate accounting; the VM has its own allocation. Leave space for model caches and converted runtime copies. See [profiles and storage](Agent-Profiles.md#profiles-and-storage).

## Choose models and optional capabilities

A **model** supplies the weights used for inference; a **runtime** is the software that loads and runs them. **Models → Setup** handles supported setup and download flows. **Agent Config** selects the reasoning model and provider/runtime settings. A cached file still needs a compatible runtime, architecture and enough available memory.

| Capability | What to check |
| --- | --- |
| Conversation and tool use | A supported reasoning model and its runtime. Start with setup's hardware recommendations and review them before applying. |
| Native vision | A compatible vision model and any matching projector files required by its runtime. A text-only model does not gain vision from an unrelated projector. |
| Speech | Separate speech software, voice and recognition models. Speech starts disabled; no personal recordings or training collections are supplied. |
| Image or mesh generation | The feature's own compatible models and runtime dependencies, installed separately from the reasoning model. |
| ARC trials | The optional game environment and a compatible vision setup. Offline modes need cached games; online mode has separate service requirements in [ARC Benchmarks](ARC-Benchmarks.md). |

Selecting a model or saving settings does not download weights. Review any separate runtime-conversion approval and disk estimate. Cached model inference runs locally; explicitly enabled web, messaging and online benchmark features can use the network. Independent activity starts disabled. Enable **Settings → Activity → Run autonomous activity** for background work, or leave it off for conversation only.

## Run from source

On Windows, install **Python 3.13 x64**, then extract the source package or clone the repository. Run **Pandora.cmd** and choose **Set up core Python dependencies**. After approving the package downloads, setup creates a local `.venv` using `requirements.txt`. Mac users should follow the separate [Python 3.12 setup](macOS.md#install).

Choose **Open Pandora Station** afterwards, or run this from the source folder:

```powershell
.\.venv\Scripts\python.exe main.py
```

Source setup installs the desktop Python dependencies. **Manage agents → Set up sandbox…** can provision an inactive profile's workspace and download its guest software after approval. Close Pandora and use the launcher's profile manager to set up the active profile. The full Windows installer and its bundled native inference programs still require the release packet's payloads; do not run that installer against a source-only checkout.

Some optional voice and mesh packages need separate environments because their dependency versions conflict with the desktop environment. Use the provided setup flows rather than combining their packages into `.venv`. The launcher offers optional stock speech software; model selection and approval remain in the app.

## Register a cached model

For a local GGUF, place a `model.json` beside its cached files under the shared cache's `models/custom/<name>/` directory. Existing installations use `user_data/models/custom/<name>/`; new installations use their station data folder. A vision-capable registration can look like this:

```json
{"name":"My model","model":"weights.gguf","projector":"mmproj.gguf"}
```

The projector is optional for a text-only model and must match the model for native vision. Discovery does not download files or make an unsupported architecture compatible with Strata. An installed Ollama service can advertise its own local models; that service controls their storage.

## Repair and troubleshooting

On Windows, select the agent that owns the original workspace before closing Pandora Station. Open the newly extracted installer and choose **Repair an installation**. Once repair finishes, you can switch back to your other agent. Each workspace stays with its owner and keeps its recorded capacity.

If you previously ran from source, use a separate empty installation directory for the Windows installer. A folder containing only profile data does not count as an installed copy.

| Symptom | Next step |
| --- | --- |
| Launcher reports missing files or payloads | Extract the entire installer ZIP to a normal local folder. Use the installer package for full setup; the source package contains no release payloads. |
| WSL setup is incomplete | Choose **Enable WSL**, accept Windows' prompt if required, reboot when requested, then run **Repair an installation**. |
| No model is available | Open **Models → Setup** and review the download options, or register compatible cached files. Selecting a name alone does not install its weights. |
| A model will not activate | Read the reported runtime error. Check the selected provider/runtime, cached files, architecture support and available memory in **Models** and **Agent Config**. |
| Image input fails | Check that the selected model/runtime supports vision and that any required projector matches that model. |
| Speech, image or mesh tools are unavailable | Complete that optional feature's software and model setup. The desktop app and reasoning model do not supply every optional component. |
| Workspace creation or tool execution fails | Inspect the error and repair the workspace from the installer. Keep its host-drive and network restrictions in place. |
| Disk space is low | Check both the private workspace and host storage for models or converted runtime copies. Repair does not enlarge an existing workspace disk. |

Deleting memory, model caches or the work disk is not a routine repair step. Back up important work before deliberate cleanup or disk migration.

Next: [Getting started](Getting-Started.md) · [Practical workflows](Workflows.md) · [Guide home](Home.md).
