# Installation

Choose the installation path for your platform. Pandora Station remains under active development.

| Platform | Package and setup |
| --- | --- |
| Windows x64 | The [v0.2.0 Windows installer](https://github.com/willmakes1/Pandora-Station/releases/tag/v0.2.0), with WSL2 workspace setup. These existing links remain supported. |
| macOS 13+, Apple Silicon or Intel | The [v0.2.1 Mac package](https://github.com/willmakes1/Pandora-Station/releases/download/v0.2.1/Pandora-Station-macOS-v0.2.1.zip), native Python 3.12, and `Pandora.command`. Follow the [Mac guide](macOS.md), including runtime and Lima workspace steps. |

The sections below describe Windows installation. Mac users should use the linked Mac guide; Windows CUDA/Strata and optional feature installers do not run on macOS.

For the Windows installer, you need **Windows x64 with WSL2 support** and internet access for initial setup. GPU support, memory use and speed depend on the selected model, runtime and drivers. Model weights are downloaded separately after you review their sizes.

## Install the packaged application

1. Download the **Windows installer ZIP** from [v0.2.0 Downloads](https://github.com/willmakes1/Pandora-Station/releases/tag/v0.2.0). Use the Downloads links in the release description; the files retain their original download URLs. GitHub's automatic source ZIP is a different package.
2. Extract the entire ZIP into a normal local folder.
3. Run **Pandora.cmd** and choose **Install Pandora Station and its workspace**. Review and accept the software terms and proposed downloads.
4. If prompted to enable WSL, use **Enable WSL** in the launcher. Windows may request administrator approval and a reboot. Afterwards, choose **Repair an installation**.
5. Open Pandora Station from its desktop shortcut. Open **Models → Setup** to review detected hardware, recommended settings and exact download sizes. Approve the models you want.
6. Choose a compatible cached reasoning model in **Agent Config**, then open **Harley** and click **Activate**. Send a short question to check that it responds, then try [your first task](Using-Pandora.md#complete-a-first-task).

**Harley** is the workspace name for the HarleyQwen starter template. You can change its name and persona and choose other supported models. The workspace name does not determine which model is loaded.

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

The application's allocation budget defaults to 400 GB. This is an app-managed budget, not an operating-system disk quota. Leave space for model caches and any converted runtime copies in addition to the private workspace disk.

## Choose models and optional capabilities

A **model** supplies the weights used for inference; a **runtime** is the software that loads and runs them. **Models → Setup** handles supported setup and download flows. **Agent Config** selects the reasoning model and provider/runtime settings. A cached file still needs a compatible runtime, architecture and enough available memory.

| Capability | What to check |
| --- | --- |
| Conversation and tool use | A supported reasoning model and its runtime. Start with setup's hardware recommendations and review them before applying. |
| Native vision | A compatible vision model and any matching projector files required by its runtime. A text-only model does not gain vision from an unrelated projector. |
| Speech | Separate speech software, voice and recognition models. Speech starts disabled; no personal recordings or training collections are supplied. |
| Image or mesh generation | The feature's own compatible models and runtime dependencies, installed separately from the reasoning model. |
| ARC trials | The optional game environment and a compatible vision setup. Offline modes need cached games; online mode has separate service requirements in [ARC Benchmarks](ARC-Benchmarks.md). |

Selecting a model or saving settings does not download weights. Review any separate runtime-conversion approval and disk estimate. Cached model inference runs locally; explicitly enabled web, messaging and online benchmark features can use the network. Independent activity starts disabled.

## Run from source

Install **Python 3.13 x64**, then extract the source package or clone the repository. Run **Pandora.cmd** and choose **Set up core Python dependencies**. After approving the package downloads, setup creates a local `.venv` using `requirements.txt`.

Choose **Open Pandora Station** afterwards, or run this from the source folder:

```powershell
.\.venv\Scripts\python.exe main.py
```

Source setup installs the desktop Python dependencies. The complete WSL workspace and native inference programs require the installer packet. Do not run the full installer against a source-only checkout that lacks its payloads.

Some optional voice and mesh packages need separate environments because their dependency versions conflict with the desktop environment. Use the provided setup flows rather than combining their packages into `.venv`. The launcher offers optional stock speech software; model selection and approval remain in the app.

## Register a cached model

For a local GGUF, place a `model.json` beside its cached files under `user_data/models/custom/<name>/`. A vision-capable registration can look like this:

```json
{"name":"My model","model":"weights.gguf","projector":"mmproj.gguf"}
```

The projector is optional for a text-only model and must match the model for native vision. Discovery does not download files or make an unsupported architecture compatible with Strata. An installed Ollama service can advertise its own local models; that service controls their storage.

## Repair and troubleshooting

Close this installation before choosing **Repair an installation** from its installer packet. Repair preserves existing data and recorded workspace capacity. Keep the error message so you can identify which component needs attention.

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

Next: [Using Pandora Station](Using-Pandora.md).
