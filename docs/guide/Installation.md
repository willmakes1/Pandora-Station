# Installation

Use Windows x64 with WSL2 support. Initial setup needs internet access. GPU support and memory requirements depend on the selected model, runtime and drivers. Cached model inference runs locally; online benchmark environments are a separate opt-in service.

## Install the packaged application

1. Obtain the **installer ZIP** from the project's release distribution. GitHub's automatic source ZIP is not the installer.
2. Extract the entire ZIP into a normal local folder.
3. Run **Pandora.cmd** and choose **Install Pandora Station and its workspace**. Review and accept the software terms and proposed downloads.
4. If prompted to enable WSL, use **Enable WSL** in the launcher. Windows may request administrator approval and a reboot. Afterwards, choose **Repair an installation**.
5. Open Pandora Station from its desktop shortcut. Open **Models → Setup** to review detected hardware, recommended settings and exact download sizes. Approve the models you want.
6. Choose a cached reasoning model in **Agent Config**, then open **Harley** and click **Activate**.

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

No model weights, custom voice recordings or training collections are included. Speech and independent activity start off. Optional speech, image and mesh capabilities have their own software and model requirements.

## Run from source

Install **Python 3.13 x64**, then extract the source package or clone the repository. Run **Pandora.cmd** and choose **Set up core Python dependencies**. After approving the package downloads, setup creates a local `.venv` using `requirements.txt`.

Choose **Open Pandora Station** afterwards, or run this from the source folder:

```powershell
.\.venv\Scripts\python.exe main.py
```

Source setup installs the desktop Python dependencies. The complete WSL workspace and native inference programs require the installer packet. Do not run the full installer against a source-only checkout that lacks its payloads.

Some optional voice and mesh packages need separate environments because their dependency versions conflict with the desktop environment. Use the provided setup flows rather than combining their packages into `.venv`. The launcher offers optional stock speech software; model selection and approval remain in the app.

## Repair and troubleshooting

Close the existing installation before running **Repair an installation** from its installer packet. Repair is designed to preserve the installation's data. Deleting memories, model caches or the work disk is not a routine repair step.

If a model is unavailable, check its cached files and supported runtime in **Models** and **Agent Config**. Selecting a model does not download it or make an unsupported architecture compatible. Read the reported error before changing runtime settings.

## Register a cached model

For a local GGUF, place a `model.json` beside its cached files under `user_data/models/custom/<name>/`. A vision-capable registration can look like this:

```json
{"name":"My model","model":"weights.gguf","projector":"mmproj.gguf"}
```

The projector is optional for a text-only model and must match the model for native vision. Discovery does not download files or make an unsupported architecture compatible with Strata. An installed Ollama service can advertise its own local models; that service controls their storage.

Next: [Using Pandora Station](Using-Pandora.md).
