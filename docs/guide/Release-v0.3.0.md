Pandora Station v0.3.0 updates the desktop workbench, hardware setup and agent tools. HarleyQwen remains a customizable starter template; public packages start with neutral defaults and no private project data.

### What's new

- Cleaner Basic/Advanced settings, a reorganized Prompt workspace and a larger state view.
- Auto, CPU-only and Low-memory profiles with model/context/memory recommendations.
- Optional browsing with allowed sites, separate interaction permission and a live monitor.
- Session-only file analysis and browser credential references, with optional OS-vault storage.
- Clearer startup progress, more precise schema errors and improved model/vision routing.

### Downloads

| Package | Use |
| --- | --- |
| [Windows installer](https://github.com/willmakes1/Pandora-Station/releases/download/v0.3.0/Pandora-Station-Windows-v0.3.0.zip) · [SHA-256](https://github.com/willmakes1/Pandora-Station/releases/download/v0.3.0/Pandora-Station-Windows-v0.3.0.zip.sha256) | Windows x64 + WSL2. Extract and run `Pandora.cmd`. |
| [Mac package](https://github.com/willmakes1/Pandora-Station/releases/download/v0.3.0/Pandora-Station-macOS-v0.3.0.zip) · [SHA-256](https://github.com/willmakes1/Pandora-Station/releases/download/v0.3.0/Pandora-Station-macOS-v0.3.0.zip.sha256) | macOS 13+, native Python 3.12. Start with `bash Pandora.command setup`. |
| [Source package](https://github.com/willmakes1/Pandora-Station/releases/download/v0.3.0/Pandora-Station-Source-v0.3.0.zip) · [SHA-256](https://github.com/willmakes1/Pandora-Station/releases/download/v0.3.0/Pandora-Station-Source-v0.3.0.zip.sha256) | Reviewed source, guides and platform setup scripts. |

Model weights are not bundled. Review sizes before approving downloads in Models → Setup. The default workspace allowance is 32 GiB; model caches are separate. Speech, independent activity and web interaction start disabled.

### Installation and updates

Read the [Windows/setup guide](https://github.com/willmakes1/Pandora-Station/wiki/Installation) or [Mac guide](https://github.com/willmakes1/Pandora-Station/wiki/macOS). Back up existing data before upgrading; preserve `user_data`, model caches and the workspace. Repair does not resize existing disks. Previous releases and their URLs remain available.

Mac setup uses local Ollama or native llama.cpp and an optional Lima workspace. Windows Strata/CUDA binaries, stock speech/image/mesh installers, host desktop control and Windows SMTP credentials are not Mac features. Browser credential persistence can use macOS Keychain. Linux/WSL inference settings are supported through local servers; no complete Linux desktop installer is supplied.

Experimental Strata helper-GPU support is available but off by default. Device/runtime compatibility varies. No new benchmark scores or claims of reliable autonomous self-improvement are made.

See the [wiki](https://github.com/willmakes1/Pandora-Station/wiki) for workflow editing, private inputs, and [ARC trial protocols](https://github.com/willmakes1/Pandora-Station/wiki/ARC-Benchmarks).
