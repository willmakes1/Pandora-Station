# Pandora Station v1.1.0

A clearer workspace and more reliable private-agent recovery. Your existing agents, models and saved work remain separate from the public application package.

## What's new

- **Simpler daily controls:** one Status Page button in the header; independent activity remains in Settings → Activity and session controls stay in the tray.
- **Focused settings:** a compact Danger Zone for cleanup and recovery, a cleaner agent manager, and generation tuning grouped at the bottom of Advanced.
- **Memory on the receiving machine:** fresh and imported profiles use host-sized caches with a 1 GiB minimum. Existing saved allocations are preserved.
- **Recovery and portability:** clearer startup errors, safer workspace recovery and tighter separation between portable agent data and machine-specific VM/runtime files.

The starter profile is neutral and inactive until you use it. Optional speech, online accounts and model weights are not supplied. The sandbox artifact capacity defaults to 32 GiB; system software and model caches need additional storage.

## Downloads

| Package | Use |
| --- | --- |
| [Windows installer](https://github.com/willmakes1/Pandora-Station/releases/download/v1.1.0/Pandora-Station-Windows-v1.1.0.zip) · [SHA-256](https://github.com/willmakes1/Pandora-Station/releases/download/v1.1.0/Pandora-Station-Windows-v1.1.0.zip.sha256) | Windows x64 + WSL2; extract and run `Pandora.cmd`. |
| [Mac package](https://github.com/willmakes1/Pandora-Station/releases/download/v1.1.0/Pandora-Station-macOS-v1.1.0.zip) · [SHA-256](https://github.com/willmakes1/Pandora-Station/releases/download/v1.1.0/Pandora-Station-macOS-v1.1.0.zip.sha256) | macOS 13+, native Python 3.12; `bash Pandora.command setup`. |
| [Source package](https://github.com/willmakes1/Pandora-Station/releases/download/v1.1.0/Pandora-Station-Source-v1.1.0.zip) · [SHA-256](https://github.com/willmakes1/Pandora-Station/releases/download/v1.1.0/Pandora-Station-Source-v1.1.0.zip.sha256) | Reviewed source, guides, assets and platform setup scripts. |

No private agent data, projects, model weights, managed credentials, personal email configuration or owner integrations are included. Software and model downloads require separate approval. Earlier [v1.0.0 downloads](https://github.com/willmakes1/Pandora-Station/releases/tag/v1.0.0) remain available.

## Upgrade or restore

Close the installation being upgraded and back up its agent data. Keep existing profiles, model caches and VMs; do not replace them with files from a clean release. Repair does not resize an existing workspace disk.

A private `.pandora-agent` backup imports as a new inactive agent. Review its name, model settings, permissions and sandbox; reconnect accounts explicitly. **Resume saved work…** clears the import pause only after required workspace restoration finishes. It does not reactivate archived tasks or enable independent activity. Backups are sensitive and are not encrypted. [Full backup and restore guide](Agent-Profiles.md).

## Validation and limits

This candidate is awaiting its final Windows recovery and hosted Mac checks. No test result is implied by the changes listed above. Publication must wait for those checks and the final package privacy/hash audit.

The existing Mac platform limits remain: Windows Strata/CUDA runtimes are not Mac backends; use supported native Ollama or llama.cpp. Hosted Intel graphics previously could not provide WebGL2 avatar rendering. ARM Linux tool checks do not establish Apple-silicon VZ/Lima restoration. Software and recovery checks do not establish model quality, inference speed, microphone permissions or print quality. [Mac capabilities and evidence](macOS.md#supported-paths-and-current-limits).
