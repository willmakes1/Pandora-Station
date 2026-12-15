# Pandora Station v1.1.0

A clearer workspace and more reliable private-agent recovery. Your existing agents, models and saved work remain separate from the public application package.

## What's new

- **Simpler daily controls:** one Status Page button in the header; independent activity remains in Settings → Activity and session controls stay in the tray.
- **Focused settings:** a compact Danger Zone for cleanup and recovery, a cleaner agent manager, and generation tuning grouped at the bottom of Advanced.
- **Memory on the receiving machine:** fresh and imported profiles use host-sized caches with a 1 GiB minimum. Existing saved allocations are preserved.
- **Recovery and portability:** clearer startup errors, safer workspace recovery and tighter separation between portable agent data and machine-specific VM/runtime files.
- **Tool-call recovery:** malformed structured output can use the existing single correction attempt instead of ending the request immediately. Invalid calls still cannot execute.

The starter profile is neutral and inactive until you use it. Optional speech, online accounts and model weights are not supplied. The sandbox artifact capacity defaults to 32 GiB; system software and model caches need additional storage.

## Downloads

### Research maintenance patch — December 14, 2026

Saved research now opens in compact, source-linked views, with useful fields together instead of repeated full-document reads. The agent retains a revision-aware inspection checkpoint and can choose a cheaper continuation for the next page. Progress distinguishes collected records from saved assessments and rankings; tool selection also distinguishes research records from sandbox files.

Existing research, model settings and permissions are preserved. Schema, source and revision checks remain enforced. The named packages below include this patch; the original `v1.1.0` tag remains unchanged. Source clones from `main` receive the patched code.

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

The v1.1 runtime code passed hosted Windows desktop/avatar, Apple-silicon Cocoa/avatar and Intel Cocoa core checks, plus both cross-platform archive portability checks. The recovery and tool-routing regression suites passed with isolated profile data.

A separate clean Windows profile also completed a small end-to-end check with a cached Qwen3.5-9B model: generate a valid tool call, run Python in a newly installed WSL2 sandbox, verify the saved artifact, persist the result in Kuzu and reopen it. This was a functional smoke check, not a speed or model-quality benchmark. Its default-agent backup also passed export/import verification.

A separate Windows private-agent backup was restored into a new profile and VM. Host files, the graph checkpoint and every restored sandbox file were verified before a new sandbox execution check. The original profile and workspace stayed unchanged. Private archives and their contents are not release assets.

The hosted Intel Mac also installed a real Lima VM, passed Python/Blender/CAD/slicer/document capability checks, restored the graph and saved binary/source/session files, verified the instance and runtime update, and removed its disposable VM and profiles. This used a 32 GiB artifact allowance plus 16 GiB for system software, with no model inference. [Hosted check results](https://github.com/willmakes1/Pandora-Station/actions/runs/49445248788).

The existing Mac platform limits remain: Windows Strata/CUDA runtimes are not Mac backends; use supported native Ollama or llama.cpp. Hosted Intel graphics previously could not provide WebGL2 avatar rendering. ARM Linux tool checks do not establish Apple-silicon VZ/Lima restoration. Software and recovery checks do not establish model quality, inference speed, microphone permissions or print quality. [Mac capabilities and evidence](macOS.md#supported-paths-and-current-limits).
