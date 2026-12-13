# Coding-agent guide

Use this guide when maintaining or extending an existing Pandora Station installation. For normal setup, start with [Installation](Installation.md). For the user interface, see [Using Pandora Station](Using-Pandora.md).

## Project layout

- `main.py` starts the application; application code lives in `pandora/`.
- `.venv` contains this installation's core Python dependencies from `requirements.txt`.
- `distribution/installer` contains setup recipes. The complete installer also requires its release payloads.
- `Pandora.cmd` is the Windows entry point; `Pandora.command` provides the macOS setup, launch, runtime, workspace and diagnostic commands.
- Existing installations keep `user_data`. New agents use separate profile directories; `config.DATA` identifies the active agent and `config.SHARED_DATA` identifies shared models/runtimes. Neither belongs in distributable source. See [Agent profiles](Agent-Profiles.md).
- Runtime tool guides in `pandora/` and `docs/DOCUMENT_WORKSHOP.md` are functional agent resources. Preserve them when reorganizing documentation.

Use the current installation's environment and settings. Do not point tests or experiments at another person's data. Keep optional voice and mesh dependency environments separate from the desktop environment.

## Runtime boundaries

Tools run through the host-validated Harness. Workspace code runs as an unprivileged user with host-drive access and networking restricted by the configured boundary: WSL2 on Windows, Lima on Mac. WSL shares the host virtualization platform; it is not a perfect VM security boundary. Preserve these restrictions when repairing ordinary errors. Linux inference configuration is supported through local servers, but there is no packaged Linux desktop/sandbox installer.

Keep tool schemas compatible with their real host implementations. The visual graph does not replace host validation. Use supported settings, overrides and workflow interfaces, and retain source hashes, revision conflicts and cancellation behavior. Running trials keep their frozen configuration and template snapshot.

Model downloads require displayed sizes and user approval. Reuse cached files; inference must not silently download replacements. Runtime conversions can need more disk space and their own preparation approval. Selecting a model is not permission to download or convert it.

Hardware profiles are recommendations, not assumptions about every recipient. Preserve saved settings when updating an installation. Ollama manages its own GPU backend; Pandora's native device UUIDs do not pin an external server. Experimental Strata helper-GPU support is optional and disabled by default; native compatibility varies. Do not hide a failed GPU path behind a silent CPU fallback or imply the configuration has been benchmarked when only imports passed.

The dedicated agent browser has separate web/interaction permissions and an allowed-site list. Keep it distinct from VM networking and offline trials. Session-only file analysis and browser credential references must not leak into ordinary logs, memory, Harness exports or release packets.

## Data and maintenance

Public packages exclude local projects, generated files and images, conversations, memories, credentials, trial histories, model weights and private environments. Keep `.env`, `user_data`, caches and credentials out of commits and shared archives. A release's clean starting configuration must not be produced by wiping the working installation.

Pandora Station has its own local Kuzu graph. Developer-private adapters are excluded from public builds. Email starts disabled; configure your SMTP account and fixed recipient in **Settings → Connections**. Nonsecret account settings live under the active profile's `private_integrations`; credentials use Windows Credential Manager or macOS Keychain. Neither is included in memory, Harness exports or release packages. Never copy private adapters or local integration files into public commits.

Repair uses the existing launcher and is intended to preserve local data. Inspect the error before changing settings. Do not delete memories, caches or the work disk as a routine troubleshooting step. Back up important work before deliberate memory or project cleanup.

Inspect generated artifacts and verification receipts when assessing completion. Physical designs and G-code require practical review before use. A test or benchmark report should state its inputs, configuration, coverage and limitations; a status label is not proof of correctness.

Retain `LICENSE`, `LICENSES/`, upstream notices and asset provenance. Third-party libraries, models and character rights have their own terms.

Related: [Installation](Installation.md) · [Harness](Harness.md) · [ARC Benchmarks](ARC-Benchmarks.md).
