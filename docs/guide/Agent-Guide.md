# Coding-agent guide

Use this guide when maintaining or extending an existing Pandora Station installation. For normal setup, start with [Installation](Installation.md). For the user interface, see [Using Pandora Station](Using-Pandora.md).

## Project layout

- `main.py` starts the application; application code lives in `pandora/`.
- `.venv` contains this installation's core Python dependencies from `requirements.txt`.
- `distribution/installer` contains setup recipes. The Windows installer requires its release payloads. Mac source installs use `Pandora.command`, `macos.py` and the Lima workspace provisioner; see [macOS](macOS.md).
- `user_data` contains local configuration, memory, model caches and generated work. Treat it as user data, not distributable source.
- Runtime tool guides in `pandora/` and `docs/DOCUMENT_WORKSHOP.md` are functional agent resources. Preserve them when reorganizing documentation.

Use the current installation's environment and settings. Do not point tests or experiments at another person's data. Keep optional voice and mesh dependency environments separate from the desktop environment.

## Runtime boundaries

Tools run through the host-validated Harness. Workspace code runs as an unprivileged user with host-drive access and networking blocked by the configured boundary. Windows uses WSL; macOS uses a separate Lima Linux VM. Neither boundary should be treated as perfect isolation. The native app/model server runs on the host; agent-authored workspace code must remain in the configured Linux boundary. Preserve these restrictions when repairing ordinary errors.

Keep tool schemas compatible with their real host implementations. The visual graph does not replace host validation. Use supported settings, overrides and workflow interfaces, and retain source hashes, revision conflicts and cancellation behavior. Running trials keep their frozen configuration and template snapshot.

Model downloads require displayed sizes and user approval. Reuse cached files; inference must not silently download replacements. Runtime conversions can need more disk space and their own preparation approval. Selecting a model is not permission to download or convert it.

## Platform changes and checks

Windows uses Python 3.13 x64; the Mac launcher supports native Python 3.11/3.12 and macOS 13+. Never share `.venv` across operating systems or architectures. The shared `requirements.txt` skips optional Whisper packages on macOS. Intel Macs compile the pinned QuickJS engine with Apple Command Line Tools.

Keep platform-specific process, file-opening and runtime discovery behind explicit checks. Prefer the detected native llama.cpp binary on Mac; do not select a Windows `.exe` or CUDA-only Strata bundle. A cached model still requires architecture support in the selected runtime. Mac image/mesh-generation and stock speech installers are not implemented by this release.

Use `bash Pandora.command doctor` for import/runtime diagnostics and the focused Mac tests for launcher and platform contracts. State separately whether GUI startup, VM provisioning and actual model inference were exercised; passing imports does not demonstrate all three.

## Data and maintenance

Public packages exclude local projects, generated files and images, conversations, memories, credentials, trial histories, model weights and private environments. Keep `.env`, `user_data`, caches and credentials out of commits and shared archives. A release's clean starting configuration must not be produced by wiping the working installation.

Pandora Station has its own local Kuzu graph. Developer-private adapters are excluded from public builds. Email starts disabled and requires the installation owner to configure their own SMTP account and fixed recipient. Nonsecret account settings live under user_data/private_integrations; credentials use Windows Credential Manager. This credential backend is Windows-only; the Mac release does not offer an insecure plaintext fallback. Neither is included in memory, Harness exports or release packages. Never copy private adapters or local integration files into public commits.

Repair uses the existing launcher and is intended to preserve local data. Inspect the error before changing settings. Do not delete memories, caches or the work disk as a routine troubleshooting step. Back up important work before deliberate memory or project cleanup.

Inspect generated artifacts and verification receipts when assessing completion. Physical designs and G-code require practical review before use. A test or benchmark report should state its inputs, configuration, coverage and limitations; a status label is not proof of correctness.

Retain `LICENSE`, `LICENSES/`, upstream notices and asset provenance. Third-party libraries, models and character rights have their own terms.

Related: [Installation](Installation.md) · [Harness](Harness.md) · [ARC Benchmarks](ARC-Benchmarks.md).
