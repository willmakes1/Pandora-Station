# Pandora Station v1.0.0

> **Archived release.** These notes describe an earlier version. [Install v2.0.0](Release-v2.0.0.md#downloads) · [Release history](Release-v2.0.0.md#release-history)

Create separate local agents, keep their work private, and inspect the workflows behind their tools. Existing installations retain their data; upgrading does not wipe an agent or start imported tasks.

## What's new

- **Agent profiles and backups:** separate identities, memories and projects; shared installed models; private export/import with a separate sandbox and explicit resume.
- **A cleaner workspace:** consolidated Settings, Basic/Advanced controls, clearer setup progress and discoverable limits.
- **Visible, shareable Harness:** task boards, workflow graphs, editable prompts and schemas, and reusable capability bundles.
- **Project presentation:** matched Progress/Profile sites with themes, saved-data charts, galleries and supported 3D previews.
- **Native Mac setup:** optional local image/speech software, Keychain credentials and a Lima creative workspace, with explicit capability checks.

## Downloads

For current packages and setup instructions, use the [v2.0.0 download guide](Release-v2.0.0.md#downloads).

## Upgrade or restore

Close the existing installation and back up its data. Keep its `user_data`, agent profiles, model caches and VM; do not replace them with files from a fresh package. Setup initializes missing settings and repair preserves an existing disk's capacity.

To move an agent, export a private `.pandora-agent` backup and import it through **Manage agents**. Import creates a new inactive profile. Set up its separate sandbox, review models and permissions, then use **Settings → Activity → Resume saved work…**. Resume clears the import pause; it does not unarchive parked tasks. Managed credentials must be reconnected. Backups are not encrypted. [Full backup/restore guide](Agent-Profiles.md).

## Platform checks and limits

- Windows desktop/profile checks and actual isolated WSL backup restoration were exercised.
- Intel and Apple-silicon Mac checks cover desktop controls, Windows-created graph/archive imports, native image-server builds and offline speech-library imports. Apple-silicon avatar rendering passed an actual first-frame check and visual review.
- Hosted Intel's virtual GPU cannot create the required WebGL2 context. Physical Intel 3D rendering is unverified; Qt does not ship the proposed SwiftShader fallback. This is distinct from the working desktop controls and model/tool configuration paths.
- ARM Linux sandbox execution checks cover Python isolation, Blender save and CAD export. A disposable Intel Lima VM passed actual backup restoration: graph data, binary checksum, saved source, executor session, ownership and trusted runtime synchronization; its temporary VM and files were then removed. Imported project code was not executed. See the [Mac guide](macOS.md) for evidence and remaining limits.

These are software and integration checks, not model-quality or speed benchmarks. Real model/image/speech inference, microphone permissions, physical print quality and Apple-silicon VZ/Lima restoration require additional testing. Strata/CUDA-specific packages and Windows host automation are not Mac features. Use native Ollama or compatible llama.cpp on Mac.

[Earlier release notes](Release-v0.3.0.md)
