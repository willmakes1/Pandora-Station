# Pandora Station

![Pandora Station](assets/docs/hero.svg)

A local AI agent workbench built with Python and Qt. **Pandora Station is the
platform; HarleyQwen is the starter agent.** Choose your own agent name, persona
and supported local models. The workspace combines conversation, persistent
memory, an avatar, visible activity and tools for code, Blender/CAD, images and
documents. It does not import arbitrary third-party agent frameworks.

## Install on Windows

Use Windows x64 with WSL2 support. GPU acceleration depends on the model,
runtime and drivers; the application also uses system RAM. Initial setup needs
internet. Model inference uses the approved, cached local files.

1. Download the **installer ZIP** from the project's Releases section or the
   person sharing this preview. GitHub's automatic source ZIP is not the installer.
2. Extract the entire ZIP to a normal local folder. Do not run it inside the ZIP viewer.
3. Double-click **Pandora.cmd** and choose **Install**. Review the software
   terms and downloads before accepting. The default location is
   `%LOCALAPPDATA%\PandoraStation`.
4. If WSL needs enabling, use **Enable WSL** in the same launcher. Accept the
   Windows administrator prompt and reboot if requested, then choose **Repair**.
5. Open Pandora from its desktop shortcut. In **Models > Setup**, review the
   detected hardware, recommended settings and exact download sizes. Approve
   only the models you want. No model weights are included in either ZIP.
6. Select a cached reasoner in **AI Agent**, then click **Activate** in the main
   **Harley Qwen** workspace. The workspace name does not lock the model choice.

The private workspace disk defaults to **6 GiB**; model storage is separate.
Full setup obtains about **2.076 GB** of pinned software plus Linux/CAD
requirements. The installer includes its Python installer and selected native
programs; other software comes from its original distributors after consent.
An existing installation is preserved by Repair. Close that installation first.

To choose another location or disk size, run these from the extracted installer:

```bat
Pandora.cmd -Action install -InstallRoot "D:\PandoraStation" -WorkDiskGiB 32
Pandora.cmd -Action repair -InstallRoot "D:\PandoraStation" -WorkDiskGiB 32
```

The application allocation budget defaults to **400 GB**. It is an app-managed
budget, not an operating-system disk quota. Leave room for optional model caches
and runtime-specific converted copies.

## Run from source

For Python development, install **Python 3.13 x64**, extract the source ZIP or
clone the repository, then double-click **Pandora.cmd** and choose **Setup**.
This creates `.venv` and installs the single core **requirements.txt**. Choose
**Open Pandora** afterwards, or run `.venv\Scripts\python.exe main.py`.

Source setup installs the desktop Python packages only. For the complete WSL
workspace and native inference programs, use the installer packet. Its internal
setup recipes are included under `distribution/installer` for inspection. Do not
run its full installer directly against a source-only checkout with no payloads.

Optional voice and mesh models need isolated environments because their package
versions can conflict with the desktop dependencies. Their setup recipes are
internal; do not combine them into the core environment. Image and mesh setup is
available through **Models**. For optional stock speech software, use **Speech**
in Pandora.cmd, then enable speech and approve the voice/ASR models in the app.
Speech is off initially; no custom voice recordings or training data are included.

## Use the workspace

| Task | Control |
| --- | --- |
| Ask for work | Type a request in the conversation panel and click **Send**. Specify the desired files and constraints. |
| Customize your agent | Edit the persona and state controls; choose compatible models in **AI Agent**. |
| Browse created files | Use **VM Files** for the private workspace and HTML previews. |
| Generate or review images | Open **Images**; generation requires an approved local image model. |
| Inspect memory and tools | Open **Memory** for knowledge, saved skills and activity records. |
| Enable independent activity | Enable it deliberately in the activity controls; fresh installs start with it off. |
| Pause or stop | Use the red diamond tray icon. **Sleep** pauses inference while keeping models loaded; **Deactivate** unloads them and closes the app. |

The default avatar wears the Modern top and bottom. Installed compatible custom
clothing remains available. Requests can produce Python projects, Blender/CAD
files, PDF reports, spreadsheets and slide decks when their workspace software is
installed. Inspect actual files and verification receipts before relying on a
reported completion. Physical designs and G-code need practical review before use.

## Visual trials

Click **Trials** in the main controls. **Set up** selects the protocol, local
vision-capable model, game, attempts and memory policy. **Watch** shows progress;
**Results** reports per-level moves, time, outcomes and technical failures.
The game environment is optional and must first be installed/cached. A local
practice or competition rehearsal is not an officially verified competition result.
Project work pauses during trials and resumes only when requested.

![Trial setup with synthetic example data](assets/docs/arc-setup-implemented.png)

This preview uses synthetic data, not benchmark results.

## Notes for your coding agent

- Start with `main.py`; application code is in `pandora/`. Use this installation's
  `.venv`, settings and model cache. Do not point it at another person's data.
- Runtime tool guides in `pandora/` and `docs/DOCUMENT_WORKSHOP.md` are functional
  agent resources, not development history. Preserve them and internal installer
  scripts when reorganizing the code.
- Tools run through the host-validated harness. Workspace code runs as an
  unprivileged user with host-drive access and networking blocked by the configured
  boundary. WSL shares the host virtualization platform; it is not a perfect VM
  security boundary. Do not disable these restrictions to repair an ordinary error.
- Download models only after displaying sizes and receiving approval. Reuse cached
  files; inference must not silently download replacements. Strata conversions can
  require additional disk space and their own preparation approval.
- **KairoGraph is not required.** The agent has its own local Kuzu knowledge graph.
  External KairoGraph knowledge and email are optional, disabled by default, and
  unavailable in the UI/tool list unless their local bridge is installed. No email
  recipient, account, password or API key is supplied by this release.
- User data, memories, credentials, reference images, trial histories and model
  weights are excluded. Keep your own `.env`, `user_data`, caches and credentials
  out of commits and shared archives. Back up your files before using destructive
  memory/project cleanup.
- Repair uses the same launcher; do not delete memories, cached models or the work
  disk as a routine troubleshooting step. Inspect errors before changing settings.

## Licenses

Original code and documentation are **0BSD**; original artwork is **CC0** to the
extent contributors hold the rights. Third-party components and models keep their
own licenses. PyQt's GPLv3 obligations apply to redistribution of the combined
application. Keep `LICENSE`, `LICENSES/`, upstream notices and asset provenance.
The license notices explain the scope; names and third-party character rights are
not granted. This is an experimental preview, not a production certification.
