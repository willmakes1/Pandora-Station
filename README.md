# Pandora Station

**A local AI agent workbench for Windows.**

Pandora Station combines local language models, conversation, persistent memory and tools in a Python/Qt desktop app. Ask for a task, follow its progress, inspect the files it creates and adjust the instructions behind the work.

**Pandora Station is the platform; Harley is the starter agent.** Change the agent's name, persona and supported models to suit your setup. Optional voice, a character avatar and image generation share the same workspace.

![Harley workspace with demonstration data](assets/docs/workspace.png)

*Actual application UI with demonstration data. Screenshots are not benchmark results.*

## What's new

- Cleaner workspace with larger prompt and activity views.
- Integrated Kanban, visual Harness editor, and editable prompts and schemas.
- Harness import/export for sharing workflows and settings.
- Improved trial feedback, memory handling and tool-call recovery.
- Neutral starter persona, optional email/knowledge connections, and concise setup guides.

## What you can do

- **Create and inspect work:** Python projects, documents, spreadsheets, slides, images and Blender/CAD files, with the required local software installed.
- **Follow tasks:** use Kanban for dependencies, progress and verification evidence, then open **VM Files** to inspect outputs.
- **Tune the agent:** choose models in **Agent Config**, edit identity and instructions in **Persona Lab**, and manage local knowledge in **Memory**.
- **Edit the Harness:** inspect the graph, build reusable workflows and revise supported prompts and schemas.
- **Run visual experiments:** compare saved trial outcomes, moves, timing and failures with the protocol recorded alongside them.

This is an experimental preview. Check actual files and verification receipts before relying on a reported completion. Physical designs and machine instructions need practical review before use.

## Install on Windows

Use **Windows x64 with WSL2 support**. Initial setup needs internet; GPU and RAM requirements depend on your chosen models and runtimes.

1. Get the **installer ZIP** from [Releases](https://github.com/willmakes1/Pandora-Station/releases) and extract it completely. GitHub's automatic source ZIP is a different package.
2. Run **Pandora.cmd** and choose **Install Pandora Station and its workspace**. Review the terms and proposed software downloads.
3. If WSL needs enabling, use **Enable WSL**, approve the Windows prompt and reboot if requested. Then choose **Repair an installation**.
4. Open Pandora Station from its shortcut. In **Models → Setup**, review hardware, download sizes and recommended settings. Approve only the models you want.
5. Select a cached reasoner in **Agent Config**, open **Harley** and click **Activate**. Type a request and click **Send**.

No model weights are bundled. The private workspace disk starts at **32 GiB**, with model storage separate. Speech and independent activity start disabled. See [Installation](docs/guide/Installation.md) for optional components, disk sizing and repair.

The installer asks for your preferred VM size. To choose 64 GiB directly, run `Pandora.cmd -Action install -WorkDiskGiB 64` from the extracted installer. Repair preserves the existing disk size.

### Run from source

Install **Python 3.13 x64**, then clone the repository or extract its source package. Run **Pandora.cmd → Set up core Python dependencies**, approve the downloads, then choose **Open Pandora Station**.

This creates `.venv` from `requirements.txt`. It installs the desktop dependencies; use the installer packet for the complete WSL workspace and native inference programs. Optional voice and mesh dependencies use separate environments.

## Workflows, prompts and schemas

Open **Kanban** for the compact task board and embedded Harness editor. Labels distinguish installed core code from editable settings, prompts and schemas. Saving a workflow does not execute it; required fields and tool permissions remain enforced.

![Kanban and embedded Harness editor with demonstration tasks](assets/docs/harness.png)

Use **Prompts & schemas** for supported overrides, changes and version history. **Export Harness** and **Import Harness** share reusable definitions and eligible settings without bundling memories, generated files or models. [Read the Harness guide](docs/guide/Harness.md).

## Visual trials and ARC

**Trials** provides **Set up**, **Watch** and **Results** views for local practice, offline rehearsal and an optional online competition protocol. Running trials retain their frozen template snapshot. Project work pauses during trials and resumes only when requested.

![Visual trial interface with demonstration data](assets/docs/arc-trials.png)

Local practice and rehearsal are not officially verified competition results. An observer-plus-reasoner setup is a composed system, and repeated learning attempts are not independent evaluations. [Protocols and reporting details](docs/guide/ARC-Benchmarks.md) explain these distinctions.

## Your data and next steps

Public packages start clean: no developer projects, generated images, memories, credentials, model weights or private environments. Your own installation keeps its local data; preparing a release does not wipe it. Close the app before Repair, and back up important work before intentional cleanup. Automated email is optional and starts disabled; configure your own account in Memory.

- [Using Pandora Station](docs/guide/Using-Pandora.md): navigation, everyday tasks and stopping work.
- [Coding-agent guide](docs/guide/Agent-Guide.md): project layout, workspace boundaries and maintenance.

## Licenses

Original code and documentation are **0BSD**; original artwork is **CC0** where contributors hold the rights. Third-party components and models retain their licenses. PyQt's GPLv3 obligations apply to redistribution of the combined application. Keep [LICENSE](LICENSE), [LICENSES](LICENSES/), upstream notices and asset provenance. Names and third-party character rights are not granted.
