<div align="center">

# Pandora Station

**A desktop workbench for local AI agents.**

Choose a model. Give it tools. See what it does.

[![Release](https://img.shields.io/github/v/release/willmakes1/Pandora-Station?color=b32f49&label=release)](https://github.com/willmakes1/Pandora-Station/releases/latest)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20macOS-3574b9)](docs/guide/Installation.md)
[![Original code license](https://img.shields.io/badge/original%20code-0BSD-66717e)](LICENSE)

[v1.2.1 source patch](https://github.com/willmakes1/Pandora-Station/releases/tag/v1.2.1) · [v1.2.0 installers](https://github.com/willmakes1/Pandora-Station/releases/tag/v1.2.0) · [Get started](docs/guide/Getting-Started.md) · [Documentation](docs/guide/Home.md) · [Wiki](https://github.com/willmakes1/Pandora-Station/wiki)

</div>

![Pandora Station: agent conversation, avatar, project shortcuts and generation stream](assets/docs/workspace.png)

Pandora Station combines local models, persistent memory and sandboxed tools in a Python/Qt app. Ask for a script, research a topic, build a 3D project or prepare a report. Follow the work in Kanban, inspect the files and adjust the workflow behind it.

**Harley is the starter agent.** Change the name, personality and model, or create separate agents for different work. Pandora Station provides the workspace; your profiles hold their identities, knowledge and projects.

> **v1.2.1** improves live previews, adds tool-to-tool handoffs and flags conflicting research records. Use the source download for these fixes. The packaged installers remain at v1.2.0. [What's new →](docs/guide/Release-v1.2.0.md) Screenshots are real Windows application views with clean profiles or labeled sample data—not completed agent projects or benchmark scores.

## What you can do

| Start with | Then go further |
| --- | --- |
| **A local conversation** | Attach files, use persistent knowledge, queue clarifications and inspect the generation stream. |
| **A coding task** | Edit shared source and run Python, Godot, web or C++ projects with isolated previews. |
| **A design idea** | Combine image references, Blender/CAD, mesh editing, renders and artifact checks. |
| **A report** | Create PDFs, formula-based spreadsheets and slide decks from saved project material. |
| **A research question** | Browse allowed sites, retain sources, compare evidence and record uncertainty. |
| **An agent experiment** | Edit the Harness, share reusable workflows and compare visual trials with recorded configurations. |

Tools and models are separate components: install the capabilities you need. Output quality depends on the model and task; open the deliverables and review their checks. [Practical workflow examples →](docs/guide/Workflows.md)

## Get running

### Downloads

| Platform | Download | Launcher and guide |
| --- | --- | --- |
| Windows x64 + WSL2 | [Windows installer](https://github.com/willmakes1/Pandora-Station/releases/download/v1.2.0/Pandora-Station-Windows-v1.2.0.zip) | Extract and run `Pandora.cmd`. [Windows installation](docs/guide/Installation.md) |
| macOS · Apple Silicon or Intel | [Mac package](https://github.com/willmakes1/Pandora-Station/releases/download/v1.2.0/Pandora-Station-macOS-v1.2.0.zip) | Native Python 3.12; `bash Pandora.command setup`. [Mac installation and compatibility](docs/guide/macOS.md) |
| Developers | [v1.2.1 source](https://github.com/willmakes1/Pandora-Station/archive/refs/tags/v1.2.1.zip) | [Run from source](docs/guide/Agent-Guide.md). The automatic GitHub source ZIP is not the Windows installer. |

Follow [Getting Started](docs/guide/Getting-Started.md). Previous [v1.0.0 downloads](https://github.com/willmakes1/Pandora-Station/releases/tag/v1.0.0) and [release notes](docs/guide/Release-v1.0.0.md) remain available. On Mac, Apple-silicon avatar rendering is verified; hosted Intel graphics could not run WebGL2. See the [platform checks and limits](docs/guide/macOS.md#supported-paths-and-current-limits).

1. Open **Models → Setup**. Review the hardware recommendation, required software and download sizes before approving model files.
2. In **Agent Config**, choose a compatible provider and installed model, then save. Start with the recommended hardware and context settings.
3. Open the agent tab and send a short prompt. The model loads when needed. Enable **Settings → Activity → Run autonomous activity** if you want the agent to continue saved work between conversations.
4. Send a small task. Follow it in **Kanban**, and use **VM Files** to inspect outputs. Code/file tools need the profile's sandbox installed first.

No model weights are bundled. Memory caches use a **1 GiB minimum** and adapt to the host; existing profiles keep their saved allocations. The sandbox artifact disk defaults to **32 GiB**; downloaded models use separate storage. CPU and low-memory configurations are available. llama.cpp, Ollama and supported Strata configurations have different architecture, vision and platform support—check the [installation guide](docs/guide/Installation.md) or [Mac capability table](docs/guide/macOS.md).

<details>
<summary><strong>See model selection and optional creative tools</strong></summary>

![Agent Config: provider, local model, reasoning level and context](assets/docs/agent-config.png)

*Basic keeps everyday choices together. Advanced retains device, sampling, runtime and context controls.*

![Images: generation controls, references, saved image library and optional mesh settings](assets/docs/images.png)

*An empty profile starts without generated images or downloaded creative models. Optional components report their own setup requirements.*

</details>

### Try a small, checkable task

With the sandbox installed, send:

> Create a Python command-line tool that converts Celsius to Fahrenheit. Save the source and usage instructions. Run it with 0, 100 and -40 Celsius, then tell me the file paths and actual test results. Do not use the internet.

The expected values are **32, 212 and -40 °F**. This exercises tool use, file creation and verification before a larger project. [First session →](docs/guide/Getting-Started.md)

## See how the agent works

The **Harness** is everything around the model: prompts, memory retrieval, tool contracts, workflows and checkpoints. **Kanban** puts the task board and these controls in one place.

![Kanban Harness map with typed nodes, connections and an editable settings inspector](assets/docs/harness.png)

Use the **Core map** to understand built-in stages and edit their exposed settings, prompts and schemas. Create executable workflows with supported nodes and connections. Colors identify code, settings, prompts, schemas, tools and checkpoints; built-in code connections are explanatory, not arbitrary executable wiring.

Import and export `.pandora-harness.json` bundles to share eligible workflows, skills, templates and tuning without transferring project memories. Review the changes and dependencies before importing. [Harness quickstart →](docs/guide/Harness-Quickstart.md) · [Sharing tutorial →](docs/guide/Sharing.md) · [Advanced reference →](docs/guide/Harness.md)

The guides follow the current source, including features prepared for the next release. The [sharing tutorial](docs/guide/Sharing.md) also covers complete Project Examples, which include selected files and a starting prompt. For ideas, see [three projects to build and share](docs/guide/Project-Examples.md). Check your installed version before following newer controls.

Try [Orbit Garden](docs/guide/Orbit-Garden.md), a supplied offline project with an importable build-and-preview workflow. The [Code workspace guide](docs/guide/Code-Workspace.md) covers editing with your agent, the optional IDE and playing supported games through the VM preview.

## Separate agents, shared installed models

Use **Manage agents** to create a clean profile or save a private `.pandora-agent` backup. Profiles keep memory, identity, projects and workflow progress together while reusing installed models and runtimes.

![Agent profiles: create, import, export and set up an independent sandbox](assets/docs/agent-profiles.png)

A backup restores into a **new, inactive profile**. Set up its separate sandbox, review models and connections, then choose when to resume saved work. Model weights and managed credentials are excluded; the archive contains private work and is **not encrypted**. Use a Harness bundle to share capabilities with someone else. [Backup, restore and move between machines →](docs/guide/Agent-Profiles.md)

## Turn saved work into project sites

The **Status Page** button opens local project updates. Its **Profile** link shows selected completed work. Saved tables, artifacts and verification records supply the content, so the agent does not spend extra turns maintaining HTML.

<table>
<tr><td width="50%"><a href="assets/docs/project-site-blueprint.png"><img src="assets/docs/project-site-blueprint.png" alt="Blueprint project site showing saved values and uncertainty ranges"></a></td><td width="50%"><a href="assets/docs/project-site-sculpture.png"><img src="assets/docs/project-site-sculpture.png" alt="Sculpture House project site showing an interactive relationship chart"></a></td></tr>
<tr><td><strong>Blueprint</strong> · the default theme</td><td><strong>Sculpture House</strong> · an alternate theme</td></tr>
</table>

*Actual template views with synthetic demonstration values. These charts illustrate the interface, not research findings or investment results. Click either image for a larger view.*

Explore numeric comparisons and saved ranges, sort tables, open documents, or view supported design artifacts with galleries and 3D previews. Choose a theme in **Settings → Workspace**. The sites remain local unless you separately publish them. [Feature tour →](docs/guide/Feature-Showcase.md)

## Keep memory and connections under your control

**Memory** holds conversations, notes and Kuzu-backed knowledge. **Settings → Connections** groups web access, allowed sites, browser interaction, email and optional knowledge imports. Network permissions start off; managed credentials are separate from project data and are not included in agent backups.

<details>
<summary><strong>See Memory and Connections</strong></summary>

![Memory: conversation history, searchable knowledge and selected records](assets/docs/memory.png)

![Connections: separate permissions for allowed websites, interaction, email and knowledge bridge](assets/docs/settings-connections.png)

</details>

Use **Agent Browser** to watch permitted web interactions. Use **Private file** for temporary analysis; use credential references for sign-ins instead of putting passwords in prompts. [Connections and permissions →](docs/guide/Connections.md)

## Compare models and Harness changes

The ARC visual trial interface separates **Set up**, **Watch** and **Results**. Review progress by level and compare moves, elapsed time, outcomes and technical failures alongside the saved hardware/model/runtime configuration.

<details>
<summary><strong>See trial setup and its Harness map</strong></summary>

![ARC visual trial setup with protocol, model, attempt and observer controls](assets/docs/arc-trials.png)

![Visual trial Harness: observation, scoped recall, decisions, validation and checkpoints](assets/docs/harness-visual.png)

*Setup and flow views only; no trial has been run for these screenshots.*

</details>

Local practice, offline rehearsal and online competition are distinct. Carried notes make a run a learning experiment; a separate vision observer makes it a composed system. Compare like-for-like protocols. No competition certification or benchmark score is claimed here. [Benchmarking guide →](docs/guide/ARC-Benchmarks.md)

## What's new in v1.2.0

- Separate profiles, portable private backups and explicit sandbox restore/resume.
- A consolidated Settings workspace, searchable controls and Basic/Advanced organization.
- Automatic project sites with interactive numeric views and shared themes.
- Broader native Mac setup paths and clearer capability checks for optional components.
- More visible, editable and shareable Harness workflows.

[Release notes and checks →](docs/guide/Release-v1.2.0.md) Software installation checks do not establish model inference quality or speed.

## Documentation and contributing

| Learn the app | Configure and extend it |
| --- | --- |
| [Documentation home](docs/guide/Home.md) | [Harness quickstart](docs/guide/Harness-Quickstart.md) |
| [Getting started](docs/guide/Getting-Started.md) | [Profiles and backups](docs/guide/Agent-Profiles.md) |
| [Practical workflows](docs/guide/Workflows.md) | [Connections and permissions](docs/guide/Connections.md) |
| [Screenshot tour](docs/guide/Feature-Showcase.md) | [Source and development guide](docs/guide/Agent-Guide.md) |
| [Windows installation](docs/guide/Installation.md) · [macOS](docs/guide/macOS.md) | [ARC protocols and reporting](docs/guide/ARC-Benchmarks.md) |

[Report an issue](https://github.com/willmakes1/Pandora-Station/issues) with your OS, app version, model/backend and steps to reproduce it. Remove personal data and credentials from logs before sharing them. Focused fixes, documentation and reproducible model/runtime reports are welcome.

Public packages exclude developer memories, projects, trial histories, credentials, recordings and model weights. Your agent data stays local by default; services you enable can send data outside the machine. Review generated code, designs and machine instructions before using them.

Original code and documentation use [0BSD](LICENSE). Original artwork is CC0 where contributors hold the rights. Third-party software, models and character rights retain their own terms; PyQt's GPLv3 obligations apply to redistribution of the combined application. See [LICENSES](LICENSES/) and the included upstream notices.

