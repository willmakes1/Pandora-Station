<div align="center">

# ♦ Pandora Station

**A desktop workbench for local AI agents.**

Run tasks. Inspect the work. Shape the agent's tools, memory and workflows.

[![Release](https://img.shields.io/github/v/release/willmakes1/Pandora-Station?color=b32f49&label=release)](https://github.com/willmakes1/Pandora-Station/releases/latest)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20macOS-3574b9)](docs/guide/Installation.md)
[![Original code license](https://img.shields.io/badge/original%20code-0BSD-66717e)](LICENSE)

[**Download v0.3.0**](https://github.com/willmakes1/Pandora-Station/releases/tag/v0.3.0) · [**Install**](docs/guide/Installation.md) · [**Wiki**](https://github.com/willmakes1/Pandora-Station/wiki) · [**Harness guide**](docs/guide/Harness.md) · [**ARC trials**](docs/guide/ARC-Benchmarks.md)

</div>

![Pandora Station workspace: conversation, avatar and live activity](assets/docs/workspace.png)

*Actual application interface with demonstration data. Screenshots illustrate the UI, not benchmark results.*

Pandora Station brings local models, persistent knowledge, sandboxed tools and a visual workflow editor into one Python/Qt application. Give an agent a task, follow its agenda, inspect its outputs and change the instructions and settings behind its work.

**Pandora Station is the platform. HarleyQwen is the starter agent**, shown as **Harley** in the interface. Customize her name, persona and supported models to build your own setup. Optional independent activity and self-assessment support experiments in recursive self-improvement; they are not a claim of reliable autonomous improvement.

## Development candidate

The current source includes these additions for the next release. **Published v0.3.0 downloads are unchanged**; this candidate has not been published as a new release.

- **Separate agent profiles and private backups.** Keep identity, memory and projects together while reusing installed models from a shared cache. Share reusable capabilities separately through Harness bundles.
- **Consolidated Settings.** Activity, Connections and Workspace group autonomy, permissions, email, credentials and profile controls; Basic/Advanced retains the detailed settings.
- **Richer automatic project sites.** Explore saved tables, charts and supported artifacts in matched Progress and Profile views, without extra HTML-writing turns. Themes are selectable; Blueprint remains the default.

[**Getting started with this source candidate →**](docs/guide/Getting-Started.md) · [Profiles and private backups](docs/guide/Agent-Profiles.md)

<details>
<summary><strong>See the candidate Settings and profile manager</strong></summary>

![Settings groups web permissions, allowed sites, email and knowledge connections](assets/docs/settings-connections.png)

![Agent profiles keep private work separate while sharing installed models](assets/docs/agent-profiles.png)

*Actual widgets with empty, synthetic demonstration profiles. No personal data, completed agent work or benchmark results are shown.*

</details>

## Why Pandora Station

Its strength is the combination of **local execution, visible agent behavior and editable workflows** in one desktop workspace:

- **Inspect and tune the Harness.** A node graph connects the core stages with supported settings, prompt/schema editors and revision history. See which controls are editable and which behavior belongs to installed code.
- **Build memory that lasts beyond a chat.** Local Kuzu knowledge-graph memory and searchable skills support ongoing projects. Retrieve relevant knowledge without copying the entire library into each request.
- **Share how the agent works.** Harness packages transfer eligible workflows, skills and settings while keeping the recipient's persona, projects, memories and models separate.
- **Check actions against evidence.** Tool contracts, execution receipts, checkpoints and prediction/outcome review help surface failures and revisit assumptions. Kanban makes the work inspectable.
- **Experiment with the complete system.** Supported Strata, llama.cpp and Ollama setups, visual trials and recorded runtime/hardware settings let you study model and Harness changes together. Architecture and vision support vary by backend.

These are features you can inspect and use today. Performance depends on the model, hardware and task; no head-to-head superiority is claimed.

## What you can build

| Work | Tools and visibility |
| --- | --- |
| **Code and applications** | Run Python in the private workspace, inspect files and tests, and preview supported HTML output. |
| **Documents and presentations** | Create PDFs, spreadsheets and slide decks from project material, then inspect the saved deliverables. |
| **Visual and 3D projects** | Combine image generation with Blender/CAD work, references and renders. Required software and models are installed separately. |
| **Your own agent workflows** | Track tasks in Kanban; edit supported prompts, schemas and settings; share a Harness configuration. |
| **Model and Harness experiments** | Run visual trials, inspect per-level results and compare recorded model, runtime and hardware configurations. |

Capabilities depend on the installed tools and model. A completed task label is a starting point for review: open the files and check the execution or verification evidence.

## Get started

| Platform | Download | Start here |
| --- | --- | --- |
| **Windows x64 + WSL2** | [Windows installer](https://github.com/willmakes1/Pandora-Station/releases/download/v0.3.0/Pandora-Station-Windows-v0.3.0.zip) | Extract; run `Pandora.cmd` and choose **Install Pandora Station and its workspace**. [Windows guide](docs/guide/Installation.md#install-the-windows-package) |
| **macOS 13+, Apple Silicon or Intel** | [Mac package](https://github.com/willmakes1/Pandora-Station/releases/download/v0.3.0/Pandora-Station-macOS-v0.3.0.zip) | Install native Python 3.12; run `bash Pandora.command setup`. [Mac guide](docs/guide/macOS.md) |
| **Developers** | [Source package](https://github.com/willmakes1/Pandora-Station/releases/download/v0.3.0/Pandora-Station-Source-v0.3.0.zip) | Platform launchers and dependencies; [source guide](docs/guide/Agent-Guide.md). GitHub's automatic source archive is not the Windows installer. |

Then open **Models → Setup**, review the hardware profile and model sizes, and approve the downloads you want. Select an installed model in **Agent Config**, open your agent's workspace and click **Activate**. Internet is needed for initial downloads; model inference is local.

In the current source version, **Settings** groups Activity, Connections and Workspace controls. Use **Settings → Workspace → Manage agents…** to create a clean profile or back up an existing agent. [Profiles and private backups →](docs/guide/Agent-Profiles.md)

The private workspace disk defaults to **32 GiB**; model storage is separate. No model weights are bundled. Speech and independent activity start disabled. [Installation, disk sizing and troubleshooting →](docs/guide/Installation.md)

**Different hardware?** Choose **Auto**, **CPU only** or **Low memory**. Setup recommends a smaller model and context where appropriate, including local Ollama on macOS and Linux/WSL. GPU and optional creative-tool support varies by platform; Linux is a manual configuration path, not a packaged installer. [Hardware profiles →](docs/guide/Installation.md#hardware-profiles)

### Try one complete task

Send this in the **Prompt** tab:

> Create a Python command-line tool that converts Celsius to Fahrenheit. Save the source and usage instructions in the workspace. Run it with 0, 100 and -40 Celsius, and tell me where to find the files and results.

Follow the work in **Kanban**, then open **VM Files** to inspect the saved files. The expected outputs are **32, 212 and -40 °F**. This exercises the task → tool → file → verification path before you add more complex workflows. [First session and everyday controls →](docs/guide/Using-Pandora.md)

<details>
<summary><strong>Developers: run from source</strong></summary>

On Windows, install **Python 3.13 x64**, clone this repository, then run **Pandora.cmd → Set up core Python dependencies**. Approve the downloads and choose **Open Pandora Station**.

```powershell
git clone https://github.com/willmakes1/Pandora-Station.git
cd Pandora-Station
.\Pandora.cmd
```

This creates `.venv` from `requirements.txt` for the desktop application. The complete WSL workspace and native inference programs require the installer packet. On macOS use native Python 3.12 and `bash Pandora.command setup`, then add the local runtime and Lima workspace as described in the [Mac guide](docs/guide/macOS.md). Optional components use their platform's setup flows. [Source layout and development guide →](docs/guide/Agent-Guide.md)

</details>

## See and edit the Harness

The **Harness** is the machinery around the model: instructions, memory retrieval, tool contracts, workflows and checkpoints. **Kanban** brings these controls together with the task board.

![Kanban task board and visual Harness editor](assets/docs/harness.png)

- **Inspect the flow.** Labeled nodes distinguish core code, settings, prompts, schemas, tools and checkpoints.
- **Make focused changes.** Edit supported instructions and contracts, review differences and retain revision history. The graph does not make all application code editable.
- **Share the setup.** Export and import `.pandora-harness.json` packages without bundling project memories, generated files or model weights.

Saving a workflow does not execute it. Validation, tool permissions and cancellation still apply. [Explore the Harness →](docs/guide/Harness.md)

## Run visual benchmarks

**Trials → Set up → Watch → Results** provides a repeatable place to compare models and Harness configurations, including ARC visual game experiments. Keep moves, success, time and technical failures together when comparing runs.

<details>
<summary><strong>See the trial interface and protocol notes</strong></summary>

![Visual trial setup with demonstration data](assets/docs/arc-trials.png)

Local practice, offline rehearsal and the online competition protocol are distinct. Practice with carried notes is a learning experiment, not independent repeated evaluation. A separate vision observer makes the entry a composed system. No benchmark scores or competition certification are claimed here. [Read the protocol and reporting guide →](docs/guide/ARC-Benchmarks.md)

</details>

## What's new in v0.3.0

- Cleaner Basic/Advanced settings, a reorganized conversation workspace and a larger state view.
- Hardware profiles for smaller systems, CPU inference and platform-appropriate local runtimes.
- Optional agent browsing with allowed sites, a live monitor and separate interaction permission.
- Session-only file analysis and credential references that keep browser secrets out of model prompts.
- Clearer startup progress, more precise schema diagnostics and improved model/vision routing.

[Release notes and downloads →](https://github.com/willmakes1/Pandora-Station/releases/tag/v0.3.0)

## Documentation

| Start here | Go deeper |
| --- | --- |
| [First steps in the source candidate](docs/guide/Getting-Started.md) | [Profiles, private backups and shared models](docs/guide/Agent-Profiles.md) |
| [Install and choose models](docs/guide/Installation.md) | [Edit workflows, prompts and schemas](docs/guide/Harness.md) |
| [Install on macOS](docs/guide/macOS.md) | [Configure browsing and private inputs](docs/guide/Using-Pandora.md#optional-browser-and-private-inputs) |
| [Use the workspace and inspect outputs](docs/guide/Using-Pandora.md) | [Run and compare ARC trials](docs/guide/ARC-Benchmarks.md) |
| [Browse the wiki](https://github.com/willmakes1/Pandora-Station/wiki) | [Understand the source and contribute](docs/guide/Agent-Guide.md) |

## Data, status and licenses

Public packages start clean: no developer projects, memories, trial histories, credentials, recordings or model weights. Agent data is stored locally by default; configured email and online services can send data. Email uses your own account, and the knowledge bridge reads a local export you choose.

**v0.3.0 is under active development.** Model/runtime compatibility and output quality vary. Review generated code, designs and machine instructions before using them. [Report a reproducible issue](https://github.com/willmakes1/Pandora-Station/issues) with versions and relevant errors, after removing private data. Earlier releases remain available for reproducibility and existing download links.

Original code and documentation use [0BSD](LICENSE). Original artwork is CC0 where contributors hold the rights. Third-party components, models and character rights retain their own terms; PyQt's GPLv3 obligations apply to redistribution of the combined application. See [LICENSES](LICENSES/) and the included upstream notices.
