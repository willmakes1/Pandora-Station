<div align="center">

# ♦ Pandora Station

**A desktop workbench for local AI agents.**

Run tasks. Inspect the work. Shape the agent's tools, memory and workflows.

[![Release](https://img.shields.io/github/v/release/willmakes1/Pandora-Station?color=b32f49&label=release)](https://github.com/willmakes1/Pandora-Station/releases/latest)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20macOS-3574b9)](docs/guide/Installation.md)
[![Original code license](https://img.shields.io/badge/original%20code-0BSD-66717e)](LICENSE)

[**Downloads**](https://github.com/willmakes1/Pandora-Station/releases/latest) · [**Install**](docs/guide/Installation.md) · [**Wiki**](https://github.com/willmakes1/Pandora-Station/wiki) · [**Harness guide**](docs/guide/Harness.md) · [**ARC trials**](docs/guide/ARC-Benchmarks.md)

</div>

![Pandora Station workspace: conversation, avatar and live activity](assets/docs/workspace.png)

*Actual application interface with demonstration data. Screenshots illustrate the UI, not benchmark results.*

Pandora Station brings local models, persistent knowledge, sandboxed tools and a visual workflow editor into one Python/Qt application. Give an agent a task, follow its agenda, inspect its outputs and change the instructions and settings behind its work.

**Pandora Station is the platform. HarleyQwen is the starter agent**, shown as **Harley** in the interface. Customize her name, persona and supported models to build your own setup. Optional independent activity and self-assessment support experiments in recursive self-improvement; they are not a claim of reliable autonomous improvement.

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

Choose your platform: [Windows installer](https://github.com/willmakes1/Pandora-Station/releases/tag/v0.2.0) · [Mac package](https://github.com/willmakes1/Pandora-Station/releases/download/v0.2.1/Pandora-Station-macOS-v0.2.1.zip) · [Mac installation guide](docs/guide/macOS.md).

### Windows

**Windows x64 · WSL2 · internet for initial setup.** Model size and runtime determine RAM, GPU and storage requirements. Model inference is local; optional online services are configured separately.

1. [Download the Windows installer ZIP](https://github.com/willmakes1/Pandora-Station/releases/tag/v0.2.0) and extract it fully. GitHub's automatic source ZIP is **not** the installer.
2. Run **Pandora.cmd → Install Pandora Station and its workspace**. Review software downloads and choose workspace capacity. If needed, use **Enable WSL**, reboot, then **Repair an installation**.
3. Open **Models → Setup**. Review detected hardware, recommended settings and download sizes; approve the models you want.
4. Select a cached model in **Agent Config**, then choose **Harley → Activate**.

The private workspace disk defaults to **32 GiB**; model storage is separate. No model weights are bundled. Speech and independent activity start disabled. [Installation, disk sizing and troubleshooting →](docs/guide/Installation.md)

### macOS

**macOS 13+ · Apple Silicon or Intel · native Python 3.12.** Extract the [Mac package](https://github.com/willmakes1/Pandora-Station/releases/download/v0.2.1/Pandora-Station-macOS-v0.2.1.zip), then run these commands from its folder:

```bash
bash Pandora.command setup
bash Pandora.command runtime
bash Pandora.command launch
```

Setup asks before installing software; model approval remains in **Models → Setup**. The runtime command uses an existing Homebrew installation for llama.cpp. For isolated Python, Blender and document tools, install Lima and run `bash Pandora.command workspace`. [Prerequisites, disk sizing and troubleshooting →](docs/guide/macOS.md)

Mac support is not full Windows feature parity: Windows Strata/CUDA packages, native image/mesh-generation runtimes, speech installers, host desktop control and the Windows email credential backend are not supported on Mac in this release. The native desktop, local reasoning and Linux creative-workspace paths are provided; consult release notes for actual validation coverage.

### Try one complete task

Send this in the **Prompt** tab:

> Create a Python command-line tool that converts Celsius to Fahrenheit. Save the source and usage instructions in the workspace. Run it with 0, 100 and -40 Celsius, and tell me where to find the files and results.

Follow the work in **Kanban**, then open **VM Files** to inspect the saved files. The expected outputs are **32, 212 and -40 °F**. This exercises the task → tool → file → verification path before you add more complex workflows. [First session and everyday controls →](docs/guide/Using-Pandora.md)

<details>
<summary><strong>Developers: run from source</strong></summary>

On **Windows**, install **Python 3.13 x64**, clone this repository, then run **Pandora.cmd → Set up core Python dependencies**. Approve the downloads and choose **Open Pandora Station**.

```powershell
git clone https://github.com/willmakes1/Pandora-Station.git
cd Pandora-Station
.\Pandora.cmd
```

On **Mac**, clone the repository and follow the [Mac guide](docs/guide/macOS.md) using `Pandora.command`; do not use the Windows launcher or copied Windows environments.

The Windows source setup creates `.venv` from `requirements.txt` for the desktop application. The complete WSL workspace and native inference programs require the installer packet; source setup alone does not provision them. Optional components use their supported setup flows. [Source layout and development guide →](docs/guide/Agent-Guide.md)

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

## What's new in v0.2.1

- Native Mac setup, launch and diagnostics with explicit download approval.
- Apple Silicon/Intel runtime discovery and hardware-aware starting settings.
- Isolated Lima workspace setup for Python, Blender and document tools.
- Platform-specific capability checks and Mac installation documentation.

Existing Windows v0.2.0 downloads remain available. [v0.2.1 release notes →](https://github.com/willmakes1/Pandora-Station/releases/tag/v0.2.1)

### v0.2.0 foundations

- Integrated Kanban, visual Harness editing, and prompt/schema revision controls.
- Shareable Harness configurations and clearer task and trial views.
- Improved tool validation, memory handling and prediction/outcome feedback.
- Neutral starter defaults, optional user-configured email and a local knowledge-export bridge.

[Release notes and downloads →](https://github.com/willmakes1/Pandora-Station/releases/tag/v0.2.0)

## Documentation

| Start here | Go deeper |
| --- | --- |
| [Install and choose models](docs/guide/Installation.md) | [Edit workflows, prompts and schemas](docs/guide/Harness.md) |
| [Use the workspace and inspect outputs](docs/guide/Using-Pandora.md) | [Run and compare ARC trials](docs/guide/ARC-Benchmarks.md) |
| [Browse the wiki](https://github.com/willmakes1/Pandora-Station/wiki) | [Understand the source and contribute](docs/guide/Agent-Guide.md) |

## Data, status and licenses

Public packages start clean: no developer projects, memories, trial histories, credentials, recordings or model weights. Agent data is stored locally by default; configured email and online services can send data. Email uses your own account, and the knowledge bridge reads a local export you choose.

**Pandora Station is under active development.** Model/runtime compatibility and output quality vary. Review generated code, designs and machine instructions before using them. [Report a reproducible issue](https://github.com/willmakes1/Pandora-Station/issues) with versions and relevant errors, after removing private data.

Original code and documentation use [0BSD](LICENSE). Original artwork is CC0 where contributors hold the rights. Third-party components, models and character rights retain their own terms; PyQt's GPLv3 obligations apply to redistribution of the combined application. See [LICENSES](LICENSES/) and the included upstream notices.
