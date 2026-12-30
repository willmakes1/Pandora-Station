# Pandora Station guide

Pandora Station integrates local inference, persistent memory, sandbox tools and editable workflows. **HarleyQwen** is the default agent; rename it in **Persona Lab** or create a separate profile.

[**Install on Windows**](Installation.md) · [**Install on Mac**](macOS.md) · [First session](Getting-Started.md) · [What's new in 2.3.4](Release-v2.3.4.md)

![Main workspace with Prompt on the left and the full-height model stream on the right](../../assets/docs/station.png)

## Start here

| You want to | Open |
| --- | --- |
| Give the agent a task and find its files | [First task](Getting-Started.md) · [Everyday controls](Using-Pandora.md) |
| Choose a Qwen4 download or tune memory use | [Model and runtime settings](Qwen4-Tuning.md) |
| Configure Dory loops, Lookup Drafting or Shared Q4 lanes | [Dory 2.0 CUDA engine](Dory2-Engine.md) |
| Try an optional local controller alongside the reasoner | [Fast controller · experimental](Fast-Controller.md) |
| Set reasoning effort and read limits | [Effort modes](Qwen4-Tuning.md#choose-reasoning-effort) · [Limits and context](Limits-and-Context.md) |
| Watch an agent code, then play a build | [Mothlight and live previews](Code-Workspace.md) · [Visual tour](Feature-Showcase.md) |
| Import an offline example | [Orbit Garden](Orbit-Garden.md) |
| Plan a research, design or coding project | [Workflows](Workflows.md) · [Three examples](Project-Examples.md) |
| Give the agent access to a site or email | [Connections and credentials](Connections.md) |
| Compare answers across two machines | [Swarm preview](Swarm.md) · [Pair a worker](SWARM_SETUP.md) |
| Follow a project or change its workflow | [Kanban and the Harness](Harness-Quickstart.md) |
| Share a workflow or a project | [Export and import](Sharing.md) |
| Save a private backup or switch profiles | [Manage agents](Agent-Profiles.md) |
| Compare vision models on interactive tasks | [ARC benchmarks](ARC-Benchmarks.md) |

## Tasks, workflows and agents

A **task** describes an outcome and tracks progress. A **workflow** is a set of steps you can run again. An **agent profile** holds its own settings, memory and work. A new profile can reuse installed models while starting with a clean history.

## How the pieces fit

The **harness** is the part of Pandora Station that connects the model to tools, memory and your instructions.

![Agent loop from a request and saved context to the model, checked tool calls, observed results and a decision to revise, pause or finish](../../assets/docs/harness.svg)

The model proposes an action. Pandora validates its arguments, permissions and relevant revisions, executes the tool and returns the result. Saved files, observations and compact working memory support the next decision. Execution success and task completion are tracked separately.

Open **Kanban** to see the current task. The **Core map** shows how the built-in stages connect. For repeatable work, use the workflow editor to connect supported operations.

[Harness reference](Harness.md) · [Development guide](Agent-Guide.md) · [Release history](Release-v2.3.4.md#release-history)

## Dory 2.0 on CUDA

Pandora Station includes a **Windows x64 / NVIDIA CUDA** engine with configurable loop depth, independent thinking controls, experimental **Lookup Drafting** and **Shared Q4 lanes**. Model sources include Q8_0 and stock-lineage Q4_K_M; Shared Q4 derives Q4_0 when Q8 is the source. The Windows installer includes the runtime; model weights are a separate download. This custom engine has no Linux or macOS backend. [Settings and measured performance](Dory2-Engine.md).
