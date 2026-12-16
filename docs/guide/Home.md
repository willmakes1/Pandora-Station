# Pandora Station guide

Pandora Station is a desktop workbench for local AI agents. Choose a model, give the agent a task, and inspect its files, tools and saved work. Harley is the starter persona; you can rename it or create a separate agent.

These guides cover **v1.2.0**. Start with installation, then choose the tools and workflows you need. [What's new and downloads](Release-v1.2.0.md).

## Start here

| I want to… | Open |
| --- | --- |
| Install and send my first task | [Getting started](Getting-Started.md) · [Windows](Installation.md) · [macOS](macOS.md) |
| See the interface before installing | [Visual tour](Feature-Showcase.md) |
| Plan and follow a project | [Practical workflows](Workflows.md) |
| Try a research, CAD or game project | [Three project examples](Project-Examples.md) |
| Import a demo and see the result | [Try Orbit Garden](Orbit-Garden.md) |
| Code together or play an app in the VM | [Code workspace and live previews](Code-Workspace.md) |
| Let the agent research or use a website | [Connections and browser access](Connections.md) |
| Understand or edit the agent's workflow | [Harness quickstart](Harness-Quickstart.md) |
| Review completion, timing and reusable lessons | [Improve](Improve.md) |
| Give someone a workflow or complete project | [Sharing: choose, export, import](Sharing.md) |
| Back up my agent or create a clean one | [Agents and private backups](Agent-Profiles.md) |
| Run visual game experiments | [ARC benchmarks](ARC-Benchmarks.md) |
| Find a control or update a running task | [Daily use](Using-Pandora.md) |

## Tasks, workflows and agents

| Term | What it means | Where to use it |
| --- | --- | --- |
| **Task** | The result you want, its current status and saved progress | Kanban board |
| **Workflow** | Reusable steps connecting tools, branches and checkpoints | Kanban → Harness |
| **Harness** | The prompts, tools, memory and rules around the model | Core map, prompts/schemas and workflow settings |
| **Agent profile** | An identity with its own memory, projects and settings | Manage agents |

Start with a task. Use a workflow when you want repeatable steps. Export those steps to share a method, or export a whole project to include its files and context. Use a private agent backup when you want the identity and history too.

[Edit a first workflow →](Harness-Quickstart.md) · [Choose an export →](Sharing.md) · [Restore an agent →](Agent-Profiles.md)

![Choose a Harness, Project Example or private Agent Backup](../../assets/docs/sharing-guide.svg)

## How the pieces fit

```mermaid
flowchart LR
    U[Your request] --> A[Pandora agent loop]
    M[Profile memory and saved work] <--> A
    A <--> R[Selected model runtime]
    A --> V[Validate tool call and permissions]
    V --> S[Separate Linux sandbox<br/>Python, Blender, CAD, documents]
    V --> W[Allowed web and connected services]
    V --> G[Optional local image and speech models]
    S --> E[Saved files and execution results]
    W --> E
    G --> E
    E --> A
    E --> D[VM Files, Images, Kanban<br/>Progress and Profile sites]
```

The model proposes actions. Pandora checks the tool contract and permissions, executes the accepted call, and returns the observed result. A saved claim and a successful execution receipt are different evidence; inspect the actual output before relying on it.

## What is useful here

- **Inspect the harness.** The core map shows the agent loop; supported prompts and settings are editable. Separate workflow graphs connect reusable tool steps.
- **Keep agents separate.** Each profile has its own identity, memory and projects, with a separately configured sandbox. Installed model files can be reused.
- **Keep work inspectable.** Task records, saved files, tool receipts and trial reports make it easier to see where progress stopped.
- **Reuse capabilities.** Harness bundles transfer reviewed workflows, skills and tuning without packaging personal project memories.
- **Present saved work.** Local Progress and Profile sites use selectable templates, tables and supported artifact previews, reducing the need for HTML-maintenance turns.

These are application features, not a claim that every model will solve every task. Start with a small deliverable you can check, then increase complexity.

Advanced reference: [Harness mechanisms](Harness.md) · [Coding-agent guide](Agent-Guide.md).
