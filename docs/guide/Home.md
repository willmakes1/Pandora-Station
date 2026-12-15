# Pandora Station guide

Pandora Station is a desktop workbench for local AI agents. Choose a model, give the agent a task, and inspect its files, tools and saved work. Harley is the starter persona; you can rename it or create a separate agent.

These pages describe **v1.1.0**. Start with the [release notes and downloads](Release-v1.1.0.md). Earlier [v0.3.0 downloads](https://github.com/willmakes1/Pandora-Station/releases/tag/v0.3.0) remain available with their [version-specific notes](Release-v0.3.0.md).

## Start here

| I want to… | Open |
| --- | --- |
| Install and send my first task | [Getting started](Getting-Started.md) · [Windows](Installation.md) · [macOS](macOS.md) |
| See the interface before installing | [Visual tour](Feature-Showcase.md) |
| Make software, documents or a CAD design | [Practical workflows](Workflows.md) |
| Let the agent research or use a website | [Connections and browser access](Connections.md) |
| Understand or edit the agent's workflow | [Harness quickstart](Harness-Quickstart.md) |
| Share tools and workflows | [Harness import and export](Harness-Quickstart.md#share-a-capability) |
| Back up my agent or create a clean one | [Agents and private backups](Agent-Profiles.md) |
| Run visual game experiments | [ARC benchmarks](ARC-Benchmarks.md) |
| Find a control or update a running task | [Daily use](Using-Pandora.md) |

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
