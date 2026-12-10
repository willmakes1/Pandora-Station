# Harness

Open **Kanban** to see the compact task board above the embedded **Harness editor** and **Prompts & schemas**. Drag the divider to give the board or editor more room.

Use the board to follow work, the graph to inspect the agent's stages and build supported workflows, and the prompt/schema library to customize eligible instructions and contracts. The installed core flow remains host-controlled.

![Kanban and the visual Harness editor with demonstration tasks](../../assets/docs/harness.png)

*Actual application UI with sample tasks and the core Harness map. This capture does not show an executed workflow.*

## Tasks and verification

Open a task to inspect its details, dependencies and verification requirements. Dragging it between columns changes its state; it does not execute a tool. Completed work still needs evidence. **Focus next** schedules a ready item at the next safe assessment boundary.

## Read and edit the graph

The core graph explains the installed conversation, memory, reasoning, tool and self-assessment stages. Its labels distinguish the categories below; color is an additional cue.

| Category | Color | Meaning |
| --- | --- | --- |
| Core code | Rose | Installed behavior shown for inspection. |
| Settings | Green | Supported typed configuration controls. |
| Prompts | Purple | Registered instruction blocks. |
| Schemas | Cyan | Structured contracts enforced by the host. |
| Tools | Blue | Available operations and their contracts. |
| Checkpoints | Amber | Places where execution can yield. |
| Branches | Pink | Decisions based on actual operation receipts. |

The graph is not a general source-code editor. Use its supported setting controls and the prompt/schema library for editable values. Staged setting changes show conflicts and restart requirements before application.

A workflow graph supports operation, branch and checkpoint nodes. Connect their ports to define the flow. Saving a workflow does not run it. Execution retains the ordinary permissions, validation and cancellation controls. Interrupted side effects are not silently replayed.

The visual loop includes **Predict**, **Compare** and **Reconsider**. These expose model-authored expectations and reviews against observed execution. They are not verified facts, and an interrupted sequence does not automatically count as a failed prediction.

## Prompts and schemas

Search by name, area or source file, or filter the categorized library. Each selection identifies its source and whether an override is editable. Prompt text, schema fields and JSON source have appropriate editor views. Generated context and storage definitions remain read-only.

Use **Changes from default** to inspect a draft and **Save changes** to create a revision. **Version history** can load an older revision as a draft; save it to apply it. **Restore default** removes the saved customization. Navigation and closing protect unsaved drafts, while filtering keeps the current editor open.

Overrides remain bound to the source and saved revision they were created from. If another editor or a source update causes a conflict, review it before saving again. Schema edits must preserve required execution constraints and pass the host validator. These edits do not rewrite user requests or observations.

Prompt changes affect future requests. Running trials retain their frozen template snapshot.

## Share a Harness package

**Export Harness** and **Import Harness** use `.pandora-harness.json` packages. Review the selected workflows, skills, supported settings and eligible instruction/schema overrides before sharing.

Packages exclude model weights, host implementations, device assignments, persona records, conversation/project memories and generated files. Custom code and instructions can still contain private text, so inspect them yourself.

Import checks contracts, source hashes and compatibility. Conflicting existing definitions are preserved, and new learned skills start disabled. Importing does not execute workflows, download dependencies or start an agenda.

Related: [Using Pandora Station](Using-Pandora.md) · [ARC Benchmarks](ARC-Benchmarks.md).
