# Build and edit workflows

Use **Kanban** to follow your agent's work, inspect its Harness, or build a reusable sequence of tools. Start with one saved file and one operation; add branching after the first run works.

![Kanban Harness editor with a selected node and its controls](../../assets/docs/harness.png)

*Actual interface with demonstration data. This screenshot shows the core map, not a completed agent project.*

## Three things you can see in Kanban

| Area | Purpose | What an edit changes |
| --- | --- | --- |
| **Board** | Tasks in Queued, In progress and Completed. | Goals, priorities, dependencies and status. Moving a card does not execute work. |
| **Core map** | Installed stages around the model: memory, reasoning, validation, tools and assessment. | Declared settings and eligible prompts. Its connections describe application code and cannot be rewired here. |
| **Workflows** | Saved, executable sequences of registered tools. | Nodes, input bindings, branches and checkpoints for future runs. |

Choose **Basic** for records and **Advanced** for the **Node editor** and **Prompts & schemas**. In Advanced, **Show tasks** brings the board above the editor. Drag the dividers, or hide **Blocks** and **Details**, to give the canvas more room. These controls only change the view.

## Inspect model settings

Open **Kanban → Advanced → Node editor** and select the **Core map**. These nodes edit the same settings as **Agent Config**.

| Select | Inspect or change |
| --- | --- |
| **Reasoning** | Context, token ceilings and [routine effort](Limits-Reference.md#thinking-and-generation). Choose `inherit` to keep the main level. |
| **Runtime and cache** | Main reasoning effort, [Qwen4 runtime and batch sizes](Qwen4-Tuning.md#tune-one-setting-at-a-time). |
| **Limits & context** | Working memory counts, image tokens and text limits. **More → Limits & context** opens the labeled controls. |

Review the proposed changes before applying them. To test the effect, start a [new ARC batch](ARC-Benchmarks.md#compare-runs). To send someone the settings, select them in [Export Harness](Sharing.md). The recipient reviews the changes locally.

## First workflow: inspect a saved file

This small example reads an existing artifact and stops for review. It needs a working sandbox and a real file under `/data`; use **VM Files** to find one. It does not create the file.

1. Open **Kanban → New workflow**. Give it a short title, such as `Inspect an output`.
2. In **Blocks**, search for **Inspect artifact** (`inspect_artifact`). Double-click it or drag it onto the canvas.
3. Select the node. In **Details**, set `path` to your existing artifact's sandbox path. Keep **Start here** checked for this first node.
4. Add a **Checkpoint**. Give it a description such as `Review the saved-file result`.
5. Drag from the operation's **next** output to the checkpoint's input.
6. Open **Settings…**. Keep **Managed by → User** while learning. Set **Lifecycle → Active**, then close Settings with **OK**.
7. Click **Save**. Saving validates the graph and tool fields; wait for the saved confirmation.
8. Switch to **Basic → Workflows**, select the workflow, then **Run**. Leave **Task → Standalone run**. This fixed-path version needs no linked inputs; the run dialog's **Basic** view says so.
9. Open **Runs**, select the resulting record and inspect **Overview**, **Record** or **Open**. Check the actual result and path.

The final checkpoint completes this graph. A checkpoint with an outgoing connection pauses the run; select that run and use **Run** again to continue after it. Saving or activating a definition never starts it automatically.

```mermaid
flowchart LR
    F[Existing sandbox file] --> O[Inspect artifact]
    O --> C[Checkpoint]
    C --> R[Review saved result in Runs]
    style O fill:#193b58,stroke:#61a9ed,color:#fff
    style C fill:#4a381b,stroke:#e8b960,color:#fff
```

## Reuse it with different inputs

Replace a fixed parameter with an input link so the same workflow can inspect different files:

1. Edit the workflow and select its operation.
2. Under **Inputs from prior steps**, click **Add link**.
3. Set **Parameter → path**, **Source → Run input**, **JSON pointer → /artifact**, **Format → Value**. The Step field is unused for a run input.
4. **Save**. On the next **Run**, the dialog's **Basic** view shows an **Artifact** field. Enter your real file path. The suggested value comes from the saved node; review it before running.

**Advanced** keeps the full input object available. The same value looks like this there:

```json
{"artifact":"/data/example/results.json"}
```

The linked value replaces the fixed path at execution. For output from an earlier operation, choose **Source → Step result**, select that step, then enter a pointer into its saved receipt. Inspect a real receipt first; the editor cannot guess its structure.

Basic uses the registered tool's field types: text, numbers, choices and booleans use compact controls; arrays and objects use multiline JSON. Nested bindings also stay as JSON so their structure is preserved. Additional fields entered in Advanced survive switching views. A binding to the whole input object opens Advanced directly. Input errors identify the consuming step and input path; the ordinary tool and reference checks still apply.

| Setting | Meaning |
| --- | --- |
| JSON pointer | A location in an object, such as `/artifact` or `/result/id`. Empty means the whole object. |
| **Value** | Keeps the original type: text, number, array or object. |
| **JSON text** | Serializes an object into text for a tool parameter that expects a JSON string. |

Missing required inputs stop the step. Unchecking an input leaves it out; it does not make a required binding optional. Links do not evaluate Python or expressions, and they do not generate missing information. Complex requests can still require structured JSON; the form does not replace the tool contract.

## Add decisions and review points

An **operation** runs one registered tool. A **branch** compares a saved operation receipt. A **checkpoint** saves the position and yields control.

For a branch, set **source** to an earlier operation, **pointer** to the receipt field, and **operator** to `equals`, `not_equals`, `exists` or `truthy`. Equality comparisons also need a JSON **value**. Wire both **true** and **false** outputs.

```mermaid
flowchart LR
    A[Read saved result] --> B{Field meets criterion?}
    B -->|true| C[Next operation]
    B -->|false| D[Checkpoint: review missing evidence]
    C --> E[Checkpoint: review output]
    style B fill:#44233f,stroke:#d789c8,color:#fff
    style D fill:#4a381b,stroke:#e8b960,color:#fff
    style E fill:#4a381b,stroke:#e8b960,color:#fff
```

This diagram is a pattern: choose fields from your actual receipts. A tool failure stops the run before a later branch; a branch is not an exception handler. Each output port takes one connection, every node must be reachable, and every repeating path must include a checkpoint. Nested Harness/action-sequence blocks are not supported.

## Guidance, files and ownership

| Control | Use it for |
| --- | --- |
| Workflow **Phase…** | Optional reusable guidance and completion criteria. These describe how to use the workflow; they do not add a model call or force phase switching. |
| **Settings… → Resources** | Declare extra sandbox files or folders the workflow needs, using `/work/…` or `/data/…` paths. Removing a declaration does not delete a file. See [sharing](Sharing.md) for packaging the actual files. |
| **Settings… → Managed by** | User keeps agent edits locked. Shared or the agent's name grants that agent permission to edit this definition. Execution permissions remain separate. |
| **Settings… → Lifecycle** | Draft for work in progress, Active for new runs, Archived to retain a definition without starting new runs. |

**More → Phase starters…** opens reusable drafts. The research phase starters accept a `request` object, execute one request and checkpoint. Other starters can include several operations and review points. Inspect their input links before running: a starter is a recipe to configure, not an automatic end-to-end project.

Agent-created workflows use the same graph validation and revision history. They are agent-managed by default; imported and user-created definitions remain user-managed unless you grant access. Origin and management are separate labels.

## Save, review and share

- **Save** validates and persists the draft. **Reset draft** discards edits back to the last saved definition. Settings and Phase dialogs still require the editor's final Save.
- **Make copy** creates a linked draft without changing the original. **History…** shows revisions; restoring creates a new draft. Existing runs keep their saved workflow revision.
- **Runs** contains execution receipts. A linked task must already be in progress; choosing it in **Workflow inputs** does not change the agenda. Visual trials and manual workflow runs cannot run simultaneously through this control.
- **Share → Export Harness…** shares reusable definitions and supported tuning. **Share → Export project as example…** can also carry project files and supporting material. Follow [Share your work](Sharing.md) to choose the right package.

For core instructions, open **Advanced → Prompts & schemas**. Select an editable entry, review **Changes from default**, then **Save changes**. Read-only entries remain fixed. Use **More → Pending changes** for changes waiting on a safe boundary. Existing trials retain their frozen prompt snapshots.

[Three project examples](Project-Examples.md) · [Everyday projects](Workflows.md) · [Limits & context](Limits-and-Context.md) · [Harness reference](Harness.md) · [Guide home](Home.md)
