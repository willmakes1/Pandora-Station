# Work with the Harness

The **Harness** is the code, instructions, tool contracts and saved workflows around the model. **Kanban** makes much of it visible. You can inspect how work is organized without changing it.

![Core Harness map and its selected-node controls](../../assets/docs/harness.png)

*Actual interface with demonstration data. The selected node exposes its supported settings; the image does not show a completed agent task.*

## Start with the right view

| View | What you can do |
| --- | --- |
| Task board | Inspect queued, active and completed work; edit priorities, dependencies and status. |
| **Core map** | Follow installed stages such as memory, reasoning, validation and self-assessment; edit supported controls. Core connections describe application code. |
| **New workflow** | Build an executable graph from registered operations, branches and checkpoints. |
| **Prompts & schemas** | Find registered instructions and contracts, inspect their origin, and edit eligible overrides. |

Use **Basic** for the task board and **Advanced** for the editor. **Show tasks**, the dividers, zoom controls and **Fit** adjust the view; they do not change the workflow.

## Inspect a task

1. Select its card and read **Overview** for the goal, status and recorded evidence.
2. Open **Record** when you need the saved fields; paging this view does not change model context.
3. Use **Edit** to change the task. **Focus next** requests it at the next assessment boundary.
4. Use **History…** to review revisions. Archive work you want retained but excluded from automatic resumption.

Moving a card to Completed does not run checks. A file path, execution result and your own review are more informative than the label alone.

## Make a small workflow change

For a saved workflow, use **Make copy** to create a draft before experimenting. Open the copy, inspect each operation's fields and connect supported ports. Keep the first version small: one operation, one check, then a checkpoint.

```mermaid
flowchart LR
    I[Task inputs] --> T[Registered operation]
    T --> B{Inspect its result}
    B -->|Expected result| C[Checkpoint]
    B -->|Needs attention| R[Record error or revise]
```

This is a workflow pattern, not a ready-made executable graph. Choose real registered operations and bind their required inputs. **Save** stores a definition; **Run** executes an eligible saved workflow through the normal permission checks.

For core settings, select the relevant node and inspect its editable properties. Use **Prompts** or **Prompts & schemas** for an instruction change, review **Changes from default**, then **Save changes**. Read-only items remain fixed. Running trials and workflows keep their recorded snapshots; changes do not rewrite them halfway through.

## Share a capability

1. Open **Kanban → Export…**.
2. Select only the workflows, skills, eligible templates and supported settings you want to share. Read each item's actual content.
3. Add a minimum context requirement only if your package genuinely needs one.
4. Check **I reviewed the selected content and proposed changes**, then **Export selected**.
5. On the other installation, open **Kanban → Import…** and choose the `.pandora-harness.json` file.
6. Inspect **Compatibility & runtime**, proposed changes and any conflicts. Select compatible items, confirm review and choose **Import selected**.

Imported settings or templates may wait for a safe boundary; check **Pending changes** in Kanban. A package does not run tasks, download dependencies, grant web access or install a missing host tool. New learned skills start disabled. Conflicting definitions are preserved for review.

Harness exports exclude model weights, device assignments, persona and project memories. Custom instructions and code can still contain personal text—review the selection before sharing. Use an [agent backup](Agent-Profiles.md) when you want the agent's saved work too.

## Let the agent manage its own workflows

Origin labels distinguish built-in, imported, user-created and agent-created records. **Managed by** controls who can edit them. Agent-created workflows are agent-editable by default; other workflows remain user-managed unless you explicitly grant **Shared** or **Agent** access in their settings. A grant to edit does not bypass execution permissions.

For exact contracts, phase handoffs, working memory and validation behavior, continue to the [Harness reference](Harness.md).

[Guide home](Home.md) · [Practical workflows](Workflows.md) · [ARC benchmarks](ARC-Benchmarks.md)
