# Work on a project

An explicit build-and-check request is saved before the first tool-selection
call when the agenda is empty. Its exact goal appears in Kanban even if the
model's next call fails. Existing agendas and paused work are preserved. Saving
a task does not turn on automatic Activity.

Give the agent a clear result to produce, let it use the available tools, and review the saved output. You can do this from the normal prompt view; a custom node graph is useful when you want to repeat or share a particular process.

For complete walkthroughs, see [three project examples](Project-Examples.md). To build a reusable graph, use the [workflow editor tutorial](Harness-Quickstart.md).

## 1. Define a result the agent can check

Keep the request short, but include the input, deliverable, constraints and completion checks. For example:

> Use the attached CSV to create an editable workbook with a data sheet, summary formulas and a chart. Preserve the source data and mark missing values. Recalculate and inspect the saved workbook, then make a two-page PDF summary and check its rendered pages. Return the saved paths and any unresolved issues. Work offline.

Use **File** in the prompt view to attach project inputs. Install the sandbox and relevant runtimes before requesting execution. A compatible local model handles the reasoning; document, code and design tools do the corresponding work.

| Useful detail | Example |
| --- | --- |
| Input | Attached CSV; an existing source file; selected project data. |
| Deliverable | Editable workbook and PDF; runnable app; Blender source and STL. |
| Constraints | Offline; preserve source files; dimensions; allowed websites. |
| Checks | Reopen the output; recalculate formulas; run representative inputs; inspect renders. |

For research, [enable the required sources](Connections.md) first. Ask for source URLs, observation dates, comparable fields and explicit uncertainty. Missing or blocked evidence should remain visible in the result.

## 2. Follow the same task

Open **Kanban → Basic → Board**. Select the task to read **Overview**. **Record** shows its stored fields in pages; changing pages does not add text to the model's context.

Use **Edit → Brief** for the goal interpretation, current milestone, constraints
and next step. The milestone is a small outcome; the next step is the action
that advances or checks it. **Edit → Checks** records completion criteria. The
task's **Checklist** view shows linked evidence alongside the agent's assessments.
A task can retain its files and evidence while its plan changes.

The task's **Overview → Progress** keeps its current focus, next step, saved
checkpoint and open issues above the detailed goal. Check counts are authored
assessments, not a percentage of project completion. A recent linked receipt is
shown when it is in the loaded activity page; use **Checklist** for the saved
evidence even when that receipt is no longer on the page.

```mermaid
flowchart LR
    P[Prompt + inputs] --> T[Task brief and checks]
    T --> W[Work with tools]
    W --> E[Saved outputs and receipts]
    E --> R{Checks satisfied?}
    R -->|No| V[Revise the same project]
    V --> C[Save next step and checkpoint]
    C --> W
    R -->|Yes| F[Review and share]
    style T fill:#193b58,stroke:#61a9ed,color:#fff
    style R fill:#44233f,stroke:#d789c8,color:#fff
```

*A practical project cycle, not a mandatory graph imposed on every task.*

The agent can choose small milestones, work toward one, check the saved result,
revise it and record what comes next. Keep the same task through these iterations.
An ordinary brief update does not need a new executable workflow; **Phase…**
adds a handoff when a saved workflow and checkpoint are useful. A checkpoint
revision counts saved edits, not attempts or successful iterations.

While normal agent work is running, **Queue update** adds a clarification for a safe decision boundary. Use it to refine the existing goal rather than sending another “start a new project” request. **Focus next** makes a selected task the preference for the next assessment; it does not interrupt inference.

The **Phase…** action on a task records its current goal, compact summary, references, open questions and next step. It can link to an Active saved workflow. Saving that handoff does not immediately start the workflow or replace the current agenda.

The header's right side retains the latest work-status summary: Working,
Paused, Needs attention or Turn finished, with the last successful step and
next action when reported. **Turn finished** means the response ended, not that
the project passed its checks. Its shortcut opens the relevant view; it does
not automatically retry a failed tool or resume work. Hover over the compact
summary for full details, including the last successful step. Routine
notifications remain in the bottom status bar.

## 3. Check the actual result

Open **VM Files** for saved files and **Kanban → Runs** for recorded executions. A status label or a claim in chat is only part of the evidence.

| Work | What to inspect |
| --- | --- |
| Code or app | Saved source, actual run output, representative tests and a working preview where supported. |
| Spreadsheet | Formulas **and** recalculated saved values; missing data and formula errors. |
| PDF or slides | Rendered pages for clipped text, tiny labels and missing images. |
| CAD or 3D | Editable source, dimensions, mesh checks and renders of the saved revision. Appearance alone does not establish printability. |
| Research | Accessible sources, dates, comparable records, uncertainty and the criteria behind the conclusion. |

If progress stalls, open the last receipt before creating another project. A blocked source, unavailable runtime and failed output check need different responses. Ask for the next concrete step in the existing task, keeping useful saved work.

## 4. Present the work

**Status Page** in the main header opens the local project website. Supported saved records and publication entries supply its content, so the agent does not need to hand-edit HTML for every update. **Images** collects supported project images.

The sites can display images, documents, tables, charts and 3D artifacts. The completed-work collection starts empty for a new agent. These local pages do not publish files to the internet or verify their quality. The shared theme is selected in **Settings → Workspace**; Blueprint is the default.

## 5. Reuse what worked

Use **Kanban → Share** when a project or workflow is ready to pass to someone else. [Share your work](Sharing.md) explains reusable Harness packages, full project examples and what recipients must configure. Use [agent backups](Agent-Profiles.md) to move a whole agent's saved state.

For a new task, reuse relevant methods and files deliberately. **Archive** retains history and excludes a task from automatic resumption; it is not a file wipe. **History…** preserves revisions so edits can be reviewed without erasing the run evidence.

[Three project examples](Project-Examples.md) · [Workflow editor](Harness-Quickstart.md) · [Daily controls](Using-Pandora.md) · [Guide home](Home.md)
