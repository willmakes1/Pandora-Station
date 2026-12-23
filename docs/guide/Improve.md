# Review improvements

**The Improve panel is hidden in v2.1.0.** To check an active project, open **Kanban**, select its task and inspect **Checklist**. For coding projects, [Code](Code-Workspace.md) shows tests, the console and the running build.

The sections on adoption and agent tools describe the underlying mechanisms for readers of the original panel's documentation. Check [workflow sharing](Sharing.md) to reuse a project or method.

## Control adoption

| Mode | Agent behavior |
|---|---|
| Experiments off | Read saved experiments; do not create or change them. |
| Review adoption | Propose and evaluate helper changes; adoption needs your review. |
| Guarded adoption | Adopt only through the existing permission, evidence and source checks. |

These settings narrow existing permissions; they do not enable sandbox access or skill permissions. User-requested adoption and rollback still use the regular guarded workspace operations. A helper changed since its evidence was saved must be inspected again.

**Learn reusable lessons** controls new agent-authored lessons. Turning it off preserves existing lessons and their search. A lesson records a method and actual completed activity receipts, with optional skill or workflow revision dependencies. Execution evidence does not automatically prove that the method is correct for another task. Changed or disabled dependencies are marked for review.

## Reuse a workflow

The starter package includes research phases and four general work recipes: retrieve references, run saved code and inspect its result, build and inspect a document, and audit saved artifacts. Import them through **Kanban → Import**, then inspect their nodes and input bindings before use.

Recipes require their own input paths and references. Placeholder filenames are never sample project files. A run pins its workflow revision and pauses at its declared checkpoints; resume that saved run to retain its receipts and compact handoffs. Editing a recipe creates a new revision instead of silently changing an existing run.

The package contains workflow definitions, not project memories, credentials, or hidden tasks. Importing it does not add an agenda or start work. Lessons and private experiment records remain part of the agent profile; exporting a workflow package does not export them.

## Tools for agents

Use `read_self` to discover tools and `tool_help` for exact operation fields. The `lesson` operation supports `search`, paged `read`, version-checked `save`, and `retire`. Search when a method is relevant; there is no mandatory lesson retrieval on every turn. New methods require observed completed activity IDs. Keep scope and exceptions explicit, and revise a lesson when new evidence contradicts it.

## Find and reuse saved work

**Memory → Assets** searches file references recorded from actual saves and inspections. Each record identifies the original workspace, content hash and source activity. Archived tasks are hidden unless you include them; searching never resumes them. The catalog grows from new receipts rather than rescanning the entire VM. Recheck the current file before reuse—an old receipt does not prove that its bytes or quality are unchanged.

The agent uses the same catalog through `read_self`, section `assets`. It can retrieve a short reference first, then inspect the file only if needed. Briefs and completion checks live on their Kuzu WorkItem; reusable lessons use the existing expert library and its graph index. Timing records contain IDs and measurements, not prompts or generated content.

## Edit and present results

The [document workshop](../DOCUMENT_WORKSHOP.md) can now edit supported spreadsheet cells, Word paragraphs, slide text and PDF page arrangements. Edits require the source hash and a new output path, preserve the original, and reopen the result. Formula recalculation and visual rendering remain separate checks.

The [Status Page](../automatic-websites.md) builds charts, document cards and selected text previews from saved data references. The agent supplies content or file references; the publisher maintains the surrounding site without HTML-writing turns. Archived and deleted projects are excluded through saved lifecycle metadata.

[Guide home](Home.md) · [Harness](Harness-Quickstart.md) · [Connections](Connections.md)
