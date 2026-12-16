# Three projects to build and share

Start with a useful result, then turn repeatable steps into a workflow. These are project ideas using existing tools, not completed demos or ready-to-import workflow packages.

Want a supplied project you can import now? Start with [Orbit Garden](Orbit-Garden.md), an offline interactive sculpture with a saved build-and-check workflow.

| Project | What you make | What another user can reuse |
| --- | --- | --- |
| [Compare offline note apps](#compare-offline-note-apps) | Evidence table and a short recommendation | Research criteria, source checks and report structure |
| [Design a desk organizer](#design-a-desk-organizer) | Editable Blender scene, renders and printable mesh | Parameterized design scripts and geometry checks |
| [Build a small 2D game](#build-a-small-2d-game) | A playable Godot project with original assets | Project structure, asset pipeline and Run/Play checks |

You can begin all three in the prompt panel. A **task** describes the result; a **workflow** connects reusable operations. You do not need a graph for every task. When a sequence becomes useful, save it in Kanban and share it. [Task and workflow basics](Harness-Quickstart.md) · [Sharing guide](Sharing.md)

## Compare offline note apps

**Goal:** choose a note-taking app using evidence that another person can inspect.

> Compare five open-source note-taking apps for offline use, readable file export and Windows/macOS support. Use official sources, cite each important claim and label unknowns. Save a comparison spreadsheet and a short PDF recommendation. Ask before accessing a domain that is not allowed.

```mermaid
flowchart LR
    A[Set criteria] --> B[Collect official sources]
    B --> C[Save claims and unknowns]
    C --> D[Compare tradeoffs]
    D --> E[Check and export report]
```

**Set up:** install the sandbox and document tools. In **Settings → Connections**, allow the selected sources and enable web access. Browser interaction is only needed if a source requires clicks or form entry; granting it does not bypass a blocked page.

**Build the workflow:** separate collection, comparison and reporting. Store source URLs and observation dates alongside claims. Keep missing information distinct from a negative result. Configure the app list and criteria as inputs instead of embedding them in the workflow instructions. Research and document operations are available in the node editor; the phase starters provide individual request-and-checkpoint steps, not a finished research agent.

**Check the result:** open the spreadsheet and PDF, follow a few citations and confirm that unsupported claims remain marked unknown. Check whether changing the criteria changes the recommendation. This makes the reasoning behind a preference visible without requiring long prompts on every turn.

**Share it:** a Harness bundle can carry the reusable definitions and supported tuning. Use a Project Example when you also want to send the report templates, scripts and saved source material. The recipient supplies their own app shortlist, allowed sites and new prompt; old observations still need freshness checks.

## Design a desk organizer

**Goal:** make a small, dimensioned object that can be edited and inspected before printing.

> Design a modular desk organizer within a 180 × 120 mm footprint for pens and small parts. Save the dimensions, editable Blender scene, STL exports and top/front/side renders. Check mesh integrity and dimensions, and report anything that still needs a physical fit test. Keep the design easy to resize.

```mermaid
flowchart LR
    A[Dimensions and constraints] --> B[Concept and geometry]
    B --> C[Save scene and render views]
    C --> D[Check dimensions and mesh]
    D --> E{Meets brief?}
    E -->|Revise| B
    E -->|Yes| F[Export files and checks]
```

**Set up:** install Blender and the sandbox tools. Image generation is optional for exploring appearance. A slicer and matching printer/material profile are separate requirements if you also want G-code.

**Build the workflow:** keep dimensions in an input file or run inputs. Save the design script, `.blend` scene and exports in the project workspace. Separate geometry changes from rendering and verification, so a new preview does not need to recreate unrelated work. Connect only the operations you want to automate; the agent can still choose the next design change from the task brief and observed results.

**Check the result:** reopen the saved scene, inspect the exported mesh and compare measured dimensions with the brief. View renders from consistent angles. A successful export is not proof of printability or physical fit; retain those as explicit remaining checks until tested.

**Share it:** export a Project Example with the scripts, input dimensions, scene and selected outputs. Declare reusable file dependencies in the workflow's **Resources** table before export. Another user can change dimensions and run their own project; they need compatible Blender/tools and must use their own printer settings.

## Build a small 2D game

**Goal:** make a game you can play and a source project you can continue editing.

> Build a small Godot 2D game where the player collects objects before time runs out. Choose a coherent visual style and make original assets. Save the source, document controls, run a playable preview and check starting, restarting and winning/losing. Keep a list of anything you could not test.

```mermaid
flowchart LR
    A[Playable scope] --> B[Code and assets]
    B --> C[Run / Play preview]
    C --> D[Inspect behavior and logs]
    D --> E{Checks pass?}
    E -->|Fix| B
    E -->|Yes| F[Save source and results]
```

**Set up:** install the sandbox coding runtimes and Godot. Open **Code** for the shared source workspace and Run/Play preview. Native preview support depends on the host and configured sandbox; see [installation](Installation.md) and [macOS](macOS.md). Optional image generation can supply assets, but a small game can start with authored shapes and colors.

**Build the workflow:** keep source, assets and runtime configuration together. Use separate steps for editing, launching and inspecting results. A checkpoint before the next edit gives you a place to review the current build. The Code workspace supports additional runtimes including Python, Pygame, web/Node and C++; choose the one that suits the project rather than assuming every project needs Godot.

**Check the result:** play the preview, inspect runtime errors and verify that the saved files reproduce it. A running window alone does not verify gameplay. Work remains inspectable through source files, logs and run receipts.

**Share it:** a Project Example can include the source, permitted assets and workflow dependencies. The recipient reviews the import, installs compatible runtimes and chooses when to launch the code. The package does not install Godot, include model weights or start a program automatically.

## Keep a reusable workflow useful

1. **Separate inputs from instructions.** Pass dimensions, criteria or file references as inputs. Avoid putting your current project's IDs into a reusable definition.
2. **Use saved outputs.** Bind later steps to earlier receipts where supported. Save large content as files and pass references instead of repeating it in every prompt.
3. **Define a visible finish.** Include deliverables and checks in the task brief. Report blocked or unverified items rather than marking the whole project complete.
4. **Save revisions.** Use workflow history to review changes. A running workflow keeps the revision it started with; new edits apply to later runs.
5. **Share the right package.** A Harness transfers supported definitions. A Project Example adds the selected project's files and context. A full-agent backup transfers private identity and history too.

These tools support a process; they do not guarantee that a model will complete every project unaided. Begin with a small version you can inspect, then reuse the parts that worked.

[Create and edit workflows](Harness-Quickstart.md) · [Export or import a solution](Sharing.md) · [Back up a whole agent](Agent-Profiles.md)
