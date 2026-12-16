# Code together and play the result

Open **Code** in the main agent header to browse source, make an edit, run a project and interact with its preview. The agent uses the same saved workspace through its project tools. You can try the current build while it continues working.

**Start here:** [Orbit Garden](Orbit-Garden.md) is an authored, offline visual example you can import and customize. It is a starter, not a claim that the agent created it. For an agent-led project, try the small game prompt below.

## Set up once

1. Finish the normal [Windows](Installation.md) or [macOS](macOS.md) sandbox setup and select an active agent.
2. Open **Code → Setup…**. Choose **Recommended runtimes (Godot, Python, Pygame, web, Node.js, C++)**. Choose the option including the full code editor if you also want **Open IDE**.
3. Follow setup progress in **Output**, then inspect **Checks**. Each runtime and **Window preview** reports whether it is ready. **Refresh** reads availability again without running code or inference.

Coding tools run in the owned Linux workspace: **WSL2 on Windows**, **Lima on macOS**. Setup supports x86-64 and ARM64 guests. The desktop preview needs the PyQt WebEngine component supplied by desktop setup. Use Checks to confirm your installed combination; a supported setup path does not establish identical graphics performance across computers.

Setup installs coding software, not model weights or your project's dependencies. Godot is the included game-engine option; Unity and Unreal are not bundled or installed by this setup.

## Open a project and make an edit

1. Choose a folder in the top project selector, or enter a path under `/work`, such as `/work/my-game`.
2. Select a source file in **Files**, or use **New file…**. Drag the dividers to resize source, preview and file panels.
3. Edit the text. **Changes** shows the difference from the version you opened.
4. Click **Save**, or press **Ctrl+S / Cmd+S**. **Reload file** reads the current saved version.

Saving checks the original file's content hash. If the agent changed the file while you edited it, Pandora preserves your buffer and reports a conflict rather than overwriting its work. Review and reconcile the changes before saving again. An active workspace operation can also temporarily block a save; retry after that operation finishes.

This is shared file editing, not a live shared-cursor editor. The small built-in editor handles text files up to 1 MiB; use the optional IDE for a larger project view.

## Run and interact

Choose a runtime, check **Entry**, then click **Run**. Entry is relative to the selected project folder, except the CMake target described below. Optional arguments are a JSON list of strings, for example `["--debug"]`; they are passed directly without a shell.

| Runtime in the menu | Typical entry | Where to look |
| --- | --- | --- |
| **Web page** | `index.html` | Interactive HTML, CSS and JavaScript in Preview. |
| **Python** | `main.py` | Output for scripts; enable Window preview for a graphical app. |
| **Pygame** | `main.py` | Interactive guest window; Window preview is automatic. |
| **Godot** | `project.godot` | Imports the project, then plays it in a guest window. |
| **Node.js** | `index.js` | Output for scripts; Preview for a local web server. |
| **C++** | `main.cpp` | Compiles one source file as C++17, then runs it; enable Window preview for graphics. |
| **CMake** | Built executable path, such as `app` | Builds the root `CMakeLists.txt`, then runs that target from the build directory. |

For **CMake**, set Entry to the executable target, not `CMakeLists.txt`, even if the file selector suggests the latter. The one-file C++ profile has a fixed compile command; use CMake for multi-file projects and library configuration. Python and Node web apps should listen on `127.0.0.1` using the supplied `PORT` environment variable (`8765`).

- **Preview** is interactive: click or type into the application and use its own controls. **Pop out** opens the same live run in a separate window.
- **Output** shows execution and build logs. **Checks** shows available runtimes and launch details.
- **Stop** stops this project run, leaving the agent's conversation and other research alone. Closing the Code window only disconnects its view; use Stop to end the program.

A game can expose its own Pause/Resume button or key. Pandora's Code window provides Run and Stop, not a universal pause or game-state rewind. Playing a preview also does not automatically send your observations to the agent; use the prompt panel to describe what worked or failed.

## A stable run while source changes

Run takes a verified copy of the saved source. The program is live, but its starting files are separate from the shared source the agent is editing. Save new edits and Run again when you want to try the next revision.

```mermaid
flowchart LR
    U[Your edits] --> S[Shared source in /work]
    A[Agent project tools] --> S
    S -->|Run: copy saved revision| R[Isolated running copy]
    D[Selected assets from /data] --> R
    R --> W[Web preview or guest window]
    W --> P[Play and inspect]
    S -->|Open IDE| I[Separate editor checkout]
    I -->|Review and Apply selected| S
    style S fill:#193b58,stroke:#61a9ed,color:#fff
    style R fill:#4a381b,stroke:#e8b960,color:#fff
    style I fill:#302644,stroke:#b299f0,color:#fff
```

Ordinary run-local file changes do not write back to shared source. Keep important source and durable outputs in the project workspace through the normal tools. The optional IDE has its own explicit review-and-apply route.

## Bring artwork and 3D assets into a game

Use **Assets…** to select saved models, textures, audio or other files under `/data`. Choose a relative project destination such as `assets/character.glb`, click **Add**, then **Use selected assets**. The next run or new IDE checkout receives the selected, hash-checked versions.

This copies specific artifacts into that run; it does not expose the entire `/data` folder. It also does not convert a Blender scene into a game-ready asset. Export a format the project can load, then inspect scale, materials, animations and collisions in the game. The asset picker currently supports up to 64 files and 128 MiB combined; keep the first playable build small.

## Use the full IDE

The optional **Open IDE** opens code-server in a separate checkout. Its edits are not yet changes to the agent's shared source.

1. Edit and save inside the IDE.
2. Back in Code, open **Checks → Review IDE changes**.
3. Inspect each file's diff and check the changes you want to keep.
4. Click **Apply selected**. Shared files changed since checkout are reported as conflicts and preserved.
5. Run a new project revision to try the applied edits. **Close IDE** stops the editor without applying remaining changes.

The normal **Changes** tab compares the built-in editor's unsaved buffer. **Review IDE changes** compares the separate IDE checkout. They serve different stages of editing.

## What the preview can—and cannot—show

| View | What is actually happening |
| --- | --- |
| File inspection | You read saved source or an artifact. No program is necessarily running. |
| Web preview | An isolated guest serves project files or a local app. The desktop's embedded browser renders the page and runs its JavaScript. |
| Native preview | Godot, Pygame or a graphical program runs in the guest; its private display is streamed to the desktop with keyboard/mouse input. |

Previewing adds **no model inference call**. Compilation, the running game, software rendering, the browser and streaming still use CPU, memory and graphics resources. Native previews currently use software rendering without GPU passthrough; Godot/Pygame use silent audio drivers. They are useful for small 2D and modest 3D projects, not a promise of high-end game performance.

Runs have no internet access, and the embedded view blocks unrelated websites. Bundle local assets rather than depending on a CDN. This isolation is separate from the agent's approved web-research permissions. Installing extra project packages or a full commercial engine is not automatic.

## Build in manageable steps

The same **work → check → revise → checkpoint** loop supports scripts, web apps,
desktop tools and games. The agent chooses small milestones, saves source,
checks the saved revision and records the next step in the task's Brief.
It can revisit a milestone when a later check reveals a problem.

These tools and default guidance are part of Pandora Station's shared code,
available to fresh agents. Project files, task history and personal settings
remain in the user's agent profile. Edit the current milestone in **Kanban →
task → Edit → Brief**; search `PROJECT_ITERATION_GUIDE` in **Prompts & Schemas**
to customize the common guidance. No game-specific plan is required.

Use **Export Harness** for reusable workflows, skills and prompt customizations,
or [Export Project as Example](Sharing.md) for a project and its selected
dependencies. Recipients still need a compatible Pandora version, the required
runtimes and their own permissions.

### File locations and safe saves

A project folder can be entered as `demo` or `/work/demo`. File paths within it,
such as `src/main.py`, stay relative to that folder. Host paths and `..` traversal
are rejected.

The tools distinguish a missing file from an empty one. Creating a file uses
`expected_sha256: "new"`; updating one uses the exact hash returned by inspection.
An existing file cannot be overwritten with `"new"`. The agent receives compact,
task-scoped records of observed files and revisions; changes invalidate those
records when needed. These observations help resume work but do not prove that
the program works. Invalid arguments are reported for correction without treating
them as evidence that the project goal needs to change.

## Try a small agent-made game

> Build a small offline Pygame game in one project folder under /work. Let me move a character, collect objects, pause and restart. Choose the visual style. Save the source and controls, run it with the project tools, inspect errors, and tell me the project path and remaining checks so I can play it in Code. Use local shapes and assets; no network downloads.

You can substitute Godot for a 3D prototype. Give feedback after playing the saved revision, then keep the same task while the agent improves it. A running window demonstrates execution; it does not establish that gameplay, collision, restart or accessibility checks passed.

For a longer project, let the agent choose milestones and repeat **work → check →
revise → checkpoint** in the same folder and task. **Kanban → task → Overview**
shows its saved next step and open issues; **Checklist** shows evidence for its
completion criteria. The agent should update those records as it discovers a
failure or finishes a milestone, rather than treating the first working preview
as the final product. Save and run a new revision to test an edit; an already-open
preview still uses its earlier source snapshot.

When you have something reusable, [export the project and its dependencies](Sharing.md). The recipient supplies a compatible runtime and decides when to run it.

[Orbit Garden starter](Orbit-Garden.md) · [Three project examples](Project-Examples.md) · [Workflow editor](Harness-Quickstart.md) · [Guide home](Home.md)
