# Watch your agent code and try the result

Give your agent a task in **Prompt**, then open **Code** below the conversation. Watch it work, check the console and run a saved build in the same window.

![Mothlight's Godot project with scripts/main.gd open in Code](../../assets/docs/code-workspace.png)

In **Mothlight**, the goal is to collect 20 lights. Look for `GOAL_MOTES = 20` in the script above, then compare it with the counter in the [running build](#visual-monitor). You can check how a rule in the code translates to the screen without installing a second editor.

[Orbit Garden](Orbit-Garden.md) is a ready-made offline example you can import and customize. To watch your agent build from scratch, try the small game prompt below.

## Set up once

1. Finish the normal [Windows](Installation.md) or [macOS](macOS.md) sandbox setup and select an active agent.
2. Open **Code → Options → Setup…**. Choose **Recommended runtimes (Godot, Python, Pygame, web, Node.js, C++)**. The separate code-server download is optional. On Mac, you can also use the [workspace setup commands](macOS.md#code-and-game-previews).
3. Follow setup progress in **Console**, then inspect **Runtimes**. Each runtime and **Window preview** reports whether it is ready. **Refresh** reads availability again without running code or inference.

Coding tools run in the owned Linux workspace: **WSL2 on Windows**, **Lima on macOS**. Setup supports x86-64 and ARM64 guests. The desktop preview needs the PyQt WebEngine component supplied by desktop setup. Use Runtimes to confirm your installed combination; a supported setup path does not establish identical graphics performance across computers.

Setup installs coding software, not model weights or your project's dependencies. Godot is the included game-engine option; Unity and Unreal are not bundled or installed by this setup.

## Follow the work

1. Choose a folder at the top or enter a path such as `/work/my-game`. A new folder appears after the first file is saved.
2. Set **Auto-follow** to **ON** to follow the agent's reads and writes in that folder. The source is read-only while following. **Explorer** marks recent file activity. **Outline** lets you jump to a symbol.
3. Click a file to stay there or choose **Edit** on the file you're watching. Either switches Auto-follow off. The agent keeps working.
4. Use **Prompt** to return to the main conversation. Code stays open. To discuss specific saved lines, select them and right-click **Explain selection**, **Review selection** or **Request a change…**. Check the draft in Prompt and send it when ready. It references the file, lines and saved revision.

A pending write is a proposed replacement. **Saved** means the workspace accepted the change. Check **Activity** for recent operations and **Console** for program output.

Pandora can retry a missing or incorrectly formatted action once. In the main stream, **Model** marks generated text and **System** marks problems detected by Pandora. For eligible requests stopped before a tool ran, **Prompt → Chat → Retry response** becomes available. It reuses the original request and task. Otherwise, check Kanban and queued updates.

### Make an edit

Choose **Edit** or **+ File**. Check **Changes**, then **Save**. If the shared file changed, Pandora preserves your edits and reports a conflict. **Reload** reads the current saved version. Save or reload before turning Auto-follow back on. The built-in editor supports text files up to 1 MiB.

- **Hold** reserves one file against agent writes while you edit. Tools that could replace the whole workspace may wait too. Release the hold or close the tab when done. External editors can still change the file.
- **Problems** links recognized errors to source. Right-click a row to review an agent request. Remove private output before sending.
- **Tests** collects test messages from the console. Check that the run used your latest source before trusting the result. **Earlier build** means the preview is still running an older snapshot.
- On a small screen, switch between **Source** and **Preview**. Use **Pop out** for a separate window with **Full screen** and **Dock**.

### Shortcuts

Use **Cmd** in place of **Ctrl** on macOS for these shortcuts.

| Keys | Action |
| --- | --- |
| Ctrl+P | Quick open by file name or path. Add a line number, e.g. `main.py:42`. |
| Ctrl+F / Ctrl+Shift+F | Find in the open file / search saved project files |
| Ctrl+B / Ctrl+J | Toggle Explorer and Outline / toggle the output panel |
| Ctrl+S / Ctrl+W | Save / close the current file |
| F5 | Run or show the live build |

## Run and interact

Choose a runtime, check **Entry**, then click **Run**. Entry is relative to the selected project folder, except the CMake target described below. Optional arguments are a JSON list of strings, for example `["--debug"]`; they are passed directly without a shell.

| Runtime in the menu | Typical entry | Where to look |
| --- | --- | --- |
| **Web page** | `index.html` | Interactive HTML, CSS and JavaScript in Preview. |
| **Python** | `main.py` | Console for scripts; enable Window preview for a graphical app. |
| **Pygame** | `main.py` | Interactive guest window; Window preview is automatic. |
| **Godot** | `project.godot` | Imports the project, then plays it in a guest window. |
| **Node.js** | `index.js` | Console for scripts; Preview for a local web server. |
| **C++** | `main.cpp` | Compiles one source file as C++17, then runs it; enable Window preview for graphics. |
| **CMake** | Built executable path, such as `app` | Builds the root `CMakeLists.txt`, then runs that target from the build directory. |

For **CMake**, set Entry to the executable target, not `CMakeLists.txt`, even if the file selector suggests the latter. The one-file C++ profile has a fixed compile command; use CMake for multi-file projects and library configuration. Python and Node web apps should listen on `127.0.0.1` using the supplied `PORT` environment variable (`8765`).

- **Preview** shows the running app. For a shared guest window, use **Take control** to play and **Give agent control** when you're done. **Pop out** opens the same live run in a separate window.
- **Console** shows execution and build logs. **Runtimes** shows available runtimes and launch details.
- **Stop** stops this project run, leaving the agent's conversation and other research alone. Closing the Code window only disconnects its view; use Stop to end the program.

A game can expose its own Pause/Resume button or key. Pandora's Code window provides Run and Stop, not a universal pause or game-state rewind. Playing a preview also does not automatically send your observations to the agent; use the prompt panel to describe what worked or failed.

## Visual Monitor

![Mothlight running in Visual Monitor with live view, history, capture and input controls](../../assets/docs/mothlight.png)

*An early playable build of Mothlight, created by HarleyQwen. This screenshot shows the running project. The project files stay with the original agent.*

1. When a supported visual program starts, **Visual Monitor** can open automatically. Open **Monitor** beside **Code** any time to check. An empty window can mean there is no running preview yet.
2. Choose **Live** to watch. For a supported interactive preview, click **Take control**, focus the game and use the controls supplied with that project. Click **Release control** when done. If the view mirrors an open Code window, **Show in Code** takes you to its controls.
3. Click **Capture** while watching to save a local frame. Open **History** to compare earlier frames. Captures are still images. A screenshot alone cannot tell you whether jumping, collision or restart work.
4. Return to **Prompt** and describe a specific observation. For example, “Restart resets the score but leaves the old enemies on screen.” Ask the agent to test the change on a new build.

To watch only when you choose, clear **Settings → Workspace → Visual Monitor → Automatically show visual previews** and save settings. This controls the window, not whether the agent can run code.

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
    S -->|VM Apps · Open editor| I[Separate editor checkout]
    I -->|Review and Apply selected| S
    style S fill:#193b58,stroke:#61a9ed,color:#fff
    style R fill:#4a381b,stroke:#e8b960,color:#fff
    style I fill:#302644,stroke:#b299f0,color:#fff
```

Runs continue until exit or **Stop**, without a duration cutoff. Legacy `max_seconds` values are ignored.

Ordinary run-local file changes do not write back to shared source. Keep important source and durable outputs in the project workspace through the normal tools. The optional IDE has its own explicit review-and-apply route.

## Bring artwork and 3D assets into a game

New workspaces include OpenCV. A Python task can load a sprite with its transparency intact, check the visible bounds and compare frames. These operations work on saved images. A live preview can also provide visual feedback while testing.

Use **Assets…** to select saved models, textures, audio or other files under `/data`. Choose a relative project destination such as `assets/character.glb`, click **Add**, then **Use selected assets**. The next run or new IDE checkout receives the selected, hash-checked versions.

This copies specific artifacts into that run; it does not expose the entire `/data` folder. It also does not convert a Blender scene into a game-ready asset. Export a format the project can load, then inspect scale, materials, animations and collisions in the game. The asset picker currently supports up to 64 files and 128 MiB combined; keep the first playable build small.

## VM Apps and the optional editor

Open **VM Files → VM Apps**. Choose **Watch live** or **View console** to join an existing run. Selecting a runtime takes you to Code to confirm the entry file before you press **Run**.

Only you can launch code-server. Select the project in **Code**, then choose **VM Files → VM Apps → Open editor**. If unavailable, use **Setup… → Full code editor only**.

1. Edit and save in code-server. It works on a separate copy of the project.
2. To ask for a review, enable **Share saved changes with agent** in the editor or **Let the agent inspect saved editor changes** under **Code → Runtimes**. Both control the same permission, off by default.
3. Choose **Ask for review** to prepare a draft in **Prompt**, or write your own request. The built-in local MCP connector can list changed paths and read text diffs for this checkout. It cannot see unsaved edits, write to the checkout or apply changes.
4. Choose **Review changes** in the editor or **Code → Runtimes → Review editor changes**. Check the files you want and click **Apply selected**. Only you can do this. Conflicting shared files are preserved.
5. Uncheck sharing or close the editor window or **Code** to revoke future reads. Previous reviews may remain in task history. **Stop editor** ends the checkout without applying remaining edits.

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
