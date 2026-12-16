# Try Orbit Garden

Import a small creative project, ask your agent to customize it, then open the result. **Orbit Garden** is an offline kinetic sculpture with color themes, moving orbits and an interactive perspective view.

![Orbit Garden with a perspective canvas and controls for color, motion and camera](../../assets/docs/orbit-garden.png)

*Actual browser rendering of the supplied starter. The artwork and code are authored example content, not evidence of an agent creating them. The clean-profile agent demonstration is a separate release check.*

## What you need

- A matching Pandora Station build with Project Example import and workflow execution.
- A configured sandbox with Python and the local browser-test runtime.
- A local reasoning model for the prompt-driven demonstration.

No accounts, web access, external JavaScript libraries, image-generation models or game engine are needed. The page uses a 2D canvas to draw a perspective scene; it is artistic motion, not a physics simulator.

## 1. Import the example

1. Download [orbit-garden.pandora-project.zip](../examples/orbit-garden.pandora-project.zip). On GitHub, use the file page's download button; save the ZIP itself rather than the HTML page. Do not extract it for import.
2. Open **Kanban → Share → Import project example…** and choose that file.
3. Review **Prompt**, **Contents** and **Requirements**. Keep the supplied workflow and source files selected.
4. Check **I reviewed the selected contents.**, then choose **Import example**. Wait for completion. The import saves files; it does not run them or change your current agenda.

The package includes the source, settings, build/check scripts, a start prompt and the `orbit_garden_preview_v1` workflow. It contains no personal agent history, credentials or model weights. Different existing files at the required sandbox paths cause a conflict instead of being overwritten; a separate demo profile is the cleanest place to try it.

## 2. Give your agent a small task

Use **Copy prompt** after import, or paste:

> Use the imported Orbit Garden starter in `/work/pandora-examples/orbit-garden`. Read README.txt. Choose a title and one of the tide, ember or iris palettes, then run `orbit_garden_preview_v1` with those build arguments. Inspect the saved checks and show me the preview path, screenshot and any failures. Keep it offline and distinguish the supplied template from your changes.

The model chooses the small customization; the workflow builds and checks it. Changing the prompt lets another user request their own variation without rewriting the workflow.

## 3. See what happened

```mermaid
flowchart LR
    I[Title and palette inputs] --> B[Build saved page]
    B --> V[Verify files and local links]
    V --> T[Browser interaction and screenshot]
    T --> C[Checkpoint and review]
```

| Where | What to inspect |
| --- | --- |
| **Kanban → Runs** | The workflow's real execution receipts and any failed step |
| **VM Files → Source code · /work** | `pandora-examples/orbit-garden`: editable source and instructions |
| **VM Files → Artifacts · /data** | `orbit-garden/index.html`: the built page and companion assets |
| Saved output folder | `build-report.json`, `verification.json` and browser-test evidence reported by the workflow |

For an interactive session after building:

1. Open **Code** and select `/work/pandora-examples/orbit-garden`.
2. Choose **Web page** and set **Entry** to `index.html`.
3. Click **Run**, then interact in **Preview** or **Pop out**. After rebuilding with different settings, launch a new run to see the updated version.

The build script generates `config.js` beside the source and copies it into the saved output. Edit `settings.json`, not that generated file. Code opens the `/work` source revision; to view the exact saved output instead, save the output folder through **VM Files** and open `index.html` locally, keeping `config.js`, `garden.js` and `style.css` beside it. A screenshot alone cannot be played. See [Code and live previews](Code-Workspace.md) for setup and runtime details.

Drag the scene to rotate, scroll to zoom and try **Pause**, the palette selector and tempo slider. Keyboard controls work when the canvas has focus. Page controls are temporary; change `settings.json` and rebuild to save a new default.

The file check confirms expected assets, hashes and local links. The browser step checks the actual saved page and a control interaction. Neither proves that every possible input works or that the model made a good artistic choice; inspect the visible result too.

## Run it yourself without a model call

After import, select **Orbit Garden · build & preview** in **Kanban → Basic → Workflows**, then **Run** with **Task → Standalone run**. In **Basic → Build args**, enter `["--palette","ember","--title","Ember Atlas"]`. The same inputs in **Advanced** are:

```json
{"build_args":["--palette","ember","--title","Ember Atlas"]}
```

The same workflow runs through the normal tool checks. This is useful for checking installation separately from model behavior. Use `{"build_args":[]}` for the saved defaults. The final checkpoint completes the graph; inspect the receipts in **Runs**.

## Make it your own and share it

Edit `settings.json` for title, subtitle, palette, orbit count, speed and seed. For larger changes, work on `garden.js`, `style.css` and `index.html` with the agent in the shared Code workspace. Rebuild and check the saved version after editing.

Use **Kanban → Share → Export project as example…** to share your variant. Keep the source folder in the workflow's **Resources** so the export can collect it. Review the prompt and selected contents before sending the file. See [Sharing](Sharing.md) for conflicts, permissions and what the recipient needs.

The full project is also available as [readable source](../examples/orbit-garden/README.txt). It uses the repository's license and bundles no third-party frontend assets.

[Code and live previews](Code-Workspace.md) · [Workflow editor](Harness-Quickstart.md) · [More project ideas](Project-Examples.md) · [Guide home](Home.md)
