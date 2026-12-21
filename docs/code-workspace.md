# Code workspace

Open **Code** in the main header to watch your agent work. **Auto-follow: ON**
tracks reads and writes in the selected project. **Explorer** shows file activity,
**Outline** jumps to symbols, and the bottom panel keeps logs, tests and changes
together. Choose **Edit** or select a file to pin it and turn off Auto-follow.
Save or reload your edits before resuming Auto-follow.

**Prompt** returns to the main conversation. Right-click selected lines in a saved
file to draft a question or request a change. Review and send it there.

Use **Ctrl+P** for Quick open, **Ctrl+Shift+F** for project search, **Ctrl+B**
for Explorer, **Ctrl+J** for output and **Ctrl+S** to save. On macOS use **Cmd**
instead of **Ctrl**. **F5** runs the project or shows its live build.

## Where code runs

Pandora runs projects in an Ubuntu 24.04 guest using WSL2 on Windows or Lima
on macOS. Source files and generated projects stay inside that workspace.
The same project can be edited by its owner and the assistant, then launched
through a supported run profile. Godot 4 is the supplied portable game engine.
The shared source editor edits text files. Launches can also copy explicitly
selected binary assets from the guest's private data area: at most 64 files and
128 MiB combined. Each asset's inspected SHA-256 must still match at launch.
Assets become fixed files in that run's `/work` checkout; the live data area is
not mounted into running projects.

## Install the optional tools

Use **Options → Setup…** in the Code workspace for the recommended bundle.
The optional full IDE adds code-server, an open-source browser editor based on
VS Code. The separate download is about 222 MB before extraction.
Setup downloads software into the guest; it never downloads models, starts
project processes or restarts the application or guest.

For an existing verified workspace, run from the Pandora installation directory
with its Python environment:

```text
python -m pandora.install_project_runtime --local --plan
python -m pandora.install_project_runtime --local --components all
python -m pandora.install_project_runtime --local --components all,editor
```

`--plan` only reports packages and downloads. Choose individual components with
`--components python,web,cpp,godot,display,editor`. `all` includes the first five;
`editor` remains opt-in. Project-specific pip/npm dependencies require separate
operator setup and are not installed by opening or running a project.

Fresh workspace installers accept `-ProjectRuntimes` or `-ProjectEditor` on
`distribution/installer/setup_workspace.ps1`, and `--project-runtimes` or
`--project-editor` on `distribution/installer/setup_workspace_macos.py`.
The normal base installation includes the helper without adding these runtimes.
On an owned guest itself, the command is:

```text
sudo /usr/bin/python3 -I /opt/mini-harley/install_project_runtime.py --components all
```

Existing installations use a receipt-checked operator transport for WSL2/Lima.
This avoids assuming a particular VM name or sharing host folders. Setup can
refresh the fixed project helpers when no workspace worker is active; a busy
workspace reports that setup must be retried after its current work completes.
The plan command does not refresh helpers or install packages. Setup can
take several minutes and needs network access to signed Ubuntu repositories and
the pinned official release URLs. Schedule package installation when the guest
is idle if uninterrupted active work is important; setup has not been validated
against every running native application's library usage.

## VM Apps and editor sharing

Open **VM Files → VM Apps** to watch a live run, view its console or select a
runtime in Code. **Open editor** launches code-server on an isolated copy of
the project selected in Code. Only the operator can launch this editor.

Editor sharing starts off. **Share saved changes with agent** in the editor
and **Let the agent inspect saved editor changes** under **Code → Runtimes**
control the same permission. The built-in, read-only `local.editor` MCP connector
runs in process. It can list changed paths (`list_changes`) and read saved text
diffs (`read_diff`) for this checkout only. Unsaved edits remain private.

Only the operator can use **Review editor changes → Apply selected** in
**Runtimes** to copy reviewed changes into shared source. Uncheck sharing or
close **Code** to revoke future reads. Earlier reviews can remain in task
history. Use **Stop editor** to end the checkout.

## Runtime locations and limits

| Component | Guest location / behavior |
| --- | --- |
| Python/Pygame | `/opt/pandora-projects/python/bin/python`; isolated venv with Ubuntu system packages visible |
| Web/Node | `/usr/bin/node`, `/usr/bin/npm`; Ubuntu 24.04 repository versions, not an automatically selected latest Node |
| C++/CMake | `/usr/bin/g++`, `/usr/bin/cmake`, Ninja, pkg-config, SDL2 image/mixer/ttf development libraries |
| Godot | `/opt/pandora-projects/godot/godot`; standard Godot 4.5.1, GDScript; no .NET SDK or export templates |
| Native preview | Xvfb, x11vnc, websockify and `/usr/share/novnc`; session-owned private display, keyboard and mouse through the workspace viewer |
| Audio tools | PulseAudio, `parec`, ffmpeg are available for future integration; native previews are currently silent |
| Optional IDE | `/opt/pandora-projects/editor/bin/code-server`; pinned 4.150.0 with its own bundled Node |

Ubuntu packages support both `x86_64` and `aarch64`; the Godot and code-server
archives are selected for the guest architecture, including Apple Silicon Lima.
No automatic emulation or fallback to an incompatible architecture occurs.
Projects requiring a newer Node major must provision that compatible runtime
explicitly. Code-server's private bundled Node is not substituted for project Node.

Godot uses the compatibility/OpenGL renderer for a software-rendered private
display. This supports small 2D/3D projects but is not a promise of hardware GPU
performance. The supplied Godot runtime supports GDScript projects. Other game
engines and their editor installations are outside this bundle.

## Verification and repair

The helper verifies dependency imports and executable versions, then records
`/opt/pandora-projects/ready.json` and the installed Ubuntu package versions in
`/opt/pandora-projects/packages.tsv`. A failed component leaves `complete: false`;
a successful install is not evidence that every interactive project has run.
Run the same command again to repair. Existing verified pinned engine/editor
archives are reused. An incomplete editor directory must be moved aside by the
operator before retrying; setup will not delete it.

Run profiles launch unprivileged guest processes through the project's runtime
supervisor. Runs continue until exit or explicit Stop, without a duration cutoff;
legacy `max_seconds` values are ignored. Editor, preview, display and audio endpoints must remain inside the
private session or use the authenticated loopback bridge. Never expose a no-auth
code-server, VNC or WebSocket endpoint on a LAN address. Setup itself enables no
listening service. Stopping a session should terminate its process group and its
display/audio helpers.

The source packet includes this guide and the installer; binary runtime downloads
happen only during requested setup. Godot's version and architecture support were
checked against its [official 4.5.1 archive](https://godotengine.org/download/archive/4.5.1-stable/).
SHA-256 pins come from the [official Godot release metadata](https://api.github.com/repos/godotengine/godot/releases/tags/4.5.1-stable),
with the release's SHA512-SUMS also reviewed. The editor follows the
[official standalone installation method](https://coder.com/docs/code-server/install)
and [4.150.0 release metadata](https://api.github.com/repos/coder/code-server/releases/tags/v4.150.0).
Review a new version and its hashes before changing either pin. Preserve upstream
license notices when redistributing generated projects or runtime packages.
