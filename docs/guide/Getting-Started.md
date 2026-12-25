# Start with Pandora Station

Pandora Station runs a local agent with your chosen model, saved memory and tools. **Harley** is the starter name; change it in **Persona Lab**. Install a model first, then enable the sandbox and optional capabilities required for your work.

## 1. Install and choose a model

Use the package and launcher for your computer: [Windows installation](Installation.md) or [macOS installation](macOS.md). Model weights are separate downloads.

1. Open **Models → Setup**. Review the detected hardware and recommendation. A smaller model is a useful starting point on limited hardware.
2. Review the download sizes and explicitly approve the files you want. For an Ollama recommendation, follow its displayed setup command instead. A downloaded model also needs its compatible runtime software.
3. Open **Agent Config**, select the matching **Provider**, then **Refresh models** and choose the installed model. Save settings.
4. Open the main agent tab and send a short question. The model loads when needed; the stream and status line show progress.

For independent background work, enable **Settings → Activity → Run autonomous activity**. That saved setting also resumes eligible work at startup. Leave it off for conversation only. Import and trial pauses remain in force until you explicitly clear them.

Speech, image generation and mesh models are optional for text conversation. Keep the recommended settings for your first message. Runtime guides: [Qwen4](Qwen4-Tuning.md) · [Dory 2.0](Dory2-Engine.md).

## 2. Give it a small, checkable task

With the sandbox installed, try:

> Create a short Markdown guide to the files in a new example workspace. Save it, reopen it to verify its contents, and tell me its exact path. Do not use the internet.

If the active profile has no sandbox, close Pandora, reopen its launcher and choose **Manage agents → Set up sandbox**. New or imported inactive profiles can be set up directly from the app's **Manage agents** window. The default is a separate **32 GiB** artifact disk; review its size and software downloads before proceeding.

Use **Attach → File…** or **Image…** for a project input. **Attach → Analyze file privately…** opens a separate temporary session. For passwords, use the credential manager instead of attaching a document.

File attachments include PDF, DOCX, XLSX and PPTX. Office files are copied intact for the document tools; attaching one does not execute formulas or macros.

**Kanban** shows queued, active and completed work. Manage independent background work in **Settings → Activity**. A normal chat request does not require that schedule. **Stop** cancels the current work. Review queued clarifications in **Memory → Queued updates…**.

## 3. Find the results

| Where | What it contains |
| --- | --- |
| **VM Files** below the conversation | Sandbox files. Choose **Artifacts · /data** for outputs or **Source code · /work** for scripts. Preview a file or **Save copy**. |
| **Code** and **Monitor** | [Follow file changes, run an app and play a build](Code-Workspace.md). |
| **Images** | Saved images and controls for optional image and mesh generation. |
| **Status Page** | Local project updates rendered from saved work. Its **Profile** link opens selected completed work with recorded checks. An empty collection is normal at first. |
| **Memory** | Conversations, notes, knowledge and retention controls. |

The two websites are local previews, not public uploads. Pick their shared theme in **Settings → Workspace**. **Blueprint** is the default; **Sculpture House** and other themes are selectable.

## 4. Grant access only when needed

In **Settings → Connections**, add domains under **Edit Allowed Sites**, then enable **Agent Web Access**. Enable autonomous interaction separately if the task needs clicks or form entry. Click **Browser** to watch the page and use its pause or takeover controls when necessary.

**Connections → Advanced → Manage credentials** handles website sign-ins. Email requires **Email setup** and **Allow email updates**. These permissions start off; saving a task or importing a bundle does not grant them.

## 5. Keep agents separate; share capabilities separately

Restoring an existing agent on a fresh first launch? Cancel the initial setup review, then use the bottom-left **Manage agents… → Import…** shortcut.

In **Manage agents**, choose **New agent** for a clean profile or **Import…** for a private `.pandora-agent` archive. While it is inactive, choose **Set up sandbox…** if it needs code/file tools or has staged sandbox files to restore. Then choose **Use next launch**, close Pandora and reopen it. This never replaces the original agent's workspace. Models and reusable runtimes are shared; model weights, installed runtime binaries and managed credentials are not embedded in backups.

After opening an imported agent, review **Settings → Activity** and use **Resume saved work** to remove its import pause. This does not unarchive or reactivate parked tasks. A pending sandbox restore must finish first. Check **Run autonomous activity** separately; resuming does not enable activity, web or email permissions.

Use **Kanban → Share** to export reusable Harness definitions or a complete Project Example with its files. Imports require review and do not start work or grant permissions. Follow the [sharing tutorial](Sharing.md) to choose the right package.

Next: try one of [three project examples](Project-Examples.md), explore the [visual tour](Feature-Showcase.md), or follow the [Harness quickstart](Harness-Quickstart.md). The [guide home](Home.md) links all topics.
