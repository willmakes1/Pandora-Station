# Start with Pandora Station

Pandora Station runs a local agent with your chosen model, saved memory and tools. **Harley** is the starter agent name; change it in **Persona Lab**. Start with conversation, then add the capabilities you need.

## 1. Install and choose a model

Use the package and launcher for your computer: [Windows installation](Installation.md) or [macOS installation](macOS.md). Model weights are separate downloads.

1. Open **Models → Setup**. Review the detected hardware and recommendation. A smaller model is a useful starting point on limited hardware.
2. Review the download sizes and explicitly approve the files you want. For an Ollama recommendation, follow its displayed setup command instead. A downloaded model also needs its compatible runtime software.
3. Open **Agent Config**, select the matching **Provider**, then **Refresh models** and choose the installed model. Save settings.
4. Open the main agent tab and choose **Activate**. Watch the top and bottom status messages while it loads. Send a short question first.

**Activate** also enables the self-assessment/activity loop. Review **Settings → Activity** and turn **Run autonomous activity** off if you want conversation only. Import and trial pauses remain in force until you explicitly clear them.

Speech, image generation and mesh models are optional. You do not need them for text conversation. Keep the recommended context and hardware settings initially; **Advanced** retains the detailed controls.

## 2. Give it a small, checkable task

With the sandbox installed, try:

> Create a short Markdown guide to the files in a new example workspace. Save it, reopen it to verify its contents, and tell me its exact path. Do not use the internet.

If the active profile has no sandbox, close Pandora, reopen its launcher and choose **Manage agents → Set up sandbox**. New or imported inactive profiles can be set up directly from the app's **Manage agents** window. The default is a separate **32 GiB** artifact disk; review its size and software downloads before proceeding.

Use **File** to attach an input and **Image** for a reference. **Private file** opens a separate temporary analysis session. For passwords, use the credential manager instead of attaching a document.

**Kanban** shows queued, active and completed work. Manage independent background work in **Settings → Activity**. A normal chat request does not require that schedule. **Stop** cancels the current work; **Updates** lets you review queued clarifications.

## 3. Find the results

| Where | What it contains |
| --- | --- |
| **VM Files** in the main header | Sandbox files. Choose **Artifacts · /data** for outputs or **Source code · /work** for scripts. Preview a file or **Save copy**. |
| **Images** | Saved images and controls for optional image and mesh generation. |
| **Progress** | Local project updates rendered from saved work. |
| **Profile** | Selected completed work with its recorded checks. An empty collection is normal at first. |
| **Memory** | Conversations, notes, knowledge and retention controls. |

The two websites are local previews, not public uploads. Pick their shared theme in **Settings → Workspace**. **Blueprint** is the default; **Sculpture House** and other themes are selectable.

## 4. Grant access only when needed

In **Settings → Connections**, add domains under **Edit Allowed Sites**, then enable **Agent Web Access**. Enable autonomous interaction separately if the task needs clicks or form entry. Watch **Agent Browser** and use its pause or takeover controls when necessary.

**Connections → Advanced → Manage credentials** handles website sign-ins. Email requires **Email setup** and **Allow email updates**. These permissions start off; saving a task or importing a bundle does not grant them.

## 5. Keep agents separate; share capabilities separately

Restoring an existing agent on a fresh first launch? Cancel the initial setup review, then use the bottom-left **Manage agents… → Import backup…** shortcut.

In **Manage agents**, choose **New agent** for a clean profile or **Import backup…** for a private `.pandora-agent` archive. While it is inactive, choose **Set up sandbox…** if it needs code/file tools or has staged sandbox files to restore. Then choose **Use next launch**, close Pandora and reopen it. This never replaces the original agent's workspace. Models and reusable runtimes are shared; model weights, installed runtime binaries and managed credentials are not embedded in backups.

After opening an imported agent, review **Settings → Activity** and use **Resume saved work** to remove its import pause. This does not unarchive or reactivate parked tasks. A pending sandbox restore must finish first. This button does not change web, email or Activity permissions; **Activate** may already have enabled Activity, so check it before resuming.

Use **Kanban → Export** to share a Harness bundle instead. It contains selected reusable workflows, skills, templates and supported tuning, without project memories. Review **Import** before applying a bundle; dependencies and permissions remain explicit.

Next: try a [practical workflow](Workflows.md), explore the [visual tour](Feature-Showcase.md), or follow the [Harness quickstart](Harness-Quickstart.md). The [guide home](Home.md) links all topics.
