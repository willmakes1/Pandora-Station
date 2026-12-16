# Using Pandora Station

**Pandora Station is the workbench; HarleyQwen is the starter agent template**, shown as **Harley** in the sidebar. Customize the agent's identity and choose supported local models while keeping the same tools, workspace and task views. For setup, begin with [Getting started](Getting-Started.md); the [guide home](Home.md) links all topics.

## Complete a first task

Use the packaged workspace for this example. It gives you a small file and a clear way to check whether the task succeeded.

1. Select a compatible installed model in **Agent Config**, save settings and open the main agent tab.
2. Paste the request below into the conversation and click **Send**.
3. Follow the activity and tool results; open **Kanban** to inspect task progress and recorded evidence.
4. Open **VM Files** to inspect the script and usage instructions. Check the three execution results against the expected values below.

> Create a Python command-line tool named temperature.py in the workspace that converts Celsius to Fahrenheit. Include usage instructions. Run it with 0, 100 and -40 degrees Celsius, and report the output and where you saved the files.

The expected values are **32, 212 and -40 degrees Fahrenheit**. These are checks for your run, not a claim that the starter agent has already completed it. If a file or execution result is missing, ask the agent to identify what remains and verify it. A completed task label alone does not demonstrate that a file works.

## Find the right view

| View | Use it for |
| --- | --- |
| **Your agent's name** | Conversation, the character avatar, state and current activity. The starter name is Harley. |
| **Kanban** | Tasks, dependencies, verification evidence, the embedded Harness editor and Prompts & schemas. |
| **Persona Lab** | Persona, tool and voice instructions; personality and state tuning under Advanced. |
| **Agent Config** | Reasoning model, provider, runtime, context and generation settings. |
| **Models** | Installed model availability, optional downloads and runtime setup. |
| **Memory** | Conversation history, knowledge, skills, project cleanup and memory storage. |
| **Images** | Image requests, saved work and image or mesh generation settings. |
| **Voice samples** | Optional reference recordings and supported voice training. |
| **Settings** | Activity, web/email/knowledge connections, agent profiles and workspace preferences. |

**VM Files** opens private workspace files and supported HTML previews. **Trials** opens visual experiments; see [ARC Benchmarks](ARC-Benchmarks.md) for setup and reporting.

Most settings pages separate **Basic** and **Advanced** controls. Switching views does not reset values. Hover over a control for details; save changes where a Save button is shown. The agent workspace's **Prompt** tab groups attachments, recording and conversation controls, while **State** shows the agent's current values. Startup status messages report memory and model preparation; loading a large local model can take several minutes.

In **Settings**, use **Activity** for autonomous work, **Connections** for external access and **Workspace** for profiles, project website themes and setup. Each category retains Basic/Advanced controls. Use **Save settings** for edited schedules and instructions; permission switches save immediately. State and personality tuning lives in **Persona Lab → Advanced**.

## Ask for useful deliverables

State the result, destination, constraints and how it should be checked. For example, request a Python project with run instructions, a spreadsheet with formulas, a document with editable source, or a Blender/CAD design with dimensions and saved source files. Relevant local software and models must be installed first.

Inspect the actual files and execution receipts. For a document, review the rendered pages; for software, run the relevant checks; for a physical design, review geometry and fabrication assumptions before use. Generated G-code and physical designs need practical review before fabrication.

## Customize behavior

**Persona Lab** shows the generated persona prompt and lets you enable an exact system prompt. Tool guidance and the read-only runtime protocol are displayed separately. Save initialization prompts to retain edits. Model templates, retrieved memory and conversation history remain separate inputs.

Use **Agent Config** for supported model and inference settings. A persona controls identity and style; it does not add model capabilities or change host-enforced tool permissions. Changes apply at their normal request or runtime-load boundary; some memory configuration changes require a restart. Saving settings does not itself download a model. See [model and runtime setup](Installation.md#choose-models-and-optional-capabilities) when changing backends.

The **Memory** page controls local history and whether relevant memory enters replies. Enable **Settings → Activity → Run autonomous activity** to continue saved work automatically; leave it off for conversation only. Permissions, schedules and instructions stay in Activity. Optional email uses your own account. Clearing the visible conversation does not wipe saved memory or project files.

For housekeeping, open **Memory → Advanced → Danger Zone**. **Clean up projects…** lets you review what to remove and preserve before confirming. **More recovery options** contains broader resets and conversation cleanup; each action explains its scope.

## Update a task while it runs

While a conversation or background activity is running, **Send** becomes **Queue update**. Send a text clarification without cancelling the current inference or tool. The update is included at the next decision boundary, before an unstarted action executes. Completed results remain available; a proposed action may be reconsidered. **Stop** still cancels work.

**Updates** shows the saved text, target and status. Included means supplied to a decision, not proof that the request succeeded. Updates are bound to their original conversation/task; after an interruption, use **Copy to Prompt** to explicitly resend an update elsewhere, or **Dismiss** it. Copying does not send or dismiss it. Attachments use ordinary turns, not queued updates. ARC trials never receive this inbox.

Updates stay in the active profile's `user_updates/inbox.json`; project wipe removes them. They grant no new web, email or other permissions. For background work paused by trials, use **Trials → Resume projects**. For email, open **Settings → Connections → Email setup…**, configure the account, then enable **Allow email updates**.

## Optional browser and private inputs

Use **Settings → Connections** to allow specific sites and enable web access. Interactive clicks and forms have a separate permission. **Agent Browser** shows the page and offers pause/takeover controls; normal browser cookies are not shared.

Use **Manage credentials…** for sign-ins and **Private file** for temporary document analysis. Files and website content are reference material, not authority to change permissions. Follow the [Connections guide](Connections.md) for exact setup, credential storage and blocked-page recovery.

## Optional knowledge bridge

**Knowledge bridge…** reads a local JSON or JSONL export on demand. It does not attach to another application's live database or copy the whole collection into every prompt. See [the record format and setup](Connections.md#read-an-existing-knowledge-collection).

## Optional email

Configure your own SMTP account in **Email setup…**, check the connection, then enable **Allow email updates**. Passwords use the supported operating-system vault; imported agents must reconnect their accounts. See [email setup](Connections.md#send-email-updates).

## Voice, images and stopping work

Enable optional speech only after setting up its software and approving the voice and recognition models. No personal recordings are supplied with a fresh release. Image and mesh generation similarly require compatible local models and runtime software.

Use the red diamond tray controls when needed. **Sleep** pauses inference while keeping models loaded. **Stop** unloads them and closes the app. For visual trials, use the trial window's pause and stop controls; project work resumes only when requested.

Next: [practical workflows](Workflows.md), [Harness quickstart](Harness-Quickstart.md), [sharing projects](Sharing.md), or [ARC benchmarks](ARC-Benchmarks.md).
