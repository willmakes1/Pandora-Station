# Using Pandora Station

**Pandora Station is the workbench; HarleyQwen is the starter agent template**, shown as **Harley** in the sidebar. Customize the agent's identity and choose supported local models while keeping the same tools, workspace and task views. For setup, begin with [Installation](Installation.md).

## Complete a first task

Use the packaged workspace for this example. It gives you a small file and a clear way to check whether the task succeeded.

1. Select a compatible installed model in **Agent Config**, open **Harley** and click **Activate**.
2. Paste the request below into the conversation and click **Send**.
3. Follow the activity and tool results; open **Kanban** to inspect task progress and recorded evidence.
4. Open **VM Files** to inspect the script and usage instructions. Check the three execution results against the expected values below.

> Create a Python command-line tool named temperature.py in the workspace that converts Celsius to Fahrenheit. Include usage instructions. Run it with 0, 100 and -40 degrees Celsius, and report the output and where you saved the files.

The expected values are **32, 212 and -40 degrees Fahrenheit**. These are checks for your run, not a claim that the starter agent has already completed it. If a file or execution result is missing, ask the agent to identify what remains and verify it. A completed task label alone does not demonstrate that a file works.

## Find the right view

| View | Use it for |
| --- | --- |
| **Harley** | Conversation, voice, the character avatar and current activity. |
| **Kanban** | Tasks, dependencies, verification evidence, the embedded Harness editor and Prompts & schemas. |
| **Persona Lab** | Persona instructions, tool guidance and voice instructions. |
| **Agent Config** | Reasoning model, provider, runtime, context, generation and personality settings. |
| **Models** | Installed model availability, optional downloads and runtime setup. |
| **Memory** | Local conversation history, knowledge, skills, character state and independent activity settings. |
| **Images** | Image requests, saved work and image or mesh generation settings. |
| **Voice samples** | Optional reference recordings and supported voice training. |

**VM Files** opens private workspace files and supported HTML previews. **Trials** opens visual experiments; see [ARC Benchmarks](ARC-Benchmarks.md) for setup and reporting.

## Ask for useful deliverables

State the result, destination, constraints and how it should be checked. For example, request a Python project with run instructions, a spreadsheet with formulas, a document with editable source, or a Blender/CAD design with dimensions and saved source files. Relevant local software and models must be installed first.

Inspect the actual files and execution receipts. For a document, review the rendered pages; for software, run the relevant checks; for a physical design, review geometry and fabrication assumptions before use. Generated G-code and physical designs need practical review before fabrication.

## Customize behavior

**Persona Lab** shows the generated persona prompt and lets you enable an exact system prompt. Tool guidance and the read-only runtime protocol are displayed separately. Save initialization prompts to retain edits. Model templates, retrieved memory and conversation history remain separate inputs.

Use **Agent Config** for supported model and inference settings. A persona controls identity and style; it does not add model capabilities or change host-enforced tool permissions. Changes apply at their normal request or runtime-load boundary; some memory configuration changes require a restart. Saving settings does not itself download a model. See [model and runtime setup](Installation.md#choose-models-and-optional-capabilities) when changing backends.

The **Memory** page controls local history and whether relevant memory enters replies. Independent activity is optional and starts disabled. Enable it deliberately and review its permissions and limits. Pandora Station has its own local knowledge graph. Optional automated email uses your own account; see setup below.

## Optional knowledge bridge

Use **Memory → Idle activity → Knowledge bridge** to connect a local JSON or JSONL export from your own knowledge system. Save the file path, select **Use this source**, check the sample, then enable **Read knowledge bridge**. Retrieval runs only when the agent chooses the read tool; the whole export is not added to every prompt.

JSON accepts an array of records or an object with a `records` array. JSONL has one record per line. Each record uses `id`, `title` and `text` (or `content`); `project`, `tags` and `relations` are optional. Use JSONL for large collections; searches stream the file and return bounded matching excerpts. Monolithic JSON is limited to 16 MiB and a JSONL record to 1 MiB.

This is an export-file adapter, not a live database or MCP connection. Source files stay read-only, paths stay in local private settings, and retrieved content is treated as untrusted reference material. Disconnecting keeps the original file. Developer-private adapters and knowledge are never supplied in public packages.

## Optional email

In **Memory → Idle activity**, open **Email setup**. Enter your provider's SMTP server, TLS mode, username, sender and one recipient. Save a provider app password in Windows Credential Manager and select **Use this SMTP account**. Providers that require OAuth-only sign-in are not supported by this SMTP setup.

**Save & check connection** checks encrypted sign-in without sending a message. Then enable **Email owner** to allow the agent to send relevant updates and supported attachments to that recipient. Account changes clear this permission; turning it off stops future sends. The agent cannot select other recipients or access the credential.

Account settings stay under local `user_data/private_integrations`; passwords stay in the Windows credential vault. Neither is included in the knowledge graph, Harness exports or release packages. No email account or personal recordings are supplied.

## Voice, images and stopping work

Enable optional speech only after setting up its software and approving the voice and recognition models. No personal recordings are supplied with a fresh release. Image and mesh generation similarly require compatible local models and runtime software.

Use the red diamond tray controls when needed. **Sleep** pauses inference while keeping models loaded. **Deactivate** unloads them and closes the app. For visual trials, use the trial window's pause and stop controls; project work resumes only when requested.

For editing the workflow and instructions behind tasks, see [Harness](Harness.md). For experiments, see [ARC Benchmarks](ARC-Benchmarks.md).
