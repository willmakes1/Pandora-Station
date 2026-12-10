# Using Pandora Station

The sidebar separates conversation, work tracking and configuration. Harley's workspace name does not restrict the models you can choose.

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

## Complete a first task

1. Select an installed model in **Agent Config** and activate Harley.
2. In **Harley**, enter a concrete request and click **Send**. State the desired output, useful context and any constraints.
3. Follow activity in the conversation and **Kanban**. A task's status and its verification evidence are separate: a completed label alone does not demonstrate that a file works.
4. Use **VM Files** to inspect private workspace files and supported HTML previews. Review the actual deliverable and any test or tool receipts.

For example: “Create a small Python command-line tool that converts Celsius to Fahrenheit. Include usage instructions and demonstrate it with three inputs.” This gives the agent a defined artifact and a way to check it.

## Customize behavior

**Persona Lab** shows the generated persona prompt and lets you enable an exact system prompt. Tool guidance and the read-only runtime protocol are displayed separately. Save initialization prompts to retain edits. Model templates, retrieved memory and conversation history remain separate inputs.

Use **Agent Config** for supported model and inference settings. Changes apply at their normal request or runtime-load boundary; some memory configuration changes require a restart. Saving settings does not itself download a model.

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
