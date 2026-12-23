# Share workflows and project examples

You can give another Pandora Station user a reusable workflow, a complete project example, or a backup of an entire agent. Choose the package that matches what you want them to receive.

| What you want to share | Where to start | File |
| --- | --- | --- |
| A reusable method: workflows, skills, selected prompts and tuning | **Kanban → Share → Export Harness…** | `.pandora-harness.json` |
| A project or workflow together with its input files, scripts and saved work | **Kanban → Share → Export project as example…** | `.pandora-project.zip` |
| A personal agent, including its identity, memory and workspace | **Manage Agents** | See [Agent profiles and backups](Agent-Profiles.md) |

Use a Harness package when the recipient supplies their own inputs. Use a Project Example when they also need files. Neither option installs Pandora Station, downloads models, or starts work on import.

For a small supplied package and a prompt to try, follow [Orbit Garden](Orbit-Garden.md).

![Three sharing formats: Harness definitions, Project Example files, or private Agent Backup](../../assets/docs/sharing-guide.svg)

## Share a reusable Harness

For example, you might share a workflow that reads a set of documents, compares them, and produces a report. Each person supplies their own documents and request.

1. Open **Kanban → Share → Export Harness…**.
2. Review the checked definitions and settings. Eligible items start selected; uncheck anything unrelated. Select a row to inspect its exact content. The filter only hides rows; it does not change what is selected.
3. If the workflow truly requires a minimum context size, set **Minimum context**. Leave it unset otherwise. This requirement is separate from a recommended context setting.
4. Check **I reviewed the selected content and proposed changes.**, then **Export selected**. Save to a new filename.

On the receiving machine:

1. Open **Kanban → Share → Import Harness…** and choose the file.
2. Review the selected definitions and **Compatibility & runtime**. New definitions, recommended settings and conflicts are selected initially. Identical definitions are skipped. Select a conflicting row and choose **Keep existing** or, where supported, **Import copy** with a new ID. Nothing is overwritten.
3. Check the review box and select **Import selected**.
4. If settings or prompt/schema changes were proposed, open **Kanban → More → Pending changes** and review them. They use the normal safe-boundary application path.
5. Review any newly imported skills before enabling them. Then give the agent your own request, or explicitly run the saved workflow with your inputs.

The package records required tool contracts and supported workflow features. Matching Pandora Station versions are the simplest starting point; a matching version alone does not install missing sandbox software or guarantee a particular model will perform well.

## Share a project with its files

This is useful for a report template with sample documents, a Blender workflow with helper scripts, or a small game project with assets.

1. Select the saved task in **Kanban**, then choose **Share → Export project as example…**. You can also choose a saved workflow in the export window's selector.
2. In **Prompt**, give the example a clear name and check its starting request. Edit the request so the recipient knows which inputs to replace and what result to expect.
3. Open **Contents**. The export starts with the discovered project files and shared capability library selected. For a workflow-only selection, only that workflow is selected among workflow definitions. Skills and supported tuning remain available because workflows can use tools dynamically.
4. Leave the selection intact for a complete example, or uncheck items you intentionally want to omit. Add dependencies with **Files…**, **Folder…**, or **Sandbox…**. Sandbox paths must start with `/work/` or `/data/`. Resolve unavailable files or explicitly deselect them.
5. Read **Requirements**, check **I reviewed the selected contents.**, and click **Export example**.

**Project content is copied unchanged.** There is no automatic privacy filter for selected files, prompts or definitions. A selected folder can contain hidden files, credentials or personal text. Saved project records and original file paths may also identify the author. Review the actual contents before sending the ZIP to someone else.

The inventory follows saved project links, dependencies and tool receipts. It cannot infer every file that arbitrary code might open later. Declare those dependencies or add their folders explicitly.

### Import and start your own run

1. Choose **Kanban → Share → Import project example…** and select the ZIP.
2. Review **Prompt**, **Contents** and **Requirements**. You can select eligible definitions to install. For conflicting definitions, select the row in **Contents** and choose **Keep existing** or a supported **Import copy**. Files already in the ZIP are imported together; file omissions are chosen during export.
3. Click the review box, then **Import example**. Wait for the final status. If it reports an incomplete import, inspect **Requirements** before retrying.
4. Use **Open files** to inspect the local copy. The import also places the example files and its manifest in the agent's sandbox. Declared sandbox dependencies keep their original paths only when those paths are empty or contain identical files; existing different files are never overwritten.
5. Review **Pending changes**, enable the skills you intend to use, and configure your own models, runtime dependencies, web permissions and account connections.
6. Click **Copy prompt**, adapt it to your goal and inputs, and submit it in the agent's **Prompt** view. The copied prompt includes the imported sandbox location.

Import preserves the source project's records as reference files. It does not resume the author's agenda, start a task, or turn their saved research into your agent's current conclusions. Your new prompt starts your own work.

### Resolve a conflict

**Keep existing** skips that incoming definition. **Import copy** creates a separate workflow or declarative skill using the displayed new ID; you can edit the ID before reviewing. The import receipt records the original package ID and hashes. Project Example prompts include the resulting ID map.

Copies can update validated, pinned `read_skill` references to another selected incoming skill. If a selected component requires a skipped definition that differs locally, import stops before writing. It also stops when a remap would require rewriting an embedded prompt, arbitrary payload or code. JavaScript skills and prompt/schema identities cannot be copied through this control; keep them, omit them and their dependents, or revise the source package separately.

A definition copy does **not** create a separate copy of its working paths. Script bodies and project files stay unchanged. Different existing files at those sandbox paths still block restoration. Use a separate agent profile when you want to keep both projects without manually separating their paths.

## What travels with a package?

| Content | Harness | Project Example |
| --- | --- | --- |
| Saved workflow graphs, phase guidance, bindings and lifecycle | Selected reusable definitions | Selected definitions |
| Local skills | Definition, steps and sandbox JavaScript source, when present | Same, with selected file dependencies |
| Prompt/schema overrides | Eligible saved overrides | Eligible saved overrides |
| Tuning | Selected supported recommendations, such as context, thinking, sampling and cache settings | Same |
| Runtime information | Read-only recipe and compatibility information | Same |
| Start prompt and saved project records | Not included | Included by default |
| Project files and scripts | Not included | Discovered and explicitly added files, selected by default |
| Entire agent memory, persona and unrelated conversations | Not included | Not an entire-agent backup; selected project content may contain personal text |
| Model weights, engine installers and host tool implementations | Not installed or bundled automatically | Not installed or bundled automatically |
| Web access grants, allowed sites and account connections | Recipient configures locally | Recipient configures locally; selected file contents are not scrubbed |

The runtime recipe describes the author's configuration. You can separately propose [Qwen4 tuning](Qwen4-Tuning.md), including batch sizes, MTP depth and effort settings. The recipient reviews changes before applying them and chooses the local model and devices. When sharing a larger microbatch, include a prompt batch at least as large.

Harness-only exports reject recognized fixed project references and some sensitive patterns. This is a portability check, not proof that arbitrary instructions or code contain no private information. Inspect those packages too.

## Build workflows that others can reuse

User-authored and agent-authored workflows use the same saved definitions and validators. There is no separate sharing format for an agent's work.

- **Separate the method from the inputs.** Put the reusable process in the graph and phase guidance. Supply project-specific paths and values as run inputs. On an operation node, **Inputs from prior steps** can bind a parameter to a run input or an earlier step's result using a JSON Pointer. Use **Value** to preserve its type or **JSON text** when the tool expects a JSON string.
- **Pass actual results forward.** Use returned file paths and receipt fields rather than guessing an output filename. Missing required inputs stop the step; bindings do not invent values or execute expressions.
- **Declare scripts and assets.** In the workflow editor, open **Settings… → Resources** and list required `/work/…` or `/data/…` files or folders, then save the workflow. These declarations support Project Example exports. A Harness-only package does not carry the files and may reject fixed paths; use input bindings for a definition-only package.
- **Keep paths portable.** Use sandbox paths where the tool requires them and relative paths within your scripts or asset folders. Avoid personal host paths such as a developer's desktop. The export's file map records original locations; it does not rewrite arbitrary source code for another computer.
- **Write down local prerequisites.** Name the required sandbox applications or libraries, input format and permissions. Use the recipient's own credential references. Import does not grant access to websites or enable account connections.
- **Make completion inspectable.** Include a checkpoint and a verification step that produces a saved result. Explain what a successful run leaves behind, such as a PDF, a checked mesh or a passing test report.

The [Kanban quickstart](Harness-Quickstart.md) covers editing and running graphs. The [Harness reference](Harness.md) explains bindings, phases, checkpoints and version history in more detail.

## Who can edit and run imported components?

Imported workflows have **Imported** origin and start **User** managed. To allow the agent to maintain one, open its **Settings…**, change **Managed by**, and save. Importing does not grant that authority automatically. A workflow must be **Active** to accept new runs; editing an existing definition does not rewrite a run already using an earlier revision.

New imported skills start disabled. In **Kanban → Workflows**, select the skill and choose **Edit**. Review its nodes, select **Skill definition**, set **enabled**, and save. Saving or enabling a skill does not execute it.

## If something needs attention

| Message or situation | What to do |
| --- | --- |
| Required tool or contract is incompatible | Check the sender's Pandora Station version and required capabilities. Import cannot install a missing host tool. |
| A definition conflicts with an existing ID | Select its row and choose **Keep existing** or a supported **Import copy**. Dependencies must remain compatible; no overwrite option is offered. |
| A sandbox path contains different files | Keep the existing work. Use a separate profile or resolve the dependency paths before retrying. Check the import receipt for any files already staged. |
| A file or definition changed during review | Refresh and review the new inventory, then export again. |
| There are already pending Harness changes | Review or discard them before importing another package. |
| Import succeeded but the agent is idle | Expected: importing does not start work. Copy/adapt the prompt or explicitly run the workflow, with the required skills and permissions enabled. |

For moving an entire personal agent between machines, follow [Agent profiles and backups](Agent-Profiles.md) instead.
