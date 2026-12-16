# Agents, backups and restores

An **agent profile** keeps one agent's persona, settings, memory and saved work.
Pandora Station supplies the application and built-in tools; installed models
and reusable runtimes are shared separately.

Use a private backup to move your agent to another computer or recover its work.
Use a Harness bundle or project example when you want to share a capability.

![Agent manager showing a separate imported demonstration profile](../../assets/docs/agent-profiles.png)

*Example profile names and paths. Importing a profile does not activate it.*

## Choose what to share

| You want to… | Use | What the recipient gets |
| --- | --- | --- |
| Start an independent agent | **Manage agents… → New agent** | A clean profile using application defaults |
| Back up or move your whole agent | **Manage agents… → Export…** | A private `.pandora-agent` archive of eligible profile data and durable sandbox files |
| Share reusable workflows, prompts, schemas, skills and tuning | **Kanban → Share → Export Harness…** | Selected capabilities, without copying the agent's project history |
| Share a project's starting prompt, workflows, tools and files | **Kanban → Share → Export project as example…** | A project example with components selected by the exporter |
| Add or update built-in application tools | Install the compatible Pandora Station release | Application code and supported runtime integrations |

See [sharing workflows and projects](Sharing.md) for package tutorials and
[project examples](Project-Examples.md) for ideas. A private agent backup is **not**
a cleaned public template: conversations, documents, instructions and projects
are part of the backup. Narrower packages also need review before sharing.

## Back up an agent

1. Open **Settings → Workspace → Manage agents…**. The bottom-left
   **Manage agents…** shortcut opens the same manager.
2. Select the agent and click **Export…**.
3. Choose a new filename ending in `.pandora-agent`, outside the agent's data
   folder. Existing backup files are not overwritten.
4. If this is the running agent, confirm **Save and export**. Pandora stops work,
   saves memory and closes; a separate backup window completes the export.
5. Wait for **Backup verified and saved**. Large memories and workspaces can take
   time to copy and verify. Keep the original until you have checked a restore.

This export has no component checkboxes: it captures all eligible data owned by
the selected profile. If the agent has a configured sandbox, that sandbox must
be available and idle. An unavailable workspace or running tool causes an error;
the exporter does not silently leave the workspace out.

The archive is **not encrypted**. Store it privately. Make sure the destination
has space for the archive and temporary copies, not just the final compressed file.

## What is in a full backup?

| Content | Included? | What to expect |
| --- | --- | --- |
| Persona, custom instructions and saved agent settings | Yes | Your agent's identity and configured preferences come with it; the import review changes permissions and memory mode as described below |
| Kuzu memory, saved conversations, conclusions and project records | Yes | The saved graph and its checkpoint data are preserved; this includes private history |
| Saved agendas, research, generated files, local website content and recorded trials | Yes, within the profile's owned storage | A backup includes saved state, not a running inference or an open process |
| Custom workflows, prompt/schema overrides, skills and imported project examples | Yes, within the profile | Built-in application implementations still come from the installed Pandora version |
| Durable sandbox files and execution state | Yes, when a sandbox is configured | Captures the workspace data volume and saved executor state, including project source and receipts |
| AI model weights, runtime binaries and dependency caches | No, from their managed storage locations | Reuse compatible installed copies or download/install them on the destination |
| Whole VM image, operating system and installed sandbox applications | No | Set up a separate sandbox after import; software availability is recorded, but its installed binaries are not copied |
| Managed credentials, active browser sessions and private integration configuration | No | Reconnect accounts on the destination; relevant saved settings keys are removed |
| Host installation, recovery/maintenance files and machine connection configuration | No | These belong to the installation, not the portable agent |
| Arbitrary files elsewhere on your computer | No | A link or path in a project is not a promise that its target was bundled |

**Project files are not inspected and rewritten to remove secrets.** Ordinary
sandbox files and the file payloads of imported project examples remain intact;
they may contain passwords, tokens, personal documents or `.env` files you put
there. Managed credential exclusions are not a content-level privacy guarantee.
The same applies to personal details in conversations and prompts.

For advanced inspection, `.pandora-agent` is a ZIP-format archive with a
`manifest.json` inventory, file sizes and SHA-256 hashes. Host data is under
`host/`; the sandbox's durable volume and executor state are under `sandbox/data/`
and `sandbox/state/`. Inspect it with an archive viewer if needed, but do not edit
the contents: modified files fail integrity verification.

## Restore on this computer or another one

Install a compatible Pandora Station version first. Import checks archive
integrity and the Kuzu version; it does not install a different database runtime
to work around a mismatch.

1. Open **Settings → Workspace → Manage agents… → Import…** and select the
   `.pandora-agent` file. On a fresh installation, you can cancel the initial
   setup review and use the bottom-left **Manage agents…** shortcut.
2. Enter a **New profile name**. Import creates a separate inactive profile;
   it does not replace or merge with an existing agent. The profile name is the
   manager's label; change the agent's conversational name in **Persona Lab**.
3. Select the imported profile. If it says **Sandbox restore pending**, click
   **Set up sandbox…** before opening it. Choose its workspace capacity
   (**32 GiB** by default; this dialog offers **16–372 GiB**) and approve the
   software installation. This creates the profile's own sandbox, restores the
   staged files and verifies them. It downloads no AI model weights and does not
   run imported project code.
   The restore checklist shows the next step; **Use next launch** stays disabled
   while an imported sandbox restore or setup is incomplete. A backup that never
   included a sandbox can open without this optional setup.
4. When the sandbox is ready, click **Use next launch**, close Pandora and reopen
   it. Selecting a profile never switches the agent in the middle of running work.
5. Open **Settings → Activity**. The **Imported agent · review before resuming**
   card keeps the same restore checklist beside **Review model**, **Review
   connections** and **Resume saved work…**. Check the model,
   hardware, saved tasks, allowed sites, credentials and email setup.
6. Click **Resume saved work…** when ready. This removes the import pause only;
   it does not grant permissions, unarchive tasks or enable background work.
   Enable **Run autonomous activity** separately if you want the agent to
   continue its saved agenda automatically.

Opening a review page does not mark it complete. The checklist keeps Model and
Connections at **Review needed** until you confirm **Resume saved work…**;
that confirmation records your review, not a successful model or network test.

```mermaid
flowchart LR
    A[Save and export] --> B[Private agent archive]
    B --> C[Import as a new profile]
    C --> D[Set up sandbox if needed]
    D --> E[Use next launch and reopen]
    E --> F[Review model and connections]
    F --> G[Resume saved work]
```

The original profile stays available. If a backup never had a sandbox, it has
no sandbox files to restore; conversation can work without one, but code and
workspace tools still require setup. If you opened a profile before setting up
its sandbox, close Pandora and use the launcher's **Manage agents → Set up sandbox…**.
The app cannot provision the profile while it is in use.

## What changes on import?

- **Permissions start off.** Web access, unrestricted-domain access, browser
  interaction, owner email, desktop control, collaboration, autonomous decisions
  and background reflection are disabled. Imported connector grants are reset.
  A saved list of allowed sites does not enable web access by itself.
- **Memory starts on disk.** The latest saved checkpoint is restored rather than
  an older disk copy. Its graph cache is sized for the destination, normally
  **1–4 GiB** with a **1 GiB** floor/fallback. This is a cache budget, not the
  VM's disk size or a requirement to fit the entire VM into RAM.
- **Original memory preferences remain reviewable.** Use **Memory → Advanced →
  Review imported memory…** to keep disk mode or explicitly select RAM mode and
  a cache budget for the next launch. RAM mode needs room for the graph, its
  cache, the models and the operating system. Moving an active RAM graph back
  to disk requires a separate conversion.
- **Models are not copied.** Compatible assets already in the destination's
  shared cache can be reused. Missing managed paths and incompatible runtime
  paths are cleared for setup. Review GPU/CPU placement, context size and model
  support on the new computer; import is not a hardware optimizer.
- **Owned paths are remapped where supported.** Saved profile paths and graph
  file references are adjusted. Arbitrary paths embedded in code, prose or
  external resources are not rewritten. Such dependencies may need attention.

Model downloads still need approval. Blender, coding runtimes and other sandbox
software must be installed on the destination; the backup is not a whole-machine
clone. Automatic profile sandbox setup currently supports **Windows/WSL2** and
**macOS/Lima**. A Windows binary does not become a Mac binary through import.
See [Installation](Installation.md) for platform requirements.

## Profiles and storage

New profiles use separate data folders:

| Platform | Profile location |
| --- | --- |
| Windows | `%LOCALAPPDATA%/PandoraStation/profiles` |
| macOS | `~/Library/Application Support/PandoraStation/profiles` |
| Linux | `${XDG_DATA_HOME:-~/.local/share}/PandoraStation/profiles` |

Existing installations keep their existing `user_data` and shared cache; creating
or importing another profile does not move or erase them. Models and reusable
runtimes are shared, while each profile's sandbox and saved work are separate.
Workspace capacity covers workspace files; VM system files and software need
additional space. Storage checks are separate for profile data, shared caches
and VM allocation, not one combined quota.

**Rename** changes the manager label; **Persona Lab** changes the agent's identity.
**Use next launch** controls the next start. Advanced launchers can override it
with `PANDORA_AGENT_PROFILE`; `PANDORA_STATION_HOME` changes the local storage root.

## Common questions

**Why is Resume saved work disabled?** Finish the pending sandbox restore or
resolve its setup error first. Another operator/trial pause can also block it.
The review card explains the current blocker.

**Why isn't the imported agent working immediately?** Import deliberately pauses
saved work. Review the model and permissions, release the import pause, and
enable Activity if desired. These are separate controls.

**Why did export fail while a file was changing?** Stop its writer and retry with
a new filename. A consistent backup cannot include a moving workspace or graph.

**Can I use a project wipe to make a public default agent?** No. Wipe retains
identity, configuration and some learned capabilities. Use **New agent** for a
clean profile; use a Harness bundle or project example for selected sharing.

**Can another user import my backup and get the same capabilities?** They receive
your saved capabilities and private state, but still need compatible Pandora
code, models, runtimes, permissions and external resources. For a reusable
solution without your whole agent history, share the smaller package instead.

[Guide home](Home.md) · [Sharing](Sharing.md) · [Workflows](Workflows.md) · [Connections](Connections.md)

