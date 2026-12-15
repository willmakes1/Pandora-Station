# Agents, backups and shared capabilities

Pandora Station is the application. An **agent profile** holds a particular
agent's persona, settings and saved work. **Harness bundles** share selected
capabilities without transferring that agent's memories or projects.

Profiles and private backups are available in v1.0.0. Earlier v0.3.0 downloads
remain available but do not include these controls.

![Profile manager with a separate imported demonstration agent](../../assets/docs/agent-profiles.png)

*Actual interface with synthetic profile names and paths. The imported profile has not been activated.*

## Choose the right package

| Need | Use |
| --- | --- |
| A fresh agent or a clean first-run check | Create a clean profile |
| Move or recover personal agent state | Private agent backup |
| Give someone reusable workflows, prompts, schemas or skills | Kanban Harness export |
| Change application code or add a built-in host tool | Install a compatible Pandora Station release |

A private backup can contain sensitive conversations, research and documents.
Do not upload it to a public repository. A Harness bundle is narrower, but its
selected contents still need review before sharing. A prompt referring to a tool
does not install that tool: recipients need the declared application and sandbox
dependencies.

## Profiles and storage

Existing installations continue to use their existing `user_data` folder. It is
not moved, emptied or automatically converted. New profiles have separate data
roots and start without a connection to another agent's sandbox.

New installations store profiles under the user's application-data folder:

- Windows: `%LOCALAPPDATA%/PandoraStation/profiles`
- macOS: `~/Library/Application Support/PandoraStation/profiles`
- Linux: `${XDG_DATA_HOME:-~/.local/share}/PandoraStation/profiles`

Model weights and reusable runtimes use shared storage so switching agents does
not require another copy. Existing installations keep their existing shared
cache. Device selection and runtime compatibility still depend on the machine.

Storage accounting is separate from VM allocation. Existing installations keep
their application-folder budget; new profiles account for their own data, while
shared-cache acquisitions use separate accounting. These are application checks,
not one combined disk quota across all profiles, models and VMs.

Profile selection applies on the next application launch. Finish or stop work
normally before restarting. A new profile does not inherit another profile's
VM credentials, projects or permission to act online.

Open **Settings → Workspace → Manage agents…**. Choose **New agent** for a clean
profile or **Import…** to restore one. On a fresh first launch, you can cancel
the initial setup review and use the bottom-left **Manage agents… → Import…** shortcut.
While it is inactive, choose
**Set up sandbox…** when it needs code/file tools or contains staged sandbox files.
Review the workspace file capacity (32 GiB by default, 16–372 GiB in this dialog) and approve
the software installation. This step downloads no AI model weights and leaves
the existing agent's VM unchanged. VM system files and software use additional
disk space; the Mac installer reserves a further 16 GiB. Choose **Use next launch**, close Pandora and
reopen it. A conversation-only clean profile can start without a sandbox.

After opening an imported profile, reconnect accounts and review model settings,
permissions and **Settings → Activity**. Then choose **Resume saved work…** to remove
the import pause. It does not unarchive or reactivate parked tasks. Pending sandbox restoration blocks this action. Resume does not
change permissions or Activity settings; enable **Run autonomous activity** separately
when you want background work. A clean profile has no import
pause or Resume saved work button.

To set up the currently open profile's sandbox, close Pandora and use its launcher:
**Manage agents → Set up sandbox…**. The app cannot provision a profile while it is in use.

Advanced installations can set `PANDORA_STATION_HOME` to a local data directory.
`PANDORA_AGENT_PROFILE` explicitly selects a profile ID at startup and overrides
the saved selection. These are operator settings, not agent tool arguments.

## Private backup and restore

Open **Settings → Workspace → Manage agents…**, select an agent and choose **Export…**. The
`.pandora-agent` file includes the agent's saved host data and, when configured,
its owned sandbox's durable files. Models and installed runtime binaries are
excluded. Exporting the active agent requires it to close and save first; a
running tool or unavailable workspace is an error, not permission to silently
omit its files.

Backups are currently **not encrypted**. Store them privately. Managed credentials
and active browser login sessions are excluded; reconnect accounts after import.
Secrets written into your own documents may still be included in the archive.

Choose **Import…** and give the restored agent a new name. Import verifies
the archive and creates a separate inactive profile. It never overwrites an
existing agent or starts saved tasks. Select the imported profile and use
**Set up sandbox…** to provision its own workspace and restore the staged files.
Review the disk size and software download approval first, then choose
**Use next launch** and reopen Pandora. Windows uses WSL2;
macOS uses Lima. This step does not reuse another agent's running VM or execute
the imported projects. Importing a backup alone does not recreate installed software.
Database compatibility is checked, and unavailable dependencies must be installed
before the restored agent can use them. Verify a restore before deleting any
original data.

Imported memory starts on disk with a host-sized graph cache of 1–4 GiB, even if the
source used RAM. The default floor and unknown-hardware fallback are 1 GiB.
Changing this public default does not overwrite existing profiles' saved budgets,
such as 32 GiB.
Import restores the latest checkpoint; it does not fall back to
an older disk copy. The original memory preferences remain recorded for review.
In **Memory → Advanced → Review imported memory…**, keep disk mode or explicitly
choose RAM and a cache budget for the next launch. RAM mode needs room for the
whole graph **plus** the cache and models. This changes only memory preferences;
it does not apply a hardware preset. Once RAM mode is active, returning to disk
requires a separate conversion and is not offered as a toggle.

```mermaid
flowchart LR
    A[Original agent] --> B[Private backup archive]
    B --> C[New inactive profile]
    C --> D[Separate sandbox setup and restore]
    D --> E[Use next launch and reopen]
    E --> F[Review model and connections]
    F --> G[Resume saved work]
```

The original remains available throughout. Model files are reused separately; credentials are reconnected, not restored from the archive. A backup without sandbox files does not require a restore, but code/file tools still need a configured sandbox.

## Release testing without erasing an agent

1. Make a private backup and verify restoration into a separate profile.
2. Create a clean profile for release checks; retain the original profile.
3. Install and check the actual release package with that clean profile.
4. Review the final package's contents and privacy report before sharing.
5. Select the original profile and restart to return to its saved work.

Do not use project wipe as a release-sanitization step. Wipe intentionally keeps
some personal configuration and learned capabilities; it is not a fresh install.

## Maintainers: one application source

The source manifest selects distributable files. Canonical builds preserve
application code and runtime assets byte-for-byte and produce `APPLICATION-SOURCE.json`, recording
source hashes, packaged paths and local import coverage. Missing local modules,
changed runtime code and release-only source overlays fail the parity check.

Persona defaults belong in the application; personal overrides belong in agent
profiles. Platform support must be integrated into the source before packaging.
Do not merge a different macOS implementation into a verified release stage.

Privacy scans remain a separate check. They reject private directories, agent
archives and known secret markers. Exact, reviewed source files contain
literal patterns for detecting or removing legacy personalization; keeping
those patterns does not configure a personal relationship. Changing those files
invalidates their narrow scan exception until reviewed again. Scanners are not
a guarantee that every possible sensitive value has been detected.

[Guide home](Home.md) · [Harness sharing](Harness-Quickstart.md#share-a-capability) · [Connections](Connections.md)
