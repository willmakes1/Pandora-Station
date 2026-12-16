# Automatic project websites

Pandora Station builds two local websites from saved project work:

- **Progress** shows current projects, artifacts, research tables and unresolved checks.
- **Profile** shows explicitly selected, completed work with saved verification evidence.

Open **Status Page** in the main agent header. Both sites use the same theme. In **Settings → Workspace → Project websites**, choose a theme and save settings. Blueprint is the default. **Auto update websites** controls background rebuilding; disabling it keeps the last generated pages available.

The updater is a separate lightweight local process. It reads saved records and rebuilds changed content without using a reasoning model or opening the live knowledge graph. It does not place work on the agent's agenda. The process follows the application lifetime, and a failed refresh retains the previous successful pages.

These are local previews, not internet publication. Earlier agent-authored HTML remains in its existing workspace folders and can still be opened through **VM Files → Open site preview**. Generated templates do not overwrite those files.

## Content manifests

Normal saved research and design records can supply content automatically. An agent or user can add a concise presentation summary or select artifacts by writing a manifest:

- Sandbox: `/work/website-outbox/<project-id>.json`.
- Host: `user_data/website_outbox/<project-id>.json`.

Use the existing workspace file tools. A workspace tool path is relative, such as `website-outbox/example-study.json`; `/work` describes its area. Reuse a stable project ID and edit the same manifest as the work changes. There is no need to create or maintain HTML.

```json
{
  "schema_version": 1,
  "project": {
    "id": "example-study",
    "title": "Example study",
    "summary": "A short description of the saved work and its present limits.",
    "status": "in_progress",
    "kind": "research",
    "featured": false,
    "metrics": [
      {"label": "Reviewed records", "value": 12, "detail": "From the saved dataset"}
    ],
    "tables": [
      {
        "title": "Findings",
        "columns": [
          {"key": "item", "label": "Item"},
          {"key": "status", "label": "Status"}
        ],
        "rows": [{"item": "Example A", "status": "Needs another source"}]
      }
    ],
    "artifacts": [
      {"label": "Saved report", "area": "data", "path": "example-study/report.pdf", "kind": "document"}
    ],
    "notes": ["Only cite results actually established by the saved work."]
  }
}
```

Only link existing artifacts. Paths must be relative POSIX paths in `work` or `data`, without traversal or host paths. Supported media and documents are presented according to their type; the original files remain the source of truth. Text is displayed as content, not executed as HTML or scripts.

Keep manifests small and useful: titles, conclusions, evidence, quantities, artifacts and limitations. Do not include credentials, private conversations, private reasoning, or configuration dumps. A manifest is an explicit selection of material for a user-visible page.

### Use saved files directly

A table can reference a CSV or JSON file instead of repeating its rows in the manifest. Select only the columns you want visible:

```json
{
  "title": "Findings",
  "columns": [
    {"key": "name", "label": "Item"},
    {"key": "score", "label": "Score", "type": "number"}
  ],
  "source": {"area": "data", "path": "study/results.csv", "format": "csv"}
}
```

Put this entry in `project.tables`. Numeric columns power the existing interactive charts; invalid numeric values remain unavailable rather than becoming zero. JSON sources must select an array of records, optionally using `"pointer": "/results/rows"`. An optional `sha256` pins the selected file revision. Changed pinned files are reported as unavailable until reviewed. Unpinned references follow the current saved file.

Each source is read up to 32 MiB; a refresh reads at most 64 MiB of distinct referenced files and displays up to 2,000 rows per table. The page reports the displayed and total row counts. Source files are unchanged. These are presentation budgets, not limits on the agent's work.

Documents appear as download cards. Add `"preview": true` to a text, Markdown, Python, JSON or CSV artifact for an escaped, collapsible source excerpt. Source previews never run code. Images, audio, video and 3D previews keep their existing viewers. Updating the saved file is enough to refresh the page; no model-written HTML is needed.

## Finished work and evidence

Set `featured: true` to request inclusion on Profile. This alone does not make a project complete or verified. Profile also requires a completed status and trusted saved verification. An author-supplied `verification.ready` claim is ignored.

Use ID `research-<task_id>` or `design-<project_id>` to add presentation details to the corresponding canonical saved project. This preserves its stored evidence. Alternatively, a manifest may include `"verification_ref": {"agenda_id": "existing-agenda-id"}`. This references the host's saved verification ledger; the current completion receipt must pass and cover every declared artifact. The publisher also checks artifact hashes when preparing verified work.

Technical checks have limited meanings. A successful calculation does not validate a forecast; a geometry check does not certify a manufactured product. Progress retains incomplete and uncertain work rather than presenting it as a finished achievement.

Saved task lifecycle takes precedence over stale website curation. Archived or parked work stays hidden, using exact task/project bindings rather than title matching. A small metadata-only `website_lifecycle.json` mirror is refreshed after committed task changes, so the separate page updater never needs to open the active knowledge database. Selected research cleanup retains deletion markers to prevent old manifests from bringing cleared work back. A new canonical source revision may intentionally reuse the ID.

Raw discovery records are not eligible candidates, researched candidates or ranked recommendations. Optional `discovery_source` must be an exact public source hostname, such as `api.example.com`. It associates saved cache metadata, counts and discovered titles/dates with this project. It does not perform research, re-fetch a website, or infer conclusions on the agent's behalf.

## Files and troubleshooting

The local updater keeps its generated state under `user_data/website_publisher`. Its `published.json` and service state help diagnose refresh or connection problems. Do not share the service state: local preview URLs contain access tokens.

The user-only project wipe includes website content manifests and generated current/previous page snapshots. It preserves theme settings, templates, skills and the running service's connection/lock files. VM outbox manifests are part of the workspace project-cleanup scope; protected tool dependencies remain subject to the existing preservation rules. A temporary maintenance marker pauses derived-page updates during cleanup. A retained cleanup-generation marker prevents an older in-flight collection from republishing deleted project content after cleanup ends.

If a page cannot open, retry the header button after the local service starts. If a project is missing, check its saved record or manifest, artifact paths and verification status. Do not mark incomplete work verified merely to make it appear on Profile. Turning automatic updates off freezes the last successful presentation; it does not stop the agent or alter its project files.
