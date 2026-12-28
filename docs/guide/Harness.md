# Harness reference

For project iteration guidance, open **Kanban → Prompts & Schemas** and search
`PROJECT_ITERATION_GUIDE`. It applies to normal project work and continuation;
it supplies a work/check/revise pattern, not a project design. Edit a task's
**Brief** for its current milestone and next step. Model settings and ARC trial
rules are separate.

For a first edit or import/export, start with the [Harness quickstart](Harness-Quickstart.md). This page describes the saved contracts, mechanisms and boundaries in more detail.

Open **Kanban** to see the compact task board above the embedded **Harness editor** and **Prompts & schemas**. Drag the divider to give the board or editor more room.

Use the board to follow work, the graph to inspect the agent's stages and build supported workflows, and the prompt/schema library to customize eligible instructions and contracts. The installed core flow remains host-controlled.

![Kanban and the visual Harness editor with demonstration tasks](../../assets/docs/harness.png)

*Actual application UI with sample tasks and the core Harness map. This capture does not show an executed workflow.*

## Decisions during execution

**Act now.** A workspace sequence can check a returned field before taking another step. For example, an inspection can select a second read when it finds data or a different read when it finds none. The agent chooses both paths in advance. Each still needs the usual permissions and validation.

- Attach a `check` with `pointer`, `op` and `value` to the step producing the receipt. A match continues. A confirmed mismatch pauses unless the penultimate step specifies an `otherwise` replacement for the final step.
- Missing, ambiguous or partial evidence pauses the sequence. A changed objective also stops continuation. **Preview** can compare the first check with past results for the same operation. History never authorizes a new action.

**Think ahead.** With continuous Activity enabled, an approved local job can keep running while the resident model considers what to ask next. **Running · thinking ahead** indicates that overlap. It skips short jobs, a busy worker and recent prompt-cache hits. The next planning turn can use one question if the saved result and current task still match. A user update takes priority.

**Reuse a procedure.** Repeated verified sequences or an inspection followed by a successful check on two different inputs can surface in **Draft from runs**. Review the inputs and steps before saving. A suggestion cannot run itself.

**Review a failure.** If the same check ran before, the next decision can compare its recorded outcomes and whether the input snapshot changed. In visual work the agent can compare recent effects of the same control and inspect the differences between similar views.

Open **Memory → Timing → Recent events** and hover over **complete · long** to compare a generation with earlier calls. This label describes output length. The call completed successfully and the label alone cannot establish repetition.

## Tasks and verification

Open a task to inspect its details, dependencies and verification requirements. Dragging it between columns changes its state; it does not execute a tool. Completed work still needs evidence. **Focus next** schedules a ready item at the next safe assessment boundary.

The task's **Overview → Progress** summarizes the existing brief, phase handoff
and checklist: current milestone or focus, next step, open issues and recent linked receipts.
It makes no model calls and does not infer success from an opened preview.
**Edit → Brief**, **Edit → Checks** and **Phase…** edit those same saved records;
**Checklist** resolves the linked observations against the task.

For iterative work, the agent authors a milestone, works, checks the result,
revises and saves its next step. It can repeat this within one project without
creating a workflow for every change. Phase notes and checklist assessments are
authored context; a completed tool run is execution evidence, not proof that
the whole goal is finished.

## Shared authorship and management

The user and agent read and edit the same saved task cards and executable workflow definitions. Agent-created work appears in Kanban without modifying the GUI. Creation, editing, archiving and importing do not start work or add an agenda.

Origin badges distinguish **Built-in**, **Imported**, **User**, **Agent** and **Unknown**. The agent label follows its configured name. Origin stays fixed; the latest editor is recorded separately. Older records whose creator was not recorded remain Unknown rather than being attributed to their last editor.

**Managed by** separates authorship from control: **Shared** allows both editors, **User** prevents agent edits, and **Agent** identifies agent-managed work while retaining user control. Only the user changes an existing item's management grant.

Workflows created by the agent are agent-editable by default. User-created, imported, built-in and unknown-origin workflows default to user management. To let the agent revise one, open that workflow's **Settings…** and explicitly choose **Shared** or **Agent**. This grant applies only to the selected workflow; importing a package never grants agent editing. Task cards remain Shared by default.

The agent can instead fork a locked workflow into its own draft copy; the parent ID and revision are preserved locally. Forking does not rewrite the original or run the copy. User-created copies remain user-managed unless explicitly shared.

Workflow lifecycle is **Draft**, **Active** or **Archived**. Drafts and archives stay inspectable but cannot start new runs. Tasks retain their usual board statuses, including Archived. Use the archive view/filter to find and restore retained items. These controls do not permanently delete records or interrupt a running task.

History shows saved revisions and their editors. Restoring earlier content saves a new revision after ordinary validation; it does not rewind run receipts, verification evidence or permissions. Running workflows retain their pinned definition, including after the library definition changes. The core harness map still describes installed code and is not a self-modifying scheduler.

The agent accesses these same operations on demand through `mini_task` → `harness`: `list`, `save_task`, `save_workflow`, `history`, `fork_workflow` and `restore_revision`. Ownership metadata is stored by the host, not injected into every reasoning prompt. This adds capabilities without assigning the agent a workflow-building task.

## Read and edit the graph

The core graph explains the installed conversation, memory, reasoning, tool and self-assessment stages. Its labels distinguish the categories below; color is an additional cue.

| Category | Color | Meaning |
| --- | --- | --- |
| Core code | Rose | Installed behavior shown for inspection. |
| Settings | Green | Supported typed configuration controls. |
| Prompts | Purple | Registered instruction blocks. |
| Schemas | Cyan | Structured contracts enforced by the host. |
| Tools | Blue | Available operations and their contracts. |
| Checkpoints | Amber | Places where execution can yield. |
| Branches | Pink | Decisions based on actual operation receipts. |

For model tuning, select [Reasoning or Runtime and cache](Harness-Quickstart.md#inspect-model-settings). The graph and **Agent Config** share these settings. Staged changes show conflicts and restart requirements before application. Use the prompt/schema library for editable instructions.

A workflow graph supports operation, branch and checkpoint nodes. Connect their ports to define the flow. Saving a workflow does not run it. Execution retains the ordinary permissions, validation and cancellation controls. Interrupted side effects are not silently replayed.

The visual loop includes **Predict**, **Compare** and **Reconsider**. These expose model-authored expectations and reviews against observed execution. They are not verified facts, and an interrupted sequence does not automatically count as a failed prediction.

Repeated operations remain visible even when a small part of the image keeps changing. The current decision checks the claimed effect against the evidence; it does not add a separate review call or force a different action. A changed image alone does not prove progress.

Use belief `lifetime: session` for findings that should survive new observations. A just-expired observation finding appears once with its original reference, clearly marked as historical. It is never silently revived or promoted to fact.

**Validate / format repair** also recognizes a completed strict JSON object inside a single final explicit JSON fence after plain prose, or followed by one surplus closing brace. Embedded quoted phrases are allowed in that prose; competing values, JSON member fragments and unfinished quotations are rejected. It never fills fields or chooses between competing payloads. Ambiguous or incomplete responses remain rejected; schema, action and evidence-reference checks still run before execution. Saved receipts identify any framing normalization.

For an eligible enum error in a completed response, one short correction request receives only the rejected public response and relevant field constraints. Thinking is off for this request. It can replace only the reported enum values or decline; actions and reference IDs are protected. Missing structures, ambiguous schema branches and evidence-dependent repairs return to the main planner. The corrected object must pass the full effective schema and all ordinary reference checks. Receipts record correction time and outcome; an identical failed response/contract is not corrected repeatedly. The correction prompt is available from this node's **Prompts** view and in Harness export/import. Active batches keep their frozen prompt snapshot.

Choose **Visual trials** above the graph to focus on the observation → decision → validation → execution → feedback loop. Solid paths show the main route; dashed paths show conditional recall, prediction/review and correction. This view changes only what is displayed.

**Visual decision** uses Compact instructions by default for new trial batches. It consolidates repeated guidance without changing the action schema, evidence, reasoning policy or execution checks. Select that node to edit its supported settings, then **Prompts** to open the Compact instruction blocks in the prompt library. Saving a prompt or applying settings persists the change; running and saved batches retain their snapshots. Standard preserves the previous instruction layout as a fallback. Core connectors describe installed code rather than editable scheduling; separate custom workflow graphs remain editable as before.

Compact instructions treat memory updates and reviews as optional support, and ask the model to maintain concise current understanding, uncertainties and intent. Working memory prioritizes recent model-authored intent and its premises alongside explicit references. This is selection of existing claims, not a host-authored summary or a judgment of their truth; the full archive remains available.

For selected image pairs, the observer receives up to four pixel-change regions to inspect and describes concrete before/after differences. Unclear changes remain uncertain. A host pixel match confirms only whether pixels changed as predicted—not the explanation or progress toward the goal. The model saves useful findings through cited `belief_updates`; `session` findings survive subsequent observations, while uncertain interpretations remain hypotheses. Notes are not automatically converted into conclusions. These checks use the existing decision pass and preserve schema/reference validation.

**Gemma 4 E2B · Google QAT · vision** is the standard local observer option. Download it in **Models**, then choose it in **Agent Config → Advanced → Vision observer** or **Trials**. Both use the same observer for compatible text-only reasoners; native-vision reasoners can use their own images directly. **Detailed** preserves small-feature image detail. Observations request concrete geometry and changes, with unique per-image labels; uncertainty remains explicit. The separately labeled Huihui model remains available for existing configurations.

Automatically attached prediction-review references use separate status cards. They cannot displace current focus items. Retired or contradicted claims remain identifiable as such, with links to the original records; an automatic reference does not make an old claim current again.

Decisions commit atomically by default. The model can declare `memory_commit: independent` when its actions do not require the accompanying belief edits or review. If that optional memory group is invalid, the host can execute the unchanged actions only after the complete retained decision, action schemas and references pass validation. Dependencies on new aliases or beliefs being revised prevent this split. Proposed notes and the entire memory group are saved as an **uncommitted draft** in the decision archive; previous notes remain active. The next decision can inspect the draft or leave it pending, without automatically retrying inference or replaying actions. Incomplete or ambiguous output is never eligible.

Eligible memory-only follow-ups in an unchanged environment can use a smaller packet. It retains current images, working notes, selected beliefs and the last execution checkpoint, with links to archived details. [User setting only](Qwen4-Tuning.md#choose-reasoning-effort) keeps the main level even for a smaller packet. **Auto switching** can reduce effort for supported follow-ups after checking the observations and pending reviews. A deep review keeps the main level. Receipts report the chosen mode and packet savings.

For supported schemas, Strata factors repeated alternatives into shared rules in the model-facing text. The original full schema and all action/reference checks still validate the response. Other decoder paths keep their existing schemas. This reduces repeated contract text; it does not guarantee valid generation or eliminate recovery.

Benchmark summaries include moves per decision and inference seconds per move/decision, alongside outcomes. Completed, reset, failed and unfinished level visits remain separate; missing measurements are not reported as zero. These ratios describe work and latency, not reasoning quality or proof of improvement.

## Prompts and schemas

Search by name, area or source file, or filter the categorized library. Each selection identifies its source and whether an override is editable. Prompt text, schema fields and JSON source have appropriate editor views. Generated context and storage definitions remain read-only.

Use **Changes from default** to inspect a draft and **Save changes** to create a revision. **Version history** can load an older revision as a draft; save it to apply it. **Restore default** removes the saved customization. Navigation and closing protect unsaved drafts, while filtering keeps the current editor open.

Overrides remain bound to the source and saved revision they were created from. If another editor or a source update causes a conflict, review it before saving again. Schema edits must preserve required execution constraints and pass the host validator. These edits do not rewrite user requests or observations.

Prompt changes affect future requests. Running trials retain their frozen template snapshot.

## Saved results and browser recovery

Large saved tool results include a compact `collections` index with exact record-page calls. Follow `next_read` to continue the same selection; a partial page is not a failed fetch or proof that data is absent. `read_self` with `view="fields"` accepts an optional JSON pointer to search within a saved subtree. Omitted values remain in the original record, and retrieval does not rerun the producing tool. Compact activity receipts retain the selection and continuation between turns.

Opening the current browser URL observes the existing page without reloading. Duplicate detection follows meaningful page/control changes, not screenshot redraws. Explicit unusual-traffic, CAPTCHA and access-denied pages return a blocked result and prevent further agent requests to that origin. Handle the challenge manually in the live browser, then use **Resume** in the browser monitor to permit a recheck. Unresolved challenges block again; other permitted sources remain available. No challenge bypass is attempted.

## Task phases and sourced research

Use **Kanban → More → Phase starters…** to open a research, assessment, comparison or verification draft. Save it to make a reusable workflow. These starters are optional building blocks, not a new automatic agenda or an extra routing model. The existing visual benchmark loop is unchanged.

In the node editor, **Phase…** edits the reusable guidance and completion criteria. Research nodes have mode selectors and schema-backed fields. **Inputs from prior steps** links a parameter to a JSON pointer in run inputs or a previous tool receipt; **JSON text** serializes an object for a payload field. Actual values pass the full tool contract before execution. No expressions execute. This lets tools pass saved records without having the model retype them.

On a task, **Phase…** shows its goal, summary, reference IDs, unresolved questions, next step and selected workflow revision. Saving a handoff does not start work. An existing run must be at a safe checkpoint or completed; its old continuation cannot replay after handoff. Runs pin their workflow revision. A model can choose a phase in its normal turn through `mini_task` operation `harness`, mode `handoff`; ordinary work need not use phases.

The six starter graphs each execute one supplied request and checkpoint. For **Run**, supply `inputs` as `{"request": {…the selected tool request…}}`. Edit the graph to chain useful operations and checkpoints. Discover the exact contract through `read_self` tools; `harness` mode `list`, kind `templates` exposes the same starters to the agent. The on-demand workflow guides are `research.phases` and `research.market_comparison`.

Tool documentation puts usage and a mode index first. For example, `mini_task` with `operation="tool_help", id="research", mode="create"` reads just the creation contract. Omit `mode` for the full guide. Host documentation pages default to 12,000 characters and accept an explicit `limit` up to 24,000; follow the returned continuation to retain the same mode and snapshot. This is documentation, not execution or a permission grant.

The working agenda prefers concise wording around 2,000 characters, but accepts and preserves up to 65,536. Keep full specifications in their existing source records and reference them when practical. Longer accepted goals are not clipped; incomplete overview cards never establish that all requirements were completed. The selected model's context and generation settings still apply.

For public Google queries, open the [Google research workflow](../../pandora/creative_workflows.py) through `read_self`, section `workflows`, id `research.google`. It uses visible browser text and current controls for Search and optional AI Mode follow-ups, with visual review only when needed. Web Access, Autonomous Web Access for interaction, and explicit Allowed Sites remain required. AI answers are attributed leads; important claims are checked against their actual citations. Google documents [AI Mode follow-ups](https://support.google.com/websearch/answer/16011537) and [unusual-traffic challenges](https://support.google.com/websearch/answer/86640); availability, sign-in and challenges remain subject to the normal user-handled browser flow.

The operation selector and tool guide check current search permissions. `web_search` uses allowed Bing/DuckDuckGo providers; Google uses the visible browser. With only Google allowed, the selector omits the unavailable `web_search` route and explains the browser option. Discovery never enables a site or launches a request; execution still checks current permissions.

Public reads and browser navigation share source pacing and access holds. Repeated API calls are spaced;
HTTP 429/server failures report a cooldown, and access challenges require operator review. Switching
tools or query strings does not clear a hold. Holds persist across app restarts without storing query
text, page contents or credentials. Existing cached observations retain their original timestamp and
freshness rules; saved-data paging does not refetch the source. Search can use another independently
allowed provider, but does not retry a blocked provider through its alternate endpoint.

In the browser monitor, **Blocked hosts** shows source holds and retry timing. **Take control** pauses
the agent for manual recovery; **Resume** clears manual holds after review while retaining server
cooldowns. CAPTCHA checks are handled by the operator, never bypassed. Search-result links need their
own Allowed Sites entries before the agent can read those pages. A blocked source remains an explicit
research gap, not an empty dataset or evidence that the requested investigation is complete.

`research` stores versioned candidates, cited evidence, assessments and reproducible ranking records. Full data stays in `research_workspaces` beside the local memory store; Kuzu holds incremental discovery/dependency metadata. Reads are paginated, changed evidence invalidates dependent assessments, and quote-only changes can reuse forecasts. Explicit publication writes a CSV and JSON audit locally; its returned `document_spec` can be linked to a normal sandbox `write` operation as JSON text, then built with `document_build`. Saved reports still need normal content and layout checks.

Task research saves require **Adapt own memory** (`reflection_allow_learning`). Autonomous saves also require **Save task research** (`reflection_allow_research`, enabled by default); disabling either blocks autonomous writes while research reads remain available. **Read knowledge bridge** is a separate optional read-only source and is not required for task research. Saves requested in conversation or through Kanban Run can bypass the autonomous research switch, but never the learning master. The host carries this distinction through workflows and action sequences; model payloads cannot grant it, and saved runs do not retain user authority for future autonomous continuation. These controls do not enable broader knowledge or persona permissions. Cancellation, activity ownership and visual-trial isolation remain enforced. Tool guidance names the disabled setting instead of encouraging unchanged retries.

For a working view, request `research` mode `context` for a task. Use a narrow `query`, or `focus` references with `kind` and `id`, to select relevant records. Optional `known` references also include the previously observed `revision`; unchanged records then use compact references. Selected records include their dependencies without repeating shared evidence. `offset` and `limit` page the selection. For example, the tool payload can be:

```json
{
  "mode": "context",
  "task_id": "observed-task-id",
  "focus": [{"kind": "candidates", "id": "observed-candidate-id"}],
  "known": [{"kind": "evidence", "id": "observed-evidence-id", "revision": 2}],
  "budget_chars": 16000
}
```

The default `budget_chars` is **16000 characters**. It bounds the delivered context view, not the saved archive, and makes no model call. Cards select existing saved fields and label source observations, authored assessments and calculated results separately; they do not invent summaries or turn estimates into verified facts. An unchanged reference means its saved revision matches the supplied revision.

Cards may include saved authored summaries with their caveats, never a host-generated summary; pass the returned `workspace_revision` as `expected_revision` when continuing a context page to reject a changed workspace.

Inspect the response’s explicit omissions before making a decision. Omitted detail is still available: use mode `read` with the observed `task_id`, `kind`, `id` and optional `revision` to expand an exact record. A budget omission does not mean evidence is absent. On later turns, reuse observed references and retrieve changed evidence or a specific unresolved question instead of loading the entire research archive. This view is requested only when useful; it adds no global prompt or automatic phase transition.

`market_research` reads the **Polymarket US** public API. Capture mode saves normalized source observations directly, preserving existing candidate decisions and returning compact references. It requires operator-enabled web access and `gateway.polymarket.us` in Allowed Sites. It does not enable web access, use credentials, inspect account balances or place trades. Requested collection size does not establish complete coverage.

The original flat-cost ranking method is `binary_contract_ev_v1`: unit binary payouts with author-supplied YES probabilities, uncertainty, observed quotes and fee assumptions. It reports expected/conservative value and missing or stale inputs. The quantity-aware alternative is described below. Neither method establishes forecast accuracy, performs portfolio optimization or guarantees profit. Other task domains can use the shared evidence/phase mechanisms and normal calculation/code tools; they must not reuse this payout model indiscriminately.

### Numerical analysis and forecast evaluation

The on-demand guide `research.analytics` describes the following `research` modes. They run calculations locally without an extra model call. Each save requires the current `expected_revision`; no mode creates an agenda, trades or changes model settings.

| Mode | Purpose |
| --- | --- |
| `screen` | Apply explicit numeric bounds and declared units to saved candidate/source fields using JSON Pointers. Use `transform: "days_until"` with `unit: "days"` for dated deadlines. Results are pass, fail or unknown; missing values are never zero. |
| `cost` | Simulate either `quantity` contracts or an all-in USD `budget` with explicit `quantity_step`, using saved book levels, outcome mapping and sourced fee assumptions. Depth and size constraints remain explicit. Budget sizing reports `sizing`, `budget` and `unspent_budget`. |
| `sensitivity` | Recalculate a saved ranking under declared probability/cost changes, optionally for selected candidates. Return rank ranges and top-N stability instead of repeating every full ranking. |
| `forecast` | Freeze an exact assessment revision before a future resolution cutoff, with one stable `event_key` per binary question. |
| `resolve` | Record a sourced YES/NO outcome, void or unknown. Corrections use a new immutable ID and `supersedes`. |
| `calibration` | Score frozen forecasts with Brier/log loss and probability bins; report sample size, duplicate/pending/void exclusions and limitations. |

For quantity-based ranking, preserve the candidate's fields and attach the saved `cost_id`, then select `binary_quantity_ev_v2`. Its metrics are `expected_profit`, `conservative_profit`, `return_on_cost` or `conservative_return_on_cost`. Exact total cost includes the prices consumed from the book and supplied fees; spread and price impact are not subtracted a second time. Comparisons require comparable quantities or an explicit cost-normalized objective. Costs are simulations, not fills or certification of the venue's fee rules. Missing or stale data is excluded; the original flat-fee method remains available.

Allocation is dollars committed; quantity is contracts. In this calculation model, a winning unit contract pays **$1**, while net profit is payout minus the all-in purchase cost. A **$1 allocation does not require $1 profit**. Supply either `quantity` or `budget` to `cost`; budget sizing also needs the permitted `quantity_step`. Reuse saved book and fee evidence for these calculations. A new research pass is needed only when relevant inputs are missing, stale or changed.

Quantity ranking optionally accepts `policy.budget` with `total`, `max_positions` and optional `per_candidate`. Its `budget_check` sums the first `max_positions` ranked rows and reports `total_budget`, `total_cost`, `unspent_budget`, `over_budget_by`, `within_budget`, `selected_candidate_ids` and `per_candidate_exceeded`. This is an affordability check on the existing order: it neither optimizes nor reorders the list, chooses an allocation, or imposes a profit floor. Inspect violations before deciding whether to resize or revise a selection.

Screening supports any sourced numeric subject. The supplied units and source interpretation remain assumptions. Sensitivity scenarios are alternatives, not measured probabilities; their frequency is not a confidence score. Calibration uses the original frozen YES estimate even if later assessments change. Changed question/rule sources or outcome evidence prevent silently scoring incompatible records. Distinct declared event keys do not establish statistical independence, and small/selected samples do not establish forecasting skill. Scores never automatically rewrite probabilities.

Collection size and time horizon belong to the task, not global agent defaults. Set `task.expected_count` to the desired candidate count and inspect coverage; more fetched records may be needed after exclusions. A deadline screen can use `minimum: "0"` and the requested maximum days. This is a dated snapshot, so refresh it as time passes. Distinguish an event or trading deadline from expected settlement and funds availability. Earlier settlement can guide selection among otherwise comparable candidates, but the arithmetic ranking does not silently add a time bonus or annualize short-term estimates. Save timing evidence and explain any selection that differs from the numeric rank.

Analyses, frozen forecasts and resolutions persist alongside existing research records and project-wipe rules. They are available through compact `context` references and normal `read` calls. Use `read(kind="analyses", id=..., revision=..., view="summary", offset=..., limit=...)` to page saved results without rerunning a calculation. `verify(kind="analyses", id=...)` replays pinned inputs and reports whether current inputs have changed. Existing ranking verification and local CSV/JSON publication also support the quantity method. No live workspace migration occurs until an authorized save.

Exact record reads return a complete record when it fits the default 12,000-character page. Explicit `content_limit` values from 100 to 48,000 are supported; larger records retain lossless, revision-pinned continuations. The compact research context remains 6,000 characters by default, independently of these record-read sizes.

These modes are editable in the existing Kanban research-node payload form. Phase starters expose the same schemas; Harness export/import carries definitions and compatibility requirements, not private research data or new host implementations. A receiving installation must support these modes.

Project wipe removes task research and phase journals. Retained expertise and reusable workflows follow their own retention settings. Each research workspace can hold up to 128 MiB of JSON, including revision history, within the app storage budget. If a save would exceed that limit, the previous revision stays intact. Use a separate workspace for further work.

## Research reads and continuation

Large completed tool results stay intact in their saved Activities. Automatic planning receives compact structural references, source identity and page progress instead of copying bulk arrays into each prompt. This applies to ordinary planning and resumed work. It does not summarize unseen claims or treat omitted data as inspected evidence.

Read coverage now includes completed history pages and repeated reads. Coverage survives unrelated research edits only when the saved records still match their checked versions. Progress shows the latest saved findings separately from reading activity; older agenda counts do not override current saved-state facts. These receipts neither prohibit a recheck nor require the agent to save a conclusion.

Candidate edits preserve their source links when those fields are omitted. Replacing a link requires a complete, valid saved-source reference. Historical recovery accepts only an unambiguous, still-valid link and adds a new revision; it does not rewrite judgments or discard earlier records.

Research status separates **unreviewed**, **in progress**, **missing**, **blocked**, **reviewed** and derived **stale** results. Candidate `review` records the agent's work status, reason and affected field pointers; it never establishes eligibility. Source views distinguish absent fields, explicit nulls, empty values, unavailable sources and omitted previews. Zero and false remain actual values. A blocked source needs its existing permission or access problem resolved; these labels grant no permissions.

Progress separates discovered records, available source links, numeric screening, explicit eligibility, assessments and rankings. Compatible screening pages are combined without counting a candidate twice. Different criteria remain separate, and stale checks are excluded from current pass/fail counts. A numeric pass is not a completed assessment. Reads do not advance these milestones, and a discovery target never means "stop after the first page."

Relative-time screens record the next threshold boundary. On reading an older or newer screen, Pandora checks that boundary independently of source freshness; crossing it requests a recheck without changing the saved result or criteria. Cached progress also expires by the clock, even if no research file changed.

Source refreshes may update a candidate's source link only when its stable identity matches uniquely in both saved source versions. Reordered rows are handled by identity, not by assuming the old array position is unchanged. Missing or ambiguous identities stay visibly unresolved. Authored prices, judgments and their evidence pins remain unchanged until the agent revises them.

Candidate `upsert` defaults to replacement for compatibility. Use `update_mode: "merge"` for a partial update that retains omitted fields and metadata keys; supplied structured fields such as `price` or `rules` replace as whole validated fields. Use replacement when deliberately removing content. Both modes retain revision checks and source-reference validation. These controls appear through the existing Kanban research payload schema and work with the same research tools across tasks.

Routine continuation prompts reuse identical text within the same message and omit redundant goal-selection scaffolding after a goal has been accepted. Research mode selection can narrow the argument schema in the existing tool-selection pass. The final call still passes the complete schema, reference, permission and selected-mode checks. No model settings or task rules change.

Use `read_self` with `section: "activities"`, the saved `id`, `pointer` and `view: "records"` to read whole records. Optional `fields` selects direct property names, and `offset`/`limit` page rows. Large omitted values retain exact pointer reads; omit `view` to retrieve a lossless character page. The returned hashes and timestamps identify the historical source. Existing research workspace revisions and raw reads remain unchanged.

Public market pages now use the shared local fetch-cache mechanism. Identical authorized requests can reuse saved source data for 60 seconds for listings, 30 seconds for detail and 5 seconds for order books. `refresh: true` bypasses reuse. `expected_source_sha256` retrieves an available exact historical snapshot regardless of age; it is explicitly labeled historical. Continuity receipts retain observed page offsets, timestamps and next cursors. Changing page sizes never substitutes or skips requested pages, and changing filters/order/provider creates a separate scope. Reuse does not certify current quotes or complete market coverage. Prefer saved reads for ongoing analysis and fetch again when freshness matters.

Cache snapshots are bounded separately (128 MiB / 512 snapshots) and use the existing application storage budget. At capacity, prior snapshots remain intact and new results can still be saved as normal Activity/research evidence; the cache reports that reuse storage was unavailable. No model, context, permission, research goal or agent decision is changed by this mechanism.

Public `read_web` responses have a `snapshot_id`. Follow the returned cursor to read the same captured response, even after the normal URL cache expires. `refresh:true` explicitly acquires fresh data. Snapshots occupy bounded RAM (16 responses / 32 MiB); after eviction or an app restart, an unavailable snapshot fails clearly instead of silently combining old and new pages. Saved research snapshots and evidence remain in their task workspace.

For JSON, `json_pointer` selects an array and `fields` selects record keys. Offsets then count whole records, with missing fields reported explicitly. This avoids reasoning through fragments of a large JSON document. Fractional numbers are returned as exact source strings. Existing structured adapters can capture normalized records directly into research; neither fetching nor saving establishes that a claim is true or a task is complete.

**Continue a saved read** lets the model request the next page of an unchanged task without planning the tool call again. Under **Agent Config → Basic**, **User setting only** keeps the main reasoning level for this step. **Auto switching** can use the routine level. The **Routine steps** token ceiling applies to both.

Changes, errors, user updates and unpinned reads return to normal planning. Pandora checks the page cursor and agenda again before dispatch. Network permissions and cancellation still apply. ARC trials skip this branch. Find its prompt in the Harness editor under `idle_read_continuation:READ_CONTINUATION_PROMPT`. See [Limits and context](Limits-and-Context.md).

Design references: [RFC 6901 JSON Pointer](https://www.rfc-editor.org/rfc/rfc6901.html) defines record selection syntax. [Building effective agents](https://www.anthropic.com/research/building-effective-agents) supports keeping tool interfaces explicit and workflow composition simple; actual eligibility and speed decisions here come from Pandora's measured activity receipts, not a claimed benchmark improvement.

## User updates at execution boundaries

### Parked work and fresh starts

Ordinary routing passes a concise next-step description to the argument planner. Its shared schema, grammar and validator allow up to 32,000 characters; this is a ceiling, not a writing target. The JSON reader also allows escaped Unicode without a smaller hidden limit. This allowance does not change reasoning, code or document budgets, and the complete request must still fit the selected model context.

User-paused or archived tasks are excluded from autonomous work, including saved continuations and workflow execution. Reopen the task explicitly to resume it. These holds are stored by task/project/source identity, independently of later metadata edits. A fresh user request can start new work; merely finding an old request in conversation history does not reopen its project.

Resetting the agenda or using **Memory → Clear Project Work** retires earlier requests from automatic goal selection. Retired task receipts and workspace inspections are also excluded from automatically assembled planning context, including saved continuations. Conversation history, identity, skills and reusable knowledge remain available for explicit retrieval. Project cleanup keeps this eligibility boundary even when it removes the underlying task records. Queued user updates are included in goal reconsideration as well as ordinary planning; their delivery status does not claim that their requested work is finished.

For a targeted restart, choose **Selected research** in the same cleanup dialog, check the saved workspace IDs to remove, and type `CONFIRM WIPE`. This deletes their structured research files, research graph records and directly attributed tool receipts. Linked agenda cards are archived and their pending updates retired. Shared conversations, logs, raw web caches and unowned VM files remain; this is a scoped project reset, not erasure of every historical mention. Cleanup leaves work paused and opens a blank working conversation for your next request.

Research creation is linked to the host-recorded task or conversation handoff, not the model's proposed name. Repeating `create` resumes that workspace and returns its actual ID, revision and counts without overwriting it. `separate_workspace:true` explicitly creates another dataset and keeps the previous one. Ordinary edits still require the exact task ID and revision. A compact `active_research` receipt survives agenda revisions; selected data is retrieved on demand. Links live in `research_workspace_links.json`, follow project cleanup, and are not part of persona or shareable harness packages.

Public-source failures distinguish local argument/JSON selection errors from website blocks. A selection failure retains its successful source snapshot and reports available array paths; correct the read without refetching. Planner failures also retain sanitized schema locations so the next turn can repair its response contract without repeating an uninformed retry. Schema and reference validation remain mandatory.

The **User updates** node shows the host inbox used by ordinary conversations and background activities. It is a code mechanism, not an extra model or an editable scheduler. Queued text is scoped to the current conversation or agenda/activity and incorporated after inference/tool completion, before another proposed action executes. Original goals, evidence, tool budgets, validation and permission checks remain in force.

Background planning also checks for updates before each new model stage, including nested goal,
tool-selection, argument and draft-review stages. Active inference finishes normally; a pending
update prevents another outdated stage from starting and returns to the normal scheduler to rebuild
context. This check works with prompt previews disabled and does not create a failure or cancel work.

The inbox records queued, included, waiting, completed and dismissed states. Included means the agent received the text. Check the result separately. Find interrupted requests in **Memory → Queued updates…**. A late update may wait for review. ARC benchmark prompts and state do not consume this inbox. Checks of an empty inbox stay in RAM and require no inference.

## Share phase components

The [research-phase starter package](../examples/research-phases.pandora-harness.json) contains the six editable definitions, their guidance and input bindings. Use **Kanban → Share → Import Harness** or **Export Harness**. Compatibility checks cover required host tools, schemas and workflow features. A recipient needs a Pandora version with these host capabilities; a package cannot install Python implementations or grant network permissions.

Phase state, run inputs, research records, credentials, project history, persona and model/device selections are not included in this starter package. Free-form custom instructions still require review for private text before sharing.

## Share a Harness package

**Export Harness** and **Import Harness** use `.pandora-harness.json` packages. Review the selected workflows, skills, supported settings and eligible instruction/schema overrides before sharing.

Packages exclude model weights, host implementations, device assignments, persona records, conversation/project memories and generated files. Custom code and instructions can still contain private text, so inspect them yourself.

Import checks contracts, source hashes and compatibility. Conflicting existing definitions are preserved, and new learned skills start disabled. Imported workflows retain the package hash, source revision and content hash locally, with Imported origin and User management. Grant agent editing per workflow in **Settings…** when wanted. Packages carry workflow lifecycle but not author identities, management authority or local lineage; an old package without lifecycle means Active. Re-exporting does not disclose local import receipts or creator metadata. Importing does not execute workflows, download dependencies or start an agenda.

Related: [Using Pandora Station](Using-Pandora.md) · [ARC Benchmarks](ARC-Benchmarks.md).

## Share a project or reusable workflow

Select its card in **Kanban**, then choose **Share → Export Project as Example**. The `.pandora-project.zip` includes the start prompt, saved project records, linked research/design files, discovered sandbox dependencies, and selected workflows, skills and tuning. The shared capability library is selected by default because an agent can choose tools dynamically. **Contents** lets you omit items or add files, folders and explicit sandbox paths. Missing files are shown; resolve them or explicitly deselect them.

Selected content is copied unchanged. There is no privacy scan or automatic redaction, including inside scripts, prompts or `.env` files. Review before sharing. Unrelated profile credentials, browser sessions and model weights are not automatically collected. Exports use the reviewed project snapshot while work continues; changing a selected file or definition requires a fresh review.

The recipient chooses **Share → Import Project Example**, reviews the contents and imports. A complete reference copy is kept in an isolated folder. Sandbox source and data dependencies also restore to their original `/work/...` and `/data/...` paths when those paths are free or already contain identical bytes. Different existing files are never overwritten. A busy workspace, incompatible tool contract or missing dependency stops the import with an incomplete receipt; it does not start code or pretend that the installation succeeded.

Imports add definitions through the same validators as local authoring. New skills start disabled; review and enable them before use. Imported workflows are user-managed. Proposed tuning changes use the normal reviewed-settings path. Web access, allowed sites and account connections stay under the recipient's control. Importing never resumes the source user's agenda or inserts their research as current conclusions. Copy or adapt the included prompt to start a new task with your own inputs.

### Write workflows that travel

The authoring rules are the same for a person and an agent:

- Bind task-specific IDs, paths and options to run `inputs` or earlier node receipts. Do not embed one project's IDs as reusable defaults.
- Put helper code and its assets in a project directory. In the node editor, open **Settings → Resources** to list extra files and folders. This edits the same `graph.resources` declarations used by agent authoring, including dynamically opened files that cannot be discovered from operation parameters.
- Use registered operations and the normal schemas. Export/import checks those contracts against the recipient's installation.

For example, a reusable read node takes the recipient's file path:

```json
{
  "nodes": [{
    "id": "read",
    "kind": "operation",
    "parameters": {"operation": "read", "path": "input.txt"},
    "bindings": {"path": {"source": "inputs", "pointer": "/input_path"}}
  }],
  "edges": [],
  "resources": [{"path": "/work/my_tool", "description": "Helper scripts and assets"}]
}
```

Resource declarations describe what to package; they do not grant access or run anything. The agent sees this guidance on demand through its Harness tool documentation. Arbitrary code can construct paths dynamically, so automatic discovery is not proof that every dependency has been declared. Undeclared dependencies and third-party runtimes still need to be supplied by the author or installed by the recipient.

### Full-agent backups

Use **Manage Agents** for a complete personal-agent backup, rather than a reusable project example. Full backups include the database, workflows, skills, project-example payloads and a verified sandbox snapshot. They require the source agent to be closed. Restore creates an inactive profile for review; it does not replace a running agent. Models, machine-specific runtimes, account credentials and active browser sessions remain separate. Explicit imported project payloads are retained unchanged, including files with credential-like names; treat a full-agent archive as private.
