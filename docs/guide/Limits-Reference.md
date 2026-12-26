# Limits reference

For everyday settings, start with [Limits and context](Limits-and-Context.md). This page covers individual controls, per-request exceptions and fixed guards.

Pandora has several kinds of limits. A thinking-token budget controls how long a model may reason on one request. A read-page limit controls how much saved text is returned at once. A preview limit keeps routine context compact. None of these is a limit on how long a project may run.

This guide covers ordinary chat, autonomous work and research. ARC trial contracts have their own limits and saved configuration; the general character controls do not replace those contracts.

## Where to change things

| Location | Controls |
|---|---|
| **Agent Config → Basic → Reasoning model** | Reasoning level, Effort mode, Routine level and Context window · tokens |
| **Dory: Basic / Advanced → Runtime and cache** | Independent thinking switches, fixed or Auto loop depth, experimental Lookup Drafting and Shared Q4 lanes; [details](Dory2-Engine.md#controls) |
| **Agent Config → Advanced → Generation tuning** | Maximum generated tokens, Thinking tokens · per decision, Action selection · tokens, Routine steps · tokens and sampling controls |
| **Agent Config → Advanced → Limits & context** | All optional character budgets listed below; each offers Default, Custom and Off |
| **Agent Config → Basic → Limits & Context…** | Shortcut to the same Limits & context panel |
| **Kanban → More → Limits & context** | Another shortcut to that same panel, not a second copy of the settings |
| **Kanban → core Harness graph → Reasoning** | The same model/phase budgets as editable node attributes |
| **Kanban → core Harness graph → Limits & context** | The shared character policy; the labeled panel is easier than editing its JSON |
| **Kanban → core Harness graph → Runtime and cache** | Main reasoning effort, [Qwen4 runtime and cache settings](Qwen4-Tuning.md#tune-one-setting-at-a-time) |
| **Kanban → Prompts & Schemas pane** | Eligible prompt and schema overrides; an override can impose additional restrictions |
| **Kanban → a saved workflow → operation node** | Explicit tool arguments such as `limit`, `offset`, `content_limit` or `budget_chars`, when that operation supports them |

Save agent settings after editing. Settings and graph changes use the normal persistence/revision checks. Active inference keeps its captured request; it is not interrupted. Newly added controls require an app restart to load the updated code. Model-context changes may require the runtime to reload; request-level effort or phase budgets do not themselves require model weights to reload.

## Working memory

In **Limits & Context → Working memory**, set **Detailed beliefs** (`working_memory_details`, default 16, range 1–1,024) and **Compact conclusions** (`working_memory_conclusions`, default 12, range 0–1,024). Zero switches off extra summaries. Harness exports carry both settings.

Pandora estimates the space left after reserving room for generation. It uses roughly one fifth of the available input as a guide for automatic recall. Each workflow can use fewer records based on relevance, access, page size and the final prompt budget. Explicit reads and saved history keep their own limits. Visual decision receipts record the configured counts, the adjusted limits and what reached the model.

## Vision

**Limits & Context → Vision** controls the minimum and maximum token budget per image for Qwen4 on Strata. Both default to 1,024. The supported range is 8–16,384. A changed budget takes effect on the next worker load.

Separate-observer controls live in **Agent Config → Vision observer → Advanced** and ARC setup's Advanced view. **Image detail** applies to supported observers, **Output budget** limits observer generation and **CPU threads** controls its CPU execution. The observer keeps its own context and temperature settings, independent of the reasoning model.

## Thinking and generation

| Control | Meaning | Default or saved preference |
|---|---|---:|
| Thinking tokens · per decision | Requested upper bound for general reasoning | Existing profile value is retained; fresh configuration uses 65,536 |
| Action selection · tokens | Upper bound while selecting the next action or tool | **65,536** |
| Routine steps · tokens | Upper bound for supported lookup argument, confirmation and read-continuation stages | **16,384** |
| Effort mode | Keep the main level or allow a separate routine level | **Auto switching** |
| Routine level | Effort for eligible steps in Auto when reasoning is on | **LOW** |
| Reasoning level | Main request's effort or Off | Existing preference is retained |
| Maximum generated tokens | Combined generation allowance; `0` means use available context | Existing preference is retained |
| Context window · tokens | Total available space for input, thinking and public output | Existing preference is retained |

For supported **Local GGUF models**, open **Agent Config → Basic → Reasoning model**, choose an **Effort mode** and click **Save settings**. If the controls are missing, check the selected provider and model. A running or resumed trial keeps the settings it started with. Use a [new batch to compare modes](ARC-Benchmarks.md#compare-runs).

**Dory:** fixed loop depth is independent of reasoning-text generation. **Enable thinking** and **Routine thinking** do not change a fixed depth. **Auto** loops use the effort mapping; changing depth discards incompatible prompt history. [Dory configuration](Dory2-Engine.md) covers these model-specific controls.

- **User setting only** uses **Reasoning level** for every reasoning pass. An extra deliberation pass keeps that level.
- **Auto switching** shows **Routine level** when thinking is on. Try **HIGH** for the main level and **LOW** for eligible lookups, confirmations and continuations. **OFF** in the routine field skips thinking on eligible steps. **OFF** in the main field disables thinking in both modes.

In **Kanban → core Harness → Reasoning**, the existing `agent_routine_reasoning_effort` field stores both choices. `inherit` means User setting only. A routine level (`low`, `high`, `xhigh` or `off`) means Auto switching. Older profiles use the same values.

In Auto, visual sessions check the result, images and unresolved conflicts before allowing a lighter follow-up. A higher routine setting cannot raise the main effort in a visual trial. A deep review uses the main level. Model support and token ceilings still apply in both modes. Narrow syntax repairs can run with thinking off and still have to pass schema and reference checks.

The following operations have separate policies.

| Separate path | Current policy |
|---|---|
| Browser screenshot review | `browser_tools.review_browser_image` explicitly disables thinking for the structured visual review. |
| Private file analysis / Think About File | `private_analysis.answer_private` explicitly disables thinking for this separate private session. |
| Saved-draft goal review | `draft_goal_review.review_saved_draft` creates a thinking-off client. It keeps output uncapped when the main output setting is 0; otherwise this review uses a 3,250-token output allowance. |
| JSON separator repair and restricted schema correction | `structured_response` and `schema_correction` explicitly disable thinking for isolated repairs and revalidate the result. |

These policies are unchanged by the routing/routine-budget update. They are code-level request choices, not hidden changes to the saved main reasoning preference.

The current GUI accepts context windows from 1,024 to 262,144 tokens, positive thinking ceilings from 64 to 131,072, and a maximum-generated-token value from 0 to 65,536. These are editor ranges, not promises that every model or device supports the selected size. Choosing 0 for generated tokens removes that fixed positive ceiling; the available context still applies.

The effective thinking allowance is approximately:

```text
min(main thinking budget, applicable phase budget,
    any request-specific budget, available generation/context space)
```

If a positive maximum-generated-token setting is supplied, the current adapter also reserves answer room by limiting thinking to at most 75% of that allowance. A low phase setting cannot increase the total context capacity; a large phase setting cannot bypass it.

Existing profiles retain their context and thinking preferences. The action-selection and routine ceilings are additional request bounds, not guarantees that a request will use that many tokens.

Strata's message “I have thought about this long enough; time to give my answer” is a runtime wrap-up inserted when its thinking budget is reached. It switches to public output. It is not a measurement of elapsed time or proof that the model has completed its analysis.

Switching effort changes request/template settings, not the model weights. Extra thinking tokens can still cost substantial time, and a changed prompt prefix can affect cache reuse. Larger allowances are an experiment in avoiding premature cutoff, not a guarantee of faster or better work.

## Optional character budgets

These are the complete registered controls in **Limits & context**. Defaults below apply when `character_limits` has no overrides; the legacy workspace page setting can also supply its saved value. They are character counts, not token counts. The Common page edits related controls together; Detailed overrides shows every individual setting. Existing custom values are retained, and differing values appear as Mixed on Common.

| Group | GUI label | Base default | What it controls |
|---|---|---:|---|
| Reads | Workspace file page | 32,000 | Text returned from a saved workspace file |
| Reads | Self-knowledge result | 16,000 | `read_self` result text |
| Reads | Self-knowledge source | 16,000 | Source excerpts within self-knowledge results |
| Reads | Source field text | 16,000 | Each prose field retained in normalized source previews |
| Reads | Research record page | 12,000 | Saved research record/source-view pages |
| Reads | Web text page | 16,000 | Readable text from an allowed URL |
| Reads | Web data page | 16,000 | Serialized structured web-data pages |
| Reads | Browser text page | 16,000 | Text returned from browser inspection |
| Reads | Library read page | 12,000 | Subject-library document excerpts |
| Reads | Workflow guide page | 12,000 | Workspace and host guide pages |
| Reads | Library search results | 16,000 | Subject-library search excerpts |
| Reads | Knowledge bridge | 16,000 | Returned text from a configured external knowledge bridge |
| Context | Research context | 16,000 | Compact selected research evidence in the working view |
| Context | Automatic tool preview | 12,000 | Saved results and evidence linked to active beliefs |
| Context | Tool result preview | 16,000 | Tool receipts included in conversation planning |
| Context | Workspace result envelope | 120,000 | Optional text envelope for workspace responses |
| Context | Conversation feedback | 2,200 | Short acknowledgments and errors in conversation |
| Tool fields | Decision summary | 32,000 | Public next-step/route explanation, not private thinking |
| Tool fields | Agenda text | 65,536 | Agenda detail and progress prose |
| Tool fields | Goal review explanation | 8,000 | Public explanation accompanying a goal review |
| Tool fields | Draft content | 262,144 | Text supplied to a saved draft |
| Tool fields | Tool query text | 300 | Query prose in applicable tools |

**Default** retains each operation's existing default and maximum range. **Custom** replaces that optional shared cap. **Off** removes it. Off does not enlarge the model context, remove transport/resource protections or ignore a smaller explicit page requested by the agent.

Some Default-mode ranges differ from the base value shown in the panel:

- Workspace file reads default to 32,000 characters and can explicitly request up to 262,144.
- Saved research record pages default to 12,000; the ordinary per-request maximum is 48,000. Research context defaults to 16,000 with the same 48,000 ordinary maximum. Custom/Off changes these optional character ceilings.
- Workspace guides and host tool help default to 12,000, normally up to 24,000 on request. Their continuation requests retain the selected page size. Custom supplies the shared cap instead. Library reads default to 12,000, with an ordinary maximum of 12,000.
- A tool's `limit` can count **records**, **lines** or **characters**. Read its schema or tooltip. A listing limit of 100 does not restrict a project to 100 artifacts or candidates.

Paging retains `offset`/continuation information. Reducing a page or preview does not erase its full saved source. A compact research card explicitly identifies omitted fields and supplies an expansion reference; it must not be treated as complete evidence.

Self-knowledge paging accounts for the enclosing tool-result JSON and diagnostic metadata before selecting source text. The tighter finite Self-knowledge result / Tool result preview budget applies; Off on only one leaves the other active. Escaped text can therefore return fewer source characters than the nominal page ceiling. Library pages retain their exact source hash and next cursor when shortened to fit. Background context previews remain independently bounded, with omitted source explicitly marked rather than counted as read.

## Other limits relevant to research

Not every remaining guard is a GUI preference. The table below identifies additional limits on the ordinary research path. It is not an inventory of every filesystem, image, hardware or security bound in the application.

| Mechanism | Current bound | Where / why |
|---|---|---|
| Input preflight | Derived from context and output reserve | `conversation.conversation_budget`; approximate character accounting before native tokenization |
| Message history | Derived from context, between 12 and 384 messages | Same function; oldest complete history entries can leave the prompt while remaining saved |
| Recent conversation in background work | 6 messages / 6,000 characters | `idle_runtime`; automatic preview, not whole conversation storage |
| Automatic memory recall | 5 matches / 3,000 characters | `idle_recall`; explicit retrieval can request other saved information |
| Automatic architecture guidance | 2 entries / 1,700 characters | `idle_runtime`; brief tool/harness reference |
| Automatic knowledge claims | 2 entries / 1,000 characters | `idle_runtime`; when that knowledge feature is enabled |
| Automatic skill suggestions | 4 cards, 160-character descriptions | `idle_evidence`; references to skills, not their complete instructions |
| Pending/answered question context | 3 records, generally 400-character field previews | `idle_agenda`; the first answered objective can include 2,000 characters |
| Saved-read progress receipt | 2,200 characters | `read_progress`; cursor/coverage summary |
| Research findings/source-field preview | 2,000 characters each | `research_progress`; saved records remain intact |
| Research inspection checkpoint | 4,000 characters | `research_progress`; compact inspection history |
| Strata requirement quotes | 300 characters per quote; up to 8 in quote-only extraction | `strata_tools.stream_requirements`; short references to the request, not a new limit on its full text |
| Pinned draft-correction plan prose | 96-character intent / 160-character summary | `strata_tools.stream_grounded_plan`; only the narrow correction contract, not ordinary plan prose |
| Research collection pages | 1–100 records | Tool request schema; continue with `offset` |
| Research context focus/known references | Up to 100 entries each | Reference-list shape, not a cap on stored knowledge |
| Research record identifiers | Up to 64 characters | Exact reference contract; shortening IDs is not text summarization |
| Research write batches/reference arrays | Up to 2,000 entries | `research_workspace`; per-request/data-shape guard, not the top-N target |
| Saved research workspace | 128 MiB per JSON file, including revision history | Also counts toward the app storage budget. A rejected save leaves the last revision intact. |
| Workspace text source | 16 MiB total source bundle | `mini_task_executor`; separate from model context |
| Workspace data artifact | 4 GiB per file | Artifact transport/storage guard |
| Source line read | 200 lines per page | `workspace_registry`; page again for more |
| List/search pages | Up to 100 entries for the applicable operation | Tool schema; counts entries, not characters |
| Worker stdout/stderr capture | 16,384 bytes per captured output stream | `mini_task_executor`; save large output as an artifact and read it in pages |
| Structured worker receipt | 512 KiB | Worker transport guard |
| Public web response | 4 MiB decoded / 8 MiB on the wire | `public_web`; independent of readable-text page size |
| In-memory public web snapshots | 16 responses / 32 MiB total | Exact-response reuse cache; eviction/restart requires a new or saved-source read |
| Complete plan / stored context guards | 128 MiB plan text / 1,000,000 context characters | `reflection`; serialization safeguards, not extra model capacity |

Input preflight estimates text space from the selected context and generation reserve; native template and image tokenization remain authoritative. The reserved space is not a generation cutoff.

The current research schema does **not** impose `maxLength` on substantive evidence content, assessment rationale, assumptions or uncertainties. The aggregate storage/request bounds still apply. A workflow-specific prompt or schema override can add a stricter rule; inspect that workflow and its prompt/schema pane if a reported field limit does not match this guide.

Public-market adapters also make bounded normalized previews. The current public-market adapter uses the shared Source field text control (16,000 by default) for title/question text, descriptions, disclaimers, terms URLs and outcome descriptions. Raw response pages use the Web data page control (16,000 by default), including Custom/Off and smaller explicit requests. Outcome-side summaries remain limited to eight entries; short identifiers, dates and category fields keep their structural bounds. It reports truncation/omissions and preserves the raw source for exact inspection. Raising a limit does not reconstruct previously truncated saved text; reread the preserved source when needed. These adapter previews are not research judgments or substitutes for full resolution rules.

Some output contracts intentionally accept only a small public response: for example, the saved-read continuation returns a fixed action label and its parser allows 64 characters. That limit applies to the **public label**, not the model's thinking. Syntax/schema corrections similarly restrict allowed edits; they cannot invent actions, references or missing evidence.

## Display limits are separate

The chat view retains 60 visible messages with up to 8,000 displayed characters each. The animated reasoning view buffers 32,768 characters. These display guards do not truncate the model's actual generation, wipe memory or change its reasoning budget. Clearing the chat/readout is not a project-memory wipe.

## Keep the current project

Changing request budgets, adding resource declarations or improving import/export does not require a fresh research project. The saved evidence, source records, task IDs and project state remain useful. Restart the application when needed to load new code, then continue the same project. Start fresh only when deliberately testing a clean run or when a specific data-integrity problem has been established.

## Code map

- `pandora/limits_policy.py`, `limits_ui.py`: registered character controls and Default/Custom/Off behavior.
- `pandora/qwen_reasoned_tools.py`, `strata_tools.py`, `qwen4_tools.py`: request thinking budgets and model adapters.
- `pandora/conversation.py`: input budget, message selection and generation request.
- `pandora/harness_profiles.py`, `gui.py`: Kanban attributes and GUI controls.
- `pandora/research_read_limits.py`, `research_context.py`, `research_workspace.py`, `research_progress.py`: saved research, pages and working views.
- `pandora/idle_read_continuation.py`, `schema_correction.py`: short continuation contracts and isolated correction.
- `pandora/mini_task_executor.py`, `workspace_registry.py`, `public_web.py`: worker and transport guards.

Related: [Harness](Harness.md) · [Using Pandora Station](Using-Pandora.md).
