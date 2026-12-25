# Limits & context

Open **Agent Config → Advanced → Limits & context**, or use the Limits shortcut in Agent Config or Kanban's More menu. The Core harness map also exposes the shared policy.

- **Default** retains the existing operation's page size or text allowance.
- **Custom** sets the selected character budget.
- **Off** removes that optional character cap. It does not remove model context capacity, required fields, reference/path validation, transport guards, row counts or file/storage limits.

Save Agent Config to persist changes. A request captures its limits before generation. Accepted background calls retain the same snapshot through execution, including GUI callbacks and supported worker requests; later work picks up new settings. Restart an already-running Pandora process once after installing these code changes.

The editor covers workspace and web reads, self inspection, research pages and packets, libraries, tool guides, automatic result previews, tool feedback, agenda text, goal-review explanations, routing summaries, draft text and core query fields. Token budgets stay in the model controls. Display-only buffers and structural constraints are separate; this is not a global switch that disables every safety/resource check.

An explicit per-call read size can request a smaller page. Default mode preserves historical operation-specific ranges; Custom/Off replaces the optional page ceiling. Follow source revision/hash and continuation metadata for larger records. Turning a read cap Off does not force the model to ingest an entire file when the request asks for a small page.

Settings are stored under `character_limits` in the local settings file. Missing keys mean Default, positive integers mean Custom, and zero means Off. Existing `workspace_read_chars` remains the inherited file-page preference. Harness exports include these settings, without including project research or personal credentials.

**Vision** sets the minimum and maximum image tokens for Qwen4 on Strata. Both default to 1,024 per image. Changing either value reloads the worker on its next use. Higher values may improve detail at the cost of memory and processing time.

Pandora validates field lengths locally. A rejected field gets a length diagnostic with its measured count. Routine decisions use plain guidance about brevity.

## Separate vision observer

Use **Agent Config → Vision observer → Advanced**, or **ARC setup → Advanced settings**.
These controls affect the separate observer, not the main reasoning model.

| Control | Meaning |
| --- | --- |
| Image detail | Gemma: Fast (70), Balanced (140), Detailed (280 visual tokens). Starts at 280; lower settings may miss small features. Other backends retain their model defaults. |
| Output budget | Maximum generated observer tokens. **0 / Off** adds no output cap; context and validation still apply. An incomplete response is rejected, never used as evidence. |
| CPU threads | 1–32 threads for the observer's prompt and decode work. More threads are not always faster. |

Current Gemma defaults remain **0.99 temperature**, **64K context**, **280 visual tokens**, **Off output budget** and **8 CPU threads**. Older settings retain their existing thread/output choices until edited. Choices persist per reasoning model; each trial records its observer configuration. Changes apply to future requests/runs and refresh cached observations when needed.

## Runtime behavior

`pandora/limits_policy.py` is the shared registry. Reader schemas and validators use the same request snapshot. Explicit saved research reads/context packets are not replaced again by automatic saved-result pointers; final response visibility metadata and the actual model-context fit remain authoritative. Historical saved content is not deleted when a cap is lowered.

Background operation selection now uses the existing `vm_*` routes in its normal selection pass. Providers build argument schemas for that selected workspace operation. The host still validates the result and checks the operation binding, references, paths and permissions. This adds no inference stage and does not alter the user's task.

## Strata caching

Conversation/prefix caching and the helper cache are different settings. `agent_strata_prompt_cache=false` deliberately disables conversation checkpoints and reports zero reuse. When enabled, the existing runtime defaults use a 1,024-token checkpoint interval and an 8 GiB conversation cache. A checkpoint interval is not a context-window size.

This change does not automatically enable caching or restart a live worker. Compare actual reused tokens and total request time after a controlled restart; available RAM alone does not prove the setting will improve a particular workload.
