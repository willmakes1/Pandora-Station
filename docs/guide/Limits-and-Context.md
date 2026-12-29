# Limits and context

Open **Agent Config → Basic → Limits & Context…**. The same panel is available from **Kanban → More → Limits & context**. Save agent settings after editing.

## Start with Common

![Common limits controls with detailed overrides and a model-budget shortcut](../../assets/docs/limits-common.png)

Four controls cover the usual text adjustments. They edit the existing settings together; there is no second layer of limits.

| Control | Default characters | Applies to |
|---|---:|---|
| Read text | 16,000 | Web/browser text, structured web pages, normalized source fields, self-knowledge, library search and the knowledge bridge |
| Guides & records | 12,000 | Workflow help, library documents and saved research record pages |
| Workspace files | 32,000 | Default workspace file page |
| Context previews | 16,000 | Research context and conversation tool-result previews |

Hover over a control for its individual settings. **Mixed** means those settings differ; opening the panel or saving unrelated settings does not replace them. Use **Detailed overrides** to inspect or change just one.

- **Default** uses the application's defaults and supported per-request ranges.
- **Custom** sets a shared ceiling for the selected control or group.
- **Off** removes that optional character ceiling. It does not remove model context, permissions or resource checks.

These numbers are ceilings, not requested answer lengths. Larger pages may reduce repeated reads, but they can also add input tokens and processing time. A tool may still request a smaller page explicitly. Paging keeps larger sources available.

Pages also need room for JSON formatting, source IDs and diagnostics. Self-knowledge pages fit within both the reader and tool-result ceilings; Off on one does not disable the other. A background preview can be smaller than the saved page.

## Working memory

Open **Limits & Context → Working memory** to choose how much saved evidence the agent sees automatically.

- **Detailed beliefs** defaults to **16**. These records include supporting detail.
- **Compact conclusions** defaults to **12** additional summaries. Set it to **Off** to skip them.

The agent uses fewer items when space is tight or only a few findings are relevant. These settings also guide recall in chat, research, coding and visual tasks. A fresh trial still uses only its own evidence. **Reset counts** restores the defaults and leaves your saved work intact.

## Vision

For Qwen4 on Strata, open **Limits & Context → Vision**. Both image token settings default to 1,024 per image. Higher values can preserve small details but require more memory and processing time. Save your changes. The next request will reload the worker if either setting changed.

For a separate observer, use **Agent Config → Vision observer → Advanced**. Image detail, output budget and CPU threads have separate controls from the reasoning model. Image detail is available only where the selected observer supports it. ARC setup has matching observer controls; an existing trial retains its saved settings.

Pandora checks text lengths locally. If a field fails a length check, the diagnostic includes the field, its limit and its measured length.

## Tokens and thinking

Code Run/Play, sandbox scripts, slicing and document conversion have no automatic run-duration cutoff. They finish normally or stop through the existing Stop/cancel controls. Legacy `max_seconds` and `timeout_seconds` fields are accepted but ignored. Connection/readiness checks and cleanup waits are separate from execution duration.

Characters measure returned text. Tokens measure the model's input and generation capacity. Increasing one does not increase the other.

| Setting | Where | Meaning |
|---|---|---|
| Context window | Basic → Reasoning model | Space shared by input, thinking and output |
| Reasoning level | Basic → Reasoning model | Main effort setting |
| Effort mode | Basic → Reasoning model | User setting only or Auto switching |
| Routine level | Basic → Reasoning model | Available in Auto when reasoning is on. Defaults to LOW |
| Maximum generated tokens | Advanced → Generation tuning | Total generation ceiling; `0` uses available context |
| Thinking tokens · per decision | Advanced → Generation tuning | Main requested thinking ceiling |
| Action selection · tokens | Advanced → Generation tuning | Next-action/tool selection ceiling; default 65,536 |
| Routine steps · tokens | Advanced → Generation tuning | Supported lookup/continuation ceiling; default 16,384 |

The panel's **Model budgets…** shortcut opens the model controls. [Kanban’s Core map](Harness-Quickstart.md#inspect-model-settings) exposes the same settings under **Reasoning** and **Runtime and cache**. [Prompt batch and prefill](Qwen4-Tuning.md#tune-one-setting-at-a-time) control how much input the runtime processes at once. They leave the context window unchanged.

**Dory:** fixed **Dory loops** and **Enable thinking / Routine thinking** are independent. Disabling routine thinking does not lower a fixed loop depth. **Auto** loops remain available in Advanced and map effort to depth. See the [Dory controls](Dory2-Engine.md#controls) before applying the effort examples below.

For a consistent comparison, choose **User setting only**, select a **Reasoning level** and click **Save settings** before starting a trial. Each run keeps its starting level. **Auto switching** lets eligible steps use the **Routine level** instead. Setting the main level to **OFF** turns reasoning off in both modes.

**Auto switching** can use the routine level after confirmed lookups, partial reads, visual memory checks and verified replays. Tool selection keeps its own token budget. New work and decisions flagged for review use the main level.

In **Trials → Watch**, **Effort** shows the recorded request setting; **Next** shows the workflow instruction. **Reconsider** means another pass, not HIGH effort. Raw **Gen** output may still say `next_reasoning:deep`; that text is unchanged. A dash means metadata is unavailable. **User setting only** and **Auto switching** retain their existing behavior.

Token ceilings still apply. Some syntax repairs and separate reviews always run with thinking off. [See the exceptions](Limits-Reference.md#thinking-and-generation) or [compare both modes in ARC](ARC-Benchmarks.md#compare-runs).

## Tool selection

On Strata, chat and background work start with up to 24 relevant tools. The agent can select **more_tools** to see the full enabled list. Opening it runs nothing. If an action name is rejected, **Prompt → Chat → Rejection details…** shows the reason and whether a retry worked. These summaries stay in memory for up to 30 minutes. They exclude prompt and response text.

If Strata wraps one available action name in formatting, Pandora can ask it once to confirm that same name. Incomplete or ambiguous selections run nothing. The usual argument and permission checks still apply.

## Detailed overrides

The Reads tab exposes each member of the Common groups. Context and Tool fields also have independent controls.

| Setting | Default characters | Purpose |
|---|---:|---|
| Automatic tool preview | 12,000 | Saved results and evidence linked to active beliefs |
| Workspace result envelope | 120,000 | Returned workspace tool envelope |
| Conversation feedback | 2,200 | Short acknowledgments and errors in conversation |
| Decision summary | 32,000 | Public next-step explanation |
| Agenda text | 65,536 | Agenda details and progress |
| Goal review explanation | 8,000 | Public explanation accompanying a review |
| Draft content | 262,144 | Text supplied to a saved draft |
| Tool query text | 300 | Search/query prose in applicable tools |

Required fields, reference IDs and schema validation still apply. An editable workflow schema may add a narrower rule; inspect **Kanban → Prompts & Schemas** when a reported field limit differs from this panel.

## What a limit does not mean

- A tool's `limit` may count records, lines or characters. Check its tooltip/schema. A 100-record page does not cap a project at 100 candidates or artifacts.
- Smaller previews do not erase saved evidence. Expanding a limit cannot recover text already omitted from an old saved record; read its preserved source when available.
- ARC evidence contracts and trial settings are separate. General text controls do not change trial rules.
- Display buffering is separate from model context. Clearing the chat/readout does not wipe memory.
- Off does not mean unlimited RAM or model capacity. Transport and storage guards remain.

New requests use saved settings; active work can retain its captured settings until the next safe boundary. Restart to load new code. These changes do not require starting a fresh project.

For all 22 individual controls, per-call ranges, automatic previews, display limits and code locations, see the [Limits reference](Limits-Reference.md).

Related: [Harness](Harness.md) · [Using Pandora Station](Using-Pandora.md).
