# Research rehearsal

Rehearsal lets a main reasoner test a bounded question on a separate environment while continuing live work. The interface is model-independent: Dory, Qwen and other supported reasoners use the same action and evidence contracts. Dory needs a separate vision observer.

## Use it

1. In **Trials**, choose **Local practice** and your usual models/settings.
2. In **Advanced**, explicitly enable **Research rehearsal**. Optionally enable **Rehearse each decision**. Both start off; changes apply to the next batch.
3. For adaptive follow-ups, select a cached **Fast controller** in Agent Config. Without one, the main model can still request a fixed rehearsal sequence.
4. Start the trial. **Watch → Research rehearsal** shows status and results. With the fast controller enabled, **Show rehearsal window** opens one window with a tab for each branch. Close a tab to dismiss that branch, minimize the window, or turn the checkbox off to disable automatic windows. The window closes shortly after all displayed branches finish.

With **Rehearse each decision** off, the main reasoner chooses whether an isolated test is useful. Turning **Research rehearsal** off disables branches. Watch identifies disabled or unsupported protocols. Existing known-transition previews remain available without opening another environment.

**Rehearse each decision** requires a useful, model-selected test with each eligible main-model action decision when capacity is available. The host requires a valid assignment and successful scheduling before live actions, but does not wait for the asynchronous test to finish or succeed. It never requires filling every worker slot. Memory-only, controller, vision and formatting passes do not require a test. The setting does not promise fast completion or a rehearsal for every inference.

An active, valid controller assignment can continue through its bounded allowance. Required rehearsal does not force a new main-model decision just to schedule another branch. Failed measurements and existing execution, evidence or permission checks still return control when needed.

These defaults apply only to new GUI trial setups. Saved runs retain their recorded configuration. Direct `TrialConfig` callers still default both rehearsal flags to `false`, so existing integrations and adapters without isolation support remain unchanged. Nothing starts automatically.

## Execution

The main model supplies `rehearsal` alongside a normal live action decision: one assignment object, or an array of independent assignments up to the available capacity. **Agent Config → Advanced → Fast controller → Max concurrent tasks** defaults to two. Fixed-only rehearsal without an FCM retains one slot. The host validates the whole batch before admitting any branch.

- `question`, `expected`, `actions`: an explicit question, expected outcome and legal action sequence.
- `max_actions`: total branch allowance, 1–64; it is a ceiling, not a target.
- Optional `measure`: the existing public-pixel expression/expected-value contract.
- Optional `controller`: the existing bounded assignment for adaptive follow-ups, with allowed operations and return conditions.
- Optional `controller_effort`: `off`, `on`, `low`, `high` or `xhigh`, only with `controller` and only when the host lists that value in `controller_effort_policy.allowed_requests`. Supported values depend on the selected controller model. User effort mode permits no model override; Auto permits an assignment request up to the configured ceiling, with Off as its baseline. An Off ceiling cannot enable thinking. Omit this field to keep the existing policy; it never changes global settings.

The question should identify an uncertainty affecting the next decision, and the expectation should identify an observable distinction. Exploratory tests can collect observations without a measurement. Adaptive follow-ups receive the original question and expectation, selected notes and beliefs frozen at the branch origin, and the previous controller note marked unverified.

Measurement expressions use `count(mask)`, `box(mask)`, `any(mask)` or `all(mask)`, with a pixel condition inside the parentheses. A rejected expression can receive one isolated, text-only correction attempt. It may change only that expression, preserves the intended test, and must pass the full schema and measurement checks. Ambiguous intent requires abstention. The same recovery applies to predictions and saved-frame inspections; actions, references and expected values remain unchanged.

For each assignment the host opens an isolated environment using the same public configuration and replays only accepted live actions. Every replayed frame, frame order and action schema must match; declared version/seed identity must also match. Divergence discards that branch. This verifies public replay, not invisible state equivalence in a nondeterministic system.

The branch has separate request IDs, controller state and observer caches. It cannot execute live actions, revise the live belief ledger or give itself another assignment. Invalid actions, changed controls, checkpoint boundaries and cancellation stop further branch execution.

## Results and resource use

Reports contain the origin checkpoint, accepted action runs, public measurements and an explicitly unverified model assessment when available. An exploratory run reports **Observation collected** (`observed`); its hypothesis remains unverified. Explicit pixel tests produce `matched`, `mismatched` or `inconclusive`. Execution completion is separate, so a checkpoint after the final requested action can still evaluate that action's endpoint. Once live work or retained premises change, the report is labeled historical and must be reconsidered before live use. Branch references are not valid live evidence IDs.

The main reasoner may return `rehearsal_review`, an array of `{request_id, disposition, finding}`. The ID must identify a shown report or retained finding. Disposition is `used`, `rejected` or `needs_confirmation`; the finding states the relevant conclusion and its conditions. A bounded set of unreviewed reports and reviewed findings remains available across decisions. Reviews never promote branch claims to verified live beliefs.

Existing local model workers are reused. The FCM pool shares one set of weights with separate task state and native serving slots. Replay, environment actions and independent FCM inference can overlap live work. Calls needing the same observer/main-model worker still take turns; active inference is not interrupted. No extra reasoner weights are loaded. Rehearsal still costs environment work and, for adaptive tests, observer/controller inference.

The normal image limit remains intact. A lossless branch contact sheet is supplied when an image slot is available; current live/reference images keep their slots. The live window reuses existing branch PNGs with one latest frame per branch; it adds no captures or model calls. Preview frames are not saved as a video or event stream, and saved-run history never opens the window automatically. Two keyframes per branch and compact completion events remain saved. Replay/branch action costs are counted separately from live actions.

Existing completion events record assignment type, adaptive steps, actual controller-call count, measurement reason and execution durations. Source timestamps distinguish execution from delayed GUI delivery. Fixed branches report zero controller calls; an adapter without that counter leaves it unknown. These fields add no polling or reasoning transcript and are excluded from model context.

## Scope

Current Competition and Offline rehearsal protocols disable branching. Local research runs are labeled separately; these results are not official submissions. Capability declarations isolate this policy so a future protocol can explicitly permit branching.

The reusable service accepts any adapter declaring `isolated_copy`, `reset` and `replay`, with `create_rehearsal_environment()`. ARC is the first wired adapter. Browser contexts, code worktrees and other environments need their own isolation/replay adapters; they are not automatically cloned. No game code, hidden state or solution hints are exposed.
