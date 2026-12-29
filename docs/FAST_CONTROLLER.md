# Fast controller · experimental

FCM is a role in Pandora's harness. LFM2.5-350M is the first locally cached model available for that role; compatible cached models can be substituted independently of the main reasoner.

## Try it

**Fast controller is disabled by default.** Controller thinking defaults to **Off**; existing saved choices are retained. In **Models**, find **LFM2.5-350M · Q8_0 · text** and choose **Download**, or register an existing copy with **Use local folder…**. Model weights are separate; inference never downloads missing files. **Research rehearsal** and **Rehearse each decision** also start off and require explicit selection in Trials → Advanced. See the [short setup guide](guide/Fast-Controller.md).

**Qwen + LFM:** keep your current Qwen model, engine, context and sampling settings. Open **Agent Config → Advanced → Fast controller**, enable it, and select **LFM2.5-350M · Q8_0**. Start with **8192 context**, **768 output tokens**, and **4 CPU threads**. CPU is the default; choose a GPU only with room for the controller and any observer sharing it. Device placement is independent of the main model. The loader checks available memory.

In **Trials**, keep Qwen as the reasoning model, use app settings for its engine, and enable **Separate vision observer**. Select the **same Qwen model** there to use its built-in vision with the existing worker. The GUI shows **Uses main model settings**: image placement follows Qwen's engine configuration, and the independent observer controls do not apply. This produces a textual observation for LFM; it does not pass Qwen's internal image embeddings to LFM. A different cached vision model remains an option. Start a fresh attempt when comparing configurations.

**Dory + FCM:** the same delegation contract works with Dory as the main reasoner. Keep a separate vision observer selected for visual tasks; Dory is text-only. Main loops/context/sampling and controller settings remain independent.

**LFM alone:** turn Fast controller off and select LFM in the Trials reasoning-model list. It uses cached llama.cpp and still needs a separate vision observer. Selecting LFM in Agent Config uses its own published 32,768-token context default; Qwen and Dory retain their saved tuning.

**Another controller:** choose another compatible model from the Fast controller list. Download or register its GGUF first through the existing model tools. Inference never downloads a missing controller. Larger models can require more memory and time; the same exchange protocol does not guarantee equal reasoning ability.

**Task pool:** **Agent Config → Advanced → Fast controller → Max concurrent tasks** defaults to **2**, adjustable from **1–8**. One resident model serves independent task sessions. Context and output limits apply to each session; the loader allocates space for the configured slots without dividing the context between them. More workers use more memory and may improve throughput, but do not guarantee lower task latency. Specialized backends that do not support parallel serving require one worker; the main reasoner's engine is unchanged.

**Controller effort:** the same panel has independent **Effort mode** and **Reasoning level** controls. **User setting only** uses that level for every controller pass. **Auto** starts Off and allows explicit, scoped requests up to the selected **Effort ceiling**; an Off ceiling never enables thinking. Both default to User setting only / Off. Unsupported levels are disabled. If a saved level is unsupported after changing controller models, it stays visible until you choose a supported value; an enabled controller reports the incompatibility instead of silently changing it. Main reasoner settings are unaffected.

LFM2.5-350M currently exposes **Off only** in this adapter. Qwen4 supports graded effort; compatible Qwen/Dory controllers expose their supported thinking controls. A model without a verified thinking switch is not given a synthetic reasoning level.

## What happens

```mermaid
flowchart LR
    O[Current observation] --> M[Main reasoner]
    M -->|Bounded assignment| F[Fast controller]
    O -->|Text evidence during assignment| F
    M --> V[Existing validation]
    F -->|Action sequence| V
    F -->|Done, uncertain, failed or review due| M
    V --> X[Single executor]
    X --> O
    M --> N[Validated main notes and retained claims]
    N --> M
    N --> F
```

The main reasoner keeps control unless it explicitly delegates a bounded assignment: goal, allowed operations, expected outcome, return conditions and **1–4 controller decision batches**. The controller uses current textual evidence, main notes, detailed beliefs, compact retained conclusions and execution feedback. It returns an action sequence or a short `handoff`. Legal actions alone do not justify continuing indefinitely.

The host ends an assignment when its batch allowance expires, available operations change, execution fails, or existing evidence-review/repetition signals require the main reasoner. Completion and semantic uncertainty can also trigger a controller handoff. Controller notes are temporary execution notes; they cannot replace the main plan or durable memory. Only a validated main decision can renew the assignment.

With shared built-in vision, the main model receives the **original current images**. A known main-model turn skips the separate description pass; a controller turn gets one textual observation. A handoff after that observation includes both the original images and the observer report. Explicitly separate observers remain selected, and text-only reasoners use their validated descriptions.

A rejected controller proposal returns to the main model against the same frozen evidence. The full effective schema, reference checks, action permissions and execution checkpoints remain authoritative. Multiple ordered actions are supported. Neither model executes commands directly. A completed, schema-invalid observer response gets one correction with the same images and exact contract; incomplete or cancelled responses do not enter that correction path.

The main model is not inferred on every observation while the controller is acting. This avoids paying for two decision generations each turn. New session/task scopes invalidate controller state. Cancellation and queued user steering prevent stale proposals from reaching execution.

For ordinary conversation tools, the main reasoner selects the exact operation. The controller may fill that operation's arguments for **one call**, under its full schema and operation binding. Failure returns to the main argument pass without choosing a different operation. Durable learning, task/workflow changes, project reviews, completion checks, image-bound requests and custom schema overrides remain with the main reasoner. No task-specific action rules or ARC solutions are supplied.

## Speed and visibility

- The model stays resident in its own local worker; switching controller settings does not replace Qwen's or Dory's worker.
- Parallel tasks have separate guidance, request cancellation and results while sharing weights. The pool admits only explicit assignments up to its capacity, with no unbounded queue or automatic recursive spawning. Native llama.cpp can batch concurrent requests; model loading and worker replacement remain serialized.
- Background tasks show compact status, results and rehearsal previews. Their token streams do not overwrite the foreground reasoning stream or create a second transcript.
- Visual sessions load the controller first, without generating text, so subsequent loaders fit against its actual GPU occupancy. A shared native vision reader retains its required startup allowance. An external observer disables the main worker's unused native reader for that session. Load failures remain explicit; context and device choices are not silently changed.
- The stable output contract is kept in the system prefix. Host scope identifiers and freshness checks stay outside model text.
- Visual controller proposals use a small action/notes/reason contract. Archive edits and broader planning stay with the main reasoner.
- Context overflow causes a handoff instead of cutting the current observation or necessary premises.
- The stream header and generation boundaries identify **Vision**, **Controller**, or **Reasoner**, with the model name. **Gen/Think** identify output channels, not models. Loading and observer progress use the same existing events. Trial receipts retain route and handoff information; no second reasoning-log stream is created.

## Local files and exchange contract

### Reusing the pool

The shared pool is independent of ARC and of the selected main/controller models. `FastControllerPool.submit(ControllerRequest(...))` runs a scoped, schema-validated text task and returns a cancellable handle with a future. Data-only tasks use the caller's exact result schema: include nullable values or an explicit uncertainty status where evidence can be missing. Action proposals retain the existing handoff contract. Host adapters can use `submit_batch` for all-or-none admission of independent jobs; the pool does not grant tools or permissions. Callers retain responsibility for checking evidence references, freshness and any proposed action before using a result. Results are owned by callers, not accumulated in a second memory database.

ARC rehearsal is the first multi-task execution adapter. Existing conversation tool-argument delegation stays single-call. Useful next adapters include:

| Workflow | Small independent assignments | Required isolation |
| --- | --- | --- |
| Coding | Triage separate logs, propose tests, review a saved diff | Read-only snapshots; patches reviewed before applying |
| Research | Extract source facts, compare records, flag missing fields | Source references and timestamps retained |
| Interactive software | Try separate input sequences and report outcomes | Separate application sessions or resettable environments |
| Asset work | Check dimensions, naming and export manifests | File metadata or validated visual descriptions |

These additional workflow adapters are not automatically enabled. They can reuse the pool without adding ARC instructions or granting workers access to the live application. The text-only controller still requires a vision observer for image-dependent tasks.

- Model: `user_data/models/lfm25-350m-q8-0/LFM2.5-350M-Q8_0.gguf` (379,217,632 bytes).
- Source: official `LiquidAI/LFM2.5-350M-GGUF`, pinned revision and SHA-256 in `pandora/cache.py`.
- Runtime: existing cached llama.cpp, loopback-only authenticated worker, offline flags enabled. No hosted inference or automatic model pulls.
- Generic host protocol: `ControllerRequest` / `ControllerDecision` in `pandora/fast_controller.py`. Models exchange current observations and public notes through the host, without naming the other model or sharing private internal states.
- Visual delegation: optional `controller` object with `goal`, `allowed_operations`, `expected_outcome`, `return_when` and `max_steps`. The host validates operation IDs and narrows the existing action contract; it never grants new permissions. Ambiguous action schemas remain with the main reasoner.
- Settings: `agent_fcm_enabled`, `agent_fcm_model`, `agent_fcm_device`, `agent_fcm_context`, `agent_fcm_max_tokens`, `agent_fcm_max_workers`, `agent_fcm_threads`, `agent_fcm_effort_mode`, `agent_fcm_reasoning_effort`.
- Full-agent exports retain preferences. Portable Harness exports carry controller configuration but omit machine-specific GPU assignments; model weights remain a local dependency, not an implicit online download.

Upstream references: [Liquid's model card and license](https://huggingface.co/LiquidAI/LFM2.5-350M-GGUF/tree/657e078c94084481950a2d555a941481f715536b) · [LFM2 architecture report](https://arxiv.org/abs/2511.23404v1). The standalone default follows the model card's 32,768-token context; the FCM window is independent.

## Isolated research rehearsal

In **Trials → Advanced**, enable **Research rehearsal** for a local-practice run. The main reasoner can assign bounded tests to a replayed copy while live work continues. FCM follow-ups share existing local workers and retain separate assignment state. See [Rehearsal](REHEARSAL.md) for scope, scheduling and adapter requirements.

The compact response formatter recognizes the exact built-in delegation and rehearsal schemas. Unknown custom schemas retain their full contract. New beliefs omit `id` and receive a host-assigned ID; revisions must copy an existing ID and omit `alias`. Validation is unchanged.
