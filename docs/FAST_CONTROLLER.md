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

A valid assignment can continue while **Rehearse each decision** is enabled. That setting applies when the main reasoner chooses new live actions. A routine branch report can wait for the assignment's bounded review point; a failed test or other required review still returns control. Enabling FCM alone does not create an assignment.

With shared built-in vision, the main model receives the **original current images**. A known main-model turn skips the separate description pass; a controller turn gets one textual observation. A handoff after that observation includes both the original images and the observer report. Explicitly separate observers remain selected, and text-only reasoners use their validated descriptions.

A rejected controller proposal returns to the main model against the same frozen evidence. The full effective schema, reference checks, action permissions and execution checkpoints remain authoritative. Multiple ordered actions are supported. Neither model executes commands directly. A completed, schema-invalid observer response gets one correction with the same images and exact contract; incomplete or cancelled responses do not enter that correction path.

The main model is not inferred on every observation while the controller is acting. This avoids paying for two decision generations each turn. New session/task scopes invalidate controller state. Cancellation and queued user steering prevent stale proposals from reaching execution.

For ordinary conversation tools, the main reasoner selects the exact operation. The controller may fill that operation's arguments for **one call**, under its full schema and operation binding. Failure returns to the main argument pass without choosing a different operation. Durable learning, task/workflow changes, project reviews, completion checks, image-bound requests and custom schema overrides remain with the main reasoner. No task-specific action rules or ARC solutions are supplied.

## Speed and visibility

- The model stays resident in its own local worker; switching controller settings does not replace Qwen's or Dory's worker.
- Parallel tasks have separate guidance, request cancellation and results while sharing weights. The pool admits only explicit assignments up to its capacity, with no unbounded queue or automatic recursive spawning. Native llama.cpp can batch concurrent requests; model loading and worker replacement remain serialized.
- Foreground controller calls get priority at free inference slots. A waiting background call gets a turn after two foreground admissions; active inference is never interrupted. Admission uses notifications, not a polling thread.
- Background tasks show compact status, results and rehearsal previews. Existing completion receipts record fixed/adaptive assignment type, actual controller-call count and execution timing. Their token streams do not create a second transcript, and timing counters stay out of model context.
- Visual sessions load the controller first, without generating text, so subsequent loaders fit against its actual GPU occupancy. A shared native vision reader retains its required startup allowance. An external observer disables the main worker's unused native reader for that session. Load failures remain explicit; context and device choices are not silently changed.
- The stable output contract is kept in the system prefix. Host scope identifiers and freshness checks stay outside model text.
- Visual controller proposals use a small action/notes/reason contract. Archive edits and broader planning stay with the main reasoner.
- Context overflow causes a handoff instead of cutting the current observation or necessary premises.
- The stream header and generation boundaries identify **Vision**, **Controller**, or **Reasoner**, with the model name. **Gen/Think** identify output channels, not models. Loading and observer progress use the same existing events. Trial receipts retain route and handoff information; no second reasoning-log stream is created.

## Local files and exchange contract

### Reusing the pool

The shared pool is independent of ARC and of the selected main/controller models. `FastControllerPool.submit(ControllerRequest(...))` runs a scoped, schema-validated text task and returns a cancellable handle with a future. Data-only tasks use the caller's exact result schema: include nullable values or an explicit uncertainty status where evidence can be missing. Action proposals retain the existing handoff contract. Host adapters can use `submit_batch` for all-or-none admission of independent jobs; the pool does not grant tools or permissions. Callers retain responsibility for checking evidence references, freshness and any proposed action before using a result. Results are owned by callers, not accumulated in a second memory database.

### Evidence tasks and explicit tests

The registered `controller_task` operation reuses this pool for ordinary work. The main reasoner supplies the task and exact source references. Sources are supported, permission-checked read operations or terminal Activity records containing actual host tool receipts; task arguments cannot supply their own evidence bodies. The host freezes the selected text and provenance before inference. Raw images require an existing observer report.

| Role | Bounded result |
| --- | --- |
| `source_facts` | Exact stated facts from sources |
| `run_diagnostics` | Recorded commands, failed tests and error text; no inferred root cause or generated fix |
| `compare_records` | Cited comparisons, with conflicts retained |
| `artifact_check` | Recorded artifact metadata and validation outcomes |
| `test_outcome` | Recorded test outcomes, without declaring the whole project correct |
| `inspect` | Other explicit observations and requested checks |

Each task names its `source_ids`, objective and requested `fields` or `checks`. The model returns one result containing an item for every requested label. Known fields must be verbatim extracts; checks use `pass` or `fail` with evidence. Unknowns remain null, and conflicting records retain both sources. The host validates the complete schema and every source reference, resolves each unique exact quote, then adds its revision and character span. Missing, invented or ambiguous quotations reject the result. `verification: references_only` means the references were checked; it does not prove a tag's meaning or overall correctness.

The wrapper's modes are:

- **`run`**: read the declared sources, submit the specified tasks and return their results.
- **`prepare`**: start those same explicit read-only support tasks and return a session job ID. The main reasoner can continue independently authorized work.
- **`collect` / `cancel`**: retrieve or cancel that job by its observed ID. There is no automatic polling or speculative tool discovery.
- **`test`**: execute a main-authored scenario of 1–4 supported operations through the normal dispatcher, comparing specified receipt JSON pointers with exact expected values. The controller summarizes the observed checks; it does not invent or authorize actions. A failed step or check stops the scenario. Passing checks establish only those specified observations.

For example, this is the JSON body of `controller_task.payload` for a source containing `Release: 2.1`:

```json
{
  "mode": "run",
  "sources": [{"id": "source", "read": {"operation": "read", "path": "input.txt"}}],
  "tasks": [{"id": "release", "role": "source_facts", "objective": "Extract the stated release.",
             "source_ids": ["source"], "fields": ["release"]}]
}
```

The host reads `input.txt` using the existing permissions. A supported answer can extract `2.1` from `Release: 2.1`; absent evidence remains unknown. Read-only controller support cannot write code, edit artifacts or operate the live app. Effects in `test` mode are the main-authored operations and remain subject to existing permissions and checkpoints.

### Preparation, reuse and workflow editing

`prepare` provides explicit anticipation: only named tasks and sources are prepared, with no new work on ordinary turns. Collect within the originating task/turn; a new chat turn, cancellation, project replacement, changed controller settings or restart invalidates pending work. Sources are captured tool-receipt snapshots, not a promise that the underlying file or website is still current. Refresh the source before a decision that requires current data. A bounded in-memory cache keys validated results by the complete request, source snapshots/provenance, model and settings. An identical job in the same scope can return its saved result without another generation. A new direct read has new receipt provenance and is treated as fresh work. There is no disk cache, extra reasoning transcript, repair loop or automatic memory promotion.

In the existing **Harness workflow editor → Blocks**, **Source facts**, **Run diagnostics**, **Compare records** and **Artifact check** are presets for ordinary `controller_task` nodes. The inspector provides the mode selector, Sources/Tasks controls and existing input/receipt bindings. A collect node can bind the ID from a prepare receipt. The **Phase starters** catalog includes **Source facts** and **Run diagnostics** as drafts with fresh source/task inputs and a review checkpoint; saving a draft never starts it.

Repeated successful sequences containing a controller `run` step may produce a reusable draft only when they end in a separate existing deterministic check. The draft retains operation structure and bindings, while project-specific sources and task contents become fresh inputs. Controller pass labels alone do not establish a reusable procedure. Review, save and activate through the existing workflow lifecycle before running it. These paths add no controller settings and preserve the main reasoner's planning and memory ownership.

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

Adaptive branches receive the test question, expected observation and a frozen copy of selected main notes and beliefs. Successful exploratory runs report **Observation collected**. Explicit measurements report matched or mismatched; neither a completed run nor controller prose proves a hypothesis. The optional `rehearsal_review` records whether a shown finding was used, rejected or needs confirmation. Retained findings remain bounded, labelled with their branch origin and separate from live evidence.

The compact response formatter recognizes the exact built-in delegation and rehearsal schemas. Unknown custom schemas retain their full contract. New beliefs omit `id` and receive a host-assigned ID; revisions must copy an existing ID and omit `alias`. Validation is unchanged.
