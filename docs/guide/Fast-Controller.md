# Fast controller · experimental

The **Fast Controller Model (FCM)** handles bounded assignments from the main reasoner. It is **off by default**. The main reasoner retains planning and memory control; proposals still pass the normal schema, reference and permission checks.

## Enable a local controller

1. Open **Models**, find **LFM2.5-350M · Q8_0 · text**, and choose **Download**. The model is about **379 MB**; review and approve the download. **Use local folder…** can register an existing compatible copy. Model weights are not bundled with Pandora.
2. Open **Agent Config → Advanced → Fast controller**. Enable the experimental controller and select **LFM2.5-350M**.
3. Choose **Controller device**. CPU is the default; a GPU needs room for the controller and any observer using it. Start with the default **8192 context**, **768 output tokens** and **Max concurrent tasks: 2**.
4. Save settings and start a new task or trial batch. Inference uses the cached local files only; a missing model produces an error rather than a background download.

The pool supports **1–8** concurrent assignments with one resident model and separate task state. More slots use more memory and do not guarantee lower latency. The main reasoner assigns work as needed; it need not fill every slot. Unsupported parallel backends require one worker.

Controller **Effort mode** and **Reasoning level** are independent of the main model. They default to **User setting only / Off**. The current LFM adapter supports Off only. Compatible controller models can be substituted without changing the main reasoner.

## Use it with visual trials

Keep Qwen or Dory as the main reasoner. LFM is text-only: it receives validated textual observations, not image embeddings. Qwen can supply observations through its built-in vision; Dory needs a separate vision observer.

For isolated tests, explicitly enable **Trials → Advanced → Research rehearsal** in **Local practice**. **Rehearse each decision** requests a test for eligible main-model action decisions when capacity is available. **Show rehearsal window** displays branch tabs without extra captures or model calls. Research rehearsal and Rehearse each decision also start off.

Research branching is disabled in Pandora's Competition and Offline rehearsal protocols. Local research runs are not official submissions; check the rules for any external evaluation before enabling extra models or environments. [Trial setup](ARC-Benchmarks.md).

## Use it in a workflow

In **Harness → workflow editor → Blocks**, add **Source facts**, **Run diagnostics**, **Compare records** or **Artifact check**. These are presets for the ordinary **Controller task** operation. The inspector has a mode selector, Sources/Tasks controls and the existing bindings. Sources name permission-checked read operations or saved Activity receipts; the host supplies the actual evidence. Supply fresh inputs before running a saved example.

The six supported task roles extract source facts, label recorded run diagnostics, compare records, inspect artifact evidence, report test outcomes or inspect other explicit observations. Fields are exact extracts; checks are evidence-backed `pass`/`fail` tags. Missing information stays unknown and conflicts remain visible. The controller does not generate fixes or infer root causes.

| Mode | What it does |
| --- | --- |
| **Run** | Read the specified evidence and return the requested results |
| **Prepare** | Start explicitly assigned support tasks while independent work continues |
| **Collect / Cancel** | Retrieve or stop a prepared job using its returned ID |
| **Test** | Execute the main reasoner's exact supported steps and compare specified receipt values with expected results |

Bind a Collect node's **Prepared job ID** to the earlier Prepare receipt. Preparation is explicit anticipation: it does not start speculative reads, choose actions or poll on every turn. Test mode uses the existing dispatcher and permissions; any app interaction comes from the main-authored steps, not the controller's text.

Collect within the originating task/turn. New chat turns, cancellation, project replacement, settings changes and restarts invalidate pending jobs. Sources remain captured snapshots; refresh them when a decision needs current data. Browser and native tests use an existing dedicated session; this mode does not clone an application.

Results contain compact status, citations and outcomes. The host checks source IDs and exact quotations, attaches revisions and spans, and rejects stale or invalid results. A `references_only` result does not mean the interpretation is proven or the whole project is correct. Use an independent check before claiming completion. Repeated requests for the same saved evidence can reuse a bounded session cache; changed scope, provenance, model or settings prevent reuse. No extra reasoning transcript is retained.

The **Phase starters** catalog also offers **Source facts** and **Run diagnostics** drafts with fresh-input bindings and a review checkpoint. Repeated sequences containing controller extraction can suggest a reusable draft only after a separate deterministic check; project-specific evidence becomes an input. Review, save and activate drafts through the existing workflow controls. Saving or importing them never starts work, and a controller's pass label alone cannot promote a procedure.

Main-selected tool arguments, bounded visual assignments and isolated ARC research branches remain available. Enabling FCM does not launch workflow tasks automatically. Watch the stream's **Controller**, **Reasoner** and **Vision** labels to distinguish the roles.

[Exchange contract and developer API](../FAST_CONTROLLER.md) · [Rehearsal details](../REHEARSAL.md) · [Model setup](Installation.md)
