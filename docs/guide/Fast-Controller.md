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

## Where it can help

| Available now | Potential extensions |
| --- | --- |
| Main-selected tool arguments and bounded visual action assignments | Read-only coding log triage and test review |
| Independent ARC research branches with separate results | Source fact extraction and record comparison |
| Shared-model pool for validated text tasks | Isolated UI tests and asset metadata checks |

The extension examples require workflow adapters; enabling FCM does not automatically add them. Controller failures return control to the main reasoner. Watch the stream's **Controller**, **Reasoner** and **Vision** labels to distinguish the roles.

[Exchange contract and developer API](../FAST_CONTROLLER.md) · [Rehearsal details](../REHEARSAL.md) · [Model setup](Installation.md)
