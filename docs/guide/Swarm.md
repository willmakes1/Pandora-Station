# Team review · paired text agents

**Team** sends an approved brief to a paired text worker and optionally compares its reply with a local answer. The tab appears beside Voice when Pandora Station starts with a paired endpoint. [Configure the peer](SWARM_SETUP.md) first.

![The Team tab shows two answers, their comparison and token counts. The stream shows the handoff and the local model calls.](../../assets/docs/team-review.png)

<a id="try-it"></a>

## Run a comparison

1. Open **Team** and select **Both agents** and **Extract**.
2. Click **Example**. Read the text before sending it. You can replace it with your own short brief.
3. Optionally select **Show usage**, then click **Send to team**.

> Return only the code of the ready sample. K3 is on hold. R7 is ready. P2 is archived.

Expected answer: **R7**. The local model compares both responses; agreement is not an independent correctness check.

```mermaid
flowchart LR
    A[Approved brief] --> B[Coordinator]
    B --> C[Local answer]
    B -->|Paired SSH| D[Text peer]
    C --> E[Local comparison]
    D -->|Checked reply| E
    E --> F[You review]
```

**Peer only** skips both local calls. **Review** asks for an independent check. **Extract** asks for specific values. A brief can contain up to 2,800 UTF-8 bytes.

## Follow a run

The newest event is at the top. **Team** shows checks, handoffs and status changes. **Peer** identifies the endpoint and its returned answer. **Gen** shows local output. The peer sends its final answer only.

**Show usage** displays each call’s input tokens, output tokens and duration. A dash means the provider gave no count. **Copy usage** exports JSON with the peer job ID, role, outcome, UTC start, total elapsed time, model details and reported calls. It leaves out the brief and answers.

To compare power readings, use the same run window on each machine. Calls overlap, cold starts can include model loading and stopped jobs may finish in the background. Token counts alone can’t tell you how much electricity a machine used.

**Stop** discards late answers. A busy peer may need to finish its current inference before accepting another job. If the link drops, Pandora checks the same job ID. If it cannot confirm the result, wait for the worker to become available before sending another brief.

Only the approved text and job details go to the paired endpoint. This preview gives it no project files, chat history, credentials or tools. It supports one paired text worker. Automatic discovery, third-party orchestrators and autonomous task delegation are outside this preview.
