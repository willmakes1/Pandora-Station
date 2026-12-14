# ARC Benchmarks

Pandora Station's **Trials** window runs visual game experiments with its configurable agent harness. Use it to inspect actions and outcomes, rehearse a protocol or compare recorded runs. This page describes the application's recorded protocols and metrics; it publishes no benchmark scores or game solutions.

## Choose a protocol

| Mode | What it runs | How to describe it |
| --- | --- | --- |
| **Local practice** | Selected cached games, with configured attempts and optional carryover of the agent's notes and feedback. | A local experiment; state whether attempts were fresh or used learning carryover. |
| **Offline rehearsal** | The cached game set with the constrained competition-style setup. | An offline rehearsal, not an official server submission. |
| **Competition protocol · online** | The official service's environments with one shared server scorecard. | A server Competition Mode run using Pandora's custom harness; not an ARC Prize verified certification. |

Rehearsal and online modes require one model, one attempt per environment, isolated environment memory and no local action cutoff. Online mode requires the operator's own `ARC_API_KEY` in Pandora Station's process environment. No key is included with the release. Service errors do not silently fall back to local practice.

Model inference stays local in all three modes. The online environment service is a separate network dependency. Public-game development or repeated practice must not be described as held-out evidence.

## Set up and watch a run

1. Open **Trials**, then **Set up**. The optional game environment must already be installed and cached for offline modes.
2. Select the protocol, a compatible cached model and the available game and attempt options. Review the memory policy and any action limit.
3. Choose native vision, or explicitly enable **Separate vision observer** with a compatible local observer. An observer plus reasoner is a composed system; record both models and their costs.
4. Start the run deliberately. **Watch** shows observations and progress; **Results** shows outcomes and recorded metrics. No trial starts merely from opening the window.

Fresh attempts clear working evidence between full attempts. **Carry notes + feedback** retains the agent's own experience within the same model/game batch; it is a learning experiment, not independent repetition. Memory remains isolated across models and environments. Trials pin their configuration and template snapshot. Project work pauses during trials and resumes only when requested.

New batches use **Compact** instructions to reduce repeated request text. The model, action contract, evidence, thinking policy and scoring rules are unchanged. **Set up → Advanced → Workflow** retains Standard as a fallback. Kanban's **Visual trials** graph shows the loop; select **Visual decision** to edit the workflow setting and its prompts. These edits apply to new batches. Historical runs without a recorded workflow retain Standard, and results record the selected workflow for comparison. Compact does not guarantee fewer reasoning tokens or better scores; compare measured results.

On Windows, install the game environment in the private workspace using its supported setup. On Mac, create the Lima workspace and run `bash Pandora.command arc` after reviewing its download prompt; see [macOS setup](macOS.md#optional-arc-environment). The app's general web-access switches are separate from the selected trial protocol.

![Visual trial setup with demonstration data](../../assets/docs/arc-trials.png)

*Actual setup interface with demonstration data. No trial was started and no benchmark result is shown.*

## What runs between observations

```mermaid
flowchart LR
    O[Observe current frame and allowed actions] --> D[Model decision]
    M[Selected working memory and recalled evidence] --> D
    D --> V[Validate response and references]
    V -->|Accepted| A[Execute chosen action sequence]
    V -->|Rejected| R[Record diagnostic and recover]
    R --> D
    A --> C[Checkpoint: outcome or environment change]
    C --> O
```

The agent chooses its actions and may choose a sequence. Checkpoints stop execution when the environment requires a fresh decision, including a level transition. The harness supplies observations and validates actions; it does not supply a game solution. Saved notes and beliefs are model-authored claims, not guaranteed facts.

## Read results accurately

Keep success, cost and failure information together:

- Report games and attempts completed, wins, losses and incomplete or interrupted attempts.
- Report moves, resets, elapsed time, inference time and technical failures where recorded.
- Retain per-level coverage. Unknown boundaries or missing timings are unavailable, not zero.
- Identify model/runtime versions, the Harness and template configuration, hardware, context and sampling settings, observer use, seed, memory policy and action limits.

The app separates local experiment statistics from ARC RHAE scoring. Local scores require the recorded native scoring receipt and checked scorer; unavailable or interrupted scores retain their status. A scorecard-style best-per-game aggregation is different from a mean across attempts. Online server scoring is obtained when the scorecard closes and is labeled separately.

Use **Results folder** to inspect saved reports. Review report contents before sharing: full run artifacts can include local paths, prompts, frames and notes. A fresh public release does not include private trial history.

## Compare runs

Match protocols and inspect configuration differences before interpreting a change. Different attempt counts, learning policies, games, models, observers, hardware or settings can invalidate a simple comparison. Lower raw totals alone do not demonstrate improvement. Saved-report comparisons do not choose a winner, adopt a change or establish a controlled experiment.

Changing Agent Config does not rewrite a saved batch's frozen configuration. Resume it to preserve comparability, or create a new batch to evaluate the new model/context/device settings. Technical schema, runtime or transport failures are recorded separately from game losses. Inspect the reported error before treating a failed request as a gameplay outcome.

For a first comparison, run one cached game with a clearly recorded protocol and memory policy. Save its report, change one factor and create a new batch. Compare completion and per-level coverage before comparing speed. Keep interrupted runs and technical failures visible rather than treating their shorter runtime as an improvement.

Do not steer the agent with game hints during a measured run. Development runs and familiar public games are useful for debugging, but they do not establish performance on an unseen evaluation set.

[Guide home](Home.md) · [Harness quickstart](Harness-Quickstart.md) · [Detailed trial mechanisms](Harness.md#read-and-edit-the-graph) · [Model setup](Installation.md)
