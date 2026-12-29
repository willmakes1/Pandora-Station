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

The compact Watch strip shows level, inputs, inference time and elapsed time. Resize the window as needed; Advanced setup options remain accessible by scrolling.

The optional **[Fast controller](Fast-Controller.md)** is experimental and disabled by default. Local practice can use isolated **Research rehearsal** branches with separate preview tabs. Branching is disabled in Competition and Offline rehearsal protocols; local research results are not official submissions.

Fresh attempts clear working evidence between full attempts. **Carry notes + feedback** retains the agent's own experience within the same model/game batch; it is a learning experiment, not independent repetition. Memory remains isolated across models and environments. Trials pin their configuration and template snapshot. Project work pauses during trials and resumes only when requested.

Choose **Set up → Advanced → Workflow** before starting a batch. **Compact** is the default. **Standard** keeps the longer instructions and conventional observer path. Both use the same action checks and scoring rules. To edit prompts, open **Kanban → Visual trials → Visual decision**. Saved runs record the workflow for comparison.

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

With a separate observer, **Compact** can describe simple changes as exact color rectangles. The harness reconstructs both frames and checks every pixel before using this shortcut. It keeps the earlier description labeled as historical. A complex change, text reported in the reference, or a periodic refresh sends the images back through the observer. Native vision still receives images.

The model can also inspect public frames on demand. It can crop a region, count colors, find connected regions, compare frames or test a short expression. For example, this recall request counts pixels that differ between two saved frames.

```json
{"kind":"inspect","operation":"measure","ids":["f1","f2"],"expr":"count(a!=b)","save_as":"difference"}
```

The result arrives at the next decision. An empty action list leaves the environment unchanged during inspection. The model can reuse a named calculation with new frame IDs in the same attempt. Saved calculations reset between attempts, even with **Carry notes + feedback**. They have no access to game internals, files or the network.

### Check a prediction

The harness keeps a short history of measured changes after accepted inputs. A near return means the display closely resembles an earlier view after a larger intervening change. The agent can inspect the remaining difference. Only exact observations qualify for path matching. No similarity score selects an action or changes the evaluation.

The agent can attach a pixel measurement to a prediction. The default check compares the endpoint with the prediction. With `each: true`, the sequence pauses at the first mismatch or inconclusive observation. The next decision receives the measured value and the evidence reference when available.

An inspection with `operation: replay` can test the same expression against up to eight saved transitions. The result shows matches, exceptions and unknowns. Replay reads public frames only and sends no input. Live trial actions remain sequential and isolated from project planning.

## Read results accurately

Keep success, cost and failure information together:

- Report games and attempts completed, wins, losses and incomplete or interrupted attempts.
- Report moves, resets, elapsed time, inference time and technical failures where recorded.
- Retain per-level coverage. Unknown boundaries or missing timings are unavailable, not zero.
- Identify model/runtime versions, the Harness and template configuration, hardware, context and sampling settings, observer use, seed, memory policy and action limits.

The app separates local experiment statistics from ARC RHAE scoring. Local scores require the recorded native scoring receipt and checked scorer; unavailable or interrupted scores retain their status. A scorecard-style best-per-game aggregation is different from a mean across attempts. Online server scoring is obtained when the scorecard closes and is labeled separately.

Use **Results folder** to inspect saved reports. Review report contents before sharing: full run artifacts can include local paths, prompts, frames and notes. A fresh public release does not include private trial history.

## Compare runs

To test [Effort mode](Qwen4-Tuning.md#choose-reasoning-effort) with a local Qwen4 model, use two batches.

1. In **Agent Config → Basic**, set **Reasoning level** to **HIGH** and **Effort mode** to **User setting only**. Save settings.
2. Open **Trials → Set up**. Choose **Local practice**, one cached game and **Fresh attempts**. Run the batch and keep its report.
3. Change only the effort policy to **Auto switching** with **Routine level** set to **LOW**. Save and start a **new batch**. A resumed batch keeps its original settings.
4. Match the game, attempts, action limit, model version, runtime, observer, workflow, seed and hardware. Check levels completed and failures first, then compare moves per decision and inference seconds per move. A short interrupted run can look fast.

Auto can reduce effort for eligible memory checks and verified follow-ups. A changed result or unresolved conflict may still need the main level. A run can finish without using the routine level.

The agent’s read-only `benchmark_report` tool can compare saved settings and metrics without retrieving game frames, notes or solutions. It leaves the choice of settings to you. Keep technical failures separate from game losses.

Do not steer the agent with game hints during a measured run. Development runs and familiar public games are useful for debugging, but they do not establish performance on an unseen evaluation set.

[Guide home](Home.md) · [Harness quickstart](Harness-Quickstart.md) · [Detailed trial mechanisms](Harness.md#read-and-edit-the-graph) · [Model setup](Installation.md)
