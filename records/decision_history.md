# Decision history

This page says what was decided in this project, why, and what changed. Claude wrote it on 29 December 2026 from the project's own logs, and Joseph Catanzarite reviews it. It is a guide, written after the fact. The logs in [`log/`](log/) are the original record, written as the work happened, and they win where the two differ.

**How to check an entry:** each one names its request number. Search for `REQUEST 172`, for example, in [`log/requests_decision_models_12-13-2026-rev01.md`](log/requests_decision_models_12-13-2026-rev01.md) (requests 163 on) or [`log/requests_decision_models_114-162_12-15-2026-rev01.md`](log/requests_decision_models_114-162_12-15-2026-rev01.md). Requests 1 to 113 belong to an earlier study and are not here. Dates are UTC. Some passages in the logs were taken out before publication; each is marked `[removed: reason]`.

**Who decided:** Joseph made the decisions below unless an entry says otherwise. Claude proposed most plans, wrote the code and reports, and ran the checks.

## The question

Can a small open-weights model, trained to choose among a few actions, decide as well as large hosted models, for less money, energy and time? The project began on 11 December 2026 as a follow-on to a study of fourth-down decisions in American football ([first handoff](log/handoff_decision_models_12-11-2026-rev01.md)).

## Decisions that shaped the work

### Setting up, 12 and 13 December

| Request | Decision | Why |
|---|---|---|
| 115 | A new, private repository | The earlier study's repository stays frozen as the record of its paper |
| 116 | A budget of 200 Colab compute units (20 USD) and 5 USD of OpenRouter calls | Each run's cost is stated before it starts |
| 119 | Start from Unsloth's decision model, a small "head" trained on Qwen3.5-4B | Joseph chose it over the six directions in the handoff |
| 131 | nfl4th stays the reference for football, and coaches' real choices become a comparison row | Training on coaches' choices was considered and declined (request 129) |
| 133 | Check nfl4th itself against real results | A score against nfl4th only measures agreement with nfl4th |
| 134 | The 2026 football plays stay untouched | They are the final test set |
| 163 | A faster workflow: background helpers, pull requests, batches approved with a cost cap | Joseph was spending most of his time waiting |
| 172 | The plan centres on building decision models from open weights with current training methods. Colab comes first; hosted services are allowed for models Colab lacks | This replaced "Colab only" (request 117) |

### Football, 13 to 15 December

| Request | Decision | What came of it |
|---|---|---|
| 172 | Run batch 1 | The trained model gave up 0.18 points of win probability per play, against 0.29 for six simple rules |
| 179 | Run batch 2, with and without nfl4th's success chances in the prompt | With them 0.194, without them 0.249. Part of the lead comes from nfl4th's own numbers |
| 186 | Run batch 3, our own build without Unsloth's code | It matched Unsloth's (0.196 against 0.194). A frozen model with one trained layer did as well (0.177) |
| 196 | Run batch 4, the frozen model at three sizes | Best result 0.150, from the 9B model |
| 221 | Batch 4 stays on the L4 card | An A100 would be faster, but its energy and time would not compare with batch 3 |

### Looking for harder problems, 13 to 21 December

| Request | Decision | Why |
|---|---|---|
| 173, 175 | Look for a second problem beyond football | Six simple rules came close to the language models on football, so it is a weak test |
| 199, 219 | Poker (PokerBench) is the second problem | A solver labels every decision, and no cheap formula gives the answer |
| 213 | SPROUT, which asks which model should answer a question, is the third | It has text, and a recorded grade for every option |
| 216 | Compare four training methods on poker (batch 5) | On football, chance differences between runs hid any difference between methods |
| 401 | ForecastBench, real events with a crowd's price, is the fourth | Request 400 compares it with three others |
| 403 | Fix the ForecastBench test design before anyone compares prices with answers | The test questions' answers stay unread until after 31 January 2027 |

### Poker, 15 to 21 December

| Request | Decision | What came of it |
|---|---|---|
| 219, 223 | Run batch 5 with a cap of 40 units, and drop 202 rows whose prompts have conflicting answers (see below) | The cap rose to 45 (request 300) and 48 (request 373) |
| 340, 350, 361, 365 | Score large untrained models on the same decisions | The trained 4B (4-bit LoRA, mean of three versions) scored 69.2%, Gemma 4 26B 65.0%, Qwen3.5 397B 56.8% on 3,300 decisions. On 500 of them, Claude Opus 5.5 scored 68.4% and the trained 4B 71.2%, too close to separate |
| 399 | Finish and publish batch 5 | 4-bit LoRA 69.23%, 16-bit LoRA 68.52%, frozen model with a trained head 67.82%, rsLoRA 52.65% |

**Why 202 poker rows were dropped (request 223):** in PokerBench's pre-flop training file, 101 prompts appear twice, each time with two different "correct" moves, a raise to 3 and a raise to 5. No model can match both. The rows were dropped from the source file of 63,200 pre-flop rows before any training or scoring decision was drawn, and before any model ran on poker. They were chosen by their conflicting answers alone. Every trained model, Gemma and Qwen3.5 397B were scored on the same 3,300 decisions, and Claude Opus 5.5 on 500 of them. The [batch 5 report](batch5_report_decision_models_12-21-2026-rev01.md) states the drop, and the [data check](pokerbench_data_check_12-14-2026-rev01.md) describes the rows.

### Crowd forecasts, 15 to 21 December

| Request | Decision | What came of it |
|---|---|---|
| 330 | Ask Manifold for written permission to use its 2026 questions | No reply had come by 21 December |
| 382 | Use Manifold's own free files instead | Always betting "no" beat the crowd's price, and no fitted rule beat that. 54.8% of the held-out questions had not resolved, so the result is fragile |
| 403 | Run a practice check on ForecastBench | The question's text added little beyond the price. Claude advised against paid training there for now |

### Now open, 29 December

- **Batch 6 (requests 406 to 408):** the trained poker models almost never bet. A free check found that more training data still helps slightly: +1.02 points at the last doubling, against a rule of 1 point fixed in advance. The paid run waits for Joseph's approval.
- **Keep a question or hand it on (request 404):** a possible use of SPROUT. Nothing is decided.
- **The final football test on the 2026 plays** has not been run.

## Limits missed, then accepted or changed

1. **Batch 4's check against batch 3 missed its limit twice.** The first gap was 0.020 against a limit of 0.005. Joseph first accepted another check in its place (request 275), then withdrew that and had the plays read again (request 278). The second gap was 0.0062, and he accepted it (request 309). The cause was found afterwards (request 311): the two batches had grouped the plays differently.
2. **Batch 4's reading check was loosened** from 0.5 to 1.0 after it stopped the first trial (request 228). A stricter 32-bit check was added at the same time.
3. **Batch 4's cost cap** rose from 6 to 9 units (request 254), and **batch 5's** from 40 to 48.
4. **"Colab only"** was set aside for small laptop jobs, first once (request 147), then as a rule (request 172).

## Runs that failed

| When | What happened | Cost |
|---|---|---|
| 14 Dec, batch 2 (request 179) | A typed number switched off a check, and one model's work was lost | about 1.30 units |
| 14 Dec, batch 3 trial (request 186) | Two software versions did not fit together | about 0.11 units |
| 14 Dec, batch 4 trial (request 217) | The reading check stopped the run | 0.22 units |
| 15 Dec, batch 4 rerun (requests 249 to 253) | Drive approval failed, and the idle machine kept billing | 3.48 units |
| 15 Dec, batch 5 part 1 (request 320) | Claude read a normal silence as a crash and advised stopping the run | about 2.23 units extra |
| 18 Dec, Opus trial (requests 356 to 361) | The script used the wrong key and stopped after 4 decisions | 0.028 USD |
| 20 Dec, batch 5 part 3 (request 380) | Windows restarted for an upgrade, and the run was lost | 2.36 units |

## Conclusions that were corrected

- **Why a training run "crashed":** it most likely had not (request 320 correction).
- **Forced bets in poker:** Claude's first figures broke ties in the solver's favour. The corrected ones are lower, and the conclusion stands (request 399).
- **rsLoRA on poker:** a closer look showed that it had learned little beyond picking the first listed move (request 399).
- **What a large model's score would mean:** Claude had the logic backwards, and Joseph corrected it (request 339).
- **Batch 4's trial cost:** Claude dropped its correct reading of the balances instead of holding to the evidence (requests 226 to 229).

## Publication, 29 December

These decisions came after the last log entry, so no request number covers them.

1. The working logs left the repository, and a clean copy with a rewritten commit history was made. `old_commits_to_new.txt` matches the old commit numbers to the new ones.
2. Private details came out of the files and the history. The Colab balances were removed at first. Joseph had them put back, because a reader needs them to reconstruct the runs.
3. Joseph chose the MIT license and kept his author credit.
4. Joseph then chose to publish the logs themselves, with each removal marked.

[`limits.md`](limits.md) gathers the limits, and [`results_trace.md`](results_trace.md) traces each main result.

## Where everything is kept

| What | Where | Open to the public? |
|---|---|---|
| Code, plans, reports, result files | This repository | With this repository |
| Request log, state page, handoffs, workflow plan | [`log/`](log/), with removals marked | With this repository |
| The unedited logs | Joseph's private notes | No |
| Pull request discussions 1 to 30, and the original commit history | A private archive of the first repository | No |
| Run records, predictions and trained models | Joseph's Google Drive and laptop | Yes, on [Zenodo](https://doi.org/10.5281/zenodo.25788985) |
| Raw replies from the hosted models | Joseph's laptop, with a copy in his Google Drive | Yes, on [Zenodo](https://doi.org/10.5281/zenodo.25788985) |
| The conversations between Joseph and Claude | Joseph's Claude account and laptop | No |
| Source datasets | Their publishers; see [`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md) | Yes, on their own terms |
