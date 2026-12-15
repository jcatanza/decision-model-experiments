# Batch 4's trial: checks, trial heads and the full run's predicted cost

Claude wrote this note on 15 December 2026 (UTC) for Joseph Catanzarite. It covers batch 4's trial, which ran on Colab's L4 card from 02:22:38 to 02:32:31 UTC on 15 December 2026. It finished with status "ok". Google Drive holds its results in `batch4/trial_12-15-2026_022238UTC`. `decision_model/batch4_trial_check.py` computes every number below from a copy of that folder, except the heads' scores, which come from `decision_model/fit_frozen_heads.py`.

A *logit* is the model's raw score for one answer letter, before the scores become probabilities. *16-bit* means bfloat16, the number format in which the 4-bit models do their sums. It keeps 8 significant bits, so between 16 and 32 its numbers move in steps of 0.125.

## 1. The reading checks

Every limit held. The 32-bit proof reading loads the 0.8B model with every weight in float32. It reads Condition B's first 8 plays twice: in one group of 8, and each play alone.

| 32-bit proof reading, 0.8B model, 8 plays | Logits | Limit |
|---|---|---|
| A play read in the group against the same play read alone | 0.0000458 | 0.01 |
| The scores kept at each prompt's last position against the scores computed at every position | 0.0 | 0.01 |
| Largest letter score | 24.10 | none |

The 16-bit reading check reads the same 8 plays with each 4-bit model.

| Model | Largest letter score | Group against alone (limit 1.0) | Kept against every position (limit 0.5) |
|---|---|---|---|
| 0.8B | 21.375 | 0.75 | 0.0 |
| 4B | 23.5 | 0.25 | 0.0 |
| 9B | 23.75 | 0.125 | 0.0 |

No letter score passed 64, or even 32. At these sizes the 16-bit step is 0.125, so the 0.8B model's 0.75 is six steps. It is the reading closest to a limit: 75% of 1.0.

In float32 the same comparison gives 0.0000458, so the gap comes from 16-bit rounding and not from padding. The rounding builds up through the layers: the 0.8B model's last-layer numbers differ by up to 0.8125 between the group and the lone reading. The comment beside `BATCH_AGAINST_ALONE_LIMIT` in `layer_record.py` explains the first trial's 0.75 as three steps of 0.25 at scores between 32 and 64. This trial's scores stay under 22, so that explanation does not fit. The limit itself still holds.

Only these 8 plays have letter scores in logits; the other plays keep probabilities. Two measures suggest that no other play comes near 64:

1. Every play's last-layer numbers have nearly the same length as the 8 checked plays'. The longest is at most 1.0053 times the longest among the 8, for every model and condition.
2. Over all 100 plays, the largest gap between two letter scores of one play is 6.0 logits.

The full run's reading check reads the same 8 plays. They are the first 8 rows of Condition B's rows file, and the trial read them too.

The hidden numbers have no limit. The 9B model's hidden numbers change most between the group and the lone reading: by 1.25 at layer 28, where the largest number is 38.5.

## 2. The records

1. **Energy counter:** The card's own energy counter worked for all three models, with no failed reads. All 408 calls (136 a model) have a counter reading. Per model, the counter and the once-a-second power trace agree within 1%.
2. **Power trace:** It holds 552 readings, with 3 gaps over 1.5 seconds; the longest is 1.78 seconds. It starts at 02:23:16, 38 seconds after the run began. Its counter column stays empty for the first 67 readings, until 02:24:23, during the setup. So the setup's card energy comes from the trace alone, and its first 38 seconds have none.
3. **Invalid replies:** None can occur, because the model writes no text. Every one of the 100 plays per model and condition has three finite probabilities that sum to 1.
4. **Memory:** The 9B model's peak was 17.3 GB allocated at its load, 17,542 MiB of the card's 23,034 MiB. It fits.
5. **Heat:** The 4B and 9B recordings ran at the card's 72-watt limit. The clock fell from 2,040 MHz to 1,365 MHz (4B) and 1,140 MHz (9B). The card reached 81 °C.
6. **Billed time outside the clock:** The Colab notebook's own clock measured 0.4496 compute units. Joseph's balance fell by 0.50 (from 559.88 to 559.38). The other 0.0504 units, about 66 seconds, cover the runtime's start, the typed inputs, the Drive flush and the release. Colab shows the balance to two decimals, so this gap may be off by 0.01.

## 3. Time per model and phase

The table gives seconds, as the trial measured them. Each model read 100 plays in each condition (50 training plays and the 50 trial plays) and timed 50 plays one at a time.

| Phase | 0.8B | 4B | 9B |
|---|---|---|---|
| Download | 17.2 | 53.7 | 119.7 |
| Idle power | 30.0 | 30.0 | 30.0 |
| 32-bit proof reading (trial only) | 8.9 | | |
| Load | 5.3 | 6.2 | 9.3 |
| Reading check | 4.9 | 7.1 | 7.7 |
| Recording, Condition A | 3.7 | 5.9 | 8.1 |
| Recording, Condition B | 3.7 | 6.4 | 9.4 |
| Saving, both conditions | 0.2 | 0.2 | 0.3 |
| Latency, Condition A | 13.5 | 18.9 | 18.9 |
| Latency, Condition B | 13.8 | 19.5 | 19.6 |
| Between phases | 0.9 | 0.9 | 1.0 |
| **All** | **102.1** | **148.9** | **224.1** |

The setup (Drive mount, installs and the rows) took 105.9 seconds, and 11.9 seconds followed the last model. The whole run took 592.8 seconds.

## 4. The trial's heads

The laptop fitted all 48 heads: 3 models, 2 conditions and 8 layers. Each head learned from the trial's 50 training plays, and the laptop scored it on the 50 trial plays. The table gives, for each model and condition, the layer that the 5-fold cross-check within the training games chose. *Points given up* is the win probability, in percentage points, that a choice gives up against nfl4th's best action, averaged over the 50 plays.

| Model and condition | Chosen layer | Points given up per play | Best action chosen |
|---|---|---|---|
| 0.8B, Condition A | 12 | 0.830 | 58% |
| 0.8B, Condition B | 24 | 0.979 | 58% |
| 4B, Condition A | 20 | 0.246 | 78% |
| 4B, Condition B | 32 | 0.319 | 78% |
| 9B, Condition A | 32 | 0.603 | 66% |
| 9B, Condition B | 28 | 0.381 | 72% |
| The heuristic rules | | 0.310 | 74% |
| The coaches' actions (47 plays) | | 0.444 | 70% |
| Always trying for a first down | | 1.415 | 36% |

Fifty training plays are too few for these scores to predict the full run's; they show that the fitting runs from end to end. The full run trains on 2,704 plays and scores 651. The trial cannot check the reproduction of batch 3's 0.177, because that check needs the 651 held-out plays. The fitter marks it "not comparable" and does not stop. No head's chosen strength sits at an end of the range tried.

Fitting took 332.6 seconds of wall time and 465.1 seconds of processor time, on two processor threads. The laptop was busy with other work at the time, at a load of about 45 to 50 on its 20 cores. CodeCarbon estimates 1.18 Wh for the fitting process.

The time per head did not grow with the model's size. The 0.8B model's heads took 2.3 to 28.6 seconds each, and the 9B model's 2.5 to 5.0. Fixed costs and the laptop's load set the trial's time, so it does not predict the full fit's time.

## 5. The full run's predicted cost

The full run reads all 3,355 plays of 2025 in each condition: 419 groups of 8 and one of 3. It times 100 held-out plays one at a time. The prediction scales each phase by what drives it and keeps the trial's times for the download, idle, load and reading-check phases. The rate is 2.73 compute units an hour on the L4.

| Case | Minutes, notebook clock | Minutes, billed | Compute units, billed | Batch total afterwards |
|---|---|---|---|---|
| Low | 30.8 | 31.7 | 1.44 | 5.64 |
| Central | 31.2 | 32.3 | 1.47 | 5.67 |
| High | 39.0 | 41.7 | 1.90 | 6.10 |

In the central case, recording takes 20.1 minutes, latency timing 3.3, downloads 3.2, setup 1.8, and idle, load and reading check 2.2. Saving takes 0.4 minutes, and the billed time outside the clock 1.1. The plan of 14 December estimated about 39 minutes and 1.8 to 2.7 units. Every case fits in the 4.80 units left of batch 4's 9; the high case uses 40% of them.

The forward passes barely vary: in each model and condition, the slowest group of 8 took at most 7% longer than the fastest. So the low and central cases differ by only 0.03 units. The high case adds 0.43 units over the central one. Its assumptions, none of them measured, are:

1. Every call runs as slowly as the trial's slowest, plus 10% for a card that stays hot for 20 minutes.
2. Each download takes twice the trial's time.
3. Saving to Drive runs at a third of the trial's speed, and the setup takes 1.5 times as long.
4. The flush sends the 1.65 GB of recorded numbers to Drive at 20 MB a second.

**The Colab notebook's guard needs a change first.** The guard stops a run once the batch reaches its cap. `layer_record.COMPUTE_UNIT_CAP` is still 6, and the full notebook on main says 0.22 units were spent before it. Rebuilt with `--units-spent-before 4.20` and the cap at 6, the guard would stop the run once its clocked units reach 1.80. The high case clocks 1.77, only 0.03 below that. Raise the cap to 9 before the rebuild.
