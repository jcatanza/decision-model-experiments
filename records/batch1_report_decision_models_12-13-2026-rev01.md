# Batch 1: Unsloth's decision model on the fourth downs of 2025

Claude wrote this on 13 December 2026 for Joseph Catanzarite (batch 1 of request 172). The model is Qwen3.5-4B with Unsloth's decision head, trained with LoRA (low-rank adaptation) on Condition B's inputs. It trained on a Colab L4 from 09:16 to 09:56 UTC, in the run folder `full_12-13-2026_091646UTC`. Pull request 2 of the decision-model-experiments repository holds the code, at commit ab700e3.

## Findings

1. **Score:** the trained model gave up 0.18 points per play on the 651 held-out plays of 2025. Those plays come from 57 games it never saw in training. The heuristic rules gave up 0.29 on the same plays. When whole games are redrawn, the model's lead of 0.12 points has a 95% range of 0.02 to 0.24. Chance is therefore an unlikely cause.
2. **Where it wins:** on close plays and on plays in between, the model leads the rules by 0.08 points each. Neither range reaches zero. On the 89 clear plays, the model gave up 0.51 points, the rules 0.87 and the coaches 0.29. Those ranges are too wide to rank the three.
3. **Where it loses:** all five of its biggest misses came in the fourth quarter with the team trailing. In four of them, the model kicked or punted where nfl4th says to try for a first down. One play alone cost 17.4 points.
4. **Calibration:** over all plays, the model said 87.4% for its choices, and those choices were nfl4th's best 87.4% of the time. Its calibration error is 3.7 points. Near 65% it is too unsure: it said 64.8% and was right 78.4% of the time. At the top it is slightly too sure: it said 97.2% and was right 94.2%.
5. **Cost and energy:** training and scoring took 39.8 minutes, 1.81 compute units and 0.18 USD. One decision took 0.23 seconds and 0.0040 Wh at the card. At that rate, 1,000 decisions cost about 0.018 USD of L4 time.
6. **Order:** the model chose the same action in every order on all 651 plays. Unsloth sorts the actions by name before the model reads them, so this result says nothing about the model.

## What these results do not show

1. **The model reads nfl4th's own numbers:** Condition B's inputs include nfl4th's chance of a first down and of a good field goal. The heuristic rules read only the game state. A run on Condition A's inputs, the game state alone, would show how much of the lead comes from them.
2. **nfl4th trains and scores the model:** the model learns nfl4th's best actions, and nfl4th also scores it.
3. **The held-out plays come from the training season:** they are 2025 games kept out of training, not later games. The 449 test plays of 2026 stay untouched until stage 4.
4. **Unsloth fitted the calibration on these plays:** the calibrated probabilities change no choice, but their calibration error is optimistic.
5. **The earlier study's figures come from other plays:** on the 449 test plays of 2026, Claude Opus 5.5 in Condition B gave up 0.16 and the heuristic rules 0.26. Stage 4 compares the models on those same plays.
6. **The run used one seed:** the training seed was 3407.

## How to read the plot

1. Each dot is a group of plays. Its place across shows the model's mean probability for its choice, and its height shows how often that choice was nfl4th's best.
2. A dot on the dashed diagonal means the model chose nfl4th's best exactly as often as it said. A dot above it means more often; below it, less often.
3. The bar through a dot is the 95% range of that share when whole games are redrawn. A bigger dot holds more plays, and the strip below counts them.
4. A hollow dot comes from fewer than 5 games. It has no bar, because a range from so few games is not reliable.
5. The calibration error is the mean height of the dots above or below the diagonal, in percentage points, with each group weighted by its plays.

![The decision model's probability for its choice against how often that choice was nfl4th's best, raw and calibrated](batch1_calibration_12-13-2026-rev01.png)

## Tables

**Table 1** gives the points given up on the 651 held-out plays. Points given up are nfl4th's best action's win probability minus the chosen action's, in percentage points. Every play counts the same. The coaches' row leaves out the 37 plays that have no coach action.

| Way of choosing | Plays | Points given up | Close (plays) | Between (plays) | Clear (plays) | Best action chosen |
|---|---|---|---|---|---|---|
| Decision model, raw probabilities | 651 | 0.18 | 0.14 (342) | 0.10 (220) | 0.51 (89) | 87% |
| Decision model, calibrated probabilities | 651 | 0.18 | 0.14 (342) | 0.10 (220) | 0.51 (89) | 87% |
| The coaches' actions | 614 | 0.37 | 0.31 (319) | 0.48 (209) | 0.29 (86) | 74% |
| The heuristic rules | 651 | 0.29 | 0.22 (342) | 0.18 (220) | 0.87 (89) | 82% |
| Always trying for a first down | 651 | 1.61 | 0.52 (342) | 2.09 (220) | 4.66 (89) | 42% |

**Table 2** gives the model's points given up minus each other way's, on the plays both score. A negative difference means the model gave up fewer points. The range comes from redrawing the games 10,000 times; the last column is the share of redraws in which the model gave up fewer points.

| Model minus | Plays | Difference | 95% range | Redraws below zero |
|---|---|---|---|---|
| the heuristic rules, all plays | 651 | −0.12 | −0.24 to −0.02 | 99.1% |
| the heuristic rules, close | 342 | −0.08 | −0.12 to −0.04 | 100.0% |
| the heuristic rules, between | 220 | −0.08 | −0.15 to −0.01 | 98.7% |
| the heuristic rules, clear | 89 | −0.36 | −1.21 to +0.31 | 81.0% |
| the coaches' actions, all plays | 614 | −0.19 | −0.28 to −0.09 | 100.0% |
| the coaches' actions, close | 319 | −0.18 | −0.24 to −0.11 | 100.0% |
| the coaches' actions, between | 209 | −0.38 | −0.54 to −0.24 | 100.0% |
| the coaches' actions, clear | 86 | +0.23 | −0.31 to +0.87 | 22.0% |
| always trying for a first down, all plays | 651 | −1.44 | −1.64 to −1.24 | 100.0% |
| always trying for a first down, close | 342 | −0.38 | −0.45 to −0.30 | 100.0% |
| always trying for a first down, between | 220 | −1.98 | −2.23 to −1.75 | 100.0% |
| always trying for a first down, clear | 89 | −4.15 | −4.98 to −3.35 | 100.0% |

**Table 3** checks the calibration of the raw probabilities. The model said 87.4% on average and chose nfl4th's best 87.4% of the time; the calibration error is 3.7 points and the Brier score 0.097.

| Model said | Plays | Games | Mean said | Chose best | 95% range |
|---|---|---|---|---|---|
| 40 to 50% | 1 | 1 | 45.8% | 100.0% | none (one game) |
| 50 to 60% | 63 | 30 | 54.4% | 55.6% | 44.9 to 66.1% |
| 60 to 70% | 37 | 27 | 64.8% | 78.4% | 63.0 to 91.7% |
| 70 to 80% | 58 | 35 | 75.2% | 75.9% | 63.0 to 86.8% |
| 80 to 90% | 97 | 46 | 85.4% | 90.7% | 84.9 to 96.2% |
| 90 to 100% | 395 | 57 | 97.2% | 94.2% | 91.8 to 96.3% |

**Table 4** checks the calibrated probabilities, which Unsloth fitted on these same plays. The model said 86.0% on average and chose nfl4th's best 87.4% of the time; the calibration error is 3.5 points and the Brier score 0.098. Unsloth's fitted temperature is 1.115, so the calibrated probabilities are slightly less sure than the raw ones.

| Model said | Plays | Games | Mean said | Chose best | 95% range |
|---|---|---|---|---|---|
| 40 to 50% | 3 | 3 | 48.3% | 66.7% | none (three games) |
| 50 to 60% | 66 | 32 | 54.3% | 59.1% | 48.9 to 69.4% |
| 60 to 70% | 43 | 32 | 65.0% | 74.4% | 60.6 to 87.2% |
| 70 to 80% | 69 | 37 | 75.4% | 79.7% | 70.0 to 88.3% |
| 80 to 90% | 104 | 47 | 85.2% | 90.4% | 85.1 to 95.2% |
| 90 to 100% | 366 | 57 | 96.7% | 94.8% | 92.4 to 96.9% |

**Table 5** lists the ten plays where the model gave up the most points. The model's probability is the one it gave its choice.

| Play | Kind | Situation | Model chose (probability) | nfl4th's best | Points given up |
|---|---|---|---|---|---|
| 2025_04_CHI_LV:3899 | clear | 4th and 3 at the opponent's 36, quarter 4, trailing by 1 | try for a first down (69%) | field goal | 17.4 |
| 2025_06_ARI_IND:4230 | clear | 4th and 7 at the opponent's 9, quarter 4, trailing by 4 | field goal (73%) | try for a first down | 8.5 |
| 2025_15_ATL_TB:4552 | clear | 4th and 14 at their own 43, quarter 4, trailing by 2 | punt (98%) | try for a first down | 7.3 |
| 2025_11_BAL_CLE:3828 | clear | 4th and 5 at the opponent's 25, quarter 4, trailing by 7 | field goal (74%) | try for a first down | 6.9 |
| 2025_02_CAR_ARI:4559 | clear | 4th and 15 at the opponent's 38, quarter 4, trailing by 5 | field goal (98%) | try for a first down | 5.1 |
| 2025_04_JAX_SF:2283 | between | 4th and 5 at the opponent's 5, quarter 2, trailing by 11 | field goal (60%) | try for a first down | 3.5 |
| 2025_21_NE_DEN:1894 | between | 4th and 2 at their own 18, quarter 2, tied | try for a first down (94%) | punt | 3.3 |
| 2025_05_SF_LA:4416 | between | 4th and 3 at the opponent's 43, quarter 4, trailing by 3 | try for a first down (94%) | field goal | 3.2 |
| 2025_02_SF_NO:3072 | between | 4th and 2 at the opponent's 28, quarter 3, leading by 2 | field goal (55%) | try for a first down | 2.6 |
| 2025_10_ATL_IND:2197 | between | 4th and 5 at the opponent's 25, quarter 3, leading by 1 | field goal (81%) | try for a first down | 2.6 |

**Table 6** gives the time, memory, energy and cost of the two runs. Both ran on a Colab L4 at 2.73 compute units an hour, typed from Colab's page, and 0.10 USD a unit. Card energy comes from the card's power read every second; CodeCarbon's card figures agreed within 0.8% in every part of both runs. The machine figures add CodeCarbon's estimates for the processor and memory. Carbon uses 384 g of CO2-equivalent per kWh.

| Measure | Trial run | Full run |
|---|---|---|
| Time, start to finish | 12.5 minutes | 39.8 minutes |
| Training steps (32 plays each) | 20 | 170 (two passes) |
| Training time | 355 seconds | 1,326 seconds |
| Seconds per step after the first | 6.12 | 6.23 |
| First step (one-time start-up) | 191 seconds | 184 seconds |
| Calibration | none | 42 seconds |
| Decisions scored | 256 (50 plays) | 3,198 (651 plays) |
| Scoring time | 71 seconds | 750 seconds |
| Seconds per decision, median | 0.24 | 0.23 |
| Card memory, peak | 6.3 GB of 23 GB | 6.3 GB of 23 GB |
| Card energy, training | 4.86 Wh | 24.44 Wh |
| Card energy, scoring | 1.09 Wh | 12.66 Wh |
| Machine energy per decision | 0.0062 Wh | 0.0056 Wh |
| Carbon per decision, machine | 0.0024 g | 0.0021 g |
| Compute units | 0.57 | 1.81 |
| USD | 0.06 | 0.18 |
| USD per 1,000 decisions, scoring time only | 0.021 | 0.018 |

Batch 1 used 2.38 of its 15 compute units. The saved model (the LoRA adapters and the decision head) takes 205 megabytes in Google Drive.

## Next step

Run the same model on Condition A's inputs, the game state alone, as the first run of batch 2. It costs about 2 compute units, and it shows whether the model's lead over the heuristic rules comes from reading nfl4th's two probabilities.
