# Batch 4: what the frozen model knows, at three sizes, eight layers and two conditions

Claude wrote this report on 15 December 2026 (UTC) for Joseph Catanzarite. Batch 4 asked three questions. Does the frozen model still choose well without nfl4th's two estimates? Does the model's size matter? Which layer's numbers should the head read?

The full run recorded Qwen3.5 at 0.8, 4 and 9 billion weights on Colab's L4 card. It ran from 03:18:16 to 03:50:13 UTC on 15 December 2026 and finished with status "ok". Google Drive holds its records in `batch4/full_12-15-2026_031816UTC`. The laptop then fitted 48 heads from the saved numbers.

The report uses these terms:

1. The *frozen model* keeps its downloaded weights. No model trained in batch 4.
2. A *head* is one small layer. It reads the model's internal numbers at one layer and gives each action a score.
3. *Condition A* gives the model the game state alone. *Condition B* adds nfl4th's two estimates: the chances of making the first down and of making the field goal.
4. *Points given up* is the win probability, in percentage points, that a choice gives up against nfl4th's best action. Each figure is a mean over the 651 held-out plays of 2025, unless a table says otherwise. Lower is better.
5. A *95% range* comes from 10,000 bootstrap samples. Each sample redraws the 57 held-out games with replacement and recomputes the mean.

## Findings

1. **The check against batch 3 missed its limit, and the plan says to stop and ask.** The run's own head on the 4B model's last layer, in Condition B, gave up 0.157 points per play. Batch 3's frozen model gave up 0.177. The plan's limit for this gap is 0.005 points per play; the gap is 0.020. The plan's section 8 stops the batch at such a miss until Joseph decides.
2. **The miss comes from how the held-out plays were read.** Batch 3 read its training plays in groups of 8 and its held-out plays one at a time. Batch 4 read every play in groups of 8. The two sets of numbers agree exactly on 2,627 of the 2,704 training plays. They differ on all 651 held-out plays and on 77 training plays, by at most 1.29 in any hidden number. Fitted on batch 3's own numbers, the laptop gives 0.1774 points per play, so the laptop's fitting reproduces batch 3.
3. **Crossing the two readings moves the score by 0.02 to 0.03 points per play.** Trained on batch 4's numbers, a head gives up 0.184 on batch 3's held-out numbers and 0.157 on batch 4's. Trained on batch 3's numbers, it gives up 0.177 and 0.155. One comparison cannot say whether the gap is systematic or chance. Play by play, batch 4's head gives up 0.020 fewer than batch 3's, with a range of −0.058 to +0.011.
4. **The best head is the 4B model's layer 24 in Condition B.** It gave up 0.155 points per play, with a 95% range of 0.111 to 0.201. That is 0.023 fewer than batch 3's frozen model, with a range of −0.063 to +0.012.
5. **Without nfl4th's estimates, the 4B model gives up 0.045 more points per play.** Its range, +0.004 to +0.089, excludes zero. The 0.8B model gives up 0.100 more, with a range of −0.010 to +0.232. The 9B model gives up 0.006 fewer, with a range of −0.064 to +0.048.
6. **The 0.8B model chooses worse than the 4B, and the 9B chooses no better.** In Condition A, the 0.8B model gives up 0.118 more points per play than the 4B (range +0.015 to +0.240). In Condition B it gives up 0.064 more (+0.006 to +0.137). In Condition A, the 9B gives up 0.004 fewer than the 4B (−0.071 to +0.071). In Condition B it gives up 0.047 more (−0.010 to +0.119).
7. **Middle and late layers choose about as well as the last layer.** In the 4B and 9B models, heads at layers 12 to 32 gave up 0.152 to 0.211 points per play. The heads at layers 4 and 8 gave up 0.223 to 0.330. The cross-check did not always pick the layer that scored best on the held-out plays. In the 9B model's Condition A, it chose layer 20 (0.196), and layer 32 scored 0.152.
8. **The 4B model's heads beat the heuristic rules; the others probably do too.** The rules gave up 0.294 points per play. The 4B heads gave up 0.094 fewer in Condition A and 0.140 fewer in Condition B. Neither range reaches above zero. Three more heads gave up 0.076 to 0.099 fewer than the rules, but their ranges reach above zero. The 0.8B model in Condition A gave up 0.024 more.
9. **Five of the six best heads beat the coaches.** On the 614 plays with a coach action, the coaches gave up 0.367 points per play. Five heads gave up 0.141 to 0.208 fewer, and no range reaches zero. The 0.8B model in Condition A gave up 0.034 fewer, with a range of −0.164 to +0.117.
10. **Untrained, each model chose the same letter on every play.** The 0.8B model chose letter A, "Field goal", on all 3,355 plays in both conditions. It gave up 5.21 points per play on the held-out plays. The 4B and 9B models chose letter C, "Try for a first down", every time. That matches always trying for a first down: 1.615 points per play.
11. **One decision on the 4B model cost what batch 3's did.** One at a time, a Condition B decision took 0.338 seconds and 18.3 joules at the card, by the power trace. Batch 3's frozen model took 0.343 seconds and 17.1 joules. The 0.8B model took 0.238 seconds and 9.3 joules, about half the card energy. The 9B model took 0.337 seconds and 21.5 joules.
12. **In groups of 8, the cost per decision follows the model's size.** Over Condition B's whole recording phase, a decision took 0.034 seconds on the 0.8B, 0.065 on the 4B and 0.094 on the 9B. Batch 3's 4B model took 0.063 seconds.
13. **The full run cost 1.43 compute units, or 0.14 USD.** Joseph's balance fell from 559.38 to 557.95. The trial's central prediction was 1.47 units billed. Batch 4 has now spent 5.63 of its 9 units.
14. **The Colab notebook's own clock ran 2.5% over the prediction, yet the bill came in under that clock.** The clock counted 1.45 units against a predicted 1.42. Preparing every prompt before each model's reading check took 17 to 18 seconds, against 0.6 in the trial. The bill, 1.43 units, is 0.02 under the clock; in the trial it was 0.05 over.
15. **The laptop fitted the 48 heads in 15.4 minutes.** The fitting used 59.9 minutes of processor time on 4 threads. CodeCarbon estimates 4.84 Wh for the fitting process. A 0.8B head took 8.3 seconds on average, a 4B head 17.8 and a 9B head 30.7.

## How to read the tables and plots

1. **Points given up:** each play's figure is the win probability that the chosen action gives up against nfl4th's best. Every play counts the same in a mean.
2. **Close, between and clear plays:** a play is close when nfl4th's best action leads the next by under 2 points. It is clear when the lead is 5 points or more. The 651 held-out plays hold 342 close plays, 220 in between and 89 clear.
3. **Differences:** each difference compares two ways of choosing on the same plays. A negative difference means the first way gave up fewer points. The last column gives the share of bootstrap samples whose difference falls below zero.
4. **The coaches:** their row uses the 614 held-out plays with a coach action. A difference with the coaches uses the same 614 plays.
5. **The layer plot:** each line is one model and condition. A point's height is the points given up by the head at that layer. A ring marks the layer the cross-check chose. The dashed lines are the heuristic rules and the coaches. The "heuristic rules" label overlaps the 0.8B model's dotted line.
6. **The cost plot:** each point is one model and condition at its chosen layer. The left panel sets its points given up against its card energy per decision, read one at a time. The right panel uses seconds per decision. On the right, three labels overlap near 0.33 seconds: the 4B in Condition A and the 9B in both.

![Points given up by layer, one line per model and condition, with the heuristic rules and the coaches as dashed lines](batch4_points_by_layer_12-15-2026-rev01.png)

![Each model and condition's points given up at its chosen layer, against card energy and seconds per decision read one at a time](batch4_cost_against_quality_12-15-2026-rev01.png)

## Tables

**Table 1** gives each model and condition's chosen layer and its points given up on the 651 held-out plays. The cross-check within the training games chose both the layer and the shrinkage strength. Shrinkage pulls a head's weights toward zero, so the head cannot fit noise.

| Model and condition | Layer chosen | Strength | Points given up | 95% range | Close | Between | Clear | Best action chosen |
|---|---|---|---|---|---|---|---|---|
| 0.8B, Condition A | 24 of 24 | 0.01 | 0.318 | 0.220 to 0.439 | 0.22 | 0.26 | 0.84 | 81.0% |
| 0.8B, Condition B | 24 of 24 | 0.01 | 0.219 | 0.157 to 0.287 | 0.17 | 0.17 | 0.51 | 84.9% |
| 4B, Condition A | 20 of 32 | 0.01 | 0.200 | 0.148 to 0.258 | 0.21 | 0.14 | 0.28 | 83.7% |
| 4B, Condition B | 24 of 32 | 0.01 | 0.155 | 0.111 to 0.201 | 0.15 | 0.14 | 0.22 | 86.9% |
| 9B, Condition A | 20 of 32 | 0.1 | 0.196 | 0.137 to 0.265 | 0.19 | 0.15 | 0.33 | 84.8% |
| 9B, Condition B | 32 of 32 | 0.1 | 0.201 | 0.138 to 0.272 | 0.15 | 0.16 | 0.51 | 85.9% |
| Batch 3's frozen model: 4B, Condition B, layer 32 | 32 of 32 | 0.01 | 0.177 | 0.131 to 0.228 | 0.17 | 0.11 | 0.37 | 85.9% |
| The heuristic rules | | | 0.294 | 0.187 to 0.423 | 0.22 | 0.18 | 0.87 | 81.6% |
| The coaches' actions (614 plays) | | | 0.367 | 0.298 to 0.438 | 0.31 | 0.48 | 0.29 | 74.3% |
| Always trying for a first down | | | 1.615 | | 0.52 | 2.09 | 4.66 | 42.1% |

**Table 2** compares each chosen head with batch 3's frozen model, the heuristic rules and the coaches, play by play.

| Difference | Plays | Difference | 95% range | Bootstrap samples below zero |
|---|---|---|---|---|
| 0.8B, Condition A, minus batch 3's frozen model | 651 | +0.141 | +0.044 to +0.265 | 0.0% |
| 0.8B, Condition B, minus batch 3's frozen model | 651 | +0.041 | −0.015 to +0.111 | 9.4% |
| 4B, Condition A, minus batch 3's frozen model | 651 | +0.023 | −0.027 to +0.069 | 17.3% |
| 4B, Condition B, minus batch 3's frozen model | 651 | −0.023 | −0.063 to +0.012 | 89.5% |
| 9B, Condition A, minus batch 3's frozen model | 651 | +0.018 | −0.048 to +0.093 | 32.4% |
| 9B, Condition B, minus batch 3's frozen model | 651 | +0.024 | −0.026 to +0.090 | 23.5% |
| 0.8B, Condition A, minus the heuristic rules | 651 | +0.024 | −0.065 to +0.104 | 28.0% |
| 0.8B, Condition B, minus the heuristic rules | 651 | −0.076 | −0.222 to +0.058 | 86.0% |
| 4B, Condition A, minus the heuristic rules | 651 | −0.094 | −0.209 to −0.0001 | 97.5% |
| 4B, Condition B, minus the heuristic rules | 651 | −0.140 | −0.265 to −0.036 | 99.8% |
| 9B, Condition A, minus the heuristic rules | 651 | −0.099 | −0.232 to +0.026 | 93.9% |
| 9B, Condition B, minus the heuristic rules | 651 | −0.093 | −0.236 to +0.038 | 91.4% |
| 0.8B, Condition A, minus the coaches' actions | 614 | −0.034 | −0.164 to +0.117 | 70.5% |
| 0.8B, Condition B, minus the coaches' actions | 614 | −0.141 | −0.237 to −0.040 | 99.7% |
| 4B, Condition A, minus the coaches' actions | 614 | −0.160 | −0.246 to −0.072 | 100.0% |
| 4B, Condition B, minus the coaches' actions | 614 | −0.208 | −0.286 to −0.132 | 100.0% |
| 9B, Condition A, minus the coaches' actions | 614 | −0.167 | −0.262 to −0.064 | 99.9% |
| 9B, Condition B, minus the coaches' actions | 614 | −0.161 | −0.264 to −0.054 | 99.8% |

**Table 3** gives the two questions of the plan: the conditions and the sizes. Each row compares chosen heads on the same 651 plays.

| Difference | Plays | Difference | 95% range | Bootstrap samples below zero |
|---|---|---|---|---|
| 0.8B: Condition A minus Condition B | 651 | +0.100 | −0.010 to +0.232 | 3.9% |
| 4B: Condition A minus Condition B | 651 | +0.045 | +0.004 to +0.089 | 1.4% |
| 9B: Condition A minus Condition B | 651 | −0.006 | −0.064 to +0.048 | 56.7% |
| Condition A: 0.8B minus 4B | 651 | +0.118 | +0.015 to +0.240 | 1.2% |
| Condition B: 0.8B minus 4B | 651 | +0.064 | +0.006 to +0.137 | 1.3% |
| Condition A: 9B minus 4B | 651 | −0.004 | −0.071 to +0.071 | 57.3% |
| Condition B: 9B minus 4B | 651 | +0.047 | −0.010 to +0.119 | 6.3% |

**Table 4** gives the points given up by every head on the 651 held-out plays. Each cell reads "layer: points". The 0.8B model has 24 layers and recorded every third. The 4B and 9B models have 32 and recorded every fourth. Bold marks the layer the cross-check chose.

| Model and condition | 1st | 2nd | 3rd | 4th | 5th | 6th | 7th | 8th |
|---|---|---|---|---|---|---|---|---|
| 0.8B, Condition A | 3: 0.336 | 6: 0.280 | 9: 0.286 | 12: 0.314 | 15: 0.295 | 18: 0.355 | 21: 0.296 | 24: **0.318** |
| 0.8B, Condition B | 3: 0.442 | 6: 0.368 | 9: 0.330 | 12: 0.303 | 15: 0.279 | 18: 0.229 | 21: 0.236 | 24: **0.219** |
| 4B, Condition A | 4: 0.310 | 8: 0.235 | 12: 0.187 | 16: 0.166 | 20: **0.200** | 24: 0.200 | 28: 0.183 | 32: 0.205 |
| 4B, Condition B | 4: 0.330 | 8: 0.223 | 12: 0.174 | 16: 0.163 | 20: 0.159 | 24: **0.155** | 28: 0.156 | 32: 0.157 |
| 9B, Condition A | 4: 0.237 | 8: 0.229 | 12: 0.153 | 16: 0.175 | 20: **0.196** | 24: 0.179 | 28: 0.211 | 32: 0.152 |
| 9B, Condition B | 4: 0.262 | 8: 0.227 | 12: 0.178 | 16: 0.181 | 20: 0.178 | 24: 0.181 | 28: 0.184 | 32: **0.201** |

**Table 5** locates the gap to batch 3. Each row fits the same head, the 4B model's last layer in Condition B, on one mix of the two batches' numbers.

| The head trains on | It scores on | Points given up |
|---|---|---|
| Batch 3's numbers: groups of 8 | Batch 3's numbers: one play at a time | 0.177 |
| Batch 3's numbers: groups of 8 | Batch 4's numbers: groups of 8 | 0.155 |
| Batch 4's numbers: groups of 8 | Batch 3's numbers: one play at a time | 0.184 |
| Batch 4's numbers: groups of 8 | Batch 4's numbers: groups of 8 | 0.157 |

Every fit chose a strength of 0.01, as batch 3's three seeds did. Batch 4's head minus batch 3's frozen model, play by play, is −0.020, with a range of −0.058 to +0.011. In 88.0% of the bootstrap samples the difference falls below zero.

**Table 6** gives the cost of one decision. A decision is one call of the model on one play. Card energy comes from the card's power trace, read once a second, as batch 3's did. Over each call's own window, the card's own energy counter reads 0.5% to 2.9% higher than the trace. USD uses 2.73 compute units an hour at 0.10 USD a unit.

| Model and condition | One at a time: seconds | One at a time: card joules | Against batch 3: seconds, energy | Groups of 8: seconds | Groups of 8: card joules | Against batch 3: seconds, energy | USD per 1,000 decisions, one at a time |
|---|---|---|---|---|---|---|---|
| 0.8B, Condition A | 0.235 | 9.1 | 0.69, 0.53 | 0.035 | 1.89 | 0.54, 0.41 | 0.018 |
| 0.8B, Condition B | 0.238 | 9.3 | 0.69, 0.54 | 0.034 | 2.09 | 0.54, 0.46 | 0.018 |
| 4B, Condition A | 0.328 | 16.9 | 0.96, 0.99 | 0.057 | 4.11 | 0.90, 0.90 | 0.025 |
| 4B, Condition B | 0.338 | 18.3 | 0.99, 1.07 | 0.065 | 4.72 | 1.03, 1.03 | 0.026 |
| 9B, Condition A | 0.334 | 19.0 | 0.98, 1.11 | 0.080 | 5.73 | 1.26, 1.25 | 0.025 |
| 9B, Condition B | 0.337 | 21.5 | 0.98, 1.25 | 0.094 | 6.75 | 1.48, 1.47 | 0.026 |
| Batch 3's frozen model: 4B, Condition B | 0.343 | 17.1 | 1, 1 | 0.063 | 4.58 | 1, 1 | 0.026 |

The two kinds of figure span different times, each matched to batch 3's. In groups of 8, a figure is the whole recording phase over its plays, the gaps between calls included. Batch 4 read all 3,355 plays that way, and batch 3 its 2,704 training plays.

One at a time, a figure covers each call's own window. Batch 4 timed 100 held-out plays per model and condition, after 5 warm-up calls. Batch 3 timed its 651 held-out plays, and its scoring phase spent 0.05 seconds outside those calls. A Condition A prompt averaged 124 word pieces and a Condition B prompt 157.

**Table 7** gives the run's checks beside the trial's. The trial ran from 02:22:38 to 02:32:31 UTC on 15 December 2026 and read 100 plays per model and condition.

| Check | Full run | Trial | Limit |
|---|---|---|---|
| Reading check, 0.8B: a play read in the group of 8 against alone, logits | 0.75 | 0.75 | 1.0 |
| Reading check, 4B: the same | 0.25 | 0.25 | 1.0 |
| Reading check, 9B: the same | 0.125 | 0.125 | 1.0 |
| Reading check, each model: scores kept at the last position against every position, logits | 0.0 | 0.0 | 0.5 |
| Largest letter score, 0.8B, 4B and 9B, logits | 21.375, 23.5, 23.75 | the same | none |
| 32-bit proof reading, 0.8B: group against alone, logits | not run | 0.0000458 | 0.01 |
| Calls with an energy counter reading, per model | 1,050 of 1,050 | 136 of 136 | |
| Energy counter against power trace, per model | 0.997 to 1.003 | 0.995 to 1.009 | |
| Power trace: readings, gaps over 1.5 seconds, longest gap | 1,883; 2; 1.84 s | 552; 3; 1.78 s | |
| Plays recorded with three probabilities, per model and condition | 3,355 of 3,355 | 100 of 100 | |
| 9B memory peak: allocated by PyTorch; used, by nvidia-smi | 17.3 GB; 16,924 MiB | 17.3 GB; 17,542 MiB | 23,034 MiB |
| Card: highest power, temperature; lowest clock while busy | 77.8 W, 79 °C; 1,065 MHz | 74.3 W, 81 °C; 975 MHz | 72 W power limit |

A *logit* is the model's raw score for one answer letter, before the scores become probabilities. The 4-bit models do their sums in bfloat16, a 16-bit number format with 8 significant bits. Between 16 and 32 its numbers move in steps of 0.125, so the 0.8B model's 0.75 is six steps. The reading check reads the same 8 plays in the trial and the full run, so the same figures came back to the last digit. The hidden numbers' gaps matched too, at every recorded layer.

**Table 8** gives seconds per model and phase, with the trial's central prediction in brackets.

| Phase | 0.8B | 4B | 9B |
|---|---|---|---|
| Download | 24.9 (17.2) | 54.0 (53.7) | 108.3 (119.7) |
| Idle power | 30.0 (30.0) | 30.0 (30.0) | 30.0 (30.0) |
| Load | 7.4 (5.3) | 6.0 (6.2) | 9.0 (9.3) |
| Reading check | 5.1 (4.9) | 6.8 (7.1) | 7.6 (7.7) |
| Recording, Condition A | 115.9 (116.4) | 191.9 (189.0) | 268.5 (266.6) |
| Recording, Condition B | 115.1 (117.1) | 219.3 (206.8) | 315.8 (311.2) |
| Saving, both conditions | 1.4 (6.0) | 2.9 (8.2) | 4.4 (10.6) |
| Timing one play at a time, Condition A | 25.3 (25.4) | 35.2 (35.7) | 35.8 (35.8) |
| Timing one play at a time, Condition B | 25.6 (26.1) | 36.1 (36.8) | 36.1 (37.1) |
| Between phases | 17.5 (0.9) | 18.3 (0.9) | 18.2 (1.0) |
| **All** | **368.2 (349.2)** | **600.4 (574.6)** | **833.9 (828.9)** |

The setup took 101.3 seconds, and 13.4 seconds followed the last model. The run took 1,917.1 seconds, or 31.95 minutes, against a central prediction of 31.18. The time between phases falls between loading and the reading check. There, the Colab notebook prepares every prompt of both conditions and checks each prompt's answer letters. The trial prepared 200 prompts per model; the full run prepared 6,710.

**Table 9** gives the laptop's fitting. CodeCarbon estimates the processor's and the memory's energy; no meter measured them.

| Measure | Full run's heads | Trial's heads |
|---|---|---|
| Heads | 48 | 48 |
| Training plays per head | 2,704 | 50 |
| Wall time, all heads | 926.5 seconds | 332.6 seconds |
| Processor time, all heads | 3,593.7 seconds | 465.1 seconds |
| Processor threads | 4 | 2 |
| Wall time per head: 0.8B, 4B, 9B | 8.3, 17.8, 30.7 seconds | 2.3 to 28.6 seconds |
| Energy, CodeCarbon estimate | 4.84 Wh: processor 2.31, memory 2.52 | 1.18 Wh |

## Method

1. **Colab recorded the hidden numbers.** The full run loaded each model in 4-bit numbers, at the revision the plan pins. It read all 3,355 plays of 2025 in each condition, in 419 groups of 8 plays and one of 3. At 8 layers it saved the model's hidden numbers at the prompt's last word piece. No model trained, and no model wrote text, so no reply could be invalid.
2. **Colab timed the decisions.** After 5 warm-up calls, each model read 100 held-out plays one at a time in each condition. The clock waited for the card to finish each call. The card's energy counter was read before and after every call.
3. **The laptop fitted the heads.** `decision_model/fit_frozen_heads.py` fitted one head per model, condition and layer: 48 heads. A head gives each action one weight per hidden number, plus an offset. Each head learned from the 2,704 training plays alone.
4. **The training games made every choice.** A 5-fold cross-check within the training games picked each head's shrinkage strength from 8 values, 0.0001 to 1,000. Seed 3407 dealt the games into folds. The head with the lowest cross-check loss gave each model and condition its layer. The cross-check loss is the mean log loss on the plays that each fold held out.
5. **The held-out plays only scored.** The laptop then scored every head on the 651 held-out plays of 2025, but those scores chose nothing. No play of 2026 was read.
6. **The bootstrap samples redraw whole games.** They use seed 20261213, as in batches 2 and 3. A difference's range redraws the games once for both ways of choosing, so each play's pair stays together.
7. **The fitting ran on the laptop's processor alone.** It used at most 4 threads, and no other heavy work ran beside it.
8. **One script computes this report's numbers.** `decision_model/batch4_full_check.py` computes every check, range and ratio from both batches' records and the fitted heads. It writes them to `batch4_report_decision_models_12-15-2026-rev01_results.json` beside this report.

## What these results do not show

1. **The held-out scores depend on how the plays were read.** Batch 4's heads trained and scored on numbers read in groups of 8. A decision in use reads one play at a time, as batch 3's held-out plays did. Table 5 shows a gap of 0.02 to 0.03 points per play between the two readings. Gaps of that size between heads may come from the reading alone.
2. **The 9B model's result may reflect the head, not the model's size.** All 16 of its heads chose a shrinkage strength of 0.1. The 4B model's chosen heads chose 0.01. A 9B head fits 4,096 hidden numbers per action from the same 2,704 plays, 1.6 times the 4B's. Other strengths or another head design may do better.
3. **nfl4th both trains and scores every head.** The heads learn nfl4th's best actions, and nfl4th's win probabilities score them.
4. **The held-out plays come from the training season.** They are 2025 games kept out of training. The 449 plays of 2026, held back for the final scoring, stay untouched.
5. **The ranges leave out the fitting's own spread.** The bootstrap samples redraw only the games and keep each head as fitted. The fitting has no random part apart from the deal of the folds.
6. **The bill and the clock disagree, and the records do not say why.** Colab billed 1.43 units, by the balance, and the Colab notebook's clock counted 1.4538. The balance shows two decimals, so the bill lies between 1.42 and 1.44. The clock therefore exceeds the bill by 0.014 to 0.034 units, or 0.3 to 0.7 minutes. In the trial, the bill exceeded the clock by about 0.05 units. That extra covered the runtime's start, the typed inputs, the Drive flush and the release.
7. **The run ran the code of commit 121c407.** The run's `versions.json` records a SHA-256 fingerprint, a 64-digit checksum, of each of its six modules. All six match that commit's files. This pull request changes one comment in `layer_record.py`, which changes that file's fingerprint but no code.
