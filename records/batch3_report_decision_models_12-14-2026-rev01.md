# Batch 3: does our own build match Unsloth's decision model?

Claude wrote this on 14 December 2026 for Joseph Catanzarite (batch 3 of request 186). Batches 1 and 2 trained Unsloth's decision model, which adds a head of 32 million weights to Qwen3.5-4B. Batch 3 built a decision model ourselves with the Hugging Face libraries and no Unsloth code. It asked whether our build matches Unsloth's, and how much the model knows before any training.

Batch 3 ran three designs on Condition B's inputs, on a Colab L4:

1. **The letter design** lists the actions as A, B and C and reads the model's own probability for each letter. LoRA then trains it. LoRA adds small trainable matrices to the model's layers and leaves the downloaded weights unchanged.
2. **The frozen model with a one-layer head** stays as downloaded. One pass records 2,560 numbers per play: the model's internal numbers at the prompt's last word piece. A single layer of 7,683 weights learns to turn them into a score for each action.
3. **The untrained letter design** is the letter design before any training.

The full run went from 09:04 to 10:58 UTC, in the run folder `full_12-14-2026_090419UTC`, with the notebook at commit a7f2af0. Pull request 4 of the decision-model-experiments repository holds the code. Unsloth's three models come from batches 1 and 2.

## Findings

1. **Our build matches Unsloth's.** Averaged over three seeds each, the letter design gave up 0.196 points per play and Unsloth's model 0.194. On the 651 held-out plays of 2025, the gap is 0.002 points. Redrawing whole games gives it a 95% range of −0.028 to +0.033. The plan's test was a gap under about 0.03, so Unsloth's 32-million-weight head adds nothing we can measure.
2. **The frozen model with a one-layer head does as well as both.** It gave up 0.177 points per play. That is 0.016 fewer than Unsloth's model, with a range of −0.078 to +0.028. It is 0.018 fewer than the letter design, with a range of −0.066 to +0.024. Training 30.5 million LoRA weights gave no measurable gain over one fitted layer.
3. **Without training, the letter design chooses badly.** It chose "Try for a first down", letter C, on all 651 plays. It gave its choice 85.8% on average, but chose nfl4th's best only 42.1% of the time. It gave up 1.615 points per play, the same as always trying for a first down. Finding 2 shows that the untrained model's internal numbers hold what the letters do not show.
4. **The letter design's seeds spread more than Unsloth's.** A seed fixes training's random choices. The letter design's three seeds gave 0.163, 0.201 and 0.223 points per play, and Unsloth's gave 0.177, 0.200 and 0.203. A t-interval treats each model's score as one sample. Counting the seeds' spread, it widens the letter-minus-Unsloth range to −0.061 to +0.065.
5. **The frozen model has no training luck.** Its seed only splits the training games for the choice of shrinkage strength, and all three splits chose 0.01. The final fit has no random part, so the three seeds gave one identical model. Counting the other design's seed spread, its gap to Unsloth's runs from −0.051 to +0.019. Its gap to the letter design runs from −0.093 to +0.057.
6. **All three trained designs beat the heuristic rules and the coaches.** They gave up 0.099 to 0.117 points per play fewer than the rules, and no range reaches zero. On the 614 plays with a coach action, they gave up 0.167 to 0.184 fewer than the coaches.
7. **The frozen model does best on the clear plays and slightly worse on the close ones.** On the 89 clear plays, it gave up 0.37 points per play, against 0.55 for Unsloth's model and 0.56 for the letter design. On the 342 close plays, it gave up 0.17, against 0.15 and 0.14. Its gap to the letter design on close plays is +0.026, with a range of −0.002 to +0.053.
8. **The letter design is the best calibrated, and the frozen model is slightly too sure.** A model is calibrated when it chooses nfl4th's best as often as its probability says. Pooling the seeds, the letter design said 85.6% and chose nfl4th's best 86.5% of the time. The frozen model said 88.6% and chose it 85.9% of the time. That gap's range, −4.7 to −0.7 points, does not reach zero.
9. **The frozen model trains on about a ninth of the energy.** Recording the 2,704 training plays' numbers took 172 seconds and 3.4 Wh at the card. Fitting each layer then took 35 to 36 seconds and 0.33 to 0.34 Wh. One letter-design model trained for 29.5 minutes on 34.8 to 34.9 Wh, and one Unsloth model for 19.5 minutes on 23.3 Wh.
10. **Our build decides more slowly than Unsloth's.** With the letter design, one decision took 0.39 seconds and 0.0056 Wh at the card. With Unsloth's, it took 0.23 seconds and 0.0040 Wh. The frozen model took 0.34 seconds and 0.0048 Wh, because each decision runs the untrained model once.
11. **Cost:** batch 3 used 5.56 of its 16 compute units, or 0.56 USD. That includes about 0.11 units for a failed first trial.

## What these results do not show

1. **nfl4th trains and scores every design.** All three trained designs learn nfl4th's best actions, and nfl4th also scores them.
2. **The held-out plays come from the training season.** They are 2025 games kept out of training. The 449 test plays of 2026 stay untouched until stage 4.
3. **The ranges in Tables 3 to 5 leave out training luck.** They redraw games and hold each trained model fixed. Findings 4 and 5 give the ranges that count the seeds' spread too.
4. **The frozen model's score rests on one set of choices.** It reads one position, the prompt's last word piece, and uses one layer. Shrinkage pulls the layer's weights toward zero, so the layer cannot fit noise. The trial's 200 plays chose 1.0, the top of the first range, so Claude widened the range to 1,000 before the full run. With 2,704 plays, all three seeds chose 0.01. Other choices may do better or worse.
5. **Batch 3 ran Condition B only.** No design in our build has read Condition A's inputs, the game state alone.
6. **The speed comparison is not like for like.** Unsloth runs its own fast code. Our build found no fast code for Qwen3.5's linear-attention layers, a likely cause of the gap that remains unconfirmed. The letter design also scored with its LoRA weights kept separate from the model. Merging them in may save the 0.05 seconds per decision between the letter design and the untrained model.
7. **The first trial failed.** The notebook pinned torchao 0.18.0, which needs a newer torch than 2.8.0. The model's loading stopped after 2.4 minutes. The notebook now removes torchao and checks its imports before the 9 GB download.

## How to read the plots

1. **The points plot:** each dot is one trained model, labelled with its seed. Its height is the points it gave up per play on the 651 held-out plays; lower is better. The black bar is the mean of a design's models. The dashed lines are the heuristic rules and the coaches. The frozen model's three dots sit at one height, because its three seeds gave one model.
2. **The calibration plot:** each dot is a group of plays. Its place across shows the models' mean probability for their choices, and its height shows how often those choices were nfl4th's best.
3. A dot on the dashed diagonal means the models chose nfl4th's best as often as they said. The bar through a dot is the 95% range when whole games are redrawn. A hollow dot comes from fewer than 5 games and has no range.
4. Each of the first three panels pools a design's three models, so every play appears three times. The counts in the strip below are plays times seeds. The untrained panel holds one model.

![Each model's points given up per play, by design, with the heuristic rules and the coaches as dashed lines](batch3_points_12-14-2026-rev01.png)

![The models' probability for their choices against how often those choices were nfl4th's best, for the four designs](batch3_calibration_12-14-2026-rev01.png)

## Tables

**Table 1** gives each model's points given up on the 651 held-out plays. A play is close when the best action leads the next by under 2 points, and clear when it leads by 5 or more. The held-out plays hold 342 close plays, 220 in between and 89 clear.

| Model | Points given up | Close | Between | Clear | Best action chosen |
|---|---|---|---|---|---|
| Unsloth's, seed 3407 (batch 1) | 0.177 | 0.14 | 0.10 | 0.51 | 87.4% |
| Unsloth's, seed 3408 (batch 2) | 0.200 | 0.14 | 0.15 | 0.57 | 86.5% |
| Unsloth's, seed 3409 (batch 2) | 0.203 | 0.16 | 0.12 | 0.57 | 85.9% |
| Letter design, seed 3407 | 0.163 | 0.13 | 0.14 | 0.37 | 86.9% |
| Letter design, seed 3408 | 0.201 | 0.14 | 0.11 | 0.68 | 87.2% |
| Letter design, seed 3409 | 0.223 | 0.16 | 0.15 | 0.64 | 85.4% |
| Frozen model, seeds 3407 to 3409 (one model) | 0.177 | 0.17 | 0.11 | 0.37 | 85.9% |
| Letter design, untrained | 1.615 | 0.52 | 2.09 | 4.66 | 42.1% |

**Table 2** gives each design's score, the mean over its models play by play, beside the other ways of choosing. The coaches' row leaves out the 37 plays with no coach action.

| Way of choosing | Plays | Points given up | Close | Between | Clear | Best action chosen |
|---|---|---|---|---|---|---|
| Unsloth's model, three seeds | 651 | 0.194 | 0.15 | 0.12 | 0.55 | 86.6% |
| Letter design, three seeds | 651 | 0.196 | 0.14 | 0.13 | 0.56 | 86.5% |
| Frozen model with a one-layer head | 651 | 0.177 | 0.17 | 0.11 | 0.37 | 85.9% |
| Letter design, untrained | 651 | 1.615 | 0.52 | 2.09 | 4.66 | 42.1% |
| The heuristic rules | 651 | 0.294 | 0.22 | 0.18 | 0.87 | 81.6% |
| The coaches' actions | 614 | 0.367 | 0.31 | 0.48 | 0.29 | 74.3% |
| Always trying for a first down | 651 | 1.615 | 0.52 | 2.09 | 4.66 | 42.1% |

**Table 3** gives the paired differences between designs on the same plays. A negative difference means the first design gave up fewer points. The range comes from redrawing the games 10,000 times. The last column is the share of redraws below zero; a redraw in which both designs chose alike on every play gives exactly zero.

| Difference | Plays | Difference | 95% range | Redraws below zero |
|---|---|---|---|---|
| Letter design minus Unsloth's, all plays | 651 | +0.002 | −0.028 to +0.033 | 45.1% |
| Letter design minus Unsloth's, close | 342 | −0.007 | −0.022 to +0.008 | 81.5% |
| Letter design minus Unsloth's, between | 220 | +0.011 | −0.020 to +0.044 | 26.5% |
| Letter design minus Unsloth's, clear | 89 | +0.014 | −0.176 to +0.217 | 43.3% |
| Frozen model minus Unsloth's, all plays | 651 | −0.016 | −0.078 to +0.028 | 69.4% |
| Frozen model minus Unsloth's, close | 342 | +0.019 | −0.014 to +0.051 | 12.1% |
| Frozen model minus Unsloth's, between | 220 | −0.007 | −0.069 to +0.065 | 60.4% |
| Frozen model minus Unsloth's, clear | 89 | −0.175 | −0.607 to +0.058 | 63.1% |
| Frozen model minus letter design, all plays | 651 | −0.018 | −0.066 to +0.024 | 78.3% |
| Frozen model minus letter design, close | 342 | +0.026 | −0.002 to +0.053 | 3.6% |
| Frozen model minus letter design, between | 220 | −0.018 | −0.089 to +0.056 | 69.6% |
| Frozen model minus letter design, clear | 89 | −0.190 | −0.516 to +0.053 | 91.3% |
| Untrained minus trained letter design, all plays | 651 | +1.419 | +1.225 to +1.608 | 0.0% |

**Table 4** compares each trained design with the heuristic rules and the coaches, all plays.

| Difference | Plays | Difference | 95% range | Redraws below zero |
|---|---|---|---|---|
| Unsloth's minus the heuristic rules | 651 | −0.101 | −0.222 to −0.002 | 97.8% |
| Letter design minus the heuristic rules | 651 | −0.099 | −0.213 to −0.002 | 97.7% |
| Frozen model minus the heuristic rules | 651 | −0.117 | −0.249 to −0.005 | 98.2% |
| Unsloth's minus the coaches' actions | 614 | −0.172 | −0.261 to −0.078 | 100.0% |
| Letter design minus the coaches' actions | 614 | −0.167 | −0.255 to −0.076 | 100.0% |
| Frozen model minus the coaches' actions | 614 | −0.184 | −0.259 to −0.106 | 100.0% |

**Table 5** checks the calibration of the raw probabilities, with each design's three models pooled: 1,953 play-model pairs from 57 games. The untrained row holds 651 plays from one model. The Brier score is the mean squared gap between the model's probability and what happened, 1 or 0; lower is better.

| Design | Models said | Chose nfl4th's best | Difference, 95% range | Calibration error | Brier score |
|---|---|---|---|---|---|
| Unsloth's | 86.0% | 86.6% | −1.4 to +2.4 points | 2.5 points | 0.099 |
| Letter design | 85.6% | 86.5% | −1.0 to +2.7 points | 1.6 points | 0.095 |
| Frozen model | 88.6% | 85.9% | −4.7 to −0.7 points | 4.4 points | 0.097 |
| Untrained | 85.8% | 42.1% | −47.5 to −39.7 points | 43.7 points | 0.429 |

**Table 6** gives the time, energy and cost of each run in the full run. The run used a Colab L4 at 2.73 compute units an hour and 0.10 USD a unit. Card energy comes from the card's power read every second.

| Run | Whole run, minutes | Training, seconds | Seconds per step | Card energy, training | Card energy, scoring | Compute units |
|---|---|---|---|---|---|---|
| Untrained, with the recording pass | 6.8 | 172 (recording) | — | 3.4 Wh (recording) | 3.1 Wh | 0.31 |
| Letter design, seed 3407 | 33.9 | 1,768 | 10.40 | 34.8 Wh | 3.7 Wh | 1.54 |
| Letter design, seed 3408 | 34.1 | 1,772 | 10.43 | 34.9 Wh | 3.7 Wh | 1.55 |
| Letter design, seed 3409 | 34.0 | 1,772 | 10.43 | 34.9 Wh | 3.7 Wh | 1.55 |
| Frozen model, seed 3407 | 0.6 | 36 | — | 0.34 Wh | under 0.001 Wh | 0.03 |
| Frozen model, seed 3408 | 0.6 | 35 | — | 0.33 Wh | under 0.001 Wh | 0.03 |
| Frozen model, seed 3409 | 0.6 | 36 | — | 0.33 Wh | under 0.001 Wh | 0.03 |

In batch 2, each Unsloth model with Condition B's inputs trained in 1,169 seconds at 6.38 seconds per step. It used 23.3 Wh at the card for training and 1.05 compute units in all. The letter design's steps take 1.6 times as long.

**Table 7** gives the cost of one decision. The frozen model's row is the untrained model's pass, since its layer adds under a thousandth of a second. CodeCarbon's machine figure adds its estimates for the processor and memory. CO2-equivalent uses 384 g per kWh, applied to the machine figure.

| Design | Seconds per decision | Card energy | Machine energy | CO2-equivalent | USD per 1,000 decisions |
|---|---|---|---|---|---|
| Unsloth's (batch 2) | 0.23 | 0.0040 Wh | 0.0056 Wh | 0.0022 g | 0.017 |
| Letter design | 0.39 to 0.40 | 0.0056 to 0.0057 Wh | 0.0084 to 0.0085 Wh | 0.0032 to 0.0033 g | 0.030 |
| Frozen model | 0.34 | 0.0048 Wh | 0.0072 Wh | 0.0028 g | 0.026 |

**Checks:**

1. Reading the model's scores at the last word piece only matched the full computation exactly.
2. Reading a play in a batch of 8 or alone differed by at most 0.25 logits before training and 0.125 after. The limit is 0.5. A logit is the model's raw score before it becomes a probability.
3. Each letter-design model's training loss fell from 1.2 to 1.3 over the first 10 steps to 0.27 to 0.38 over the last 10.
4. CodeCarbon's card figures agreed with the card's own readings within 0.6%, for every part long enough to measure.
5. Every run started with at most 18 MB of the card in use. The letter design peaked at 9.3 GB of the card's 23 GB, against 6.2 GB for Unsloth's model.

**Table 8** gives batch 3's runs in all.

| Run | Time | Compute units | USD |
|---|---|---|---|
| First trial, failed | 2.4 minutes | about 0.11 (estimated) | 0.01 |
| Trial | 6.2 minutes | 0.28 | 0.03 |
| Full run, seven runs | 113.6 minutes | 5.17 | 0.52 |
| **Batch 3 in all** | **2.0 hours** | **5.56 of the 16-unit cap** | **0.56** |

Batches 1 to 3 together used 15.06 of the project's 200 compute units. Each saved LoRA model takes 122 MB of Google Drive, so batch 3's three take 366 MB. Each frozen-model layer takes 0.3 MB, and the recorded numbers of all 3,355 plays take 34 MB.

## Next step

Plan batch 4 around the frozen model, because it costs little and has no training luck. It would run the frozen model on Condition A's inputs, and on Qwen3.5-0.8B and Qwen3.5-9B beside the 4B model. Each new model needs one recording pass over the 3,355 plays and seconds of fitting. The two new models need your approval to download.
