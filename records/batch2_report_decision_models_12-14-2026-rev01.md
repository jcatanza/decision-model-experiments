# Batch 2: how much of the model's lead comes from nfl4th's numbers?

Claude wrote this on 14 December 2026 for Joseph Catanzarite (batch 2 of request 179). Batch 1's model read nfl4th's chance of a first down and of a good field goal, and the heuristic rules did not. Batch 2 trained the same model on Condition A's inputs, the game state alone, to see how much of its lead those two numbers explain.

Batch 2 trained five models on a Colab L4: three on Condition A and two more on Condition B. Each Condition B model used a seed batch 1 had not used. They ran from 02:26 to 04:22 UTC, in the run folder `full_12-14-2026_022641UTC`. Pull request 3 of the decision-model-experiments repository holds the code, at commit 91a7a1d.

## Findings

1. **The two numbers help, by about 0.05 points per play.** Averaged over three models each, Condition A gave up 0.249 points per play and Condition B 0.194. On the 651 held-out plays of 2025, the gap is 0.055 points. Redrawing whole games gives it a 95% range of 0.013 to 0.104. That range treats the six trained models as fixed.
2. **Training luck is larger than the gap.** A seed fixes training's random choices. Condition A's three seeds gave 0.182, 0.280 and 0.284 points per play, and Condition B's gave 0.177, 0.200 and 0.203. A t-interval treats each model's score as one sample, and it widens the gap's 95% range to −0.08 to +0.19. Three seeds per condition cannot settle the gap.
3. **Without the numbers, the lead over the rules is uncertain.** Condition A's models gave up 0.045 points fewer than the heuristic rules. Their range runs from 0.166 fewer to 0.058 more. Condition B's gave up 0.101 fewer, with a range of 0.222 to 0.002 fewer. So about half of Condition B's lead over the rules comes from nfl4th's two numbers.
4. **Both conditions beat the coaches.** On the 614 plays with a coach action, Condition A gave up 0.110 points fewer than the coaches. Condition B gave up 0.172 fewer, and neither range reaches zero.
5. **The seeds differ most on the clear plays.** The 89 clear plays are those where the best action leads the next by 5 points or more. On them, Condition A's seeds gave up 0.93, 0.74 and 0.37 points per play. Condition B's gave up 0.51, 0.57 and 0.57. The seeds chose the same action on 88% of plays in Condition A and on 90% in Condition B.
6. **Both conditions are well calibrated.** Pooling the seeds, Condition A's models gave their choices 85.1% on average and chose nfl4th's best 85.3% of the time. Condition B's said 86.0% and chose it 86.6% of the time. Their calibration errors are 1.5 and 2.5 points.
7. **Cost:** batch 2 used 7.12 of its 12 compute units, or 0.71 USD. That includes 1.30 units for a failed first attempt. Each model took 21 to 24 minutes and about 1 compute unit. One decision took 0.23 seconds and 0.0040 to 0.0041 Wh at the card.

## What these results do not show

1. **The ranges in Tables 2 and 3 leave out training luck:** they redraw games and hold each trained model fixed. Finding 2 gives the range that counts the seeds' spread too.
2. **nfl4th trains and scores both conditions:** even Condition A's models learn nfl4th's best actions, and nfl4th also scores them.
3. **The held-out plays come from the training season:** they are 2025 games kept out of training. The 449 test plays of 2026 stay untouched until stage 4.
4. **Batch 1's model ran differently:** the Condition B model with seed 3407 scored every order of each play, not one. Unsloth sorts the actions by name, so every order gave the model one prompt and the same choice.
5. **The first full run failed:** the rate typed into the notebook went into a check line, which switched the check off. The first model trained and scored for 28 minutes, then failed while working out its cost, before it saved its work. The notebook now takes the rate in a form box and saves each model's work first.

## How to read the plots

1. **The points plot:** each dot is one trained model, labelled with its seed. Its height is the points it gave up per play on the 651 held-out plays; lower is better. The black bar is the mean of a condition's three models. The dashed lines are the heuristic rules and the coaches.
2. **The calibration plot:** each dot is a group of plays. Its place across shows the models' mean probability for their choices, and its height shows how often those choices were nfl4th's best.
3. A dot on the dashed diagonal means the models chose nfl4th's best as often as they said. The bar through a dot is the 95% range when whole games are redrawn.
4. Each panel pools a condition's three models, so every play appears three times. The counts in the strip below are plays times seeds.

![Each model's points given up per play, by condition, with the heuristic rules and the coaches as dashed lines](batch2_points_12-14-2026-rev01.png)

![The models' probability for their choices against how often those choices were nfl4th's best, Condition A and Condition B, seeds pooled](batch2_calibration_12-14-2026-rev01.png)

## Tables

**Table 1** gives each trained model's points given up on the 651 held-out plays. A play is close when the best action leads the next by under 2 points, and clear when it leads by 5 or more. The held-out plays hold 342 close plays, 220 in between and 89 clear. The Condition B model with seed 3407 is batch 1's.

| Model | Points given up | Close | Between | Clear | Best action chosen |
|---|---|---|---|---|---|
| Condition A, seed 3407 | 0.280 | 0.18 | 0.18 | 0.93 | 84.6% |
| Condition A, seed 3408 | 0.284 | 0.22 | 0.19 | 0.74 | 85.1% |
| Condition A, seed 3409 | 0.182 | 0.16 | 0.14 | 0.37 | 86.2% |
| Condition B, seed 3407 (batch 1) | 0.177 | 0.14 | 0.10 | 0.51 | 87.4% |
| Condition B, seed 3408 | 0.200 | 0.14 | 0.15 | 0.57 | 86.5% |
| Condition B, seed 3409 | 0.203 | 0.16 | 0.12 | 0.57 | 85.9% |

**Table 2** gives each condition's score, the mean over its three models play by play, beside the other ways of choosing. The coaches' row leaves out the 37 plays with no coach action.

| Way of choosing | Plays | Points given up | Close | Between | Clear | Best action chosen |
|---|---|---|---|---|---|---|
| Condition A, three models | 651 | 0.249 | 0.19 | 0.17 | 0.68 | 85.3% |
| Condition B, three models | 651 | 0.194 | 0.15 | 0.12 | 0.55 | 86.6% |
| The heuristic rules | 651 | 0.294 | 0.22 | 0.18 | 0.87 | 81.6% |
| The coaches' actions | 614 | 0.367 | 0.31 | 0.48 | 0.29 | 74.3% |
| Always trying for a first down | 651 | 1.615 | 0.52 | 2.09 | 4.66 | 42.1% |

**Table 3** gives paired differences on the plays both ways score. A negative difference means the first way gave up fewer points. The range comes from redrawing the games 10,000 times; the last column is the share of redraws below zero.

| Difference | Plays | Difference | 95% range | Redraws below zero |
|---|---|---|---|---|
| Condition A minus Condition B, all plays | 651 | +0.055 | +0.013 to +0.104 | 0.4% |
| Condition A minus Condition B, close | 342 | +0.037 | +0.011 to +0.066 | 0.2% |
| Condition A minus Condition B, between | 220 | +0.052 | −0.005 to +0.115 | 3.9% |
| Condition A minus Condition B, clear | 89 | +0.132 | −0.119 to +0.473 | 17.2% |
| Condition A minus the heuristic rules | 651 | −0.045 | −0.166 to +0.058 | 77.9% |
| Condition B minus the heuristic rules | 651 | −0.101 | −0.222 to −0.002 | 97.8% |
| Condition A minus the coaches' actions | 614 | −0.110 | −0.200 to −0.019 | 99.1% |
| Condition B minus the coaches' actions | 614 | −0.172 | −0.261 to −0.078 | 100.0% |
| Condition A minus always trying for a first down | 651 | −1.366 | −1.552 to −1.176 | 100.0% |
| Condition B minus always trying for a first down | 651 | −1.421 | −1.616 to −1.223 | 100.0% |

**Table 4** checks the calibration of the raw probabilities, with each condition's three models pooled (1,953 play-model pairs from 57 games).

| Condition | Models said | Chose nfl4th's best | Difference, 95% range | Calibration error | Brier score |
|---|---|---|---|---|---|
| A | 85.1% | 85.3% | −1.5 to +1.9 points | 1.5 points | 0.105 |
| B | 86.0% | 86.6% | −1.4 to +2.4 points | 2.5 points | 0.099 |

**Table 5** gives the time, energy and cost of each model in the full run. The run used a Colab L4 at 2.73 compute units an hour and 0.10 USD a unit. The first model's training includes a one-time start-up of 181 seconds. Card energy comes from the card's power read every second; CodeCarbon's card figures agreed within 0.4% for every model.

| Model | Whole model, minutes | Training, seconds | Seconds per step after the first | Card energy, training | Card energy, scoring | Compute units |
|---|---|---|---|---|---|---|
| Condition A, seed 3407 | 23.7 | 1,204 | 5.58 | 22.0 Wh | 2.66 Wh | 1.08 |
| Condition A, seed 3408 | 20.7 | 1,028 | 5.61 | 20.5 Wh | 2.61 Wh | 0.94 |
| Condition A, seed 3409 | 20.7 | 1,029 | 5.61 | 20.5 Wh | 2.61 Wh | 0.94 |
| Condition B, seed 3408 | 23.1 | 1,169 | 6.38 | 23.3 Wh | 2.63 Wh | 1.05 |
| Condition B, seed 3409 | 23.1 | 1,169 | 6.38 | 23.3 Wh | 2.64 Wh | 1.05 |

Condition A's steps are faster because its prompts are shorter, 234 tokens against 268. Each model scored 651 decisions in 150 to 158 seconds, or 0.23 seconds per decision. One decision used 0.0040 to 0.0041 Wh at the card. Counting the processor and memory too, CodeCarbon puts one decision at 0.0056 to 0.0057 Wh. At 384 g per kWh, that is 0.0021 to 0.0022 g of CO2-equivalent. Every model started with at most 40 MB of the card in use and peaked at 6.2 GB of its 23 GB.

**Table 6** gives batch 2's runs in all.

| Run | Time | Compute units | USD |
|---|---|---|---|
| Trial, two 10-step models | 12.4 minutes | 0.56 | 0.06 |
| First full run, failed | 28.5 minutes | 1.30 (estimated; it recorded no rate) | 0.13 |
| Full run, five models | 115.6 minutes | 5.26 | 0.53 |
| **Batch 2 in all** | **2.6 hours** | **7.12 of the 12-unit cap** | **0.71** |

Batches 1 and 2 together used 9.50 of the project's 200 compute units. Each saved model takes 205 MB of Google Drive, so batch 2's five take about 1 GB.

## Next step

Plan batch 3: our own build of the decision model with the Hugging Face libraries. Our own build lets us choose the head, the loss and the calibration. Each design in it should train three seeds, since one seed can move the score by 0.1 points.
