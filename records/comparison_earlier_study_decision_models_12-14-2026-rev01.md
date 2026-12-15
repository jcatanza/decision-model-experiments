# Batches 1 and 2 beside the earlier study

Claude wrote this on 14 December 2026 for Joseph Catanzarite (request 185). It sets the six decision models trained in batches 1 and 2 beside the earlier NFL fourth-down study, the EMC2 paper's study. Every figure is the win probability given up per play, in percentage points, against nfl4th's best action; lower is better. Both studies count every play the same.

The two studies scored different plays. The earlier study scored the 449 test plays of 2026. Batches 1 and 2 scored 651 plays of 2025, held out from training. The 449 plays stay untouched until the final test, so this page compares published figures and scores nothing new.

## Findings

1. **With nfl4th's two numbers, our trained model comes close to Claude Opus 5.5.** Our Qwen3.5-4B decision model gave up 0.194 points per play with Condition B's inputs, averaged over three seeds. Claude Opus 5.5 gave up 0.161 with the same inputs on the 449 plays. Gemma 4 26B A4B, the best small model the earlier study prompted, gave up 0.251.
2. **Against the heuristic rules on its own plays, our model's lead equals Opus's.** Our Condition B models gave up 0.101 points fewer than the heuristic rules on the 651 plays. Opus gave up 0.104 fewer than the rules on the 449 plays, and Gemma 4 0.014 fewer.
3. **With the game state alone, Opus keeps its lead and our model loses half of it.** Opus gave up 0.158 with Condition A's inputs, 0.107 below the rules. Our Condition A models gave up 0.249, only 0.045 below the rules, with a range that crosses zero. Opus reads the game state better; our model leans on nfl4th's numbers.
4. **Training makes the difference for small decision models.** The earlier study read letter probabilities from Qwen3.5-4B without training. On the 200 test plays it gave up 2.58 points with Condition A's inputs and 0.67 with Condition B's. Tev1 4B, a ready-made retraining of the same model, gave up 2.57 and 0.75. Ours gave up 0.249 and 0.194 after 17 to 20 minutes of training on one L4.
5. **Our model costs far less to run.** One decision takes 0.23 seconds on a Colab L4, against 6.19 for Opus and 19.64 for Gemma 4. A thousand decisions cost 0.017 USD of card time, against 8.08 USD for Opus and 0.33 for Gemma 4. They use 5.6 to 5.7 Wh, against an estimated 1,118 to 2,231 Wh for Opus and 62 to 68 Wh for Gemma 4.
6. **The gradient-boosted trees remain the strongest.** They gave up 0.074 points per play on the 449 plays with Condition A's inputs and 0.075 with Condition B's. That is 0.19 below the rules, about twice our model's lead.

## Why the figures are not directly comparable

1. **The mix of plays differs.** A play is close when the best action leads the next by under 2 points, and clear when it leads by 5 or more. The 449 plays hold 150 close, 150 between and 149 clear. Our 651 hold 342 close, 220 between and 89 clear, the mix of a real season.
2. **Reweighting by kind does not fix it.** Weighted to the 449 plays' mix, our Condition B gives 0.272 and the rules 0.421. Our 89 clear plays, from 35 games, drive both figures. On them the rules give up 0.87 points per play, against 0.28 on 100 clear plays of 2026.
3. **The heuristic rules came from plays that include our held-out plays.** The earlier study wrote the rules from all 3,355 plays of 2025, and our 651 held-out plays are among them. So the rules' 2025 figure is not an out-of-sample score, as their 2026 figure is.
4. **The seasons differ.** Our models trained on 2,704 plays of 2025, and we scored them on other 2025 games. The earlier study trained its trees on 2025 and scored them on 2026, a harder test.
5. **The scoring differs.** The hosted models wrote replies, scored one value per valid reply. Our models choose by probability, so they cannot give an invalid reply.
6. **The energy figures come from different methods.** The hosted models' energy is EcoLogits' estimate from each model's size. We measured ours: the card's power every second, and CodeCarbon's figure for the processor and memory.
7. **Our cost leaves out training.** Each model's run, with its training, took about 1 compute unit (0.10 USD) once. Its training used 20 to 23 Wh at the card.

## Tables

**Table 1** gives each way of choosing on its own plays. The earlier study's ranges redraw whole games; the Opus figures come from the paper's Figure 3 data, which gives a range only for Condition B. Our models' ranges show the lowest and highest of three seeds.

| Way of choosing | Plays | Condition A's inputs | Condition B's inputs |
|---|---|---|---|
| **Earlier study, 449 test plays of 2026** | | | |
| Gradient-boosted trees | 449 | 0.074 (0.046 to 0.108) | 0.075 (0.047 to 0.109) |
| Claude Opus 5.5 | 449 | 0.158 | 0.161 (0.113 to 0.216) |
| Gemma 4 26B A4B | 449 | 0.297 (0.220 to 0.386) | 0.251 (0.189 to 0.321) |
| Qwen3.5-9B, reasoning on | 445 and 449 | 0.897 (0.764 to 1.043) | 0.719 (0.613 to 0.832) |
| The heuristic rules | 449 | 0.265 (0.160 to 0.396) | |
| Expected points alone | 449 | 0.318 (0.196 to 0.464) | |
| The coaches' actions | 415 | 0.51 | |
| **Batches 1 and 2, 651 held-out plays of 2025** | | | |
| Our Qwen3.5-4B decision model, three seeds | 651 | 0.249 (0.182 to 0.284) | 0.194 (0.177 to 0.203) |
| The heuristic rules | 651 | 0.294 | |
| The coaches' actions | 614 | 0.367 | |
| Always trying for a first down | 651 | 1.615 | |

The paper's notebook draws Opus's Condition B range as 0.106 to 0.210, not the data file's 0.113 to 0.216. I did not reconcile the two.

**Table 2** gives each way of choosing minus the heuristic rules on the same plays. A negative figure means fewer points given up than the rules. Our ranges come from redrawing whole games; the earlier study's files give no paired ranges against the rules.

| Way of choosing | Plays | Condition A's inputs | Condition B's inputs |
|---|---|---|---|
| Gradient-boosted trees, earlier study | 449 | −0.191 | −0.190 |
| Claude Opus 5.5, earlier study | 449 | −0.107 | −0.104 |
| Gemma 4 26B A4B, earlier study | 449 | +0.032 | −0.014 |
| Qwen3.5-9B, reasoning on, earlier study | 445 and 449 | +0.632 | +0.454 |
| Our decision model, batches 1 and 2 | 651 | −0.045 (−0.166 to +0.058) | −0.101 (−0.222 to −0.002) |

**Table 3** compares decision models that choose by reading each action's letter. The earlier study's rows cover its 200 test plays of 2026, with the actions in the usual order. Ours cover the 651 held-out plays of 2025.

| Decision model | Trained on this task? | Condition A's inputs | Condition B's inputs |
|---|---|---|---|
| Qwen3.5-4B, no training | no | 2.58 | 0.67 |
| Tev1 4B, Together AI's retraining of Qwen3.5-4B | no | 2.57 | 0.75 |
| Qwen3.5-9B, no training | no | 2.95 | 0.58 |
| Nimble, an adapter for Qwen3.5-9B | no | 2.26 | 1.14 |
| Our Qwen3.5-4B decision model | yes, 170 steps on 2,704 plays | 0.249 | 0.194 |

With the game state alone, both Tev1 models tried for a first down on every play. Always trying gave up 2.57 points per play on those 200 plays.

**Table 4** gives time, cost and energy per 1,000 decisions with Condition B's inputs. Our cost is L4 time at 2.73 compute units an hour and 0.10 USD a unit.

| Way of choosing | Seconds per decision | USD per 1,000 decisions | Wh per 1,000 decisions | Source of the energy figure |
|---|---|---|---|---|
| Claude Opus 5.5 | 6.19 | 8.08 | 1,118 to 2,231 | EcoLogits estimate |
| Gemma 4 26B A4B | 19.64 | 0.33 | 62 to 68 | EcoLogits estimate |
| Our decision model | 0.23 | 0.017 | 5.6 to 5.7 | measured: card, processor and memory |

So our model costs about 460 times less than Opus per decision, and 19 times less than Gemma 4. By these figures it uses 200 to 400 times less energy than Opus, and 11 to 12 times less than Gemma 4.

## What would make the comparison direct

Stage 4 of the project plan scores the final designs once on the 449 plays, with the paper's tests. Then every row of Tables 1 and 2 would share the same plays. Scoring the batch 1 and 2 models on those plays now would spend that one look early, so I recommend waiting.

## Sources

The earlier study's figures come from the paper's public repository at commit aab8729:

1. Small models, trees, the heuristic rules and expected points: `results/equal_weights_scores_449.csv`.
2. Claude Opus 5.5 and Gemma 4, with cost, energy and time: `results/emc2_figure3_condition_b_449.csv` and `results/order_test_large_scores_449.md`.
3. Opus's notebook range: `results/emc2_notebook_values_449.md`, lines 14 and 16.
4. The heuristic rules by kind of play: `results/rules_2026_score.md`, Tables 1 and 3.
5. Letter-reading decision models: `paper_emc2/OTHER_STUDIES.md`, section 2.
6. Energy method: `results/energy_estimates_449.md`.
7. The coaches on the 449 plays: `handoff_decision_models_12-12-2026-rev02.md`, section 7, from the plays' answer keys.

Our figures come from the batch 1 and batch 2 reports, `batch1_report_decision_models_12-13-2026-rev01.md` and `batch2_report_decision_models_12-14-2026-rev01.md`.
