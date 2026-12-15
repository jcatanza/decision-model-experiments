# Batch 4: what the frozen model knows, at three sizes, eight layers and two conditions

Claude wrote this report on 15 December 2026, by Coordinated Universal Time (UTC), for Joseph Catanzarite. Batch 4 asked three questions. Does the frozen model still choose well without nfl4th's two estimates? Does the model's size matter? Which layer's numbers should the head read?

The full run recorded Qwen3.5 at 0.8, 4 and 9 billion weights on Colab's L4 card. It ran from 03:18:16 to 03:50:13 UTC on 15 December 2026 and finished with status "ok". It read every play in groups of 8. Batch 3 had read its held-out plays one at a time, so a second run re-read them that way.

This held-out-alone run ran from 05:31:26 to 06:00:48 UTC the same day and also finished with status "ok". Google Drive holds the two runs' records in `batch4/full_12-15-2026_031816UTC` and `batch4/heldout_alone_12-15-2026_053126UTC`. The laptop then fitted 48 heads and scored each one on both readings.

The report uses these terms:

1. The *frozen model* keeps its downloaded weights. No model trained in batch 4.
2. A *head* is one small layer. It reads the model's internal numbers at one layer and gives each action a score.
3. *Condition A* gives the model the game state alone. *Condition B* adds nfl4th's two estimates: the chances of making the first down and of making the field goal.
4. *Points given up* is the win probability, in percentage points, that a choice gives up against nfl4th's best action. Each figure is a mean over the 651 held-out plays of 2025, unless a table says otherwise. Lower is better.
5. *Read one at a time* means the model read each held-out play alone, in its own call, as a decision in use reads it. *Read in groups of 8* means it read 8 plays in one call. Every head trains on the full run's numbers for the training plays, read in groups of 8.
6. A *95% range* comes from 10,000 bootstrap samples. Each sample redraws the 57 held-out games with replacement and recomputes the mean.

## Findings

1. **The check against batch 3 missed its limit again, and Joseph accepted the reproduction.** The check uses the run's own head on the 4B model's last layer in Condition B. On the held-out plays read one at a time, it gave up 0.184 points per play, against batch 3's 0.177. The gap is 0.007, or 0.006 against batch 3's unrounded 0.1774, and the plan's limit is 0.005. On the plays read in groups of 8, the same head gave up 0.157, a gap of 0.020. The plan's section 8 stops the batch at such a miss until Joseph decides.

   On 15 December 2026, in request 309 of the project's request log, Joseph accepted the reproduction on the evidence of finding 2.
2. **The held-out numbers now match batch 3's exactly; the rest of the gap comes from how batch 4 grouped its training plays.** At that layer, the held-out-alone run's numbers equal batch 3's on all 651 held-out plays, to the last digit. The two batches' training numbers agree exactly on 2,627 of the 2,704 training plays. They differ on 77, by at most 1.01 in any hidden number. Trained on batch 3's numbers, the head gives up 0.1774 points per play, batch 3's own figure to every digit recorded. Trained on batch 4's numbers, it gives up 0.1836 on the same held-out numbers.

   Both batches read their training plays 8 at a time, and padded each group at the end to its longest prompt. That length is the group's *padded width*. Batch 3 grouped only the training plays. Batch 4 grouped all 3,355 plays in file order, held-out plays included, so most training plays got new group-mates. A play kept its numbers exactly while its group kept 8 plays and its padded width stayed on one side of 160 word pieces. The 77 changed plays are the 74 whose width crossed 160 and the 3 in batch 4's last group, which held 3 plays (Table 6).
3. **How the held-out plays were read moves a head's score by up to 0.08 points per play.** Across the 48 heads, the score read one at a time minus the score read in groups of 8 ran from −0.080 to +0.082. It rose for 24 heads and fell for 24. For the six chosen heads it ran from −0.051 (9B, Condition B) to +0.059 (0.8B, Condition B), and every range includes zero. Moves of that size match the gaps between models and conditions in findings 4 to 6.
4. **Read one at a time, the best head is the 9B model's last layer in Condition B.** It gave up 0.150 points per play, with a 95% range of 0.110 to 0.194. That is 0.028 fewer than batch 3's frozen model, with a range of −0.071 to +0.012. Read in groups of 8, the best head was the 4B model's layer 24 in Condition B, at 0.155. There the 9B head in Condition B gave up 0.201.
5. **Without nfl4th's estimates, no model gives up clearly more points when the plays are read one at a time.** Condition A minus Condition B is +0.042 points per play for the 0.8B model, +0.010 for the 4B and +0.027 for the 9B. All three ranges include zero. Read in groups of 8, the 4B model's gap was +0.045, with a range of +0.004 to +0.089, the only range that excluded zero.
6. **In both readings, the 0.8B model chooses worse than the 4B, and the 9B chooses no better.** Read one at a time, the 0.8B model gives up 0.141 more points per play than the 4B in Condition A (range +0.061 to +0.232). In Condition B it gives up 0.109 more (+0.004 to +0.216). The 9B gives up 0.002 fewer than the 4B in Condition A (−0.054 to +0.050) and 0.019 fewer in Condition B (−0.088 to +0.033). Read in groups of 8, the 0.8B model's gaps were +0.118 and +0.064, and both ranges excluded zero as well.
7. **Middle and late layers choose about as well as the last layer.** Read one at a time, the 4B and 9B heads at layers 12 to 32 gave up 0.133 to 0.234 points per play. Their heads at layers 4 and 8 gave up 0.227 to 0.321. The cross-check did not always pick the layer that scored best on the held-out plays. In the 4B model's Condition B, it chose layer 24 (0.168), and layer 20 scored 0.133.
8. **Read one at a time, four of the six best heads beat the heuristic rules.** The rules gave up 0.294 points per play. The 4B and 9B heads gave up 0.115 to 0.144 fewer, and no range reaches above zero. The 0.8B model gave up 0.026 more in Condition A and 0.017 fewer in Condition B, and both ranges include zero. Read in groups of 8, only the two 4B heads had ranges wholly below zero.
9. **Read one at a time, four of the six best heads beat the coaches.** On the 614 plays with a coach action, the coaches gave up 0.367 points per play. The 4B and 9B heads gave up 0.184 to 0.216 fewer, and no range reaches zero. The 0.8B heads gave up 0.035 and 0.083 fewer, but both ranges reach above zero. Read in groups of 8, the 0.8B head in Condition B also beat the coaches, by 0.141.
10. **Untrained, each model chose the same letter on every play, in both runs.** In both conditions, the 0.8B model chose letter A, "Field goal", on every play: 3,355 in the full run and 651 in the held-out-alone run. It gave up 5.21 points per play on the held-out plays. The 4B and 9B models chose letter C, "Try for a first down", every time. That matches always trying for a first down: 1.615 points per play.
11. **One decision on the 4B model took as long as batch 3's, with 15% more card energy.** The held-out-alone run timed every held-out play, as batch 3 did. A Condition B decision took 0.349 seconds and 19.7 joules at the card, by the power trace. Batch 3's frozen model took 0.343 seconds and 17.1 joules on the same plays. The 0.8B model took 0.246 seconds and 10.6 joules; the 9B took 0.346 seconds and 22.5 joules.
12. **In groups of 8, the cost per decision follows the model's size.** Over Condition B's whole recording phase, a decision took 0.034 seconds on the 0.8B, 0.065 on the 4B and 0.094 on the 9B. Batch 3's 4B model took 0.063 seconds.
13. **Colab billed 1.43 compute units, or 0.14 US dollars (USD), for the full run and 1.30 for the held-out-alone run.** For the full run, Joseph's balance fell from 559.38 to 557.95. The trial's central prediction was 1.47 units billed.

    Batch 5, a separate experiment on the same Colab account, ran its trial between the two runs. Joseph's balance read 557.21 after that trial and 555.91 after the held-out-alone run. The Colab notebook's clock counted 1.34 for that run. Batch 4 had spent 5.63 of its 9 units before the held-out-alone run, and 6.93 after it. The 5.63 units cover a failed trial (0.22), a failed rerun (3.48), the trial (0.50) and the full run (1.43).
14. **The Colab notebook's own clock ran 2.5% over the full run's prediction, yet the bill came in under that clock.** The clock counted 1.45 units against a predicted 1.42. Preparing every prompt before each model's reading check took 17 to 18 seconds, against 0.6 in the trial. The bill, 1.43 units, is 0.02 under the clock; in the trial it was 0.05 over.
15. **The laptop fitted the 48 heads twice, in 15.4 and 16.2 minutes.** The second fit scored on the held-out plays read one at a time; both fits trained on the same numbers. Every head chose the same strength, with the same cross-check loss, in both fits. CodeCarbon estimates 4.84 watt-hours (Wh) for the first fit and 5.11 Wh for the second.

## How to read the tables and plots

1. **Points given up:** each play's figure is the win probability that the chosen action gives up against nfl4th's best. Every play counts the same in a mean.
2. **The two readings:** the laptop scored every head twice on the same 651 held-out plays. "One at a time" scores it on the held-out-alone run's numbers. "Groups of 8" scores it on the full run's numbers. Both scores come from the same head, so the cross-check chose the same layer and strength for both.
3. **Close, between and clear plays:** a play is close when nfl4th's best action leads the next by under 2 points. It is clear when the lead is 5 points or more. The 651 held-out plays hold 342 close plays, 220 in between and 89 clear.
4. **Differences:** each difference compares two ways of choosing on the same plays. A negative difference means the first way gave up fewer points. The last column of each reading gives the share of bootstrap samples whose difference falls below zero.
5. **The coaches:** their row uses the 614 held-out plays with a coach action. A difference with the coaches uses the same 614 plays.
6. **The layer plots:** each line is one model and condition. A point's height is the points given up by the head at that layer. A ring marks the layer the cross-check chose. The dashed lines are the heuristic rules and the coaches. In the first plot, the "coaches" label overlaps the 0.8B model's dotted line, and the "heuristic rules" label overlaps the 4B and 9B lines. In the second, the "heuristic rules" label overlaps the 0.8B model's dotted line.
7. **The cost plot:** each point is one model and condition at its chosen layer, read one at a time. The left panel sets its points given up against its card energy per decision, by the card's energy counter, over every held-out play. The right panel uses seconds per decision. Labels crowd where points sit close: on the left near 20 joules, and on the right near 0.33 seconds.

![Each line shows one model and condition by layer, on the held-out plays read one at a time.](batch4_points_by_layer_one_at_a_time_12-15-2026-rev01.png)

![Each line shows one model and condition by layer, on the held-out plays read in groups of 8.](batch4_points_by_layer_12-15-2026-rev01.png)

![Each point sets a model and condition's chosen head, read one at a time, against card energy and seconds per decision.](batch4_cost_against_quality_12-15-2026-rev01.png)

## Tables

**Table 1** gives each model and condition's chosen layer and its points given up on the 651 held-out plays, in both readings. The cross-check within the training games chose both the layer and the shrinkage strength. Shrinkage pulls a head's weights toward zero, so the head cannot fit noise. The columns for close, between and clear plays, and for the best action, are read one at a time.

| Model and condition | Layer chosen | Strength | One at a time: points given up | 95% range | Groups of 8: points given up | 95% range | Close | Between | Clear | Best action chosen |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.8B, Condition A | 24 of 24 | 0.01 | 0.320 | 0.239 to 0.415 | 0.318 | 0.220 to 0.439 | 0.26 | 0.23 | 0.77 | 80.6% |
| 0.8B, Condition B | 24 of 24 | 0.01 | 0.278 | 0.194 to 0.372 | 0.219 | 0.157 to 0.287 | 0.19 | 0.17 | 0.89 | 84.6% |
| 4B, Condition A | 20 of 32 | 0.01 | 0.179 | 0.133 to 0.230 | 0.200 | 0.148 to 0.258 | 0.16 | 0.16 | 0.30 | 85.1% |
| 4B, Condition B | 24 of 32 | 0.01 | 0.168 | 0.112 to 0.235 | 0.155 | 0.111 to 0.201 | 0.14 | 0.11 | 0.41 | 87.1% |
| 9B, Condition A | 20 of 32 | 0.1 | 0.177 | 0.129 to 0.236 | 0.196 | 0.137 to 0.265 | 0.20 | 0.16 | 0.14 | 84.3% |
| 9B, Condition B | 32 of 32 | 0.1 | 0.150 | 0.110 to 0.194 | 0.201 | 0.138 to 0.272 | 0.13 | 0.18 | 0.14 | 86.8% |
| Batch 3's frozen model: 4B, Condition B, layer 32 | 32 of 32 | 0.01 | 0.177 | 0.131 to 0.228 | | | 0.17 | 0.11 | 0.37 | 85.9% |
| The heuristic rules | | | 0.294 | 0.187 to 0.423 | | | 0.22 | 0.18 | 0.87 | 81.6% |
| The coaches' actions (614 plays) | | | 0.367 | 0.298 to 0.438 | | | 0.31 | 0.48 | 0.29 | 74.3% |
| Always trying for a first down | | | 1.615 | | | | 0.52 | 2.09 | 4.66 | 42.1% |

Batch 3's frozen model read its held-out plays one at a time, so its row has one reading. The rules, the coaches and always trying for a first down read no numbers.

**Table 2** compares each chosen head with batch 3's frozen model, the heuristic rules and the coaches, play by play, in both readings.

| Difference | Plays | One at a time | 95% range | Samples below zero | Groups of 8 | 95% range | Samples below zero |
|---|---|---|---|---|---|---|---|
| 0.8B, Condition A, minus batch 3's frozen model | 651 | +0.142 | +0.063 to +0.238 | 0.0% | +0.141 | +0.044 to +0.265 | 0.0% |
| 0.8B, Condition B, minus batch 3's frozen model | 651 | +0.100 | +0.023 to +0.188 | 0.4% | +0.041 | −0.015 to +0.111 | 9.4% |
| 4B, Condition A, minus batch 3's frozen model | 651 | +0.001 | −0.031 to +0.033 | 46.2% | +0.023 | −0.027 to +0.069 | 17.3% |
| 4B, Condition B, minus batch 3's frozen model | 651 | −0.009 | −0.063 to +0.059 | 64.8% | −0.023 | −0.063 to +0.012 | 89.5% |
| 9B, Condition A, minus batch 3's frozen model | 651 | −0.0003 | −0.057 to +0.054 | 50.3% | +0.018 | −0.048 to +0.093 | 32.4% |
| 9B, Condition B, minus batch 3's frozen model | 651 | −0.028 | −0.071 to +0.012 | 91.3% | +0.024 | −0.026 to +0.090 | 23.5% |
| 0.8B, Condition A, minus the heuristic rules | 651 | +0.026 | −0.111 to +0.143 | 32.9% | +0.024 | −0.065 to +0.104 | 28.0% |
| 0.8B, Condition B, minus the heuristic rules | 651 | −0.017 | −0.124 to +0.087 | 61.7% | −0.076 | −0.222 to +0.058 | 86.0% |
| 4B, Condition A, minus the heuristic rules | 651 | −0.115 | −0.230 to −0.017 | 99.0% | −0.094 | −0.209 to −0.0001 | 97.5% |
| 4B, Condition B, minus the heuristic rules | 651 | −0.126 | −0.261 to −0.002 | 97.6% | −0.140 | −0.265 to −0.036 | 99.8% |
| 9B, Condition A, minus the heuristic rules | 651 | −0.117 | −0.238 to −0.015 | 99.1% | −0.099 | −0.232 to +0.026 | 93.9% |
| 9B, Condition B, minus the heuristic rules | 651 | −0.144 | −0.269 to −0.042 | 100.0% | −0.093 | −0.236 to +0.038 | 91.4% |
| 0.8B, Condition A, minus the coaches' actions | 614 | −0.035 | −0.136 to +0.078 | 74.9% | −0.034 | −0.164 to +0.117 | 70.5% |
| 0.8B, Condition B, minus the coaches' actions | 614 | −0.083 | −0.188 to +0.032 | 92.8% | −0.141 | −0.237 to −0.040 | 99.7% |
| 4B, Condition A, minus the coaches' actions | 614 | −0.184 | −0.268 to −0.099 | 100.0% | −0.160 | −0.246 to −0.072 | 100.0% |
| 4B, Condition B, minus the coaches' actions | 614 | −0.192 | −0.280 to −0.096 | 100.0% | −0.208 | −0.286 to −0.132 | 100.0% |
| 9B, Condition A, minus the coaches' actions | 614 | −0.187 | −0.274 to −0.096 | 100.0% | −0.167 | −0.262 to −0.064 | 99.9% |
| 9B, Condition B, minus the coaches' actions | 614 | −0.216 | −0.297 to −0.136 | 100.0% | −0.161 | −0.264 to −0.054 | 99.8% |

**Table 3** gives the two questions of the plan: the conditions and the sizes. Each row compares chosen heads on the same 651 plays, in both readings.

| Difference | Plays | One at a time | 95% range | Samples below zero | Groups of 8 | 95% range | Samples below zero |
|---|---|---|---|---|---|---|---|
| 0.8B: Condition A minus Condition B | 651 | +0.042 | −0.043 to +0.124 | 15.5% | +0.100 | −0.010 to +0.232 | 3.9% |
| 4B: Condition A minus Condition B | 651 | +0.010 | −0.060 to +0.070 | 35.3% | +0.045 | +0.004 to +0.089 | 1.4% |
| 9B: Condition A minus Condition B | 651 | +0.027 | −0.012 to +0.068 | 9.0% | −0.006 | −0.064 to +0.048 | 56.7% |
| Condition A: 0.8B minus 4B | 651 | +0.141 | +0.061 to +0.232 | 0.0% | +0.118 | +0.015 to +0.240 | 1.2% |
| Condition B: 0.8B minus 4B | 651 | +0.109 | +0.004 to +0.216 | 2.0% | +0.064 | +0.006 to +0.137 | 1.3% |
| Condition A: 9B minus 4B | 651 | −0.002 | −0.054 to +0.050 | 52.5% | −0.004 | −0.071 to +0.071 | 57.3% |
| Condition B: 9B minus 4B | 651 | −0.019 | −0.088 to +0.033 | 69.9% | +0.047 | −0.010 to +0.119 | 6.3% |

**Table 4** gives the points given up by every head on the 651 held-out plays. Each cell reads "layer: one at a time / groups of 8". The 0.8B model has 24 layers and recorded every third. The 4B and 9B models have 32 and recorded every fourth. Bold marks the layer the cross-check chose, the same in both readings.

| Model and condition | 1st | 2nd | 3rd | 4th | 5th | 6th | 7th | 8th |
|---|---|---|---|---|---|---|---|---|
| 0.8B, Condition A | 3: 0.390 / 0.336 | 6: 0.362 / 0.280 | 9: 0.324 / 0.286 | 12: 0.315 / 0.314 | 15: 0.307 / 0.295 | 18: 0.312 / 0.355 | 21: 0.275 / 0.296 | 24: **0.320** / **0.318** |
| 0.8B, Condition B | 3: 0.368 / 0.442 | 6: 0.288 / 0.368 | 9: 0.309 / 0.330 | 12: 0.272 / 0.303 | 15: 0.247 / 0.279 | 18: 0.240 / 0.229 | 21: 0.223 / 0.236 | 24: **0.278** / **0.219** |
| 4B, Condition A | 4: 0.304 / 0.310 | 8: 0.260 / 0.235 | 12: 0.225 / 0.187 | 16: 0.185 / 0.166 | 20: **0.179** / **0.200** | 24: 0.199 / 0.200 | 28: 0.198 / 0.183 | 32: 0.211 / 0.205 |
| 4B, Condition B | 4: 0.321 / 0.330 | 8: 0.264 / 0.223 | 12: 0.159 / 0.174 | 16: 0.159 / 0.163 | 20: 0.133 / 0.159 | 24: **0.168** / **0.155** | 28: 0.156 / 0.156 | 32: 0.184 / 0.157 |
| 9B, Condition A | 4: 0.270 / 0.237 | 8: 0.227 / 0.229 | 12: 0.234 / 0.153 | 16: 0.194 / 0.175 | 20: **0.177** / **0.196** | 24: 0.188 / 0.179 | 28: 0.196 / 0.211 | 32: 0.158 / 0.152 |
| 9B, Condition B | 4: 0.271 / 0.262 | 8: 0.228 / 0.227 | 12: 0.186 / 0.178 | 16: 0.177 / 0.181 | 20: 0.176 / 0.178 | 24: 0.170 / 0.181 | 28: 0.163 / 0.184 | 32: **0.150** / **0.201** |

**Table 5** locates the gap to batch 3. Each row fits the same head, the 4B model's last layer in Condition B, on one mix of the two batches' numbers.

| The head trains on | It scores on | Points given up |
|---|---|---|
| Batch 3's numbers: groups of 8 | Batch 3's numbers: one at a time | 0.177 |
| Batch 3's numbers: groups of 8 | The held-out-alone run's numbers: one at a time | 0.177 |
| Batch 3's numbers: groups of 8 | The full run's numbers: groups of 8 | 0.155 |
| Batch 4's numbers: groups of 8 | Batch 3's numbers: one at a time | 0.184 |
| Batch 4's numbers: groups of 8 | The held-out-alone run's numbers: one at a time | 0.184 |
| Batch 4's numbers: groups of 8 | The full run's numbers: groups of 8 | 0.157 |

Every fit chose a strength of 0.01, as batch 3's three seeds did. The held-out-alone run's numbers equal batch 3's on every held-out play, so each head scores the same on both. The full run's numbers for the held-out plays differ from batch 3's on all 651, by at most 1.29. Play by play, batch 4's head on the plays read one at a time gives up 0.006 more than batch 3's frozen model. The range is −0.001 to +0.016, and 6.6% of the bootstrap samples fall below zero.

**Table 6** sorts the 2,704 training plays by how their group changed from batch 3 to batch 4. It covers the 4B model's last layer in Condition B, the only layer batch 3 recorded. A play counts as identical when all 2,560 of its numbers match to the last digit.

| How the play's group changed from batch 3 to batch 4 | Training plays | Identical | Differ |
|---|---|---|---|
| Still 8 plays, with the same padded width | 1,658 | 1,658 | 0 |
| Still 8 plays; the width changed but stayed on one side of 160 | 969 | 969 | 0 |
| Still 8 plays; the width rose from 160 or less to 161 or more | 53 | 0 | 53 |
| Still 8 plays; the width fell from 161 or more to 160 or less | 21 | 0 | 21 |
| Down from 8 plays to 3, in batch 4's last group | 3 | 0 | 3 |
| All training plays | 2,704 | 2,627 | 77 |

`decision_model/batch4_regroup_check.py` rebuilds both batches' groups by the rule the code follows: the plays in file order, 8 at a time. Batch 4's rebuilt groups match the calls its run logged, for every model and condition. Batch 3 logged no calls, but the play order it saved matches the rows file. Batch 3 recorded no word pieces either. Both batches read the same rows file with the same model revision, so their widths use batch 4's counts.

The cut at 160 is the only one from 155 to 166 word pieces that sorts every play correctly. Rounding the width up to a multiple of 8, 16 or 32 sorts them equally well, since 160 is a multiple of each. These runs therefore leave the card's exact rule open.

Each of the 77 changes measured 2.0% to 5.5% of the play's length, with a median of 2.7%. A play's length is the square root of the sum of its squared numbers. Reading a held-out play alone instead of in a group of 8 changes it by about as much. Over all 651 held-out plays, that change has a median of 2.7% and a largest of 6.7%.

Inside batch 4, the trial read 100 of the full run's plays in other groups. For every model, condition and layer, a play kept its numbers exactly when its group kept its count and width. In each model and condition, all 4 plays whose group changed its count got new numbers.

The width at which the numbers change differs by model and condition. In Condition A, all three models' numbers changed when a width moved from 131 to 128. They stayed the same for every move seen among 129 to 132. In Condition B, the 0.8B model's numbers changed when a width moved from 165 to 166. The 4B and 9B models' numbers stayed the same for every move seen between 161 and 166, that one included.

**Table 7** gives the cost of one decision. A decision is one call of the model on one play. Card energy comes from the card's power trace, read once a second, as batch 3's did. Over each call's own window, the card's own energy counter reads 0.5% to 2.9% higher than the trace. USD uses 2.73 compute units an hour at 0.10 USD a unit.

| Model and condition | One at a time, 651 plays: seconds | Card joules | Against batch 3: seconds, energy | One at a time, 100 plays: seconds | Card joules | Groups of 8: seconds | Card joules | Against batch 3: seconds, energy | USD per 1,000 decisions, one at a time |
|---|---|---|---|---|---|---|---|---|---|
| 0.8B, Condition A | 0.239 | 9.2 | 0.70, 0.54 | 0.235 | 9.1 | 0.035 | 1.89 | 0.54, 0.41 | 0.018 |
| 0.8B, Condition B | 0.246 | 10.6 | 0.72, 0.62 | 0.238 | 9.3 | 0.034 | 2.09 | 0.54, 0.46 | 0.019 |
| 4B, Condition A | 0.334 | 18.1 | 0.98, 1.06 | 0.328 | 16.9 | 0.057 | 4.11 | 0.90, 0.90 | 0.025 |
| 4B, Condition B | 0.349 | 19.7 | 1.02, 1.15 | 0.338 | 18.3 | 0.065 | 4.72 | 1.03, 1.03 | 0.026 |
| 9B, Condition A | 0.333 | 19.9 | 0.97, 1.16 | 0.334 | 19.0 | 0.080 | 5.73 | 1.26, 1.25 | 0.025 |
| 9B, Condition B | 0.346 | 22.5 | 1.01, 1.31 | 0.337 | 21.5 | 0.094 | 6.75 | 1.48, 1.47 | 0.026 |
| Batch 3's frozen model: 4B, Condition B | 0.343 | 17.1 | 1, 1 | | | 0.063 | 4.58 | 1, 1 | 0.026 |

The kinds of figure span different times, each matched to batch 3's where it can be. One at a time, a figure covers each call's own window. The held-out-alone run timed all 651 held-out plays per model and condition, as batch 3 did. The full run timed 100 held-out plays after 5 warm-up calls. Batch 3's scoring phase spent 0.05 seconds in all outside its calls. Each recording phase of the held-out-alone run spent 4.0 to 4.5 seconds outside its calls.

In groups of 8, a figure is the whole recording phase over its plays, the gaps between calls included. Batch 4 read all 3,355 plays that way, and batch 3 its 2,704 training plays. A Condition A prompt averaged 124 word pieces and a Condition B prompt 157.

**Table 8** gives each run's checks. The trial ran from 02:22:38 to 02:32:31 UTC on 15 December 2026 and read 100 plays per model and condition.

| Check | Full run | Held-out-alone run | Trial | Limit |
|---|---|---|---|---|
| Reading check, 0.8B: a play read in the group of 8 against alone, logits | 0.75 | 0.375 | 0.75 | 1.0 |
| Reading check, 4B: the same | 0.25 | 0.25 | 0.25 | 1.0 |
| Reading check, 9B: the same | 0.125 | 0.125 | 0.125 | 1.0 |
| Reading check, each model: scores kept at the last position against every position, logits | 0.0 | 0.0 | 0.0 | 0.5 |
| Largest letter score in the reading check, 0.8B, 4B and 9B, logits | 21.375, 23.5, 23.75 | 21.25, 23.625, 23.75 | 21.375, 23.5, 23.75 | none |
| 32-bit proof reading, 0.8B: group against alone, logits | not run | not run | 0.0000458 | 0.01 |
| Calls that read one play alone, per model | | 1,302 of 1,302 | | |
| Calls with an energy counter reading, per model | 1,050 of 1,050 | 1,302 of 1,302 | 136 of 136 | |
| Energy counter against power trace, per model | 0.997 to 1.003 | 1.003 to 1.004 | 0.995 to 1.009 | |
| Power trace: readings, gaps over 1.5 seconds, longest gap | 1,883; 2; 1.84 s | 1,627; 2; 1.72 s | 552; 3; 1.78 s | |
| Plays recorded with three probabilities, per model and condition | 3,355 of 3,355 | 651 of 651 | 100 of 100 | |
| 9B memory peak: allocated by PyTorch, in gigabytes (GB); used, by nvidia-smi, in mebibytes (MiB) | 17.3 GB; 16,924 MiB | 17.3 GB; 17,572 MiB | 17.3 GB; 17,542 MiB | 23,034 MiB |
| Card: highest power in watts (W), temperature in degrees Celsius; lowest clock while busy, in megahertz (MHz) | 77.8 W, 79 °C; 1,065 MHz | 69.9 W, 81 °C; 1,140 MHz | 74.3 W, 81 °C; 975 MHz | 72 W power limit |

A *logit* is the model's raw score for one answer letter, before the scores become probabilities. The 4-bit models do their sums in bfloat16, a 16-bit number format with 8 significant bits. Between 16 and 32 its numbers move in steps of 0.125, so the 0.8B model's 0.75 is six steps.

The trial and the full run checked the same first 8 plays of Condition B, so the same figures came back to the last digit. The hidden numbers' gaps matched too, at every recorded layer. The held-out-alone run checked its own first 8 plays, which are held-out plays, so its figures differ.

**Table 9** gives the full run's seconds per model and phase, with the trial's central prediction in brackets.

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

The held-out-alone run took 1,762.4 seconds, or 29.37 minutes, from its settings cell to the end of its last model. Its setup took 189.2 seconds. Its models took 393.1 seconds for the 0.8B, 553.7 for the 4B and 612.7 for the 9B.

**Table 10** gives the laptop's fitting. CodeCarbon estimates the processor's and the memory's energy; no meter measured them.

| Measure | Full run's heads, scored on groups of 8 | The same heads, scored one at a time | Trial's heads |
|---|---|---|---|
| Heads | 48 | 48 | 48 |
| Training plays per head | 2,704 | 2,704 | 50 |
| Wall time, all heads | 926.5 seconds | 973.6 seconds | 332.6 seconds |
| Processor time, all heads | 3,593.7 seconds | 3,765.9 seconds | 465.1 seconds |
| Processor threads | 4 | 4 | 2 |
| Wall time per head: 0.8B, 4B, 9B | 8.3, 17.8, 30.7 seconds | 8.8, 18.2, 33.2 seconds | 2.3 to 28.6 seconds |
| Energy, CodeCarbon estimate | 4.84 Wh: processor 2.31, memory 2.52 | 5.11 Wh: processor 2.46, memory 2.65 | 1.18 Wh |

## Method

1. **Colab recorded the hidden numbers.** The full run loaded each model in 4-bit numbers, at the revision the plan pins. It read all 3,355 plays of 2025 in each condition, in 419 groups of 8 plays and one of 3. At 8 layers it saved the model's hidden numbers at the prompt's last word piece. No model trained, and no model wrote text, so no reply could be invalid.
2. **Colab timed the decisions.** After 5 warm-up calls, each model read 100 held-out plays one at a time in each condition. The clock waited for the card to finish each call. The card's energy counter was read before and after every call.
3. **Colab re-read the held-out plays one at a time.** The held-out-alone run loaded the same three models at the same revisions. In each condition it read each of the 651 held-out plays alone, in its own call, and saved the same 8 layers. It timed every call, as step 2 did.
4. **The laptop fitted the heads.** `decision_model/fit_frozen_heads.py` fitted one head per model, condition and layer: 48 heads. A head gives each action one weight per hidden number, plus an offset. Each head learned from the full run's numbers for the 2,704 training plays alone.
5. **The training games made every choice.** A 5-fold cross-check within the training games picked each head's shrinkage strength from 8 values, 0.0001 to 1,000. Seed 3407 dealt the games into folds. The head with the lowest cross-check loss gave each model and condition its layer. The cross-check loss is the mean log loss on the plays that each fold held out.
6. **The held-out plays only scored.** The laptop scored every head on the full run's numbers for the 651 held-out plays of 2025. It then fitted the heads again with the option `--heldout-run` and scored them on the held-out-alone run's numbers. Before that fitting, the script checked that both runs hold the same heads and held-out plays, with the same splits and word pieces. Neither score chose anything, and no play of 2026 was read.
7. **The bootstrap samples redraw whole games.** They use seed 20261213, as in batches 2 and 3. A difference's range redraws the games once for both ways of choosing, so each play's pair stays together.
8. **The fitting ran on the laptop's processor alone.** It used at most 4 threads, and no other heavy work ran beside it.
9. **Two scripts compute this report's numbers.** `decision_model/batch4_full_check.py` computes every check, range and ratio from both batches' records and both fits. It writes them to `batch4_report_decision_models_12-15-2026-rev01_results.json` beside this report. `decision_model/batch4_regroup_check.py` computes Table 6 and the other figures on regrouping, from both batches' records and the trial's. It writes them to `batch4_regroup_check_12-15-2026-rev01_results.json`. The held-out-alone run's bill and the split of the 5.63 units are in neither file. Both come from Joseph's balance readings, as do the figures computed from them.

## What these results do not show

1. **A head's held-out score depends on how its plays were read.** The same head moved by up to 0.08 points per play between the two readings (Table 4). The ranges cover only the redrawing of games, not this spread. A decision in use reads one play at a time, so the one-at-a-time scores match use.
2. **The plan's limit of 0.005 is smaller than the change that regrouping alone causes.** New groups changed 77 of the 2,704 training plays' numbers and moved the head by 0.0063 points per play (finding 2). Neither batch's numbers are wrong: the model computes in bfloat16, where the order of a sum can change its last digits. Plays whose group kept its count and its side of 160 kept their numbers exactly, on two different days. So runs that group plays differently need not match to the last digit; an exact repeat needs the same groups, or every play read alone. The records do not show the card's exact rule, and other models and conditions switch at other widths, as the text after Table 6 shows. A short Colab run that lists the card's routines at widths 160 and 161 could name the one that switches.
3. **The 9B model's result may reflect the head, not the model's size.** All 16 of its heads chose a shrinkage strength of 0.1. The 4B model's chosen heads chose 0.01. A 9B head fits 4,096 hidden numbers per action from the same 2,704 plays, 1.6 times the 4B's. Other strengths or another head design may do better.
4. **nfl4th both trains and scores every head.** The heads learn nfl4th's best actions, and nfl4th's win probabilities score them.
5. **The held-out plays come from the training season.** They are 2025 games kept out of training. The 449 plays of 2026, held back for the final scoring, stay untouched.
6. **The ranges leave out the fitting's own spread.** The bootstrap samples redraw only the games and keep each head as fitted. The fitting has no random part apart from the deal of the folds.
7. **The bill and the clock disagree, and the records do not say why.** Colab billed 1.43 units for the full run, by the balance, and the Colab notebook's clock counted 1.4538. The balance shows two decimals, so the bill lies between 1.42 and 1.44. The clock therefore exceeds the bill by 0.014 to 0.034 units, or 0.3 to 0.7 minutes. The held-out-alone run's clock, 1.3365 units, exceeds its 1.30 bill by 0.026 to 0.046. In the trial, the bill exceeded the clock by about 0.05 units. That extra covered the runtime's start, the typed inputs, the Drive flush and the release.
8. **The runs ran the code of commits 121c407 and c177435.** Each run's `versions.json` records a SHA-256 fingerprint, a 64-digit checksum, of each of its six modules. The full run's fingerprints match commit 121c407, and the held-out-alone run's match commit c177435. This pull request changes one comment in `layer_record.py`, which changes that file's fingerprint but no code.
