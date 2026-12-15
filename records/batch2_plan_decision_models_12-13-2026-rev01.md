# Batch 2: does the model's lead come from nfl4th's numbers?

Claude wrote this on 13 December 2026 for Joseph Catanzarite (request 179). Nothing in it runs before Joseph's yes.

## 1. The batch in brief

In batch 1 the trained model gave up 0.18 points per play on the 651 held-out plays of 2025, against the heuristic rules' 0.29. But the model read nfl4th's chance of a first down and of a good field goal, and the rules did not. Batch 2 asks how much of the model's lead comes from those two numbers.

It trains five more models in one notebook, with one Run all:

| Run | Inputs | Seed | Why |
|---|---|---|---|
| 1 | Condition A: the game state alone | 3407 | The test itself, with batch 1's seed |
| 2 | Condition A | 3408 | A second seed |
| 3 | Condition A | 3409 | A third seed |
| 4 | Condition B: the game state and nfl4th's two numbers | 3408 | A second seed for batch 1's design |
| 5 | Condition B | 3409 | A third seed |

Batch 1 already gave Condition B with seed 3407. So each condition ends with three seeds, as stage 3 of the project plan asks.

**Expected cost:** 7.0 to 8.8 compute units for the trial and the full run together, about 0.70 to 0.88 USD. **Cap: 12 compute units (1.20 USD).**

**Your part:** press Run all twice, once on the trial notebook and once on the full one.

**Claude's part:** about 150,000 to 250,000 tokens of your plan. Claude builds the code itself, with no helpers, because batch 1's two helpers used 538,884 tokens.

## 2. The choices the batch makes

1. **Condition A's inputs are the paper's, word for word.** The earlier study's "none" condition shows the game situation block and no estimates block (prompt draft, section NONE, commit aab8729). Here is batch 1's first training play in each condition, with its lines joined to fit the table:

   | Condition B, batch 1 | Condition A, batch 2 |
   |---|---|
   | Game situation: quarter 1, 11:39 left, 4th and 22, own 24-yard line, tied. Estimates from a statistical model: first down 7%, field goal good 0%. | Game situation: quarter 1, 11:39 left, 4th and 22, own 24-yard line, tied. |

   The plays, the split by game and the actions stay exactly as in batch 1.
2. **Each condition gets three seeds.** A seed fixes the random choices in training, so two seeds give two slightly different models. Three seeds show how much the score moves by chance. For example, if Condition B's three seeds give 0.16, 0.18 and 0.21, a gap of 0.02 between the conditions means little.
3. **One notebook trains all five models in turn.** It downloads the model once. It then trains, scores and saves each run in its own folder, and frees the card's memory before the next. The first failure stops the notebook, and the finished runs keep their results.
4. **Each play is scored in one order.** In batch 1 all 651 plays gave the model one prompt in every order, because Unsloth sorts the actions. Scoring every order added about 10 minutes per run. The notebook still scores every order on the 50 trial plays, as a one-minute check that the sorting holds.
5. **Four more packages get fixed versions.** They are batch 1's: bitsandbytes 0.51.0, torchvision 0.23.0, triton 3.4.0 and torchao 0.18.0. This closes the review point left open in batch 1.
6. **Everything else is batch 1's.** That covers the model, Qwen3.5-4B at its pinned revision, and Unsloth at its pinned commit. It also covers the training settings, two passes, the L4 card and two CodeCarbon trackers per run.

## 3. How the results will be read

1. For each condition, the score is the mean over its three seeds, play by play. The seed-to-seed spread is reported beside it.
2. The main figure is Condition A minus Condition B, paired by play, with its 95% range when whole games are redrawn.
3. Each condition is also compared with the heuristic rules, the coaches and always trying for a first down.
4. Two readings are possible. Suppose Condition A gives 0.19 and Condition B 0.18: the model learned its lead from the game state. Suppose instead Condition A gives 0.29: the lead came from nfl4th's two numbers.
5. Calibration plots, in the format of batch 1's report, show both conditions.

## 4. The steps

### On the laptop, with no model calls

0. **Merge pull request 2 into main.** It holds all of batch 1. Approving this plan approves the merge.
1. **Build Condition A's rows.** The rows builder gets a choice of condition. A test compares its text with the earlier study's NONE section.
2. **Extend the notebook builder.** It gains the five-run loop, one-order scoring with the 50-play check, and the four version pins.
3. **Write a comparison script.** It reads several runs' predictions and gives the seed means, the paired differences with ranges, and the plots.
4. **Run the checks, review the code, commit, and open pull request 3.**
5. **Copy both rows files and both notebooks into Google Drive,** and start a watcher for the results.

### On Colab

6. **You start the trial.** It trains two short runs of 10 steps each: Condition A with seed 3407, and Condition B with seed 3408. Each scores the 50 trial plays.
7. **Claude checks the trial** and predicts the full run's cost from it.
8. **You start the full run.** It trains the five runs in the table above.

### On the laptop again

9. **Claude scores every run, compares the conditions and writes the report.**

## 5. Expected cost

The times come from batch 1's full run on the L4, at the 2.73 compute units an hour Colab showed then.

| Part | Time | Compute units |
|---|---|---|
| Trial: setup once, then two 10-step runs | 15 to 20 minutes | 0.7 to 0.9 |
| Full run: setup once | 5.5 minutes | 0.25 |
| Full run: each of five runs (training 22 minutes, scoring 3, saving and loading 3) | about 28 minutes | about 1.3 |
| Full run: all five | 2.2 to 2.8 hours | 6.0 to 7.6 |
| **Batch 2 in all** | **2.6 to 3.2 hours** | **7.0 to 8.8** |

1. **The cap is 12 compute units,** which leaves room for one rerun of a failed run.
2. **Batches 1 and 2 together** would use about 9 to 11 of the project's 200 units.
3. **The five saved models** take about 1 GB of Google Drive.

## 6. Where the batch stops to ask

1. A trial result would change one of the choices in section 2.
2. The batch would pass 12 compute units.
3. Condition A's text cannot match the earlier study's word for word.
4. A full run fails. The notebook stops, and Claude reports before any rerun.

## 7. Not in this batch

1. **Our own build with the Hugging Face libraries** (stage 2b) and the PEFT methods from the survey wait for batch 3.
2. **Prose against JSON inputs, and the text model with a rationale,** wait for later stage 3 batches.
3. **The 449 test plays of 2026** stay untouched until stage 4.
4. **PokerBench** waits for Joseph's ruling on the testbed comparison.
