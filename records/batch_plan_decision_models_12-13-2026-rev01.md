# Batch 1: the first run of Unsloth's decision model

Claude wrote this on 13 December 2026 for Joseph Catanzarite (request 167). It holds private paths, so it stays in the notes folder.

## 1. The batch in brief

Batch 1 trains Unsloth's decision model once on 2025 plays and scores it on 2025 games it never saw. Its cap is 15 Colab compute units (1.50 USD), and it spends nothing on OpenRouter.

The batch runs on Colab twice: first a short trial run, then the full run. You press Run all for each. Claude does every other step.

The batch should spend 2.7 to 8.8 compute units (0.27 to 0.88 USD). That is 1.4% to 4.4% of the 200-unit budget.

## 2. The choices the batch makes

Your yes to the batch accepts these five choices.

1. **The inputs are Condition B's.** Each training row gives the game state and nfl4th's two success probabilities, in the paper's wording. Condition B was the paper's main comparison. Untrained Qwen3.5-4B gave up 0.67 points per play there, so the run shows what training adds. Condition A's inputs can follow in a later batch.
2. **Scores come from held-out 2025 games only.** The 449 test plays of 2026 wait until the settings stop changing. Scoring every trial on them would tune the settings to the test plays.
3. **The card is an L4.** Its rate was 2.33 units an hour in November, and you type the rate Colab shows at the run. The guide's own trial ran on an L4. The card trains in bfloat16, the 16-bit number format that Qwen3.5 needs. It costs about a quarter of an A100's 8.36 units an hour. The T4 lacks bfloat16, so the batch avoids it.
4. **Downloads happen on Colab only.** The notebook installs Unsloth at one fixed commit. It also installs torch 2.8.0, transformers 5.2.0 and trl 0.22.2, the versions Unsloth's notebook fixes. It downloads Unsloth's copy of Qwen3.5-4B at one fixed revision. Claude estimates its size at about 8 GB: 4 billion numbers at 2 bytes each. Helper 2 reads the exact size first. The notebook refuses a download that holds a Python file and records each file's SHA-256 fingerprint. Nothing comes to the laptop.
5. **The training settings are the Unsloth notebook's.**
   - LoRA rank 16 and alpha 16, a learning rate of 2e-4, 32 rows a step, two passes over the training rows and seed 3407. Two of the three Unsloth sources give 2e-4.
   - The plays split by game. About 80% of the 285 games train the model. The other 20% score it and fit the calibration.
   - Each training row lists the actions in a random order, fixed by a seed. Scoring uses every order: six for three actions, two for two.
   - If calibration changes which action ranks first, the report gives the score before and after it.

## 3. The steps

### On the laptop, with no model calls

1. Two background helpers build the code, each in its own working copy of the repository.
   - Helper 1 builds the data. It turns the 3,355 training plays into rows and splits them by game. Its scorer gives the points given up per play and by kind of play. It also scores three comparison rows on the same games: the coaches' actions, the heuristic rules program and always trying for a first down. A test checks that no 2026 play enters a row.
   - Helper 2 builds the notebook. It reads Unsloth's source at the fixed commit to learn the row format. It also looks there for the head's size, the loss and the calibration method, which the guide leaves out. Its builder writes the notebook with the run metrics, the download guards, a finished-marker file and a last cell that releases the runtime.
2. Claude checks each helper's claims against the files. Then Claude runs the check command and `/code-review high`.
3. Claude commits, pushes a branch and opens a pull request, under the standing approval.
4. Claude writes the rows file and both notebooks into your Drive. A watcher then waits for the finished-marker file.

### On Colab

5. **You start the trial run.** Open the trial notebook, pick an L4, and type the rate shown and your compute-unit balance. Then press Run all. It installs, loads the model, trains 20 steps and scores 50 held-out plays in every order. A step is one update of the model from 32 rows.
6. Claude reads the trial's measured seconds per step and predicts the full run's cost. If the batch stays under the cap, the full run goes ahead.
7. **You start the full run.** Press Run all on the full notebook. It trains about 170 steps, fits the calibration and scores all held-out plays in every order.

### On the laptop again

8. Claude scores the predictions and writes the report in the format you confirmed for the calibration check. The report covers:
   - the points given up, by kind of play, beside the three comparison rows;
   - how often the model chooses the same action in every order, and any ties;
   - the calibration, and every run metric: time, memory, card energy and cost.
   It also states the circularity: the model learns nfl4th's answers, and the score measures agreement with nfl4th.
9. Claude commits the report, opens a pull request and updates the state file.

## 4. Expected cost

The training time per step decides the cost, and the sources disagree on it. The guide's L4 took about 10 seconds a step. The Unsloth notebook's A100 took about 21 seconds a step (70 steps in 25 minutes), and an L4 is slower than an A100. Our rows are short, about 700 characters each, which favours the low end. The trial run measures the real figure.

Example: the full run has about 170 steps. At 10 seconds a step, training takes 28 minutes. At 60 seconds a step, it takes 2.8 hours.

| Run | What the time covers | Time on an L4 | Compute units at 2.33 an hour | USD |
|---|---|---|---|---|
| Trial run | 15 minutes of setup, 20 steps, 50 plays scored | 19 to 36 minutes | 0.7 to 1.4 | 0.07 to 0.14 |
| Full run | 15 minutes of setup, about 170 steps, about 670 plays scored | 50 minutes to 3.2 hours | 2.0 to 7.4 | 0.20 to 0.74 |
| Cap for the batch | both runs at their slowest, one repeat of the trial run, 4.8 units of margin | | 15 | 1.50 |

How Claude reached these figures:

- **Steps:** 80% of 3,355 plays is about 2,680 rows. At 32 rows a step, one pass takes about 84 steps, and two passes about 170.
- **Scoring:** about 7 in 10 fourth downs offer a punt and get six orders; the rest get two. So 670 plays need about 3,200 decisions. At 0.14 seconds each, the time Qwen3.5-4B took per decision on an L4 in the earlier study, that is about 7.5 minutes.
- **Setup:** the 15 minutes for installing and loading is Claude's estimate.
- **Rate:** 2.33 units an hour is the L4 rate recorded in November. Rates changed between November and December, so the notebook takes the rate you read at the run.

Claude's own work costs tokens of your plan: roughly 300,000 to 500,000, mostly for the two helpers. For scale, the phase 1 helper used 115,000 tokens to build one smaller script.

## 5. Where the batch stops to ask

1. A check fails, and its fix would change a choice in section 2.
2. The trial run predicts a full run that would take the batch past 15 units.
3. The trial run shows Unsloth cannot do something the plan needs, such as rows with only two actions.
4. A step needs a download, a payment or an action outside this plan.

## 6. Not in this batch

1. The 449 test plays of 2026 wait until the settings stop changing.
2. Condition A's inputs, weights by the gap between the two best actions, and training on every order can each fill a later batch.
3. The earlier study's trees could be retrained on the same games, for a like-for-like comparison.
4. Chrome control and Hugging Face Jobs belong to phase 3 of the workflow.
