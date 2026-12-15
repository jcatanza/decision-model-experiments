# Batch 3: does our own build match Unsloth's?

Claude wrote this plan on 14 December 2026 for Joseph Catanzarite (request 186). It is stage 2b of the project plan. Nothing in it runs before Joseph approves it.

## 1. The batch in brief

Unsloth's decision model gave up 0.194 points per play with Condition B's inputs, averaged over three seeds. It does so with a decision head of 32 million weights that Unsloth adds on top of Qwen3.5-4B. Batch 3 builds a decision model ourselves with the Hugging Face libraries and asks two questions:

1. Does a model with no added head, which reads the probability of each action's letter, match Unsloth's score?
2. How much of the score does the frozen model already give, before LoRA trains it?

Every run uses Condition B's inputs, the same 2,704 training plays and the same 651 held-out plays as batches 1 and 2.

| Run | Design | Seeds | Why |
|---|---|---|---|
| 0 | The letter design, untrained | none | The starting point, on the same plays |
| 1 to 3 | The letter design, trained with LoRA | 3407, 3408, 3409 | The test itself |
| 4 to 6 | The frozen model with a one-layer head | 3407, 3408, 3409 | The lower bound: no LoRA at all |
| Reference | Unsloth's decision model, from batches 1 and 2 | 3407, 3408, 3409 | Gave up 0.177, 0.200 and 0.203 |

**The letter design** lists the actions with letters, then reads the model's own probability for each letter. For example, a play's prompt ends with "A. Attempt a field goal", "B. Punt", "C. Try for a first down" and "Answer:". If the model gives A 0.10, B 0.70 and C 0.20, it chooses to punt.

Training lowers −log of the best action's probability, taken over the play's two or three letters. It adds no weights beyond LoRA's. The earlier study read its decision models, Nimble and Tev1, this way.

**The frozen-model design** leaves the model as downloaded. One pass over every play records the model's last list of 2,560 numbers at the end of the prompt. A single layer of 7,683 weights then turns those numbers into a score for each action. It trains in seconds, so its three seeds cost almost nothing.

## 2. The choices the batch makes

1. **Our own build uses no Unsloth code.** It uses transformers 5.2.0, peft 0.22.0, accelerate 1.16.0, bitsandbytes 0.51.0 and torch 2.8.0. These are the versions Colab installed under Unsloth in batch 2, so only the design changes.
2. **The model is the one batches 1 and 2 used.** It is `unsloth/Qwen3.5-4B` at revision 3764fa3, checked against the same SHA-256 fingerprints. It loads in 4-bit numbers, as before.
3. **LoRA's settings are batch 1's.** They are rank 16, alpha 16 and no dropout, with batches of 8 plays and 4 accumulation steps. Training uses 10 warm-up steps, learning rate 2e-4, a cosine schedule, weight decay 0.01 and two passes, 170 steps.
4. **LoRA trains the same layers as Unsloth's.** I do not yet know Unsloth's default list of layers. The build reads it from Unsloth's pinned source and copies it.
5. **The actions appear in the order Unsloth used:** field goal, punt, trying for a first down. Every order then gives one prompt, as in batches 1 and 2. A later batch can train on every order.
6. **The training loop is our own, in plain PyTorch.** It replaces Unsloth's trainer, so we control the loss. The loss is plain cross entropy over the actions, as in Unsloth's default.
7. **The report gives calibration two ways.** The report gives the raw probabilities, as batch 2 did. It also fits one temperature by Unsloth's two-fold cross-check on the held-out plays; a temperature never changes a choice.
8. **Everything else is batch 2's.** That covers the rows, the split by game, the scorer, the two energy trackers, the card's power read every second, the form boxes for the rate and balance, and the saving of each run before its metrics.

## 3. How the results will be read

1. **If the letter design's mean is within about 0.03 of 0.194,** our build matches Unsloth's. The 32-million-weight head would then add nothing we can measure. Unsloth's own three seeds spread 0.026, from 0.177 to 0.203.
2. **If the letter design gives up clearly more,** Unsloth's head does work that letters cannot. Batch 4 would then build a head of our own.
3. **The frozen-model design** shows how much the downloaded model knows. For example, if it gives up 0.25 and the trained letter design 0.19, LoRA training adds 0.06.
4. **The untrained letter design** links to the earlier study. On its 200 test plays of 2026, the same untrained reading gave up 0.67. Run 0 gives the figure on our 651 plays.

## 4. The steps

### On the laptop, with no model calls

1. **Write our own build:** the prompt with letters, the letter scorer, the training loop, the frozen-model pass and the one-layer head.
2. **Write tests that use a small fake model.** One test checks that the letter scorer reads the right word piece for each letter.
3. **Extend the notebook builder** for batch 3, reusing batch 2's cells for setup, energy and metrics.
4. **Extend the comparison script** to compare designs as well as conditions.
5. **Run the checks, review the code, commit and open pull request 4.**
6. **Copy the notebooks into Google Drive,** give you their direct links, and start a watcher.

### On Colab

7. **You start the trial.** It scores the untrained model on the 50 trial plays and trains the letter design for 10 steps. It also runs the frozen-model design, trained on 200 training plays and scored on the 50 trial plays.
8. **Claude checks the trial** and predicts the full run's cost from its time per step.
9. **You start the full run.** It runs the seven runs in the table above.

### On the laptop again

10. **Claude scores every run, compares the designs with Unsloth's and writes the report.**

## 5. Expected cost

Our build runs without Unsloth's fast code. I did not measure how much slower that is, so the table assumes 1.5 to 3 times batch 2's 6.4 seconds per step. The trial measures it.

| Part | Time | Compute units |
|---|---|---|
| Trial: setup, untrained scoring, 10 steps, frozen-model pass | 15 to 25 minutes | 0.7 to 1.2 |
| Full run: setup and download | about 5 minutes | about 0.25 |
| Full run: the untrained model on 651 plays | about 3 minutes | about 0.15 |
| Full run: each letter-design model (training 27 to 54 minutes) | 35 to 65 minutes | 1.6 to 3.0 |
| Full run: the frozen-model pass and three heads | 5 to 10 minutes | 0.25 to 0.5 |
| **Batch 3 in all** | **2.2 to 4.0 hours** | **6.2 to 11.1** |

1. **The cap is 16 compute units,** or 1.60 USD. That leaves room to rerun one letter-design model.
2. **Batches 1 to 3 together** would use about 16 to 21 of the project's 200 units.
3. **Each saved LoRA adapter** takes about 65 to 130 MB of Google Drive, by my estimate. The frozen-model heads take under 1 MB.
4. **My own work** would use about 250,000 to 400,000 tokens, with no helpers. Batch 1's two helpers used 538,884.

## 6. When the batch stops and asks

1. A check fails in a way that changes one of the choices in section 2.
2. The trial's time per step predicts a batch above 16 units. That happens at about 35 seconds a step.
3. The model fails to load in 4-bit numbers without Unsloth.
4. Unsloth's default layers for LoRA cannot be read from its pinned source.
