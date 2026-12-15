# Batch 4: what the frozen model knows, at three sizes

Claude wrote this plan on 14 December 2026 for Joseph Catanzarite (request 196). In batch 3, the frozen model with a one-layer head gave up 0.177 points per play on the 651 held-out plays of 2025. That matched Unsloth's model, 0.194, and our LoRA-trained letter design, 0.196. "Frozen" means the model's weights stay as downloaded; a single small layer reads the model's internal numbers and learns to choose. The frozen model costs little and gives the same result on every seed, so batch 4 builds on it.

## 1. The batch in brief

Batch 4 asks three questions:

1. **Does the frozen model still do well without nfl4th's two numbers?** It reads Condition A's inputs, the game state alone, beside Condition B's. In batch 2, Unsloth's model lost about half its lead over the heuristic rules without those numbers.
2. **Does the model's size matter?** It runs Qwen3.5 at three sizes: 0.8, 4 and 9 billion weights. The project plan names these three.
3. **Which layer's numbers should the head read?** Batch 3 read only the last layer. One pass can record several layers at almost no extra cost.

Colab only records the models' internal numbers; no model trains. The laptop then fits every head from the saved numbers.

| Model | Revision, pinned | Layers | Hidden numbers per layer | Conditions |
|---|---|---|---|---|
| unsloth/Qwen3.5-0.8B | 23c69c5 | 24 | 1,024 | A and B |
| unsloth/Qwen3.5-4B | 3764fa3, batch 3's | 32 | 2,560 | A and B |
| unsloth/Qwen3.5-9B | 005429c | 32 | 4,096 | A and B |

## 2. The choices the batch makes

1. **Each model records eight layers.** The 4B and 9B models record every fourth layer: 4, 8 and so on to 32. The 0.8B model records every third: 3, 6 and so on to 24. The last layer is the one batch 3 read.
2. **Every model reads batch 3's prompt.** It lists the actions as A, B and C, and ends where the model would answer. Condition A's prompt drops the two estimates.
3. **Batch 4 fits one head per model, condition and layer.** That makes 3 models × 2 conditions × 8 layers = 48 heads. Each head is batch 3's layer of one weight per hidden number per action, plus three offsets.
4. **The training games choose.** A 5-fold cross-check within the 2,704 training plays picks each head's shrinkage strength, as in batch 3. It also picks the best layer for each model and condition. Shrinkage pulls the weights toward zero, so a head cannot fit noise.
5. **The held-out plays only score.** Every head is scored on the 651 held-out plays of 2025, but those scores choose nothing. No 2026 play is read.
6. **One seed is enough.** The frozen model's fit has no random part, so seeds would repeat one model. Seed 3407 deals the training games into folds.
7. **The laptop fits the heads, which needs your yes.** It fits them the heads from the saved numbers and calls no language model. Our rule says the laptop runs no model, so this needs your approval.

## 3. What every run records

You asked for every available measure of energy, tokens, cost, latency and time per model call. A model call here is one forward pass: the model reads a prompt and writes nothing. Each run saves the items below to its own Drive folder. "Measured" means the card or the clock reports it; "estimated" means a program infers it.

| Measure | What is recorded | How | Measured or estimated |
|---|---|---|---|
| Card energy, exact | The card's own energy counter, read at the start and end of every phase and every call | NVML's total-energy counter, in millijoules | Measured, if the L4 exposes it; the trial checks |
| Card power trace | Every reading, once a second, saved as a file: power, memory, use, clock speed, temperature, power limit | nvidia-smi | Measured |
| Idle power | 30 seconds of the card's power before each model loads | nvidia-smi and the counter | Measured |
| Machine energy | Card, processor and memory, per phase | CodeCarbon 3.3.3, offline | Card measured; processor and memory estimated |
| CO2-equivalent | Per phase, per decision and per 1,000 input tokens | 384 g per kWh, the paper's US average | Computed from the above |
| Input tokens | Word pieces per prompt, per batch with padding, and per run | The model's tokenizer | Measured |
| Output tokens | Zero: the model writes no text | Stated in the record | Not applicable |
| Latency, one call | Seconds for each of 100 held-out plays read one at a time, after 5 warm-up calls | Clock, with the card synchronized | Measured |
| Throughput | Seconds per batch of 8 and per play, for every play | Clock, with the card synchronized | Measured |
| Time per phase | Download, load, warm-up, recording, latency test and saving | Clock | Measured |
| Memory | Card peak per phase, model size in memory, system memory | PyTorch and nvidia-smi | Measured |
| Downloads | Bytes and seconds per model, and every file's SHA-256 | Clock and file sizes | Measured |
| Cost | Compute units and USD per phase, per run and per batch; per 1,000 decisions; per million input tokens | The rate you type, times the time | Computed |
| Laptop fitting | Wall time and processor time per head; machine energy | Clock, the process's own counters, CodeCarbon | Times measured; energy estimated |
| Setup | Card, driver, CUDA, package versions, notebook commit | The notebook | Recorded |

Each call's record holds its start and end times, its play, its batch size, its word pieces and its card energy. A later report can then rebuild any total from the saved calls.

## 4. How the results will be read

1. **The 4B model's last layer on Condition B must reproduce batch 3.** Batch 3's frozen model gave up 0.177 points per play. A result within 0.005 checks the laptop fitting.
2. **Condition A against Condition B:** the report gives, for each model, the gap in points given up per play, with its 95% range from redrawing whole games.
3. **Size:** the report sets each model's best layer, chosen by the cross-check, beside its points given up and its cost per decision.
4. **Layers:** a plot shows points given up by layer, with one line per model and condition.
5. **Cost against quality:** a table sets points given up beside card energy, seconds and USD per decision, for each model.

For example, suppose the 0.8B model gives up 0.20 and the 9B model 0.17, at one tenth of the 9B's energy. Then the smallest model would be the better choice for an organization running its own.

## 5. The steps

### On the laptop, with no model calls

1. **Build the recording notebook** from batch 3's cells: several layers per pass, the energy counter, the per-call records and the latency test.
2. **Build the laptop fitter and its report script.** They fit the 48 heads, choose by cross-check, score the held-out plays and draw the plots.
3. **Write tests** with a small made-up model and made-up numbers.
4. **Run the checks, review the code, commit and open pull request 5.**
5. **Copy the notebooks into Google Drive,** give you their direct links, and start a watcher.

I would build steps 1 to 4 with one background helper, so we can talk meanwhile. I'd verify its work before showing it to you.

### On Colab

6. **You start the trial.** It runs all three models on 50 training plays and 50 held-out plays, both conditions. It checks the energy counter, the 9B model's memory and the download times.
7. **Claude checks the trial,** fits trial heads on the laptop, and predicts the full run's cost.
8. **You start the full run.**

### On the laptop again

9. **Claude fits the 48 heads, checks the batch 3 reproduction, and writes the report.**

## 6. Expected cost

The recording runs in batches of 8 plays. Batch 3 measured 0.064 seconds per play that way on the 4B model, against 0.34 seconds one play at a time. That is why this estimate is lower than the outline's 151 minutes, which assumed one play at a time.

The 9B model's speed is assumed to scale with its weights: 2.1 times the 4B's. The 0.8B model's is assumed at 0.4 times, because fixed costs remain.

| Part | Minutes |
|---|---|
| 0.8B: recording both conditions, and the latency test | 3.3 |
| 4B: recording both conditions, and the latency test | 8.2 |
| 9B: recording both conditions, and the latency test | 17.3 |
| Setup and the three downloads | 6 |
| Loading the three models | 3 |
| Idle power readings | 1.5 |
| **Full run** | **about 39, or 59 with 50% margin** |

| Run | Compute units | USD |
|---|---|---|
| Trial | 0.5 to 0.8 | 0.05 to 0.08 |
| Full run | 1.8 to 2.7 | 0.18 to 0.27 |
| **Cap for the batch** | **6** | **0.60** |

**Laptop fitting:** the laptop fits 48 heads, each 41 times: 8 strengths × 5 folds, plus the final fit. The trial measures their time. I expect under an hour of laptop processor time in all, and no compute units.

**Drive:** the recorded numbers take about 1.65 GB, stored as 32-bit numbers.

**My work:** I expect about 250,000 to 400,000 tokens, most of them the helper's.

## 7. Downloads to approve

| What | Where | Size | Checks |
|---|---|---|---|
| unsloth/Qwen3.5-0.8B at 23c69c53358a07516b5827588b3fdb12ae78fd65 | Colab only | 1.78 GB, 16 files | No Python files; Apache-2.0; SHA-256 of every file recorded |
| unsloth/Qwen3.5-9B at 005429cee5cb648998cf2b70eebdd83175989c9a | Colab only | 19.34 GB, 19 files | No Python files; Apache-2.0; SHA-256 of every file recorded |
| unsloth/Qwen3.5-4B at 3764fa359b9082ea5a1e4a5e3ac3aaf6e9671636 | Colab only | 9.35 GB | Batch 3's pinned copy |
| The CodeCarbon package, version 3.3.3 | The laptop | A Python package | For the laptop fitting's energy estimate |

I read the file lists and model settings from Hugging Face's public pages on 14 December, without downloading any weights.

## 8. When the batch stops and asks

1. A check fails in a way that changes one of the choices in section 2.
2. The 4B reproduction misses batch 3 by more than 0.005 points per play.
3. The batch would pass 6 compute units.
4. The 9B model does not fit on the L4 in 4-bit numbers.
