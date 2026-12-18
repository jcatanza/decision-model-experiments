# Batch 5: four ways of training a decision model, on PokerBench

Claude wrote this plan on 14 December 2026 for Joseph Catanzarite (request 216, which approved the training-method shortlist of request 174). Nothing in it downloads, runs or spends before Joseph says yes to section 12.

## 1. The batch in brief

A decision model reads a situation and gives a probability to each allowed action. Batches 1 to 4 built decision models for NFL fourth downs. Batch 5 moves to the second testbed, a set of decisions to train and score on. It is PokerBench, poker decisions labelled by solvers, programs that compute the best play. It asks which of four training methods gives the best decision model there.

| Method | What trains | Run on fourth downs? |
|---|---|---|
| Head only | One small layer, the "head", reads the frozen model's internal numbers; the model itself stays as downloaded | Yes, batches 3 and 4 |
| 4-bit LoRA | Small added matrices; the model keeps its own weights as 4-bit numbers | Yes, batches 1 to 3 |
| 16-bit LoRA | The same, with the model's weights kept as 16-bit numbers | No |
| rsLoRA at rank 64 | Four times as many added numbers, under a different scale rule | No |

LoRA (low-rank adaptation) leaves the model's weights unchanged. It trains two thin matrices beside each chosen weight matrix and adds their product to it. A 4-bit number takes a quarter of the memory of a 16-bit number but carries less precision. Section 3 explains rank and rsLoRA.

The batch should cost about 25.3 Colab compute units at 2.33 units an hour, or 29.6 at 2.73. A compute unit is Colab's billing unit, 0.10 USD. I propose a cap of 40 units (4.00 USD). The batch also needs your yes to download PokerBench's training files, 709.6 MB.

## 2. PokerBench in plain words

Each fact is marked CHECKED, with its source, or UNCHECKED. Claude read every source on 14 December 2026 through a web tool that returns quotes or a short summary. A fact read only as a summary says so.

1. **One decision is one moment in a poker hand.** The game is six-player No-Limit Texas Hold'em. The prompt gives the blinds (the forced opening bets), the seats, the player's two cards, the shared cards on the table and every earlier action. It ends by asking for a move. Pre-flop decisions come before any shared card is dealt; post-flop decisions come after the first three, the flop. CHECKED: the paper's example prompt (Table 7); Hugging Face's viewer of the training split, summary.
2. **Here is an example.** In the first training row, the player holds the king of diamonds and the jack of spades after the flop. The solver's move is "bet 18", a bet of 18 in the prompt's chip units. CHECKED: Hugging Face's viewer, summary.
3. **The moves** are fold, check, call, bet an amount, and raise an amount. CHECKED: the dataset card; the paper.
4. **Each decision's legal moves sit in a side file.** Beside each prompt file, a comma-separated file has a column of legal moves. Examples are ['Check', 'Bet 24'] after the flop and ['call', 'fold'] before it. The prompt itself does not list them. CHECKED: the card's column lists; the authors' GitHub README (pokerllm/pokerbench); Table 7 of the paper.
5. **Four facts about those lists are UNCHECKED.** The first is the most moves any decision lists. The second is whether a decision can list two amounts for one kind of move. The third is whether the solver's move always appears in the list. The fourth is whether the two files' rows line up one to one. The rows builder checks all four after the download.
6. **The splits** are in the table below. PokerBench calls its held-out set the test split. This plan keeps that name and uses "test" for nothing else.

| Split | Pre-flop | Post-flop | Total | Status |
|---|---|---|---|---|
| Training | 60,000 | 500,000 | 560,000 by the file names and the paper; 563,200 by Hugging Face's row count | Both CHECKED. The file holding the 3,200 extra rows is UNCHECKED |
| Test | 1,000 | 10,000 | 11,000 | CHECKED: card, paper, row count |
| Validation | none | none | none | CHECKED: the card lists training and test files only |

7. **The authors balanced the test split.** It holds equal shares of four answers: fold, call, check, and bet or raise. To reach that balance, the authors cut down the folds. They also resampled the post-flop training rows toward a balance of answers. The pre-flop training rows keep the solver's own mix. CHECKED: the paper. Whether the authors removed repeated spots between training and test is UNCHECKED; the paper does not say.
8. **The gold answer is the solver's move,** as nfl4th's best action is for fourth downs. A solver is a program that computes a game-theory-optimal strategy, a mix of moves that no opponent can exploit. Pre-flop strategies come from GTO Wizard, a commercial solver site, and post-flop ones from the WASM-Postflop solver. CHECKED: the paper, summary.
9. **Only clear spots made the set.** The authors kept only spots where one move has "greater than 50% probability" in the solver's mix. If the solver bets 70% of the time and checks 30%, the gold answer is the bet. CHECKED: the paper, quoted.
10. **The files store no value for each move.** They hold the solver's move and no expected chips for the other moves. So we cannot score a choice by chips given up, the way fourth downs score win-probability points given up. CHECKED: the card's column lists and the paper. This settles UNCHECKED item 27 of `testbed_facts_12-14-2026-rev02.md`.
11. **The paper reports two scores.** Action accuracy is the share of decisions where the kind of move matches the solver's. Exact match also needs the amount to match. GPT-4 scored 53.55% exact match and 65.54% action accuracy. A fine-tuned Llama-3 with 8 billion weights scored 78.26% and 80.64%. CHECKED: the paper, Table 2.
12. **The paper's "overall" figure is not a mean over its 11,000 decisions.** For GPT-4's exact match, that mean is 52.44%, against the 53.55% reported. The plain mean of its pre-flop 55.00% and post-flop 52.18% is 53.59%. How the paper computed it is UNCHECKED.
13. **The paper's own training** used 30,000 pre-flop and 80,000 post-flop rows (quoted). It ran 5,000 steps of 128 rows at a learning rate of 1e-6 (summary). The paper does not say whether it trained the whole model or used LoRA. It describes no validation split (summary). CHECKED: the paper.
14. **The data carry the Apache-2.0 licence.** The dataset card states it, with no access gate. Revision 7ac61f961c81a50fc0f667820b2fb0e432dfec0d was last changed on 8 January 2026. The authors' GitHub repository shows no licence file. The paper is Zhuang et al., arXiv 2501.08328, and its arXiv page says "AAAI 2025". CHECKED: Hugging Face's API; GitHub; arXiv.

**Batch 5's main score is exact match on our own validation decisions (section 4).** It is the share of decisions where the model's move equals the solver's, amount included. The report also gives action accuracy, each score for pre-flop and post-flop separately, and each by the solver's kind of move. Our models choose among the listed legal moves, while the paper's models wrote their moves freely. So our scores cannot be set beside the paper's 78.26%.

## 3. The choices the batch makes

1. **The base model stays Qwen3.5-4B.** It is `unsloth/Qwen3.5-4B` at revision 3764fa3, the copy batches 1 to 4 used. Its licence is Apache-2.0 (CHECKED: Hugging Face's API). Keeping it means only the testbed and the method change. The 16-bit runs load the same files without converting them to 4-bit numbers, so the batch needs no new model download.
2. **The three LoRA methods use batch 3's letter design.** The prompt lists the legal moves as letters, and the model's probability for each letter is its choice. For example, the prompt ends "A. Check", "B. Bet 24", "Answer:". If the model gives A 0.30 and B 0.70, it bets 24. The moves appear in the order the side file gives them.
3. **Head only reads the same prompt.** The model keeps its weights as 4-bit numbers, as in batches 3 and 4. It records its internal numbers at the prompt's last word piece. A word piece, or token, is the unit the model reads. The model records eight layers, every fourth one, as in batch 4. Keeping 4-bit numbers here reuses batch 4's recording code and compares directly with batches 3 and 4.
4. **The head scores five kinds of move:** fold, check, call, bet and raise. It has one weight per internal number for each kind, plus five offsets: 2,560 × 5 + 5 = 12,805 weights. A move not listed as legal gets no probability.
5. **Each LoRA method trains three models,** with seeds 3407, 3408 and 3409. A seed fixes training's random choices; batch 3's three LoRA models spread from 0.163 to 0.223 points per play. Head only fits once, because its fit has no random part (batch 3, finding 5). Seed 3407 only deals its training rows into five folds.
6. **Seed 3407 draws the rows.** It takes 500 pre-flop and 4,940 post-flop training rows, 5,440 in all. That is 170 steps of 32 rows, the step count of batches 1 to 3, with each row seen once. It also draws 300 pre-flop and 3,000 post-flop validation rows, the test split's one-to-ten mix. The trial uses 200 further training rows and the first 50 validation rows.
7. **Every run keeps batch 4's records:** card energy, word pieces, time per call, memory and cost.

### The settings

| Setting | Head only | 4-bit LoRA | 16-bit LoRA | rsLoRA |
|---|---|---|---|---|
| Model weights stored as | 4-bit numbers | 4-bit numbers | 16-bit numbers (bfloat16) | 16-bit numbers (bfloat16) |
| Rank | none | 16 | 16 | 64 |
| Alpha | none | 16 | 16 | 16 |
| Scale | none | 16 ÷ 16 = 1 | 16 ÷ 16 = 1 | 16 ÷ √64 = 2 |
| Weights trained | 12,805 | 30,474,240 | 30,474,240 | 121,896,960 |
| Learning rate | none: a fit with shrinkage chosen by five-fold cross-check | 2e-4 | 2e-4 | 2e-4 |
| Steps | none | 170 of 32 rows | 170 of 32 rows | 170 of 32 rows |
| Seeds | 3407 (folds only) | 3407, 3408, 3409 | 3407, 3408, 3409 | 3407, 3408, 3409 |

Shrinkage pulls the head's weights toward zero, so the head cannot fit noise. A five-fold cross-check picks its strength: it fits on four fifths of the training rows, scores the fifth, and rotates.

The three LoRA methods share every other setting with batch 3. They switch off dropout, which blanks random numbers during training. The learning rate climbs over 10 warm-up steps, then falls along a cosine curve. Weight decay, 0.01, shrinks the LoRA weights a little at each step.

Each step adds up 4 groups of 8 rows before one update. Gradient checkpointing recomputes parts of each pass to save memory. LoRA trains the same 10 kinds of matrix in the 32 text layers. The loss is −log of the solver's move's probability, taken over the decision's listed letters.

The rank-16 count, 30,474,240, is batch 3's measured count. LoRA's count is the rank times a fixed sum, here 1,904,640, so rank 64 gives 121,896,960. The bfloat16 format is the 16-bit number format that Qwen3.5 needs.

### How rsLoRA differs from LoRA

LoRA adds to each chosen weight matrix the product of two thin matrices, B times A, multiplied by a number called the scale. The rank is the thin side of the two matrices. Plain LoRA divides a setting called alpha by the rank to get the scale. rsLoRA (rank-stabilized LoRA) divides alpha by the square root of the rank instead.

| Rank and alpha | Plain LoRA scale | rsLoRA scale |
|---|---|---|
| Rank 16, alpha 16 (batches 1 to 3) | 16 ÷ 16 = 1 | 16 ÷ 4 = 4 |
| Rank 64, alpha 16 (batch 5's rsLoRA) | 16 ÷ 64 = 0.25 | 16 ÷ 8 = 2 |

1. **Kalajdzievski proposed rsLoRA** in "A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA", arXiv 2312.03732, 28 November 2023. Plain LoRA's scale is α/r; equation 4 gives rsLoRA's as α/√r. He proved that only a scale proportional to 1/√r keeps learning stable as the rank grows. In his runs on Llama 2, plain LoRA reached about the same loss at every rank. Its gradients also collapsed at high ranks. rsLoRA "unlocks improved fine-tuning performance with higher ranks" (Figure 2 caption). CHECKED: the paper.
2. **Hugging Face's peft library turns it on with one switch,** `LoraConfig(use_rslora=True)`. Its documentation for version 0.22.0, the version batch 3 ran, says the option "sets the adapter scaling factor to `lora_alpha/math.sqrt(r)`". Otherwise, "it will use the original default value of `lora_alpha/r`." The default is off. CHECKED: peft's LoRA reference page.
3. **At one rank, rsLoRA is only a different scale.** Rank 64 with alpha 16 under rsLoRA equals plain LoRA at rank 64 with alpha 128.
4. **Alpha stays at 16.** This keeps the alpha of batches 1 and 3, so only the rank and the rule change. Each training step moves A and B by about the same small amount at any scale. So their product moves in proportion to the scale. The peft benchmark's rsLoRA run used alpha 64, a scale of 8. That would move the product about eight times as fast as batch 3's scale of 1. The benchmark paired it with a learning rate of 1e-4, half ours.

## 4. The held-out policy

Nothing trains, tunes or checks on the test split.

1. **The laptop downloads only the four training files.** The four test files, 13.9 MB, stay on Hugging Face, so no step can read them.
2. **Validation rows come from the training files,** apart from the training draw. The rows builder drops any validation row whose prompt also appears in the training draw. The report counts them.
3. **The validation scores choose nothing.** A five-fold cross-check within the 5,440 training rows chooses the head's layer and shrinkage, as in batches 3 and 4. Section 3 fixes the LoRA settings before any run.
4. **One run scores the test split,** after the settings stop changing, for the chosen models only. That run needs your yes and its own download of 13.9 MB.
5. **The paper describes no validation split.** Whether its authors chose among checkpoints, saved copies of a model during training, by test-split scores is UNCHECKED. Our validation scores involve no such choice.

## 5. How the results will be read

1. **The main comparison** sets each LoRA method's mean exact match over three seeds beside head only's score. All use the 3,300 validation decisions.
2. **Each difference gets a range.** Paired differences between methods on the same decisions get 95% ranges from 10,000 bootstrap samples, each a redraw of the decisions with replacement. A t-interval treats each model's score as one sample; it widens each range to count training luck, as in batch 3. On 3,300 decisions, one model's accuracy near 75% has a standard error of 0.75 percentage points. That is the typical gap between a measured and a true accuracy.
3. **Here is an example.** Suppose head only scores 60% and 16-bit LoRA 72%, with a range of +9 to +15 points. Then training the model's weights adds 12 points on poker, where it added nothing measurable on fourth downs.
4. **The comparison answers three questions:**
   - Head only against the best LoRA method: does changing the model's weights help on poker?
   - 4-bit against 16-bit LoRA: does storing the weights as 4-bit numbers cost accuracy? Unsloth's two guides disagree on this.
   - rsLoRA at rank 64 against 16-bit LoRA at rank 16: do more added numbers at the rsLoRA scale help?
5. **Two comparison rows sit beside the methods.** The untrained letter design scores the 3,300 decisions in about 7 minutes. A most-common-move rule costs no compute units. For each decision, it picks the legal move whose kind the solver chose most often in the training draw.
6. **A cost table** gives each model's seconds per step, peak memory, card energy and compute units.

**These results will not show four things.**

1. They cannot tell whether the rank or the rule drives any rsLoRA difference, because the run changes both.
2. They will not reproduce the peft benchmark's rsLoRA gain, which compared a scale of 8 with a scale of 2 at rank 64.
3. They cannot show how the methods rank with more data. The 5,440 training rows are 4.9% of the paper's 110,000-row training set. Counted as rows passed through training, 5,440 are 0.85% of the paper's 640,000.
4. They cannot show any effect of move order, because every prompt lists the moves in one fixed order.

## 6. The survey's claims that bear on these four methods

The PEFT survey (`peft_survey_12-13-2026-rev01.md`) marked eleven claims UNCHECKED. Its items 1, 2, 3, 4, 5, 6, 8 and 11 bear on batch 5 and appear below, with its other relevant claims. Items 7, 9 and 10 concern other methods. Here a "run record" is the measurement file a Colab run saved to Drive.

| Survey claim | Verdict | Source |
|---|---|---|
| LoRA trains 30.5 million weights at rank 16 and 121.9 million at rank 64 (an estimate resting on two matrix sizes, unchecked item 1) | CONFIRMED: batch 3 counted 30,474,240 at rank 16, exactly 1,904,640 × 16 | Batch 3 run record, letter design, seed 3407 |
| Unsloth's default head has about 20 million weights (item 2) | DOES NOT APPLY: batch 5's head has 12,805 weights. Batch 3's report puts Unsloth's head at 32 million, so the estimate was low | Batch 3 report |
| Qwen3.5-4B has about 4.5 billion weights with its vision part, about 9 GB in bfloat16 (item 3) | SLIGHTLY LOW: 4,659,865,088 weights, 9.32 GB in bfloat16 | Hugging Face's API, revision 3764fa3 |
| The peft benchmark's times may include evaluation (item 4) | PARTLY CHECKED: the survey's 16.1 minutes is the files' training time (965.5 and 966.7 seconds). Their total time is 1,159.7 and 1,185.7 seconds. The files do not say whether the training time leaves out evaluation | The two rank-64 result files |
| At rank 64, plain LoRA scored 0.474 and rsLoRA 0.513, one seed each; 16.1 minutes; 22.6 GB peak | CONFIRMED, with a caveat the survey missed. Plain LoRA used alpha 128 (scale 2); rsLoRA used alpha 64 (scale 8). Both trained only two attention matrices per layer (query and value), at learning rate 1e-4, on peft 0.19.2.dev0, 15 July 2026. The gain compares two scales at one rank | `lora--llama-3.2-3B-rank64.json` and `-rank64-rslora.json` in peft's `method_comparison` folder |
| rsLoRA scales by alpha/√rank in place of alpha/rank | CONFIRMED | rsLoRA paper, equation 4; peft 0.22.0 documentation |
| peft turns rsLoRA on with `use_rslora` | CONFIRMED | peft 0.22.0 documentation |
| rsLoRA "costs nothing extra in memory or time" | TRUE AT ONE RANK ONLY. Batch 5's rank 64 holds 1.46 GB more training state than rank 16, and the paper says higher ranks cost more training compute | rsLoRA paper; section 7 |
| Which peft version Colab installs beside the pinned Unsloth (item 8) | CONFIRMED: 0.22.0, recorded in batch 2's version list; batch 3 ran it too | Batch 2 and 3 run records |
| Unsloth's Qwen3.5 guide lists "4B: 10GB" for 16-bit LoRA | CONFIRMED in summary; the page gives no prompt length or batch size | Unsloth Qwen3.5 fine-tuning guide |
| Unsloth advises against 4-bit training on Qwen3.5 and gives no reason for dense models (item 6) | Advice CONFIRMED in summary. "No reason" CONTRADICTED: the summary says the page cites larger-than-normal quantization differences, for dense and mixture-of-experts models. The web tool gave no exact words | Unsloth Qwen3.5 fine-tuning guide |
| "Qwen3.5-4B reached 76% in 10 minutes on an L4", with the model loaded as 4-bit numbers | Quote CONFIRMED. Item 5 stays UNCHECKED: the page names no measure, data set or row length, and does not say whether loading counts | Unsloth decision-model guide |
| The L4's peak bfloat16 speed is about 120 trillion operations a second without sparsity, a speed-up for matrices with many zeros (item 11) | CONFIRMED: 242 with sparsity, and "one-half lower without sparsity". Batch 5's estimates use measured step times instead | NVIDIA's L4 page |
| 16-bit LoRA needs about 12 to 17 GB | CONSISTENT: section 7 gives 13.3 GB at batch 3's prompt length | Section 7 |
| 4-bit LoRA needs about 7 to 12 GB | CONSISTENT: batch 3 measured 8.43 GB at its peak, 9,558 MiB on the card | Batch 3 run record |
| Head only takes about a third of LoRA's time | CONTRADICTED: batch 3's recording and fit took 208 seconds against 1,768 seconds of LoRA training, 12%. Card energy was 11% | Batch 3 report, Table 6 |
| 4-bit LoRA steps run slower than 16-bit ones | UNCHECKED; the trial measures it | None yet |

## 7. Memory: does 16-bit LoRA fit an L4?

Yes. At the expected prompt length, rsLoRA at rank 64, the largest of the three, needs about 20.9 GB of the card's 24.15 GB. Colab reported the L4's memory as 23,034 MiB, which is 24.15 GB. NVIDIA's page says 24 GB.

The arithmetic starts from batch 3's measured 4-bit LoRA run. All sizes are in GB of 10^9 bytes.

1. **The weights take 9.32 GB.** In bfloat16, the model takes 4,659,861,248 × 2 bytes, plus 3,840 numbers at 4 bytes each.
2. **The training state takes 0.49 GB or 1.95 GB.** Each LoRA weight takes 16 bytes. It needs 4 for itself, 4 for its gradient (the direction training moves it) and 8 for the optimizer's two running averages. Rank 16 needs 30,474,240 × 16 bytes = 0.49 GB. Rank 64 needs 1.95 GB.
3. **Everything else took 3.46 GB in batch 3.** Batch 3's peak held 8.43 GB. Take away its 4-bit weights, 4.49 GB, and its training state, 0.49 GB, and 3.46 GB remains. That covers the working numbers for 8 prompts of 157 word pieces. It includes space for unpacking 4-bit numbers, which 16-bit runs do not need, so it overstates their need.
4. **Longer prompts need more.** I scale the 3.46 GB by prompt length. PokerBench's training files hold about 1,109 bytes per row for batch 5's mix. Take off 40 to 60 bytes of file layout and count 3.5 to 4 characters per word piece. Adding about 25 for the listed moves and template gives 287 to 330 word pieces. I use 300, an ESTIMATE the trial measures.
5. **The card adds overheads.** Batch 3's card kept 1.158 bytes for every byte in use (9.76 GB against 8.43 GB). The card's own working space added 0.26 GB more.

| Prompt length, word pieces | 16-bit LoRA, rank 16 | rsLoRA, rank 64 | Room left for rsLoRA |
|---|---|---|---|
| 157 (batch 3) | 15.62 GB | 17.31 GB | 6.84 GB |
| 300 (expected) | 19.25 GB | 20.94 GB | 3.21 GB |
| 400 | 21.80 GB | 23.49 GB | 0.66 GB |

Above about 426 word pieces, rsLoRA at rank 64 would not fit with 8 prompts at a time. The trial measures each method's peak. If any peak passes 21 GB, all three LoRA methods switch to 4 prompts at a time. They then add up 8 groups per step, still 32 rows per step. At 400 word pieces, rsLoRA would then need 18.40 GB.

## 8. Expected cost

**A training step should take about 19.8 seconds.** Batch 3's 4-bit LoRA took 10.40 seconds per step of 32 prompts averaging 157 word pieces. In batch 2, Unsloth's step time grew in step with prompt length: prompts 1.145 times longer took 1.143 times as long. So I scale by length: 10.40 × 300 ÷ 157 = 19.8 seconds per step. I assume the same for 16-bit LoRA and rsLoRA; the trial measures each.

**A decision should take about 0.14 seconds.** Batch 3 recorded 2,704 plays in 172 seconds, 8 at a time. Scaled by length, that gives 0.121 seconds per row. A LoRA model takes 1.15 times as long, as in batch 3 (0.39 against 0.34 seconds per decision), so 0.140 seconds.

| Part | Minutes |
|---|---|
| One LoRA model: 170 steps (56.2), scoring 3,300 decisions (7.7), loading and saving (1) | 64.9 |
| Head only: recording 8,740 rows (5,440 training and 3,300 validation) | 17.7 |
| Untrained letter design on 3,300 decisions | 6.7 |
| Each run's setup (5) and model loading (2) | 7 |

The full run comes in three parts of about 3.4 to 3.8 hours each. One 10.5-hour Colab session risks a disconnection, and separate parts let me check costs between them.

| Run | What it holds | Minutes | Units at 2.33 an hour | Units at 2.73 an hour |
|---|---|---|---|---|
| Trial | Setup, both model loads, 10 steps of each LoRA method, 50 validation decisions each, 250 rows recorded | 21.9 (up to 30) | 0.85 (up to 1.17) | 1.00 (up to 1.36) |
| Part 1 | Head-only recording, the untrained design, 4-bit LoRA with three seeds | 226.0 | 8.78 | 10.28 |
| Part 2 | 16-bit LoRA with three seeds | 201.6 | 7.83 | 9.17 |
| Part 3 | rsLoRA at rank 64 with three seeds | 201.6 | 7.83 | 9.17 |
| **Full run** | Parts 1 to 3 | **629.2 (10.5 hours)** | **24.43** | **28.63** |
| **Trial and full run** | | | **25.28** | **29.62** |

I rounded each figure from unrounded times, so the parts may not add exactly to the totals.

**Two rates are on record.** You gave 2.33 units an hour; batch 1's plan dates it to November, with no day. Batches 1 to 3 recorded 2.73 units an hour, typed from Colab's page at each run, most recently on 14 December. I give both, and I set the cap from 2.73.

**I propose a cap of 40 compute units (4.00 USD).** It covers the full run at 1.3 times its expected time at 2.73 an hour, 37.22 units. The factor 1.3 covers prompts of 390 word pieces at the same speed per word piece. It adds one trial of 30 minutes, 1.36 units, for 38.58 in all, rounded up to 40. A rerun of a whole part would pass the cap, so it needs your yes.

**Update, 15 December 2026: you raised the cap from 40 to 45 compute units (4.50 USD), in request 300.** Every prediction of the full run from the trial passed 40. The trial's measured speeds, at 2.73 units an hour, predict the full run at 40.32 units (low), 41.21 (central, 905.8 minutes) and 42.82 (high). Colab billed the trial 0.74 units, so the batch comes to 41.06, 41.95 and 43.56 units. That leaves 3.94, 3.05 and 1.44 units under the new cap. The full run's notebooks count the trial's 0.74 units as spent before them.

**The budget holds 200 units.** Batches 1 to 3 spent 15.06, and batch 4's cap holds back 6, which leaves 178.94. After batch 5's cap, 138.94 would remain.

**The other costs are small.** The laptop fits the head and calls no model, so it costs no units. Google Drive takes about 2.9 GB in all. Six rank-16 models take 122 MB each, as in batch 3, and three rank-64 models about 488 MB each, 2,196 MB together. The recorded numbers take 716 MB. My own work would take about 300,000 to 500,000 tokens, mostly one helper's (ESTIMATE).

## 9. Downloads to approve

| What | Where | Size | Licence | Source and checks |
|---|---|---|---|---|
| PokerBench's four training files, revision 7ac61f9 | The laptop, `~/data/pokerbench`, outside git | 709,636,483 bytes (709.6 MB) | Apache-2.0 on the dataset card; no access gate | huggingface.co/datasets/RZ412/PokerBench. The files are CSV and JSON, with no Python files. Three carry SHA-256 fingerprints on Hugging Face and the fourth a git fingerprint. The download checks each and records every file's SHA-256 |
| PokerBench's four test files | Not downloaded in batch 5 | 13,889,707 bytes | Same | Wait for the single test-split run |
| `unsloth/Qwen3.5-4B` at 3764fa3 | Colab, as before | 9.35 GB | Apache-2.0 | No new download: batches 1 to 4's pinned copy |
| Packages | Colab | none new | | Batch 3's versions: transformers 5.2.0, peft 0.22.0, accelerate 1.16.0, bitsandbytes 0.51.0, torch 2.8.0 |

The four training files are these:

| File | Bytes |
|---|---|
| `postflop_500k_train_set_prompt_and_label.json` | 560,607,497 |
| `postflop_500k_train_set_game_scenario_information.csv` | 84,093,294 |
| `preflop_60k_train_set_prompt_and_label.json` | 59,245,299 |
| `preflop_60k_train_set_game_scenario_information.csv` | 5,690,393 |

## 10. The steps

### On the laptop, with no model calls

1. After your yes, download the four training files at revision 7ac61f9 and check their fingerprints.
2. Count the rows in each file, and find the 3,200 extra training rows.
3. Check that the two files line up and that each legal list holds the solver's move.
4. Count the most moves per decision and the repeated prompts.
5. Draw the training, validation and trial rows with seed 3407, and record each rows file's SHA-256.
6. Build the trial notebook and the three part notebooks from batch 3's and batch 4's builders. Add the 16-bit load, the `use_rslora` switch and the 4-prompt fallback.
7. Write tests with a small made-up model, including one that the head never gives a probability to an unlisted move.
8. Run the check command and `/code-review high`, then commit and open pull request 7 under the standing approval.
9. Copy the notebooks and rows files into Drive, give you the trial's link, and start a watcher.

Steps 2 to 8 go to one background helper. Batch 5 reuses batch 4's recording cells and laptop fitter, so the helper starts from pull request 6's branch.

### On Colab

10. **You start the trial.** Claude reads its step times, peak memory per method, falling losses and costs, then predicts the full run.
11. **You start parts 1, 2 and 3, one at a time.** Claude checks each part's cost before you start the next.

### On the laptop again

12. Claude fits the head, scores every model and writes the report.

## 11. When the batch stops and asks

1. A data check in steps 2 to 4 fails in a way that changes a choice in section 3.
2. The trial predicts a batch above 40 units. It did, and you raised the cap to 45 on 15 December 2026 (section 8).
3. A method's trial peak passes 21 GB even with 4 prompts at a time.
4. A training loss rises, or stops being a number, during the trial.
5. Any step would need the test split, another download or a payment.

## 12. What you approve

1. **The download:** Claude may download PokerBench's four training files, 709.6 MB, to the laptop (section 9).
2. **The cap:** the trial and the three-part full run may spend up to 40 compute units, 4.00 USD (section 8). On 15 December 2026 you raised it to 45 units, 4.50 USD.

A yes to both also accepts the choices in section 3 and the held-out policy in section 4.
