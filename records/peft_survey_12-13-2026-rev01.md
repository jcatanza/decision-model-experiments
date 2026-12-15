Written on 13 December 2026 by a research helper for Joseph Catanzarite (request 174).

# Parameter-efficient fine-tuning methods for the decision models, as of 13 December 2026

Parameter-efficient fine-tuning (PEFT) trains a small set of new or chosen weights and leaves most of a language model frozen. This survey covers the PEFT methods that could train the decision models in stage 3. A decision model here is one forward pass of Qwen3.5-4B plus a small decision head that scores 2 or 3 options.

Three sources carry most of the evidence:

1. The Hugging Face `peft` library, current release v0.22.0 of 19 November 2026, and its release notes back to January 2026.
2. The `peft` method-comparison benchmark. It trains Llama-3.2-3B on the MetaMathQA maths set with one method at a time and records peak memory, training time and test accuracy. Its runs are dated July to November 2026.
3. The Unsloth source at the pinned commit `af8f6be4742b880b79d6f9e2022535c6f741ce7b` (committed 13 December 2026, 02:16 UTC), read file by file through the GitHub interface.

## 1. Shortlist for stage 3

The shortlist keeps to what the pinned Unsloth commit can train without new code, plus one method that needs only a hand-built optimizer.

| Rank | Method | Role in stage 3 | Runs in pinned Unsloth? |
|---|---|---|---|
| 1 | Head only, base frozen | Lower bound | Yes: `FastDecisionModel.freeze_backbone` |
| 2 | Plain Low-Rank Adaptation (LoRA), 16-bit base | Baseline | Yes |
| 3 | Quantized LoRA (QLoRA), 4-bit base | Tests the memory saving against any accuracy loss | Yes, with a conflict in Unsloth's own advice (see below) |
| 4 | Rank-stabilized LoRA (rsLoRA) at a higher rank | Tests whether more rank helps when the scale is fixed | Yes: `use_rslora=True` passes through |
| 5 | LoRA+ (a separate learning rate for one LoRA matrix) | Tests the optimizer side at no memory cost | Only with a hand-built optimizer |

The reasons, one per method:

1. **Head only.** It shows how much the backbone must change at all. If LoRA beats it by little, the head does most of the work. It is the cheapest run: no backward pass through the backbone.
2. **Plain LoRA.** Every other method is defined as a change to it. It is the default path of `FastDecisionModel.get_peft_model`.
3. **QLoRA.** Unsloth's decision-model guide trains Qwen3.5-4B with `load_in_4bit = True`. Unsloth's Qwen3.5 fine-tuning guide says the opposite: "It is not recommended to do QLoRA (4-bit) training on the Qwen3.5 models, no matter MoE or dense." Stage 3 can settle this for our rows at the cost of three seeds.
4. **rsLoRA.** It changes one number, the scale of the update, so it costs nothing extra in memory or time. In the `peft` benchmark it raised test accuracy at rank 64 from 0.474 (plain LoRA) to 0.513 (rsLoRA), in one seed. That gap is the kind stage 3 can test properly with three seeds.
5. **LoRA+.** It changes only the optimizer, so memory and time match LoRA. The `DecisionTrainer` accepts a ready-made optimizer, so it needs no change to Unsloth. It does need care: the hand-built optimizer must keep the head's own learning rate.

**Reserve.** Weight-Decomposed Low-Rank Adaptation (DoRA) is the most cited LoRA variant. The pinned commit refuses it for decision models: `use_dora` raises `NotImplementedError`. Partial Connection Adaptation (PaCA) is the newest method with a measured memory saving. Neither runs in the pinned Unsloth path. Either would need a direct `peft` call on the backbone, and the save and load code for that route is unchecked.

## 2. Table of all methods

Notes on the columns:

- "Parameters" counts trainable weights for Qwen3.5-4B with every linear layer of the 32 text layers adapted. These counts are my arithmetic from the model's published configuration. They are ESTIMATES (see section 4.1).
- "Benchmark" figures come from the `peft` method-comparison runs on Llama-3.2-3B. Those runs used an NVIDIA L40S card with 48 GB, 4 rows per step, rows up to 768 tokens, 5,000 steps, no gradient checkpointing, one seed. Most LoRA-family runs adapted only two attention matrices (`q_proj`, `v_proj`). The figures compare methods with each other. They do not predict our L4 numbers.
- "L4" figures are ESTIMATES for our setting unless marked as measured: Qwen3.5-4B, 2,700 rows of about 200 tokens, 32 rows per step, bfloat16, one 24 GB L4 card.

| Method | What it trains (Qwen3.5-4B) | Evidence, with date | `peft` v0.22.0 | Pinned Unsloth, decision path | L4 memory and time per epoch | Fit for a 2- or 3-option decision head |
|---|---|---|---|---|---|---|
| Head only | The decision head only; about 20 million weights (ESTIMATE) | Unsloth `freeze_backbone`, in the pinned source | Not a `peft` method | Yes | About 10 to 13 GB with a 16-bit base; about 2 to 10 minutes (ESTIMATE) | Good lower bound; no generation |
| LoRA | Two small matrices per linear layer; 30.5 million at rank 16, 121.9 million at rank 64 (ESTIMATE) | Hu et al., arXiv 2106.09685, 17 June 2021 | Yes | Yes (default, rank 64) | About 12 to 17 GB, 16-bit base; 10 to 60 minutes (ESTIMATE) | Good; trains with the head in one pass |
| QLoRA | Same as LoRA; base stored in 4-bit | Dettmers et al., arXiv 2305.14314, 23 May 2023 | Yes, through bitsandbytes | Yes (`load_in_4bit=True`) | About 7 to 12 GB; slower than 16-bit LoRA (ESTIMATE). Measured: 76% accuracy "in 10 minutes on an L4" for a 60-step run in Unsloth's guide | Works; Unsloth's two guides disagree on whether to use it for Qwen3.5 |
| rsLoRA | Same as LoRA; the update is scaled by alpha divided by the square root of rank | Kalajdzievski, arXiv 2312.03732, 28 November 2023 | Yes (`use_rslora`) | Yes | Same as LoRA | Good; matters most at rank 64 or higher |
| LoRA+ | Same as LoRA; matrix B gets a higher learning rate than matrix A | Hayou, Ghosh and Yu, arXiv 2402.12354, 19 February 2024 | Yes (`create_loraplus_optimizer`) | Not built in; needs a hand-built optimizer | Same as LoRA | Good, if the head keeps its own learning rate |
| DoRA | LoRA plus one magnitude per output feature; about 1.13 million more than LoRA (ESTIMATE) | Liu et al., arXiv 2402.09353, 14 February 2024. Benchmark: 19.8 minutes and 24.5 GB against 15.7 minutes and 22.3 GB for LoRA | Yes (`use_dora`) | No: refused for decision models | About 1 to 3 GB more than LoRA and about 25% slower (ESTIMATE from the benchmark) | Would fit, but blocked in the pinned path |
| PiSSA | Same count as LoRA; starts the adapter from the largest singular directions of each weight | Meng, Wang and Zhang, arXiv 2404.02948, 3 April 2024 | Yes (`init_lora_weights="pissa"`) | No: any non-default start is refused for decision models | Same as LoRA after a one-off start-up step | Would fit, but blocked |
| VeRA | Two small scaling vectors per layer around shared frozen random matrices; about 1.2 million at rank 256 (ESTIMATE) | Kopiczko, Blankevoort and Asano, arXiv 2310.11454, 17 October 2023. Benchmark accuracy 0.354 against 0.478 for LoRA | Yes, including quantized layers | No | Close to LoRA | Weak: lowest accuracy of the LoRA-sized group in the benchmark |
| ReFT (LoReFT) | A low-rank edit of hidden states at chosen token positions; about 20,000 per edited layer at rank 4 (ESTIMATE) | Wu et al., arXiv 2404.03592, 4 April 2024 | No (not in the v0.22.0 method list) | No | Close to head only (ESTIMATE) | Possible in principle; needs its own library, last changed February 2025 |
| PaCA | A few chosen input columns of each frozen weight; rank times output size | Woo et al., arXiv 2503.01905, 28 February 2025; added to `peft` v0.22.0, 19 November 2026 | Yes, including quantized layers | No | Paper: 16% less memory, 22% less time than LoRA. Benchmark: 2.0 GB less and 4% less time | Would fit; not in the Unsloth path |
| MiCA | LoRA started from the smallest singular directions; only matrix A trains | Rüdiger et al., arXiv 2604.01694, 2 April 2026; `peft` v0.20.0, 28 July 2026 | Yes (`init_lora_weights="mica"`) | No (non-default start refused) | Same as LoRA. Benchmark accuracy 0.431 | Possible; weaker than LoRA in the one benchmark run |
| NoRA | LoRA with each column of matrix A normalised at the start | Kang et al., arXiv 2608.31036, 31 August 2026; `peft` v0.22.0 | Yes (`init_lora_weights="nora"`) | No (non-default start refused) | Same as LoRA | Too new to judge; no benchmark run found |
| Astra | LoRA started from the low-variance directions of each layer's outputs on calibration rows | Liu et al., arXiv 2602.19111, 22 February 2026; `peft` v0.22.0 | Yes (`init_lora_weights="astra"`) | No (non-default start refused) | Same as LoRA plus a calibration pass | Too new to judge |
| TinyLoRA | A tiny number of weights, far below LoRA rank 1 | Morris et al., arXiv 2602.04118, 4 February 2026; `peft` v0.19.0, 14 April 2026 | Yes | No | Same as head only, roughly | Poor for supervised training: benchmark accuracy 0.012 |
| BEFT | Bias terms of the value projections only | Huang et al., arXiv 2509.15974, 19 September 2025; `peft` v0.20.0 | Yes | No | Close to head only | Poor: benchmark accuracy 0.321 |

## 3. Unsloth decision-model path: what the pinned commit allows

Qwen3.5-4B is a plain language model, so `FastDecisionModel.from_pretrained` gives it a fresh decision head of the "Clef" layout (`unsloth/models/decision.py`, line 1577). The resulting model reports `is_clef = True` (line 273).

For such a model, `FastDecisionModel.get_peft_model` (line 1658) checks five options and refuses each one if set (lines 1683 to 1694):

1. `use_dora`.
2. `layers_to_transform`.
3. `layers_pattern`.
4. `loftq_config`.
5. Any `init_lora_weights` other than the default (line 1688).

Item 5 shuts out PiSSA, MiCA, NoRA, Astra and every other LoRA start-up option. This holds even though Unsloth release v0.1.904-beta (7 October 2026) says it supports "every PEFT init_lora_weights option, with fast PiSSA and MiCA init". That support covers the ordinary language-model path, not the decision-model path at this commit.

The allowed options pass on to `_clef_peft_model` (line 790), then to `FastModel.get_peft_model` (`unsloth/models/vision.py`, line 6861). That function builds a `peft` `LoraConfig` from every argument whose name `LoraConfig` accepts (lines 7338 to 7339). So `use_rslora`, `rank_pattern` and `alpha_pattern` reach `peft`. No other `peft` method type can come through this path.

Other facts from the same source:

- **Head-only training.** `FastDecisionModel.freeze_backbone` (`decision.py`, line 1735; `decision_from_lm.py`, line 231) freezes every backbone weight. The source calls it "Stage A of the from-LM recipe: train only the decision head on frozen backbone features."
- **4-bit loading.** The Clef path accepts `load_in_4bit=True` (`decision_from_lm.py`, line 107). The other decision layout, Laya, refuses it. `load_in_8bit` is refused for all decision models (`decision.py`, lines 1572 to 1573).
- **Learning rates.** `DecisionTrainer.create_optimizer` (lines 1421 to 1445) puts backbone weights and head weights in separate groups. The head gets its own rate, 1e-4 by default (line 37). If the caller passes a ready optimizer, the trainer uses it as given (lines 1422 to 1423). That is the route for LoRA+.
- **Default LoRA settings.** Rank 64, alpha 64, dropout 0, `target_modules="all-linear"` (lines 1658 to 1675). On the Clef path "all-linear" becomes a pattern over the text layers' attention, linear-attention and feed-forward projections. The vision tower and the output embedding the head reads stay frozen (lines 790 to 818).

## 4. One section per method

### 4.1 How the parameter counts were made (ESTIMATE)

The Qwen3.5-4B configuration on Hugging Face gives hidden size 2,560, feed-forward size 9,216 and 32 layers. Of those layers, 24 use linear attention and 8 use full attention, every fourth one. A LoRA adapter of rank r on a layer with `in` inputs and `out` outputs adds r × (in + out) weights.

Take one feed-forward matrix, `gate_proj`, at rank 16: 16 × (2,560 + 9,216) = 188,416 weights. Summing in the same way over all adapted matrices gives 1,904,640 × r. That is 30.5 million weights at rank 16 and 121.9 million at rank 64.

Two input sizes are my reading of the configuration, not a check of the loaded modules:

- the full-attention `q_proj` output of 8,192, which assumes the query and its output gate share one matrix;
- the linear-attention `in_proj_qkv` output of 8,192.

Both are UNCHECKED.

### 4.2 Head only, base frozen

- **What it trains.** Only the decision head. The default head for a backbone of width 2,560 has width 512, 2 routing layers, 4 decoder layers and a feed-forward size of 2,048 (`decision_from_lm.py`, lines 28 to 41). I did not count its weights; about 20 million is an ESTIMATE.
- **Evidence.** The pinned source only. I found no published accuracy for head-only training of a Qwen3.5 decision model.
- **Support.** Unsloth: yes. `peft`: not needed.
- **L4 (ESTIMATE).** The base in 16-bit takes about 9 GB (see 4.3). No backbone gradients are kept, so memory stays near that, about 10 to 13 GB. Time is about a third of LoRA's, because there is no backward pass through the backbone.
- **Fit.** The natural lower bound.

### 4.3 LoRA

- **What it trains.** Two low-rank matrices, A and B, beside each frozen weight. The update is B × A, scaled by alpha divided by rank.
- **Evidence.** Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models", arXiv 2106.09685, 17 June 2021, https://arxiv.org/abs/2106.09685.
- **Support.** `peft`: yes. Unsloth: yes, the default path.
- **Published measurements.** Unsloth's Qwen3.5 guide (https://unsloth.ai/docs/models/qwen3.5/fine-tune) gives "4B: 10GB" for 16-bit LoRA. The page states no sequence length or batch size. The `peft` benchmark run (rank 32, two attention matrices) peaked at 22.3 GB and trained for 15.7 minutes on an L40S. Those settings differ from ours.
- **L4 (ESTIMATE).** The parts add up as follows:
  1. Base weights in bfloat16: about 4.5 billion weights including the vision tower, so about 9 GB.
  2. LoRA at rank 16: 30.5 million weights × about 16 bytes for weights, gradients and two optimizer moments in 32-bit, so about 0.5 GB. At rank 64 it is about 2 GB.
  3. Head: about 0.3 GB.
  4. Activations for 32 rows of 200 tokens (6,400 tokens) with gradient checkpointing: about 2 to 6 GB.

  The total is about 12 to 17 GB, so it should fit on 24 GB. One epoch is about 540,000 tokens. Arithmetic on the card's peak speed gives under 10 minutes. Unsloth's own L4 figure (below) scales to nearly an hour. The honest range is 10 to 60 minutes per epoch. A one-epoch timing run on our own rows will settle it.
- **Fit.** Good. It trains together with the head, and the scorer needs no generation.

### 4.4 QLoRA

- **What it trains.** LoRA matrices on a base stored in 4-bit NormalFloat.
- **Evidence.** Dettmers et al., "QLoRA: Efficient Finetuning of Quantized LLMs", arXiv 2305.14314, 23 May 2023, https://arxiv.org/abs/2305.14314.
- **Support.** `peft`: yes, through bitsandbytes. Unsloth: yes on the Clef path, with a "dynamic 4-bit config" (`decision_from_lm.py`, lines 106 to 108).
- **Published measurement on an L4.** Unsloth's guide "Train your own Decision Model with Unsloth" (https://unsloth.ai/docs/basics/train-your-own-decision-model-with-unsloth) loads `unsloth/Qwen3.5-4B` with `load_in_4bit = True`. It says: "For a quick try, set `max_steps = 60`. Qwen3.5-4B reached 76% in 10 minutes on an L4." Its example uses 2 rows per step with 4 steps of gradient accumulation, so 60 steps is about 480 rows. The row length and what the 10 minutes includes are not stated.
- **Conflict.** The same docs site's Qwen3.5 guide says: "It is not recommended to do QLoRA (4-bit) training on the Qwen3.5 models, no matter MoE or dense." The two pages answer different questions. One is a quick decision-model recipe. The other is general advice for Qwen3.5 text training. Neither gives a measured accuracy loss.
- **L4 (ESTIMATE).** The base drops to about 3 to 4.5 GB, so the total is about 7 to 12 GB. Time per step is usually longer than 16-bit LoRA because the weights are unpacked on every pass. I give no figure for how much longer.
- **Fit.** Works with the decision head.

### 4.5 rsLoRA

- **What it trains.** The same weights as LoRA. Only the scale changes, from alpha / r to alpha / √r. With plain LoRA, the update shrinks as rank grows; rsLoRA keeps it steady.
- **Evidence.** Kalajdzievski, "A Rank Stabilization Scaling Factor for Fine-Tuning with LoRA", arXiv 2312.03732, 28 November 2023, https://arxiv.org/abs/2312.03732. In the `peft` benchmark, rank 64 scored 0.474 with plain LoRA and 0.513 with rsLoRA. Each figure is the share of maths test questions answered correctly in one seed. Both runs took 16.1 minutes and peaked at 22.6 GB.
- **Support.** `peft`: `use_rslora` (`LoraConfig`). Unsloth: passed through on the decision path (`decision.py`, lines 1704 and 1722).
- **L4.** Same as LoRA at the same rank.
- **Fit.** Good. Note that Unsloth's default of rank 64 with alpha 64 gives a scale of 1 for plain LoRA and 8 for rsLoRA. The learning rate may need retuning.

### 4.6 LoRA+

- **What it trains.** The same weights as LoRA. Matrix B gets a learning rate a fixed ratio above matrix A's.
- **Evidence.** Hayou, Ghosh and Yu, "LoRA+: Efficient Low Rank Adaptation of Large Models", arXiv 2402.12354, 19 February 2024, https://arxiv.org/abs/2402.12354. The `peft` benchmark has no LoRA+ run.
- **Support.** `peft`: `create_loraplus_optimizer` in `src/peft/optimizers/loraplus.py` (present at v0.22.0). Unsloth: not built into `DecisionTrainer`. The trainer uses a ready optimizer if one is given (`decision.py`, lines 1422 to 1423). The optimizer would need three groups: head weights at the head rate, A matrices, and B matrices at the higher rate. That code is untested.
- **L4.** Same as LoRA.
- **Fit.** Good, given the extra optimizer code.

### 4.7 DoRA

- **What it trains.** Each weight is split into a length per output feature and a direction. LoRA adapts the direction; the length is trained directly. For Qwen3.5-4B that adds about 1.13 million weights to LoRA (ESTIMATE).
- **Evidence.** Liu et al., "DoRA: Weight-Decomposed Low-Rank Adaptation", arXiv 2402.09353, 14 February 2024, https://arxiv.org/abs/2402.09353. In the `peft` benchmark at rank 32, DoRA took 19.8 minutes and peaked at 24.5 GB. Plain LoRA took 15.7 minutes and peaked at 22.3 GB. Accuracy was 0.469 for DoRA and 0.478 for LoRA, one seed each.
- **Support.** `peft`: `use_dora`. Unsloth: release v0.1.921-beta (20 November 2026) says "DoRA training is about 3 to 5% faster per step" on the ordinary path. On the decision path at the pinned commit, `use_dora` raises `NotImplementedError` (`decision.py`, lines 1683 to 1694).
- **L4 (ESTIMATE).** About 1 to 3 GB more than LoRA and about 25% slower, scaled from the benchmark.
- **Fit.** Would fit; blocked in the pinned path.

### 4.8 PiSSA

- **What it trains.** The same shapes as LoRA. The adapter starts from the largest singular directions of each weight, and the base keeps the rest.
- **Evidence.** Meng, Wang and Zhang, "PiSSA: Principal Singular Values and Singular Vectors Adaptation of Large Language Models", arXiv 2404.02948, 3 April 2024, https://arxiv.org/abs/2404.02948. The `peft` docstring says it "converges more rapidly than LoRA" and "reduces the quantization error compared to QLoRA". I did not check those claims against the paper's tables.
- **Support.** `peft`: `init_lora_weights="pissa"` or `"pissa_niter_N"` (`lora/config.py` at v0.22.0, line 551 onward). Unsloth: refused on the decision path (line 1688).
- **L4.** Same as LoRA after a one-off decomposition at start-up. With a 4-bit base, the decomposition needs the 16-bit weights first; how `peft` handles this order is UNCHECKED.
- **Fit.** Would fit; blocked in the pinned path.

### 4.9 VeRA

- **What it trains.** One pair of random low-rank matrices, frozen and shared by all layers, plus two small trained vectors per layer.
- **Evidence.** Kopiczko, Blankevoort and Asano, "VeRA: Vector-based Random Matrix Adaptation", arXiv 2310.11454, 17 October 2023, https://arxiv.org/abs/2310.11454. In the `peft` benchmark, VeRA trained 129,024 weights, took 16.9 minutes, peaked at 21.6 GB and scored 0.354. LoRA scored 0.478.
- **Support.** `peft`: `VeraConfig`, with quantized layers handled (`tuners/vera/model.py`, line 43). Unsloth: no.
- **Fit.** Weak for this study. Its saving is in file size, which does not matter for 4-billion-weight adapters on one card.

### 4.10 ReFT

- **What it trains.** Representation Finetuning (ReFT) leaves weights alone and edits hidden states at chosen token positions. Its main form, LoReFT, uses a low-rank projection: about 2 × rank × 2,560 weights per edited layer, so about 20,000 at rank 4 (ESTIMATE).
- **Evidence.** Wu et al., "ReFT: Representation Finetuning for Language Models", arXiv 2404.03592, 4 April 2024, https://arxiv.org/abs/2404.03592.
- **Support.** `peft`: no; the v0.22.0 method list has no ReFT. The authors' `pyreft` library had its last commit on 6 February 2025 and its last release, v0.1.0, on 4 February 2025. Unsloth: no.
- **Fit.** The decision head reads hidden states, so an edit at the option tokens could suit it in principle. It would need custom hooks in the backbone and an unmaintained library. Not recommended.

### 4.11 Methods added to `peft` during 2026

`peft` added these methods in 2026. Dates are release dates.

| `peft` release | Date | Methods added |
|---|---|---|
| v0.19.0 | 14 April 2026 | GraLoRA, BD-LoRA, Cartridges, PVeRA, PSOFT, Lily, PEANuT, TinyLoRA, AdaMSS |
| v0.20.0 | 28 July 2026 | HiRA, GLoRA, BEFT, MonteCLoRA, VeLoRA, Uni-LoRA, FRoD, MiCA, DEFT; automatic LoRA target selection |
| v0.21.0 | 15 September 2026 | Riemannian-preconditioned LoRA optimizer, KaSA, Super-Tuning, ShadowPEFT |
| v0.22.0 | 19 November 2026 | PaCA, Astra start-up, NoRA start-up |

Most of these papers predate 2026; only the `peft` support is new. Five deserve a note for this project:

1. **PaCA** (Partial Connection Adaptation). It trains a few chosen input columns of each frozen weight and adds no adapter layers. Paper: Woo et al., arXiv 2503.01905, 28 February 2025, https://arxiv.org/abs/2503.01905. The `peft` release notes quote the paper: "22% less training time, 16% less memory, 23% longer sequences". The benchmark ran PaCA at a size equal to LoRA rank 32: 15.0 minutes and 20.3 GB, against 15.7 minutes and 22.3 GB. That is about 4% less time and 2.0 GB less memory, a smaller saving than the paper's. The two figures measure different things: the paper's percentages are its own models and settings; the benchmark is one Llama-3.2-3B run with generation-based evaluation. Accuracy was 0.440 against LoRA's 0.478. With all linear layers adapted, PaCA scored 0.536, but that run also used a different learning rate and 2.7 times as many weights as the two-matrix LoRA run (24.8 million against 9.2 million), so it is not a fair comparison. The release notes warn that PaCA "is less effective when there are few tokens per step". Our steps hold about 6,400 tokens. Not in Unsloth.
2. **MiCA** (Minor Component Adaptation). Rüdiger et al., arXiv 2604.01694, 2 April 2026, https://arxiv.org/abs/2604.01694. Benchmark accuracy 0.431 with 5.5 million weights. Blocked on the Unsloth decision path.
3. **NoRA** (Normalized Low-Rank Adaptation). Kang et al., arXiv 2608.31036, 31 August 2026, https://arxiv.org/abs/2608.31036. A change to LoRA's starting values only. No benchmark run found. Blocked on the Unsloth decision path.
4. **Astra.** Liu et al., arXiv 2602.19111, 22 February 2026, https://arxiv.org/abs/2602.19111. Needs a calibration pass over task rows. Blocked on the Unsloth decision path.
5. **TinyLoRA.** Morris et al., "Learning to Reason in 13 Parameters", arXiv 2602.04118, 4 February 2026, https://arxiv.org/abs/2602.04118. The `peft` notes say the paper's results are "in particular with reinforcement learning". In the supervised benchmark it scored 0.012. Not suited to stage 3.

## 5. What stays unchecked

1. UNCHECKED: the input and output sizes of the Qwen3.5-4B `q_proj` and `in_proj_qkv` matrices behind the LoRA parameter counts (section 4.1). A count of trainable weights after `get_peft_model` would settle it.
2. UNCHECKED: the weight count of the default decision head, given here as about 20 million.
3. UNCHECKED: the total weight count of Qwen3.5-4B including its vision tower, taken here as about 4.5 billion.
4. UNCHECKED: whether the `peft` benchmark's training time includes its periodic evaluation.
5. UNCHECKED: the row length and settings behind Unsloth's "76% in 10 minutes on an L4", and whether the 10 minutes includes loading.
6. UNCHECKED: why Unsloth advises against 4-bit training for Qwen3.5. The page gives no reason for dense models.
7. UNCHECKED: whether the pinned Unsloth commit's save and load code works if a non-LoRA `peft` method is applied to the backbone directly.
8. UNCHECKED: which `peft` version the Colab environment installs alongside the pinned Unsloth commit.
9. UNCHECKED: the PiSSA claims quoted from the `peft` docstring, against the paper's own tables.
10. UNCHECKED: how `peft` orders the PiSSA decomposition and 4-bit loading.
11. UNCHECKED: the L4 card's peak bfloat16 speed used in the time arithmetic (about 120 trillion operations per second without sparsity, from memory of NVIDIA's data sheet).

All memory and time figures for our own setting are estimates. The only measured L4 figure in this survey is Unsloth's 60-step QLoRA run.

## Sources

- `peft` releases: https://github.com/huggingface/peft/releases (v0.19.0, v0.20.0, v0.21.0, v0.22.0)
- `peft` benchmark settings and results: https://github.com/huggingface/peft/tree/main/method_comparison/MetaMathQA
- Unsloth pinned source: https://github.com/unslothai/unsloth/tree/af8f6be4742b880b79d6f9e2022535c6f741ce7b (`unsloth/models/decision.py`, `decision_from_lm.py`, `vision.py`)
- Unsloth releases v0.1.904-beta (7 October 2026) and v0.1.921-beta (20 November 2026): https://github.com/unslothai/unsloth/releases
- Unsloth, "Train your own Decision Model with Unsloth": https://unsloth.ai/docs/basics/train-your-own-decision-model-with-unsloth
- Unsloth, Qwen3.5 fine-tuning guide: https://unsloth.ai/docs/models/qwen3.5/fine-tune
- Qwen3.5-4B configuration: https://huggingface.co/Qwen/Qwen3.5-4B/blob/main/config.json
- `pyreft` repository: https://github.com/stanfordnlp/pyreft
- Paper dates and authors were checked against the arXiv listing service for every arXiv number above.
