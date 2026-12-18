# Large hosted models on 100 of batch 5's poker decisions

Joseph Catanzarite, with Claude as research partner. The trial ran on 18 December 2026 from 08:46 to 08:49 UTC.

## The answer

1. Gemma 4 26B A4B scored 68.0% exact match on 100 drawn validation decisions. Qwen3.5 397B A17B scored 55.0%.
2. Our Qwen3.5-4B scored 26.0% untrained and 72.7% after 4-bit LoRA training, as the mean of three seeds.
3. Training lifted our 4B model by 46.7 points, past Qwen3.5 397B A17B and level with Gemma 4 26B A4B. The trained model leads Gemma by 4.7 points, with a 95% range of -2.0 to 11.7. So 100 decisions cannot separate the two.
4. Qwen3.5 397B A17B did no better than always picking the first listed move, which also scores 55.0%.
5. Claude Opus 5.5 answered nothing. OpenRouter refused every request, because Opus 5.5's reasoning cannot be switched off.
6. The trial cost 0.020 USD and took under 3 minutes.
7. All 3,300 validation decisions on Gemma and Qwen would cost about 0.67 USD. They would take about an hour at one request at a time, or about 15 minutes at 4 at once.

## 1. What ran

Exact match is the share of decisions where the model's move equals the solver's move, amount included. Action accuracy counts only the kind of move, such as bet or call.

Each hosted model read our models' message. It holds PokerBench's prompt, the legal moves as letters A to D, and "Answer with the letter of the best move." One more line followed: "Reply with the letter of one move only." The settings were temperature 0, at most 10 output tokens, OpenRouter's reasoning setting off and one request at a time. A reply's letter was its move; a reply that named no legal move was an invalid reply and counted as wrong.

The 100 decisions came from batch 5's 3,300 validation decisions. The draw used seed 3407 within each phase, so it keeps the validation set's shares. Pre-flop means before the first shared cards; post-flop means after them.

| What each number counts | Pre-flop | Post-flop | All |
|---|---|---|---|
| Validation decisions in batch 5 | 300 | 3,000 | 3,300 |
| Decisions drawn for the trial | 9 | 91 | 100 |

## 2. Scores on the same 100 decisions

Each range is a 95% range from 10,000 bootstrap samples; each sample redraws the 100 decisions with replacement. The heuristic rules need no model. Batch 5's most-common-move rule picks the listed move whose kind the solver chose most often in the training draw.

| Way of choosing | Exact match, % | 95% range, % | Action accuracy, % | 95% range, % | Invalid replies |
|---|---|---|---|---|---|
| Gemma 4 26B A4B, hosted, untrained | 68.0 | 59.0 to 77.0 | 69.0 | 60.0 to 78.0 | 1 |
| Qwen3.5 397B A17B, hosted, untrained | 55.0 | 45.0 to 65.0 | 57.0 | 47.0 to 66.0 | 0 |
| Claude Opus 5.5, hosted | none: every request refused | | | | |
| Our Qwen3.5-4B, untrained | 26.0 | 18.0 to 35.0 | 28.0 | 20.0 to 37.0 | 0 |
| Our 4-bit LoRA, seed 3407 | 73.0 | 64.0 to 82.0 | 73.0 | 64.0 to 82.0 | 0 |
| Our 4-bit LoRA, seed 3408 | 71.0 | 62.0 to 80.0 | 71.0 | 62.0 to 80.0 | 0 |
| Our 4-bit LoRA, seed 3409 | 74.0 | 65.0 to 82.0 | 74.0 | 65.0 to 82.0 | 0 |
| Our 4-bit LoRA, mean of the three seeds | 72.7 | 64.7 to 80.3 | 72.7 | 64.7 to 80.3 | 0 |
| Most-common-move rule | 52.0 | 42.0 to 62.0 | 52.0 | 42.0 to 62.0 | 0 |
| First listed move, always letter A | 55.0 | 45.0 to 65.0 | 55.0 | 45.0 to 65.0 | 0 |

On all 3,300 decisions, our untrained model scores 31.1%, the LoRA mean 69.2%, the most-common-move rule 50.4% and the first listed move 51.5%. The 100 drawn decisions run a little easy for LoRA and hard for the untrained model, within their ranges.

By phase, exact match on the 91 post-flop decisions is 68.1% for Gemma, 52.7% for Qwen and 71.1% for the LoRA mean. The 9 pre-flop decisions give ranges too wide to read; Gemma's runs from 33.3% to 100%.

## 3. Paired differences

A paired difference compares two ways of choosing on the same decisions. Each bootstrap sample redraws the decisions once for both.

| Comparison | Exact match difference, points | 95% range, points |
|---|---|---|
| Gemma minus our untrained 4B | +42.0 | 25.0 to 57.0 |
| Qwen minus our untrained 4B | +29.0 | 14.0 to 43.0 |
| Gemma minus our LoRA mean | -4.7 | -11.7 to 2.0 |
| Qwen minus our LoRA mean | -17.7 | -26.7 to -8.7 |
| Gemma minus the most-common-move rule | +16.0 | 7.0 to 25.0 |
| Qwen minus the most-common-move rule | +3.0 | -9.0 to 15.0 |

Our untrained 4B model scores 26.0%, below both heuristic rules, while both hosted models score above it. Training moved our 4B model from below the rules to the top of the table.

## 4. Cost, time and energy

Every hosted figure comes from OpenRouter's own usage report for each call. Seconds are the wall time of each request, measured on the laptop.

| What each number counts | Gemma 4 26B A4B | Qwen3.5 397B A17B |
|---|---|---|
| Decisions answered | 100 | 100 |
| Input tokens per decision, mean | 320.8 | 320.1 |
| Output tokens per decision, mean | 2.0 | 2.0 |
| Reasoning tokens billed | 0 | 0 |
| Cost of the 100, USD | 0.00223 | 0.01819 |
| Cost per 1,000 decisions, USD | 0.022 | 0.182 |
| Seconds per decision: mean, median, longest | 0.61, 0.49, 5.93 | 0.49, 0.42, 2.87 |
| Providers that served the calls | 7 | 3 |
| Energy per 1,000 decisions, Wh (EcoLogits estimate) | 0.32 | 2.91 to 3.04 |

Our models' seconds come from batch 5's saved predictions, read one at a time on Colab's L4 card. Their cost uses the L4 at 2.73 compute units an hour and 0.10 USD a unit. Our untrained model took 0.38 seconds per decision, for 0.028 USD per 1,000. The LoRA seeds took 0.41 to 0.43 seconds, for 0.031 to 0.032 USD per 1,000. These figures price the card's time at Colab's rate.

The energy figures understate the true energy. EcoLogits 0.12.0 counts output tokens and leaves input tokens out, and each call read about 320 input tokens to write 2. EcoLogits does not list Qwen3.5 397B A17B. Its figure feeds EcoLogits' formula the published sizes: 397 billion weights, 17 billion used per word piece.

## 5. Claude Opus 5.5

OpenRouter refused all three requests to Opus with status 400: "Reasoning is mandatory for this endpoint and cannot be disabled." Refused requests are not billed. After three refusals in a row, the stop rule stopped Opus, and a resumed run kept it stopped. The option `--retry-model` lets a later run send to Opus again. Anthropic's documentation says the same: Opus 5.5 rejects any request to switch reasoning off.

Scoring Opus needs reasoning on, which bills reasoning tokens. Nobody knows yet how many it would write on these prompts. The estimate of 18 December guessed 70.74 USD for all 3,300 decisions at 1,000 reasoning tokens each. Running Opus needs a new estimate and Joseph's yes.

## 6. What the trial says about all 3,300 decisions

The trial measured what the estimate had to guess: tokens, cost and seconds per decision, and the absence of reasoning for Gemma and Qwen.

| Model | Cost of all 3,300, USD | Minutes, one request at a time | Minutes, 4 at once | Estimate's cost at list prices, USD |
|---|---|---|---|---|
| Gemma 4 26B A4B | 0.074 | 34 | 8 | 0.038 |
| Qwen3.5 397B A17B | 0.600 | 27 | 7 | 0.558 |
| Both | 0.674 | 61 | 15 | 0.596 |

Gemma costs about twice the estimate's list-price figure, because OpenRouter spread its calls over 7 providers, most dearer than the cheapest. Qwen costs about 8% more than its figure: OpenRouter sent some calls to Parasail and to DeepInfra's dearest offer. Each decision used about 320 input tokens, against the estimate's 309, and 2 output tokens, against its allowance of 10.

## 7. Limits

1. **100 decisions give wide ranges.** A model near 70% has a range about 9 points wide on each side. The 9 pre-flop decisions settle nothing alone.
2. **Hosted models write a letter, while ours choose by letter probabilities.** So only hosted models can give invalid replies. Gemma's one invalid reply was "B" on a pre-flop decision whose only legal move was Fold.
3. **The providers changed from call to call.** OpenRouter sent 61 of Gemma's 100 calls to offers that run the model in 4-bit numbers. Temperature 0 need not give the same reply on two providers.
4. **The letters may sway the hosted models.** Qwen answered A 59 times and Gemma 68 times; the solver's move was A in 55 decisions.
5. **Two keys failed first.** Before this run, two requests with keys that OpenRouter did not recognize got status 401. They stay in the calls file as failed requests and count as no decision. This run's own allowance of failed requests started from zero.

## 8. Files and how to rebuild

The results JSON beside this report is the score step's `scores.json`. The data stays outside git, in Joseph's data folder under `batch5/large_model_trial_12-18-2026/`:

| File | What it holds | SHA-256 |
|---|---|---|
| `sample.json` | the 100 drawn keys | 3bbdb8974afdab242b276729a49af15e62230c07da0e2c82e6dce6bf35f25323 |
| `calls.jsonl` | every request: model, provider, tokens, cost, seconds, reply | 478e943aa7080d8e159400d5c6e8d8c043bf8d3a21dbe67f3d617a409f798ec0 |
| `scores.json` | every number in this report | c62efff0ce7bd51e86ceabf779ebfb6a0ef1e59c65182afd0673bc77b89d2757 |

The commands, from the repository root, are in CLAUDE.md under "Scoring large hosted models on batch 5's poker decisions". The code is `decision_model/hosted_poker_scoring.py`.
