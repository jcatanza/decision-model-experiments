# Large hosted models on all 3,300 of batch 5's poker decisions

Joseph Catanzarite, with Claude as research partner. The run went from 09:22 to 09:36 UTC on 18 December 2026.

## The answer

1. On all 3,300 validation decisions, Gemma 4 26B A4B scored 65.0% exact match and Qwen3.5 397B A17B scored 56.8%.
2. Our Qwen3.5-4B scored 31.1% untrained and 69.2% after 4-bit LoRA training, as the mean of three seeds.
3. Training lifted our 4B model by 38.1 points, past both large models. It leads Gemma by 4.2 points (95% range 2.9 to 5.6) and Qwen by 12.5 points (10.8 to 14.2).
4. Both large models beat the heuristic rules: Gemma by 14.6 points and Qwen by 6.3.
5. The run cost 0.660 USD and took 14 minutes at 4 requests at once. Neither model billed reasoning. Gemma gave 7 invalid replies; Qwen gave none.
6. OpenRouter sent 60% of Gemma's calls to providers that run it in 4-bit numbers. Their exact match did not differ from the 8-bit and 16-bit providers' within the ranges.
7. The trial on 100 decisions left Gemma and our trained model level. With 3,300 decisions the ranges shrink about sixfold, and our trained model's lead is clear.

## 1. What ran

Exact match is the share of decisions where the model's move equals the solver's move, amount included. Action accuracy counts only the kind of move, such as bet or call.

The run used the trial's prompt, settings and stop rules. Each model read our models' message, then "Reply with the letter of one move only." The settings were temperature 0, at most 10 output tokens and OpenRouter's reasoning setting off. Up to 4 requests went out at once, under a cap of 1.00 USD. Each request in flight held back its bound against the cap.

The decisions were all of batch 5's validation decisions: 300 pre-flop and 3,000 post-flop. Pre-flop means before the first shared cards. Claude Opus 5.5 stayed out, because OpenRouter refuses it with reasoning off.

The trial's 100 answers were sent again, not reused. Sending them again cost about 0.02 USD and measured how often a model repeats its move (section 6).

## 2. Scores

Each range is a 95% range from 10,000 bootstrap samples; each sample redraws the 3,300 decisions with replacement. An invalid reply names no legal move and counts as wrong. The heuristic rules need no model: the most-common-move rule picks the listed move whose kind the solver chose most often in the training draw.

| Way of choosing | Exact match, % | 95% range, % | Action accuracy, % | 95% range, % | Invalid replies |
|---|---|---|---|---|---|
| Gemma 4 26B A4B, hosted, untrained | 65.0 | 63.4 to 66.6 | 65.3 | 63.7 to 66.9 | 7 |
| Qwen3.5 397B A17B, hosted, untrained | 56.8 | 55.1 to 58.5 | 57.5 | 55.8 to 59.1 | 0 |
| Our Qwen3.5-4B, untrained | 31.1 | 29.5 to 32.6 | 32.9 | 31.3 to 34.5 | 0 |
| Our 4-bit LoRA, seed 3407 | 69.8 | 68.2 to 71.3 | 69.8 | 68.3 to 71.4 | 0 |
| Our 4-bit LoRA, seed 3408 | 69.2 | 67.6 to 70.7 | 69.2 | 67.6 to 70.8 | 0 |
| Our 4-bit LoRA, seed 3409 | 68.8 | 67.2 to 70.3 | 68.8 | 67.2 to 70.3 | 0 |
| Our 4-bit LoRA, mean of the three seeds | 69.2 | 67.8 to 70.7 | 69.3 | 67.9 to 70.7 | 0 |
| Most-common-move rule | 50.4 | 48.7 to 52.1 | 50.4 | 48.7 to 52.1 | 0 |
| First listed move, always letter A | 51.5 | 49.8 to 53.2 | 51.5 | 49.8 to 53.2 | 0 |

Exact match by phase, in percent with 95% ranges:

| Way of choosing | Pre-flop, 300 decisions | Post-flop, 3,000 decisions |
|---|---|---|
| Gemma 4 26B A4B | 76.0 (71.0 to 80.7) | 63.9 (62.2 to 65.6) |
| Qwen3.5 397B A17B | 78.3 (73.3 to 83.0) | 54.6 (52.8 to 56.4) |
| Our untrained 4B | 48.7 (42.7 to 54.0) | 29.3 (27.7 to 30.9) |
| Our 4-bit LoRA mean | 86.8 (83.0 to 90.2) | 67.5 (66.0 to 69.0) |
| Most-common-move rule | 43.0 (37.7 to 48.7) | 51.2 (49.4 to 52.9) |
| First listed move | 55.3 (49.7 to 61.0) | 51.2 (49.4 to 52.9) |

## 3. Paired differences

A paired difference compares two ways of choosing on the same decisions; each bootstrap sample redraws the per-decision differences.

| Comparison, exact match | All, points | 95% range | Pre-flop, points | Post-flop, points |
|---|---|---|---|---|
| Gemma minus our LoRA mean | -4.2 | -5.6 to -2.9 | -10.8 | -3.6 |
| Qwen minus our LoRA mean | -12.5 | -14.2 to -10.8 | -8.4 | -12.9 |
| Gemma minus our untrained 4B | +33.9 | 31.1 to 36.8 | +27.3 | +34.6 |
| Qwen minus our untrained 4B | +25.7 | 23.1 to 28.3 | +29.7 | +25.3 |
| Gemma minus the most-common-move rule | +14.6 | 12.9 to 16.2 | +33.0 | +12.7 |
| Qwen minus the most-common-move rule | +6.3 | 4.5 to 8.2 | +35.3 | +3.4 |

Every overall range excludes zero. Our untrained 4B model scores 19.3 and 20.4 points below the two heuristic rules. Training lifted it past the rules and past both large hosted models.

## 4. Cost, time and energy

Every hosted figure comes from OpenRouter's own usage report for each call. Seconds are each request's wall time, measured on the laptop while up to 4 requests ran at once.

| What each number counts | Gemma 4 26B A4B | Qwen3.5 397B A17B |
|---|---|---|
| Decisions answered | 3,300 | 3,300 |
| Input tokens per decision, mean | 319.4 | 319.0 |
| Output tokens per decision, mean | 2.0 | 2.0 |
| Reasoning tokens billed | 0 | 0 |
| Cost of the 3,300, USD | 0.0723 | 0.5878 |
| Cost per 1,000 decisions, USD | 0.022 | 0.178 |
| Seconds per decision: mean, median, longest | 0.51, 0.43, 16.4 | 0.48, 0.40, 6.8 |
| Energy per 1,000 decisions, Wh (EcoLogits estimate) | 0.32 | 2.90 to 3.04 |

The whole run, both models, took 14 minutes and cost 0.660 USD. No request failed.

Our models' seconds come from batch 5's saved predictions, read one at a time on Colab's L4 card. Their cost prices that time at 2.73 compute units an hour and 0.10 USD a unit. Our untrained model took 0.37 seconds per decision, for 0.028 USD per 1,000. The LoRA seeds took 0.41 to 0.42 seconds, for 0.031 to 0.032 USD per 1,000.

The energy figures understate the true energy. EcoLogits 0.12.0 counts output tokens and leaves input tokens out, and each call read about 319 input tokens to write 2. EcoLogits does not list Qwen3.5 397B A17B. Its figure feeds EcoLogits' formula the published sizes: 397 billion weights, 17 billion used per word piece.

## 5. Providers and precision

OpenRouter picks a provider for each call. Each provider's precision comes from OpenRouter's public offer lists, read at 09:22 UTC; "not stated" means the list gives none.

| Gemma 4 26B A4B's provider | Calls | Precision |
|---|---|---|
| Darkbloom | 1,041 | 4-bit |
| NextBit | 940 | 4-bit |
| Makora | 454 | not stated |
| CoreWeave | 353 | 16-bit |
| Io Net | 246 | 8-bit |
| DeepInfra | 210 | 8-bit |
| Parasail | 29 | 16-bit |
| Amazon Bedrock | 19 | not stated |
| PrimeIntellect | 5 | 16-bit |
| Chutes | 2 | 4-bit |
| Cloudflare | 1 | not stated |

| Gemma's calls by precision | Calls | Exact match, % | 95% range, % |
|---|---|---|---|
| 4-bit | 1,983 | 65.3 | 63.2 to 67.4 |
| 8-bit | 456 | 62.7 | 58.3 to 67.1 |
| 16-bit | 387 | 64.6 | 59.7 to 69.3 |
| not stated | 474 | 66.2 | 62.0 to 70.5 |

The 4-bit calls scored 1.7 points above the 8-bit and 16-bit calls together, with a range of -2.1 to 5.7. So this run shows no loss from 4-bit providers. Each group answered different decisions, chosen by OpenRouter's routing; I assume that routing ignores the decision's content. UNCHECKED.

Qwen3.5 397B A17B ran on Parasail for 2,398 calls and DeepInfra for 882, both 8-bit, and on Alibaba and StreamLake for 20, precision not stated. No Qwen call ran in 4-bit numbers, so Qwen allows no such comparison.

## 6. What the full run changes from the trial

| What each number counts | Trial, 100 decisions | Full run, 3,300 decisions |
|---|---|---|
| Gemma's exact match, % | 68.0 (59.0 to 77.0) | 65.0 (63.4 to 66.6) |
| Qwen's exact match, % | 55.0 (45.0 to 65.0) | 56.8 (55.1 to 58.5) |
| Our untrained 4B, % | 26.0 (18.0 to 35.0) | 31.1 (29.5 to 32.6) |
| Our LoRA mean, % | 72.7 (64.7 to 80.3) | 69.2 (67.8 to 70.7) |
| LoRA mean minus Gemma, points | +4.7 (-2.0 to 11.7) | +4.2 (2.9 to 5.6) |
| Qwen minus the most-common-move rule, points | +3.0 (-9.0 to 15.0) | +6.3 (4.5 to 8.2) |
| Cost of Gemma and Qwen together, USD | 0.674, projected | 0.660, measured |

1. The trial could not separate our trained model from Gemma; the full run can, and our model leads.
2. The trial's Qwen matched always picking the first move. On 3,300 decisions Qwen beats both rules, though only by 3.4 points after the flop.
3. The trial projected the cost within about 2%.
4. On the trial's 100 decisions, Qwen repeated its trial move 98 times and Gemma 94 times. Gemma's exact match on them went from 68 to 70. Temperature 0 does not fix a reply, because OpenRouter sends calls to different providers.

## 7. Limits

1. **Hosted models write a letter, while ours choose by letter probabilities.** So only hosted models can give invalid replies. All 7 of Gemma's came on pre-flop decisions whose list lacks Call. Five list only Fold, and two list a raise and Fold. Gemma named a letter past the list, three times adding "Call".
2. **The hosted models lean toward letter A.** Gemma answered A on 68% of decisions and Qwen on 60%. The solver's move was A on 51.5%.
3. **One reply hit the 10-token limit.** Gemma began a note after its letter; the letter named no legal move, so it counts as invalid.
4. **The precision groups are not a controlled test.** Each provider answered different decisions. The offer lists say how each provider runs the model, not how each call ran.
5. **Opus 5.5 has no score.** Scoring it needs reasoning on, a new cost estimate and Joseph's yes.

## 8. Files and how to rebuild

The results JSON beside this report is the score step's `scores.json`. The data stays outside git, in Joseph's data folder under `batch5/large_model_full_12-18-2026/`:

| File | What it holds | SHA-256 |
|---|---|---|
| `sample.json` | the 3,300 validation keys | 1ae34ea4fdd6f15102119b985f728ccef620387ae39ec717b74f066d91e5a9fb |
| `calls.jsonl` | every request: model, provider, tokens, cost, seconds, reply | 1fcc6b6b52d39b1af75d235be6579cd47d76e184cac7b71d386fdde6e98c1b7e |
| `scores.json` | every number in this report | ba1c2d1bccac961ed8ee42094e124ea50b93099c920b8d1cceb8785a7f745198 |
| `openrouter_endpoints_google_gemma-4-26b-a4b-it.json` | Gemma's offer list, read at 09:22 UTC | 1c8d7ca396cc489e45e6713563e9e4964ec99e975ee3b8e62217106056d1a8df |
| `openrouter_endpoints_qwen_qwen3.5-397b-a17b.json` | Qwen's offer list, read at 09:22 UTC | d3a05c0ac61c8237cd0c1de1843a41e2173bc494e3bbca7bc4130a1813ebbf3f |

The commands are in CLAUDE.md under "Scoring large hosted models on batch 5's poker decisions". The run used `draw --size 3300`, `run --cap 1.00 --workers 4` with both models named, and `score` with `--endpoints` and `--earlier-calls` naming the trial's calls. The code is `decision_model/hosted_poker_scoring.py`.
