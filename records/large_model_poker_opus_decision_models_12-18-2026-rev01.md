# Claude Opus 5.5 on 500 of batch 5's poker decisions

Joseph Catanzarite, with Claude as research partner. 18 December 2026.

The model under test answered the first 100 decisions from 10:39 to 10:59 UTC and the other 400 from 12:17 to 12:24 UTC.

## The answer

1. Claude Opus 5.5, reasoning at low effort, scored 68.4% exact match on 500 validation decisions. The 95% range is 64.2 to 72.4.
2. Our Qwen3.5-4B after 4-bit LoRA training scored 71.2% (67.5 to 74.7) on the same decisions, as the mean of three seeds.
3. Opus trails our trained model by 2.8 points, with a range of -7.3 to 1.7. So 500 decisions do not separate the two.
4. Nor do they separate Opus from Gemma 4 26B A4B. Opus leads Gemma by 3.6 points, with a range of -1.2 to 8.4.
5. Opus leads Qwen3.5 397B A17B by 14.6 points (9.6 to 19.6) and our untrained 4B model by 39.4 points (33.2 to 45.6).
6. We changed how replies are read after seeing 4 of them. The last 400 decisions test that change, and Opus scored 67.5% on them.
7. The 500 decisions cost 2.83 USD. Opus costs about 254 times as much per decision as Gemma.

## 1. What ran

Exact match is the share of decisions where the model's move equals the solver's move, amount included. Action accuracy counts only the kind of move, such as bet or call.

All 500 decisions come from batch 5's 3,300 validation decisions. The first draw took 100 with seed 3407. The second draw took 400 with the same seed from the decisions that the first draw left. Both keep the validation set's shares of pre-flop and post-flop decisions. Pre-flop means before the first shared cards.

| What each number counts | Pre-flop | Post-flop | All |
|---|---|---|---|
| First draw | 9 | 91 | 100 |
| Second draw | 36 | 364 | 400 |
| Both draws | 45 | 455 | 500 |

Every model read the same message. It holds PokerBench's prompt, the legal moves as letters A to D, and, for the hosted models, "Reply with the letter of one move only."

Opus needed its own settings, because OpenRouter refuses any request that switches its reasoning off.

| Setting | Claude Opus 5.5 | Gemma 4 26B A4B and Qwen3.5 397B A17B |
|---|---|---|
| Reasoning before the reply | low effort | off |
| Most output tokens per reply, reasoning included | 2,000 | 10 |
| Temperature | none sent; Opus does not take one | 0 |

So the comparison is not like for like. Opus could reason before it answered, and the other two could not.

Gemma's and Qwen's replies come from the earlier run on all 3,300 decisions. One source then covers all 500. Both models also answered the first 100 in an earlier trial. Gemma scored 68.0% there and 70.0% on the same 100 in the 3,300-decision run, with the same move on 94 of them. Qwen scored 55.0% both times.

## 2. Scores on the 500 decisions

Each range is a 95% range from 10,000 bootstrap samples; each sample redraws the decisions with replacement. The most-common-move rule picks the listed move whose kind the solver chose most often in the training draw.

| Way of choosing | Exact match, % | 95% range, % | Action accuracy, % | 95% range, % | Invalid replies |
|---|---|---|---|---|---|
| Claude Opus 5.5, hosted, low effort | 68.4 | 64.2 to 72.4 | 69.2 | 65.2 to 73.2 | 0 |
| Gemma 4 26B A4B, hosted, untrained | 64.8 | 60.6 to 69.0 | 65.0 | 60.8 to 69.2 | 1 |
| Qwen3.5 397B A17B, hosted, untrained | 53.8 | 49.4 to 58.2 | 55.0 | 50.6 to 59.2 | 0 |
| Our Qwen3.5-4B, untrained | 29.0 | 25.2 to 33.0 | 30.8 | 26.8 to 35.0 | 0 |
| Our 4-bit LoRA, mean of three seeds | 71.2 | 67.5 to 74.7 | 71.2 | 67.5 to 74.7 | 0 |
| Most-common-move rule | 50.8 | 46.4 to 55.2 | 50.8 | 46.4 to 55.2 | 0 |
| First listed move, always letter A | 52.4 | 48.0 to 56.8 | 52.4 | 48.0 to 56.8 | 0 |

Each of our three seeds also scored 71.2% on the 500.

A paired difference compares two ways of choosing on the same decisions. Each bootstrap sample redraws the decisions once for both.

| Opus minus | Exact match difference, points | 95% range, points |
|---|---|---|
| Our LoRA mean | -2.8 | -7.3 to 1.7 |
| Gemma 4 26B A4B | +3.6 | -1.2 to 8.4 |
| Qwen3.5 397B A17B | +14.6 | 9.6 to 19.6 |
| First listed move | +16.0 | 10.6 to 21.4 |
| Most-common-move rule | +17.6 | 12.2 to 23.0 |
| Our untrained 4B | +39.4 | 33.2 to 45.6 |

By phase, Opus scored 67.7% on the 455 post-flop decisions, against 70.0% for the LoRA mean and 64.6% for Gemma. On the 45 pre-flop decisions, it scored 75.6%, against 83.7% and 66.7%.

## 3. How the replies were read

Opus often wrote its working before its answer. One reply read "K high, bluffed river; BB check-raise all-in. Fold." and then, on its last line, "**A**". (K means king, and BB is the player in the big blind seat.) The answer is A, which was Fold and the solver's move.

Until this trial, the script read only a letter that opens the reply, such as "B" or "B. Bet 10". We call that the start rule. It finds no letter in the reply above, so the reply counted as invalid. After seeing 4 of Opus's replies, 2 of them like this one, we added a step that reads the last line.

The script now tries three steps in order and stops at the first that finds a legal letter:

1. a capital letter alone on the reply's last line;
2. a capital letter alone on its first line;
3. the start rule.

A reply that the token limit cut off skips the first step, because its last line may be a sentence cut short. A cut-off reply from Opus is invalid. Of the 7,300 hosted replies on file, one was cut off, and this rule changes no reading.

A step chosen after seeing replies can overstate a model's score. So we fixed this order and committed it (6a69201) before any of the 400 decisions went to Opus. The 400 are the clean test of the last-line step.

| Decisions | Replies that only the last line could read | Of those, the solver's move | Exact match, three steps, % | Exact match, start rule alone, % |
|---|---|---|---|---|
| First 100 | 20 | 18 | 72.0 (63.0 to 80.0) | 54.0 (44.0 to 64.0) |
| New 400 | 71 | 61 | 67.5 (62.7 to 72.0) | 52.2 (47.5 to 57.0) |
| All 500 | 91 | 79 | 68.4 (64.2 to 72.4) | 52.6 (48.2 to 57.0) |

The step held up. On the 400, 61 of the 71 replies that only the last line could read named the solver's move. The 400 also agree with the first 100 within their ranges. Opus scored 4.5 points lower on the 400, with a range of -14.2 to 5.5. Our LoRA mean scored 1.8 points lower on them.

The last line gave the move in all 500 replies. No reply named one move at its start and another on its last line. The new order changes none of the 6,800 replies that Gemma and Qwen gave in the two earlier runs.

## 4. Exact match by the solver's kind of move

The table counts the 455 post-flop decisions by the kind of move the solver chose. Each cell after the second column counts decisions with the solver's exact move. The LoRA column is a mean over three seeds, so it can hold a fraction.

| Solver's move | Decisions | Opus 5.5 | Our LoRA mean | Gemma 4 26B A4B |
|---|---|---|---|---|
| Bet | 34 | 19 | 1.33 | 8 |
| Raise | 75 | 36 | 27.00 | 1 |
| Call | 107 | 71 | 70.33 | 62 |
| Check | 130 | 96 | 128.00 | 121 |
| Fold | 109 | 86 | 91.67 | 102 |
| All post-flop | 455 | 308 | 318.33 | 294 |

Opus finds more of the solver's bets and raises: 55 of 109, against 28.33 for our trained model and 9 for Gemma. Our trained model finds more of the checks: 128.00 of 130, against 96 for Opus. It almost never finds a bet. The solver bet in only 34 of these decisions, so the bet row is the least certain.

## 5. Reasoning

Opus decides for itself when to reason at low effort. It billed no reasoning tokens on 192 of the 500 decisions. In 91 of those, it showed its working in the reply itself.

| Replies | Decisions | Solver's move chosen | Exact match, % | 95% range, % |
|---|---|---|---|---|
| No reasoning tokens | 192 | 162 | 84.4 | 79.2 to 89.6 |
| Some reasoning tokens | 308 | 180 | 58.4 | 52.9 to 64.0 |

This split does not show that reasoning hurts. Opus chose which decisions to reason about, and it may reason more when a decision is harder. These runs cannot tell the two apart.

| What each number counts, per decision | Mean | Median | Largest |
|---|---|---|---|
| Input tokens | 438.4 | 446 | 488 |
| Output tokens, reasoning included | 195.0 | 191 | 707 |
| Reasoning tokens | 165.6 | 165 | 704 |
| Seconds | 4.44 | 4.43 | 13.22 |

No reply reached the 2,000-token limit, and Opus refused none.

## 6. Cost, time and energy

Every hosted figure comes from OpenRouter's usage report for each call. Our models' cost prices their time on Colab's L4 card at 2.73 compute units an hour and 0.10 USD a unit.

| Way of choosing | Cost per 1,000 decisions, USD | Seconds per decision, mean |
|---|---|---|
| Claude Opus 5.5, low effort | 5.653 | 4.44 |
| Qwen3.5 397B A17B | 0.179 | 0.48 |
| Gemma 4 26B A4B | 0.022 | 0.52 |
| Our 4-bit LoRA, three seeds | 0.031 to 0.032 | 0.41 to 0.43 |

All 3,300 validation decisions would cost about 18.65 USD on Opus at this rate. One provider, Claude Platform on AWS, served all 500 calls.

EcoLogits 0.12.0 estimates 626 to 1,181 Wh per 1,000 decisions for Opus. It warns that the figure is imprecise, because Opus's size is not public. It counts output tokens and leaves input tokens out.

**Two keys paid for the runs.** The first 4 calls went out on another OpenRouter key, which was set in the shell. The script took that key before the one in the key file. The mistake came to light when that key ran short of credit and OpenRouter refused two requests with status 402. OpenRouter does not bill refused requests.

| Key | Decisions paid for | Cost, USD |
|---|---|---|
| The other key, set in the shell | 4 | 0.027860 |
| This project's key, from the key file | 496 | 2.798580 |
| Both | 500 | 2.826440 |

The script now uses the key file whenever one is given, and its progress file says where the key came from. A key file without a key stops the run. OpenRouter's usage figure for the project's key rose by exactly 2.798580 USD. The other key's charge comes from the saved replies alone.

## 7. Limits

1. **500 decisions leave a range of 9 points.** That is the width of the range for Opus minus our LoRA mean. The true difference may favour either model.
2. **Opus reasoned and the other hosted models did not.** The runs do not say how Gemma or Qwen would score with reasoning on.
3. **Low effort is one setting of five.** Higher efforts cost more, and their scores are unknown.
4. **The reading matters.** The start rule alone would put Opus at 52.6%, with 91 invalid replies.
5. **A second run may give other replies.** Opus takes no temperature, and Gemma changed its move on 6 of 100 decisions between its own two runs.

## 8. Files and how to rebuild

Two results files sit beside this report. The one that ends in `_results.json` holds the scores on all 500 decisions. The one that ends in `_results_new_400.json` holds the scores on the new 400 alone. They are the score step's `scores_joined.json` and `scores.json`.

The raw data stays outside git, in Joseph's data folder under `batch5/`:

| File | What it holds | SHA-256 |
|---|---|---|
| `large_model_opus_trial_12-18-2026/sample.json` | the first 100 drawn keys | 3bbdb8974afdab242b276729a49af15e62230c07da0e2c82e6dce6bf35f25323 |
| `large_model_opus_trial_12-18-2026/calls.jsonl` | every request on the first 100: tokens, cost, seconds, reply | 333013f513a3cf2c5c1b1a2444e93787000f9bd07364f21295b603d19e1fb6fb |
| `large_model_opus_400_12-18-2026/sample.json` | the new 400 drawn keys | 6f97a3ad1b966a2bb618651ddc9cd568931b81c9276d96f2169dbab0f8447eaf |
| `large_model_opus_400_12-18-2026/calls.jsonl` | every request on the new 400 | 67ee374f212ffb871afa8292ecc95c314b1a6472495ddee5932f409a1b536228 |
| `large_model_opus_400_12-18-2026/scores.json` | the scores on the new 400 | 9b997064c71c5d2d681e8a81835a13de43a9e37df3fba6dbeec37b2d0197becc |
| `large_model_opus_400_12-18-2026/scores_joined.json` | the scores on all 500 | 7ab1ecf0acdfa7833011064f7706a66dbd03c9096977a3c0aa0fef8b327d4ebe |

Gemma's and Qwen's replies are in `large_model_full_12-18-2026/calls.jsonl`. Their report is `large_model_poker_full_decision_models_12-18-2026-rev01.md`.

The commands are in CLAUDE.md under "Scoring large hosted models on batch 5's poker decisions". The second draw used `--size 400 --exclude` with the first `sample.json`. The run used `--model anthropic/claude-opus-5.5 --cap 2.80 --workers 4` and `--key-file`. The score step used `--other-calls` with the 3,300-decision run's calls, and `--join` with the first run's folder for the 500. The code is `decision_model/hosted_poker_scoring.py`.
