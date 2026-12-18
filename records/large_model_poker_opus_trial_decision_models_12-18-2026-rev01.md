# Claude Opus 5.5 on 100 of batch 5's poker decisions

Joseph Catanzarite, with Claude as research partner. The trial ran on 18 December 2026 from 10:39 to 10:59 UTC.

## The answer

1. Claude Opus 5.5, reasoning at low effort, scored 72.0% exact match on the 100 validation decisions of the first trial.
2. Our Qwen3.5-4B after 4-bit LoRA training scored 72.7% on the same decisions, as the mean of three seeds. Opus trails it by 0.7 points, with a 95% range of -10.3 to 9.0.
3. So 100 decisions cannot separate Opus from our trained 4B model. Nor can they separate it from Gemma 4 26B A4B. Opus leads Gemma by 4.0 points, with a range of -6.0 to 14.0.
4. Opus leads Qwen3.5 397B A17B by 17.0 points (6.0 to 28.0) and our untrained 4B model by 46.0 points (33.0 to 58.0).
5. The score depends on a rule that we chose after seeing 4 of Opus's replies. The rule reads a letter alone on a reply's last line. Without it, 20 replies count as invalid and Opus scores 54.0%.
6. Opus's 100 decisions cost 0.591 USD. All 3,300 validation decisions would cost about 19.51 USD at the same rate.

## 1. What ran

Exact match is the share of decisions where the model's move equals the solver's move, amount included. Action accuracy counts only the kind of move, such as bet or call.

The decisions and the message are those of the first trial of 18 December. Its report is `large_model_poker_trial_decision_models_12-18-2026-rev01.md`. The message holds PokerBench's prompt, the legal moves as letters A to D, and "Reply with the letter of one move only." The draw used seed 3407 and holds 9 pre-flop and 91 post-flop decisions. Pre-flop means before the first shared cards.

In the first trial, OpenRouter refused every request to Opus, because its reasoning cannot be switched off. This trial therefore gave Opus its own settings. The other models' figures come from the first trial's saved replies, and all of them came out the same again.

| Setting | Claude Opus 5.5 | Gemma 4 26B A4B and Qwen3.5 397B A17B |
|---|---|---|
| Reasoning before the reply | low effort | off |
| Most output tokens per reply, reasoning included | 2,000 | 10 |
| Temperature | none sent; Opus does not take one | 0 |

So the comparison is not like for like. Opus could reason before it answered, and the other two could not.

## 2. Scores on the same 100 decisions

Each range is a 95% range from 10,000 bootstrap samples; each sample redraws the 100 decisions with replacement. The most-common-move rule picks the listed move whose kind the solver chose most often in the training draw.

| Way of choosing | Exact match, % | 95% range, % | Action accuracy, % | 95% range, % | Invalid replies |
|---|---|---|---|---|---|
| Claude Opus 5.5, hosted, low effort | 72.0 | 63.0 to 80.0 | 72.0 | 63.0 to 80.0 | 0 |
| Gemma 4 26B A4B, hosted, untrained | 68.0 | 59.0 to 77.0 | 69.0 | 60.0 to 78.0 | 1 |
| Qwen3.5 397B A17B, hosted, untrained | 55.0 | 45.0 to 65.0 | 57.0 | 47.0 to 66.0 | 0 |
| Our Qwen3.5-4B, untrained | 26.0 | 18.0 to 35.0 | 28.0 | 20.0 to 37.0 | 0 |
| Our 4-bit LoRA, mean of three seeds | 72.7 | 64.7 to 80.3 | 72.7 | 64.7 to 80.3 | 0 |
| Most-common-move rule | 52.0 | 42.0 to 62.0 | 52.0 | 42.0 to 62.0 | 0 |
| First listed move, always letter A | 55.0 | 45.0 to 65.0 | 55.0 | 45.0 to 65.0 | 0 |

On the 91 post-flop decisions, exact match is 70.3% for Opus, 71.1% for the LoRA mean and 68.1% for Gemma. The 9 pre-flop decisions give ranges too wide to read. Opus's runs from 66.7% to 100%.

A paired difference compares two ways of choosing on the same decisions. Each bootstrap sample redraws the decisions once for both.

| Opus minus | Exact match difference, points | 95% range, points |
|---|---|---|
| Our LoRA mean | -0.7 | -10.3 to 9.0 |
| Gemma 4 26B A4B | +4.0 | -6.0 to 14.0 |
| Qwen3.5 397B A17B | +17.0 | 6.0 to 28.0 |
| First listed move | +17.0 | 6.0 to 28.0 |
| Most-common-move rule | +20.0 | 9.0 to 31.0 |
| Our untrained 4B | +46.0 | 33.0 to 58.0 |

## 3. How the replies were read

Two rules read a reply's letter. The start rule comes first. It reads a reply that opens with its letter, such as "B" or "B. Bet 10". The last-line rule reads a reply only when the start rule finds no letter. It accepts a legal capital letter that stands alone on the last line.

One of Opus's replies shows the need. It read "K high, bluffed river; BB check-raise all-in. Fold." and then, on its last line, "**A**". (K means king, and BB is the player in the big blind seat.) The start rule finds no letter there. The last-line rule reads A, which is Fold and the solver's move.

We added the last-line rule after seeing 4 of Opus's replies, 2 of which needed it. A rule chosen after seeing replies can overstate a model's score, so the table gives both scores.

| Rules in use | Replies read | Invalid replies | Exact match, % | 95% range, % |
|---|---|---|---|---|
| Start rule alone | 80 | 20 | 54.0 | 44.0 to 64.0 |
| Start rule, then last-line rule | 100 | 0 | 72.0 | 63.0 to 80.0 |

The last-line rule read 20 replies, and 18 of them named the solver's move. No reply named one move at its start and another on its last line. The rule now applies to every hosted model. It changes none of the 6,800 replies that Gemma and Qwen gave in the first trial and the run on all 3,300 decisions.

## 4. Exact match by the solver's kind of move

The table counts the 91 post-flop decisions by the kind of move the solver chose. Each cell after the second column counts decisions with the solver's exact move. The LoRA column is a mean over three seeds, so it can hold a fraction.

| Solver's move | Decisions | Opus 5.5 | Our LoRA mean | Gemma 4 26B A4B |
|---|---|---|---|---|
| Bet | 8 | 6 | 0.33 | 1 |
| Raise | 13 | 6 | 4.00 | 1 |
| Call | 21 | 11 | 15.00 | 15 |
| Check | 25 | 20 | 24.33 | 23 |
| Fold | 24 | 21 | 21.00 | 22 |
| All post-flop | 91 | 64 | 64.67 | 62 |

In this draw, Opus found more of the solver's bets and raises: 12 of 21, against 4.33 for the LoRA mean and 2 for Gemma. It found fewer of the calls and checks: 31 of 46, against 39.33 and 38. The counts are small. A run on more decisions would have to confirm the pattern.

## 5. Reasoning

Opus decides for itself when to reason at low effort. It billed no reasoning tokens on 38 of the 100 decisions.

| Replies | Decisions | Solver's move chosen | Exact match, % | 95% range, % |
|---|---|---|---|---|
| No reasoning tokens | 38 | 34 | 89.5 | 78.9 to 97.4 |
| Some reasoning tokens | 62 | 38 | 61.3 | 48.4 to 72.6 |

This split does not show that reasoning hurts. Opus chose which decisions to reason about, and it may reason more when a decision is harder. This trial cannot tell the two apart. Of the 38 replies without reasoning tokens, 20 showed their working in the reply itself.

| What each number counts, per decision | Mean | Median | Largest |
|---|---|---|---|
| Input tokens | 439.4 | 444 | 488 |
| Output tokens, reasoning included | 207.7 | 202.5 | 684 |
| Reasoning tokens | 175.6 | 190.5 | 681 |
| Seconds | 4.74 | 4.69 | 13.22 |

No reply reached the 2,000-token limit, and Opus refused none.

## 6. Cost, time and energy

Every hosted figure comes from OpenRouter's usage report for each call. Our models' cost prices their time on Colab's L4 card at 2.73 compute units an hour and 0.10 USD a unit.

| Way of choosing | Cost per 1,000 decisions, USD | Seconds per decision, mean |
|---|---|---|
| Claude Opus 5.5, low effort | 5.911 | 4.74 |
| Qwen3.5 397B A17B | 0.182 | 0.49 |
| Gemma 4 26B A4B | 0.022 | 0.61 |
| Our 4-bit LoRA, three seeds | 0.031 to 0.032 | 0.41 to 0.43 |

Opus cost about 265 times as much per decision as Gemma. At this rate, 500 decisions would cost 2.96 USD. One provider, Claude Platform on AWS, served all 100 calls.

EcoLogits 0.12.0 estimates 664 to 1,256 Wh per 1,000 decisions for Opus. It warns that the figure is imprecise, because Opus's size is not public. It counts output tokens and leaves input tokens out.

**Two keys paid for the trial.** The first 4 calls went out on another OpenRouter key, which was set in the shell. The script took that key before the one in the key file. It went unnoticed until that key ran short of credit and OpenRouter refused two requests with status 402. Refused requests are not billed.

| Key | Decisions paid for | Cost, USD |
|---|---|---|
| The other key, set in the shell | 4 | 0.027860 |
| This project's key, from the key file | 96 | 0.563252 |
| Both | 100 | 0.591112 |

The script now uses the key file whenever one is given, and its progress file says where the key came from. A key file without a key stops the run. OpenRouter's usage figure for the project's key rose by exactly 0.563252 USD. The other key's charge comes from the saved replies alone.

## 7. Limits

1. **100 decisions give wide ranges.** The range for Opus minus our LoRA mean spans 19 points.
2. **The last-line rule came after a look at 4 replies.** It moves Opus from 54.0% to 72.0%.
3. **Opus reasoned and the other hosted models did not.** The trial does not say how Gemma or Qwen would score with reasoning on.
4. **Low effort is one setting of five.** Higher efforts cost more, and their scores are unknown.
5. **Opus takes no temperature.** A second run may give other replies.

## 8. Files and how to rebuild

The results JSON beside this report is the score step's `scores.json`. The data stays outside git, in the main checkout under `runs/batch5_opus_trial/`:

| File | What it holds | SHA-256 |
|---|---|---|
| `sample.json` | the 100 drawn keys, the same file as the first trial's | 3bbdb8974afdab242b276729a49af15e62230c07da0e2c82e6dce6bf35f25323 |
| `calls.jsonl` | every request: tokens, cost, seconds, reply | 333013f513a3cf2c5c1b1a2444e93787000f9bd07364f21295b603d19e1fb6fb |
| `scores.json` | every score, count and cost per model in this report | ed925094f25735b3375895157adcacf21e2e827b5ed09b72da44d0a24bbbb1b6 |

The commands are in CLAUDE.md under "Scoring large hosted models on batch 5's poker decisions". The run used `--model anthropic/claude-opus-5.5 --cap 1.00 --workers 4` and `--key-file`. The score step used `--other-calls` with the first trial's `calls.jsonl`. The code is `decision_model/hosted_poker_scoring.py`.
