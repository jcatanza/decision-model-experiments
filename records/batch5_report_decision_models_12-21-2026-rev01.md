# Batch 5: four ways to train a decision model for poker

Joseph Catanzarite, with Claude as research partner. 21 December 2026.

A decision model reads a situation and gives a probability to each listed move. Batches 1 to 4 trained decision models for fourth downs in American football. Batch 5 asks which of four training methods works best on a second kind of decision, poker. Every method starts from the same language model, Qwen3.5-4B, which has about 4 billion weights. A weight is one of the numbers that a model learned.

The right answer for each decision is the move of a solver, a program that computes strong poker play. *Exact match* is the share of decisions where the model picks the solver's move, amount included. A 95% range shows how far chance could plausibly move a figure.

## The answer

1. **Use 4-bit LoRA.** It trains small tables of numbers beside the model's own weights. It picked the solver's exact move on 69.2% of 3,300 decisions, the mean of three trained versions. The same model scored 31.1% before training.
2. **Its lead over the cheapest method is small.** Head only trains one small layer and leaves the model unchanged. It scored 67.8%, which is 1.4 points lower (95% range 0.2 to 2.6). Its training needs about a sixth of the graphics card time and energy that 4-bit LoRA needs.
3. **Storing the model's weights in 16 bits instead of 4 brought no gain.** 16-bit LoRA scored 68.5%. Three trained versions of each method do not separate the two.
4. **rsLoRA failed at the one setting we tried.** This variant trains four times as many numbers. It scored 52.6%, which is 16.6 points below 4-bit LoRA. Always picking the first listed move scores 51.5%, and one of its three versions did exactly that.
5. **4-bit LoRA beats two much larger models that we did not train.** It leads Gemma 4 26B A4B by 4.2 points and Qwen3.5 397B A17B by 12.5 on the same 3,300 decisions. It is not separated from Claude Opus 5.5 on 500 decisions.
6. **The trained versions almost never bet.** They learned how often the solver bets, but barely when.

![Exact match for nine ways of choosing a move](batch5_exact_match_12-21-2026-rev01.png)

*Figure 1 shows exact match on the 3,300 validation decisions. Each line is a 95% range, and each hollow dot is one trained version.*

## One decision, worked through

This decision is real. The player holds the jack and the nine of clubs. The shared cards are the jack of spades, the eight of diamonds and the three of clubs. The opponent checks, which passes the turn without a bet, and the pot holds 6 chips.

The prompt lists two moves, "A. Check" and "B. Bet 2". The solver bets 2. We trained 4-bit LoRA three times, and each version gave these probabilities:

| Trained with | Check | Bet 2 | Its pick | Right? |
|---|---|---|---|---|
| seed 3407 | 80% | 20% | Check | no |
| seed 3408 | 47% | 53% | Bet 2 | yes |
| seed 3409 | 68% | 32% | Check | no |

A version always picks its likeliest move, so the method scores one third on this decision. The method's exact match is the mean of such scores over all 3,300 decisions.

A seed fixes the random choices of training, such as the order of the decisions. *Training luck* is the spread between versions that differ only in their seed.

## The four methods

| Method | What trains | Numbers trained | The model's own weights are stored as |
|---|---|---|---|
| Head only | one small layer that reads the model's internal numbers | 17,927 | 4-bit numbers |
| 4-bit LoRA | added tables of rank 16 | 30,474,240 | 4-bit numbers |
| 16-bit LoRA | added tables of rank 16 | 30,474,240 | 16-bit numbers |
| rsLoRA | added tables of rank 64 | 121,896,960 | 16-bit numbers |

**LoRA** (low-rank adaptation) leaves the model's own weights as they are. Beside each chosen table of weights, it trains two thin tables and adds their product. The *rank* is the width of the thin tables. The *scale* multiplies the product before LoRA adds it.

**rsLoRA** (rank-stabilized LoRA) computes the scale by a rule designed for high ranks. Here it has rank 64 and scale 2. The two ordinary LoRA methods have rank 16 and scale 1.

**Head only** runs the unchanged model once per decision and records 2,560 internal numbers at each of eight depths. The new layer, the *head*, turns the numbers at one depth into a score for each of seven kinds of move. A cross-check inside the training decisions chose depth 20 of 32. The validation scores played no part in that choice; across the eight depths they run from 63.2% to 68.3%.

All methods trained on the same 5,440 decisions from PokerBench, a public set of poker decisions. They scored on 3,300 others, the *validation decisions*. Of these, 300 are *pre-flop*, before any shared card, and 3,000 are *post-flop*.

## Results

*Action accuracy* counts a pick as right when the kind of move matches, whatever the amount. Two heuristic rules need no model. The most-common-move rule picks the listed kind that the solver chose most often in training. The other rule picks the first listed move.

**Table 1 gives the percent of decisions right.** The three LoRA rows are means over three trained versions.

| Way of choosing | Exact match (95% range) | Lowest and highest version | Pre-flop exact match | Post-flop exact match | Action accuracy |
|---|---|---|---|---|---|
| 4-bit LoRA | 69.2 (67.8 to 70.7) | 68.8 and 69.8 | 86.8 | 67.5 | 69.3 |
| 16-bit LoRA | 68.5 (67.1 to 70.0) | 67.8 and 69.8 | 85.9 | 66.8 | 68.6 |
| Head only | 67.8 (66.2 to 69.4) | one version | 85.0 | 66.1 | 67.8 |
| rsLoRA, rank 64 | 52.6 (51.1 to 54.3) | 51.5 and 54.1 | 60.4 | 51.9 | 52.6 |
| First listed move | 51.5 (49.8 to 53.2) | no training | 55.3 | 51.2 | 51.5 |
| Most-common-move rule | 50.4 (48.7 to 52.1) | no training | 43.0 | 51.2 | 50.4 |
| The model, untrained | 31.1 (29.5 to 32.6) | no training | 48.7 | 29.3 | 32.9 |

The ranges in Table 1 come from 10,000 *bootstrap samples*. Each sample redraws the 3,300 decisions with replacement and computes the score again. The seeds stay fixed, so these ranges leave out training luck.

Table 2 therefore gives two ranges for each difference. The first redraws the decisions. The second, a t-interval, treats each version's score as one sample, so it counts training luck. We call two methods *not separated* when either range includes zero.

**Table 2 gives differences in exact match on the same 3,300 decisions, in percentage points.**

| Difference | Points | 95% range, decisions redrawn | 95% range, training luck | Reading |
|---|---|---|---|---|
| 4-bit LoRA minus head only | +1.4 | 0.2 to 2.6 | 0.1 to 2.7 | 4-bit LoRA leads narrowly |
| 16-bit LoRA minus head only | +0.7 | -0.6 to 2.0 | -2.1 to 3.5 | not separated |
| 16-bit LoRA minus 4-bit LoRA | -0.7 | -1.3 to -0.2 | -3.0 to 1.6 | not separated |
| rsLoRA minus 16-bit LoRA | -15.9 | -17.2 to -14.5 | -18.7 to -13.1 | rsLoRA is worse |
| rsLoRA minus 4-bit LoRA | -16.6 | -18.0 to -15.2 | -19.5 to -13.7 | rsLoRA is worse |
| rsLoRA minus head only | -15.2 | -16.8 to -13.5 | -18.5 to -11.9 | rsLoRA is worse |
| rsLoRA minus the most-common-move rule | +2.2 | 1.2 to 3.2 | -1.1 to 5.5 | not separated |
| 4-bit LoRA minus the most-common-move rule | +18.8 | 17.2 to 20.4 | 17.5 to 20.1 | 4-bit LoRA leads |

The first row is close. Both ranges stop just above zero, and each counts one source of chance; a range that counted both would be wider. We also chose 4-bit LoRA as the best LoRA method after seeing these scores, which tilts the row in its favour.

**Table 3 gives exact match by the solver's kind of move, in percent.**

| The solver's move | Decisions | 4-bit LoRA | 16-bit LoRA | Head only | rsLoRA |
|---|---|---|---|---|---|
| Fold | 877 | 81.6 | 81.3 | 74.9 | 81.3 |
| Call | 831 | 70.7 | 71.3 | 69.0 | 22.8 |
| Check | 787 | 98.9 | 99.8 | 94.8 | 99.9 |
| Raise | 523 | 36.6 | 32.3 | 42.1 | 9.1 |
| Bet | 282 | 4.1 | 0.2 | 14.9 | 0.4 |

### What went wrong with rsLoRA

rsLoRA learned little more than to pick the first listed move. The version trained with seed 3409 picked it on all 3,300 decisions. The versions trained with seeds 3407 and 3408 picked it on 85% and 89%, against 63% to 64% for the 4-bit LoRA versions. After the flop, the first listed move is always Fold or Check. So rsLoRA found only 12% of the solver's 704 post-flop calls.

Training itself went badly. The *training loss* measures how little probability a version gives to the solver's moves, so lower is better. Over the last 17 of 170 steps, the version trained with seed 3407 averaged 0.851 under rsLoRA and 0.717 under 4-bit LoRA. The three rsLoRA versions ended between 0.851 and 0.929, and the six ordinary LoRA versions between 0.675 and 0.717.

The version that always picks the first move, trained with seed 3409, also had the roughest training. Its loss jumped to 3.76 at step 42, the highest of any version.

## Beside large hosted models

Three large models answered the same decisions on 18 December through OpenRouter, a paid service. Table 4 compares only decisions that both sides answered.

**Table 4 gives exact match on matching decisions.** Scores are percents. Leads are percentage points, with 95% ranges from redrawn decisions.

| Hosted model | Decisions | Its score | 4-bit LoRA's score | 4-bit LoRA's lead | Head only's score | Head only's lead |
|---|---|---|---|---|---|---|
| Gemma 4 26B A4B | 3,300 | 65.0 | 69.2 | 4.2 (2.8 to 5.6) | 67.8 | 2.8 (1.1 to 4.5) |
| Qwen3.5 397B A17B | 3,300 | 56.8 | 69.2 | 12.5 (10.8 to 14.2) | 67.8 | 11.1 (9.1 to 13.0) |
| Claude Opus 5.5 | 500 | 68.4 | 71.2 | 2.8 (-1.7 to 7.3), not separated | 68.2 | -0.2 (-5.2 to 4.8), not separated |

The hosted models wrote a letter, while ours chose by probabilities. Opus also reasoned before it answered, at its low setting. `large_model_poker_full_decision_models_12-18-2026-rev01.md` and `large_model_poker_opus_decision_models_12-18-2026-rev01.md` give the details.

## Why the trained versions almost never bet

On 1,100 of the 3,300 decisions, the player may check for free or put chips in. In this section, *betting* means any listed bet or raise. The solver bets on 313 of these 1,100 decisions, or 28.5%. In the training decisions it bets on 523 of 1,775, or 29.5%.

1. **The versions learned how often the solver bets.** The six ordinary LoRA versions give betting a mean probability of 25.1% to 32.4% over the 1,100 decisions.
2. **They barely learned when.** Their mean is 27.7% to 36.9% where the solver bets, and 24.0% to 31.2% where it checks. Take one decision of each sort at random. A version gives the betting one the higher probability in 61% to 67% of such pairs. A coin flip would manage 50%.
3. **So checking is almost always the likelier move.** With one bet listed, a version bets only when betting passes 50%. The six versions picked a bet on 0, 63, 1, 5, 1 and 0 of the 1,100 decisions.

![Probability given to betting where the solver bets and where it checks](batch5_betting_12-21-2026-rev01.png)

*Figure 2 shows the probability that each 4-bit LoRA version gives to betting, on the 1,100 decisions where Check is listed.*

**Forcing more bets would lower the score.** The six versions pick the solver's exact move on 786 to 798 of the 1,100 decisions. Suppose each one bet on its 313 most bet-like decisions, as many as the solver does. The solver bets on only 113 to 135 of those. The version would then pick the solver's exact move on 697 to 743. Many probabilities tie, so these last two counts are means over every order of the ties.

Opus shows the same trade. Its 500 decisions hold 170 with Check listed. Opus bet on 58, and the solver also bet on 24 of those. It matched the solver's exact move on 116 of the 170. Always checking matches 130.

Head only bets more, on 93 decisions, and the solver bets on 52 of those. Its probabilities spread wider, up to 80%. It ranks a pair of decisions no better than the best LoRA versions do, at 67%.

The rsLoRA version trained with seed 3409 gives betting 44.8% on average. It gives slightly *less* where the solver bets (43.4%) than where the solver checks (45.4%). On 384 decisions its betting total passes 50%, but two listed moves share it, and Check stays the likeliest single move.

## Cost

**Table 5 gives the cost of each method.** The first column says what each number counts. LoRA figures are means over three versions, except the peak memory, which is the highest.

| | Head only | 4-bit LoRA | 16-bit LoRA | rsLoRA |
|---|---|---|---|---|
| Card minutes to train one version | 12.2 | 72.5 | 73.3 | 73.0 |
| Card energy to train one version, watt-hours | 14.6 | 86.1 | 87.1 | 86.6 |
| Compute units to train one version | 0.55 | 3.30 | 3.33 | 3.32 |
| Peak card memory, billions of bytes | 10.4 | 9.9 | 13.6 | 15.4 |
| Seconds per decision, read one at a time | 0.37 | 0.42 | 0.40 | 0.39 |
| Card energy per decision, joules | 21.3 | 24.3 | 22.2 | 22.0 |
| Cost per 1,000 decisions, USD | 0.028 | 0.032 | 0.030 | 0.030 |

The card is an NVIDIA L4 on Google Colab. A compute unit is Colab's billing unit, 0.10 USD, and the L4 uses 2.73 units an hour.

Head only's figures are partly estimates. Its training cost is the recording's, in proportion to the 5,440 training decisions among the 8,740 recorded. Its cost per decision is the untrained model's, because the head reads the same single pass. Fitting heads at all eight depths also took a laptop 10 minutes.

Batch 5 used 46.69 of its 48 compute units, with the last run counted by its notebook's clock. Joseph's Colab balances give 33.42 of them, and the clock gives 13.27. His balance after that run is not in yet.

## Limits

1. **The rsLoRA result is about one setting.** It differed from ordinary LoRA in both rank (64 against 16) and scale (2 against 1). The learning rate, which sets the size of each training step, stayed the same. We cannot say which change did the harm.
2. **We did not try more training data.** The 5,440 training decisions are about 1% of PokerBench's training files. More data might change the order of the methods, or teach a version when to bet.
3. **Exact match ignores the cost of a miss.** PokerBench stores no value for each move. A miss that costs a tenth of a chip counts the same as one that loses the pot.
4. **The validation decisions come from PokerBench's training files.** No prompt appears in both our training and validation decisions, but we did not look for closely related hands. PokerBench's own evaluation files stay undownloaded, so nobody should set these scores beside published ones.
5. **Head only and LoRA read the decisions differently.** The head's numbers come from groups of 8, while the LoRA versions read one decision at a time. Grouping changes a model's numbers slightly.

## What the plan fixed, and what came later

The plan of 14 December fixed the main score, both kinds of range and three questions. Does changing the model's weights help? Does 4-bit storage cost accuracy? Does rsLoRA at rank 64 beat 16-bit LoRA? The first, third and fourth rows of Table 2 answer them. The plan also named the untrained model and the most-common-move rule.

We added four comparisons later, after seeing some scores. They are rsLoRA against 4-bit LoRA, the first-listed-move rule, the hosted models and the study of betting.

Two choices changed before any score. The head got seven kinds of move in place of five, because a fifth of post-flop lists hold two amounts of one kind. We also dropped 202 rows whose prompts appear twice with different answers.

## Checks

1. **Every version scored exactly the 3,300 validation decisions.** The script that gathered these numbers stops if a decision is missing, repeated or changed.
2. **Every reading check passed.** Each run read 8 prompts alone and as one group, and compared the letters' scores. The largest gap was 0.25 against a limit of 1.0. A second comparison gave 0 against a limit of 0.5.
3. **Separate code agrees.** Seeds 3407, 3408 and 3409 gave 2,303, 2,282 and 2,269 right answers with 4-bit LoRA. They gave 2,303, 2,236 and 2,244 with 16-bit LoRA, and 1,786, 1,725 and 1,701 with rsLoRA.
4. **Two runs stopped part way, and neither left a score.** On 15 December, we released a runtime by mistake during the third 4-bit version. On 20 December, a laptop restart ended the first rsLoRA run. Both trainings started again from the beginning, with the same seeds.

## How to rebuild

`batch5_report_decision_models_12-21-2026-rev01_results.json` holds the numbers above, each version's run folder and the fingerprint of its predictions. To rebuild it and both charts:

1. Fit the head with `decision_model/fit_poker_heads.py` on part 1's saved numbers.
2. Run `decision_model/batch5_report.py` on the run folders, the fit and the hosted models' replies.

`CLAUDE.md` gives both commands in full. Neither runs a language model. The run folders are in Google Drive under `decision-model-experiments/batch5`. The plan is `batch5_plan_decision_models_12-14-2026-rev01.md`.
