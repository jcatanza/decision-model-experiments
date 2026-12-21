# Does a crowd's own forecast leave room for something better?

Joseph Catanzarite, with Claude as research partner. The design was fixed on 20 December 2026, and this report was written on 21 December 2026 (UTC).

Manifold is a prediction market that runs on play money. People bet on yes-or-no questions, and their bets set a price between 0 and 1. That price is the crowd's forecast: 0.40 means a 40% chance of YES. We asked whether simple rules can bet against that price and gain. The answer helps us decide whether forecasting questions suit a trained decision model.

## The answer

1. **By the reading fixed in advance, the result is "room found".** Three simple rules, fitted on older questions, each gained on 5,598 newer ones. The best rule gained 0.0466 per question (95% range 0.0346 to 0.0588).
2. **The room is one plain tilt.** The crowd priced YES too high. On those 5,598 questions its mean price was 0.432, and 0.384 of them resolved YES.
3. **Nothing we fitted beats always betting no.** Always betting no gained 0.0478 per question (0.0355 to 0.0602). The best rule gained 0.0012 less, with a range from 0.0037 less to 0.0011 more.
4. **We compared the rules with always betting no after we saw the results.** The design did not plan that comparison.
5. **More than half of the newer questions have no known outcome.** Of the 13,033 that met the design's conditions, 7,147 (54.8%) had not resolved when Manifold made its files.

## What this means for a testbed

A trained model would have to beat "always bet no", and not only the crowd's price. A model could learn the plain tilt from older questions and look skilled against the price alone. It would then have learned one fact about this crowd, and nothing about any question.

This check does not show that a model could do better. The rules saw only the price. A trained model would also read the question, and no model ran here.

## The largest limit

We scored only the questions that had resolved YES or NO by early July 2024. Another 7,147 were still unresolved. They may end differently, and we cannot know how.

A modest difference would be enough to change the answer. Suppose YES comes up on those 7,147 questions 3.7 percentage points more often than their prices say. Always betting no would then gain nothing overall. On the 5,598 resolved questions, YES came up 4.8 points less often than the prices said.

There is a sign that the two groups differ. Between day 7 and day 30 after creation, prices fell by 0.041 on 3,065 questions that later resolved YES or NO. They fell by only 0.005 on 6,842 questions that stayed unresolved.

The design planned a repeat on questions created before 1 January 2024, because fewer of those would be unresolved. The gains were there too, but 2,941 of the 6,806 (43.2%) were unresolved. **So the repeat does not settle the matter.**

## 1. A payoff, worked through

This example is made up. A question's price is 0.40, and we bet no.

- If it resolves NO, the bet gains 0.40.
- If it resolves YES, the bet loses 0.60.

Suppose 100 questions all have that price. If the price is right, 40 resolve YES. The bets gain 60 × 0.40 = 24 and lose 40 × 0.60 = 24, so they gain nothing. If only 35 resolve YES, they gain 65 × 0.40 = 26 and lose 35 × 0.60 = 21. That leaves 5, or 0.05 per question.

So the mean gain from always betting no equals the mean price minus the share that resolved YES. In our data that is 0.4316 - 0.3839 = 0.0478, computed from the unrounded figures.

A bet on yes works the other way round. At a price of 0.40 it gains 0.60 or loses 0.40.

## 2. The design

We wrote the design and the reading into the script and committed them (e8bedad) before we downloaded either file.

1. **Decision time.** Each rule decides 7 days after a question's creation. We repeat everything at 1 day and at 30 days.
2. **Questions.** At its decision time, a question must be unresolved, open for betting and have at least 10 different bettors. Nothing that happens later should change whether it enters. Close dates are the one gap, and section 5 covers it.
3. **The crowd's forecast.** It is the price after the last bet before the decision time.
4. **Fitting set.** The rules are fitted on questions decided and resolved before 1 July 2023.
5. **Held-out set.** The rules are scored on questions decided on or after that date. Nothing was tuned on them.
6. **Bets.** At each question a rule bets yes, bets no or does not bet, for one share at the crowd's price.
7. **Reading.** The reading is "room found" if any rule passes at 7 days. A rule passes when the 95% range of its mean payoff per question lies wholly above zero. Otherwise the reading is "no room found by simple rules".

The three rules see nothing but the price:

- **Calibration rule.** It splits prices into ten equal bins and notes how often each bin resolved YES in the fitting set. It bets when that share differs from the price by more than a set margin.
- **Long-shot rule.** It bets no when the price is below a set limit, and yes when the price is above 1 minus that limit.
- **Recalibration rule.** It fits a smooth curve that turns each price into a corrected forecast. It bets when the two differ by more than a set margin.

Each margin or limit was chosen inside the fitting set, by a 5-fold cross-check. The cross-check splits the set into five blocks and scores each block with a rule fitted on the other four.

Every 95% range comes from 10,000 bootstrap samples. Each sample redraws whole question creators with replacement, because one creator's questions tend to go together.

## 3. The questions

The markets file holds 130,091 markets, and 100,325 of them are yes-or-no questions. The bets file holds 9,115,727 bet records, from 17 December 2021 to 4 July 2024.

The table follows the 100,325 questions. Each question that did not enter is counted once, at the first condition it failed.

| What each number counts: questions | 7 days | 1 day | 30 days |
|---|---|---|---|
| Decision time later than the last bet on file | 486 | 139 | 1,872 |
| Older market type at the decision time | 1,680 | 1,680 | 1,680 |
| Already resolved | 26,134 | 10,453 | 39,761 |
| Closed for betting | 943 | 1,331 | 1,151 |
| Fewer than 10 bettors | 50,607 | 72,346 | 35,604 |
| **Entered** | **20,475** | **14,376** | **20,257** |
| Of those, fitting side | 3,434 | 2,522 | 2,262 |
| Of those, decided before 1 July 2023 but not resolved by then (unused) | 4,008 | 2,310 | 4,893 |
| Of those, held-out side | 13,033 | 9,544 | 13,102 |
| **Fitting set: resolved YES or NO** | **3,213** | **2,371** | **2,124** |
| **Held-out set: resolved YES or NO** | **5,598** | **4,552** | **4,784** |

At 7 days, 1,647 creators wrote the 5,598 held-out questions. The largest creator wrote 2.9% of them.

The next table shows how the held-out side ended. "Another way" means that the creator cancelled the question or resolved it to a percentage.

| Held-out side | Entered | YES | NO | Another way | Unresolved | Unresolved, % |
|---|---|---|---|---|---|---|
| 7 days | 13,033 | 2,149 | 3,449 | 288 | 7,147 | 54.8 |
| 1 day | 9,544 | 1,970 | 2,582 | 197 | 4,795 | 50.2 |
| 30 days | 13,102 | 1,609 | 3,175 | 240 | 8,078 | 61.7 |
| 7 days, created before 2024 | 6,806 | 1,327 | 2,327 | 211 | 2,941 | 43.2 |
| 1 day, created before 2024 | 4,941 | 1,198 | 1,717 | 140 | 1,886 | 38.2 |
| 30 days, created before 2024 | 7,367 | 1,085 | 2,381 | 177 | 3,724 | 50.5 |

The 13,033 questions at 7 days split by month of creation as follows.

| Created | Entered | YES | NO | Another way | Unresolved | Unresolved, % |
|---|---|---|---|---|---|---|
| June 2023 | 138 | 18 | 56 | 2 | 62 | 44.9 |
| July 2023 | 738 | 138 | 311 | 19 | 270 | 36.6 |
| August 2023 | 1,377 | 240 | 538 | 34 | 565 | 41.0 |
| September 2023 | 1,135 | 237 | 380 | 32 | 486 | 42.8 |
| October 2023 | 1,160 | 282 | 453 | 67 | 358 | 30.9 |
| November 2023 | 977 | 217 | 342 | 36 | 382 | 39.1 |
| December 2023 | 1,281 | 195 | 247 | 21 | 818 | 63.9 |
| January 2024 | 1,814 | 230 | 328 | 30 | 1,226 | 67.6 |
| February 2024 | 1,175 | 205 | 219 | 22 | 729 | 62.0 |
| March 2024 | 1,330 | 181 | 245 | 17 | 887 | 66.7 |
| April 2024 | 923 | 114 | 191 | 6 | 612 | 66.3 |
| May 2024 | 561 | 69 | 106 | 2 | 384 | 68.4 |
| June 2024 | 424 | 23 | 33 | 0 | 368 | 86.8 |

## 4. How good the crowd is

A forecast is well calibrated when, among questions priced near 0.30, about 30% resolve YES. The table sorts the 5,598 held-out questions at 7 days by price.

| Price | Questions | Mean price | Share that resolved YES | Share minus price | 95% range |
|---|---|---|---|---|---|
| 0.0 to 0.1 | 905 | 0.050 | 0.023 | -0.027 | -0.035 to -0.018 |
| 0.1 to 0.2 | 805 | 0.149 | 0.096 | -0.053 | -0.072 to -0.034 |
| 0.2 to 0.3 | 615 | 0.247 | 0.193 | -0.054 | -0.086 to -0.022 |
| 0.3 to 0.4 | 538 | 0.349 | 0.297 | -0.052 | -0.088 to -0.014 |
| 0.4 to 0.5 | 451 | 0.451 | 0.390 | -0.060 | -0.105 to -0.015 |
| 0.5 to 0.6 | 468 | 0.547 | 0.481 | -0.066 | -0.114 to -0.017 |
| 0.6 to 0.7 | 441 | 0.649 | 0.590 | -0.060 | -0.109 to -0.010 |
| 0.7 to 0.8 | 453 | 0.747 | 0.669 | -0.079 | -0.125 to -0.034 |
| 0.8 to 0.9 | 483 | 0.848 | 0.812 | -0.037 | -0.075 to -0.001 |
| 0.9 to 1.0 | 439 | 0.950 | 0.948 | -0.003 | -0.026 to +0.019 |

YES came up less often than the price said in all ten rows. In nine of them the 95% range excludes zero. That is the tilt.

![Share that resolved YES against the crowd's price, at the three decision times](crowd_forecast_check_calibration_12-20-2026-rev01.png)

*Each dot is one tenth of the price scale, and the number beside it counts its held-out questions. Dots below the line mean that YES was priced too high.*

The Brier score is the mean squared gap between forecast and outcome, where YES counts as 1 and NO as 0. Lower is better. The corrected forecast comes from the recalibration rule's curve.

| Decision time | Held-out questions | Crowd's Brier score | Corrected forecast's Brier score | Corrected minus crowd |
|---|---|---|---|---|
| 7 days | 5,598 | 0.1495 (0.1438 to 0.1552) | 0.1472 (0.1414 to 0.1529) | -0.0023 (-0.0033 to -0.0013) |
| 1 day | 4,552 | 0.1611 (0.1520 to 0.1706) | 0.1605 (0.1515 to 0.1700) | -0.0006 (-0.0022 to +0.0009) |
| 30 days | 4,784 | 0.1184 (0.1125 to 0.1242) | 0.1150 (0.1088 to 0.1212) | -0.0034 (-0.0045 to -0.0023) |

The crowd knows a lot. At 7 days, a forecast that always gives the fitting set's share of YES scores 0.2389, against the crowd's 0.1495. The corrected forecast improves the crowd's score by only 1.5%.

## 5. The rules

Each payoff below is in shares of play money, where a winning share pays 1. "Smallest detectable" is the mean payoff per question that the held-out set would find 80% of the time at the 5% level.

| Decision time and rule | Yes bets | No bets | Mean payoff per question | Mean payoff per bet | Smallest detectable |
|---|---|---|---|---|---|
| 7 days, calibration, margin 0.03 | 461 | 2,908 | +0.0278 (+0.0180 to +0.0376) | +0.0463 (+0.0300 to +0.0623) | 0.0139 |
| 7 days, long-shot, limit 0.15 | 670 | 1,328 | +0.0058 (+0.0022 to +0.0091) | +0.0161 (+0.0062 to +0.0255) | 0.0049 |
| 7 days, recalibration, margin 0.01 | 0 | 4,761 | +0.0466 (+0.0346 to +0.0588) | +0.0548 (+0.0407 to +0.0693) | 0.0171 |
| 1 day, calibration, margin 0.02 | 507 | 2,669 | +0.0181 (+0.0073 to +0.0295) | +0.0260 (+0.0105 to +0.0421) | 0.0158 |
| 1 day, long-shot, limit 0.15 | 573 | 837 | +0.0022 (-0.0017 to +0.0060) | +0.0070 (-0.0054 to +0.0199) | 0.0055 |
| 1 day, recalibration, margin 0.01 | 0 | 3,624 | +0.0283 (+0.0156 to +0.0417) | +0.0355 (+0.0195 to +0.0525) | 0.0187 |
| 30 days, calibration, margin 0.01 | 467 | 3,722 | +0.0457 (+0.0370 to +0.0549) | +0.0522 (+0.0423 to +0.0627) | 0.0130 |
| 30 days, long-shot, limit 0.50 | 1,660 | 3,119 | +0.0309 (+0.0210 to +0.0414) | +0.0309 (+0.0210 to +0.0414) | 0.0147 |
| 30 days, recalibration, margin 0.01 | 0 | 3,800 | +0.0490 (+0.0400 to +0.0583) | +0.0616 (+0.0503 to +0.0732) | 0.0131 |

All three rules pass at 7 days, so the reading is "room found". The best one, the recalibration rule, never bets yes. At 7 days it bets no at every price from 0.03 to 0.87.

### Against always betting no

We added this comparison after we saw the results. It scores both ways of betting on the same questions, and each bootstrap sample redraws the creators once for both.

| Decision time | Always betting no, per question | Calibration minus always no | Long-shot minus always no | Recalibration minus always no |
|---|---|---|---|---|
| 7 days | +0.0478 (+0.0355 to +0.0602) | -0.0199 (-0.0274 to -0.0128) | -0.0420 (-0.0554 to -0.0292) | -0.0012 (-0.0037 to +0.0011) |
| 1 day | +0.0335 (+0.0208 to +0.0471) | -0.0154 (-0.0236 to -0.0072) | -0.0313 (-0.0458 to -0.0176) | -0.0052 (-0.0077 to -0.0027) |
| 30 days | +0.0485 (+0.0387 to +0.0586) | -0.0027 (-0.0094 to +0.0039) | -0.0176 (-0.0321 to -0.0029) | +0.0005 (-0.0027 to +0.0036) |

No rule has a range above zero in this table. Six of the nine ranges lie wholly below zero, so those six did worse than always betting no.

The tilt was already there in the older questions. On the 3,213 fitting questions at 7 days, always betting no gained 0.0319 per question.

### The planned repeats

**Questions created before 1 January 2024.** The rules stay as fitted, and the held-out set shrinks to 3,654 questions at 7 days.

| Way of betting | Mean payoff per question | Minus always betting no |
|---|---|---|
| Calibration | +0.0343 (+0.0227 to +0.0459) | -0.0219 (-0.0310 to -0.0132) |
| Long-shot | +0.0054 (+0.0010 to +0.0099) | -0.0507 (-0.0653 to -0.0365) |
| Recalibration | +0.0539 (+0.0403 to +0.0678) | -0.0023 (-0.0055 to +0.0008) |
| Always betting no | +0.0562 (+0.0426 to +0.0699) | |

**Close dates ignored.** The markets file keeps only the last close date a creator set. It cannot show a question that was closed at its decision time and reopened later. So we ran the 7-day look again with no close date at all, on 5,755 held-out questions. The three rules gained 0.0304 (0.0203 to 0.0404), 0.0059 (0.0024 to 0.0092) and 0.0456 (0.0339 to 0.0575), in the order above. The reading stays the same.

## 6. What changed after the download

The design did not change. We changed how the script reads the files, from field names, times and record counts alone. We had seen no outcome or score at that point (commit a4be871).

1. **Older markets.** Until March 2022 Manifold used another kind of market, which did not sell shares at the crowd's price. The design left it out. The file labels 1,680 of these markets with the kind they were converted to later. We chose to treat each one as the older kind until its conversion. All of them were created by March 2022, so this affects the fitting set alone.
2. **Money added to a market.** The file flags 791 records in which someone adds money to a market without betting. They do not count as bets.
3. **Impossible prices.** Two records give a price outside 0 to 1. They carry no forecast.

The reading does not depend on the first choice. The table shows the mean payoff per question at 7 days both ways.

| Rule | Converted markets left out (our choice) | Converted markets kept |
|---|---|---|
| Calibration | +0.0278 (+0.0180 to +0.0376) | +0.0356 (+0.0244 to +0.0469) |
| Long-shot | +0.0058 (+0.0022 to +0.0091) | +0.0058 (+0.0022 to +0.0091) |
| Recalibration | +0.0466 (+0.0346 to +0.0588) | +0.0440 (+0.0319 to +0.0563) |

Two payoffs shift, and all three ranges stay above zero. The reading is "room found" either way, and always betting no still gains more, at 0.0478.

## 7. Limits

1. **Unresolved questions.** They are the largest limit, and the section near the top covers them.
2. **Play money and ideal prices.** The payoffs ignore fees. They also ignore the way a bet moves the price, which matters in a small market. A real bettor would gain less.
3. **One crowd, in one period.** The bets run from December 2021 to July 2024. The held-out questions were created from June 2023 to June 2024. Today's crowd may price YES differently.
4. **Three chances to pass.** Any one of three rules could produce the reading "room found". All three did at 7 days.
5. **Simple rules only.** They cannot show what a trained model would do with a question's text.
6. **What the files cannot show.** A question that was resolved, reopened and resolved again carries only its last date. Also, 223,719 bet records belong to markets that are missing from the markets file, and we do not know why.

## 8. Checks

- **A recount.** Separate code, not kept in this repository, repeated the work at all three decision times, starting from the saved questions file. It covered the counts of questions that entered, were fitted and were held out. It also covered the fitted curve, each rule's margin or limit, the Brier scores, and each rule's bets and mean payoffs. The figures we added after seeing the results were repeated too. All agree.
- **The outcomes.** The outcomes of all 5,598 held-out questions match the markets file, read again by separate code.
- **The rebuilt prices.** The next bet record states the price it starts from, which should equal our rebuilt price. In the held-out set at 7 days, all 5,410 questions with a later bet agree within 0.001. In the fitting set, 3,114 of 3,116 do.

## 9. Files and how to rebuild

The results file beside this report ends in `_results.json`. It holds every figure above, or the figures we worked it out from. The figures we added after seeing the results sit under `after_the_results`. The file names no question, creator or bettor.

The two input files are Manifold's own free files, from <https://docs.manifold.markets/data>. They are for personal and non-commercial use only, so they stay out of git. Manifold publishes no fingerprints, so these SHA-256 values describe the files as we received them.

| File | Bytes | SHA-256 |
|---|---|---|
| `manifold-contracts-20240706.json.zip` (markets) | 91,427,545 | 63671168210deda1d96ba6c9e3d7fd1bb1bcd2a5a564c561f56ea12f5bceb8b7 |
| `manifold-dump-bets-04072024.json.zip` (bets) | 1,014,074,842 | 521d8f4363edfd930bf9e47f66499e2731f51685555064835b204a25c0613da9 |
| `questions.jsonl`, one row per question (stays out of git) | 60,746,135 | 2b995f149065f27d64af031511baf96f7684972fc192c28499ece92922c93808 |

The script is `tools/crowd_forecast_check.py`. Its opening text holds the full design and every choice made before the download.

To rebuild the results, put the two zip files in one folder, called DATA below. Add a file named `MANIFEST.txt` with these two rows:

```
manifold-contracts-20240706.json.zip | 91427545 | 63671168210deda1d96ba6c9e3d7fd1bb1bcd2a5a564c561f56ea12f5bceb8b7
manifold-dump-bets-04072024.json.zip | 1014074842 | 521d8f4363edfd930bf9e47f66499e2731f51685555064835b204a25c0613da9
```

Then run three commands, where OUT is a results folder:

```
python3 -I tools/crowd_forecast_check.py list DATA
python3 -I tools/crowd_forecast_check.py extract DATA --out OUT
uvx --offline --with numpy --with matplotlib python -I tools/crowd_forecast_check.py analyse OUT
```

The last command writes `results.json` and `calibration.png` into OUT. The results file and the chart beside this report are copies of those two, renamed.
