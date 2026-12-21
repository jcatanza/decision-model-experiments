# Does a question's text help a simple rule beat the crowd's price?

Joseph Catanzarite, with Claude as research partner. 21 December 2026 (UTC).

The text did not help on these questions. A rule that saw each question's text forecast no better than a rule that saw only the crowd's price. By the reading fixed in advance, "the text adds little beyond the price".

ForecastBench is a public contest that tests language models on forecasting. It collects yes-or-no questions from sites such as Polymarket and Manifold, with the crowd's price for each. A price of 0.40 is the crowd's forecast: a 40% chance of yes. We may train Qwen3.5-4B, a language model with 4 billion weights, to bet on such questions. Training costs money, so we first tried two free rules on 917 older questions.

## The answer

1. **The text did not help.** We score forecasts by the Brier score, the mean squared gap between forecast and answer, where lower is better. The text rule scored 0.0685 and the price rule 0.0683.
2. **Always betting no gained.** It made 0.0407 shares per question (95% range 0.0239 to 0.0576), where a winning share pays 1.
3. **Both rules did almost the same.** Each bet no on 916 of the 917 questions, and yes on one question priced at 0.99.
4. **The crowd priced yes too high.** The mean price was 0.189, and 136 of the 917 questions (0.148) were answered yes.

## What this means for paid training

**Claude advises against paid training for now.** The design fixed this advice before the results, for a text rule that forecasts no better than the price rule. The decision is Joseph's.

A trained model would have to beat always betting no, and that gain needs no reading. We found no clear sign that a question's text shows where the crowd is wrong.

This does not prove that a larger model would fail. The text rule used one small text model, and Qwen3.5-4B has more than 170 times as many weights.

## One question, worked through

This example is made up. The crowd's price is 0.40, and a rule forecasts 0.30.

- The rule bets no, because its forecast is below the price.
- If the answer is no, the bet gains 0.40. If the answer is yes, it loses 0.60.
- If the answer is no, the crowd's squared gap is 0.40 × 0.40 = 0.16. The rule's is 0.30 × 0.30 = 0.09, which is better.

Suppose 100 such questions come up, and 30 are answered yes. Betting no gains 70 × 0.40 - 30 × 0.60 = 10 shares, or 0.10 per question.

## How the check worked

1. **Questions.** Each was first priced, was due to close and was answered by 28 February 2026. Of 1,013 that entered by those dates, 917 have a clear yes or no.
2. **Price rule.** It corrects the price with a smooth curve fitted on other questions.
3. **Text rule.** It uses the same curve and 384 numbers that sum up the question and its background. The small text model all-MiniLM-L6-v2 makes those numbers.
4. **Penalty.** Each of the 384 numbers has a weight, and a penalty pulls the weights towards zero. The fitting data chose among 14 strengths. The strongest makes every text weight exactly zero, which gives back the price rule.
5. **Bets.** A rule bets when its forecast differs from the price by more than a margin. The fitting data chose the margin too.
6. **Scoring.** We split the questions into five parts and scored each part with rules fitted on the other four. No question helped to choose the rule that scored it. This is a cross-check.
7. **Events.** Questions about one event stayed in one part. The 917 questions form 682 events.

Every 95% range comes from 10,000 bootstrap samples, which redraw whole events at random.

We committed these choices (efd8b33) before we compared any price with an answer. The later test questions' answers stay unread until February 2027, and the code raises an error when asked for one.

## Forecasts

| Brier score on 917 questions | Mean | 95% range |
|---|---|---|
| Crowd's price | 0.0707 | 0.0597 to 0.0823 |
| Price rule | 0.0683 | 0.0569 to 0.0805 |
| Text rule | 0.0685 | 0.0571 to 0.0808 |
| Price rule minus crowd's price | -0.0024 | -0.0056 to +0.0008 |
| **Text rule minus price rule** | **+0.0002** | **-0.0001 to +0.0005** |

The bold row decides the reading. Its value is above zero, so the text rule did slightly worse.

For four of the five parts, the fitting data set the text weights to exactly zero. The two rules therefore differ on only 183 questions, so the range is narrow. The check would find a true difference of 0.0005 about four times in five.

After the results, we scored every penalty in one cross-check. The weaker the penalty, the worse the forecasts were. The Brier score was 0.0683 with no text, 0.0692 with a penalty of 1,000 and 0.1229 with a penalty of 1.

We also split the questions into five parts in 20 other ways. The text rule's score minus the price rule's ran from -0.00002 to +0.00171, with a median of +0.00023. It fell below zero in 2 of the 20.

## Bets

| Way of betting | Yes bets | No bets | Mean gain per question | 95% range | Minus always betting no |
|---|---|---|---|---|---|
| Never betting | 0 | 0 | 0 | none | -0.0407 (-0.0576 to -0.0239) |
| Always betting no | 0 | 917 | +0.0407 | +0.0239 to +0.0576 | 0 |
| Price rule | 1 | 916 | +0.0408 | +0.0239 to +0.0576 | +0.00002 (0 to +0.00007) |
| Text rule | 1 | 916 | +0.0408 | +0.0239 to +0.0576 | +0.00002 (0 to +0.00007) |

![Brier scores against the crowd's, and mean gains per question](forecastbench_practice_check_decision_models_12-21-2026-rev01_scores.png)

The price rule has the highest mean gain, by 0.02 shares on one question. It is therefore the "best simple rule" that a trained model must beat in the later test.

We fitted both rules once more on all 917 questions and saved them for that test. The text weights came out as exactly zero, so the saved text rule is the price rule. It bets no at every price up to 0.99.

## The crowd's price against the answers

| Price | Questions | Mean price | Share answered yes | Share minus price (95% range) |
|---|---|---|---|---|
| 0.0 to 0.1 | 545 | 0.026 | 0.013 | -0.014 (-0.022 to -0.004) |
| 0.1 to 0.2 | 112 | 0.143 | 0.080 | -0.062 (-0.107 to -0.010) |
| 0.2 to 0.3 | 58 | 0.242 | 0.155 | -0.087 (-0.175 to +0.013) |
| 0.3 to 0.4 | 27 | 0.340 | 0.296 | -0.044 (-0.210 to +0.145) |
| 0.4 to 0.5 | 38 | 0.449 | 0.316 | -0.133 (-0.276 to +0.020) |
| 0.5 to 0.6 | 31 | 0.542 | 0.419 | -0.122 (-0.297 to +0.060) |
| 0.6 to 0.7 | 19 | 0.643 | 0.526 | -0.117 (-0.354 to +0.119) |
| 0.7 to 0.8 | 31 | 0.753 | 0.645 | -0.108 (-0.282 to +0.053) |
| 0.8 to 0.9 | 25 | 0.840 | 0.720 | -0.120 (-0.316 to +0.051) |
| 0.9 to 1.0 | 31 | 0.945 | 0.968 | +0.023 (-0.053 to +0.063) |

![Share answered yes against the crowd's price](forecastbench_practice_check_decision_models_12-21-2026-rev01_calibration.png)

Yes came up less often than the price said in nine of the ten rows. Only the first two rows have a range wholly below zero.

## The planned repeats

| Questions | Count | Text rule minus price rule, Brier score | Always betting no, gain per question |
|---|---|---|---|
| Polymarket | 647 | +0.0004 (+0.0001 to +0.0009) | +0.0235 (+0.0075 to +0.0389) |
| Manifold | 131 | -0.0005 (-0.0011 to +0.00003) | +0.0956 (+0.0392 to +0.1499) |
| Metaculus | 109 | -0.0001 (-0.0010 to +0.0009) | +0.0512 (-0.0168 to +0.1177) |
| INFER | 30 | -0.0010 (-0.0036 to +0.0012) | +0.1361 (+0.0184 to +0.2532) |
| Answer possibly known early, narrow sign: left out | 916 | +0.0002 (-0.0001 to +0.0005) | +0.0408 (+0.0243 to +0.0578) |
| Answer possibly known early, wide sign: left out | 823 | +0.0002 (-0.000003 to +0.0005) | +0.0268 (+0.0105 to +0.0434) |
| Wider events | 917 | +0.0008 (+0.00003 to +0.0016) | +0.0407 (+0.0229 to +0.0603) |

- **Narrow sign:** the deadline in the question's wording had come by the day of its price.
- **Wide sign:** the narrow sign, or an answer recorded after that deadline or after the listed close.
- **Wider events:** questions with very similar texts also count as one event, which gives 488 events.

No repeat shows a clear gain from the text. On Polymarket, and with wider events, the text rule did worse.

## Limits

1. **Few questions.** Each fit had about 733 questions, so a weak signal in the text could stay hidden.
2. **One small text model.** It reads only the first 256 word pieces, which are words or parts of words. For 227 of the 917 questions, the text is longer.
3. **Old answers.** All but 9 of the 917 answers came before Qwen3.5's release on 27 February 2026. These rules cannot remember them, but a language model might.
4. **Questions that settled on time.** Of the 1,013 that entered, 96 have no usable answer. Always betting no would gain nothing overall if it lost 0.39 per question on those 96.
5. **Ideal payoffs.** They ignore fees and the way a bet moves the price.

## Checks

- **A recount.** Separate code, not kept here, repeated the main figures with another fitting method. The scores and gains agree to six decimals, the bets and settings exactly, and the ranges within 0.001.
- **The counts.** The 1,013 and 917 match an earlier count by separate code.
- **The data.** All 91 files match their recorded SHA-256 fingerprints.
- **After the results.** We added the scores at every penalty and the figure of 0.39 in the limits, and moved some chart labels. No other figure changed in a second run.

## Files and how to rebuild

The data is ForecastBench, by the Forecasting Research Institute, under the CC BY-SA 4.0 licence. We used commit 60083a99, and the data stays out of git. The opening text of `tools/forecastbench_practice_check.py` holds every choice and both commands. `tools/forecastbench_count.py` gives the counts and guards the answers.

Beside this report, `_results.json` holds every figure. `_fitted_rules.json` holds the rules for the later test. Its SHA-256 is 9effe84602fba1884ec74c56e29790bca8b780b82e3c90e2498f6b244711301e. No committed file names a question, its writer or a bettor.
