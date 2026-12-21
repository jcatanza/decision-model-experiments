# Can a small trained model bet better than simple rules on real events?

Joseph Catanzarite, with Claude as research partner. Draft of 21 December 2026 (UTC), for Joseph's approval. Nobody has compared any crowd price with an answer in this data, and nobody will before the design is approved.

## The design in brief

1. **The question:** can Qwen3.5-4B, a language model with 4 billion weights, learn to bet better than simple rules on prediction-market questions?
2. **The data:** ForecastBench, a public contest that tests language models on forecasting. It collects questions from sites such as Polymarket, Kalshi and Manifold.
3. **The test:** about 2,000 questions, first priced after 1 March 2026 and due to close by 31 January 2027. Qwen3.5-4B came out on 27 February 2026, so it cannot have read their answers.
4. **The timing:** practice can start now. The test is read once, after 31 January 2027.
5. **The first step** uses the laptop and older questions only. It costs nothing, and it tells us whether paid training is worth trying.

## One decision, worked through

This example is made up. A question asks whether a bill will pass by June, and the crowd's price is 0.40. That price is the crowd's forecast: a 40% chance of yes.

| Choice | If the answer is yes | If the answer is no |
|---|---|---|
| Bet yes | gains 0.60 | loses 0.40 |
| Bet no | loses 0.60 | gains 0.40 |
| Do not bet | 0 | 0 |

A model that gives yes a 25% chance would bet no. If it is right about the 25%, it gains 0.75 × 0.40 - 0.25 × 0.60 = 0.15 per question on average. If the crowd is right, it gains nothing on average.

## The questions

A question enters through facts known on the day of the decision, and never because it already has an answer. Some questions end early only when the event happens. Choosing questions by their known answers would therefore tilt the test towards yes.

| Set | Rule | Entered so far | Usable so far |
|---|---|---|---|
| **Practice** | priced, due to close and answered by 28 February 2026 | 1,013 | 917 |
| **Test** | first priced after 1 March 2026, due to close by 31 January 2027 | 2,266 | 1,496 |

"Usable" means that the files give a clear yes or no. By 19 December 2026, 1,485 test questions had passed their closing date, and 1,317 of them (88.7%) were usable. At that rate, the 2,266 would give about 2,010.

Each question counts once, at its first price inside the set's dates. We keep practice and test apart. No rule, setting or model is chosen on the test questions.

## Who bets

Every bettor sees the crowd's price and decides once per question.

1. **Never betting** always scores 0.
2. **Always betting no** beat every rule we fitted, or matched it, on Manifold's older questions.
3. **The price rule** corrects the crowd's price with a curve fitted on the practice questions. It bets when the corrected forecast is far enough from the price.
4. **The text rule** does the same, but its forecast also uses numbers that summarize the question's text. A small text model already on the laptop supplies those numbers.
5. **The untrained Qwen3.5-4B** forecasts as downloaded.
6. **The trained Qwen3.5-4B** learns from the practice questions with 4-bit LoRA. LoRA trains a small set of added weights and leaves the rest unchanged. We train three versions, with seeds 3407 to 3409.

The two rules and the model each turn a forecast into a bet in the same way. They bet only when the forecast differs from the price by more than a set margin. A 5-fold cross-check on the practice questions chooses the margin. It splits the questions into five parts and scores each part with a rule fitted on the other four.

The model reads the question, its background, its rules for settling, the dates and the crowd's price. It gets no news.

## The score

1. **Main score:** the mean gain per question, in shares, where a winning share pays 1.
2. **Main comparison:** the trained model's mean over three seeds, minus the best simple rule. "Best" is decided on the practice questions, from bettors 1 to 4.
3. **The pass mark:** the trained model passes if the 95% range of that difference lies wholly above zero.
4. **The range:** it comes from 10,000 bootstrap samples. Each sample redraws whole events, because questions about one event tend to go the same way.
5. **Second score:** the Brier score, which is the mean squared gap between forecast and answer. It compares the model's forecasts with the crowd's prices.

**What the test can find:** with about 2,000 questions, it should detect a gain of about 0.029 per question. We scaled that from our Manifold check, which could detect 0.0171 with 5,598 questions. In that check, always betting no gained 0.0478.

We will repeat the main comparison twice: for each source site, and without questions whose answers may have been known before their recorded date.

## The steps, and when to stop

1. **Practice check, now, on the laptop.** Fit rules 3 and 4 on the 917 practice questions. If the text rule forecasts no better than the price rule in the cross-check, the text adds little beyond the price. Claude would then advise against paid training.
2. **Training on Colab.** This needs its own plan, cost cap and yes from Joseph. The 917 questions are few, against 5,440 decisions in the poker batch. Manifold's older free questions could add several thousand.
3. **Sealing the bets.** Every bettor's test bets are saved, and their fingerprints recorded, before anyone joins them to the answers.
4. **The one test, after 31 January 2027.** It needs a fresh download of ForecastBench's files, with Joseph's yes.

## Limits

1. **The model gets no news, and the crowd does.** To win, it would probably have to learn which kinds of question the crowd misprices. We should expect the crowd to be hard to beat.
2. **Qwen3.5 may remember some practice answers.** They were known before its release, so practice scores may overstate its skill. The test questions do not have this fault.
3. **Questions repeat events.** The test holds many questions about the November elections, so it carries less information than its count suggests.
4. **Some questions never get a usable answer.** We will report how many, by source, beside the result.
5. **The payoffs are ideal.** They ignore fees and the way a bet moves the price.
6. **Licence:** ForecastBench's files carry the CC BY-SA 4.0 licence. We have not checked each source site's own terms. The data stays out of git.

## Files

The data is ForecastBench's public file set at commit 60083a99, with each file's SHA-256 fingerprint recorded beside it. The script `count_options.py` gives every count above and prints no yes or no totals. When the design is approved, this page and the scripts go into the repository together.
