# A harder testbed for the decision models: eight candidates compared

Claude wrote this on 13 December 2026 for Joseph Catanzarite (request 175). The facts and their sources are in `testbed_facts_12-13-2026-rev01.md`. Claude checked the facts that decide each score against their sources; the facts file lists the rest as UNCHECKED.

## Why we need a second testbed

On fourth downs, six heuristic rules distilled from nfl4th give up only 0.24 points per play on 2025's plays. A frontier language model costs money and does no better. The testbed causes this. nfl4th is a cheap program, so anyone can copy its answers. Four numbers settle most plays: yards to go, field position, score and time. A trained language model can at best tie the rules there. To show what a trained model adds, we need a decision where cheap rules fail.

## The seven needs

1. **Costly truth:** real outcomes, or an answer from expensive search or simulation, score the decision. No cheap formula supplies it.
2. **Rich information:** a few rules cannot capture what matters.
3. **Real uncertainty:** the best action depends on probabilities.
4. **Enough clean cases:** we can train on thousands of cases and hold out a test set the model never saw.
5. **A reason to run one's own model:** many decisions, private data or offline use make a sovereign model worth having.
6. **Text evidence:** the evidence arrives mostly as text.
7. **Complex payoffs:** no one-line formula decides. Weather's classic decision fails this need. Say protection costs 20 and an unprotected loss costs 100. Then a user protects whenever the event's chance exceeds 20 ÷ 100 = 0.2.

## The scores

Each mark is Claude's judgment from the facts file: ✓ meets the need, ~ partly meets it, ✗ fails it. The total counts ✓ as 2 points and ~ as 1, out of 14.

| Candidate | 1 Truth | 2 Info | 3 Uncertain | 4 Cases | 5 Own model | 6 Text | 7 Payoffs | Total |
|---|---|---|---|---|---|---|---|---|
| Stock prices | ✓ | ✓ | ✓ | ~ | ✓ | ✓ | ~ | 12 |
| Poker, scored against a solver | ✓ | ✓ | ✓ | ✓ | ✗ | ~ | ✓ | 11 |
| Weather | ✓ | ✓ | ✓ | ✓ | ~ | ~ | ✗ | 10 |
| Supply chains | ~ | ~ | ✓ | ✓ | ✓ | ✗ | ✓ | 10 |
| Resolved forecasting questions | ✓ | ✓ | ✓ | ~ | ~ | ✓ | ✗ | 10 |
| THEA oil-well decisions | ~ | ✓ | ✓ | ✗ | ✓ | ~ | ✓ | 10 |
| Transiting exoplanets | ~ | ✓ | ~ | ✓ | ~ | ✗ | ✗ | 7 |
| Exomoons | ✗ | ~ | ✓ | ✗ | ✗ | ✗ | ✗ | 3 |

No candidate meets all seven needs. The totals hide the one fact that decides each candidate, so the notes below give it.

## The deciding fact for each candidate

1. **Stock prices:** the clean test set is too small.
   - A language model has read the news and the prices up to its training cutoff. A 2025 paper by Gao, Jiang and Yan measures this look-ahead bias. It is "materially positive" before the cutoff and falls to about zero after it.
   - So only months after the base model's cutoff give a clean test.
   - The signal is also tiny. The best published model explains about 0.4% of the month-to-month variation in single-stock returns (UNCHECKED at the source). A few clean months cannot tell a good model from a lucky one.
2. **Poker:** a ready dataset comes with published scores.
   - PokerBench (AAAI 2025, Apache 2.0 licence) holds 560,000 training decisions and 11,000 test decisions. Poker solvers labelled them. A solver searches for minutes per hand, so its truth is costly.
   - GPT-4 matched the solver's action 53.55% of the time. A fine-tuned Llama-3 with 8 billion weights matched it 78.26% of the time. That result is the project's claim in miniature: a small trained model beats a frontier model.
   - Before the flop, a lookup chart plays well. So the test should use the 10,000 decisions after the flop.
   - Two needs fail. The dataset writes the game state as text, but it holds no real text evidence. No organization needs a sovereign poker model.
3. **Weather:** the usual payoff is a one-line rule.
   - Truth and cases are plentiful. Iowa State University archives the National Weather Service forecasters' written discussions. Its terms say "educational purposes only".
   - Claude retrieved the Des Moines office's discussions for June 2010 and June 2020. The archive held none for June 2001.
   - The usual weather decision is the cost-loss rule above, and physics and machine-learning forecasters already supply its probability.
4. **Supply chains:** no public decisions come with text evidence.
   - Two public sources exist. One is Walmart's sales data from the M5 forecasting competition, with 30,490 product-by-store series. The other is OR-Gym, a simulator of operations research problems; its last commit was in February 2023.
   - The helper found no public supply-chain decision dataset whose evidence is text.
5. **Resolved forecasting questions:** a forecast is not a decision.
   - The truth is what happened, and the evidence is news.
   - On 914 questions, Halawi and colleagues' news-reading system scored 0.179 and the human crowd scored 0.149. The score is the Brier score, so lower is better.
   - The output is a probability, though, with no payoff attached.
6. **THEA oil-well decisions:** the data block them.
   - Ian's export comes from Enverus, a commercial oil and gas data service. It lacks month-by-month production and workover history, and its licence terms are not public.
   - Texas publishes free monthly production from 1993. It reports oil by lease, a group of wells, not by single well.
   - The decision itself scores best on needs 5 and 7.
7. **Transiting exoplanets:** the labels come from another rules program.
   - The Robovetter, an automatic set of vetting tests, sorted Kepler's final catalogue of 4,034 planet candidates. Training on it repeats the nfl4th problem.
   - The Transiting Exoplanet Survey Satellite (TESS) list holds 8,183 objects. Follow-up observations settled 2,851 of them: 822 confirmed planets, 609 known planets, 1,322 false positives and 98 false alarms. Those settled cases are real truth.
   - The evidence is light curves, not text. The ExoMiner network already finds 93.6% of test planets at 99% precision.
8. **Exomoons:** no real positive case exists.
   - No one had confirmed an exomoon by December 2026. Critics challenged the two Kepler candidates in December 2023, and their discoverers defended them in January 2024.
   - All truth would come from simulated moons that we choose.

## Recommendation

Use PokerBench's 10,000 decisions after the flop as the second testbed. It is the only candidate ready now with costly truth, rich information, complex payoffs and a published score to beat. It costs no data work. The stage 3 machinery runs on it unchanged: one pass, a probability per action, scored against the solver.

PokerBench does not meet needs 5 and 6. A decision with text evidence and a sovereignty reason would be a third testbed, after a design study. The two candidates for that study are stock decisions on news after the base model's cutoff, and oil-well decisions with licensed data.
