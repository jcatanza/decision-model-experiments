# A third testbed for the decision models: 23 candidates compared

Claude wrote this on 14 December 2026 for Joseph Catanzarite (request 201).

The facts and their sources are in `testbed_facts_12-14-2026-rev02.md`, which marks each fact CHECKED or UNCHECKED.

## The answer

Use SPROUT as the third testbed. SPROUT is a public set of 44,241 text queries, each answered by 13 language models with every answer scored. The decision is triage: which model should handle each query, from a 1-billion-weight model up to GPT-4o. It is the only candidate that meets both new needs: every option's outcome is recorded, and the decision routes a case or hands it on.

Its risk is the nfl4th problem again. Two published studies find that simple routers match trained ones on similar data. One cheap check on SPROUT's stored scores settles this before any model runs; the last section describes it.

## Why we need a third testbed

On fourth-down decisions, six heuristic rules distilled from nfl4th, a cheap program, do almost as well as trained language models. Our trained models with 4 billion weights give up about 0.18 to 0.20 win-probability points per play. The rules give up 0.29. A gap of about 0.10 points per play cannot show what a trained model adds. PokerBench, the second testbed, has costly truth but no text evidence and no triage. A third testbed should use text, record every option's outcome, and resist simple rules.

## The nine needs

Needs 1 to 7 come from the 13 December comparison; need 4 is restated. Needs 8 and 9 are Joseph's of 14 December.

1. **Costly truth:** real outcomes, or an answer from expensive search or simulation, score the decision. No cheap formula supplies it.
2. **Rich information:** a few rules cannot capture what matters.
3. **Real uncertainty:** the best action depends on probabilities.
4. **Enough free cases:** 3,000 to 10,000 or more free cases, with a held-out test set.
5. **A reason to run one's own model:** many decisions, private data or offline use make a sovereign model worth having.
6. **Text evidence:** the evidence arrives mostly as text.
7. **Complex payoffs:** no one-line formula decides. Weather's classic decision fails this need. Say protection costs 20 and an unprotected loss costs 100. Then a user protects whenever the event's chance exceeds 20 ÷ 100 = 0.2.
8. **Counterfactual outcomes:** the outcome of every option is known for each case, not only the option taken. Randomized logs earn a partial mark. They show one option per case, but they still give an unbiased average for any policy.
9. **Triage shape:** the decision routes a case among ways of handling it, including handing it on.

## The scores

Each mark is Claude's judgment from the facts file: ✓ meets the need, ~ partly meets it, ✗ fails it. The total counts ✓ as 2 points and ~ as 1, out of 18. Rows from the 13 December comparison keep their marks on needs 1 to 7.

| Candidate | 1 Truth | 2 Info | 3 Uncertain | 4 Cases | 5 Own model | 6 Text | 7 Payoffs | 8 Every outcome | 9 Triage | Total |
|---|---|---|---|---|---|---|---|---|---|---|
| SPROUT model routing | ✓ | ✓ | ✓ | ~ | ✓ | ✓ | ~ | ✓ | ✓ | 16 |
| RouterBench model routing | ✓ | ✓ | ✓ | ~ | ✓ | ✓ | ~ | ~ | ✓ | 15 |
| RouteLLM strong-or-weak routing | ✓ | ✓ | ✓ | ~ | ✓ | ✓ | ~ | ~ | ✓ | 15 |
| Stock prices | ✓ | ✓ | ✓ | ~ | ✓ | ✓ | ~ | ✓ | ✗ | 14 |
| Emergency triage (MIMIC-IV-ED) | ✓ | ✓ | ✓ | ~ | ✓ | ~ | ✓ | ✗ | ✓ | 14 |
| RouterEval model choice | ✓ | ✓ | ✓ | ~ | ✓ | ✓ | ✗ | ✓ | ~ | 14 |
| Poker (PokerBench) | ✓ | ✓ | ✓ | ✓ | ✗ | ~ | ✓ | ~ | ✗ | 12 |
| Weather | ✓ | ✓ | ✓ | ✓ | ~ | ~ | ✗ | ✓ | ✗ | 12 |
| Resolved forecasting questions | ✓ | ✓ | ✓ | ~ | ~ | ✓ | ✗ | ✓ | ✗ | 12 |
| Method choice on MATH problems | ~ | ✓ | ✓ | ✓ | ~ | ✓ | ✗ | ✗ | ✓ | 12 |
| Transient follow-up (ZTF BTS) | ✓ | ~ | ✓ | ✓ | ~ | ✗ | ~ | ~ | ✓ | 12 |
| Telescope proposals (HST, JWST) | ~ | ✓ | ✓ | ~ | ~ | ✓ | ✓ | ✗ | ~ | 12 |
| Algorithm selection (ASlib) | ✓ | ~ | ✓ | ~ | ~ | ✗ | ~ | ✓ | ✓ | 12 |
| Supply chains | ~ | ~ | ✓ | ✓ | ✓ | ✗ | ✓ | ~ | ✗ | 11 |
| THEA oil-well decisions | ~ | ✓ | ✓ | ✗ | ✓ | ~ | ✓ | ✗ | ~ | 11 |
| Antidepressant choice (STAR*D, CO-MED) | ✓ | ~ | ✓ | ~ | ✓ | ✗ | ~ | ~ | ~ | 11 |
| Transiting exoplanets and TOI follow-up | ~ | ✓ | ~ | ✓ | ~ | ✗ | ✗ | ~ | ✓ | 10 |
| Psychotherapy choice | ✓ | ~ | ✓ | ✗ | ✓ | ✗ | ~ | ~ | ~ | 10 |
| Training decisions (NAS-Bench, DataDecide) | ✓ | ✗ | ~ | ✓ | ~ | ✗ | ~ | ✓ | ~ | 10 |
| Semi-synthetic causal benchmarks | ✗ | ~ | ✓ | ~ | ✗ | ~ | ✗ | ✓ | ~ | 8 |
| Bridge with a double-dummy solver | ~ | ~ | ✓ | ~ | ✗ | ✗ | ~ | ✓ | ✗ | 8 |
| Open Bandit Dataset | ✓ | ✗ | ✓ | ~ | ✗ | ✗ | ✗ | ~ | ✗ | 6 |
| Exomoons | ✗ | ~ | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ~ | 4 |

## The deciding fact and the rule risk for each candidate

Each entry gives the one fact that decides the score. "Rule risk" is the chance that simple rules or tree models would do about as well as a trained language model.

### Model routing (Joseph's fields d and f)

1. **SPROUT:** every query has all 13 models' answers, scores and token counts.
   - It splits 44,241 queries into 30,968 for training, 6,636 for validation and 6,637 for testing. Its 20 sources include MATH, so it also covers method choice on mathematics.
   - Token counts times public prices give each option's cost. The payoff is then quality minus a price times cost, so need 7 earns only ~.
   - Need 4 earns ~ because the page states no licence.
   - Rule risk: high. Li (2025) finds a k-nearest-neighbours router "not only matches but often outperforms" learned routers. Such a router copies the best model on the most similar past queries.
2. **RouterBench:** "none of the routing algorithms significantly outperform the baseline Zero router."
   - It holds over 405,000 scored answers from 11 models on over 30,000 prompts, with cost per answer.
   - Whether all 11 models answered every prompt is UNCHECKED, so need 8 earns ~.
   - Rule risk: high, by the authors' own result.
3. **RouteLLM:** it routes between two models only, a strong one and a weak one.
   - Its training data are human votes between two answers, so each case shows two options, not all.
   - With two options the decision reduces to one threshold on one predicted probability.
   - Rule risk: high.
4. **RouterEval:** it holds over 200 million records from over 8,500 models on 12 benchmarks.
   - Choosing among thousands of models is selection rather than triage, and no cost record was confirmed.
   - Rule risk: medium; its authors say most routers "still have significant room for improvement".

### Rows carried from 13 December

5. **Stock prices:** the clean test set is too small. Look-ahead bias falls to about zero only after the base model's training cutoff. Every trade's outcome is known from the price path, but a trade does not route a case. Rule risk: low for rules, but the signal is tiny.
6. **Poker (PokerBench):** a ready dataset of 560,000 solver-labelled decisions with published scores. The data store the best action; whether they store each action's value is UNCHECKED. A bet is not triage. Rule risk: low after the flop.
7. **Weather:** the usual payoff is the one-line cost-loss rule above. Rule risk: high once a forecast probability exists.
8. **Resolved forecasting questions:** a forecast is not a decision. Rule risk: medium; humans still beat the best system (Brier score 0.149 against 0.179).
9. **Supply chains:** no public decisions come with text evidence. Rule risk: high; base-stock rules are standard.
10. **THEA oil-well decisions:** the data block them. Texas reports oil by lease, not by well, and Enverus's research terms are not public. Rule risk: unknown.
11. **Exomoons:** no real positive case exists. Rule risk: not testable.

### Astronomy (Joseph's field e)

12. **Transient follow-up (ZTF Bright Transient Survey):** the survey takes a spectrum of nearly every bright transient. So the follow-up outcome is known for almost every candidate.
    - It has classified 11,911 transients brighter than magnitude 19. It is 93% complete brighter than magnitude 18.5.
    - The evidence is images and light curves, not text.
    - Rule risk: high. BTSbot, a neural network on images and 25 numbers, already requests follow-up on its own and found every bright transient in its test split.
13. **Transiting exoplanets and TOI follow-up:** only 2,851 of 8,183 TESS candidates are settled.
    - The other 5,332 never received a verdict, so outcomes exist mostly where follow-up happened.
    - The archive's TOI table holds no free-text column.
    - Rule risk: high; ExoMiner finds 93.6% of test planets at 99% precision.
14. **Telescope proposals (HST, JWST):** the public abstracts cover accepted proposals only.
    - No public dataset links a science question to the facility chosen and to the result.
    - No case shows what another telescope would have produced.
    - Rule risk: unknown, but need 8 fails outright.

### Medicine and psychiatry (Joseph's fields a, b and c)

15. **Emergency triage (MIMIC-IV-ED):** each stay records only the disposition taken.
    - It holds about 425,000 stays with a free-text chief complaint, an acuity score from 1 to 5 and eight dispositions.
    - PhysioNet forbids sending the data to online model services without proof of zero retention, and it "strongly recommends" local models. That is a strong reason for a sovereign model.
    - Access needs credentials for each user.
    - Rule risk: probably high, because a five-level acuity rule already exists. A study comparing it with text models: [CITATION NEEDED].
16. **Antidepressant choice (STAR*D, CO-MED):** each patient took one randomized treatment per level.
    - STAR*D enrolled 4,041 patients. Randomization at levels 2 to 4 chose only among options each patient accepted.
    - Access is controlled through the NIMH Data Archive (UNCHECKED).
    - Rule risk: medium. Chekroud's model on 25 questionnaire items reached 64.6% accuracy in STAR*D but 51.4% in one CO-MED arm, no better than chance.
17. **Psychotherapy choice:** the only open dataset found holds 134 patients in one trial of two therapies (UNCHECKED). Rule risk: not testable at that size.

### Mathematics, algorithms, training and other benchmarks (Joseph's fields d and f)

18. **Algorithm selection (ASlib):** every solver's result is stored for every instance (UNCHECKED), but the inputs are numbers. Rule risk: high; tree models are the usual selectors (UNCHECKED).
19. **Training decisions (NAS-Bench-201, DataDecide):** every option was trained, but the inputs are design codes, not text. Rule risk: high. DataDecide finds that ranking data mixtures at 150 million weights picks the better mixture in about 80% of pairs. None of 8 scaling-law methods beats that ranking.
20. **Semi-synthetic causal benchmarks:** a formula we could read simulates the outcomes, so the truth is cheap. Rule risk: high; flexible tree methods do well in the 2016 challenge (method rank UNCHECKED).
21. **Bridge with a double-dummy solver:** the solver gives every option's outcome, but it sees all four hands and runs in a fraction of a second. Rule risk: medium.
22. **Open Bandit Dataset:** about 26 million randomized logs of clicks on 3 screen positions. The features are hashed, so the inputs carry no text. Rule risk: high.
23. **Method choice on MATH problems:** MATH supplies 12,500 problems with answers, but no record of how each method fares. Someone must run every method on every problem first, so need 8 fails. SPROUT already holds 13 models' scored answers on MATH problems. Rule risk: medium; topic and difficulty labels may predict the best method.

## Recommendation

The ranking for the third testbed:

1. **SPROUT model routing.** It meets needs 6, 8 and 9 together, which no other candidate does. It needs no data work beyond one download.
2. **RouterBench**, as the second choice if SPROUT's licence fails.
3. **Emergency triage from MIMIC-IV-ED**, if routing fails the rule check below. It has the strongest sovereignty reason but no counterfactual outcomes, and it needs credentials.

Use SPROUT. The first cheap check needs Joseph's approval to download the data, but it needs no model runs. It uses only SPROUT's stored scores.

1. Fix one price per token for each of the 13 models from public price lists.
2. On the training split, find each of the 20 source datasets' best model at that price. This per-source choice is the simple rule.
3. On the test split, compute three averages of quality minus price times cost:
   - the best single model, used for every query;
   - the oracle, which picks the best model for each query after seeing all 13 outcomes;
   - the simple rule from step 2.
4. Compute the share of the oracle's gain that the rule recovers.

A made-up example shows the arithmetic. Say the best single model averages 0.70 and the oracle 0.90. A rule that averages 0.86 recovers (0.86 − 0.70) ÷ (0.90 − 0.70) = 80% of the gain.

Reject SPROUT if the simple rule recovers 80% or more of the oracle's gain; the threshold is Claude's proposal. Then little room remains for a trained model, as on fourth downs. Keep SPROUT if the rule recovers much less. Run the k-nearest-neighbours router next, as the stronger simple baseline that Li (2025) recommends.
