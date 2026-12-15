# SPROUT check: how much of the gap does a simple rule close?

Claude wrote this on 14 December 2026 for Joseph Catanzarite (request 211). SPROUT is a public set of 44,241 text questions, each answered by 13 language models. Every answer carries a score and two token counts. A router is a program that picks which model answers each question. We are weighing SPROUT as the third testbed for our decision models. The risk is the one we met on fourth downs: a simple rule may do nearly as well as any trained router.

This check runs no model and uses only SPROUT's stored scores. It compares four choosers, that is, four ways to pick a model for each question:

1. **Best possible** picks, for each question, the model with the top score. Among models tied at the top, it picks the one with the fewest tokens. No real router can do this, because it needs the scores before it chooses.
2. **Best single model** uses one model for every question: the one with the highest mean training score. That model is GPT-4o.
3. **The rule** picks, for each source dataset, the model with the highest mean training score on that source.
4. **Random model** is the average over the 13 models.

A score is a number from 0 to 1 that a judge model gave an answer. A judge model is a language model that grades another model's answer against a reference answer. A token is a word or a piece of a word; models read and write text in tokens. A source dataset is the public collection a question came from, such as MATH, a set of competition mathematics problems. SPROUT's authors split the questions into three fixed parts: training, validation and test.

## Findings

1. **The rule closes about a sixth of the gap, far below the line for rejecting SPROUT.** GPT-4o, used for every question, averages a score of 0.848 on the 6,637 test questions. The best possible choice averages 0.979, so the gap is 0.131. The rule averages 0.870, which is 0.022 above GPT-4o. From the unrounded scores, it closes 16.6% of the gap (0.02168 ÷ 0.13086; the rounded figures give 0.022 ÷ 0.131 = 16.8%), with a 95% range of 13.3% to 20.0%. Claude's testbed comparison of 14 December proposed rejecting SPROUT if the rule closed 80% or more. SPROUT passes that test.
2. **Both differences are larger than chance.** The rule beats GPT-4o by 0.022, with a 95% range of 0.017 to 0.027. The best possible beats the rule by 0.109, with a range of 0.102 to 0.116. Neither range reaches zero. Each range comes from 2,000 redraws of the test questions. A redraw picks 6,637 test questions at random, with repeats allowed, and computes the difference again. The 95% range holds the middle 1,900 of the 2,000 results.
3. **One source gives most of the rule's gain.** SPROUT stores the MATH questions under two labels, "MATH/all" and "MATH/all/test". On the 1,106 "MATH/all" test questions, the rule picks Llama 3.3 70B, a model with 70 billion weights. It scores 0.933 there, against 0.820 for GPT-4o. That one source gives 87% of the rule's gain over GPT-4o. On the two largest sources, the rule picks GPT-4o itself. These are OpenHermes, a set of general instructions, and MMLU-Pro, a set of multiple-choice exam questions.
4. **The rule changes the model for about a quarter of the questions.** It picks a model other than GPT-4o for 1,563 of the 6,637 test questions, or 23.5%. These questions come from 15 of the 20 sources, and 1,106 of them are the "MATH/all" questions.
5. **Part of the best possible score is luck, so a router can reach less than the full gap of 0.131.** On GPQA, a set of hard graduate-level science questions, the best possible averages 0.986. GPT-4o averages only 0.514 there, and the rule 0.578. With 13 tries per question, some model often answers right by chance. No router can know in advance which model that will be. So the rule closes more than 16.6% of the reachable gap, by an amount this check cannot measure.
6. **GPT-4o already earns the top score on 78.0% of the test questions.** The whole gap of 0.131 therefore sits on the other 22.0%. A router gains only if it finds those questions and a better model for each. Ties at the top are common: on average, 7.0 of the 13 models share a question's top score. Some model scores a full 1 on 92.7% of the test questions.
7. **The rule spends about as many tokens as GPT-4o.** Per test question, the rule uses 644 tokens and GPT-4o 642. The best possible uses 510, because among tied models it takes the one with the fewest tokens. The random model uses 777. The counts compare only roughly across models, because each model counts tokens its own way. The first "MATH/all" test question cost GPT-4o 41 input tokens and Llama 3.2 1B 75.
8. **A score is a grade, not a right-or-wrong mark.** The judge writes a "correctness score" from 0 to 1, in steps of 0.1 for nearly all answers. On all 86,281 test answers, the stored score equals the number in the judge's written reply. Half the test answers (43,636) score 1, and about a quarter (22,539) score 0. The files do not name the judge model.
9. **Each answer has two token counts and no price.** The input count covers the question as the model read it. The output count covers the answer the model wrote. This report adds the two together. The files hold no prices.
10. **The download matches the published counts.** The splits hold 30,968 training, 6,636 validation and 6,637 test questions. Each split holds all 13 models and 20 source labels. Every test label also appears in training. No score or token count is missing. No question appears in both training and test. The dataset card, the dataset's description page, states no licence.

## What these results do not show

1. **The check ignores prices.** The testbed comparison planned to weigh each score against its price. This check uses the score alone, because the files hold no prices. A priced version needs a price per token for each model from public price lists.
2. **The check tried only one rule.** SPROUT stores a difficulty level from 1 to 5 for every MATH question. A rule that uses both source and level might close more of the gap. This check did not test it.
3. **The check did not run the stronger simple router.** The testbed comparison names a k-nearest-neighbours router as the next baseline. For each new question, it picks the model that did best on the most similar training questions.
4. **The judge's errors stay inside the gap.** Any mistake the judge made counts as part of the gap. The files do not name the judge, so its accuracy is unknown.

## What each number counts

All numbers come from the 6,637 test questions. A "mean" is the average over those questions. "Tokens" means input plus output tokens of the model the chooser picked.

| Number | Value | What it counts |
|---|---|---|
| Best possible: mean score | 0.979 | For each question, the top score any of the 13 models earned |
| Best possible: mean tokens | 510 (292 output) | Tokens of the top-scoring model; among ties, the one with the fewest tokens |
| Best single model: mean score | 0.848 | GPT-4o's score, used for every question. GPT-4o had the highest mean training score, 0.846 |
| Best single model: mean tokens | 642 (452 output) | GPT-4o's tokens |
| The rule: mean score | 0.870 | The score of the model the rule assigns to the question's source |
| The rule: mean tokens | 644 (432 output) | That model's tokens |
| Random model: mean score | 0.701 | For each question, the average score over the 13 models |
| Random model: mean tokens | 777 (543 output) | For each question, the average tokens over the 13 models |
| The gap | 0.131 | Best possible minus best single model: 0.979 − 0.848 |
| Rule's gain | 0.022 (0.017 to 0.027) | The rule minus the best single model, with its 95% range |
| What the rule leaves | 0.109 (0.102 to 0.116) | Best possible minus the rule, with its 95% range |
| Share of the gap closed | 16.6% (13.3% to 20.0%) | The rule's gain divided by the gap, with its 95% range |
| GPT-4o already top | 78.0% | Share of questions where GPT-4o's score equals the top score |
| Models tied at the top | 7.0 | Number of the 13 models whose score equals the question's top score |

## Method

1. **Data:** The files came from https://huggingface.co/datasets/CARROT-LLM-Routing/SPROUT. A commit is the label Hugging Face gives one fixed version of the files. This check used commit d54e3cda2189ca1ed13a877a44ed34736c4b6920, dated 4 February 2025. The download ran at 21:53 UTC on 14 December 2026. It took five parquet files, a compact table format, and the dataset card. Together they hold 580,872,351 bytes.
2. **Fingerprints:** A SHA-256 is a fingerprint computed from a file's bytes. Each parquet file's SHA-256 matches the one Hugging Face stores. The files sit in `~/data/sprout/`, outside every repository. The file `MANIFEST.txt` there lists each file's size and SHA-256.
3. **Models:** The makers of four models keep the weights private: Claude 3.5 Sonnet, Titan Text Premier, GPT-4o and GPT-4o mini. Six are Llama models: 3.2 1B, 3.2 3B, 3.1 8B, 3.1 70B, 3.3 70B and 3 405B. The other three are Granite 3 2B, Granite 3 8B and Mixtral 8x7B.
4. **Choosing and testing:** The script chose the best single model and the rule on the 30,968 training questions only. It scored all four choosers on the 6,637 test questions only. It counted the validation split and used it for nothing else.
5. **Ties:** Among models tied at the top, the best possible takes the one with the fewest tokens. Any remaining tie goes to the first model in file order. The best single model and the rule break ties by fewest mean training tokens. Every test source label also appears in training, so the rule never needed a fallback.
6. **Sources:** The rule uses the source label as stored, so each of the 20 labels counts as its own source. MATH appears under two labels and MuSR under three.
7. **Ranges:** Each 95% range comes from 2,000 redraws of the test questions, with repeats allowed. The range holds the middle 1,900 of the 2,000 results. A random seed fixes the redraws, so a rerun gives the same ranges. This check's seed is 20261214.
8. **Script:** `decision_models_tools/sprout_rule_check.py` holds the check. The command `uvx --with pandas --with pyarrow --with numpy python -I decision_models_tools/sprout_rule_check.py ~/data/sprout --out sprout_rule_check_12-14-2026-rev01_results.json` runs it. It writes its results to `sprout_rule_check_12-14-2026-rev01_results.json`, beside this report. Two runs gave identical numbers. Finding 7's token example comes from a one-off look at the first "MATH/all" test question. Every other number comes from the script.

## The rule's choice for each source

GPT-4o is the best single model, so a row where the rule also picks GPT-4o shows the same score twice. Scores are test means for that source.

| Source | Training questions | Test questions | The rule's choice | Rule's score | GPT-4o's score |
|---|---|---|---|---|---|
| OpenHermes (general instructions) | 13,670 | 2,912 | GPT-4o | 0.905 | 0.905 |
| MMLU-Pro (multiple-choice exam questions) | 8,264 | 1,772 | GPT-4o | 0.796 | 0.796 |
| MATH, label "MATH/all" | 5,122 | 1,106 | Llama 3.3 70B | 0.933 | 0.820 |
| MATH, label "MATH/all/test" | 1,735 | 356 | GPT-4o | 0.847 | 0.847 |
| GPQA (graduate-level science) | 384 | 94 | Llama 3.3 70B | 0.578 | 0.514 |
| MuSR (reasoning puzzles), main label | 163 | 46 | Llama 3.3 70B | 0.693 | 0.674 |
| MuSR, object placements | 185 | 38 | Llama 3.1 70B | 0.542 | 0.421 |
| MuSR, team allocation | 176 | 39 | Llama 3.3 70B | 0.697 | 0.608 |
| RAGBench covidqa | 167 | 38 | Claude 3.5 Sonnet | 0.995 | 0.929 |
| RAGBench cuad | 137 | 39 | GPT-4o mini | 0.933 | 0.962 |
| RAGBench delucionqa | 131 | 24 | Claude 3.5 Sonnet | 0.988 | 0.958 |
| RAGBench emanual | 100 | 15 | GPT-4o mini | 0.967 | 0.980 |
| RAGBench expertqa | 97 | 17 | GPT-4o mini | 0.900 | 0.876 |
| RAGBench finqa | 100 | 15 | GPT-4o | 0.927 | 0.927 |
| RAGBench hagrid | 82 | 27 | Claude 3.5 Sonnet | 0.996 | 0.941 |
| RAGBench hotpotqa | 94 | 22 | Claude 3.5 Sonnet | 0.986 | 0.991 |
| RAGBench msmarco | 94 | 19 | GPT-4o | 0.979 | 0.979 |
| RAGBench pubmedqa | 86 | 24 | GPT-4o mini | 0.883 | 0.938 |
| RAGBench tatqa | 90 | 17 | Llama 3.1 70B | 0.982 | 0.941 |
| RAGBench techqa | 91 | 17 | Claude 3.5 Sonnet | 0.659 | 0.612 |
| **All sources** | **30,968** | **6,637** | | **0.870** | **0.848** |

RAGBench asks questions about supplied documents; its 12 labels name the document collections.
