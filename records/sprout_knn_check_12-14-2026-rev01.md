# SPROUT check: how much of the gap does a k-nearest-neighbours router close?

Claude wrote this on 14 December 2026 for Joseph Catanzarite (request 212). SPROUT is a public set of 44,241 text questions, each answered by 13 language models. Every answer carries a score and two token counts. A router is a program that picks which model answers each question.

A first check (request 211) found that a simple rule closes 16.6% of the gap between GPT-4o alone and the best possible choice. Li (2025) recommends a stronger simple baseline, the k-nearest-neighbours router (Yang Li, "Rethinking Predictive Modeling for LLM Routing: When Simple kNN Beats Complex Learned Routers", arXiv 2505.12601). This check runs that router on the laptop, with no paid calls.

A k-nearest-neighbours router copies what worked on similar past questions. Here is a made-up example with k = 3, where k is the number of neighbours. A new question most resembles three training questions. On those three, Llama 3.3 70B scored 1, 1 and 0.9, a mean of 0.97. GPT-4o scored 1, 0 and 0.9, a mean of 0.63. If no other model averages more than 0.97, the router sends the new question to Llama 3.3 70B.

To judge which questions are alike, a small text-embedding model turns each question into a list of 384 numbers, its embedding. Questions with similar wording and topic get similar lists. Cosine similarity measures how closely two such lists point the same way, from −1 to 1, where 1 means the same direction.

The router takes the k training questions with the highest cosine similarity to the new question. It averages each model's scores over those k questions and picks the model with the highest average. Ties between models go to the one with fewer mean tokens on those k questions.

This check compares five choosers, that is, five ways to pick a model for each question:

1. **Best possible** picks, for each question, the model with the top score. No real router can do this, because it needs the scores first.
2. **GPT-4o alone** uses GPT-4o for every question. GPT-4o has the highest mean training score of the 13 models.
3. **The rule** picks, for each source dataset, the model with the highest mean training score on that source.
4. **The router** is the k-nearest-neighbours router described above.
5. **Random model** is the average over the 13 models.

A score is a number from 0 to 1 that a judge model gave an answer. A judge model is a language model that grades another model's answer against a reference answer. A token is a word or a piece of a word; models read and write text in tokens.

A source dataset is the public collection a question came from, such as MATH, a set of competition mathematics problems. SPROUT's authors split the questions into three fixed parts: 30,968 training, 6,636 validation and 6,637 test questions. The router looks up neighbours among the training questions only.

A 95% range shows how far a number could move by chance. It comes from 2,000 redraws of the test questions. A redraw picks 6,637 test questions at random, with repeats allowed, and computes the number again. The 95% range holds the middle 1,900 of the 2,000 results.

## Findings

1. **The router closes about a seventh of the gap, no more than the rule.** GPT-4o alone averages a score of 0.848 on the 6,637 test questions. The best possible averages 0.979, so the gap is 0.131. The router averages 0.867, which is 0.019 above GPT-4o. From the unrounded scores, it closes 14.6% of the gap (0.01911 ÷ 0.13086; the rounded figures give 14.5%). Its 95% range is 9.9% to 19.0%, far below the 80% line where Claude's testbed comparison proposed rejecting SPROUT.
2. **The router beats GPT-4o by more than chance, but it does not beat the rule.** The router beats GPT-4o by 0.019, with a 95% range of 0.013 to 0.025. It trails the rule by 0.003, with a range from 0.008 below the rule to 0.003 above it. That range includes zero, so this check cannot tell the router and the rule apart. The best possible beats the router by 0.112, with a range of 0.105 to 0.119.
3. **More neighbours scored better on validation, up to the largest k tried.** On the 6,636 validation questions, the router averaged 0.832 with 5 neighbours and 0.846 with 10. It averaged 0.854 with 20, 0.857 with 50 and 0.860 with 100. The check therefore used k = 100. On those questions, GPT-4o alone averaged 0.838 and the rule 0.864. So the router trailed the rule there too. The score still rose at 100; this check did not try a larger k.
4. **One source gives most of the router's gain, as it did for the rule.** SPROUT stores its MATH questions under two labels, "MATH/all" and "MATH/all/test". On the 1,106 "MATH/all" test questions, the router averages 0.922. GPT-4o averages 0.820 there and the rule 0.933. That one source gives 88% of the router's gain over GPT-4o. The router also gains where the rule cannot: on OpenHermes, a set of general instructions, it averages 0.911. GPT-4o and the rule, which picks GPT-4o there, both average 0.905.
5. **The router cannot tell the two MATH labels apart, and it loses on the smaller one.** On the 356 "MATH/all/test" test questions, the router averages 0.798, against 0.847 for GPT-4o and the rule. It picks Llama 3.3 70B for 49% of them. That model averages 0.924 on "MATH/all" training questions but only 0.780 on "MATH/all/test" ones. Yet 64% of these questions' neighbours carry the label "MATH/all". The label carries something the question text does not show; this check did not find out what.
6. **The router changes the model for most questions but gains little from it.** It picks a model other than GPT-4o for 3,978 of the 6,637 test questions, or 59.9%. The rule does so for 23.5%. The router's pick earns the question's top score on 80.2% of test questions. GPT-4o earns it on 78.0%, and the rule on 80.0%. The router picks GPT-4o for 40.1% of test questions and never picks 6 of the 13 models. The last table gives every count.
7. **The router spends about as many tokens as GPT-4o.** Per test question, the router uses 654 tokens, GPT-4o 642 and the rule 644. The best possible uses 510, because among tied models it takes the one with the fewest tokens. The random model uses 777. The counts compare only roughly across models, because each model counts tokens its own way.
8. **The embedding model read only the start of 16% of the questions.** The embedding model splits text into word pieces, its own kind of token, and reads at most 256 of them. Of the 44,241 questions, 7,016 (15.9%) ran past that limit; the test split held 1,076 of them. The limit cut every MuSR (Multistep Soft Reasoning) question, because these are puzzles told as long stories. It cut 255 of the 274 RAGBench test questions, which come with supplied documents.

## What these results do not show

1. **The check tried one embedding model.** A larger model, or one that reads 512 word pieces, might find closer neighbours.
2. **The check tried k only up to 100.** The validation score still rose between 50 and 100 neighbours.
3. **The router counts every neighbour equally.** A router that counts closer neighbours more might do better.
4. **The check ignores prices.** SPROUT holds token counts but no prices, so the router chooses on score alone.
5. **The judge's errors stay inside the gap.** The files do not name the judge model, so its accuracy is unknown.

## What each number counts

All numbers come from the 6,637 test questions, except k, which came from validation. A "mean" is the average over the test questions. "Tokens" means input plus output tokens of the model the chooser picked.

| Number | Value | What it counts |
|---|---|---|
| Best possible: mean score | 0.979 | For each question, the top score any of the 13 models earned |
| Best possible: mean tokens | 510 (292 output) | Tokens of the top-scoring model; among ties, the one with the fewest tokens |
| GPT-4o alone: mean score | 0.848 | GPT-4o's score, used for every question |
| GPT-4o alone: mean tokens | 642 (452 output) | GPT-4o's tokens |
| The rule: mean score | 0.870 | The score of the model the rule assigns to the question's source |
| The rule: mean tokens | 644 (432 output) | That model's tokens |
| The router: mean score | 0.867 | The score of the model the router picks, with k = 100 |
| The router: mean tokens | 654 (435 output) | That model's tokens |
| Random model: mean score | 0.701 | For each question, the average score over the 13 models |
| Random model: mean tokens | 777 (543 output) | For each question, the average tokens over the 13 models |
| The gap | 0.131 | Best possible minus GPT-4o alone: 0.979 − 0.848 |
| Router's gain | 0.019 (0.013 to 0.025) | The router minus GPT-4o alone, with its 95% range |
| Router minus rule | −0.003 (−0.008 to 0.003) | The router minus the rule, with its 95% range |
| What the router leaves | 0.112 (0.105 to 0.119) | Best possible minus the router, with its 95% range |
| Share of the gap closed | 14.6% (9.9% to 19.0%) | The router's gain divided by the gap, with its 95% range |
| k chosen | 100 | Neighbours per question; the highest validation mean among 5, 10, 20, 50 and 100 |
| Router's pick is not GPT-4o | 59.9% | Share of test questions (3,978 of 6,637) |
| Router's pick earns the top score | 80.2% | Share of test questions where the picked model's score equals the top score |
| Test questions cut | 1,076 (16.2%) | Test questions longer than 256 word pieces |

## Method

1. **Embedding model:** The check used sentence-transformers/all-MiniLM-L6-v2, a 6-layer model with 22.7 million weights. Its makers' licence is Apache-2.0, as its model card states.
2. **Why this model:** Its Hugging Face download counter read 148,250,259 on 14 December 2026. It is among the smallest widely used embedding models, so it runs fast on a laptop processor. The Beijing Academy of Artificial Intelligence's bge-small-en-v1.5 reads 512 word pieces, but it has twice as many layers.
3. **Download:** A commit is the label Hugging Face gives one fixed version of the files. The download took commit 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 at 22:18 UTC on 14 December 2026. It took 11 files, 91,578,415 bytes in all.
4. **Download rules:** The weights came in the safetensors format, which holds numbers and no program code. The download took no Python file, and no code from the model's page ever ran. A SHA-256 (Secure Hash Algorithm, 256 bits) is a fingerprint computed from a file's bytes. The weights file matched the SHA-256 that Hugging Face stores for it. The other files matched Hugging Face's own fingerprints and sizes.
5. **Where the files sit:** The model sits in `~/data/models/all-MiniLM-L6-v2/`, outside every repository. Its file `MANIFEST.txt` lists each file's size and SHA-256. The embeddings sit in `~/data/sprout_embeddings/`, also outside every repository.
6. **Packages:** Every package came from the computer's local package cache; the check fetched no new package. The run used Python 3.13.13, torch 2.14.0, transformers 5.22.2 and numpy 2.5.5. A setting held torch below version 2.15, because another job was possibly fetching that version.
7. **Embeddings:** The script averages the model's output over the question's word pieces, then scales the result to length 1. The model's own settings prescribe this. On 48 test questions, a one-off check matched the makers' own library, sentence-transformers, to within 0.0000001. A built-in check embedded 256 test questions one at a time and compared them with the batched run. The largest difference was 0.00000015.
8. **Neighbours:** The script searched all 30,968 training questions for every validation and test question. Ties in similarity go to the earlier training question. A test question's nearest neighbour has a median similarity of 0.75, and its 100th neighbour 0.43. Only 47 test questions repeat a training question's exact text. On those 47, the router averages 0.932 and GPT-4o 0.943.
9. **Ties between models:** The router treats two averages as tied when they differ by less than 0.000000001. Among tied models, it takes the one with fewer mean tokens on the neighbours. Any remaining tie goes to the first model in file order.
10. **Choosing and testing:** The script chose k on the validation split only, by the highest mean score. A tie would have gone to the smaller k, but none occurred. It then scored all five choosers once on the test split. As in the rule check, the script chose GPT-4o alone and the rule on the training split. The script recomputed the rule check's four choosers and matched its stored results exactly.
11. **Ranges:** A random seed fixes the redraws, so a rerun gives the same ranges. This check's seed is 20261214, the rule check's seed. It therefore uses the same 2,000 redraws, and the rule's range came out the same, 0.017 to 0.027.
12. **Run time:** The whole run took 26 minutes 45 seconds on the laptop's Intel Core i7-12700H processor, using 10 threads. Embedding took 1,584 seconds: 1,376 for training, 95 for validation and 91 for test. Training took about three times longer per question than the other two splits; this check did not find out why. The neighbour search took 8 seconds, and memory use peaked at 3.2 gigabytes.
13. **Script:** `decision_models_tools/sprout_knn_check.py` holds the check. It writes its results to `sprout_knn_check_12-14-2026-rev01_results.json`, beside this report. Two reruns from the saved embeddings took 18 and 15 seconds and gave identical numbers. The results file comes from the second rerun, so its run-time field shows 15 seconds. Every number in this report comes from the script, except the one-off library match in item 7.
14. **Command:** The script ran from the project folder with this command. The file named in the first setting holds the one line `torch<2.15`.

```
UV_CONSTRAINT=<file> HF_HUB_OFFLINE=1 uvx --offline --python 3.13 --with torch --with transformers \
  --with numpy --with pyarrow --with pandas python -I decision_models_tools/sprout_knn_check.py \
  ~/data/sprout ~/data/models/all-MiniLM-L6-v2 ~/data/sprout_embeddings \
  --rule-results sprout_rule_check_12-14-2026-rev01_results.json \
  --out sprout_knn_check_12-14-2026-rev01_results.json
```

## The router's score for each source

Scores are test means for that source. The last column gives the model the router picks most often there, with its share of that source's test questions.

| Source | Test questions | The rule's choice | Rule's score | Router's score | GPT-4o's score | Router's most frequent pick |
|---|---|---|---|---|---|---|
| OpenHermes (general instructions) | 2,912 | GPT-4o | 0.905 | 0.911 | 0.905 | GPT-4o (45%) |
| MMLU-Pro (multiple-choice exam questions) | 1,772 | GPT-4o | 0.796 | 0.798 | 0.796 | GPT-4o (54%) |
| MATH, label "MATH/all" | 1,106 | Llama 3.3 70B | 0.933 | 0.922 | 0.820 | Llama 3.3 70B (52%) |
| MATH, label "MATH/all/test" | 356 | GPT-4o | 0.847 | 0.798 | 0.847 | Llama 3.3 70B (49%) |
| GPQA (graduate-level science) | 94 | Llama 3.3 70B | 0.578 | 0.573 | 0.514 | GPT-4o (48%) |
| MuSR (reasoning puzzles), main label | 46 | Llama 3.3 70B | 0.693 | 0.630 | 0.674 | Llama 3.3 70B (35%) |
| MuSR, object placements | 38 | Llama 3.1 70B | 0.542 | 0.518 | 0.421 | Llama 3.1 70B (58%) |
| MuSR, team allocation | 39 | Llama 3.3 70B | 0.697 | 0.715 | 0.608 | Llama 3.3 70B (82%) |
| RAGBench covidqa | 38 | Claude 3.5 Sonnet | 0.995 | 0.995 | 0.929 | Claude 3.5 Sonnet (66%) |
| RAGBench cuad | 39 | GPT-4o mini | 0.933 | 0.931 | 0.962 | Claude 3.5 Sonnet (49%) |
| RAGBench delucionqa | 24 | Claude 3.5 Sonnet | 0.988 | 0.975 | 0.958 | Claude 3.5 Sonnet (46%) |
| RAGBench emanual | 15 | GPT-4o mini | 0.967 | 0.960 | 0.980 | GPT-4o mini (53%) |
| RAGBench expertqa | 17 | GPT-4o mini | 0.900 | 0.888 | 0.876 | GPT-4o (76%) |
| RAGBench finqa | 15 | GPT-4o | 0.927 | 0.927 | 0.927 | GPT-4o (80%) |
| RAGBench hagrid | 27 | Claude 3.5 Sonnet | 0.996 | 0.952 | 0.941 | GPT-4o (56%) |
| RAGBench hotpotqa | 22 | Claude 3.5 Sonnet | 0.986 | 0.991 | 0.991 | GPT-4o (45%) |
| RAGBench msmarco | 19 | GPT-4o | 0.979 | 0.979 | 0.979 | GPT-4o (68%) |
| RAGBench pubmedqa | 24 | GPT-4o mini | 0.883 | 0.900 | 0.938 | GPT-4o (50%) |
| RAGBench tatqa | 17 | Llama 3.1 70B | 0.982 | 0.935 | 0.941 | GPT-4o (65%) |
| RAGBench techqa | 17 | Claude 3.5 Sonnet | 0.659 | 0.735 | 0.612 | Claude 3.5 Sonnet (59%) |
| **All sources** | **6,637** | | **0.870** | **0.867** | **0.848** | GPT-4o (40%) |

RAGBench asks questions about supplied documents; its 12 labels name the document collections. GPQA (Graduate-Level Google-Proof Q&A) holds hard science questions written by experts. MMLU-Pro stands for Massive Multitask Language Understanding, Pro.

## How often the router picks each model

Counts cover the 6,637 test questions, with k = 100.

| Model | Test questions | Share |
|---|---|---|
| GPT-4o | 2,659 | 40.1% |
| Claude 3.5 Sonnet | 1,342 | 20.2% |
| Llama 3.3 70B | 940 | 14.2% |
| GPT-4o mini | 934 | 14.1% |
| Llama 3 405B | 343 | 5.2% |
| Llama 3.1 70B | 303 | 4.6% |
| Mixtral 8x7B | 116 | 1.7% |
| Titan Text Premier | 0 | 0% |
| Granite 3 2B | 0 | 0% |
| Granite 3 8B | 0 | 0% |
| Llama 3.1 8B | 0 | 0% |
| Llama 3.2 1B | 0 | 0% |
| Llama 3.2 3B | 0 | 0% |
