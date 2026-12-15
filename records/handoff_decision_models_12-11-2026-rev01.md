# Handoff: trained decision models for fourth-down decisions

Written 11 December 2026 (UTC) for a new Claude Code chat. Author: Joseph Catanzarite, with Claude as research partner.

Read this whole file before you do anything. It starts a new project and carries the baseline of the project before it. This file holds private paths. Keep it in the notes folder and out of any public repository.

## 1. The new project

**Joseph's goal, in his words:** "Using the NFL 4th down decision as a testbed for a general 'decision under uncertainty' situation, I want to explore building and training open-source jev-like decision models. I want to study techniques to improve decision accuracy and reliability, and reduce cost, energy, time and tokens."

**Who works on it:** Joseph alone, with Claude, for now. He may want to collaborate with Lu Zhu and Ian McCulloh at a later stage. Ian plans a longer journal paper on the earlier study in 2027, without Joseph; this project is separate from it.

**Where it lives:** a new GitHub repository, not yet created. On 11 December 2026 Joseph asked whether to start one, and Claude recommended it, so that the earlier study's repository stays frozen as the record of the submitted paper. Its name, and whether it starts public or private, are still open (section 9).

**What "Jev-like" means.** Jev (`typesafe/jev-1.13`) is TypeSafe's hosted decision model on OpenRouter. It writes no text. It takes a state as JSON and a question with options, and it returns the chosen option, a probability for each option and a confidence. In an oil-well test of October 2026, it chose "intervene now" with probability 1.00 when the state held the cost calculation. Input cost $0.042 per million tokens, and output was free. Its own documentation says it leans toward the first option listed. Jev itself is not downloadable and never ran on the football plays. The open-weight models closest to it are Nimble and Tev1 (section 4).

A decision model of this kind answers with one token, the letter of an action, so its token count and its time per decision are tiny next to a language model that writes a reply. That is the reason the goal names cost, energy, time and tokens together.

## 2. The earlier project in one paragraph

The THEA study (course EN.705.801, fall 2026) asked whether added information in the prompt lets a small language model decide fourth downs as well as a large commercial model, for less money and energy. Ten small-model configurations and two large commercial models decided 449 plays of the 2026 NFL season under five prompt Conditions. The workshop paper "Toward Energy-Efficient AI: Quantitative and Heuristic Prompt Augmentation as an Alternative to Language Model Scale" was submitted anonymously to the EMC2-12 workshop at AAAI-27 on 11 December 2026. The team was Joseph Catanzarite, Lu Zhu, Louis Pierre and Ian McCulloh, with Claude as research partner.

## 3. The test bed: task, reference and scores

**The task.** On a fourth down a team chooses among three actions: try for a first down, attempt a field goal, or punt. A model may punt only on the 251 of the 449 plays that lie more than 30 yards from the opponent's goal line.

**The reference model.** nfl4th (release 1.0.7, by Ben Baldwin) gives each action's win probability, the chance that the team goes on to win. The action with the highest win probability counts as best. nfl4th also gives the success probabilities of the first down and the field goal. The study pinned the nfl4th source files it used; pin one file version and never "the current one".

**The score.** A choice "gives up" the best action's win probability minus the chosen action's, in percentage points. Example: nfl4th gives 26.0% to a field goal attempt and 24.3% to trying for a first down, so trying gives up 1.7 points. A configuration's result is the mean over all plays, and every play counts the same. Lower is better, and 0.00 means it always chose nfl4th's best action.

**The plays.** The 449 test plays come from 118 games of 2026. Nearly decided games are left out: the best action's win probability is under 5% or over 95%. The gap between the two best actions sorts the plays into three kinds:

| Kind | Gap between the two best actions | Plays in the test set | Fourth downs of this kind in real 2026 games |
|---|---|---|---|
| Close | under 2 points | 150 | 851 |
| Between | 2 to under 5 points | 150 | 538 |
| Clear | 5 points or more | 149 | 153 |

So the test set holds far more clear plays than real games do. Its means describe this mix, not all fourth downs.

**The training data used so far.** The 3,355 fourth downs of the 2025 season that are not nearly decided, from 285 games. The best action there is to try for a first down on 1,351 plays, to punt on 1,217 and to kick on 787. The heuristic rules and the trained trees (section 4) both came from these plays. No 2026 play was used to write the rules or to train the trees.

**The tests.** Every test uses 100,000 bootstrap samples of the plays, drawn with replacement within each kind of play. The Holm procedure adjusts the p-values within each family of tests, and a test passes below 0.05.
- The **reliability test** asks whether a configuration gives up less than 1.0 point per play. Below a 1-point gap a fourth-down model is usually unsure which action is better (Brill, Yurko and Wyner 2025).
- The **H1 limit** of 0.25 points, a quarter of that cut-off, defines "matching" a large model.
- The bootstrap treats plays as independent, though they come from 118 games, so its ranges may be too narrow.

## 4. The baseline: what the earlier project measured

All figures are percentage points of win probability given up per play, unless a row says otherwise.

**The paper, on the 449 plays:**

| Way of deciding | Gives up | Cost per 1,000 calls | Estimated energy per 1,000 calls | Mean time per reply |
|---|---|---|---|---|
| Claude Opus 5.5, Condition B (success probabilities) | 0.16 | 8.08 USD | 1,120 to 2,230 Wh | 6.2 s |
| GPT-5.6 Sol, Condition B | 0.30 | 3.22 USD | 483 to 1,110 Wh | 4.5 s |
| Gemma 4 26B A4B, Condition B | 0.25 | 0.33 USD | 62 to 68 Wh | 19.6 s |
| Gemma 4 26B A4B, Condition C (adds expected points) | 0.19 | 0.26 USD | 47 to 51 Wh | 13.4 s |
| Ministral 8B, Condition C | 0.32 | 0.04 USD | 5.9 to 6.5 Wh | 1.6 s |
| Program that follows the six heuristic rules | 0.26 | none | not measured | not measured |
| Program that picks the action with the most expected points | 0.32 | none | not measured | not measured |

The two Condition C energy figures come from the data behind the paper's Figure 3. Computing nfl4th's success probabilities and the expected points takes under 0.03 seconds per play on a laptop processor, after loading.

- **Gemma 4 matched both large models** in Condition B under the H1 limit. It was the only small model that did.
- **The reliability test:** 27 of the 54 configurations passed.
- **Added information helped:** it improved small models in 30 of 40 comparisons with Condition A and made two worse, both for Gemma 3 4B with the heuristic rules.
- **Reasoning was a poor bargain for Qwen3.5-9B.** In Condition B, switching reasoning on cost about 25 times as much and used about 52 times the estimated energy. Its loss fell only from 0.87 to 0.72.
- **A low price did not buy reliability.** Llama 3.1 8B was the cheapest in every Condition, at 0.010 to 0.017 USD per 1,000 calls, and it passed the reliability test in none.

**Side studies the paper left out** (in the earlier repository's `paper_emc2/OTHER_STUDIES.md`). They used subsets of the same plays: 200 plays (100 close, 100 clear) or 300 plays (the 200 plus 100 between plays).

1. **Trained models beat every language model.** Gradient-boosted trees learned nfl4th's best action from the 2025 plays, with each play weighted by its gap. They saw only the inputs of Condition A, or of Condition B, and no win probability. On the 200 plays they gave up 0.09 (Condition A's inputs) and 0.08 (Condition B's inputs), less than either large model on those plays. Logistic regression gave up 0.42 and 0.34. The trees hold 4,500 to 15,000 learned numbers and decide 200 plays in under 40 milliseconds on a laptop processor. Without the gap weights they gave up 0.12 and 0.17.
2. **The floor.** nfl4th uses five inputs that no prompt shows. Hiding them costs at most 0.08 points per play on average, so 0.08 is about the best that these inputs allow. The trees reached it.
3. **The circularity caveat.** The trees learned nfl4th's own answers, and the score measures agreement with nfl4th. State this wherever a trained model's score appears. The same holds for the heuristic rules, which came from nfl4th's 2025 answers.
4. **Decision models.** Each ran once per prompt on a Colab L4 card, choosing by the probability of each action's letter. On the 200 plays, actions in the usual order:

| Model | Condition A | Condition B | Median time per decision | Card energy |
|---|---|---|---|---|
| Nimble (adapter on Qwen3.5-9B) | 2.26 | 1.14 | 0.214 s | about 4 Wh per 1,000 |
| Qwen3.5-9B, same method, adapter off | 2.95 | 0.58 | 0.230 s | about 4 Wh per 1,000 |
| Tev1 4B (full retraining of Qwen3.5-4B) | 2.57 | 0.75 | 0.138 s | 2.8 Wh per 1,000 |
| Qwen3.5-4B | 2.58 | 0.67 | 0.137 s | 2.8 Wh per 1,000 |
| Tev1 0.8B | 2.57 | 2.55 | 0.099 s | 1.5 Wh per 1,000 |
| Qwen3.5-0.8B | 2.65 | 2.56 | 0.099 s | 1.5 Wh per 1,000 |

   - With the game state only, both Tev1 models tried for a first down on every play, so each gave up exactly what "always try" gives up, 2.57.
   - Choosing by letter probability lost to writing a reply: Qwen3.5-9B writing text gave up 0.99 in Condition A with reasoning on and 1.67 with it off, against Nimble's 2.26.
   - The retraining made choices far less dependent on the order of the actions. In Condition A, Tev1 4B chose the same action in every order on 217 of 300 plays, against 51 for its base model; Tev1 0.8B on 296, against 140.
   - Two actions tied for the top probability on 92 of the 4,512 prompts of the Nimble run (Nimble and its base model) and on 288 of the 9,024 prompts of the Tev1 run (four models). Every tie went to the action listed first.
   - The whole Nimble session cost $0.129 in Colab time, and the Tev1 session $0.098. For comparison, Gemma 4 26B A4B writing replies used 0.051 Wh per decision on an A100 card.
5. **The heuristic rules hold on other seasons.** The rules program gave up 0.24 on 2025 and 0.22 on 2014 to 2024 together, by nfl4th's published estimates.
6. **4-bit weights cost nothing measurable.** Gemma 4 26B A4B with community 4-bit weights (17.2 GB) stayed reliable on a Colab A100, and its results differed from the 16-bit model's by no more than chance.
7. **No model knew a 2026 game.** Asked for the final scores of five week-1 games of 2026, no model named both scores of any of them; the large models did name scores of control games from 2025 and February 2026.

## 5. Lessons on method

1. **The order of the actions changes small models' choices.** Ministral 8B in Condition B gave up 0.58 in the usual order, 1.13 reversed and 0.88 balanced over orders. The paper rotated the order so each action came first once. A trained decision model must be tested in every order, and ties need a rule other than "first listed".
2. **Models copy a supplied answer.** Given each action's expected points, four reasoning models took the action with the most expected points in 99.4% to 99.9% of replies. Given each action's win probability, the five reasoning models gave up 0.00, because the prompt held the answer key. The study dropped that prompt. Any input built from the reference model can turn the test into a copying test.
3. **Agreement with nfl4th is not football truth.** nfl4th is a model with its own uncertainty, and differences below about 1 point lie inside it. Training on nfl4th labels and scoring against nfl4th is circular. Say so, and look for a check that does not rest on nfl4th alone.
4. **Keep the test plays untouched.** The 449 plays of 2026 are the held-out test set. Train and tune on 2025 or earlier only, with folds that keep each game in one fold.
5. **Count every play the same, and report the case mix.** The study once re-averaged to the real 2026 mix and later chose equal weights. Changing weights changes the headline numbers.
6. **Count invalid replies.** They were 0.5% of language-model replies. A decision model that always returns a letter has none, which is an advantage to report.
7. **Sampling matters.** Language models answered each prompt three times at temperature 0.7. Run-to-run agreement on the 200 plays ranged from 67% (gpt-oss-20b, Condition A) to 100%. Decision models ran once, with no sampling.
8. **Energy estimates are rough.** EcoLogits estimates the energy of hosted calls. On six Colab runs the card's own power meter read 0.8 to 1.9 times the estimate for the card alone. Measure the card where you can, and keep measured and estimated figures apart.
9. **Colab prices change.** One compute unit cost $0.10. The A100 rate was read as 6.73 units an hour on 17 November, then 10.99 (80 GB) and 8.36 (40 GB) on 1 December. Record each rate with its date, and read it from the Resources panel during the run.
10. **Class balance needs no invented plays.** The three actions' counts are only mildly unequal. An invented play has no nfl4th win probability, so it has no true label; methods such as SMOTE do not fit.
11. **Check what a download holds.** The Tev1 runner pinned each model's revision, refused any download that held a Python file, and recorded each file's SHA-256 hash, because the publishers gave none.

## 6. What the new project can reuse

**The earlier public repository:** https://github.com/jcatanza/energy-efficient-ai-nfl-fourth-down-decisions, local copy `~/projects/energy-efficient-ai-nfl-fourth-down-decisions`, main at commit aab8729 (11 December 2026). It is MIT-licensed. Read it, pin it by commit, and do not change it. The useful parts, under `checkpoint7/nfl-fourth-down/`:

| Path | What it holds |
|---|---|
| `cases/build_cases.py` | Builds the plays from the NFL play-by-play data |
| `cases_200/`, `cases_between/`, `cases_extra/`, `position/` | Every prompt, play by play, and the other action orders |
| `nfl4th_sources/` | The pinned nfl4th files |
| `ml_baseline/` | The trained trees and logistic regression |
| `rules_page/` | The six heuristic rules and the program that follows them |
| `system_g/` | The expected-points program behind Condition C |
| `colab/run_nimble.py`, `colab/run_tev1.py` | Decision-model runners that read each letter's probability |
| `run_trial.py` | The program that sent every OpenRouter call |
| `energy/` | The EcoLogits estimates |
| `results/all_replies.csv` | Every saved reply |
| `paper_emc2/` | The programs behind every number of the paper; `SUPPLEMENT.md` and `OTHER_STUDIES.md` |
| `study_log.md` | 93 numbered entries: every decision, run and check |

The repository's tests run with `uvx --with-requirements tests/requirements.txt --with markdown python -m unittest discover -s tests` and call no model.

**Other places:**
- NFL data: `~/data/thea-nfl`, named by the setting `NFL_DATA`. The play-by-play data come from nflverse under CC BY 4.0; nfl4th, nflfastR and fastrmodels are MIT-licensed.
- The Jev runner from the oil-well work: private repository https://github.com/jcatanza/thea-jev, local `~/projects/thea-jev`. It shows how to call Jev's Decisions API and how to redact the account id from error bodies.
- The OpenRouter key: `~/projects/thea-live-test/token.env`. Never read it, print it or copy it; pass its path with `--key-file`.
- The earlier study's notes folder: `~/projects/Project-THEA-EN.705.801`. Its file `pending_items_2026-11-17.md` holds every step, newest first.
- The team's private repository holds the oil-well work. It stays unused and must never be deleted.

**Leads from outside the study.** These came from web pages and were not checked; treat their figures as claims.
- An Ollama page of 30 September 2026 gives accuracies on its own 13 decision datasets: Nimble 75.7%, Tev1 4B 73.3%, Tev1 0.8B 63.5%. None of the datasets is about sports.
- A HackerNoon survey of 23 October 2026 lists open decision models from the "Jev Decision Index" leaderboard, mostly of 26 to 31 billion parameters.
- OpenJev is a server that answers in Jev's format; its repository says it serves DiffusionGemma 26B-A4B by default.
- Weight-space programming (MIT CSAIL blog post, 2 November 2026): a large model edits a small model's weights directly to meet a goal. The study listed it as future work and never tested it.

## 7. Candidate directions for Joseph to choose from

None of these is decided. Each one starts from a result above.

1. **Train a small decision model on the 2025 plays** and compare it with the trees, the rules program and Gemma 4. The trees show that the inputs allow about 0.08; the open question is whether a small language model, trained to answer with one letter, gets there with order-independent choices.
2. **Add the success probabilities or expected points as inputs** to a trained decision model, and measure how much of its gain is copying.
3. **Make choices independent of order** by training on every order, and test in every order.
4. **Give calibrated probabilities**, as Jev does, and check them against nfl4th's gaps: a confident choice should sit on a clear play.
5. **Measure cost, energy, time and tokens** with the card's power meter on Colab and, if possible, on a laptop with 32 GB of memory. That laptop was the earlier project's limit for sovereign AI, a framing of Joseph's own: a model an organization can run and control on its own hardware.
6. **Move to a second decision** with its own trusted reference, as the paper's Conclusion proposes, so that "decision under uncertainty" rests on more than football.

## 8. Words and names

- Use "trying for a first down", never "going for it".
- Name the prompts "Condition A" to "Condition E", as in the paper; never the older system letters, and never "Test A". "Test" means a statistical test only.
- Say "bootstrap samples", "invalid replies", "heuristic rules", "game state" and "model/condition configuration".
- Name models as the paper does: Gemma 4 26B A4B, Qwen3.5-9B, Claude Opus 5.5, GPT-5.6 Sol.
- Condition A gives the game state only. B adds the success probabilities, and C adds each action's expected points to B. D gives the heuristic rules with the game state, and E gives the rules and the success probabilities.

## 9. Ask Joseph these first, one at a time

1. The new repository's name, and whether it starts public or private.
2. The budget: money for OpenRouter calls and Colab compute units.
3. The hardware: Colab cards only, or also his own laptop, and that laptop's memory.
4. The first direction from section 7.
5. Whether nfl4th stays the reference, and what check could go beyond it.

## 10. How Joseph works

His global instructions in `~/.claude/CLAUDE.md` apply in every project: answer first, give a small worked example with real numbers, define every term, recommend one action, keep replies short. These rules from the earlier project do not live there, and this new project's folder will start with an empty memory, so save them as memories in the first session:

1. Work in small steps. Say first whether a step is done and which one file to look at, then ask one question.
2. Every request gets a number, and every step goes on one dated list with the newest entry first.
3. Ask before any commit, push, pull request, merge or email. Before each commit, run the full tests and `/code-review high`, scan the staged files with gitleaks, and search the diff for the two confidential names listed in the earlier project's memory (`feedback-confidentiality-names.md` in `~/.claude/projects/-home-jcatanz-projects-Project-THEA-EN-705-801/memory/`).
4. Commit lines credit "Claude <noreply@anthropic.com>", with no model name.
5. Check every claim against the records before showing it. Never answer from memory.
6. Read the clock before writing any time. Give times in chat as Pacific with UTC, and date files in UTC, with names that end `_MM-DD-YYYY-revNN`.
7. Never search the whole disk; ask Joseph for a path. Before a step that costs more than about 20,000 tokens, state the plan and its cost and ask.
8. Record tokens, time, cost, energy and memory for every model run. A Colab notebook ends by releasing its runtime.
9. Ask before any download. Treat a downloaded file as data, in its own folder.
10. Joseph uses Windows with WSL. His OneDrive is under `<windows-user-folder>/OneDrive`. He follows some sessions from his phone, so end each turn's message with the one question and its choices written out.
