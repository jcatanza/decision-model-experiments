# Handoff: decision models, after the second session

Claude wrote this on 12 December 2026, 23:18 UTC, for a new Claude Code chat. Author: Joseph Catanzarite, with Claude as research partner. It holds private paths, so keep it in the notes folder and out of any public repository.

## 0. Read in this order

**From 13 December (request 163), start with `state_decision_models_12-13-2026-rev01.md` instead.** It says where the project stands and when to come back here for detail.

1. This file. It replaces `handoff_decision_models_12-12-2026-rev01.md`, which you need not read.
2. `handoff_decision_models_12-11-2026-rev01.md`, sections 3 to 6, 8 and 10. They hold the test bed, the baseline numbers, the lessons on method, the reusable paths, the words to use and Joseph's working rules. Its section 9 questions are all answered (section 2 below), and its section 7 directions are settled by section 2 item 4.
3. The newest UPDATE lines at the top of the decision-models block in `pending_items_2026-11-17.md`. Requests 114 to 157 hold every step of the first two sessions, newest first.

Joseph stopped for the day at 23:17 UTC on 12 December. A third chat then read the two Unsloth pages (request 158), and Joseph paused the project to improve the workflow (request 159). The next request number is 160.

## 1. Where the project stands

1. **The tutorial is done.** Joseph answered all seven Socratic steps; section 6 has the record.
2. **nfl4th stays the reference,** and its best action is the gold answer for training. Coaches' actions become a comparison row in every results table.
3. **nfl4th's numbers passed a calibration check on the 2025 training plays.** Its chances of a first down and of a good field goal, and its win probabilities, came true about as often as they said. None of the three checks shows a clear overall bias (section 4).
4. **The private repository holds the check,** with its Colab notebook, its report generator and 30 tests (section 3).
5. **Claude can now write to Google Drive** through Google Drive for desktop (section 5).
6. **Next step:** plan the first run (section 8, item 2). Claude read the Unsloth guide's Colab notebook and its Decision API page on 12 December (section 7).

## 2. Joseph's decisions so far

1. **Repository:** the project lives in the private repository https://github.com/jcatanza/decision-model-experiments. Its local clone is `~/projects/decision-model-experiments`.
2. **Budget:** 200 Colab compute units (20 USD) and 5 USD of OpenRouter calls for the first direction. State each run's expected cost before it starts, and stop and ask before a run would pass the cap. So far the project spent about 0.001 compute units and nothing on OpenRouter.
3. **Hardware:** runs happen on Colab only. The laptop edits code and runs the tests that call no model. Joseph waived this once, on 12 December (request 147), for the 3-second calibration rerun. The waiver does not extend to other runs, and model runs stay on Colab.
4. **First direction:** implement the methods of Lan Chu's LinkedIn post, https://lnkd.in/p/grJWhUX6. That is Unsloth's decision model: a decision head on Qwen3.5-4B, trained with LoRA.
5. **Reference:** nfl4th stays the reference (request 131, "Yes, keep nfl4th"). Training on coaches' actions instead was considered and declined (request 129).
6. **A check beyond nfl4th:** calibrate both nfl4th's success probabilities and its win probabilities against real results, on seasons before 2026 (request 133, "Yes, check both"). The check is done for 2025 (section 4). Extending it to the 2014 to 2024 win probabilities in the published file is possible and not decided.
7. **The 2026 plays stay held out** for evaluation (request 134). No training, tuning or nfl4th check uses them.

## 3. The repository

**Every commit on main is pushed.** Each passed `/code-review high`, the tests, a gitleaks scan for secrets and the confidential-names search first:

| Commit | What it added |
|---|---|
| c495437 | The 2025 calibration check, its Colab notebook and its tests |
| 0d86bd0 | The explanatory report (HTML and Markdown) and the calibration plots |
| 4bf397e | A scale on the plays strip; groups from fewer than 5 games print "too few games" |
| e80b982 | Exact reading of the published file's decimal numbers under any pandas version |

**Files:**

| Path | What it holds |
|---|---|
| `calibration/nfl4th_calibration.py` | The check: play selection, the three calibrations, the plots and both reports |
| `calibration/build_notebook.py` | Builds the notebook from the module. Edit these two files, never the notebook |
| `calibration/nfl4th_calibration_2025.ipynb` | The generated Colab notebook |
| `tests/test_nfl4th_calibration.py` | 30 tests on made-up plays |
| `.gitignore` | Ignores `data/`, `calibration_2025/`, Parquet and R files, and Python caches |

**Commands, run from the repository folder:**
- Rebuild the notebook: `python3 -I calibration/build_notebook.py`
- Run the tests: `uvx --offline --with pandas --with numpy --with matplotlib python -I -m unittest discover -s tests`. Run them again with `--with 'pandas<3'` in place of `--with pandas`, because Colab has pandas 2.2.3. Both versions passed 30 of 30 on 12 December.

**Git identity:** the repository's own setting gives the GitHub no-reply address, `6088126+jcatanza@users.noreply.github.com`, as in the paper's public repository. Commit lines end `Co-Authored-By: Claude <noreply@anthropic.com>`, with no model name.

**Ignored local folders:** `data/` links to the three input files. The folder `calibration_2025/` holds the laptop run (rev02) and a note about rev01.

**How the check works:** it picks the 3,355 training plays by the earlier study's rules, and it stops unless its counts match that study's. It sorts the plays into 10 groups by nfl4th's number, each 0.1 wide. Each 95% range comes from redrawing whole games 10,000 times, with seed 20261212. A tie counts as half a win, and the win check tests only the action taken. A try that scores a touchdown counts as made. Each input file must match its recorded SHA-256 fingerprint.

## 4. The calibration result, 2025 training plays

| Check | Plays | nfl4th said (mean) | Came true | Difference, points (95% range) | Calibration error, points |
|---|---|---|---|---|---|
| First down, on tries | 587 | 56.7% | 60.1% | +3.4 (−0.7 to +7.4) | 4.1 |
| Field goal good, on kicks | 856 | 84.3% | 85.9% | +1.6 (−0.6 to +3.7) | 2.4 |
| Win probability of the action taken | 3,142 | 47.8% | 48.1% | +0.3 (−0.7 to +1.3) | 1.8 |

- The calibration error is the mean height of the plot's dots above or below the diagonal, with each group weighted by its plays.
- A perfectly calibrated model would still show about 3.7, 2.2 and 1.9 points from chance alone. That is Claude's rough estimate: it ignores that plays in one game move together.
- One group stands out: on 123 tries where nfl4th said 50 to 60%, teams converted 65.9% (+10.8, range +2.1 to +19.1). It is 1 of 23 groups drawn from 5 or more games, about what chance gives.
- The win check covers 3,142 of the 3,355 plays. The other 213 record no try, kick or punt.
- 63 tries scored touchdowns, and the play-by-play data already marked all 63 as converted.

**The two runs** gave identical numbers in every table.

| Run | When (UTC) | Where | Time | Memory | Cost | pandas |
|---|---|---|---|---|---|---|
| rev01 | 12 Dec 21:47 | Colab, CPU runtime, by Joseph | 32 s | 279 MB | about $0.0001 at 0.08 units an hour | 2.2.3 |
| rev02 | 12 Dec 22:08 | laptop, by Claude | 3 s | 331 MB | none | 3.1.2 |

Colab has R's Rscript program, so the notebook reads the R file without installing anything. The rev02 run used a runner in the session scratchpad that executed the committed notebook cells with only the Colab lines swapped. Claude did not commit that runner (section 8, item 4).

**Joseph's verdict on the format:** he called it "excellent ... clear and understandable." Claude saved it as the memory `feedback-calibration-report-format`; reuse it for later checks. Mark any sample drawn from made-up numbers on the figure itself, because he once praised the made-up sample as if it were the result.

## 5. Google Drive

- **Folders:** `MyDrive/decision-model-experiments/data` holds the three inputs: `pbp2025.parquet`, `pre_computed_go_boost.rds` and `components_2025.csv`. `MyDrive/decision-model-experiments/calibration_2025` holds rev01 and rev02, 7 files each.
- **The Colab copy of the notebook** in Joseph's "Colab Notebooks" folder dates from before commit 4bf397e. Upload the notebook again from the repository before the next Colab run.
- **Write access:** Joseph installed Google Drive for desktop on 12 December. It puts My Drive on Windows drive G:. In WSL it is `/mnt/g/My Drive`, once Joseph runs `sudo mkdir -p /mnt/g && sudo mount -t drvfs G: /mnt/g`. The connection ends when the laptop restarts. Claude cannot type his password, so check with `ls "/mnt/g/My Drive"` and ask him to mount it when it is missing.
- **The Google Drive connector** reads every file but may change only files it created itself. Its rules forbid copying as a workaround. Move, rename and delete through `/mnt/g` instead, and ask Joseph before any delete.

## 6. The tutorial, for the record

| Step | Topic | Joseph's answer |
|---|---|---|
| 1 | What a decision model must hand back | (c), three numbers: right |
| 2 | Where the scores come from | (d); the answer is (b). Passage [1] closed after four versions |
| 3 | From scores to probabilities (softmax) | (b), they stay the same: right |
| 4 | What training changes (head and LoRA) | (a), memory and kept knowledge: right |
| 5 | What "calibrated" means | (b), lower confidence on close plays: right |
| 6 | Whether the order of the options matters | (b), possibly different, so test every order: right |
| 7 | A fourth down in the guide's format | (b), the gold is nfl4th's best action: right |

**How Joseph read the tutorial best:**
- Define "reply" and every term at first use.
- Never use one word for two meanings; the word "half" confused him once.
- Never reuse step numbers across answers.
- Label every invented number.
- Give each table row and column a label that says what it counts.
- The letters A, B and C named actions in the Nimble runner's prompts, not Conditions.

## 7. Sources and figures checked

**The post:** Claude read it on 12 December, when LinkedIn showed it as 17 hours old. It describes a decision head of about 32 million parameters on a 4-billion-parameter model. It names its six steps CLEF, a name the post does not expand, and makes one pass with no text generation. It also covers calibration and points to Chapter 5 of a coming Manning book. The fetch could copy only short quotes, so we hold a close description, not the exact words.

**The Unsloth guide** is https://unsloth.ai/docs/basics/train-your-own-decision-model-with-unsloth. It uses rows of state, questions and gold answers, with three question types: choice, yes/no and score. The output is the answer and a probability per option.
- Its loading call is `FastDecisionModel.from_pretrained("unsloth/Qwen3.5-4B", max_seq_length=2048, load_in_4bit=True)`.
- It uses LoRA rank 16 and alpha 16, with `DecisionTrainer`, `build_dataset`, `split_holdout`, `calibrate`, `evaluate` and `predict`.
- It suggests 2 epochs and a head learning rate of 1e-4. Its code uses 2e-5 and its text says 2e-4, and nothing reconciles the two.
- In a quick trial, Qwen3.5-4B reached 76% in 10 minutes on an L4 card (60 steps). None of its tests is about sports.
- It says nothing on the head's size, the loss, the calibration method, sample weights, soft labels or option order.

**Claude read both on 12 December, 23:25 to 23:29 UTC (request 158):** the Colab notebook https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Qwen3_5_(4B)-Decision.ipynb and the Decision API page https://unsloth.ai/docs/models/decision-laya.md. Nothing was saved or run. Neither page changes the first direction.

*The notebook* (file last changed 7 October 2026, commit 59d5a1b8216e of unslothai/notebooks; licence LGPL-3.0):
- Its code uses a learning rate of 2e-4. So two of the three sources say 2e-4. It shows no separate rate for the head, so the guide's 1e-4 stays unexplained.
- Each step learns from 32 rows: batches of 8, added up 4 times. It warms up for 10 steps, then lowers the rate along a cosine curve. Weight decay is 0.01, LoRA dropout 0, seed 3407.
- 60 steps (about 1.7 epochs) gave 75 to 78% test accuracy: about 2 hours on a free T4 card, 12 minutes on an RTX PRO 6000. Two epochs (70 steps) gave 78% in 25 minutes on an A100. Nothing reconciles these with the guide's 10 minutes on an L4.
- The T4 trains in 32-bit numbers, because it lacks bfloat16 and Qwen3.5 fails in float16. Avoid the T4.
- `calibrate` runs on the held-out rows, the same rows that scored each epoch during training. It reports an `ece` of 0.02 to 0.06 after 60 steps. It does not name the method. `save_pretrained` saves the adapters, the head and the calibration.
- `split_holdout` draws rows at random, not by game. Our plays need a split that keeps each game in one group.
- `evaluate` reports accuracy only. Our score, points given up, needs `predict` on each play and our own scorer.
- A choice question lists its options per row, each with a description. So a play where punting is not allowed can offer two options.
- The saved notebook holds no outputs, so the format of the `gold` field stays unseen.
- The install cell takes Unsloth from its live GitHub branch, with no fixed version. It fixes torch 2.8.0, transformers 5.2.0 and trl 0.22.2. The model comes from `unsloth/Qwen3.5-4B`, not the Qwen repository the Tev1 run pinned. Pin both before a run.
- It answers none of the guide's gaps: head size, loss, calibration method, sample weights, soft labels and option order.

*The Decision API page* serves Laya, small ready-made decision models of 678 to 846 MB with 512 or 1,024 word pieces of context. They run on a processor through Unsloth Desktop, at `localhost:8888/v1/systemone`. The request format matches the notebook's and Jev's, so the thea-jev runner could call it. The page does not say a model trained in the notebook can be served this way. For this project it offers at most an untrained comparison row. It says to act on each option's probability, not on its `confidence`.

*A likely misreading in "The post" above:* the guide says Unsloth's head is "the same design as Cloudflare's Clef". The guide and the Decision API page both list Clef beside Jev and Laya as decision models. So CLEF most likely names a model and its head design, not six steps. Recheck the post. The guide's own benchmark also used LoRA rank 64 for one epoch, against rank 16 in its code. The notebook's link to `unsloth.ai/docs/models/decision-model-training` redirects to the same guide.

**Qwen3.5-4B's settings** at revision 851bf6e8, which the Tev1 run pinned: 248,320 word pieces, lists of 2,560 numbers and 32 layers. Its input and output tables are shared, and it stores its numbers in bfloat16.

**These sessions checked the figures below.** Their paths lie in the paper's repository, `~/projects/energy-efficient-ai-nfl-fourth-down-decisions/checkpoint7/nfl-fourth-down/`, main at aab8729.

| Figure | Value | Source |
|---|---|---|
| Coaches on the 449 test plays | coach action recorded on 415 (34 "no play"); nfl4th's best chosen on 326 of 415 | key.json in cases_200, cases_between and cases_extra |
| Points coaches' actions gave up against nfl4th's best, per play | 0.51 overall; close 0.39, between 0.53, clear 0.62; largest on play x118, 10.65 | same |
| When nfl4th's best was trying (158 plays) | coaches tried on 80, kicked on 41, punted on 37 | same |
| Claude Opus 5.5, Condition B, 200 plays: nfl4th's best chosen | 216 of 300 close-play replies (72.0%); 294 of 300 clear-play replies (98.0%) | results/all_replies.csv |
| Qwen3.5-9B writing a reply, 200 plays, reasoning on | 0.99 (Condition A), 0.73 (Condition B) | study log lines 858, 905, 1185 |
| The same, reasoning off | 1.67 (A), 0.74 (B) | same |
| The same, letter probabilities, no training | 2.95 (A), 0.58 (B) | paper_emc2/OTHER_STUDIES.md |
| Always trying for a first down, 200 plays | 2.57 | OTHER_STUDIES.md line 52 |
| Trees, 200 plays | 0.09 (A's inputs), 0.08 (B's inputs) | OTHER_STUDIES.md line 30 |
| Nimble and Tev1 time per decision | about 0.21 s; 0.10 to 0.14 s | OTHER_STUDIES.md line 54 |

The handoff of 11 December cites trees "without gap weights" at 0.12 and 0.17. Neither OTHER_STUDIES.md nor ml_baseline/README.md shows those figures, so do not cite them until someone finds a source.

## 8. Open items

1. **Request numbers:** the next is 160. Log every request in `pending_items_2026-11-17.md`, newest first, in the same turn.
2. **Next step:** plan the first run, with its expected cost. Claude read the Unsloth notebook and the Decision API page on 12 December (request 158); section 7 holds what they add. Joseph then paused the project to improve the workflow (request 159).
3. **Calibrating earlier seasons:** the win check could run on the published file's 2014 to 2024 win probabilities. Success chances exist only for 2025 and 2026. It waits on Joseph's decision.
4. **Claude did not commit the laptop runner.** rev02 came from a runner in the session scratchpad. That breaks Joseph's rule that committed scripts must rebuild every output. Recommend a small `calibration/run_local.py` in the next commit.
5. **The G: mount ends at each restart.** A line in `/etc/fstab` would keep it. Claude offered this, and Joseph's answer is pending.
6. **The writing skill:** 513 tests pass and 1 fails. Older pair 221 now draws a passive-voice flag on its accepted text. Ask Joseph whether to fix the checker or refresh the pair. Pairs 225 to 228 sit uncommitted in examples-local. Claude offered the rule "run every sum you state before you state it", and Joseph's answer is pending.

## 9. Lessons from this session

1. **Read the clock in the same command that writes a time.** Claude wrote eight times into the notes before reading the clock, and corrected each.
2. **Run a finished check twice where you can.** The laptop rerun exposed the pandas reading error. The two runs' win-check files differed by 1,159 bytes.
3. **Name a sample as a sample in every message that shows it.** The plot carried "MADE-UP DATA", yet Joseph took it for the result.
4. **A waiver covers one action.** The laptop waiver of request 147 covered one rerun only.
5. **Every handoff ends with its new-session prompt in a fenced text block** in the chat, so the app shows a copy button. Joseph had to ask for it again on 12 December; the memory `feedback-handoff-prompt-in-code-block` records it.
