# Handoff: decision models, after the first session

**Superseded on 12 December 2026, 23:18 UTC, by `handoff_decision_models_12-12-2026-rev02.md`. Read that file instead.**

Written 12 December 2026, 09:46 UTC, for a new Claude Code chat. Author: Joseph Catanzarite, with Claude as research partner. It holds private paths: keep it in the notes folder and out of any public repository.

Read `handoff_decision_models_12-11-2026-rev01.md` first: it holds the baseline, the lessons on method and the working rules. This file adds what the first session decided and where the tutorial stands. The newest UPDATE lines in `pending_items_2026-11-17.md` (requests 114 to 127) hold the details.

## 1. Joseph's answers to the handoff's first questions

1. **Repository:** private https://github.com/jcatanza/decision-model-experiments, created empty on 12 December at 07:39 UTC. Local clone: `~/projects/decision-model-experiments` (12 December, request 135; Joseph's empty folder `decision-model-study` renamed to it; no commits yet). The section-10 memories, the project memory and the laptop-hardware memory were copied on 12 December into `~/.claude/projects/-home-<user>-projects-decision-model-experiments/memory/`; the confidential-names memory was not copied (its path is in the copied pre-commit memory).
2. **Budget:** 200 Colab compute units (20 USD) and 5 USD of OpenRouter calls for the first direction. State each run's expected cost before it starts, and stop and ask before any run would pass the cap.
3. **Hardware:** Colab only. The laptop (HP Spectre x360 16, 16 GB, no NVIDIA card, WSL capped at 12 GB) edits code and runs the tests that call no model. That reading was stated to Joseph and not corrected.
4. **First direction:** implement the methods of Lan Chu's LinkedIn post, https://lnkd.in/p/grJWhUX6: Unsloth's decision model, a head of Cloudflare's Clef design on Qwen3.5-4B, trained with LoRA. Joseph declined the handoff's direction 1. He asked for a Socratic tutorial before any building.
5. **Reference:** nfl4th stays the reference (Joseph, 12 December 12:43 UTC, "Yes, keep nfl4th"); its best action is the gold answer for training, and coaches become a comparison row. What check could go beyond nfl4th: asked, not yet answered.

## 2. What the sources say (read 12 December)

- **The post** (shown as 17 hours old on 12 December): a decision head of about 32 million parameters on a 4-billion-parameter model; six steps it calls CLEF; one pass and no text generation; calibration; Chapter 5 of a coming Manning book. The fetch could copy only short quotes, so we hold a close description, not the exact words. The 32 million and the six steps appear in the post only.
- **The Unsloth guide**, https://unsloth.ai/docs/basics/train-your-own-decision-model-with-unsloth: rows of state, questions and gold; question types choice, yes/no and score; output is the answer and a probability per option; `FastDecisionModel.from_pretrained("unsloth/Qwen3.5-4B", max_seq_length=2048, load_in_4bit=True)`; LoRA rank 16, alpha 16; `DecisionTrainer`; `build_dataset`, `split_holdout`, `calibrate`, `evaluate`, `predict`; 2 epochs suggested; head learning rate 1e-4. Its code uses a learning rate of 2e-5 and its text says 2e-4, unreconciled. Quick trial: Qwen3.5-4B reached 76% in 10 minutes on an L4 (60 steps). Its tests are general text classification, none on sports. Its server answers Decision API requests named laya, default or jev-latest. It says nothing on the head's size, the loss, the calibration method, sample weights or soft labels, or option order.
- **Not yet read:** the Colab notebook https://colab.research.google.com/github/unslothai/notebooks/blob/main/nb/Qwen3_5_(4B)-Decision.ipynb and the Decision API page https://unsloth.ai/docs/models/decision-laya.md.
- **Qwen3.5-4B's settings** at the Tev1 run's pinned revision 851bf6e8: 248,320 word pieces in the vocabulary, lists of 2,560 numbers, 32 layers, input and output tables tied (shared), bfloat16.

## 3. The Socratic tutorial: seven steps, one question each

| Step | Topic | State |
|---|---|---|
| 1 | What a decision model must hand back | Joseph answered (c), three numbers: right |
| 2 | Where the scores come from | He answered (d); the answer is (b). Passage [1] closed after four versions |
| 3 | From scores to probabilities (softmax) | (b), they stay the same: right |
| 4 | What training changes (head and LoRA) | (a), memory and kept knowledge: right |
| 5 | What "calibrated" means | (b), lower on close plays: right (second chat) |
| 6 | Whether the order of the options matters | (b), possibly different, test every order: right (second chat) |
| 7 | A fourth down in the guide's format | (b), gold is nfl4th's best action: right (second chat). TUTORIAL DONE 12 Dec 12:29 UTC |

**Step 5 as asked:** "How should a calibrated decision model's confidence compare on close and clear plays? (a) the same on both, (b) lower on close plays than on clear plays, (c) always 1.00, or (d) high only when it chooses to punt." The answer is (b).

**Material for step 6:** the guide is silent on order, so test every order. Earlier evidence: in Condition A, Qwen3.5-4B chose the same action in every order on 51 of 300 plays and Tev1 4B on 217; in the Tev1 run, 288 of 9,024 prompts had tied letters, and every tie went to the action listed first.

**Material for step 7:** state is the game state; one question of type choice with criteria try, field goal and punt (punt only on plays more than 30 yards from the goal line); gold is nfl4th's best action; 3,355 plays of 2025; state the circularity caveat.

**Side questions already answered:** encoding against decoding; who decides whether a model writes words (the program that runs it); the 248,320 probabilities and when they are computed; a row of the output table is a word piece's starting encoding; the best Claude setting (keep Claude Opus 5.5 at extra-high); no skill switches models per turn.

**How Joseph read this tutorial best:** define "reply" and every term at first use; never use one word for two meanings [removed: at the author's request]; never reuse step numbers across answers; label every invented number; give each table row and column a label that says what it is; the letters A, B and C named actions in the Nimble runner's prompts, not Conditions.

## 4. Figures checked this session, with sources

| Figure | Value | Source |
|---|---|---|
| Qwen3.5-9B on the 200 plays, writing a reply with reasoning on | 0.99 (Condition A), 0.73 (Condition B) | study log lines 858, 905, 1185; older system B = Condition A and system C = Condition B, per SUPPLEMENT.md |
| The same, reasoning off | 1.67 (A), 0.74 (B) | same |
| The same, letter probabilities, no training | 2.95 (A), 0.58 (B) | OTHER_STUDIES.md |
| Always trying for a first down, 200 plays | 2.57 | OTHER_STUDIES.md line 52 |
| Trees, 200 plays | 0.09 (A's inputs), 0.08 (B's inputs) | OTHER_STUDIES.md line 30 |
| Mean output tokens per reply, Condition B, 200 plays | Gemma 4 26B A4B 1,075.5 (995.2 reasoning); Claude Opus 5.5 361.4 (209.6); Ministral 8B 94.6 | results/all_replies.csv, condition 'components' |
| Ministral 8B replies ending at the end mark, Condition B, 200 plays | all 2,412; output limit 1,500 | all_replies.csv; SUPPLEMENT.md line 30 |
| Nimble and Tev1 time per decision | about 0.21 s; 0.10 to 0.14 s | OTHER_STUDIES.md line 54 |

All paths are in the paper's repository, `~/projects/energy-efficient-ai-nfl-fourth-down-decisions/checkpoint7/nfl-fourth-down/`, main at aab8729.

## 5. Open items

1. The next request number is 155 (updated 12 Dec 23:14 UTC, second chat; request 132 asked why not calibrate win probabilities too: answer, calibrate both; request 128 resumed the tutorial, which is now done). Log every request in `pending_items_2026-11-17.md`.
2. The writing skill's tests: 511 pass and 1 fails. Older pair 221 now draws a passive-voice flag on its accepted text. Ask Joseph whether to fix the checker or refresh the pair; the skill says ask first. Pairs 225 to 227 sit in examples-local and are not committed.
3. The handoff's question 5 (the reference): FIRST HALF DECIDED 12 Dec 12:43 UTC, request 131, Joseph 'Yes, keep nfl4th': nfl4th stays the reference, its best action is the gold answer, and coaches become a comparison row in every results table. SECOND HALF (what check could go beyond nfl4th) asked 12:43 UTC, waiting. Request 129 (12:36 UTC) asked whether to train on the coach's action instead: answered no, keep nfl4th's best as the gold answer and add coaches as a comparison row. Coaches gave up 0.51 points per play by nfl4th on the 415 of 449 plays with a recorded coach action (34 'no play'); details in the pending list.
4. Read the guide's notebook and Decision API page before any building.
5. Check beyond nfl4th (request 133, 12 Dec 12:54 UTC, 'Yes, check both'): calibrate nfl4th's success probabilities and its win probabilities against real results, on seasons before 2026. Inventory (12:55 UTC): win probabilities per action for 2014 to 2026 in the published file (no success probabilities there); success probabilities only for 2025 and 2026 (components files); play-by-play outcomes for 2014 to 2026. Plan: both checks on 2025 first, on Colab. Details in the pending list.
6. Local clone: DONE 12 Dec 13:00 UTC (request 135): `decision-model-study` renamed to `decision-model-experiments`, the private repository cloned into it (empty, no commits), memories copied (section 5 item 1 above).
7. Rule (request 134, 12 Dec 12:56 UTC, Joseph 'as before, hold back the 2026 results for evaluation'): 2026 plays and results stay the held-out evaluation set; no training, tuning or nfl4th calibration check uses them.
8. The 2025 calibration notebook (requests 136, 140 to 142): COMMITTED AND PUSHED to the private repo, main at 0d86bd0 (c495437 the check, after /code-review high with 5 fixes; 0d86bd0 the explanatory report and calibration plots, after /code-review high with 5 fixes and 1 finding that cannot occur). 28 tests pass. The run saves to MyDrive/decision-model-experiments/calibration_2025: an HTML report with the plots inside, a Markdown copy, two PNG plots and the row CSVs. RUN 12 Dec 21:47 UTC by Joseph on Colab (32 s, about $0.0001; Colab has Rscript). Report rev01 in MyDrive/decision-model-experiments/calibration_2025. Result: no clear overall bias in any of the three checks (first down +3.4 points, range -0.7 to +7.4; field goal +1.6, -0.6 to +3.7; win +0.3, -0.7 to +1.3). Request 146 to 147: plays scale and 'too few games' (under 5 games) committed as 4bf397e and pushed; rerun ON THE LAPTOP (one-time waiver of 'Colab only') as rev02 in the repo's ignored calibration_2025/ folder; every report number matches the Colab run. Colab's pandas 2.x read some win probabilities one unit in the last place off; exact-reader fix committed as e80b982 and pushed (main e80b982). rev01 (Colab) and rev02 (laptop) now sit together in MyDrive/decision-model-experiments/calibration_2025, moved 12 Dec 23:11 UTC through Google Drive for desktop (G:, mounted at /mnt/g in WSL; see memory reference-google-drive-desktop-2026-12-12). The uploaded folder data/calibration_2025 and Claude's pointer note were deleted 12 Dec 23:14 UTC on Joseph's go. Full numbers in the pending list.
9. Passage [4] CLOSED 12 Dec 21:17 UTC ('accept 4'): pair 228 added (examples-local, not committed). Skill tests 513 pass, 1 fails (older pair 221; ask Joseph whether to fix the checker or refresh the pair). Pairs 225 to 228 are not committed. Offered: a rule to run every stated sum before stating it. Next request number 140.
