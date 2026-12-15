# CLAUDE.md

Guidance for Claude Code in this repository. Joseph Catanzarite owns it, and Claude works on it as his research partner.

## What the repository holds

Experiments with trained decision models on NFL fourth downs. A decision model reads a game state and gives a probability to each action. The actions are trying for a first down, a field goal attempt and a punt. nfl4th (release 1.0.7) is the reference. Its best action is the gold answer. A choice's score is the win probability it gives up against that best action, in percentage points.

## Start of a session

1. The project's memory index loads by itself. Its first line names the live state file, `records/state_decision_models_12-13-2026-rev01.md` in the main checkout; read that file first.
2. Log each of Joseph's requests in the same turn, with the log command under Records below.

## Commands, from the repository root

- **Tests:** `uvx --offline --with pandas --with numpy --with matplotlib --with torch python -I -m unittest discover -s tests`. Without torch, the tests of batches 3 and 4 on tiny made-up networks, and of batch 4's fitter, skip. Without transformers, the tests of batch 4's 32-bit proof reading on a tiny made-up Qwen3.5 network skip; run the command once more with `--with transformers` added (uv's cache holds it, so nothing downloads). Run them a second time with `--with 'pandas<3'` in place of `--with pandas`. Colab has pandas 2.2.3; offline, that second run gets the newest cached 2.x version, 2.3.2.
- **The calibration notebook:** `python3 -I calibration/build_notebook.py` rebuilds it. Edit the module and the builder, never the notebook.
- **The decision-model rows:** `uvx --offline --with pandas --with numpy --with pyarrow python -I decision_model/make_rows.py --out runs/batch1` writes the rows file and its summary. Add `--condition A` for Condition A's rows (the game state alone), as in `--out runs/batch2 --condition A`.
- **The decision-model notebooks:** `python3 -I decision_model/build_notebook.py --rows-sha256 <the rows file's SHA-256>` rebuilds both. Batch 2's: `python3 -I decision_model/build_notebook_batch2.py --rows-sha256-a <hex> --rows-sha256-b <hex>`. Batch 3's, our own build with no Unsloth code: `python3 -I decision_model/build_notebook_batch3.py --rows-sha256 <Condition B's hex>`. Batch 4's, which record the frozen model's numbers at eight layers for Qwen3.5 at 0.8, 4 and 9 billion weights in both conditions and train nothing: `python3 -I decision_model/build_notebook_batch4.py --rows-sha256-a <hex> --rows-sha256-b <hex>`; the recording code is `decision_model/layer_record.py`. The trial alone first loads the 0.8B model in float32 and reads Condition B's first 8 plays in one batch and each alone, the 32-bit proof reading; above 0.01 logits it stops the run. Each run checks the batch's cap of 9 compute units before every phase and every forward pass, and stops at the first check that finds the batch at the cap; a phase under way, such as a download, ends first; after the trial, rebuild with `--units-spent-before <the trial's compute units>` so the full run counts them. Add `--mode heldout_alone --units-spent-before 5.63` to write only the third notebook, which reads the 651 held-out plays each alone, as batch 3 read them; without `--mode`, the command writes the trial and full notebooks. Edit the modules and the builders, never the notebooks.
- **Fitting batch 4's heads on the laptop:** `uvx --offline --with pandas --with numpy --with pyarrow --with matplotlib --with torch --with codecarbon==3.3.3 python -I decision_model/fit_frozen_heads.py --run <run folder> --rows-a <rows file> --rows-b <rows file> --out <folder>` fits one head per model, condition and layer from the saved numbers (no model runs), picks each head's strength and each model and condition's best layer by the 5-fold cross-check within the training games (seed 3407), scores every head on the held-out plays, and writes `comparison.json`, `points_by_layer.png` and `cost_against_quality.png`. `--features-pt <batch 3's untrained/features.pt> --rows-b <rows file>` in place of `--run` fits batch 3's one-layer numbers, to check the reproduction of batch 3's 0.177 points per play. A run's own head on the 4B model's last layer in Condition B gets the same check; on the 651 held-out plays, a miss by more than 0.005 exits with status 1.
- **Scoring a run:** `uvx --offline --with pandas --with numpy --with pyarrow python -I decision_model/scorer.py --predictions <predictions.jsonl> --rows <rows file> --out <folder>`.
- **A run's report:** `uvx --offline --with pandas --with numpy --with pyarrow --with matplotlib python -I decision_model/run_report.py --predictions <predictions.jsonl> --rows <rows file> --out <folder>` writes paired differences with ranges from redrawing whole games, the biggest misses and a calibration plot.
- **Comparing runs:** `uvx --offline --with pandas --with numpy --with pyarrow --with matplotlib python -I decision_model/compare_runs.py --run condA_seed3407=<predictions.jsonl> ... --rows-a <rows file> --rows-b <rows file> --out <folder>` gives each condition's mean over its seeds, Condition A minus Condition B with ranges, each condition against the rules and the coaches, and two plots. For batch 3, pass `--run untrained=...`, `letter_seedN=...`, `frozen_seedN=...` and `unsloth_seedN=...` (Unsloth's Condition B runs) with `--rows-b` alone; it compares the designs the same way.
- **Checks before a commit:** `python3 -I tools/precheck.py`, with `CONFIDENTIAL_NAMES_FILE` set to the path in the live state file. Then run `/code-review high` on the diff.

## Records

- `records/` holds the project's plans, reports, handoffs, session prompts, data checks, request log and state page, flat, under their original file names. `records/README.md` says what is where.
- **The live request log and state page** are `records/requests_decision_models_12-13-2026-rev01.md` and `records/state_decision_models_12-13-2026-rev01.md` in the main checkout, live there since 15 December 2026. They gather entries as uncommitted changes until a pull request commits copies of them, so main and every branch may hold older copies. Edit them only in the main checkout. To commit them, copy both into a worktree on a new branch from main, and open a pull request from there.
- **Pulling main into the main checkout.** When the pulled commits change these two files, `git pull` stops and changes nothing. Never stash, reset or check out the two files without a copy. First copy both to a folder outside git. Then run `git checkout --` on the two files, then `git pull --ff-only`, and copy both files back. `git diff records/` should then show only what was logged since the last commit.
- **The log command:** `python3 -I tools/log_request.py new -`, from the main checkout's root, with the text on standard input. The script writes the `records/` folder beside itself, so run in a worktree it would write that worktree's old copies. The environment variables `DM_REQUESTS` and `DM_STATE` override those two paths.

## Rules

- Data stays out of git. Each input file must match its recorded SHA-256 fingerprint.
- No committed file, commit message or pull request may hold a home-directory path or a confidential name.
- No training, tuning or check uses the 2026 plays. They are the held-out test set.
- Model runs happen on Colab first. OpenRouter and Hugging Face may serve models that Colab cannot reach. The laptop edits code and runs tests that call no model.
- Commit messages end with `Co-Authored-By: Claude <noreply@anthropic.com>`, with no model name.
- Ask Joseph before any download. Pin each model's revision, refuse a download that holds a Python file, and record each file's SHA-256.
- Use the study's words: "trying for a first down", never "going for it"; "Condition A" to "Condition E", never "Test A". "Test" means a statistical test only. Say "bootstrap samples", "invalid replies", "heuristic rules" and "game state".

## Workflow, adopted on 13 December 2026

- Hand any task longer than a few minutes to a background helper with its own files or worktree. Verify its claims before reporting them.
- Once every check passes, commit, push to a branch and open a pull request without asking, then report it. Merging to main still needs Joseph's yes.
- Write Colab notebooks straight into Joseph's Drive folder. Each notebook saves its results and a finished-marker file there, and its last cell releases the runtime. State each run's expected cost before it starts.
