# CLAUDE.md

Guidance for Claude Code in this repository. Joseph Catanzarite owns it, and Claude works on it as his research partner.

## What the repository holds

Experiments with trained decision models on NFL fourth downs. A decision model reads a game state and gives a probability to each action. The actions are trying for a first down, a field goal attempt and a punt. nfl4th (release 1.0.7) is the reference. Its best action is the gold answer. A choice's score is the win probability it gives up against that best action, in percentage points.

## Start of a session

1. The project's memory index loads by itself. Its first line names the state file in the notes folder; read that file first.
2. Log each of Joseph's requests in the same turn, with the log command that the state file names.

## Commands, from the repository root

- **Tests:** `uvx --offline --with pandas --with numpy --with matplotlib --with torch python -I -m unittest discover -s tests`. Without torch, batch 3's tests on a tiny made-up network skip. Run them a second time with `--with 'pandas<3'` in place of `--with pandas`. Colab has pandas 2.2.3; offline, that second run gets the newest cached 2.x version, 2.3.2.
- **The calibration notebook:** `python3 -I calibration/build_notebook.py` rebuilds it. Edit the module and the builder, never the notebook.
- **The decision-model rows:** `uvx --offline --with pandas --with numpy --with pyarrow python -I decision_model/make_rows.py --out runs/batch1` writes the rows file and its summary. Add `--condition A` for Condition A's rows (the game state alone), as in `--out runs/batch2 --condition A`.
- **The decision-model notebooks:** `python3 -I decision_model/build_notebook.py --rows-sha256 <the rows file's SHA-256>` rebuilds both. Batch 2's: `python3 -I decision_model/build_notebook_batch2.py --rows-sha256-a <hex> --rows-sha256-b <hex>`. Batch 3's, our own build with no Unsloth code: `python3 -I decision_model/build_notebook_batch3.py --rows-sha256 <Condition B's hex>`. Edit the modules and the builders, never the notebooks.
- **Scoring a run:** `uvx --offline --with pandas --with numpy --with pyarrow python -I decision_model/scorer.py --predictions <predictions.jsonl> --rows <rows file> --out <folder>`.
- **A run's report:** `uvx --offline --with pandas --with numpy --with pyarrow --with matplotlib python -I decision_model/run_report.py --predictions <predictions.jsonl> --rows <rows file> --out <folder>` writes paired differences with ranges from redrawing whole games, the biggest misses and a calibration plot.
- **Comparing runs:** `uvx --offline --with pandas --with numpy --with pyarrow --with matplotlib python -I decision_model/compare_runs.py --run condA_seed3407=<predictions.jsonl> ... --rows-a <rows file> --rows-b <rows file> --out <folder>` gives each condition's mean over its seeds, Condition A minus Condition B with ranges, each condition against the rules and the coaches, and two plots. For batch 3, pass `--run untrained=...`, `letter_seedN=...`, `frozen_seedN=...` and `unsloth_seedN=...` (Unsloth's Condition B runs) with `--rows-b` alone; it compares the designs the same way.
- **Checks before a commit:** `python3 -I tools/precheck.py`, with `CONFIDENTIAL_NAMES_FILE` set to the path in the state file. Then run `/code-review high` on the diff.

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
