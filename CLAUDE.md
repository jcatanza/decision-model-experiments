# CLAUDE.md

Guidance for Claude Code in this repository. Joseph Catanzarite owns it, and Claude works on it as his research partner.

## What the repository holds

Experiments with trained decision models on NFL fourth downs. A decision model reads a game state and gives a probability to each action. The actions are trying for a first down, a field goal attempt and a punt. nfl4th (release 1.0.7) is the reference. Its best action is the gold answer. A choice's score is the win probability it gives up against that best action, in percentage points.

## Start of a session

1. The project's memory index loads by itself. Its first line names the live state file; read that file first.
2. Log each of Joseph's requests in the same turn, with the log command that the live state file names.

## Commands, from the repository root

- **Tests:** `uvx --offline --with pandas --with numpy --with matplotlib --with torch python -I -m unittest discover -s tests`. Without torch, the tests of batches 3 and 4 on tiny made-up networks, and of batch 4's fitter, skip. Without transformers, the tests of batch 4's 32-bit proof reading on a tiny made-up Qwen3.5 network skip; run the command once more with `--with transformers` added (uv's cache holds it, so nothing downloads). Run them a second time with `--with 'pandas<3'` in place of `--with pandas`. Colab has pandas 2.2.3; offline, that second run gets the newest cached 2.x version, 2.3.2.
- **The calibration notebook:** `python3 -I calibration/build_notebook.py` rebuilds it. Edit the module and the builder, never the notebook.
- **The decision-model rows:** `uvx --offline --with pandas --with numpy --with pyarrow python -I decision_model/make_rows.py --out runs/batch1` writes the rows file and its summary. Add `--condition A` for Condition A's rows (the game state alone), as in `--out runs/batch2 --condition A`.
- **The decision-model notebooks:** `python3 -I decision_model/build_notebook.py --rows-sha256 <the rows file's SHA-256>` rebuilds both. Batch 2's: `python3 -I decision_model/build_notebook_batch2.py --rows-sha256-a <hex> --rows-sha256-b <hex>`. Batch 3's, our own build with no Unsloth code: `python3 -I decision_model/build_notebook_batch3.py --rows-sha256 <Condition B's hex>`. Batch 4's, which record the frozen model's numbers at eight layers for Qwen3.5 at 0.8, 4 and 9 billion weights in both conditions and train nothing: `python3 -I decision_model/build_notebook_batch4.py --rows-sha256-a <hex> --rows-sha256-b <hex>`; the recording code is `decision_model/layer_record.py`. The trial alone first loads the 0.8B model in float32 and reads Condition B's first 8 plays in one batch and each alone, the 32-bit proof reading; above 0.01 logits it stops the run. Each run checks the batch's cap of 9 compute units before every phase and every forward pass, and stops at the first check that finds the batch at the cap; a phase under way, such as a download, ends first; after the trial, rebuild with `--units-spent-before <the trial's compute units>` so the full run counts them. Edit the modules and the builders, never the notebooks.
- **Fitting batch 4's heads on the laptop:** `uvx --offline --with pandas --with numpy --with pyarrow --with matplotlib --with torch --with codecarbon==3.3.3 python -I decision_model/fit_frozen_heads.py --run <run folder> --rows-a <rows file> --rows-b <rows file> --out <folder>` fits one head per model, condition and layer from the saved numbers (no model runs), picks each head's strength and each model and condition's best layer by the 5-fold cross-check within the training games (seed 3407), scores every head on the held-out plays, and writes `comparison.json`, `points_by_layer.png` and `cost_against_quality.png`. `--features-pt <batch 3's untrained/features.pt> --rows-b <rows file>` in place of `--run` fits batch 3's one-layer numbers, to check the reproduction of batch 3's 0.177 points per play. A run's own head on the 4B model's last layer in Condition B gets the same check; on the 651 held-out plays, a miss by more than 0.005 exits with status 1.
- **Batch 5's PokerBench rows:** `python3 -I decision_model/poker_rows.py --data <the folder of PokerBench's four training files> --out runs/batch5` checks each file against its SHA-256, pairs each prompt with its moves-file row by content (never by row number), drops the 101 pre-flop prompts that appear twice with different answers (202 rows), draws 5,440 training, 200 trial and 3,300 validation rows with seed 3407, and stops if any prompt shows a card not yet dealt. It never reads PokerBench's evaluation files. Set `POKERBENCH_DIR` and `POKERBENCH_ROWS` to run the tests that check the real rows file against the real files.
- **Batch 5's notebooks:** `python3 -I decision_model/build_notebook_batch5.py --rows-sha256 <hex> [--part 1|2|3] [--group-size 8|4] [--units-spent-before <units>]` writes the trial and one part of the full run. The trial measures every prompt's word pieces with the real tokenizer and each LoRA method's card peak, and writes its advice to `batch_metrics.json` as "group size advice": 8, 4, or none (then ask Joseph). Rebuild the full run with that `--group-size`, and with `--units-spent-before` set to the units the trial and the earlier parts spent, before each part. The batch's cap is 40 compute units, checked before every phase and every forward pass of training, recording and scoring (the reading checks' few passes run inside their phase unchecked). The shared code is `decision_model/poker_build.py`; the reading checks, their limits and the trial's float32 proof reading are batch 4's, in `decision_model/layer_record.py`.
- **Scoring a run:** `uvx --offline --with pandas --with numpy --with pyarrow python -I decision_model/scorer.py --predictions <predictions.jsonl> --rows <rows file> --out <folder>`.
- **A run's report:** `uvx --offline --with pandas --with numpy --with pyarrow --with matplotlib python -I decision_model/run_report.py --predictions <predictions.jsonl> --rows <rows file> --out <folder>` writes paired differences with ranges from redrawing whole games, the biggest misses and a calibration plot.
- **Comparing runs:** `uvx --offline --with pandas --with numpy --with pyarrow --with matplotlib python -I decision_model/compare_runs.py --run condA_seed3407=<predictions.jsonl> ... --rows-a <rows file> --rows-b <rows file> --out <folder>` gives each condition's mean over its seeds, Condition A minus Condition B with ranges, each condition against the rules and the coaches, and two plots. For batch 3, pass `--run untrained=...`, `letter_seedN=...`, `frozen_seedN=...` and `unsloth_seedN=...` (Unsloth's Condition B runs) with `--rows-b` alone; it compares the designs the same way.
- **Checks before a commit:** `python3 -I tools/precheck.py`, with `CONFIDENTIAL_NAMES_FILE` set to the path in the live state file. Then run `/code-review high` on the diff.

## Records

- `records/` holds the project's plans, reports, handoffs, session prompts, data checks, request log and state page, flat, under their original file names. `records/README.md` says what is where.
- **The log command, once the copies are live:** `python3 -I tools/log_request.py new -`, from the repository root, with the text on standard input. It writes the request log and the state page in `records/`; the environment variables `DM_REQUESTS` and `DM_STATE` override those two paths.
- **Not live yet.** The request log and the state page in `records/` are copies made on 15 December 2026, and they fall behind. The live ones stay in the notes folder; the memory index names that state page (step 1 above). Until Claude re-copies them, log each request with the command that the notes-folder state page names. The log command above would write to the old copies, and two requests could then get the same number. After Joseph merges pull request 9, Claude re-copies both files into `records/` and redoes the state page's path edits, as commit 57f7e5e made them. Claude then points the memory index at the copies and deletes this item.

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
