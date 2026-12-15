# Records

This folder holds the written records of the decision-model experiments: plans, reports, handoffs, session prompts, the state page and the request log. The data checks are here too, with their results files and plots. Each file keeps the name it had in the private notes repository thea-notes, where its history stays. The names matter, because the request log refers to files by name.

The request log, `requests_decision_models_12-13-2026-rev01.md`, indexes everything, newest first. Requests 114 to 162 came before it and sit in `requests_decision_models_114-162_12-15-2026-rev01.md`.

The state page, `state_decision_models_12-13-2026-rev01.md`, says where the project stands. The request log and the state page here are copies made on 15 December 2026, and they are not live yet. The live ones stay in the private notes repository thea-notes until Claude re-copies them here. Until then, log with the command that the state page in thea-notes names, so that no two requests get the same number. Once these copies are live, the command `python3 -I tools/log_request.py`, run from the repository root, adds entries to the request log and updates the state page.

The Colab run records stay in Google Drive, one folder per batch, under `decision-model-experiments/batchN`.
