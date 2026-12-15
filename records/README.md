# Records

This folder holds the written records of the decision-model experiments: plans, reports, handoffs, session prompts, the state page and the request log. The data checks are here too, with their results files and plots. Each file keeps the name it had in the private notes repository, where its history stays. The names matter, because the request log refers to files by name.

The request log, `requests_decision_models_12-13-2026-rev01.md`, indexes everything, newest first. Requests 114 to 162 came before it and sit in `requests_decision_models_114-162_12-15-2026-rev01.md`.

The state page, `state_decision_models_12-13-2026-rev01.md`, says where the project stands. Since 15 December 2026 the request log and the state page live here, and their history before that stays in the private notes repository. The command `python3 -I tools/log_request.py`, run from the main checkout's root, adds entries to the request log and updates the state page. The main checkout's copies are the live ones: they gather entries as uncommitted changes until a pull request commits them, so a branch may hold older copies.

The Colab run records stay in Google Drive, one folder per batch, under `decision-model-experiments/batchN`.
