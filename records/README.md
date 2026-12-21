# Records

This folder holds the written records of the decision-model experiments: plans, reports, handoffs, session prompts, the state page and the request log. The data checks are here too, with their results files and plots. Each file keeps the name it had in the private notes repository, where its history stays. The names matter, because the request log refers to files by name.

The request log, `requests_decision_models_12-13-2026-rev01.md`, indexes everything, newest first. Requests 114 to 162 came before it and sit in `requests_decision_models_114-162_12-15-2026-rev01.md`.

The state page, `state_decision_models_12-13-2026-rev01.md`, says where the project stands. Since 15 December 2026 the request log and the state page live here, and their history before that stays in the private notes repository. The command `python3 -I tools/log_request.py`, run from the main checkout's root, adds entries to the request log and updates the state page. The main checkout's copies are the live ones: they gather entries as uncommitted changes until a pull request commits them, so a branch may hold older copies.

Each batch of model runs has a report:

| Batch | Report | What it asks |
|---|---|---|
| 1 | `batch1_report_decision_models_12-13-2026-rev01.md` | How well does Unsloth's decision model choose on the fourth downs of 2025? |
| 2 | `batch2_report_decision_models_12-14-2026-rev01.md` | How much of the model's lead comes from nfl4th's numbers? |
| 3 | `batch3_report_decision_models_12-14-2026-rev01.md` | Does our own build match Unsloth's decision model? |
| 4 | `batch4_report_decision_models_12-15-2026-rev01.md` | What does the frozen model know, at three sizes, eight layers and two conditions? |
| 5 | `batch5_report_decision_models_12-21-2026-rev01.md` | Which of four training methods makes the best decision model for poker? |

The next study asks whether a small trained model can bet better than simple rules on real events. Its data is ForecastBench, a public contest on forecasting:

| File | What it is |
|---|---|
| `forecastbench_test_design_decision_models_12-21-2026-rev01.md` | The approved design, unchanged since the approval |
| `forecastbench_practice_check_decision_models_12-21-2026-rev01.md` | The first step: does a question's text help a simple rule beat the crowd's price? |

The Colab run records stay in Google Drive, one folder per batch, under `decision-model-experiments/batchN`.
