# Records

This folder holds the written records of the decision-model experiments: plans, reports and data checks, with their results files and plots. Each file keeps its original name, because other files refer to it by name.

Start with [`decision_history.md`](decision_history.md): what was decided, why, and what changed. The project's own logs are in [`log/`](log/), with each removed passage marked. Where a file here mentions a request by number, it means an entry in those logs. Requests 1 to 113 belong to an earlier study and are not here.

Two pages help a reader check the work: [`results_trace.md`](results_trace.md) traces each main result to its script, inputs and run, and [`limits.md`](limits.md) says what the project cannot show.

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

This repository was published again on a cleaned history. The working logs in `log/` were added back afterwards, with private passages removed. Commit hashes written in the reports before that are old ones; `old_commits_to_new.txt` gives the new hash of each. Pull request numbers in the reports refer to the earlier repository, which is private.
