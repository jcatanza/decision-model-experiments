# Where each main result comes from

This page traces every figure in the README's tables, and the main figure of each related check, back to the script, the inputs and the run that made it. Claude wrote it on 29 December 2026.

**"Rebuilt"** means that Claude ran the script again on 29 December 2026 from a fresh copy of this repository and the raw results, and compared every number with the published one. No language model ran and no graphics card was used. [How to rebuild](#how-to-rebuild) gives the commands.

**Raw results** are the run records, predictions, trained models and hosted models' replies. They are too large for this repository. RAW below stands for their folder. They are in a public archive on Zenodo, at [10.5281/zenodo.25788985](https://doi.org/10.5281/zenodo.25788985). Its `START_HERE.md` explains how to unpack and check them. [`raw_results_sha256.csv`](raw_results_sha256.csv) lists every file with its size and SHA-256 fingerprint, so that anyone can check a copy.

## Fourth downs

Points of win probability given up per play, on 651 plays. Lower is better.

| Result | Figure | Report | Made by | Predictions or numbers used | Rebuilt |
|---|---|---|---|---|---|
| Frozen 9B, one fitted layer | 0.150 | [Batch 4](batch4_report_decision_models_12-15-2026-rev01.md) | `fit_frozen_heads.py`, then `batch4_full_check.py` | `RAW/batch4/full_12-15-2026_031816UTC` and `RAW/batch4/heldout_alone_12-15-2026_053126UTC` | fitted again: same figure and same layer |
| Frozen 4B, one fitted layer | 0.177 | [Batch 3](batch3_report_decision_models_12-14-2026-rev01.md) | `compare_runs.py` | `RAW/batch3/full_12-14-2026_090419UTC/frozen_seed3407` to `3409` | identical |
| Unsloth's model, 3 seeds | 0.194 | [Batch 2](batch2_report_decision_models_12-14-2026-rev01.md) | `compare_runs.py` | `RAW/batch1/full_12-13-2026_091646UTC` and `RAW/batch2/full_12-14-2026_022641UTC/condB_seed3408`, `3409` | identical |
| Our own build, 3 seeds | 0.196 | [Batch 3](batch3_report_decision_models_12-14-2026-rev01.md) | `compare_runs.py` | `RAW/batch3/full_12-14-2026_090419UTC/letter_seed3407` to `3409` | identical |
| Unsloth's model, game state alone, 3 seeds | 0.249 | [Batch 2](batch2_report_decision_models_12-14-2026-rev01.md) | `compare_runs.py` | `RAW/batch2/full_12-14-2026_022641UTC/condA_seed3407` to `3409` | identical |
| Heuristic rules | 0.294 | [Batch 1](batch1_report_decision_models_12-13-2026-rev01.md) | `run_report.py` | none; the rules are in `scorer.py` | identical |
| The coaches' actions, 614 plays | 0.367 | [Batch 1](batch1_report_decision_models_12-13-2026-rev01.md) | `run_report.py` | none; the actions are in nflverse's play-by-play | identical |
| 4B, untrained | 1.615 | [Batch 3](batch3_report_decision_models_12-14-2026-rev01.md) | `compare_runs.py` | `RAW/batch3/full_12-14-2026_090419UTC/untrained` | identical |

The scripts are in `decision_model/`. "Identical" means that the new results file equals the original byte for byte.

## Poker

Exact match with the solver on 3,300 decisions. Every row comes from the [batch 5 report](batch5_report_decision_models_12-21-2026-rev01.md) and `batch5_report.py`, after `fit_poker_heads.py` for the fitted layer.

| Result | Figure | Predictions or replies used | Rebuilt |
|---|---|---|---|
| 4-bit LoRA, 3 seeds | 69.2% | `RAW/batch5/full_part1_12-15-2026_080458UTC` (seeds 3407 and 3408) and `RAW/batch5/full_part1_lora_4bit_seed3409_12-15-2026_130222UTC` | identical |
| 16-bit LoRA, 3 seeds | 68.5% | `RAW/batch5/full_part2_12-18-2026_102623UTC` | identical |
| Frozen 4B, one fitted layer | 67.8% | `RAW/batch5/full_part1_12-15-2026_080458UTC/head_only` | fitted again: 67.79% against 67.82% published, one decision fewer |
| Gemma 4 26B A4B | 65.0% | `RAW/batch5/large_model_full_12-18-2026/calls.jsonl` | identical |
| Qwen3.5 397B A17B | 56.8% | the same file | identical |
| rsLoRA, rank 64, 3 seeds | 52.6% | `RAW/batch5/full_part3_12-21-2026_083209UTC` | identical |
| Always the first listed move | 51.5% | none | identical |
| 4B, untrained | 31.1% | `RAW/batch5/full_part1_12-15-2026_080458UTC/head_only` | identical |
| Claude Opus 5.5, on 500 decisions | 68.4% | `RAW/batch5/large_model_opus_trial_12-18-2026` and `RAW/batch5/large_model_opus_400_12-18-2026` | identical |

## Related checks

| Result | Report | Made by | Data | Rebuilt |
|---|---|---|---|---|
| nfl4th said 47.6%, teams won 47.3% | [Calibration, 2014 to 2024](nfl4th_calibration_2014_2024_12-14-2026-rev02.md) | `calibration/run_local.py` | nflverse's play-by-play files | same row file and same report, apart from dates and timings |
| No rule beat always betting no | [Manifold](crowd_forecast_check_decision_models_12-20-2026-rev01.md) | `tools/crowd_forecast_check.py` | Manifold's two free files | all 3,299 values |
| Text added little beyond the price | [ForecastBench practice](forecastbench_practice_check_decision_models_12-21-2026-rev01.md) | `tools/forecastbench_practice_check.py` | ForecastBench's files | all 1,046 values, apart from the date and the seconds taken |

Values count as the same when they agree to nine digits.

**Fitting the small layers again changes some digits.** The layers for batches 4 and 5 are fitted on a laptop, and a second fit came out slightly different. One poker decision in 3,300 changed. In batch 4, the best layer's score for the 4B model, with plays read in groups of 8, moved from 0.155 to 0.153. The fitter also stopped with the same message as in December: its check against batch 3 misses the plan's limit, a miss that Joseph accepted at the time (request 309). With the saved layers in `RAW/laptop_fits`, all 2,869 values of batch 4's results and all 3,096 of batch 5's match the published files.

**Not rebuilt this time:** the two SPROUT checks, the PokerBench data check, and the energy and cost figures. Energy and cost were measured during the runs, so they can be read from the saved records but not measured again.

## Input files

Each script stops if an input's fingerprint is wrong.

| File | Where to get it | SHA-256 |
|---|---|---|
| `components_2025.csv` | [The earlier study](https://github.com/jcatanza/energy-efficient-ai-nfl-fourth-down-decisions/blob/main/checkpoint7/nfl-fourth-down/ml_baseline/components_2025.csv), which is public | `c7739a98f521f3c6dd4fd324470cf20214196d096bcb267694f7d106f402ee30` |
| `pbp2025.parquet`, `pre_computed_go_boost.rds` | nflverse; the fingerprints are in `calibration/nfl4th_calibration.py` | see that file |
| Fourth-down rows, with nfl4th's estimates | made by `make_rows.py` | `f1d0af31cc5df86cbd3214f43de508f5d41940718c8bb4b9690a88323509c95b` |
| Fourth-down rows, game state alone | made by `make_rows.py --condition A` | `c87e62a0d8964c0a8d9745ea3a30fb9815c420d2feaab50f30b08e9d9acf186b` |
| Poker rows | made by `poker_rows.py` from PokerBench's four training files | `30e07b483c7b67bbb50084746f802306e92a631f1ed92fee848812c4626f979f` |

The three rows files were made again from the inputs, and their fingerprints match.

**One gap:** the nflverse files used here are copies saved in November 2026. nflverse updates its files, so a new download may have a different fingerprint, and the scripts would then stop.

## Code versions

Each run folder's `versions.json` holds the fingerprints of the code it ran. The reports name the commit. Those are old commit numbers; [`old_commits_to_new.txt`](old_commits_to_new.txt) gives the new ones.

## How to rebuild

You need [uv](https://docs.astral.sh/uv/), R, the input files above in one folder (DATA) and the raw results (RAW). Leave out `--offline` the first time.

```bash
P="--with pandas --with numpy --with pyarrow --with matplotlib"
uvx --offline $P python -I decision_model/make_rows.py --data DATA --out OUT/rowsB
uvx --offline $P python -I decision_model/make_rows.py --data DATA --out OUT/rowsA --condition A
python3 -I decision_model/poker_rows.py --data POKERBENCH --out OUT/poker
uvx --offline $P python -I decision_model/run_report.py --data DATA --rows OUT/rowsB/rows_2025_condB.jsonl \
    --predictions RAW/batch1/full_12-13-2026_091646UTC/predictions.jsonl --out OUT/batch1
```

[`CLAUDE.md`](../CLAUDE.md) gives the commands for batches 2 to 5 in full: "Comparing runs", "Fitting batch 4's heads", "Checking batch 4's full run", "Fitting batch 5's head" and "Gathering batch 5's report". The related checks' commands are in their reports. On a 20-core laptop, set `OPENBLAS_NUM_THREADS=2` for the ForecastBench check: without it, the check had not finished after 8 minutes, and with it, it took 5.
