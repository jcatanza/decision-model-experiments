# Decision-model experiments

Can a small open-weights language model learn to make good decisions, cheaply? This repository trains and scores **decision models**: models that read a situation and give a probability to each allowed action, instead of writing a reply.

The work covers two kinds of decision, NFL fourth downs and poker. Most of it uses Qwen3.5-4B, a language model with about 4 billion weights, trained on a single Colab graphics card.

```mermaid
flowchart LR
    A["Situation in words<br/>4th and 2, own 45, tied"] --> B["Small language model<br/>Qwen3.5-4B"]
    B --> C["Probability for each action<br/>try for a first down, field goal, punt"]
    C --> D["Likeliest action"]
    D --> E["Score against a reference<br/>nfl4th or a poker solver"]
```

## Main findings

1. **Training a small model works.** On fourth downs, the trained 4B models that read nfl4th's two success estimates gave up less win probability than simple heuristic rules, and less than the coaches' own choices.
2. **The cheapest method nearly matches the best.** One small layer fitted on the unchanged model did as well as LoRA (low-rank adaptation, which trains small added tables of weights) on fourth downs. On poker it trailed LoRA by 1.4 points.
3. **A trained 4B model can beat much larger models that we did not train.** On 3,300 poker decisions it led Gemma 4 26B A4B by 4.2 points and Qwen3.5 397B A17B by 12.5. On 500 of them, it could not be separated from Claude Opus 5.5.
4. **The trained poker models score well overall but have barely learned when to bet.** On the 1,100 decisions where checking is free, the solver bets on 28%. The 4-bit and 16-bit LoRA models bet on at most 6%, and match the solver about as often as a rule that always checks.

### Fourth downs

The reference is [nfl4th](https://github.com/nflverse/nfl4th) 1.0.7, a public model of fourth-down decisions. A choice's score is the win probability it gives up against nfl4th's best action, in percentage points. Lower is better. All rows use fourth downs from 2025 games kept out of training.

| Way of choosing | Points given up per play |
|---|---|
| Frozen Qwen3.5-9B with one fitted layer | 0.150 |
| Frozen Qwen3.5-4B with one fitted layer | 0.177 |
| Unsloth's decision model on Qwen3.5-4B, LoRA, mean of 3 seeds | 0.194 |
| Our own build on Qwen3.5-4B, LoRA, mean of 3 seeds | 0.196 |
| Unsloth's decision model, game state alone, mean of 3 seeds | 0.249 |
| Heuristic rules | 0.294 |
| The coaches' actions (614 plays with a coach action) | 0.367 |
| Qwen3.5-4B, untrained | 1.615 |

The rows cover 651 plays from 57 games, except the coaches' row. *Frozen* means that the model keeps its downloaded weights. Except for the game-state-alone row, the models also read nfl4th's estimated chances of making the first down and the field goal. The reports compared several pairs among the first four rows, and every 95% range included zero, so the table does not rank those four.

### Poker

The reference is the move of a solver, a program that computes strong poker play. The decisions come from [PokerBench](https://huggingface.co/datasets/RZ412/PokerBench). *Exact match* is the share of 3,300 validation decisions where the model picks the solver's move, amount included. Higher is better.

| Way of choosing | Exact match |
|---|---|
| Qwen3.5-4B, 4-bit LoRA, mean of 3 seeds | 69.2% |
| Qwen3.5-4B, 16-bit LoRA, mean of 3 seeds | 68.5% |
| Frozen Qwen3.5-4B with one fitted layer | 67.8% |
| Gemma 4 26B A4B, untrained | 65.0% |
| Qwen3.5 397B A17B, untrained | 56.8% |
| Qwen3.5-4B, rsLoRA at rank 64, mean of 3 seeds | 52.6% |
| Always the first listed move | 51.5% |
| Qwen3.5-4B, untrained | 31.1% |

[`records/results_trace.md`](records/results_trace.md) traces each figure in both tables to its script, inputs and run.

## Limits

The main limits are below. [`records/limits.md`](records/limits.md) has the full list, with what was removed before publication and what went differently from the plans.

- **nfl4th both trains and scores the fourth-down models.** The scores show agreement with nfl4th, not games won.
- **The fourth-down plays come from the training season.** They are 2025 games held out from training. This project has not used the 2026 plays, which are its final held-out set. The earlier study scored its own models on them.
- **The rules and the models had different advantages.** An earlier study wrote the heuristic rules from all the 2025 plays, including the 651 scored here. Most of the models read nfl4th's two estimates, and the rules did not. Given the game state alone, Unsloth's model led the rules by 0.045 points, with a 95% range that includes zero. The frozen 4B and 9B models with a fitted layer led by about 0.12 on the same inputs, and those ranges exclude zero when plays are read one at a time.
- **Gradient-boosted trees did better in the earlier study.** They gave up about 0.07 points per play, but on 449 different plays from 2026, so the [figures are not directly comparable](records/comparison_earlier_study_decision_models_12-14-2026-rev01.md).
- **The large models answered under different settings.** Gemma and Qwen replied with one letter, with reasoning switched off. Claude Opus 5.5 reasoned at low effort. Our models choose by probability.
- **The poker scores are not PokerBench's published kind.** The 3,300 decisions come from its training files, not its evaluation files, so do not set them beside published results.
- **Poker scores measure agreement only.** PokerBench gives no value for each move, so a near miss and a blunder count the same.

## Reports

Each report gives its method, ranges, costs and limits.

| Batch | Question | Report |
|---|---|---|
| 1 | How well does Unsloth's decision model choose on fourth downs? | [Batch 1](records/batch1_report_decision_models_12-13-2026-rev01.md) |
| 2 | How much of its lead comes from nfl4th's own numbers? | [Batch 2](records/batch2_report_decision_models_12-14-2026-rev01.md) |
| 3 | Does our own build match Unsloth's? | [Batch 3](records/batch3_report_decision_models_12-14-2026-rev01.md) |
| 4 | What does the frozen model know, by size and layer? | [Batch 4](records/batch4_report_decision_models_12-15-2026-rev01.md) |
| 5 | Which of four training methods works best on poker? | [Batch 5](records/batch5_report_decision_models_12-21-2026-rev01.md) |

Three related checks trained no language model:

- [nfl4th's calibration, 2014 to 2024](records/nfl4th_calibration_2014_2024_12-14-2026-rev02.md): teams won 47.3% of the time where nfl4th said 47.6%.
- [Manifold's crowd forecasts](records/crowd_forecast_check_decision_models_12-20-2026-rev01.md): none of the simple rules tried beat always betting no.
- [ForecastBench's practice questions](records/forecastbench_practice_check_decision_models_12-21-2026-rev01.md): a question's text added little beyond the crowd's price.

## What is where

| Folder | Contents |
|---|---|
| `decision_model/` | Code that builds the data rows, trains, scores and compares models, and the Colab notebooks it generates |
| `calibration/` | The check of nfl4th's numbers against real results |
| `tools/` | Data checks, forecasting checks and the pre-commit check |
| `tests/` | Unit tests |
| `records/` | Plans, reports, data checks and results files; see its [README](records/README.md) |

[CLAUDE.md](CLAUDE.md) holds the commands for most steps, and the working rules for Claude Code. For the other scripts, see the text at the top of each file. Leave out `--offline` the first time you run a command, so that uv can download the packages.

## Raw results

The run records, predictions, trained models and hosted models' replies are too large for this repository. They are archived on Zenodo at [10.5281/zenodo.25788985](https://doi.org/10.5281/zenodo.25788985), about 4.9 GB in all. Start with `START_HERE.md` there, which explains how to unpack and check the files and which license covers what.

## Running the code

The unit tests need [uv](https://docs.astral.sh/uv/) and no data. From the repository root:

```bash
uvx --with pandas --with numpy --with matplotlib python -I -m unittest discover -s tests
```

Tests that need PyTorch or the real data files skip when those are missing. Add `--with torch` to run more of them.

To repeat the experiments, you also need:

- **The data, which is not in this repository.** The scripts check each input file against a recorded SHA-256 fingerprint. One fourth-down input, `components_2025.csv`, was made in an earlier study by running nfl4th 1.0.7, and this repository does not include it or a script that makes it.
- **R**, whose `Rscript` program reads nfl4th's published file.
- **A Colab graphics card.** The training runs used an L4.

The notebooks are generated. Change the modules and the `build_notebook*.py` scripts, not the notebooks.

## How to cite

To cite the code and reports, use [CITATION.cff](CITATION.cff), or the "Cite this repository" button on GitHub. To cite the raw results, use their DOI, [10.5281/zenodo.25788985](https://doi.org/10.5281/zenodo.25788985).

## Authors and license

Joseph Catanzarite, with Claude as research partner. This repository's own code and documents are under the [MIT License](LICENSE). That license does not cover the material from other sources listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
