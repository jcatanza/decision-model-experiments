# Unsloth's decision model: what the source says

Read on 13 December 2026 UTC, from source text only. Nothing was installed or run, and no model file was downloaded. Each answer below names the repository, the commit, the file and the line.

## Pinned versions

| What | Pin |
|---|---|
| unslothai/unsloth, branch main | commit `af8f6be4742b880b79d6f9e2022535c6f741ce7b` (13 December 2026, 02:16 UTC), package version 2026.12.8 |
| unslothai/unsloth-zoo, branch main | commit `751675f9214f9ce4e94d8fc175ebf6f6848aadc9` (13 December 2026, 01:21 UTC), package version 2026.12.6 |
| The guide's notebook, `nb/Qwen3_5_(4B)-Decision.ipynb` | unslothai/notebooks commit `59d5a1b8216e5f67c5e3ccf37a5ecae94a950a14` |
| Model unsloth/Qwen3.5-4B | revision `3764fa359b9082ea5a1e4a5e3ac3aaf6e9671636` (last changed 13 May 2026) |

The decision-model code lives in unslothai/unsloth. In unsloth-zoo, only the Apple MLX port holds decision code (`unsloth_zoo/mlx/decision.py`), which a CUDA card does not use. The pin on unsloth-zoo matters because unsloth requires `unsloth_zoo>=2026.12.6` (`pyproject.toml`, extra `huggingfacenotorch`).

In the paths below, "unsloth" means unslothai/unsloth at commit `af8f6be`.

## How Qwen3.5-4B becomes a decision model

`FastDecisionModel.from_pretrained` checks whether the folder holds a plain language model. If it does, it adds a fresh "Clef" decision head (unsloth `unsloth/models/decision.py`, line 1577). The loader is `load_lm_as_decision_model` (unsloth `unsloth/models/decision_from_lm.py`, line 143). Every other answer below therefore follows the Clef code path.

A local folder counts as a plain language model when it holds `config.json` and lacks `rl_agent_config.json` and `joint_head_config.json` (unsloth `unsloth/models/_decision_common.py`, lines 154 to 162). So the notebook can download the pinned revision itself and pass its folder as `model_name`.

## The row format build_dataset expects

Each row is a dictionary with three fields (unsloth `unsloth/models/decision.py`, lines 379 to 381, in `_clef_items`):

- `state`: the input. A string is used word for word; anything else is written as JSON with sorted keys (unsloth `unsloth/_vendor/clef/joint_schema_model.py`, line 35).
- `questions`: a dictionary from question name to question. A choice question is `{"type": "choice", "instructions": "...", "criteria": {"option_key": "description", ...}}`. The `criteria` may also be a list of option keys with no descriptions (unsloth `unsloth/models/_decision_common.py`, line 430).
- `gold`: a dictionary from question name to answer. For a choice question the answer is the option key as a string, for example `{"action": "punt"}` (unsloth `unsloth/models/_decision_common.py`, lines 396 to 421). The answer may instead be `{"label": "punt"}` or `{"probabilities": {...}}`.

`questions` and `gold` may also be JSON strings. The guide agrees: "Choice answers must match a key in `criteria`."

The yes-or-no type is spelled `noul`, not `yesno` (unsloth `unsloth/_vendor/clef/joint_schema_model.py`, line 32).

## Answers

**Rows with two options work.** No code sets a minimum number of options. The data collator pads each question to the longest option list and masks the padding (unsloth `unsloth/models/decision.py`, lines 254 to 266). The head masks it too (unsloth `unsloth/models/clef.py`, line 473).

**Option order does not reach the model.** Before it writes the prompt, the encoder sorts a choice question's options by name. The line is `return sorted((str(key), value) for key, value in question["criteria"].items())` (unsloth `unsloth/_vendor/clef/joint_schema_model.py`, line 56, called at line 129). The gold index uses the same sorted list (unsloth `unsloth/models/decision.py`, lines 396 to 397).

The model therefore always sees field_goal, punt, try_for_first_down, in that order, whatever order the row lists. Training does not shuffle options either. Its one shuffle, `permute_fields`, reorders whole questions, and it is off by default (unsloth `unsloth/models/decision.py`, lines 1218 to 1219, with `CLEF_RECIPE = {}` at line 39).

**Head size: about 32.0 million parameters.** The hidden size of Qwen3.5-4B is 2,560 (the model's `config.json`, `text_config.hidden_size`). Below 3,072 the head gets width 512 (unsloth `unsloth/models/decision_from_lm.py`, line 31). It has 2 routing layers, 4 decoder layers, 8 attention heads and a feed-forward width of 2,048 (same file, lines 28 to 41).

The layers of `JointSchemaHead` are in unsloth `unsloth/_vendor/clef/joint_schema_model.py`, lines 281 to 337. Counted by hand, they hold 2H + 6HW + 92W² + 117W + 4 parameters, with H = 2,560 and W = 512. That is 32,046,596 parameters. The count comes from the layer definitions, not from a run. The head trains in float32, at its own learning rate of 1e-4 (unsloth `unsloth/models/decision.py`, line 37, used at line 1426). The LoRA adapters keep the learning rate the notebook sets.

**Loss: plain cross entropy over the options.** With no extra settings, `DecisionTrainer` takes the softmax over a question's options and scores the gold option by cross entropy (unsloth `unsloth/models/decision.py`, lines 128 to 146). Label smoothing, a Brier term and an ordinal term exist, but each is zero by default. `CLEF_RECIPE` is empty (line 39), and `label_smoothing_factor` defaults to 0 (line 1209).

**Calibration: temperature scaling.** `calibrate` runs the model on the items the caller passes and fits temperatures to them. The code is unsloth `unsloth/models/decision.py`, line 1935, which calls `_calibrate_clef` in `unsloth/models/_decision_common.py`, lines 584 to 620. It first fits one head temperature, limited to the range 0.05 to 20, by minimizing the negative log likelihood of the gold option. Then it fits one temperature per question type, but only for a type with at least 10 items.

The model keeps the temperatures fitted on all the rows. The accuracy and calibration error that `calibrate` reports use a cross-check instead. It deals the rows alternately into two groups, fits temperatures on one group, and scores the other group with them. Below 10 items it fits nothing (line 604).

**The notebook can pass in our own held-out rows.** `calibrate`, `evaluate` and `DecisionTrainer(eval_dataset = ...)` each take any list of items from `build_dataset`. Nothing forces `split_holdout`, whose draw is random over rows and ignores games (unsloth `unsloth/models/decision.py`, lines 1851 to 1873).

**`predict` rounds its probabilities to 4 decimal places** (unsloth `unsloth/_vendor/clef/joint_schema_model.py`, line 534). It also reports no prompt-token count. The notebook therefore scores each decision with `_clef_logits` (unsloth `unsloth/models/decision.py`, line 435), the function that `evaluate` and `calibrate` use. It takes softmax of the raw scores itself, and divides by `_served_temperatures` (unsloth `unsloth/models/_decision_common.py`, line 566) for the calibrated probabilities. Both functions are private, so they hold only at the pinned commit.

## The model's files

unsloth/Qwen3.5-4B at revision `3764fa359b9082ea5a1e4a5e3ac3aaf6e9671636` holds 17 files, 9,348,603,327 bytes in all (8.71 GiB). No file ends in `.py`. The repository is public and not gated. Its `config.json` names the architecture `Qwen3_5ForConditionalGeneration`, a model that also reads images. A decision model built on it reads text only.

Hugging Face gives a SHA-256 for the three large-file-storage files only. For the others it gives the git blob SHA-1, which the notebook checks instead.

| File | Bytes | Large-file SHA-256, or git blob SHA-1 |
|---|---:|---|
| .gitattributes | 1,570 | blob 52373fe24473b1aa44333d318f578ae6bf04b49b |
| LICENSE | 11,544 | blob f938136e3adacfd92be087f6e113b5d6d97f678f |
| README.md | 77,671 | blob 9eeafc1001bcb0f2b557dcba4dc1ecf0b5c52840 |
| added_tokens.json | 904 | blob 9955816d3da3e9560559861b82fc5a27cff5b364 |
| chat_template.jinja | 7,992 | blob f210a31e5fa2e912432a30e748ac419f72744893 |
| config.json | 2,756 | blob 5a7a366c5d98c29a0ca4565b6d679adae1fdab8d |
| merges.txt | 3,353,273 | blob f08945b961d2ec392da209998b51d931f1194f4c |
| model.safetensors-00001-of-00002.safetensors | 5,329,398,688 | sha256 26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61 |
| model.safetensors-00002-of-00002.safetensors | 3,990,429,408 | sha256 cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188 |
| model.safetensors.index.json | 76,196 | blob fddda6039f7c1d17260c9e923b8a72fd025d9a86 |
| preprocessor_config.json | 781 | blob 484b50c430e48aa6732a3ebb1b72f77cdaf8fc9e |
| processor_config.json | 1,300 | blob 7ad6acdf4203f22b7b990e36ccc3a1fe38563d5e |
| special_tokens_map.json | 876 | blob fca0ded4fda885a161deeda0547c114ddbc97093 |
| tokenizer.json | 19,989,343 | sha256 87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4 |
| tokenizer_config.json | 15,714 | blob 5282bcad8f0118d96887e4ece969793132921ca1 |
| video_preprocessor_config.json | 817 | blob e32b1d90356f74457edbfca27aa1e121dab7cdc7 |
| vocab.json | 5,234,494 | blob b94df23d650b0c60a2264d9de779cb3b7fb8570c |

Source: `https://huggingface.co/api/models/unsloth/Qwen3.5-4B/revision/main?blobs=true`, read on 13 December 2026 UTC. The hidden size comes from `config.json` at the same revision, read as text.

## How the notebook installs packages

The guide's install cell takes Unsloth from the live main branch. It then reinstalls `unsloth` and `unsloth_zoo` from the Python package index with `--upgrade --no-deps`, which would undo a commit pin. The notebook keeps the guide's other lines and changes four things:

1. It installs unsloth and unsloth-zoo from the pinned commits, and does not reinstall them from the package index.
2. It adds codecarbon 3.3.3, the newest release on 13 December 2026; the earlier study used 3.3.2. CodeCarbon runs offline with the USA as the country, with one tracker around training and one around scoring. `run_metrics.py` converts energy to CO2 at the paper's factor, 384 g per kWh, and puts each tracker's card energy beside the once-a-second `nvidia-smi` readings.
3. It passes the notebook's own Python to `uv` with `--python`, so the packages go where the notebook imports them.
4. It stops when torch, transformers, trl, codecarbon or either Unsloth commit differs from its pin.

As in the guide, bitsandbytes, torchvision, triton and torchao are not pinned, and `torchao>=0.16.0` follows the guide. The notebook records every installed version in `versions.json`. `unsloth install-kernels` installs prebuilt kernel wheels only and never builds from source (unsloth `studio/backend/utils/kernel_install.py`, line 738). The notebook runs it as the guide does, and a failure there does not stop the run.

Batch 2 pins those four at the versions batch 1's full run installed, as its `versions.json` records: bitsandbytes 0.51.0, torchvision 0.23.0, triton 3.4.0 and torchao 0.18.0 (`decision_model/build_notebook_batch2.py`, `PINNED_VERSIONS`). Batch 1's notebooks keep the guide's loose versions, as they ran.

## Still unknown

- Whether the pinned install resolves on Colab. Nothing was installed here.
- Whether the plain-text state fits under 2,048 tokens. The notebook counts the cut inputs and records them.
- How long a training step takes on an L4. The guide gives 12 minutes for 60 steps on an RTX PRO 6000 and about 2 hours on a T4.
- Whether `unsloth install-kernels` finds wheels for torch 2.8.0 on Colab's Python.
- Encoder compilation starts only at 4,000 forward passes (unsloth `unsloth/models/_decision_fast.py`, line 20). The trial run makes 80. Whether the full run reaches 4,000 depends on the number of training rows.
