"""Build batch 2's two Colab notebooks: several training runs, one per condition and seed.

    python3 -I decision_model/build_notebook_batch2.py --rows-sha256-a <hex> --rows-sha256-b <hex> [--out <folder>]

writes decision_model_batch2_trial.ipynb and decision_model_batch2_full.ipynb, by default into
decision_model/notebooks/. The trial trains two runs of 10 steps; the full run trains the five runs
of batch_runs.RUNS["full"]. Each notebook downloads the model once, then loads, trains, scores and
saves each run in turn, in its own folder.

It reuses batch 1's cells from build_notebook.py and changes only what batch 2 needs; each change
must find its text exactly once, so a change to batch 1's cells stops this build instead of
slipping through. Batch 1's builder, modules and notebooks stay as batch 1 ran them.
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __package__ in (None, ""):  # run as a script: python -I puts no folder of ours on the path
    sys.path.insert(0, str(HERE.parent))

from decision_model import batch_runs as br  # noqa: E402
from decision_model import build_notebook as bn  # noqa: E402

DEFAULT_OUT = bn.DEFAULT_OUT
MODULES = bn.MODULES + ("batch_runs.py",)
MODES = bn.MODES
DRIVE_FOLDER = "/content/drive/MyDrive/decision-model-experiments/batch2"
TRIAL_STEPS = 10
# Batch 1 left these four unpinned; these are the versions its full run installed (versions.json).
PINNED_VERSIONS = bn.PINNED_VERSIONS | {
    "bitsandbytes": "0.51.0",
    "torchvision": "0.23.0",
    "triton": "3.4.0",
    "torchao": "0.18.0",
}


def swap(text, old, new):
    """Replace old with new, which must appear exactly once."""
    found = text.count(old)
    if found != 1:
        raise ValueError(f"expected one {old[:60]!r} in batch 1's cell, found {found}")
    return text.replace(old, new)


WHAT_IT_DOES = {
    "trial": (
        "The trial trains two short runs of 10 steps each, Condition A with seed 3407 and Condition B "
        "with seed 3408, and scores the 50 trial plays once each. It shows that a second run can follow "
        "the first in one notebook, and how long a step takes, before the full run."
    ),
    "full": (
        "The full run trains five runs in turn: Condition A with seeds 3407, 3408 and 3409, and "
        "Condition B with seeds 3408 and 3409. Each trains two passes over the training plays, "
        "calibrates on the held-out plays, scores every held-out play once and saves its model."
    ),
}

INTRO = """# Decision model, batch 2: __TITLE__ run

This notebook trains Unsloth's decision model on two sets of inputs. Condition A gives the game state alone; Condition B adds nfl4th's chance of a first down and of a good field goal. The model is Qwen3.5-4B with a decision head, trained with LoRA adapters. __WHAT__

Unsloth sorts a question's options by name before the model reads them, so each play is scored in one order. Each run still checks, by tokenizing every order, that every held-out play gives the model one prompt; it stops if any play does not.

**Before you run it**

1. Choose Runtime, then Change runtime type, then L4 GPU. The notebook stops on a T4, which lacks bfloat16.
2. In the first code cell, type two numbers into the boxes on its right: the rate Colab shows for the card, in compute units per hour, and your compute-unit balance. The notebook stops at once if the rate is not a number above 0.
3. Press Run all.

Claude has already put both rows files in Google Drive, in `MyDrive/decision-model-experiments/batch2/`. Step 2 of the notebook checks their fingerprints.

**What it writes**

It makes a new folder, `MyDrive/decision-model-experiments/batch2/__MODE___<UTC date and time>UTC`, with one subfolder per run, such as `condA_seed3407`. Each run's subfolder holds `predictions.jsonl`, `metrics.json`, `train_log.csv`, its own `finished.json` and, in the full run, the trained model. The main folder holds `batch_metrics.json`, `versions.json` and, written last, `finished.json`. That file says "ok", or "failed" with the step and the error text. A failure stops the notebook; the runs that finished keep their results. After a failure the notebook writes `finished.json` and then releases the runtime. After a good run, the last cell releases it.

The notebook checks the rows files' SHA-256 fingerprints and installs pinned versions. It refuses any model file that is Python code, and checks every model file against its pinned fingerprint. It stops at the first difference.

`decision_model/build_notebook_batch2.py` builds this notebook from batch 1's cells in `decision_model/build_notebook.py` and from `decision_model/unsloth_rows.py`, `decision_model/run_metrics.py` and `decision_model/batch_runs.py`. Edit those files, not this notebook."""


# The two numbers Joseph types, as Colab form fields: Colab shows a box for each on the cell's
# right, so typing never touches a check. (In the full run of 14 December 2026, a rate typed into
# the check line `if CU_PER_HOUR is None:` switched the check off, and the run failed at its end.)
INPUTS = """# Type the two numbers into the boxes on the right, then press Run all.
# The rate Colab shows for this card, in compute units per hour:
CU_PER_HOUR = 0.0  # @param {type:"number"}
# Your compute-unit balance before the run:
COMPUTE_UNITS_AT_START = 0.0  # @param {type:"number"}"""


def settings_text(mode, sha256_a, sha256_b):
    text = bn.SETTINGS
    text = swap(
        text,
        """# Type the rate Colab shows for this card, in compute units per hour.
CU_PER_HOUR = None
USD_PER_CU = 0.10
# Type your compute-unit balance before the run.
COMPUTE_UNITS_AT_START = None
""",
        """USD_PER_CU = 0.10
# CU_PER_HOUR and COMPUTE_UNITS_AT_START come from the form cell above.
""",
    )
    text = swap(
        text,
        """if CU_PER_HOUR is None:
    raise ValueError(
        f"Type the rate Colab shows for the {CARD_NAME} into CU_PER_HOUR, in compute units "
        "per hour, and run this cell again."
    )
if COMPUTE_UNITS_AT_START is None:
    print("Note: COMPUTE_UNITS_AT_START is empty, so the run cannot record your starting balance.")""",
        """if not positive_number(CU_PER_HOUR):
    raise ValueError(
        f"CU_PER_HOUR holds {CU_PER_HOUR!r}. Type the rate Colab shows for the {CARD_NAME}, in "
        "compute units per hour, into the first code cell's box, and press Run all again."
    )
if not positive_number(COMPUTE_UNITS_AT_START):
    COMPUTE_UNITS_AT_START = None
    print("Note: COMPUTE_UNITS_AT_START is empty, so the run cannot record your starting balance.")""",
    )
    text = swap(
        text,
        "import datetime\nimport subprocess\nimport time\n",
        "import datetime\nimport subprocess\nimport time\n\n\n"
        "def positive_number(value):\n"
        "    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0\n",
    )
    text = swap(
        text,
        """# The builder sets MODE: "trial" trains 20 steps and scores the trial plays; "full" trains two
# passes, calibrates and scores every held-out play.
MODE = __MODE__""",
        """# The builder sets MODE and RUNS: "trial" trains two runs of 10 steps and scores the trial plays;
# "full" trains five runs of two passes each, calibrates each and scores every held-out play.
MODE = __MODE__
RUNS = __RUNS__  # (condition, seed), in order""",
    )
    text = swap(
        text,
        """ROWS_PATH = "/content/drive/MyDrive/decision-model-experiments/batch1/rows_2025_condB.jsonl"
ROWS_SHA256 = __ROWS_SHA256__
OUT_ROOT = "/content/drive/MyDrive/decision-model-experiments/batch1\"""",
        f"""ROWS_PATHS = {{
    "A": "{DRIVE_FOLDER}/rows_2025_condA.jsonl",
    "B": "{DRIVE_FOLDER}/rows_2025_condB.jsonl",
}}
ROWS_SHA256 = __ROWS_SHA256__
OUT_ROOT = "{DRIVE_FOLDER}\"""",
    )
    text = swap(
        text,
        "# Training settings, as in Unsloth's Qwen3.5 (4B) decision notebook.\nSEED = 3407\n",
        "# Training settings, as in Unsloth's Qwen3.5 (4B) decision notebook; each run sets its own seed.\n",
    )
    text = swap(text, "TRIAL_STEPS = 20  # the trial run's training steps", f"TRIAL_STEPS = {TRIAL_STEPS}  # each trial run's training steps")
    text = swap(text, 'print(f"Mode {MODE}, card', 'print(f"Mode {MODE}, {len(RUNS)} runs, card')
    return (
        text.replace("__MODE__", json.dumps(mode))
        .replace("__RUNS__", json.dumps([list(run) for run in br.RUNS[mode]]))
        .replace("__ROWS_SHA256__", json.dumps({"A": sha256_a, "B": sha256_b}))
    )


def pins_text():
    return swap(bn.pins_text(), f"PINNED_VERSIONS = {json.dumps(bn.PINNED_VERSIONS)}", f"PINNED_VERSIONS = {json.dumps(PINNED_VERSIONS)}")


GUARD_SETUP = swap(
    swap(
        bn.GUARD_SETUP,
        "import run_metrics as rm\nimport unsloth_rows as ur\n\nimportlib.reload(rm)\nimportlib.reload(ur)\n",
        "import batch_runs as br\nimport run_metrics as rm\nimport unsloth_rows as ur\n\n"
        "importlib.reload(rm)\nimportlib.reload(ur)\nimportlib.reload(br)\n",
    ),
    "# Steps 2 to 10 run inside GUARD.step",
    "# Steps 2 to 7 run inside GUARD.step",
)

MOUNT = swap(
    bn.MOUNT,
    """found = rm.sha256_file(ROWS_PATH)
if found != ROWS_SHA256:
    raise ValueError(
        f"The rows file's SHA-256 is {found}, but this notebook expects {ROWS_SHA256}. "
        "Ask Claude to rebuild the notebook for this rows file."
    )
print("rows file fingerprint matches:", ROWS_PATH)""",
    """br.check_runs(RUNS)
br.check_rate(CU_PER_HOUR)
for condition, path in sorted(ROWS_PATHS.items()):
    found = rm.sha256_file(path)
    if found != ROWS_SHA256[condition]:
        raise ValueError(
            f"Condition {condition}'s rows file has SHA-256 {found}, but this notebook expects "
            f"{ROWS_SHA256[condition]}. Ask Claude to rebuild the notebook for this rows file."
        )
    print(f"Condition {condition}'s rows file fingerprint matches:", path)""",
)

# Batch 1's install with four more pins, and CodeCarbon trackers that write into each run's folder.
_INSTALL = bn.INSTALL
_INSTALL = swap(_INSTALL, '"triton>=3.3.0"', "f\"triton=={PINNED_VERSIONS['triton']}\"")
_INSTALL = swap(
    _INSTALL,
    '"torchvision", "torchaudio==2.8.0", "bitsandbytes",',
    "f\"torchvision=={PINNED_VERSIONS['torchvision']}\", \"torchaudio==2.8.0\",\n"
    "    f\"bitsandbytes=={PINNED_VERSIONS['bitsandbytes']}\",",
)
_INSTALL = swap(_INSTALL, '"torchao>=0.16.0"', "f\"torchao=={PINNED_VERSIONS['torchao']}\"")
_INSTALL = swap(_INSTALL, "# The guide's install, with Unsloth at the pinned commits and codecarbon added.",
                "# The guide's install, with Unsloth at the pinned commits, codecarbon added and four more pins.")
_TRACKERS_AT = _INSTALL.index("# CodeCarbon is a second opinion on energy")
INSTALL = _INSTALL[:_TRACKERS_AT] + """# CodeCarbon is a second opinion on energy, with one tracker around each run's training and one
# around its scoring. Offline mode with the USA as the country, as in the earlier study's notebooks;
# the paper's carbon factor (384 g per kWh) is applied in run_metrics. If a tracker fails, the run
# goes on and says so in its own metrics.


def start_tracker(phase, name, run_dir, not_recorded):
    try:
        from codecarbon import OfflineEmissionsTracker

        tracker = OfflineEmissionsTracker(
            country_iso_code="USA",
            tracking_mode="machine",
            measure_power_secs=1,
            project_name=f"decision_model_batch2_{MODE}_{name}_{phase}",
            output_dir=str(run_dir),
            output_file=f"codecarbon_{phase}.csv",
            log_level="error",
        )
        tracker.start()
        return tracker
    except Exception as error:
        not_recorded[f"codecarbon, {phase}"] = f"CodeCarbon did not start: {error!r}"
        print(not_recorded[f"codecarbon, {phase}"])
        return None


def stop_tracker(tracker, phase, codecarbon, not_recorded):
    if tracker is None:
        return
    try:
        tracker.stop()
        data = tracker.final_emissions_data
        codecarbon[phase] = dataclasses.asdict(data) if dataclasses.is_dataclass(data) else dict(vars(data))
    except Exception as error:
        not_recorded[f"codecarbon, {phase}"] = f"CodeCarbon did not stop cleanly: {error!r}"
        print(not_recorded[f"codecarbon, {phase}"])"""

_LOAD_AT = bn.MODEL.index("\n\nfrom unsloth import DecisionTrainer")
DOWNLOAD = bn.MODEL[:_LOAD_AT] + "\nSETUP_END = time.time()"

ONE_RUN = """from unsloth import DecisionTrainer, FastDecisionModel, is_bfloat16_supported
from unsloth.models._decision_common import _served_temperatures
from unsloth.models.decision import _clef_logits

import gc
import json
import resource

import torch
from transformers import TrainerCallback, TrainingArguments

ROWS = {condition: ur.read_rows(path) for condition, path in sorted(ROWS_PATHS.items())}
for rows in ROWS.values():
    ur.check_rows(rows)
print("plays, the same in both conditions:", br.check_same_plays(ROWS))

header = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
SETUP = {
    "card": CARD_NAME,
    "card_memory": CARD_MEMORY,
    "driver": DRIVER_VERSION,
    "cuda, driver": rm.parse_cuda_version(header),
    "cuda, torch": torch.version.cuda,
    "cudnn": torch.backends.cudnn.version(),
    "bfloat16": is_bfloat16_supported(),
    "python": sys.version.split()[0],
    "packages": {
        name: PACKAGES.get(name)
        for name in (
            "torch", "transformers", "trl", "peft", "accelerate", "bitsandbytes", "xformers", "triton",
            "torchao", "tokenizers", "huggingface-hub", "unsloth", "unsloth-zoo", "codecarbon", "torchvision",
        )
    },
    "unsloth_commit": UNSLOTH_COMMIT,
    "unsloth_zoo_commit": UNSLOTH_ZOO_COMMIT,
    "installed_commits": INSTALLED_COMMITS,
    "model": MODEL_REPO,
    "model_revision": MODEL_REVISION,
    "load_in_4bit, asked": LOAD_IN_4BIT,
}


class StepTimes(TrainerCallback):
    def __init__(self):
        self.seconds, self.began = {}, None

    def on_step_begin(self, args, state, control, **kwargs):
        self.began = time.time()

    def on_step_end(self, args, state, control, **kwargs):
        if self.began is not None:
            self.seconds[state.global_step] = time.time() - self.began


def one_run(condition, seed):
    \"\"\"Load, train, calibrate (full run only), score and save one model; return its summary.\"\"\"
    name = br.run_name(condition, seed)
    run_dir = Path(OUT_DIR) / name
    run_dir.mkdir(parents=True, exist_ok=True)
    rows = ROWS[condition]
    not_recorded, codecarbon = dict(NOT_RECORDED), {}
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    allocated_at_start = torch.cuda.memory_allocated()
    times = {"run_start": time.time()}

    model, tokenizer = FastDecisionModel.from_pretrained(
        model_name=MODEL_DIR,
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=LOAD_IN_4BIT,
    )
    model = FastDecisionModel.get_peft_model(
        model,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        use_gradient_checkpointing="unsloth",
        random_state=seed,
    )
    times["load_end"] = time.time()

    data = {
        "condition": condition,
        "seed": seed,
        "rows_file": ROWS_PATHS[condition],
        "rows_sha256": ROWS_SHA256[condition],
        "counts": ur.counts(rows),
    }
    score_labels, score_rows = br.one_order_rows(rows, trial_only=(MODE == "trial"))
    order_labels, order_rows = ur.scoring_rows(rows, trial_only=(MODE == "trial"))
    built = {
        part: FastDecisionModel.build_dataset(unsloth_rows, tokenizer, model)
        for part, unsloth_rows in (
            ("train", ur.training_rows(rows)),
            ("heldout", ur.heldout_rows(rows)),
            ("scoring", score_rows),
            ("every order", order_rows),
        )
    }
    data["build_dataset"] = {part: report for part, (items, report) in built.items()}
    for part, report in data["build_dataset"].items():
        if report["skipped"]:
            raise RuntimeError(f"build_dataset skipped {report['skipped']} {part} decisions: {report['reason']}")
    for part, wanted in (("scoring", score_rows), ("every order", order_rows)):
        if [item["row"] for item in built[part][0]] != list(range(len(wanted))):
            raise RuntimeError(f"build_dataset did not return one item per {part} row, in order.")
    # Every order is tokenized, never scored: one prompt per play means one order is enough.
    data["prompt_variety, every order"] = br.check_one_prompt(rm.prompt_variety(
        (label["play_key"], item["input_ids"]) for label, item in zip(order_labels, built["every order"][0])
    ))
    train_items, heldout_items, score_items = (built[part][0] for part in ("train", "heldout", "scoring"))
    del built
    times["rows_end"] = time.time()

    step_times = StepTimes()
    length = {"max_steps": TRIAL_STEPS} if MODE == "trial" else {"num_train_epochs": FULL_EPOCHS}
    trainer = DecisionTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_items,
        eval_dataset=heldout_items,
        callbacks=[step_times],
        args=TrainingArguments(
            per_device_train_batch_size=BATCH_SIZE,
            gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
            warmup_steps=WARMUP_STEPS,
            learning_rate=LEARNING_RATE,
            lr_scheduler_type=LR_SCHEDULER,
            weight_decay=WEIGHT_DECAY,
            bf16=is_bfloat16_supported(),
            fp16=not is_bfloat16_supported(),
            eval_strategy="epoch",
            logging_steps=1,
            save_strategy="no",
            output_dir=f"/content/outputs/{name}",
            report_to="none",
            seed=seed,
            **length,
        ),
    )
    tracker = start_tracker("training", name, run_dir, not_recorded)
    times["train_start"] = time.time()
    trainer.train()
    times["train_end"] = time.time()
    stop_tracker(tracker, "training", codecarbon, not_recorded)
    train_log = rm.train_log_rows(trainer.state.log_history, step_times.seconds)
    data["eval_log"] = rm.eval_log_rows(trainer.state.log_history)

    calibration = None
    times["calibrate_start"] = times["calibrate_end"] = None
    if MODE == "full":
        times["calibrate_start"] = time.time()
        calibration = FastDecisionModel.calibrate(model, tokenizer, heldout_items)
        times["calibrate_end"] = time.time()
        calibration["head_temperature"] = model.decision_config.get("head_temperature")
        calibration["temperature"] = model.decision_config.get("temperature")
    data["calibration"] = calibration

    # _clef_logits is the scoring that evaluate() and calibrate() use, as in batch 1.
    FastDecisionModel.for_inference(model)
    pad_id = getattr(tokenizer, "tokenizer", tokenizer).pad_token_id
    predictions = []
    tracker = start_tracker("scoring", name, run_dir, not_recorded)
    times["predict_start"] = time.time()
    for label, item in zip(score_labels, score_items):
        torch.cuda.synchronize()
        began = time.perf_counter()
        logits, questions = _clef_logits(model, [item], pad_id, 1, tokenizer)
        seconds = time.perf_counter() - began
        names = list(item["record"].questions[0].option_ids)
        scores = [float(z) for z in logits[0]]
        calibrated = None
        if MODE == "full":
            scale = _served_temperatures(model.decision_config, logits, questions)[0]
            calibrated = rm.softmax_named(names, scores, scale)
        predictions.append(
            rm.prediction_record(
                label["play_key"], label["order"], names, rm.softmax_named(names, scores), calibrated,
                seconds, len(item["input_ids"]),
            )
        )
    times["predict_end"] = time.time()
    stop_tracker(tracker, "scoring", codecarbon, not_recorded)
    data["seconds, loading and rows"] = {
        "load": times["load_end"] - times["run_start"],
        "rows": times["rows_end"] - times["load_end"],
    }

    # Save the run's work first, so a failure while gathering the metrics loses nothing else.
    rm.write_jsonl(run_dir / "predictions.jsonl", predictions)
    rm.write_csv(run_dir / "train_log.csv", train_log, rm.TRAIN_LOG_FIELDS)
    if MODE == "full":
        # The LoRA adapters, the decision head and its calibration, so later batches can score the
        # trained model again without training it again.
        model.save_pretrained(str(run_dir / "model"))

    times["run_end"] = time.time()
    setup = SETUP | {
        "load_in_4bit, model config": model.decision_config.get("load_in_4bit"),
        "card_allocated_bytes_at_run_start": allocated_at_start,
        "training": {
            "seed": seed, "max_seq_length": MAX_SEQ_LENGTH, "lora_r": LORA_R, "lora_alpha": LORA_ALPHA,
            "lora_dropout": LORA_DROPOUT, "batch_size": BATCH_SIZE,
            "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS, "warmup_steps": WARMUP_STEPS,
            "learning_rate": LEARNING_RATE, "lr_scheduler": LR_SCHEDULER, "weight_decay": WEIGHT_DECAY,
            "length": length,
        },
    }
    metrics = br.relabel_run_metrics(rm.build_metrics(
        mode=MODE,
        times=times,
        samples=br.samples_between(SAMPLER.samples, times["run_start"], times["run_end"]),
        train_steps=trainer.state.global_step,
        step_seconds=step_times.seconds,
        predictions=predictions,
        cu_per_hour=CU_PER_HOUR,
        usd_per_cu=USD_PER_CU,
        compute_units_at_start=COMPUTE_UNITS_AT_START,
        setup=setup,
        data=data,
        torch_peaks={"allocated": torch.cuda.max_memory_allocated(), "reserved": torch.cuda.max_memory_reserved()},
        process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        codecarbon=codecarbon,
        not_recorded=not_recorded,
    ))
    rm.write_json(run_dir / "metrics.json", metrics)
    rm.RunGuard(run_dir).finish_ok()  # this run's finished.json, written last
    return br.run_summary(condition, seed, metrics)


print("runs:", [br.run_name(condition, seed) for condition, seed in RUNS])"""

RUN_ALL = """RESULTS = []
for condition, seed in RUNS:
    with GUARD.step(f"6 train and score {br.run_name(condition, seed)}"):
        print(f"--- {br.run_name(condition, seed)}, started {time.strftime('%H:%M:%S')} UTC")
        RESULTS.append(one_run(condition, seed))
        gc.collect()
        torch.cuda.empty_cache()
        print(json.dumps(RESULTS[-1], indent=1))"""

FINISH = """BATCH_END = time.time()
SAMPLER.stop()
if SAMPLER.errors:
    NOT_RECORDED["some card readings"] = f"{len(SAMPLER.errors)} readings failed, first: {SAMPLER.errors[0]}"
BATCH_METRICS = br.batch_metrics(
    mode=MODE,
    times={"start": START, "setup_end": SETUP_END, "end": BATCH_END},
    runs=RESULTS,
    samples=SAMPLER.samples,
    cu_per_hour=CU_PER_HOUR,
    usd_per_cu=USD_PER_CU,
    compute_units_at_start=COMPUTE_UNITS_AT_START,
    not_recorded=NOT_RECORDED,
)
VERSIONS = {
    "python": sys.version,
    "packages": PACKAGES,
    "unsloth_commit": UNSLOTH_COMMIT,
    "unsloth_zoo_commit": UNSLOTH_ZOO_COMMIT,
    "installed_commits": INSTALLED_COMMITS,
    "install_kernels": INSTALL_KERNELS,
    "model": {"repo": MODEL_REPO, "revision": MODEL_REVISION, "files": MODEL_FILES},
    "card": {"name": CARD_NAME, "memory": CARD_MEMORY, "driver": DRIVER_VERSION},
    "cuda": {"driver": SETUP["cuda, driver"], "torch": SETUP["cuda, torch"], "cudnn": SETUP["cudnn"]},
}
out = Path(OUT_DIR)
rm.write_json(out / "batch_metrics.json", BATCH_METRICS)
rm.write_json(out / "versions.json", VERSIONS)
GUARD.finish_ok()  # finished.json, written last
print(json.dumps({key: BATCH_METRICS[key] for key in ("seconds", "card_energy", "cost")}, indent=1))
print("saved to", out)"""


def build(mode, sha256_a, sha256_b):
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
    sha256_a, sha256_b = bn.check_sha256(sha256_a), bn.check_sha256(sha256_b)
    intro = INTRO.replace("__TITLE__", mode).replace("__WHAT__", WHAT_IT_DOES[mode]).replace("__MODE__", mode)
    return {
        "cells": [
            bn.markdown(intro),
            bn.code(INPUTS),
            bn.code(settings_text(mode, sha256_a, sha256_b)),
            bn.code(pins_text()),
            *[bn.code(bn.module_cell_text(name)) for name in MODULES],
            bn.code(GUARD_SETUP + bn.guarded("2 mount Drive and check the rows files", MOUNT)),
            bn.code(bn.guarded("3 install the pinned packages", INSTALL)),
            bn.code(bn.guarded("4 download and check the model", DOWNLOAD)),
            bn.code(bn.guarded("5 read the rows and define one run", ONE_RUN)),
            bn.code(RUN_ALL),
            bn.code(bn.guarded("7 gather the batch's metrics and write them", FINISH) + bn.UNMOUNT),
            bn.markdown(bn.END_NOTE),
            bn.code(bn.END),
        ],
        "metadata": bn.build("trial", bn.PLACEHOLDER_SHA256)["metadata"],
        "nbformat": 4,
        "nbformat_minor": 4,  # 4, not 5: version 5 needs an id on every cell
    }


def notebook_name(mode):
    return f"decision_model_batch2_{mode}.ipynb"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rows-sha256-a", required=True, help="Condition A's rows file SHA-256")
    parser.add_argument("--rows-sha256-b", required=True, help="Condition B's rows file SHA-256")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="folder for the two notebooks")
    args = parser.parse_args(argv)
    try:
        shas = bn.check_sha256(args.rows_sha256_a), bn.check_sha256(args.rows_sha256_b)
    except ValueError as error:
        parser.error(str(error))
    args.out.mkdir(parents=True, exist_ok=True)
    for mode in MODES:
        path = args.out / notebook_name(mode)
        path.write_text(bn.text_of(build(mode, *shas)), encoding="utf-8")
        print("wrote", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
