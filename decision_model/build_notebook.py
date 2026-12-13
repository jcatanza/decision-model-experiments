"""Build the two Colab notebooks that train and score Unsloth's decision model on batch 1's rows.

    python3 -I decision_model/build_notebook.py --rows-sha256 <hex> [--out <folder>]

writes decision_model_batch1_trial.ipynb and decision_model_batch1_full.ipynb, by default into
decision_model/notebooks/. Each notebook carries unsloth_rows.py and run_metrics.py word for word,
so Colab needs no other file from this repository. Edit those modules or this builder, never a
notebook, then rebuild. decision_model/UNSLOTH_NOTES.md records where every pin comes from.
"""

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_OUT = HERE / "notebooks"
MODULES = ("unsloth_rows.py", "run_metrics.py")
MODES = ("trial", "full")
PLACEHOLDER_SHA256 = "0" * 64

# Pinned on 13 December 2026 UTC.
UNSLOTH_COMMIT = "af8f6be4742b880b79d6f9e2022535c6f741ce7b"
UNSLOTH_ZOO_COMMIT = "751675f9214f9ce4e94d8fc175ebf6f6848aadc9"
PINNED_VERSIONS = {"torch": "2.8.0", "transformers": "5.2.0", "trl": "0.22.2", "codecarbon": "3.3.3"}
MODEL_REPO = "unsloth/Qwen3.5-4B"
MODEL_REVISION = "3764fa359b9082ea5a1e4a5e3ac3aaf6e9671636"
# Each file's size in bytes, and its SHA-256 (large-file storage) or git blob SHA-1 (any other file),
# from the Hugging Face API at MODEL_REVISION.
MODEL_FILES = {
    ".gitattributes": {"size": 1570, "git_sha1": "52373fe24473b1aa44333d318f578ae6bf04b49b"},
    "LICENSE": {"size": 11544, "git_sha1": "f938136e3adacfd92be087f6e113b5d6d97f678f"},
    "README.md": {"size": 77671, "git_sha1": "9eeafc1001bcb0f2b557dcba4dc1ecf0b5c52840"},
    "added_tokens.json": {"size": 904, "git_sha1": "9955816d3da3e9560559861b82fc5a27cff5b364"},
    "chat_template.jinja": {"size": 7992, "git_sha1": "f210a31e5fa2e912432a30e748ac419f72744893"},
    "config.json": {"size": 2756, "git_sha1": "5a7a366c5d98c29a0ca4565b6d679adae1fdab8d"},
    "merges.txt": {"size": 3353273, "git_sha1": "f08945b961d2ec392da209998b51d931f1194f4c"},
    "model.safetensors-00001-of-00002.safetensors": {
        "size": 5329398688,
        "sha256": "26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61",
    },
    "model.safetensors-00002-of-00002.safetensors": {
        "size": 3990429408,
        "sha256": "cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188",
    },
    "model.safetensors.index.json": {"size": 76196, "git_sha1": "fddda6039f7c1d17260c9e923b8a72fd025d9a86"},
    "preprocessor_config.json": {"size": 781, "git_sha1": "484b50c430e48aa6732a3ebb1b72f77cdaf8fc9e"},
    "processor_config.json": {"size": 1300, "git_sha1": "7ad6acdf4203f22b7b990e36ccc3a1fe38563d5e"},
    "special_tokens_map.json": {"size": 876, "git_sha1": "fca0ded4fda885a161deeda0547c114ddbc97093"},
    "tokenizer.json": {
        "size": 19989343,
        "sha256": "87a7830d63fcf43bf241c3c5242e96e62dd3fdc29224ca26fed8ea333db72de4",
    },
    "tokenizer_config.json": {"size": 15714, "git_sha1": "5282bcad8f0118d96887e4ece969793132921ca1"},
    "video_preprocessor_config.json": {"size": 817, "git_sha1": "e32b1d90356f74457edbfca27aa1e121dab7cdc7"},
    "vocab.json": {"size": 5234494, "git_sha1": "b94df23d650b0c60a2264d9de779cb3b7fb8570c"},
}

WHAT_IT_DOES = {
    "trial": (
        "The trial run trains 20 steps and scores only the 50 trial plays, each in every order of its "
        "options. It shows that every step works, and how long a step takes, before the full run."
    ),
    "full": (
        "The full run trains two passes over the training plays, calibrates on the held-out plays, and "
        "scores every held-out play in every order of its options."
    ),
}

INTRO = """# Decision model, batch 1: __TITLE__ run

This notebook trains Unsloth's decision model and scores held-out plays. The model is Qwen3.5-4B with a decision head, trained with LoRA adapters. __WHAT__

Unsloth sorts a question's options by name before the model reads them. Each prediction therefore records the order asked for and the order the model saw.

**Before you run it**

1. Choose Runtime, then Change runtime type, then L4 GPU. The notebook stops on a T4, which lacks bfloat16.
2. In the settings cell, type the rate Colab shows for the card into `CU_PER_HOUR`, in compute units per hour. Type your compute-unit balance into `COMPUTE_UNITS_AT_START`.
3. Press Run all.

Claude has already put the rows file in Google Drive at `MyDrive/decision-model-experiments/batch1/rows_2025_condB.jsonl`. Step 2 of the notebook checks its fingerprint.

**What it writes**

It makes a new folder, `MyDrive/decision-model-experiments/batch1/__MODE___<UTC date and time>UTC`. The folder holds `predictions.jsonl`, `metrics.json`, `train_log.csv`, `versions.json` and, written last, `finished.json`. `finished.json` says "ok", or "failed" with the error text. After a failure the notebook writes `finished.json` and then releases the runtime. After a good run, the last cell releases it.

The notebook checks the rows file's SHA-256 fingerprint and installs pinned versions. It refuses any model file that is Python code, and checks every model file against its pinned fingerprint. It stops at the first difference.

`decision_model/build_notebook.py` builds this notebook from `decision_model/unsloth_rows.py` and `decision_model/run_metrics.py`. Edit those files, not this notebook."""

SETTINGS = """import datetime
import subprocess
import time

START = time.time()
STARTED_UTC = datetime.datetime.now(datetime.timezone.utc)

# The builder sets MODE: "trial" trains 20 steps and scores the trial plays; "full" trains two
# passes, calibrates and scores every held-out play.
MODE = __MODE__

# Type the rate Colab shows for this card, in compute units per hour.
CU_PER_HOUR = None
USD_PER_CU = 0.10
# Type your compute-unit balance before the run.
COMPUTE_UNITS_AT_START = None

EXPECTED_CARD = "L4"
# After a failure, write finished.json and release the runtime, so it stops costing compute units.
RELEASE_RUNTIME_ON_FAILURE = True

ROWS_PATH = "/content/drive/MyDrive/decision-model-experiments/batch1/rows_2025_condB.jsonl"
ROWS_SHA256 = __ROWS_SHA256__
OUT_ROOT = "/content/drive/MyDrive/decision-model-experiments/batch1"
OUT_DIR = f"{OUT_ROOT}/{MODE}_{STARTED_UTC:%m-%d-%Y_%H%M%S}UTC"
FALLBACK_DIR = "/content/run_record"  # finished.json goes here only if Drive is not mounted
MODEL_DIR = "/content/model"

# Training settings, as in Unsloth's Qwen3.5 (4B) decision notebook.
SEED = 3407
MAX_SEQ_LENGTH = 2048
LOAD_IN_4BIT = True
LORA_R = 16
LORA_ALPHA = 16
LORA_DROPOUT = 0
BATCH_SIZE = 8
GRADIENT_ACCUMULATION_STEPS = 4
WARMUP_STEPS = 10
LEARNING_RATE = 2e-4
LR_SCHEDULER = "cosine"
WEIGHT_DECAY = 0.01
TRIAL_STEPS = 20  # the trial run's training steps
FULL_EPOCHS = 2  # the full run's passes over the training plays

if MODE not in ("trial", "full"):
    raise ValueError(f"MODE must be 'trial' or 'full', not {MODE!r}.")

try:
    _smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    _cards = [line for line in _smi.stdout.splitlines() if line.strip()]
except (OSError, subprocess.SubprocessError):
    _cards = []
if not _cards:
    raise RuntimeError(
        "No GPU card found. Choose Runtime, then Change runtime type, then L4 GPU, "
        "and run this cell again."
    )
CARD_NAME, DRIVER_VERSION, CARD_MEMORY = [part.strip() for part in _cards[0].split(",")[:3]]
if "T4" in CARD_NAME:
    raise RuntimeError(
        f"This runtime has a {CARD_NAME}. A T4 lacks bfloat16, so Unsloth trains Qwen3.5 in "
        "float32 there, which is far slower. Choose Runtime, then Change runtime type, then L4 GPU, "
        "and run this cell again."
    )
if EXPECTED_CARD not in CARD_NAME:
    raise RuntimeError(
        f"This runtime has a {CARD_NAME}, not an {EXPECTED_CARD}. Choose the L4 GPU, or set "
        "EXPECTED_CARD to this card's name if you mean to use it, and run this cell again."
    )
if CU_PER_HOUR is None:
    raise ValueError(
        f"Type the rate Colab shows for the {CARD_NAME} into CU_PER_HOUR, in compute units "
        "per hour, and run this cell again."
    )
if COMPUTE_UNITS_AT_START is None:
    print("Note: COMPUTE_UNITS_AT_START is empty, so the run cannot record your starting balance.")
print(f"Mode {MODE}, card {CARD_NAME}, {CU_PER_HOUR} compute units per hour.")
print("Results go to", OUT_DIR)"""

WRITEFILE = "%%writefile {name}\n"

GUARD_SETUP = """import importlib
import os
from pathlib import Path

import run_metrics as rm
import unsloth_rows as ur

importlib.reload(rm)
importlib.reload(ur)


def drive_mounted():
    return os.path.ismount("/content/drive")


def flush_drive():
    if drive_mounted():
        from google.colab import drive

        drive.flush_and_unmount()


def release_runtime():
    from google.colab import runtime

    runtime.unassign()


# Steps 2 to 10 run inside GUARD.step: a failure writes finished.json with the error text.
GUARD = rm.RunGuard(
    OUT_DIR,
    is_mounted=drive_mounted,
    fallback_dir=FALLBACK_DIR,
    flush=flush_drive,
    release=release_runtime if RELEASE_RUNTIME_ON_FAILURE else None,
)
NOT_RECORDED = {}

"""

MOUNT = """from google.colab import drive

drive.mount("/content/drive")
Path(OUT_DIR).mkdir(parents=True, exist_ok=True)  # a re-run from this cell keeps the folder
found = rm.sha256_file(ROWS_PATH)
if found != ROWS_SHA256:
    raise ValueError(
        f"The rows file's SHA-256 is {found}, but this notebook expects {ROWS_SHA256}. "
        "Ask Claude to rebuild the notebook for this rows file."
    )
print("rows file fingerprint matches:", ROWS_PATH)

# Card power and memory, and system memory, every second until the metrics cell.
SAMPLER = rm.Sampler(interval=1.0)
SAMPLER.start()"""

INSTALL = """import dataclasses
import importlib
import importlib.metadata as md
import sys


def run_command(command, check=True):
    print("$", " ".join(command))
    result = subprocess.run(command, capture_output=True, text=True)
    if check and result.returncode != 0:
        raise RuntimeError(
            f"{' '.join(command)} exited with {result.returncode}.\\n"
            f"stdout, end:\\n{result.stdout[-3000:]}\\nstderr, end:\\n{result.stderr[-3000:]}"
        )
    return result


def keep(name):
    try:
        return f"{name}=={md.version(name)}"
    except md.PackageNotFoundError:
        return name


# The guide's install, with Unsloth at the pinned commits and codecarbon added. uv installs into
# this notebook's own Python.
run_command([sys.executable, "-m", "pip", "install", "--upgrade", "-q", "uv"])
run_command([
    "uv", "pip", "install", "--python", sys.executable, "-q",
    f"torch=={PINNED_VERSIONS['torch']}", "triton>=3.3.0", keep("numpy"), keep("pillow"),
    "torchvision", "torchaudio==2.8.0", "bitsandbytes", "xformers==0.0.32.post2",
    f"unsloth_zoo[base] @ git+https://github.com/unslothai/unsloth-zoo@{UNSLOTH_ZOO_COMMIT}",
    f"unsloth[base] @ git+https://github.com/unslothai/unsloth@{UNSLOTH_COMMIT}",
    f"codecarbon=={PINNED_VERSIONS['codecarbon']}",
])
run_command(["uv", "pip", "install", "--python", sys.executable, "-q", "--no-deps", "torchcodec==0.7.0"])
run_command([
    "uv", "pip", "install", "--python", sys.executable, "-q", "--no-deps",
    "tokenizers>=0.22.0,<=0.23.0", f"trl=={PINNED_VERSIONS['trl']}",
])
run_command(["uv", "pip", "install", "--python", sys.executable, "-q", f"transformers=={PINNED_VERSIONS['transformers']}"])
# The guide also installs prebuilt kernel wheels. That step never builds from source, and the run
# goes on without it.
try:
    kernels = run_command(["unsloth", "install-kernels"], check=False)
    INSTALL_KERNELS = {"exit code": kernels.returncode, "output, end": (kernels.stdout + kernels.stderr)[-2000:]}
except OSError as error:
    INSTALL_KERNELS = {"error": repr(error)}
run_command(["uv", "pip", "install", "--python", sys.executable, "-q", "--no-deps", "torchao>=0.16.0"])
importlib.invalidate_caches()

PACKAGES = rm.package_versions()
problems = rm.check_versions(PACKAGES, PINNED_VERSIONS)
INSTALLED_COMMITS = {}
for name, wanted in (("unsloth", UNSLOTH_COMMIT), ("unsloth_zoo", UNSLOTH_ZOO_COMMIT)):
    try:
        found = rm.vcs_commit(md.distribution(name).read_text("direct_url.json"))
    except md.PackageNotFoundError:
        found = None
        problems.append(f"{name} is not installed")
    INSTALLED_COMMITS[name] = found
    if found is None:
        NOT_RECORDED[f"{name} installed commit"] = "the installer recorded no commit"
    elif found != wanted:
        problems.append(f"{name} was installed from commit {found}; pinned {wanted}")
if problems:
    raise RuntimeError("The installed versions differ from the pins:\\n" + "\\n".join(problems))
print("installed:", {name: PACKAGES.get(rm.normalized(name)) for name in PINNED_VERSIONS})

# CodeCarbon is a second opinion on energy, with one tracker around training and one around
# scoring. Offline mode with the USA as the country, as in the earlier study's notebooks; the
# paper's carbon factor (384 g per kWh) is applied in run_metrics. If a tracker fails, the run
# goes on and says so.
CODECARBON = {}


def start_tracker(phase):
    try:
        from codecarbon import OfflineEmissionsTracker

        tracker = OfflineEmissionsTracker(
            country_iso_code="USA",
            tracking_mode="machine",
            measure_power_secs=1,
            project_name=f"decision_model_batch1_{MODE}_{phase}",
            output_dir=OUT_DIR,
            output_file=f"codecarbon_{phase}.csv",
            log_level="error",
        )
        tracker.start()
        return tracker
    except Exception as error:
        NOT_RECORDED[f"codecarbon, {phase}"] = f"CodeCarbon did not start: {error!r}"
        print(NOT_RECORDED[f"codecarbon, {phase}"])
        return None


def stop_tracker(tracker, phase):
    if tracker is None:
        return
    try:
        tracker.stop()
        data = tracker.final_emissions_data
        CODECARBON[phase] = dataclasses.asdict(data) if dataclasses.is_dataclass(data) else dict(vars(data))
    except Exception as error:
        NOT_RECORDED[f"codecarbon, {phase}"] = f"CodeCarbon did not stop cleanly: {error!r}"
        print(NOT_RECORDED[f"codecarbon, {phase}"])"""

MODEL = """from huggingface_hub import HfApi, snapshot_download

info = HfApi().model_info(MODEL_REPO, revision=MODEL_REVISION, files_metadata=True)
if info.sha != MODEL_REVISION:
    raise RuntimeError(f"Hugging Face returned revision {info.sha}, not the pinned {MODEL_REVISION}.")
problems = rm.check_listing([sibling.rfilename for sibling in info.siblings], MODEL_FILES)
if problems:
    raise RuntimeError("The model repository differs from the pinned list:\\n" + "\\n".join(problems))
DOWNLOAD_START = time.time()
snapshot_download(
    MODEL_REPO, revision=MODEL_REVISION, local_dir=MODEL_DIR, allow_patterns=sorted(MODEL_FILES)
)
problems = rm.check_model_files(MODEL_DIR, MODEL_FILES)
if problems:
    raise RuntimeError("The downloaded model differs from the pins:\\n" + "\\n".join(problems))
DOWNLOAD_END = time.time()
print(f"every model file matches its pinned size and fingerprint ({DOWNLOAD_END - DOWNLOAD_START:.0f} s)")

from unsloth import DecisionTrainer, FastDecisionModel, is_bfloat16_supported

import torch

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
    random_state=SEED,
)
LOAD_END = time.time()
print(f"model loaded ({LOAD_END - DOWNLOAD_END:.0f} s)")"""

ROWS = """ROWS = ur.read_rows(ROWS_PATH)
ur.check_rows(ROWS)
DATA = {"counts": ur.counts(ROWS)}
SCORE_LABELS, score_rows = ur.scoring_rows(ROWS, trial_only=(MODE == "trial"))

TRAIN_ITEMS, train_report = FastDecisionModel.build_dataset(ur.training_rows(ROWS), tokenizer, model)
HELDOUT_ITEMS, heldout_report = FastDecisionModel.build_dataset(ur.heldout_rows(ROWS), tokenizer, model)
SCORE_ITEMS, score_report = FastDecisionModel.build_dataset(score_rows, tokenizer, model)
DATA["build_dataset"] = {"train": train_report, "heldout": heldout_report, "scoring": score_report}
for name, report in DATA["build_dataset"].items():
    if report["skipped"]:
        raise RuntimeError(f"build_dataset skipped {report['skipped']} {name} decisions: {report['reason']}")
if [item["row"] for item in SCORE_ITEMS] != list(range(len(score_rows))):
    raise RuntimeError("build_dataset did not return one item per scoring row, in order.")
DATA["prompt_variety"] = rm.prompt_variety(
    (label["play_key"], item["input_ids"]) for label, item in zip(SCORE_LABELS, SCORE_ITEMS)
)
print(DATA["counts"])
print(f"{len(TRAIN_ITEMS)} training rows, {len(HELDOUT_ITEMS)} held-out rows, {len(SCORE_ITEMS)} decisions to score")
print("distinct prompts per play:", DATA["prompt_variety"])"""

TRAIN = """from transformers import TrainerCallback, TrainingArguments


class StepTimes(TrainerCallback):
    def __init__(self):
        self.seconds, self.began = {}, None

    def on_step_begin(self, args, state, control, **kwargs):
        self.began = time.time()

    def on_step_end(self, args, state, control, **kwargs):
        if self.began is not None:
            self.seconds[state.global_step] = time.time() - self.began


STEP_TIMES = StepTimes()
length = {"max_steps": TRIAL_STEPS} if MODE == "trial" else {"num_train_epochs": FULL_EPOCHS}
trainer = DecisionTrainer(
    model=model,
    processing_class=tokenizer,
    train_dataset=TRAIN_ITEMS,
    eval_dataset=HELDOUT_ITEMS,
    callbacks=[STEP_TIMES],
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
        output_dir="/content/outputs",
        report_to="none",
        seed=SEED,
        **length,
    ),
)
tracker = start_tracker("training")
TRAIN_START = time.time()
TRAIN_STATS = trainer.train()
TRAIN_END = time.time()
stop_tracker(tracker, "training")
TRAIN_STEPS = trainer.state.global_step
TRAIN_LOG = rm.train_log_rows(trainer.state.log_history, STEP_TIMES.seconds)
EVAL_LOG = rm.eval_log_rows(trainer.state.log_history)
print(f"{TRAIN_STEPS} steps in {TRAIN_END - TRAIN_START:.0f} s")"""

CALIBRATE = """CALIBRATION, CALIBRATE_START, CALIBRATE_END = None, None, None
if MODE == "full":
    CALIBRATE_START = time.time()
    CALIBRATION = FastDecisionModel.calibrate(model, tokenizer, HELDOUT_ITEMS)
    CALIBRATE_END = time.time()
    CALIBRATION["head_temperature"] = model.decision_config.get("head_temperature")
    CALIBRATION["temperature"] = model.decision_config.get("temperature")
    print(CALIBRATION)
else:
    print("Trial run: no calibration.")"""

PREDICT = """from unsloth.models._decision_common import _served_temperatures
from unsloth.models.decision import _clef_logits

# _clef_logits is the scoring that evaluate() and calibrate() use. Unlike predict(), it keeps the
# probabilities unrounded, and each item carries its prompt's token ids. The timing covers batching
# and the forward pass; build_dataset tokenized the prompt beforehand.
FastDecisionModel.for_inference(model)
pad_id = getattr(tokenizer, "tokenizer", tokenizer).pad_token_id
PREDICTIONS = []
tracker = start_tracker("scoring")
PREDICT_START = time.time()
for label, item in zip(SCORE_LABELS, SCORE_ITEMS):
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
    PREDICTIONS.append(
        rm.prediction_record(
            label["play_key"], label["order"], names, rm.softmax_named(names, scores), calibrated,
            seconds, len(item["input_ids"]),
        )
    )
PREDICT_END = time.time()
stop_tracker(tracker, "scoring")
print(f"{len(PREDICTIONS)} decisions in {PREDICT_END - PREDICT_START:.0f} s")"""

METRICS = """import json
import resource

RUN_END = time.time()
SAMPLER.stop()
if SAMPLER.errors:
    NOT_RECORDED["some card readings"] = f"{len(SAMPLER.errors)} readings failed, first: {SAMPLER.errors[0]}"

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
            "torchao", "tokenizers", "huggingface-hub", "unsloth", "unsloth-zoo", "codecarbon",
        )
    },
    "unsloth_commit": UNSLOTH_COMMIT,
    "unsloth_zoo_commit": UNSLOTH_ZOO_COMMIT,
    "installed_commits": INSTALLED_COMMITS,
    "model": MODEL_REPO,
    "model_revision": MODEL_REVISION,
    "load_in_4bit, asked": LOAD_IN_4BIT,
    "load_in_4bit, model config": model.decision_config.get("load_in_4bit"),
    "training": {
        "seed": SEED, "max_seq_length": MAX_SEQ_LENGTH, "lora_r": LORA_R, "lora_alpha": LORA_ALPHA,
        "lora_dropout": LORA_DROPOUT, "batch_size": BATCH_SIZE,
        "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS, "warmup_steps": WARMUP_STEPS,
        "learning_rate": LEARNING_RATE, "lr_scheduler": LR_SCHEDULER, "weight_decay": WEIGHT_DECAY,
        "length": length,
    },
}
DATA["calibration"] = CALIBRATION
DATA["eval_log"] = EVAL_LOG
METRICS = rm.build_metrics(
    mode=MODE,
    times={
        "run_start": START, "run_end": RUN_END,
        "train_start": TRAIN_START, "train_end": TRAIN_END,
        "calibrate_start": CALIBRATE_START, "calibrate_end": CALIBRATE_END,
        "predict_start": PREDICT_START, "predict_end": PREDICT_END,
    },
    samples=SAMPLER.samples,
    train_steps=TRAIN_STEPS,
    step_seconds=STEP_TIMES.seconds,
    predictions=PREDICTIONS,
    cu_per_hour=CU_PER_HOUR,
    usd_per_cu=USD_PER_CU,
    compute_units_at_start=COMPUTE_UNITS_AT_START,
    setup=SETUP,
    data=DATA,
    torch_peaks={"allocated": torch.cuda.max_memory_allocated(), "reserved": torch.cuda.max_memory_reserved()},
    process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    codecarbon=CODECARBON,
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
print(json.dumps({key: METRICS[key] for key in ("seconds", "card_energy", "energy_comparison", "cost")}, indent=1))"""

WRITE = """out = Path(OUT_DIR)
rm.write_jsonl(out / "predictions.jsonl", PREDICTIONS)
rm.write_json(out / "metrics.json", METRICS)
rm.write_csv(out / "train_log.csv", TRAIN_LOG, rm.TRAIN_LOG_FIELDS)
rm.write_json(out / "versions.json", VERSIONS)
if MODE == "full":
    # The LoRA adapters, the decision head and its calibration, as Unsloth's own notebook saves them,
    # so later batches can score the trained model again without training it again.
    model.save_pretrained(str(out / "model"))
GUARD.finish_ok()  # finished.json, written last
print("saved to", out)"""

UNMOUNT = """

drive.flush_and_unmount()
print("Drive flushed and unmounted.")"""

END_NOTE = (
    "Read your compute-unit balance in Colab and tell Claude, with the name of the run folder. "
    "The next cell releases the runtime, so it stops costing compute units."
)

END = """from google.colab import runtime

runtime.unassign()"""


def _lines(text):
    lines = text.split("\n")
    return [line + "\n" for line in lines[:-1]] + [lines[-1]]


def markdown(text):
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(text)}


def code(text):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(text),
    }


def guarded(step, body):
    """The body inside `with GUARD.step(step):`, so a failure writes finished.json."""
    indented = "\n".join("    " + line if line.strip() else "" for line in body.split("\n"))
    return f"with GUARD.step({step!r}):\n{indented}"


def pins_text():
    lines = [
        "# Pinned on 13 December 2026 UTC. decision_model/UNSLOTH_NOTES.md says where each pin comes from.",
        f"UNSLOTH_COMMIT = {json.dumps(UNSLOTH_COMMIT)}",
        f"UNSLOTH_ZOO_COMMIT = {json.dumps(UNSLOTH_ZOO_COMMIT)}",
        f"PINNED_VERSIONS = {json.dumps(PINNED_VERSIONS)}",
        f"MODEL_REPO = {json.dumps(MODEL_REPO)}",
        f"MODEL_REVISION = {json.dumps(MODEL_REVISION)}",
        "# Each file's size in bytes, and its SHA-256 (large-file storage) or git blob SHA-1 (any other file).",
        "MODEL_FILES = {",
    ]
    lines += [f"    {json.dumps(name)}: {json.dumps(pin)}," for name, pin in sorted(MODEL_FILES.items())]
    lines.append("}")
    return "\n".join(lines)


def settings_text(mode, rows_sha256):
    return SETTINGS.replace("__MODE__", json.dumps(mode)).replace("__ROWS_SHA256__", json.dumps(rows_sha256))


def module_cell_text(name):
    return WRITEFILE.format(name=name) + (HERE / name).read_text(encoding="utf-8")


def check_sha256(text):
    text = text.strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", text):
        raise ValueError(f"a SHA-256 is 64 hexadecimal characters, not {text!r}")
    return text


def build(mode, rows_sha256):
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
    rows_sha256 = check_sha256(rows_sha256)
    intro = (
        INTRO.replace("__TITLE__", mode)
        .replace("__WHAT__", WHAT_IT_DOES[mode])
        .replace("__MODE__", mode)
    )
    return {
        "cells": [
            markdown(intro),
            code(settings_text(mode, rows_sha256)),
            code(pins_text()),
            *[code(module_cell_text(name)) for name in MODULES],
            code(GUARD_SETUP + guarded("2 mount Drive and check the rows file", MOUNT)),
            code(guarded("3 install the pinned packages", INSTALL)),
            code(guarded("4 download, check and load the model", MODEL)),
            code(guarded("5 turn our rows into Unsloth's rows", ROWS)),
            code(guarded("6 train", TRAIN)),
            code(guarded("7 calibrate on the held-out plays", CALIBRATE)),
            code(guarded("8 score the held-out plays in every order", PREDICT)),
            code(guarded("9 gather the metrics", METRICS)),
            code(guarded("10 write the results", WRITE) + UNMOUNT),
            markdown(END_NOTE),
            code(END),
        ],
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "L4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,  # 4, not 5: version 5 needs an id on every cell
    }


def text_of(notebook):
    return json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"


def notebook_name(mode):
    return f"decision_model_batch1_{mode}.ipynb"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rows-sha256", required=True, help="the rows file's SHA-256, 64 hex characters")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="folder for the two notebooks")
    args = parser.parse_args(argv)
    try:
        rows_sha256 = check_sha256(args.rows_sha256)
    except ValueError as error:
        parser.error(str(error))
    args.out.mkdir(parents=True, exist_ok=True)
    for mode in MODES:
        path = args.out / notebook_name(mode)
        path.write_text(text_of(build(mode, rows_sha256)), encoding="utf-8")
        print("wrote", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
