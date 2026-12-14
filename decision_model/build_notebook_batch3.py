"""Build batch 3's two Colab notebooks: our own decision model, with no Unsloth code.

    python3 -I decision_model/build_notebook_batch3.py --rows-sha256 <hex> [--out <folder>]

writes decision_model_batch3_trial.ipynb and decision_model_batch3_full.ipynb, by default into
decision_model/notebooks/. Both run own_build.RUNS[mode] on Condition B's rows: the untrained
letter design first, then the letter design trained with LoRA, then the frozen-model design.

It reuses the setup cells of batches 1 and 2 (the form boxes, the card checks, the guard, the
mount, the download and the metrics) and replaces Unsloth's install, loading, training and scoring
with own_build.py. Each change to an earlier cell must find its text exactly once, so a change to
those cells stops this build instead of slipping through.
"""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __package__ in (None, ""):  # run as a script: python -I puts no folder of ours on the path
    sys.path.insert(0, str(HERE.parent))

from decision_model import build_notebook as bn  # noqa: E402
from decision_model import build_notebook_batch2 as b2  # noqa: E402
from decision_model import own_build as ob  # noqa: E402

DEFAULT_OUT = bn.DEFAULT_OUT
MODULES = ("unsloth_rows.py", "run_metrics.py", "batch_runs.py", "own_build.py")
MODES = bn.MODES
DRIVE_FOLDER = "/content/drive/MyDrive/decision-model-experiments/batch3"
TRIAL_STEPS = 10
# The versions Colab installed under Unsloth in batch 2's full run (versions.json), so only the
# design changes. numpy and pillow stay at Colab's own versions, as in batches 1 and 2.
PINNED_VERSIONS = {
    "torch": "2.8.0",
    "torchvision": "0.23.0",
    "torchaudio": "2.8.0",
    "triton": "3.4.0",
    "transformers": "5.2.0",
    "peft": "0.22.0",
    "accelerate": "1.16.0",
    "bitsandbytes": "0.51.0",
    "tokenizers": "0.22.2",
    "huggingface-hub": "1.33.0",
    "safetensors": "0.8.0",
    "codecarbon": "3.3.3",
}
swap = b2.swap

WHAT_IT_DOES = {
    "trial": (
        "The trial scores the untrained model on the 50 trial plays, trains the letter design for 10 "
        "steps with seed 3407, and fits the frozen-model layer on 200 training plays. It shows that "
        "every part works, and how long a training step takes, before the full run."
    ),
    "full": (
        "The full run makes seven runs in turn: the untrained letter design; the letter design trained "
        "with LoRA, with seeds 3407, 3408 and 3409; and the frozen-model design with the same three "
        "seeds. Each trained run trains on the 2,704 training plays and scores the 651 held-out plays."
    ),
}

INTRO = """# Decision model, batch 3: __TITLE__ run

This notebook builds a decision model ourselves, with the Hugging Face libraries and no Unsloth code, on Condition B's inputs. The model is Qwen3.5-4B, loaded in 4-bit numbers. The prompt lists each play's actions as A, B and C, and the model's own probability for each letter chooses the action. __WHAT__

**The two designs**

1. *The letter design* reads the model's probability for each letter. Its trained runs add LoRA adapters and train them with cross entropy over each play's letters.
2. *The frozen-model design* keeps the model as downloaded. It records the model's last 2,560 numbers at the end of each prompt, and one layer of 7,683 weights turns them into a score for each action.

**Before you run it**

1. Choose Runtime, then Change runtime type, then L4 GPU. The notebook stops on a T4, which lacks bfloat16.
2. In the first code cell, type two numbers into the boxes on its right: the rate Colab shows for the card, in compute units per hour, and your compute-unit balance. The notebook stops at once if the rate is not a number above 0.
3. Press Run all.

Claude has already put the rows file in Google Drive, in `MyDrive/decision-model-experiments/batch3/`. Step 2 of the notebook checks its fingerprint.

**What it writes**

It makes a new folder, `MyDrive/decision-model-experiments/batch3/__MODE___<UTC date and time>UTC`, with one subfolder per run, such as `letter_seed3407`. Each run's subfolder holds `predictions.jsonl`, `metrics.json`, its own `finished.json` and, where it applies, `train_log.csv`, `features.pt`, `head.json` or, in the full run, the trained adapters in `model/`. The main folder holds `batch_metrics.json`, `versions.json` and, written last, `finished.json`. That file says "ok", or "failed" with the step and the error text. A failure stops the notebook; the runs that finished keep their results. After a failure the notebook writes `finished.json` and then releases the runtime. After a good run, the last cell releases it.

The notebook checks the rows file's SHA-256 fingerprint and installs pinned versions. It refuses any model file that is Python code, and checks every model file against its pinned fingerprint. It stops at the first difference.

`decision_model/build_notebook_batch3.py` builds this notebook from the cells of batches 1 and 2 and from `decision_model/own_build.py`, `decision_model/unsloth_rows.py`, `decision_model/run_metrics.py` and `decision_model/batch_runs.py`. Edit those files, not this notebook."""


def settings_text(mode, rows_sha256):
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
        """# The builder sets MODE and RUNS. "trial" scores the 50 trial plays, trains the letter design 10
# steps and fits the frozen-model layer on 200 training plays; "full" makes seven runs on every play.
MODE = __MODE__
RUNS = __RUNS__  # (design, seed), in order; the untrained run has no seed""",
    )
    text = swap(
        text,
        """ROWS_PATH = "/content/drive/MyDrive/decision-model-experiments/batch1/rows_2025_condB.jsonl"
ROWS_SHA256 = __ROWS_SHA256__
OUT_ROOT = "/content/drive/MyDrive/decision-model-experiments/batch1\"""",
        f"""ROWS_PATH = "{DRIVE_FOLDER}/rows_2025_condB.jsonl"
ROWS_SHA256 = __ROWS_SHA256__
OUT_ROOT = "{DRIVE_FOLDER}\"""",
    )
    text = swap(
        text,
        "# Training settings, as in Unsloth's Qwen3.5 (4B) decision notebook.\nSEED = 3407\n",
        "# Training settings, batch 1's, from Unsloth's Qwen3.5 (4B) decision notebook; each run sets its\n"
        "# own seed. MAX_SEQ_LENGTH is a check here: no prompt may be longer.\n",
    )
    text = swap(
        text,
        "TRIAL_STEPS = 20  # the trial run's training steps",
        f"TRIAL_STEPS = {TRIAL_STEPS}  # the trial's training steps for the letter design\n"
        f"TRIAL_HEAD_TRAIN_PLAYS = {ob.TRIAL_HEAD_TRAIN_PLAYS}  # the trial fits the frozen-model layer on these",
    )
    text = swap(text, 'print(f"Mode {MODE}, card', 'print(f"Mode {MODE}, {len(RUNS)} runs, card')
    return (
        text.replace("__MODE__", json.dumps(mode))
        .replace("__RUNS__", repr([list(run) for run in ob.RUNS[mode]]))  # Python, not JSON: None
        .replace("__ROWS_SHA256__", json.dumps(rows_sha256))
    )


def pins_text():
    lines = [
        "# Pinned on 14 December 2026 UTC: batch 2's installed versions and batches 1 and 2's model.",
        f"PINNED_VERSIONS = {json.dumps(PINNED_VERSIONS)}",
        f"MODEL_REPO = {json.dumps(bn.MODEL_REPO)}",
        f"MODEL_REVISION = {json.dumps(bn.MODEL_REVISION)}",
        "# Each file's size in bytes, and its SHA-256 (large-file storage) or git blob SHA-1 (any other file).",
        "MODEL_FILES = {",
    ]
    lines += [f"    {json.dumps(name)}: {json.dumps(pin)}," for name, pin in sorted(bn.MODEL_FILES.items())]
    lines.append("}")
    return "\n".join(lines)


GUARD_SETUP = swap(
    swap(
        bn.GUARD_SETUP,
        "import run_metrics as rm\nimport unsloth_rows as ur\n\nimportlib.reload(rm)\nimportlib.reload(ur)\n",
        "import batch_runs as br\nimport own_build as ob\nimport run_metrics as rm\nimport unsloth_rows as ur\n\n"
        "importlib.reload(rm)\nimportlib.reload(ur)\nimportlib.reload(br)\nimportlib.reload(ob)\n",
    ),
    "# Steps 2 to 10 run inside GUARD.step",
    "# Steps 2 to 7 run inside GUARD.step",
)

MOUNT = swap(
    bn.MOUNT,
    'print("rows file fingerprint matches:", ROWS_PATH)',
    'print("rows file fingerprint matches:", ROWS_PATH)\nob.check_runs(RUNS)\nbr.check_rate(CU_PER_HOUR)',
)

_TRACKERS = b2.INSTALL[b2.INSTALL.index("# CodeCarbon is a second opinion on energy"):]
_TRACKERS = swap(_TRACKERS, 'project_name=f"decision_model_batch2_', 'project_name=f"decision_model_batch3_')
_HELPERS = bn.INSTALL[: bn.INSTALL.index("# The guide's install")]

# What loading, training and scoring import. transformers.modeling_utils pulls in every quantizer,
# which is where the trial of 14 December 2026 failed.
IMPORT_CHECK = (
    "import torch, accelerate, bitsandbytes, peft, transformers; "
    "import transformers.modeling_utils; "
    "from transformers import AutoConfig, AutoTokenizer, BitsAndBytesConfig; "
    "from transformers.models.qwen3_5 import modeling_qwen3_5; "
    "from peft import LoraConfig, get_peft_model"
)

INSTALL = _HELPERS + """# Our own build's install: the Hugging Face libraries at the versions batch 2 installed, and no
# Unsloth. uv installs into this notebook's own Python.
P = PINNED_VERSIONS
run_command([sys.executable, "-m", "pip", "install", "--upgrade", "-q", "uv"])
run_command([
    "uv", "pip", "install", "--python", sys.executable, "-q",
    *[f"{name}=={P[name]}" for name in (
        "torch", "torchvision", "torchaudio", "triton", "transformers", "peft", "accelerate",
        "bitsandbytes", "tokenizers", "huggingface-hub", "safetensors", "codecarbon",
    )],
    keep("numpy"), keep("pillow"),
])
# No torchao: this build never uses it, and transformers imports any torchao it finds when it loads
# a model. In the trial of 14 December 2026, torchao 0.18.0 needed a newer torch than 2.8.0
# (torch.nn.functional.ScalingType) and stopped the model's loading.
run_command(["uv", "pip", "uninstall", "--python", sys.executable, "-q", "torchao"], check=False)
importlib.invalidate_caches()

PACKAGES = rm.package_versions()
problems = rm.check_versions(PACKAGES, PINNED_VERSIONS)
if any(name.startswith("unsloth") for name in PACKAGES):
    problems.append("an Unsloth package is installed; batch 3 uses no Unsloth code")
if "torchao" in PACKAGES:
    problems.append(f"torchao {PACKAGES['torchao']} is still installed; batch 3 removes it")
if problems:
    raise RuntimeError("The installed versions differ from the pins:\\n" + "\\n".join(problems))
print("installed:", {name: PACKAGES.get(rm.normalized(name)) for name in PINNED_VERSIONS})
# Import what loading the model needs, in a separate Python, so an import that fails stops the
# notebook here, before the model's 9 GB download.
IMPORT_CHECK = __IMPORT_CHECK__
run_command([sys.executable, "-c", IMPORT_CHECK])
print("the libraries import cleanly")

""".replace("__IMPORT_CHECK__", repr(IMPORT_CHECK)) + _TRACKERS

DOWNLOAD = b2.DOWNLOAD

ONE_RUN = """import gc
import json
import resource

import torch
import transformers

ROWS = ur.read_rows(ROWS_PATH)
ur.check_rows(ROWS)
TRIAL = MODE == "trial"
# The plays each part uses, in file order. The letter design trains on every training play (the
# trial stops after TRIAL_STEPS steps); the frozen-model layer trains on 200 of them in the trial.
EXAMPLES = {
    "letter_train": ob.examples(ROWS, "train"),
    "score": ob.examples(ROWS, "heldout", trial_only=TRIAL),
}
EXAMPLES["head_train"] = EXAMPLES["letter_train"][:TRIAL_HEAD_TRAIN_PLAYS] if TRIAL else EXAMPLES["letter_train"]

TOKENIZER = transformers.AutoTokenizer.from_pretrained(MODEL_DIR)
PAD_ID = TOKENIZER.pad_token_id if TOKENIZER.pad_token_id is not None else TOKENIZER.eos_token_id
IDS = {part: ob.encode(TOKENIZER, EXAMPLES[part]) for part in ("letter_train", "score")}
IDS["head_train"] = IDS["letter_train"][: len(EXAMPLES["head_train"])]  # the same plays, in the same order
LONGEST = max(len(ids) for part in IDS.values() for ids in part)
if LONGEST > MAX_SEQ_LENGTH:
    raise RuntimeError(f"a prompt has {LONGEST} word pieces, more than MAX_SEQ_LENGTH {MAX_SEQ_LENGTH}")
# Each letter must be one word piece after every prompt, the same one each time.
letter_sets = {
    tuple(ob.letter_token_ids(TOKENIZER, example))
    for example in EXAMPLES["letter_train"] + EXAMPLES["score"]
}
if len(letter_sets) != 1:
    raise RuntimeError(f"the letters' word pieces differ between prompts: {sorted(letter_sets)}")
LETTER_IDS = list(letter_sets.pop())
DATA_COMMON = {
    "rows_file": ROWS_PATH,
    "rows_sha256": ROWS_SHA256,
    "counts": ur.counts(ROWS),
    "plays": {part: len(examples) for part, examples in EXAMPLES.items()},
    "prompt word pieces, longest": LONGEST,
    "letter word pieces": dict(zip(ob.LETTERS, LETTER_IDS)),
    "prompt, first held-out play": ob.prompt_text(TOKENIZER, EXAMPLES["score"][0]),
}
print(json.dumps({key: DATA_COMMON[key] for key in ("plays", "prompt word pieces, longest", "letter word pieces")}))
print(DATA_COMMON["prompt, first held-out play"])


def kernels_available():
    \"\"\"Whether transformers finds the fast kernels for Qwen3.5's linear-attention layers.\"\"\"
    try:
        from transformers.utils import import_utils
    except ImportError as error:
        return {"error": repr(error)}
    found = {}
    for name in ("is_flash_linear_attention_available", "is_causal_conv1d_available"):
        check = getattr(import_utils, name, None)
        found[name] = None if check is None else bool(check())
    return found


header = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
SETUP = {
    "card": CARD_NAME,
    "card_memory": CARD_MEMORY,
    "driver": DRIVER_VERSION,
    "cuda, driver": rm.parse_cuda_version(header),
    "cuda, torch": torch.version.cuda,
    "cudnn": torch.backends.cudnn.version(),
    "bfloat16": torch.cuda.is_bf16_supported(),
    "python": sys.version.split()[0],
    "packages": {name: PACKAGES.get(rm.normalized(name)) for name in PINNED_VERSIONS},
    "linear-attention kernels": kernels_available(),
    "model": MODEL_REPO,
    "model_revision": MODEL_REVISION,
    "load_in_4bit": True,
    "lora target modules, Unsloth's": ob.LORA_TARGET_MODULES,
    "kept in 16-bit, Unsloth's list": list(ob.KEEP_16_BIT),
}
if not SETUP["bfloat16"]:
    raise RuntimeError("This card lacks bfloat16; choose the L4 GPU.")
# What the untrained run records for the frozen-model design.
FEATURES = {}


def fresh_card():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return torch.cuda.memory_allocated()


def calibrated(examples, score_lists):
    \"\"\"Unsloth's two-fold cross-check of a temperature, and the temperature fitted on every play.\"\"\"
    check = ob.cross_check(score_lists, [example["gold_index"] for example in examples])
    return check, (None if check is None else check["temperature"])


def predictions_of(examples, score_lists, seconds, tokens, temperature):
    return [
        ob.prediction(example, scores, s, n, temperature)
        for example, scores, s, n in zip(examples, score_lists, seconds, tokens)
    ]


def untrained(name, run_dir, times, data, not_recorded, codecarbon):
    \"\"\"Run 0: the letter design as downloaded. It also records the frozen-model design's numbers.\"\"\"
    model, tokenizer, architecture = ob.load_model(MODEL_DIR)
    times["load_end"] = time.time()
    times["train_start"] = times["train_end"] = times["load_end"]  # it trains nothing
    data["architecture"] = architecture
    data["layers"] = ob.layer_census(model)
    data["reading check"] = ob.check_reading(model, IDS["score"][:BATCH_SIZE], PAD_ID, LETTER_IDS)
    not_recorded["codecarbon, training"] = "the untrained run trains nothing"
    tracker = start_tracker("scoring", name, run_dir, not_recorded)
    times["predict_start"] = time.time()
    reads = ob.score_one_by_one(model, IDS["score"], PAD_ID, LETTER_IDS, features=True)
    times["predict_end"] = time.time()
    stop_tracker(tracker, "scoring", codecarbon, not_recorded)
    # The training plays' numbers, in batches and untimed per play, for the frozen-model layer.
    times["features_start"] = time.time()
    train_features = ob.read_batched(model, IDS["head_train"], PAD_ID, LETTER_IDS, batch_size=BATCH_SIZE)
    times["features_end"] = time.time()
    data["recording the training plays' numbers"] = {
        "plays": len(IDS["head_train"]),
        "seconds": times["features_end"] - times["features_start"],
        "card_wh": rm.watt_hours(rm.integrate_joules(
            SAMPLER.samples, "card_watts", times["features_start"], times["features_end"]
        )),
    }
    forward_seconds = [read["seconds"] for read in reads]
    forward_wh = rm.integrate_joules(SAMPLER.samples, "card_watts", times["predict_start"], times["predict_end"])
    FEATURES.update({
        "forward pass per decision, untrained run": {
            "seconds_mean": sum(forward_seconds) / len(forward_seconds),
            "card_wh": rm.watt_hours(rm.per_decision(forward_wh, len(reads))),
            "usd": rm.cost_usd(sum(forward_seconds) / len(forward_seconds), CU_PER_HOUR, USD_PER_CU),
        },
        "train": train_features,
        "score": torch.stack([read["hidden"] for read in reads]),
        "score_seconds": [read["seconds"] for read in reads],
        "recording": data["recording the training plays' numbers"],
    })
    torch.save(
        {
            "train_keys": [example["play_key"] for example in EXAMPLES["head_train"]],
            "train": train_features,
            "score_keys": [example["play_key"] for example in EXAMPLES["score"]],
            "score": FEATURES["score"],
        },
        run_dir / "features.pt",
    )
    scores = [read["scores"][: len(example["names"])] for read, example in zip(reads, EXAMPLES["score"])]
    data["calibration"], temperature = calibrated(EXAMPLES["score"], scores)
    predictions = predictions_of(
        EXAMPLES["score"], scores, [read["seconds"] for read in reads],
        [read["prompt_tokens"] for read in reads], temperature,
    )
    del model
    return predictions, [], {}, 0


def letter(name, run_dir, times, data, not_recorded, codecarbon, seed):
    \"\"\"The letter design trained with LoRA.\"\"\"
    model, tokenizer, architecture = ob.load_model(MODEL_DIR)
    model, data["lora"] = ob.add_lora(model, seed, LORA_R, LORA_ALPHA, LORA_DROPOUT)
    times["load_end"] = time.time()
    data["architecture"] = architecture
    examples = EXAMPLES["letter_train"]
    tracker = start_tracker("training", name, run_dir, not_recorded)
    times["train_start"] = time.time()
    log, step_seconds = ob.train_letters(
        model, IDS["letter_train"], [ob.letter_allowed(example) for example in examples],
        [example["gold_index"] for example in examples], LETTER_IDS, PAD_ID,
        seed=seed, batch_size=BATCH_SIZE, accumulation=GRADIENT_ACCUMULATION_STEPS, passes=FULL_EPOCHS,
        learning_rate=LEARNING_RATE, warmup_steps=WARMUP_STEPS, weight_decay=WEIGHT_DECAY,
        max_steps=TRIAL_STEPS if TRIAL else None,
    )
    times["train_end"] = time.time()
    stop_tracker(tracker, "training", codecarbon, not_recorded)
    data["last_train_loss"] = log[-1]["loss"] if log else None
    data["reading check, after training"] = ob.check_reading(model, IDS["score"][:BATCH_SIZE], PAD_ID, LETTER_IDS)
    tracker = start_tracker("scoring", name, run_dir, not_recorded)
    times["predict_start"] = time.time()
    reads = ob.score_one_by_one(model, IDS["score"], PAD_ID, LETTER_IDS)
    times["predict_end"] = time.time()
    stop_tracker(tracker, "scoring", codecarbon, not_recorded)
    scores = [read["scores"][: len(example["names"])] for read, example in zip(reads, EXAMPLES["score"])]
    data["calibration"], temperature = calibrated(EXAMPLES["score"], scores)
    predictions = predictions_of(
        EXAMPLES["score"], scores, [read["seconds"] for read in reads],
        [read["prompt_tokens"] for read in reads], temperature,
    )
    if not TRIAL:
        # The LoRA adapters only, so later batches can score the trained model again.
        model.save_pretrained(str(run_dir / "model"))
    del model
    return predictions, rm.train_log_rows(log, step_seconds), step_seconds, len(log)


def frozen(name, run_dir, times, data, not_recorded, codecarbon, seed):
    \"\"\"The frozen-model design: one layer on the numbers the untrained run recorded.\"\"\"
    if not FEATURES:
        raise RuntimeError("the frozen-model design needs the untrained run's numbers; run it first")
    times["load_end"] = time.time()
    examples = EXAMPLES["head_train"]
    tracker = start_tracker("training", name, run_dir, not_recorded)
    times["train_start"] = time.time()
    layer = ob.train_frozen_layer(
        FEATURES["train"], [ob.action_allowed(example) for example in examples],
        [ob.action_gold(example) for example in examples], [example["game_id"] for example in examples], seed,
    )
    times["train_end"] = time.time()
    stop_tracker(tracker, "training", codecarbon, not_recorded)
    data["layer"] = {
        key: layer[key]
        for key in ("strength", "strength at an end of the range", "cross-check loss by strength", "folds")
    }
    data["decision seconds and energy"] = (
        "Each decision needs the model's forward pass, timed and measured in the untrained run, then "
        "this layer. seconds below add the two; this run's own energy covers only the layer, so add "
        "the untrained run's energy per decision."
    )
    data["recording the training plays' numbers, in the untrained run"] = FEATURES["recording"]
    data["forward pass per decision, untrained run"] = FEATURES["forward pass per decision, untrained run"]
    tracker = start_tracker("scoring", name, run_dir, not_recorded)
    times["predict_start"] = time.time()
    scores, seconds = [], []
    for example, features, forward in zip(EXAMPLES["score"], FEATURES["score"], FEATURES["score_seconds"]):
        began = time.perf_counter()
        action_scores = ob.layer_scores(layer, features[None])[0]
        seconds.append(forward + time.perf_counter() - began)
        scores.append(ob.by_letter(example, action_scores))
    times["predict_end"] = time.time()
    stop_tracker(tracker, "scoring", codecarbon, not_recorded)
    data["calibration"], temperature = calibrated(EXAMPLES["score"], scores)
    rm.write_json(run_dir / "head.json", ob.layer_record(layer))
    predictions = predictions_of(EXAMPLES["score"], scores, seconds, [len(ids) for ids in IDS["score"]], temperature)
    return predictions, [], {}, 0


DESIGN_RUNS = {"untrained": untrained, "letter": letter, "frozen": frozen}


def one_run(design, seed):
    \"\"\"Load, train, score and save one run; return its summary.\"\"\"
    name = ob.run_name(design, seed)
    run_dir = Path(OUT_DIR) / name
    run_dir.mkdir(parents=True, exist_ok=True)
    not_recorded, codecarbon = dict(NOT_RECORDED), {}
    allocated_at_start = fresh_card()
    times = {"run_start": time.time(), "calibrate_start": None, "calibrate_end": None}
    data = DATA_COMMON | {"design": design, "seed": seed}
    args = (name, run_dir, times, data, not_recorded, codecarbon) + (() if seed is None else (seed,))
    predictions, train_log, step_seconds, steps = DESIGN_RUNS[design](*args)
    gc.collect()
    torch.cuda.empty_cache()

    # Save the run's work first, so a failure while gathering the metrics loses nothing else.
    rm.write_jsonl(run_dir / "predictions.jsonl", predictions)
    if train_log:
        rm.write_csv(run_dir / "train_log.csv", train_log, rm.TRAIN_LOG_FIELDS)

    times["run_end"] = time.time()
    setup = SETUP | {
        "card_allocated_bytes_at_run_start": allocated_at_start,
        "training": {
            "seed": seed, "lora_r": LORA_R, "lora_alpha": LORA_ALPHA, "lora_dropout": LORA_DROPOUT,
            "batch_size": BATCH_SIZE, "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
            "warmup_steps": WARMUP_STEPS, "learning_rate": LEARNING_RATE, "lr_scheduler": LR_SCHEDULER,
            "weight_decay": WEIGHT_DECAY, "passes": FULL_EPOCHS, "trial_steps": TRIAL_STEPS if TRIAL else None,
            "max_grad_norm": 1.0, "loss": "cross entropy over each play's letters",
        } if design == "letter" else {"seed": seed},
    }
    metrics = br.relabel_run_metrics(rm.build_metrics(
        mode=MODE,
        times=times,
        samples=br.samples_between(SAMPLER.samples, times["run_start"], times["run_end"]),
        train_steps=steps,
        step_seconds=step_seconds,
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
    return ob.run_summary(design, seed, metrics)


print("runs:", [ob.run_name(design, seed) for design, seed in RUNS])"""

RUN_ALL = """RESULTS = []
for design, seed in RUNS:
    with GUARD.step(f"6 run {ob.run_name(design, seed)}"):
        print(f"--- {ob.run_name(design, seed)}, started {time.strftime('%H:%M:%S')} UTC")
        RESULTS.append(one_run(design, seed))
        gc.collect()
        torch.cuda.empty_cache()
        print(json.dumps(RESULTS[-1], indent=1))"""

FINISH = swap(
    b2.FINISH,
    """    "unsloth_commit": UNSLOTH_COMMIT,
    "unsloth_zoo_commit": UNSLOTH_ZOO_COMMIT,
    "installed_commits": INSTALLED_COMMITS,
    "install_kernels": INSTALL_KERNELS,
""",
    """    "linear-attention kernels": SETUP["linear-attention kernels"],
""",
)


def build(mode, rows_sha256):
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
    rows_sha256 = bn.check_sha256(rows_sha256)
    intro = INTRO.replace("__TITLE__", mode).replace("__WHAT__", WHAT_IT_DOES[mode]).replace("__MODE__", mode)
    return {
        "cells": [
            bn.markdown(intro),
            bn.code(b2.INPUTS),
            bn.code(settings_text(mode, rows_sha256)),
            bn.code(pins_text()),
            *[bn.code(bn.module_cell_text(name)) for name in MODULES],
            bn.code(GUARD_SETUP + bn.guarded("2 mount Drive and check the rows file", MOUNT)),
            bn.code(bn.guarded("3 install the pinned packages", INSTALL)),
            bn.code(bn.guarded("4 download and check the model", DOWNLOAD)),
            bn.code(bn.guarded("5 read the rows and define the runs", ONE_RUN)),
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
    return f"decision_model_batch3_{mode}.ipynb"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rows-sha256", required=True, help="Condition B's rows file SHA-256")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="folder for the two notebooks")
    args = parser.parse_args(argv)
    try:
        sha = bn.check_sha256(args.rows_sha256)
    except ValueError as error:
        parser.error(str(error))
    args.out.mkdir(parents=True, exist_ok=True)
    for mode in MODES:
        path = args.out / notebook_name(mode)
        path.write_text(bn.text_of(build(mode, sha)), encoding="utf-8")
        print("wrote", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
