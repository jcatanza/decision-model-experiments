"""Build batch 4's Colab notebooks: the frozen model's numbers at three sizes and eight layers.

    python3 -I decision_model/build_notebook_batch4.py --rows-sha256-a <hex> --rows-sha256-b <hex> \\
        [--units-spent-before <compute units>] [--mode <trial, full or heldout_alone> ...] [--out <folder>]

writes decision_model_batch4_trial.ipynb and decision_model_batch4_full.ipynb, by default into
decision_model/notebooks/; --mode heldout_alone writes decision_model_batch4_heldout_alone.ipynb
alone. For Qwen3.5 at 0.8, 4 and 9 billion weights in turn, each notebook downloads the model at
its pinned revision, reads the card at rest for 30 seconds, loads the model in 4-bit numbers,
records the hidden numbers at eight layers for every play of Conditions A and B in batches of 8
(layer_record.py), and times its latency. No model trains; the laptop fits the heads afterwards
with fit_frozen_heads.py. The trial alone first reads the 0.8B model in float32, the 32-bit proof
reading (layer_record.proof_float32).

The held-out-alone notebook is the full run's, with three changes made by swaps: it reads only the
held-out plays, each alone in its own forward pass, as batch 3 read them; its reading check reads
Condition B's first 8 held-out plays, the plays batch 3's check read; and it has no separate
latency timing, since its recording reads every play alone. The full run of 15 December 2026 read
the held-out plays in batches of 8, and its 4B head missed batch 3's 0.177 points per play by more
than the plan's 0.005.

It reuses the cells of batches 1 to 3 (the form boxes, the settings and card checks, the guard,
the mount, the pinned install with no torchao and its import check, the CodeCarbon trackers, the
finish and the runtime's release). Each change to an earlier cell must find its text exactly once,
so a change to those cells stops this build instead of slipping through. The guard is
step_guard.StopOnFailure: after an error in a step no later step starts, and the error releases the
runtime unless the user pressed Stop. A Drive mount that fails stops step 2 with a plain line.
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
from decision_model import build_notebook_batch3 as b3  # noqa: E402
from decision_model import layer_record as lr  # noqa: E402

DEFAULT_OUT = bn.DEFAULT_OUT
MODULES = ("unsloth_rows.py", "run_metrics.py", "batch_runs.py", "own_build.py", "layer_record.py", "step_guard.py")
HELDOUT_ALONE = lr.HELDOUT_ALONE
MODES = bn.MODES + (HELDOUT_ALONE,)
# The notebooks the command line writes when no --mode is named: the trial and the full run, as
# before the held-out-alone run was added. Each notebook carries its own units spent before.
DEFAULT_MODES = bn.MODES
TITLES = {"trial": "trial", "full": "full", HELDOUT_ALONE: "held-out-alone"}  # "... batch 4: full run"
ALONE_BATCH_SIZE = 1  # the held-out-alone run's plays per forward pass
DRIVE_FOLDER = "/content/drive/MyDrive/decision-model-experiments/batch4"
# Batch 3's pins, and NVML's Python library at an exact version: CodeCarbon 3.3.3 asks for
# nvidia-ml-py with no version, and the energy counter reads through it. 13.615.71 is the version
# every earlier run installed, as each run's versions.json records, batch 3's full run of
# 14 December 2026 at 09:04 UTC among them.
NVIDIA_ML_PY = "13.615.71"
PINNED_VERSIONS = b3.PINNED_VERSIONS | {"nvidia-ml-py": NVIDIA_ML_PY}
swap = b2.swap

WHAT_IT_DOES = {
    "trial": (
        "The trial reads the first 50 training plays and the 50 trial plays, in both conditions, "
        "with all three models, and times 50 held-out plays one at a time. It checks the energy "
        "counter, the 9B model's memory and the download times before the full run. Before the 0.8B "
        "model's 4-bit load, the trial loads that model with every weight in float32 and reads "
        "Condition B's first 8 plays in one batch and each alone. If any letter score differs by more "
        f"than {lr.PROOF_LIMIT:g} logits, the run stops. This 32-bit proof reading goes to "
        "`qwen3.5-0.8b/proof_float32.json` and to that model's `metrics.json`."
    ),
    "full": (
        "The full run reads all 3,355 plays of 2025, in both conditions, with all three models, and "
        "times 100 held-out plays one at a time per model and condition."
    ),
    HELDOUT_ALONE: (
        "This run reads only the 651 held-out plays of 2025, in both conditions, with all three models. "
        "It reads each play alone, in its own forward pass, as batch 3 read its held-out plays. The full "
        "run of 15 December 2026 read them in batches of 8, and its 4B head then missed batch 3's 0.177 "
        "points per play by more than the plan's limit of 0.005; this run's numbers replace the full "
        "run's for the held-out plays. Before the recording, the reading check reads Condition B's first "
        "8 held-out plays in one batch and each alone, the plays batch 3's check read. The recording "
        "times every play read alone, so this run has no separate latency timing."
    ),
}

INTRO = """# Decision model, batch 4: __TITLE__ run

This notebook records what the frozen model knows, at three sizes: Qwen3.5 with 0.8, 4 and 9 billion weights, each loaded in 4-bit numbers. For every play it reads batch 3's prompt, in which the actions are A, B and C, and records the model's hidden numbers at the prompt's last word piece at eight layers. It reads Condition A's prompts (the game state alone) and Condition B's (the game state and nfl4th's two probabilities). No model trains here; the laptop fits the heads from the saved numbers. __WHAT__

**Before you run it**

1. Choose Runtime, then Change runtime type, then L4 GPU. The notebook stops on a T4, which lacks bfloat16.
2. In the first code cell, type two numbers into the boxes on its right: the rate Colab shows for the card, in compute units per hour, and your compute-unit balance. The notebook stops at once if the rate is not a number above 0.
3. Press Run all. When Google asks to let this notebook reach your Drive, complete all three approval steps. If Drive does not mount, the notebook says so, installs nothing and releases the runtime; press Run all again.

Claude has already put both rows files in Google Drive, in `MyDrive/decision-model-experiments/batch4/`. Step 2 of the notebook checks their fingerprints.

**What it writes**

It makes a new folder, `MyDrive/decision-model-experiments/batch4/__MODE___<UTC date and time>UTC`, with one subfolder per model, such as `qwen3.5-0.8b`. Each model's subfolder holds `download.json` (every file's bytes and SHA-256), `calls.jsonl` (one line per forward pass), `metrics.json`, its own `finished.json`, and a folder per condition, `condA` and `condB`. Each condition's folder holds one `layerNN.npy` file of 32-bit numbers per recorded layer, `index.json` (the plays in order and each file's SHA-256) and `predictions_untrained.jsonl`, the untrained letter design's probabilities. The main folder holds `power_trace.csv` (the card, once a second), `batch_metrics.json`, `versions.json` and, written last, `finished.json`. That file says "ok", or "failed" with the step and the error text. An error in steps 2 to 6 stops the notebook, and no later step starts; the models that finished keep their results. After such an error, with Drive mounted or not, the notebook prints the error and the text of `finished.json` below the failed cell, then releases the runtime. If you press Stop, the runtime stays on until you release it, and you may still run a later step, such as step 6, by hand. An error in the first cells (no L4 card, or no rate typed) also leaves the runtime on. After a good run, the last cell releases it.

The batch's cap is __CAP__ compute units. Before every phase and every forward pass, the notebook adds this run's hours times the rate you typed to the units the batch spent before this run (__SPENT_BEFORE__). If the sum reaches __CAP__, it stops, writes `finished.json` with "failed" and releases the runtime.

The notebook checks the rows files' SHA-256 fingerprints and installs pinned versions. It refuses any model file that is Python code, checks every model file against Hugging Face's listing at the pinned revision (and the 4B model's against batch 3's pins), and records every file's SHA-256. It stops at the first difference.

`decision_model/build_notebook_batch4.py` builds this notebook from the cells of batches 1 to 3 and from `decision_model/layer_record.py`, `decision_model/own_build.py`, `decision_model/unsloth_rows.py`, `decision_model/run_metrics.py`, `decision_model/batch_runs.py` and `decision_model/step_guard.py`. Edit those files, not this notebook."""

_OLD_RUN_SETTINGS = bn.SETTINGS[bn.SETTINGS.index('MODEL_DIR = "/content/model"'):bn.SETTINGS.index("\n\nif MODE not in")]
NEW_RUN_SETTINGS = f"""MODELS_ROOT = "/content/models"  # each model's download, removed after its recording

# Batch 4's settings (the plan of 14 December 2026). The models, their revisions and the eight
# layers each records are in layer_record.py.
MAX_SEQ_LENGTH = 2048  # a check: no prompt may be longer
BATCH_SIZE = {lr.BATCH_SIZE}  # plays per forward pass while recording
TRIAL_TRAIN_PLAYS = {lr.TRIAL_TRAIN_PLAYS}  # the trial reads this many training plays, and the 50 trial plays
LATENCY_PLAYS = {lr.LATENCY_PLAYS}  # held-out plays read one at a time per model and condition
WARMUP_CALLS = {lr.WARMUP_CALLS}  # calls before the latency timing's timed ones
IDLE_SECONDS = {lr.IDLE_SECONDS}  # the card at rest before each model loads
# The batch's cap (6 in the plan, sections 6 and 8; raised to 9 by Joseph on 15 December 2026): the
# run stops at the first check, before a phase or a call, that finds the batch's compute units at the
# cap: those spent before this run plus this run's.
# The builder sets the units spent before.
COMPUTE_UNIT_CAP = {lr.COMPUTE_UNIT_CAP}
COMPUTE_UNITS_SPENT_BEFORE = __SPENT_BEFORE__"""


# The held-out-alone run's settings, swapped into the full run's: each play alone, the reading
# check's 8 plays named on their own, and no latency timing or trial plays.
_RECORDING_SETTINGS = f"""BATCH_SIZE = {lr.BATCH_SIZE}  # plays per forward pass while recording
TRIAL_TRAIN_PLAYS = {lr.TRIAL_TRAIN_PLAYS}  # the trial reads this many training plays, and the 50 trial plays
LATENCY_PLAYS = {lr.LATENCY_PLAYS}  # held-out plays read one at a time per model and condition
WARMUP_CALLS = {lr.WARMUP_CALLS}  # calls before the latency timing's timed ones
"""
ALONE_RECORDING_SETTINGS = f"""BATCH_SIZE = {ALONE_BATCH_SIZE}  # plays per forward pass while recording: each play alone, as batch 3 read them
# The reading check reads Condition B's first 8 held-out plays in one batch and each alone, the
# plays batch 3's reading check read.
CHECK_PLAYS = {lr.BATCH_SIZE}
"""
ALONE_SETTINGS_SWAPS = (
    (
        """# The builder sets MODE: "trial" reads the first 50 training plays and the 50 trial plays; "full"
# reads every play. Both record all three models in both conditions, and train nothing.""",
        """# The builder sets MODE: "heldout_alone" reads every held-out play, each alone in its own forward
# pass, as batch 3 read its held-out plays. It records all three models in both conditions, and
# trains nothing.""",
    ),
    (
        """if MODE not in ("trial", "full"):
    raise ValueError(f"MODE must be 'trial' or 'full', not {MODE!r}.")""",
        f"""if MODE not in {lr.RUN_MODES!r}:
    raise ValueError(f"MODE must be one of {lr.RUN_MODES!r}, not {{MODE!r}}.")""",
    ),
    (_RECORDING_SETTINGS, ALONE_RECORDING_SETTINGS),
)


def check_spent_before(value):
    """The compute units the batch spent before this run: a number from 0 up to below the cap."""
    value = float(value)
    if not 0 <= value < lr.COMPUTE_UNIT_CAP:
        raise ValueError(f"the units spent before must be from 0 up to below the cap of {lr.COMPUTE_UNIT_CAP:g}, not {value}")
    return value


def settings_text(mode, sha256_a, sha256_b, spent_before=0.0):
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
        """# The builder sets MODE: "trial" reads the first 50 training plays and the 50 trial plays; "full"
# reads every play. Both record all three models in both conditions, and train nothing.
MODE = __MODE__""",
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
    text = swap(text, _OLD_RUN_SETTINGS, NEW_RUN_SETTINGS)
    text = swap(
        text,
        """f"This runtime has a {CARD_NAME}. A T4 lacks bfloat16, so Unsloth trains Qwen3.5 in "
        "float32 there, which is far slower. Choose""",
        """f"This runtime has a {CARD_NAME}. A T4 lacks bfloat16, which the 4-bit models compute "
        "in. Choose""",
    )
    text = swap(text, 'print(f"Mode {MODE}, card', 'print(f"Mode {MODE}, three models, card')
    if mode == HELDOUT_ALONE:
        for old, new in ALONE_SETTINGS_SWAPS:
            text = swap(text, old, new)
    return (
        text.replace("__MODE__", json.dumps(mode))
        .replace("__ROWS_SHA256__", json.dumps({"A": sha256_a, "B": sha256_b}))
        .replace("__SPENT_BEFORE__", repr(check_spent_before(spent_before)))
    )


def pins_text():
    lines = [
        "# Pinned on 14 December 2026 UTC: batch 3's installed versions, and NVML's library for the",
        "# energy counter. The models and their revisions are in layer_record.py's MODELS.",
        f"PINNED_VERSIONS = {json.dumps(PINNED_VERSIONS)}",
        "# Batch 3's pins for the 4B model's files: each file's size in bytes, and its SHA-256",
        "# (large-file storage) or git blob SHA-1 (any other file). The other two models are checked",
        "# against Hugging Face's own listing at their pinned revisions.",
        "PINNED_FILES = {",
        '    "4B": {',
    ]
    lines += [f"        {json.dumps(name)}: {json.dumps(pin)}," for name, pin in sorted(bn.MODEL_FILES.items())]
    lines += ["    },", "}"]
    return "\n".join(lines)


# The guard is step_guard.StopOnFailure, not run_metrics.RunGuard; step_guard.py says why.
GUARD_SETUP = swap(
    swap(
        bn.GUARD_SETUP,
        "import run_metrics as rm\nimport unsloth_rows as ur\n\nimportlib.reload(rm)\nimportlib.reload(ur)\n",
        "import batch_runs as br\nimport layer_record as lr\nimport own_build as ob\nimport run_metrics as rm\n"
        "import step_guard as sg\nimport unsloth_rows as ur\n\n"
        "importlib.reload(rm)\nimportlib.reload(ur)\nimportlib.reload(br)\nimportlib.reload(ob)\nimportlib.reload(lr)\n"
        "importlib.reload(sg)\n",
    ),
    "# Steps 2 to 10 run inside GUARD.step: a failure writes finished.json with the error text.\n"
    "GUARD = rm.RunGuard(",
    "# Steps 2 to 6 run inside GUARD.step. A failure prints the error and finished.json's text,\n"
    "# writes finished.json and releases the runtime, and every later step stops before it starts.\n"
    "GUARD = sg.StopOnFailure(",
)

# A mount that fails, or that returns without Drive in place, stops step 2 with a plain line.
_MOUNT = swap(
    bn.MOUNT,
    'drive.mount("/content/drive")\n',
    """try:
    drive.mount("/content/drive")
except Exception as error:
    raise RuntimeError(sg.DRIVE_NOT_MOUNTED) from error
if not drive_mounted():
    raise RuntimeError(sg.DRIVE_NOT_MOUNTED)
""",
)
MOUNT = swap(
    swap(
        _MOUNT,
        """found = rm.sha256_file(ROWS_PATH)
if found != ROWS_SHA256:
    raise ValueError(
        f"The rows file's SHA-256 is {found}, but this notebook expects {ROWS_SHA256}. "
        "Ask Claude to rebuild the notebook for this rows file."
    )
print("rows file fingerprint matches:", ROWS_PATH)""",
        """print("layers to record:", lr.check_models())
br.check_rate(CU_PER_HOUR)
for condition, path in sorted(ROWS_PATHS.items()):
    found = rm.sha256_file(path)
    if found != ROWS_SHA256[condition]:
        raise ValueError(
            f"Condition {condition}'s rows file has SHA-256 {found}, but this notebook expects "
            f"{ROWS_SHA256[condition]}. Ask Claude to rebuild the notebook for this rows file."
        )
    print(f"Condition {condition}'s rows file fingerprint matches:", path)""",
    ),
    """# Card power and memory, and system memory, every second until the metrics cell.
SAMPLER = rm.Sampler(interval=1.0)""",
    """# The power trace, every second until the last step: the card's power, memory, use, SM clock,
# temperature and power limit, the system's memory, and NVML's energy counter once step 3 has
# installed NVML's library.
ENERGY = {"counter": None}
SAMPLER = rm.Sampler(read=lambda: lr.read_card_full(ENERGY["counter"]), interval=1.0)""",
)

IMPORT_CHECK = b3.IMPORT_CHECK + "; import pynvml"
_INSTALL = b3.INSTALL
_INSTALL = swap(_INSTALL, '"bitsandbytes", "tokenizers", "huggingface-hub", "safetensors", "codecarbon",',
                '"bitsandbytes", "tokenizers", "huggingface-hub", "safetensors", "codecarbon", "nvidia-ml-py",')
_INSTALL = swap(_INSTALL, "batch 3 uses no Unsloth code", "batch 4 uses no Unsloth code")
_INSTALL = swap(_INSTALL, "is still installed; batch 3 removes it", "is still installed; batch 4 removes it")
_INSTALL = swap(_INSTALL, "before the model's 9 GB download.", "before the models' downloads.")
_INSTALL = swap(_INSTALL, f"IMPORT_CHECK = {b3.IMPORT_CHECK!r}", f"IMPORT_CHECK = {IMPORT_CHECK!r}")
_INSTALL = swap(_INSTALL, 'project_name=f"decision_model_batch3_', 'project_name=f"decision_model_batch4_')
_INSTALL = swap(
    _INSTALL,
    'print("the libraries import cleanly")\n',
    """print("the libraries import cleanly")

# NVML's total-energy counter, read before and after every phase and every call. If the card or the
# driver lacks it, the run records why and falls back to the power trace; it never stops for it.
ENERGY["counter"] = lr.EnergyCounter()
if not ENERGY["counter"].available:
    NOT_RECORDED["card energy, NVML counter"] = ENERGY["counter"].reason
print("energy counter:", ENERGY["counter"].record())
""",
)
INSTALL = _INSTALL

ONE_MODEL = """import contextlib
import gc
import json
import resource
import shutil

import torch
from huggingface_hub import HfApi, snapshot_download

ROWS = {condition: ur.read_rows(path) for condition, path in sorted(ROWS_PATHS.items())}
for rows in ROWS.values():
    ur.check_rows(rows)  # stops on a 2026 play: those stay unused
print("plays, the same in both conditions:", br.check_same_plays(ROWS))
LAYERS = lr.check_models()
EXAMPLES = {condition: lr.examples_of(lr.chosen_rows(rows, MODE, TRIAL_TRAIN_PLAYS)) for condition, rows in ROWS.items()}
KEYS = [example["play_key"] for example in EXAMPLES["B"]]
if [example["play_key"] for example in EXAMPLES["A"]] != KEYS:
    raise RuntimeError("the two conditions would read different plays")
SPLITS = [example["split"] for example in EXAMPLES["B"]]
LATENCY = lr.latency_indices(EXAMPLES["B"], LATENCY_PLAYS)
PLAYS = {
    "plays per model and condition": len(KEYS),
    "training plays": SPLITS.count("train"),
    "held-out plays": SPLITS.count("heldout"),
    "latency timing: warm-up calls": WARMUP_CALLS,
    "latency timing: plays timed one at a time": len(LATENCY),
}
print(json.dumps(PLAYS))
ROWS_END = time.time()
ENERGY_AT_ROWS_END = ENERGY["counter"].read()


def within_cap():
    \"\"\"Stop the run once the batch has reached its cap in compute units; run before every phase
    and every call.\"\"\"
    return lr.check_cap(START, CU_PER_HOUR, spent_before=COMPUTE_UNITS_SPENT_BEFORE, cap=COMPUTE_UNIT_CAP)


print(f"compute units so far, with {COMPUTE_UNITS_SPENT_BEFORE:g} spent before this run: {within_cap():.2f} "
      f"of the batch's cap of {COMPUTE_UNIT_CAP:g}")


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
    "load_in_4bit": True,
    "kept in 16-bit, Unsloth's list": list(ob.KEEP_16_BIT),
    "batch size": BATCH_SIZE,
    "plays": PLAYS,
    # The code this run carries, so the report can match it to the repository's commit.
    "modules, SHA-256": {name: rm.sha256_file(name) for name in (
        "layer_record.py", "own_build.py", "run_metrics.py", "batch_runs.py", "unsloth_rows.py", "step_guard.py",
    )},
}
if not SETUP["bfloat16"]:
    raise RuntimeError("This card lacks bfloat16; choose the L4 GPU.")


def fresh_card():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return torch.cuda.memory_allocated()


def card_memory():
    \"\"\"The card's memory just after a call, for the call's record.\"\"\"
    return {
        "card_allocated_bytes, torch": torch.cuda.memory_allocated(),
        "card_reserved_bytes, torch": torch.cuda.memory_reserved(),
        "card_peak_allocated_bytes, torch, phase so far": torch.cuda.max_memory_allocated(),
        "card_used_bytes, nvml": ENERGY["counter"].memory_used(),
    }


@contextlib.contextmanager
def measured(phases, phase, name, run_dir, not_recorded, codecarbon):
    \"\"\"One phase: its times, energy counter and memory peak, inside a CodeCarbon tracker.\"\"\"
    tracker = start_tracker(phase, name, run_dir, not_recorded)
    try:
        with phases.phase(phase):
            yield
    finally:
        stop_tracker(tracker, phase, codecarbon, not_recorded)


def download_model(key, model_dir):
    \"\"\"Download one model at its pinned revision, refusing any Python file, and record every
    file's bytes and SHA-256 and the seconds the download took.\"\"\"
    spec = lr.MODELS[key]
    info = HfApi().model_info(spec["repo"], revision=spec["revision"], files_metadata=True)
    if info.sha != spec["revision"]:
        raise RuntimeError(f"Hugging Face returned revision {info.sha}, not the pinned {spec['revision']}.")
    listing = {sibling.rfilename: lr.sibling_pin(sibling) for sibling in info.siblings}
    pinned = PINNED_FILES.get(key, listing)
    problems = rm.check_listing(list(listing), pinned)
    problems += [
        f"{name}: Hugging Face lists {listing[name]}, pinned {pin}"
        for name, pin in sorted(pinned.items()) if name in listing and listing[name] != pin
    ]
    stated = lr.license_of(info)
    if stated is not None and stated != lr.LICENSE:
        problems.append(f"the model card states the license {stated!r}, not {lr.LICENSE!r}")
    if problems:
        raise RuntimeError(f"{spec['repo']} differs from its pins:\\n" + "\\n".join(problems))
    began = time.time()
    snapshot_download(spec["repo"], revision=spec["revision"], local_dir=model_dir, allow_patterns=sorted(pinned))
    seconds = time.time() - began
    facts, problems = lr.describe_files(model_dir, pinned)
    if problems:
        raise RuntimeError(f"The downloaded {spec['repo']} differs from its pins:\\n" + "\\n".join(problems))
    return {
        "repo": spec["repo"],
        "revision": spec["revision"],
        "license, model card": stated,
        "files, the plan's count": spec["files, the plan's count"],
        "files, Hugging Face's listing": len(listing),
        "checked against": "batch 3's pins" if key in PINNED_FILES else "Hugging Face's listing at the pinned revision",
        "seconds, download": seconds,
        "seconds, fingerprints": facts["seconds to fingerprint"],
        "bytes": facts["bytes"],
        "megabytes per second, download": facts["bytes"] / 1e6 / seconds if seconds > 0 else None,
        "files": facts["files"],
    }


def one_model(key):
    \"\"\"Download, load and record one model in both conditions, then its latency timing; save
    everything to its own folder and return its summary.\"\"\"
    spec, layers = lr.MODELS[key], LAYERS[key]
    name = lr.model_folder(key)
    run_dir = Path(OUT_DIR) / name
    run_dir.mkdir(parents=True, exist_ok=True)
    model_dir = f"{MODELS_ROOT}/{name}"
    counter = ENERGY["counter"]
    not_recorded, codecarbon, calls = dict(NOT_RECORDED), {}, []
    phases = lr.Phases(counter, reset_peak=torch.cuda.reset_peak_memory_stats, read_peak=torch.cuda.max_memory_allocated,
                       guard=within_cap)
    allocated_at_start = fresh_card()

    def phase(label):
        return measured(phases, label, name, run_dir, not_recorded, codecarbon)

    with phase("download"):
        download = download_model(key, model_dir)
    rm.write_json(run_dir / "download.json", download)
    with phase("idle"):  # no model on the card
        idle = lr.idle_power(IDLE_SECONDS, counter)
    with phase("load"):
        model, tokenizer, architecture = ob.load_model(model_dir)
    facts = lr.model_facts(model, spec) | {"architecture": architecture}
    census = ob.layer_census(model)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    ids = {condition: ob.encode(tokenizer, EXAMPLES[condition]) for condition in lr.CONDITIONS}
    pieces = {condition: [len(one) for one in ids[condition]] for condition in lr.CONDITIONS}
    longest = max(max(pieces[condition]) for condition in lr.CONDITIONS)
    if longest > MAX_SEQ_LENGTH:
        raise RuntimeError(f"a prompt has {longest} word pieces, more than MAX_SEQ_LENGTH {MAX_SEQ_LENGTH}")
    # Each letter must be one word piece after every prompt, the same one each time.
    letter_sets = {tuple(ob.letter_token_ids(tokenizer, ex)) for c in lr.CONDITIONS for ex in EXAMPLES[c]}
    if len(letter_sets) != 1:
        raise RuntimeError(f"the letters' word pieces differ between prompts: {sorted(letter_sets)}")
    letter_ids = list(letter_sets.pop())
    with phase("reading_check"):
        first = ids["B"][:BATCH_SIZE]
        reading_check = {
            "letter scores": lr.check_letter_reading(model, first, pad_id, letter_ids),
            "hidden numbers": lr.check_layers(model, first, pad_id, letter_ids, layers),
            "prompt, first held-out play": {
                c: ob.prompt_text(tokenizer, EXAMPLES[c][LATENCY[0] if LATENCY else 0]) for c in lr.CONDITIONS
            },
        }
    for condition in lr.CONDITIONS:
        with phase(f"record_cond{condition}"):
            numbers, scores, recorded, difference = lr.record_plays(
                model, ids[condition], KEYS, pad_id, letter_ids, layers, batch_size=BATCH_SIZE, counter=counter,
                phase="recording", model_key=key, condition=condition, memory=card_memory, guard=within_cap,
            )
        calls += recorded
        reading_check[f"Condition {condition}, every batch: last layer against the output layer's input"] = difference
        with phase(f"save_cond{condition}"):
            folder = run_dir / f"cond{condition}"
            lr.save_numbers(folder, KEYS, SPLITS, pieces[condition], numbers, model_key=key, condition=condition,
                            rows_sha256=ROWS_SHA256[condition])
            rm.write_jsonl(folder / "predictions_untrained.jsonl",
                           lr.letter_predictions(EXAMPLES[condition], scores, recorded, pieces[condition]))
        del numbers, scores
    for condition in lr.CONDITIONS:
        with phase(f"latency_cond{condition}"):
            calls += lr.latency_timing(
                model, [ids[condition][i] for i in LATENCY], [KEYS[i] for i in LATENCY], pad_id, letter_ids, layers,
                warmup=WARMUP_CALLS, counter=counter, model_key=key, condition=condition, memory=card_memory,
                guard=within_cap,
            )
    del model
    fresh_card()
    shutil.rmtree(model_dir, ignore_errors=True)  # frees the disk for the next model

    lr.add_trace_energy(calls, SAMPLER.samples)
    lr.add_call_costs(calls, CU_PER_HOUR, USD_PER_CU)
    lr.write_calls(run_dir / "calls.jsonl", calls)
    lr.write_trace(Path(OUT_DIR) / "power_trace.csv", SAMPLER.samples)
    idle["card_watts, power trace mean"] = lr.trace_watts(SAMPLER.samples, idle["start"], idle["end"])
    setup = SETUP | {
        "model": spec["repo"],
        "model_revision": spec["revision"],
        "card_allocated_bytes_at_model_start": allocated_at_start,
        "process_peak_resident_bytes, notebook so far": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    }
    metrics = lr.model_metrics(
        key=key, mode=MODE, phases=phases.records, samples=SAMPLER.samples, calls=calls, idle=idle,
        download=download, facts=facts, census=census, reading_check=reading_check, letter_ids=letter_ids,
        longest=longest, cu_per_hour=CU_PER_HOUR, usd_per_cu=USD_PER_CU, codecarbon=codecarbon,
        not_recorded=not_recorded, setup=setup, energy_counter=counter.record(),
    )
    rm.write_json(run_dir / "metrics.json", metrics)
    rm.RunGuard(run_dir).finish_ok()  # this model's finished.json, written last
    return lr.model_summary(key, metrics)


print("models:", {key: LAYERS[key] for key in lr.MODEL_ORDER})"""

# The trial's 32-bit proof reading, after the idle reading and before the 4-bit load: the full run
# does not carry it.
_BEFORE_THE_LOAD = """    with phase("idle"):  # no model on the card
        idle = lr.idle_power(IDLE_SECONDS, counter)
"""
PROOF_STEP = """    proof = {}
    if key == lr.PROOF_MODEL:
        # The trial's 32-bit proof reading: this model with every weight in float32 reads Condition
        # B's first 8 plays in one batch and each alone, through the same reading and right padding
        # as the bfloat16 check below. It stops the run above lr.PROOF_LIMIT logits, and frees the
        # card before the 4-bit load.
        with phase(lr.PROOF_PHASE):
            found = lr.proof_float32(model_dir, EXAMPLES["B"][:BATCH_SIZE])
            gc.collect()
            torch.cuda.empty_cache()
            found["card_allocated_bytes after freeing, torch"] = torch.cuda.memory_allocated()
        rm.write_json(run_dir / "proof_float32.json", found)  # at once, in case a later step stops the run
        print("32-bit proof reading:", json.dumps(found))
        proof = {lr.PROOF_RECORD: found}
"""


# The held-out-alone run's step 4: the full run's, reading only the held-out plays (chosen_rows'
# held-out-alone mode), each alone (BATCH_SIZE 1 in its settings), with the reading check on
# CHECK_PLAYS plays and no latency timing. Each swap must find its text exactly once.
ALONE_STEP_SWAPS = (
    ("lr.chosen_rows(rows, MODE, TRIAL_TRAIN_PLAYS)", "lr.chosen_rows(rows, MODE)"),
    ('LATENCY = lr.latency_indices(EXAMPLES["B"], LATENCY_PLAYS)\n', ""),
    (
        """    "latency timing: warm-up calls": WARMUP_CALLS,
    "latency timing: plays timed one at a time": len(LATENCY),
""",
        """    "plays per forward pass": BATCH_SIZE,
    "latency timing": "none apart from the recording, which reads every play alone",
""",
    ),
    (
        """    \"\"\"Download, load and record one model in both conditions, then its latency timing; save
    everything to its own folder and return its summary.\"\"\"""",
        """    \"\"\"Download, load and record one model in both conditions, each play alone; save everything
    to its own folder and return its summary.\"\"\"""",
    ),
    (
        '        first = ids["B"][:BATCH_SIZE]\n',
        '        first = ids["B"][:CHECK_PLAYS]  # Condition B\'s first 8 held-out plays, as in batch 3\'s check\n',
    ),
    ("EXAMPLES[c][LATENCY[0] if LATENCY else 0]", "EXAMPLES[c][0]"),
    (
        """    for condition in lr.CONDITIONS:
        with phase(f"latency_cond{condition}"):
            calls += lr.latency_timing(
                model, [ids[condition][i] for i in LATENCY], [KEYS[i] for i in LATENCY], pad_id, letter_ids, layers,
                warmup=WARMUP_CALLS, counter=counter, model_key=key, condition=condition, memory=card_memory,
                guard=within_cap,
            )
""",
        "",
    ),
)


def one_model_text(mode):
    """Step 4's cell: the trial's carries the 32-bit proof reading; the held-out-alone run's reads
    each held-out play alone and has no separate latency timing; the full run's is ONE_MODEL."""
    if mode == "trial":
        text = swap(ONE_MODEL, _BEFORE_THE_LOAD, _BEFORE_THE_LOAD + PROOF_STEP)
        return swap(text, "        reading_check = {\n", "        reading_check = proof | {\n")
    if mode == HELDOUT_ALONE:
        text = ONE_MODEL
        for old, new in ALONE_STEP_SWAPS:
            text = swap(text, old, new)
        return text
    return ONE_MODEL

RUN_ALL = """RESULTS = []
for key in lr.MODEL_ORDER:
    with GUARD.step(f"5 record {lr.model_folder(key)}"):
        print(f"--- {lr.MODELS[key]['repo']}, started {time.strftime('%H:%M:%S')} UTC")
        RESULTS.append(one_model(key))
        gc.collect()
        torch.cuda.empty_cache()
        print(json.dumps(RESULTS[-1], indent=1))"""

FINISH = """BATCH_END = time.time()
ENERGY_AT_END = ENERGY["counter"].read()
SAMPLER.stop()
if SAMPLER.errors:
    NOT_RECORDED["some card readings"] = f"{len(SAMPLER.errors)} readings failed, first: {SAMPLER.errors[0]}"
out = Path(OUT_DIR)
lr.write_trace(out / "power_trace.csv", SAMPLER.samples)
BATCH_METRICS = lr.batch_metrics(
    mode=MODE,
    times={"start": START, "rows_end": ROWS_END, "end": BATCH_END},
    models=RESULTS,
    samples=SAMPLER.samples,
    cu_per_hour=CU_PER_HOUR,
    usd_per_cu=USD_PER_CU,
    compute_units_at_start=COMPUTE_UNITS_AT_START,
    energy={"start": ENERGY_AT_ROWS_END, "end": ENERGY_AT_END},
    not_recorded=NOT_RECORDED,
)
VERSIONS = {
    "python": sys.version,
    "packages": PACKAGES,
    "models": {key: {**lr.MODELS[key], "layers recorded": list(LAYERS[key])} for key in lr.MODEL_ORDER},
    "card": {"name": CARD_NAME, "memory": CARD_MEMORY, "driver": DRIVER_VERSION},
    "cuda": {"driver": SETUP["cuda, driver"], "torch": SETUP["cuda, torch"], "cudnn": SETUP["cudnn"]},
    "linear-attention kernels": SETUP["linear-attention kernels"],
    "modules, SHA-256": SETUP["modules, SHA-256"],
    "energy counter": ENERGY["counter"].record(),
}
rm.write_json(out / "batch_metrics.json", BATCH_METRICS)
rm.write_json(out / "versions.json", VERSIONS)
GUARD.finish_ok()  # finished.json, written last
print(json.dumps({key: BATCH_METRICS[key] for key in ("seconds", "card_energy", "cost")}, indent=1))
print("saved to", out)"""


def build(mode, sha256_a, sha256_b, spent_before=0.0):
    """One notebook. spent_before is the compute units the batch spent before this run, such as
    the trial's when the full notebook is rebuilt after it."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
    sha256_a, sha256_b = bn.check_sha256(sha256_a), bn.check_sha256(sha256_b)
    spent_before = check_spent_before(spent_before)
    intro = (
        INTRO.replace("__TITLE__", TITLES[mode]).replace("__WHAT__", WHAT_IT_DOES[mode]).replace("__MODE__", mode)
        .replace("__SPENT_BEFORE__", f"{spent_before:g}").replace("__CAP__", f"{lr.COMPUTE_UNIT_CAP:g}")
    )
    return {
        "cells": [
            bn.markdown(intro),
            bn.code(b2.INPUTS),
            bn.code(settings_text(mode, sha256_a, sha256_b, spent_before)),
            bn.code(pins_text()),
            *[bn.code(bn.module_cell_text(name)) for name in MODULES],
            bn.code(GUARD_SETUP + bn.guarded("2 mount Drive and check the rows files", MOUNT)),
            bn.code(bn.guarded("3 install the pinned packages", INSTALL)),
            bn.code(bn.guarded("4 read the rows and define the recording", one_model_text(mode))),
            bn.code(RUN_ALL),
            bn.code(bn.guarded("6 gather the batch's metrics and write them", FINISH) + bn.UNMOUNT),
            bn.markdown(bn.END_NOTE),
            bn.code(bn.END),
        ],
        "metadata": bn.build("trial", bn.PLACEHOLDER_SHA256)["metadata"],
        "nbformat": 4,
        "nbformat_minor": 4,  # 4, not 5: version 5 needs an id on every cell
    }


def notebook_name(mode):
    return f"decision_model_batch4_{mode}.ipynb"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rows-sha256-a", required=True, help="Condition A's rows file SHA-256")
    parser.add_argument("--rows-sha256-b", required=True, help="Condition B's rows file SHA-256")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="folder for the notebooks")
    parser.add_argument(
        "--units-spent-before", type=float, default=None,
        help="compute units the batch spent before these runs, such as the trial's for the full run (default 0; "
             "required with --mode heldout_alone)",
    )
    parser.add_argument(
        "--mode", action="append", choices=MODES, dest="modes",
        help=f"a notebook to write; repeat it for more (default: {' and '.join(DEFAULT_MODES)})",
    )
    args = parser.parse_args(argv)
    modes = list(dict.fromkeys(args.modes or DEFAULT_MODES))  # each named mode once, in the order given
    if args.units_spent_before is None and HELDOUT_ALONE in modes:
        # The held-out-alone run comes after the trial, both reruns and the full run: a quiet 0 would
        # let its cap check ignore the units they spent.
        parser.error("--mode heldout_alone needs --units-spent-before: the compute units the batch spent before it")
    try:
        shas = bn.check_sha256(args.rows_sha256_a), bn.check_sha256(args.rows_sha256_b)
        spent_before = check_spent_before(0.0 if args.units_spent_before is None else args.units_spent_before)
    except ValueError as error:
        parser.error(str(error))
    args.out.mkdir(parents=True, exist_ok=True)
    for mode in modes:
        path = args.out / notebook_name(mode)
        path.write_text(bn.text_of(build(mode, *shas, spent_before)), encoding="utf-8")
        print("wrote", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
