"""Build batch 5's two Colab notebooks: four ways of training a decision model, on PokerBench.

    python3 -I decision_model/build_notebook_batch5.py --rows-sha256 <hex> [--part 1|2|3] \\
        [--group-size 8|4] [--units-spent-before <compute units>] [--mode trial|full] \\
        [--only <run> ...] [--out <folder>]

writes decision_model_batch5_trial.ipynb and decision_model_batch5_full_part<part>.ipynb, by default
into decision_model/notebooks/; --mode writes only the one named, so a rebuild of the full run leaves
the trial notebook as it was built. --only names some of the part's runs, such as lora_4bit_seed3409,
and writes only a full-run notebook that runs just those, under its own name
(decision_model_batch5_full_part1_lora_4bit_seed3409.ipynb) and into its own results folder
(full_part1_lora_4bit_seed3409_<UTC date and time>UTC): a part that stopped part way runs its
missing runs again with it. Both read batch 5's rows file (poker_rows.py) and Qwen3.5-4B at batch 3's
pinned revision, and run poker_build.py's runs:

- the trial: a float32 proof reading, head only's recording of 250 rows, and 10 steps of each LoRA
  method with seed 3407, each scored on the first 50 validation rows. It measures every prompt's
  word pieces with the real tokenizer and each method's card peak, with one more step at a learning
  rate of 0 on the widest group, in groups of 8, and in groups of 4 when 8 passes 21 GB, and
  forecasts the full run;
- the full run, in three parts, each its own Colab session: part 1 head only and 4-bit LoRA with
  three seeds, part 2 16-bit LoRA, part 3 rsLoRA at rank 64.

The builder sets three things in the notebooks. --part picks the full run's part (default 1). The
trial notebook ignores it. --group-size sets the rows per forward pass while training, 8 (the
default) or 4: after the trial, set it from batch_metrics.json's "group size advice". --units-spent-
before sets the compute units the batch spent before the run, so the batch's cap counts them (the
cap is poker_build.COMPUTE_UNIT_CAP): after the trial, rebuild with the trial's units; between
parts, with the trial's and the earlier parts'.

It reuses the cells of batches 1 to 4 (the form boxes, the settings and card checks, the guard, the
mount, the pinned install with no torchao, NVML's energy counter and the CodeCarbon trackers, the
download with its pins, the finish and the runtime's release). Each change to an earlier cell must
find its text exactly once, so a change to those cells stops this build instead of slipping through.
The guard is batch 4's step_guard.StopOnFailure: after an error in a step no later step starts, and
the error releases the runtime unless the user pressed Stop. A Drive mount that fails stops step 2
with a plain line.

Every notebook also writes heartbeat.py's progress note (request 348): from the moment Drive mounts,
heartbeat.json in the results folder is rewritten every 5 minutes and at each phase change, and its
last version says finished or stopped. The guard is heartbeat.StopOnFailure, which ends the note
before it writes finished.json.

The runs, the batch's metrics and the runtime's release share the last cell (request 349). Colab
keeps Run all's queue in the browser: if the tab closes, the running cell goes on, but later cells
may never start, so nothing writes finished.json and the runtime bills until someone releases it.
The last cell's finally block calls the guard's release_at_end, which releases the runtime whether
the runs finish, fail or stop at the cap; only a stop the user types leaves it on.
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
from decision_model import build_notebook_batch4 as b4  # noqa: E402
from decision_model import poker_build as pb  # noqa: E402

DEFAULT_OUT = bn.DEFAULT_OUT
MODULES = ("run_metrics.py", "unsloth_rows.py", "batch_runs.py", "own_build.py", "layer_record.py", "poker_build.py",
           "step_guard.py", "heartbeat.py")
MODES = bn.MODES
DRIVE_FOLDER = "/content/drive/MyDrive/decision-model-experiments/batch5"
ROWS_NAME = "rows_pokerbench_batch5.jsonl"
PINNED_VERSIONS = b4.PINNED_VERSIONS  # batch 3's installed versions, and NVML's library at batch 4's pin
swap = b2.swap

WHAT_IT_DOES = {
    "trial": (
        "The trial first reads 8 validation decisions in float32, in a batch, at every position and alone, as a proof "
        "that the reading has no padding fault. Head only then records 250 rows (the 200 trial "
        "training rows and the first 50 validation rows) and scores the 50 with the untrained letter "
        "design. Each LoRA method trains 10 steps with seed 3407 on the trial rows, plus one step at a "
        "learning rate of 0 on the widest group of the full run's training rows, which measures the card's "
        "peak and leaves the adapters as the 10 steps left them, and scores the 50. A method whose card "
        "memory passes 21 GB in groups of 8 tries groups of 4. The trial measures every prompt's word "
        "pieces with the real tokenizer and forecasts the full run's cost."
    ),
    "full": (
        "This is part __PART__ of the full run: __PART_RUNS__. Each LoRA model trains 170 steps of 32 "
        "rows, one pass over the 5,440 training rows, in groups of __GROUP_SIZE__ rows per forward pass (the "
        "trial's advice), and scores the 3,300 validation rows one at a time; its adapters are saved."
    ),
}
PART_RUNS = {
    1: "head only records all 8,740 training and validation rows and the untrained letter design scores the "
       "validation rows; then 4-bit LoRA trains with seeds 3407, 3408 and 3409",
    2: "16-bit LoRA trains with seeds 3407, 3408 and 3409",
    3: "rsLoRA at rank 64 trains with seeds 3407, 3408 and 3409",
}

INTRO = """# Decision model, batch 5: __TITLE__

This notebook compares four ways of making a decision model from Qwen3.5-4B on PokerBench, poker decisions labelled by solvers. The prompt is PokerBench's own, ending with the decision's legal moves as letters A to D, and the model's probability for each letter is its choice. __WHAT__

**The four methods**

1. *Head only* loads the model as 4-bit numbers and trains nothing here. It records the model's hidden numbers at the prompt's last word piece at eight layers; the laptop then fits a head of 2,560 x 7 + 7 = 17,927 weights, one score for each of seven kinds of move.
2. *4-bit LoRA* (low-rank adaptation) leaves the model's weights as they are and trains small added matrices of rank 16 beside them, with the model's weights kept as 4-bit numbers.
3. *16-bit LoRA* trains the same, with the weights kept as 16-bit numbers (bfloat16).
4. *rsLoRA at rank 64* (rank-stabilized LoRA) trains matrices of rank 64, four times as many weights, and scales them by alpha / sqrt(rank) in place of alpha / rank.

**Before you run it**

1. Choose Runtime, then Change runtime type, then L4 GPU. The notebook stops on a T4, which lacks bfloat16.
2. In the first code cell, type two numbers into the boxes on its right: the rate Colab shows for the card, in compute units per hour, and your compute-unit balance. The notebook stops at once if the rate is not a number above 0.
3. Press Run all. When Google asks to let this notebook reach your Drive, complete all three approval steps. If Drive does not mount, the notebook says so, installs nothing and releases the runtime; press Run all again.

Claude has already put the rows file in Google Drive, in `MyDrive/decision-model-experiments/batch5/`. Step 2 of the notebook checks its fingerprint.

**What it writes**

It makes a new folder, `MyDrive/decision-model-experiments/batch5/__FOLDER___<UTC date and time>UTC`, with one subfolder per run, such as `lora_4bit_seed3407`. Each run's subfolder holds `calls.jsonl` (one line per forward pass, with its seconds, word pieces, card energy, memory, compute units, USD and CO2), `metrics.json`, its own `finished.json` and, where it applies, `predictions.jsonl` (the validation rows), `train_log.csv` (in a trial that tried two group sizes, also one log per size), the trained adapters in `model/` (full run only) or, for head only, `predictions_untrained.jsonl` and the recorded numbers in `numbers/`. The main folder holds `download.json`, `float32_proof.json` (trial only), `power_trace.csv` (the card, once a second), `batch_metrics.json`, `versions.json` and, written last, `finished.json`. That file says "ok", or "failed" with the step and the error text. An error in steps 2 to 8 stops the notebook, and no later step starts; the runs that finished keep their results, and a run that stops part way writes what it has made and `stopped.json`. After such an error, with Drive mounted or not, the notebook prints the error and the text of `finished.json` below the failed cell, then releases the runtime. If you press Stop, the runtime stays on until you release it, and you may still run a later step by hand. An error in the first cells (no L4 card, or no rate typed) also leaves the runtime on. The last cell runs every method and seed, writes the metrics and releases the runtime, all in one cell, so the release comes even if this tab closes while the runs go on.

The main folder also holds `heartbeat.json`, a progress note rewritten every 5 minutes and at each phase change from the moment Drive mounts. It gives the time, the run and its phase, the training step, the minutes and compute units so far, the card's memory and the last training loss. Its last version says "finished" or "stopped". If a note's time is well past its "next note due, utc", the run has stopped or lost its runtime.

The batch's cap is __CAP__ compute units. Before every phase, and every forward pass of training, recording and scoring, the notebook adds this run's hours times the rate you typed to the units the batch spent before this run (__SPENT_BEFORE__). If the sum reaches __CAP__, it stops, writes `finished.json` with "failed" and releases the runtime.

The notebook checks the rows file's SHA-256 fingerprint and installs pinned versions. It refuses any model file that is Python code, checks every model file against batch 3's pins, and records every file's SHA-256. It stops at the first difference. It never reads PokerBench's evaluation split.

`decision_model/build_notebook_batch5.py` builds this notebook from the cells of batches 1 to 4 and from `decision_model/poker_build.py`, `decision_model/layer_record.py`, `decision_model/own_build.py`, `decision_model/run_metrics.py`, `decision_model/batch_runs.py`, `decision_model/unsloth_rows.py`, `decision_model/step_guard.py` and `decision_model/heartbeat.py`. Edit those files, not this notebook."""

_OLD_RUN_SETTINGS = bn.SETTINGS[bn.SETTINGS.index('MODEL_DIR = "/content/model"'):bn.SETTINGS.index("\n\nif MODE not in")]
NEW_RUN_SETTINGS = f"""MODEL_DIR = "/content/model"

# Batch 5's settings (the plan of 14 December 2026, and requests 223 and 228). The methods, seeds,
# draw and letters are in poker_build.py; the reading limits are batch 4's, in layer_record.py.
MAX_SEQ_LENGTH = 2048  # a check: no prompt may be longer
# Rows per forward pass while training: 8, or 4 if the trial finds 8 too big for the card. The
# builder sets it; each step adds up groups to {pb.ROWS_PER_STEP} rows before one update.
GROUP_SIZE = __GROUP_SIZE__
GROUPS_PER_STEP = {pb.ROWS_PER_STEP} // GROUP_SIZE
TRAIN_STEPS = __TRAIN_STEPS__  # {pb.TRIAL_STEPS} in the trial; {pb.STEPS} in the full run, one pass over the training rows
LEARNING_RATE = {pb.LEARNING_RATE!r}
WARMUP_STEPS = {pb.WARMUP_STEPS}
LR_SCHEDULER = {pb.LR_SCHEDULER!r}
WEIGHT_DECAY = {pb.WEIGHT_DECAY!r}
LORA_DROPOUT = {pb.LORA_DROPOUT}
MAX_GRAD_NORM = {pb.MAX_GRAD_NORM!r}
RECORD_BATCH = {pb.RECORD_BATCH}  # rows per forward pass while head only records
WARMUP_CALLS = {pb.WARMUP_CALLS}  # untimed calls before each one-at-a-time scoring
MEMORY_LIMIT_BYTES = {pb.MEMORY_LIMIT_BYTES!r}  # 21 GB: above it, the trial tries groups of 4
# The batch's cap (40 in request 219; raised to 45 by Joseph on 15 December 2026, request 300;
# raised to 48 by Joseph on 20 December 2026, request 373): the run stops at the first check, before
# a phase or a forward pass, that finds the batch's compute units at the cap: those spent before
# this run plus this run's. The builder sets the units spent before.
COMPUTE_UNIT_CAP = {pb.COMPUTE_UNIT_CAP!r}
COMPUTE_UNITS_SPENT_BEFORE = __SPENT_BEFORE__
if (MODE == "trial") != (PART is None):
    raise ValueError(f"MODE {{MODE!r}} with PART {{PART!r}}: only the full run has parts.")"""


def check_part(part):
    if isinstance(part, bool) or part not in pb.FULL_PARTS:
        raise ValueError(f"the full run's part must be one of {pb.FULL_PARTS}, not {part!r}")
    return part


def chosen_runs(mode, part, only=None):
    """The runs a notebook runs: all of the trial's or of the part's, or, with only, the named runs of
    the full run's part, in the part's order. Only in the trial, an empty list, a name the part
    lacks, a repeat, or every run of the part (build the part without only) stops the build."""
    runs = pb.runs_for(mode, None if mode == "trial" else part)
    if only is None:
        return runs
    if mode != "full":
        raise ValueError("only the full run's notebook can run some of a part's runs")
    names = [pb.run_name(method, seed) for method, seed in runs]
    only = list(only)
    if not only or len(set(only)) != len(only) or not set(only) <= set(names):
        raise ValueError(f"only must name some of part {part}'s runs {names}, each once, not {only!r}")
    if len(only) == len(names):
        raise ValueError(f"only names every run of part {part}; build the part without it")
    return tuple(run for run, name in zip(runs, names) if name in only)


def only_names(mode, part, only):
    """The names of the runs only picks, in the part's order; None without only."""
    return None if only is None else [pb.run_name(method, seed) for method, seed in chosen_runs(mode, part, only)]


def folder_label(mode, part, only=None):
    names = only_names(mode, part, only)  # stops on only in the trial
    if mode == "trial":
        return mode
    return f"full_part{part}" + "".join(f"_{name}" for name in names or ())


def settings_text(mode, rows_sha256, part=1, group_size=pb.DEFAULT_GROUP_SIZE, spent_before=0.0, only=None):
    part = None if mode == "trial" else check_part(part)
    pb.check_group_size(group_size)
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
        """# The builder sets MODE, PART and RUNS. "trial" runs the float32 proof reading, head only's
# recording and 10 steps of each LoRA method on the trial rows; "full" runs one part of the full
# run: part 1 head only and 4-bit LoRA, part 2 16-bit LoRA, part 3 rsLoRA at rank 64.
MODE = __MODE__
PART = __PART__  # None in the trial
RUNS = __RUNS__  # (method, seed), in order; head only has no seed""",
    )
    text = swap(
        text,
        """ROWS_PATH = "/content/drive/MyDrive/decision-model-experiments/batch1/rows_2025_condB.jsonl"
ROWS_SHA256 = __ROWS_SHA256__
OUT_ROOT = "/content/drive/MyDrive/decision-model-experiments/batch1"
OUT_DIR = f"{OUT_ROOT}/{MODE}_{STARTED_UTC:%m-%d-%Y_%H%M%S}UTC\"""",
        f"""ROWS_PATH = "{DRIVE_FOLDER}/{ROWS_NAME}"
ROWS_SHA256 = __ROWS_SHA256__
OUT_ROOT = "{DRIVE_FOLDER}"
OUT_DIR = f"{{OUT_ROOT}}/__FOLDER___{{STARTED_UTC:%m-%d-%Y_%H%M%S}}UTC\"""",
    )
    text = swap(text, _OLD_RUN_SETTINGS, NEW_RUN_SETTINGS)
    text = swap(
        text,
        """f"This runtime has a {CARD_NAME}. A T4 lacks bfloat16, so Unsloth trains Qwen3.5 in "
        "float32 there, which is far slower. Choose""",
        """f"This runtime has a {CARD_NAME}. A T4 lacks bfloat16, which every method computes "
        "in. Choose""",
    )
    text = swap(text, 'print(f"Mode {MODE}, card', 'print(f"Mode {MODE}, part {PART}, {len(RUNS)} runs, card')
    runs = chosen_runs(mode, part, only)
    pb.check_runs(runs)
    return (
        text.replace("__MODE__", json.dumps(mode))
        .replace("__PART__", repr(part))
        .replace("__RUNS__", repr([list(run) for run in runs]))  # Python, not JSON: None
        .replace("__ROWS_SHA256__", json.dumps(rows_sha256))
        .replace("__FOLDER__", folder_label(mode, part, only))
        .replace("__GROUP_SIZE__", str(group_size))
        .replace("__TRAIN_STEPS__", str(pb.TRIAL_STEPS if mode == "trial" else pb.STEPS))
        .replace("__SPENT_BEFORE__", repr(pb.check_spent_before(spent_before)))
    )


def pins_text():
    lines = [
        "# Pinned on 14 December 2026 UTC: batch 4's installed versions (batch 3's, and NVML's library",
        "# for the energy counter), and batches 1 to 4's model at batch 3's revision.",
        f"PINNED_VERSIONS = {json.dumps(PINNED_VERSIONS)}",
        f"MODEL_REPO = {json.dumps(bn.MODEL_REPO)}",
        f"MODEL_REVISION = {json.dumps(bn.MODEL_REVISION)}",
        "# Batch 3's pins for the model's files: each file's size in bytes, and its SHA-256",
        "# (large-file storage) or git blob SHA-1 (any other file).",
        "PINNED_FILES = {",
        '    "4B": {',
    ]
    lines += [f"        {json.dumps(name)}: {json.dumps(pin)}," for name, pin in sorted(bn.MODEL_FILES.items())]
    lines += ["    },", "}"]
    return "\n".join(lines)


GUARD_SETUP = swap(
    swap(
        bn.GUARD_SETUP,
        "import run_metrics as rm\nimport unsloth_rows as ur\n\nimportlib.reload(rm)\nimportlib.reload(ur)\n",
        "import batch_runs as br\nimport layer_record as lr\nimport own_build as ob\nimport poker_build as pb\n"
        "import run_metrics as rm\nimport step_guard as sg\nimport unsloth_rows as ur\n\n"
        "importlib.reload(rm)\nimportlib.reload(ur)\nimportlib.reload(br)\nimportlib.reload(ob)\nimportlib.reload(lr)\n"
        "importlib.reload(pb)\nimportlib.reload(sg)\n",
    ),
    "# Steps 2 to 10 run inside GUARD.step: a failure writes finished.json with the error text.\n"
    "GUARD = rm.RunGuard(",
    "# Run again, this cell first ends the progress note it started before, so only one thread writes.\n"
    "if \"HEARTBEAT\" in globals() and HEARTBEAT.status == \"running\":\n"
    "    HEARTBEAT.stop(\"stopped\", step=\"the cell that sets up the guard ran again\")\n"
    "# The progress note (request 348): heartbeat.json in OUT_DIR, rewritten every 5 minutes and at\n"
    "# each phase change from the moment Drive mounts in step 2. Its last version says finished or\n"
    "# stopped. The card's memory comes from the power trace, which reads the card once a second.\n"
    "HEARTBEAT = hb.Heartbeat(\n"
    "    OUT_DIR, mode=MODE, part=PART, runs=[pb.run_name(method, seed) for method, seed in RUNS], start=START,\n"
    "    cu_per_hour=CU_PER_HOUR, spent_before=COMPUTE_UNITS_SPENT_BEFORE, cap=COMPUTE_UNIT_CAP,\n"
    "    memory=lambda: hb.card_memory_mib(SAMPLER.samples),\n"
    ")\n"
    "# Steps 2 to 8 run inside GUARD.step. A failure ends the progress note with \"stopped\", prints\n"
    "# the error and finished.json's text, writes finished.json and releases the runtime, and every\n"
    "# later step stops before it starts.\n"
    "GUARD = hb.StopOnFailure(",
)
GUARD_SETUP = swap(
    swap(
        GUARD_SETUP,
        "import step_guard as sg\nimport unsloth_rows as ur\n",
        "import step_guard as sg\nimport heartbeat as hb\nimport unsloth_rows as ur\n",
    ),
    "importlib.reload(sg)\n",
    "importlib.reload(sg)\nimportlib.reload(hb)\n",
)
GUARD_SETUP = swap(
    GUARD_SETUP,
    "    release=release_runtime if RELEASE_RUNTIME_ON_FAILURE else None,\n)",
    "    release=release_runtime if RELEASE_RUNTIME_ON_FAILURE else None,\n    heartbeat=HEARTBEAT,\n)",
)

# A mount that fails, or that returns without Drive in place, stops step 2 with a plain line, as in
# batch 4.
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
        swap(
            _MOUNT,
            "SAMPLER.start()",
            "SAMPLER.start()\nHEARTBEAT.start()  # the progress note's first version, at once, then every 5 minutes",
        ),
        'print("rows file fingerprint matches:", ROWS_PATH)',
        'print("rows file fingerprint matches:", ROWS_PATH)\npb.check_runs(RUNS)\nbr.check_rate(CU_PER_HOUR)',
    ),
    """# Card power and memory, and system memory, every second until the metrics cell.
SAMPLER = rm.Sampler(interval=1.0)""",
    """# The power trace, every second until the last step: the card's power, memory, use, SM clock,
# temperature and power limit, the system's memory, and NVML's energy counter once step 3 has
# installed NVML's library.
ENERGY = {"counter": None}
SAMPLER = rm.Sampler(read=lambda: lr.read_card_full(ENERGY["counter"]), interval=1.0)""",
)

_INSTALL = b4.INSTALL
_INSTALL = swap(_INSTALL, "batch 4 uses no Unsloth code", "batch 5 uses no Unsloth code")
_INSTALL = swap(_INSTALL, "is still installed; batch 4 removes it", "is still installed; batch 5 removes it")
_INSTALL = swap(_INSTALL, "before the models' downloads.", "before the model's 9 GB download.")
_INSTALL = swap(_INSTALL, 'project_name=f"decision_model_batch4_', 'project_name=f"decision_model_batch5_')
INSTALL = 'HEARTBEAT.phase("install")\n' + _INSTALL

READ = """HEARTBEAT.phase("read_rows")

import contextlib
import gc
import json
import resource

import torch

ROWS = pb.read_rows(ROWS_PATH)
COUNTS = pb.check_rows(ROWS, pb.PART_SIZES)  # the plan's parts and mix; no validation prompt is a training prompt
TRIAL = MODE == "trial"
# The rows this run trains on and scores, in file order: the trial trains on its 200 rows and scores
# the first 50 validation rows; the full run trains on the 5,440 training rows and scores all 3,300.
EXAMPLES = {
    "train": pb.examples(pb.chosen_rows(ROWS, "trial" if TRIAL else "train")),
    "validation": pb.examples(pb.chosen_rows(ROWS, "validation", limit=pb.TRIAL_VALIDATION_ROWS if TRIAL else None)),
}
KEYS = {part: [example["key"] for example in examples] for part, examples in EXAMPLES.items()}
# Every row of the file, for the word pieces; and the full run's training rows, whose widest group
# the trial puts through one step at a learning rate of 0 to measure the card's peak.
ALL_EXAMPLES = pb.examples(ROWS)
FULL_TRAIN = [i for i, example in enumerate(ALL_EXAMPLES) if example["part"] == "train"]
print(json.dumps({"rows by part and phase": COUNTS, "rows this run trains on": len(KEYS["train"]),
                  "rows it scores": len(KEYS["validation"])}))


def within_cap():
    \"\"\"Stop the run once the batch has reached its cap in compute units; run before every phase and
    every forward pass of training, recording and scoring.\"\"\"
    return pb.check_cap(START, CU_PER_HOUR, spent_before=COMPUTE_UNITS_SPENT_BEFORE, cap=COMPUTE_UNIT_CAP)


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
    "model": MODEL_REPO,
    "model_revision": MODEL_REVISION,
    "lora target modules, Unsloth's": ob.LORA_TARGET_MODULES,
    "kept in 16-bit when loading 4-bit, Unsloth's list": list(ob.KEEP_16_BIT),
    "group size": GROUP_SIZE,
    "groups per step": GROUPS_PER_STEP,
    "training steps": TRAIN_STEPS,
    # The code this run carries, so the report can match it to the repository's commit.
    "modules, SHA-256": {name: rm.sha256_file(name) for name in (
        "poker_build.py", "layer_record.py", "own_build.py", "run_metrics.py", "batch_runs.py", "unsloth_rows.py",
        "step_guard.py", "heartbeat.py",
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
        "card_peak_reserved_bytes, torch, phase so far": torch.cuda.max_memory_reserved(),
        "card_used_bytes, nvml": ENERGY["counter"].memory_used(),
    }


def new_phases():
    \"\"\"Phase records whose every start checks the cap.\"\"\"
    return lr.Phases(ENERGY["counter"], reset_peak=torch.cuda.reset_peak_memory_stats,
                     read_peak=torch.cuda.max_memory_allocated, guard=within_cap)


@contextlib.contextmanager
def measured(phases, phase, name, run_dir, not_recorded, codecarbon):
    \"\"\"One phase: its times, energy counter and memory peak, inside a CodeCarbon tracker.\"\"\"
    tracker = start_tracker(phase, name, run_dir, not_recorded)
    try:
        with phases.phase(phase):
            HEARTBEAT.phase(phase)  # after the phase's cap check
            yield
    finally:
        stop_tracker(tracker, phase, codecarbon, not_recorded)"""

# Batch 4's download, with token=False on both calls to Hugging Face (request 333): the model is
# public and pinned to a revision, so no call needs a token, and a call that looks one up asks
# Colab for the notebook's secret, which stops the run at a dialog while the runtime bills.
_DOWNLOAD_FUNCTION = swap(
    swap(
        b4.ONE_MODEL[b4.ONE_MODEL.index("def download_model(key, model_dir):"):b4.ONE_MODEL.index("\n\n\ndef one_model(key):")],
        'info = HfApi().model_info(spec["repo"], revision=spec["revision"], files_metadata=True)',
        'info = HfApi(token=False).model_info(spec["repo"], revision=spec["revision"], files_metadata=True, token=False)',
    ),
    'snapshot_download(spec["repo"], revision=spec["revision"], local_dir=model_dir, allow_patterns=sorted(pinned))',
    'snapshot_download(spec["repo"], revision=spec["revision"], local_dir=model_dir, allow_patterns=sorted(pinned),\n'
    '                      token=False)',
)

PREPARE = """import transformers
from huggingface_hub import HfApi, constants, snapshot_download
from huggingface_hub.utils import _auth as hub_auth

# The model is public and pinned to a revision, so no call sends a Hugging Face token (request 333).
# A call given no token looks one up, last in Colab's secrets, and Colab then stops the run with a
# dialog asking to grant this notebook a secret, while the runtime bills. Three things prevent it.
# The download passes token=False. The switch below, which huggingface_hub reads at each call, stops
# the lookup for every other call given no token. And the reader of Colab's secrets is replaced, so
# even a call that asks for a token outright, in any library, never reads them. The reader's name is
# private: if this version lacks it, the notebook says so, and the first two still hold.
constants.HF_HUB_DISABLE_IMPLICIT_TOKEN = True
if hasattr(hub_auth, "_get_token_from_google_colab"):
    hub_auth._get_token_from_google_colab = lambda: None
else:
    print("Note: this huggingface_hub has no reader of Colab's secrets to replace; token=False and the switch still apply.")


__DOWNLOAD_FUNCTION__


BATCH_PHASES = new_phases()
BATCH_NOT_RECORDED, BATCH_CODECARBON = {}, {}
with measured(BATCH_PHASES, "download", "setup", Path(OUT_DIR), BATCH_NOT_RECORDED, BATCH_CODECARBON):
    DOWNLOAD = download_model("4B", MODEL_DIR)
rm.write_json(Path(OUT_DIR) / "download.json", DOWNLOAD)

# Every prompt's word pieces, with the model's own tokenizer.
HEARTBEAT.phase("word_pieces")
TOKENIZER = transformers.AutoTokenizer.from_pretrained(MODEL_DIR)
PAD_ID = TOKENIZER.pad_token_id if TOKENIZER.pad_token_id is not None else TOKENIZER.eos_token_id
ALL_IDS = ob.encode(TOKENIZER, ALL_EXAMPLES)
IDS_BY_KEY = {example["key"]: ids for example, ids in zip(ALL_EXAMPLES, ALL_IDS)}
IDS = {part: [IDS_BY_KEY[key] for key in keys] for part, keys in KEYS.items()}
PROMPTS = pb.word_piece_summary(
    {part: [len(ids) for example, ids in zip(ALL_EXAMPLES, ALL_IDS) if example["part"] == part] for part in pb.PARTS},
    {part: [example["street"] for example in ALL_EXAMPLES if example["part"] == part] for part in pb.PARTS},
    MAX_SEQ_LENGTH,
)
LONGEST = PROMPTS["every row"]["longest"]
if LONGEST > MAX_SEQ_LENGTH:
    raise RuntimeError(f"a prompt has {LONGEST} word pieces, more than MAX_SEQ_LENGTH {MAX_SEQ_LENGTH}")
# Each letter must be one word piece after every prompt, the same one each time.
letter_sets = {tuple(pb.letter_token_ids(TOKENIZER, example)) for example in ALL_EXAMPLES}
if len(letter_sets) != 1:
    raise RuntimeError(f"the letters' word pieces differ between prompts: {sorted(letter_sets)}")
LETTER_IDS = list(letter_sets.pop())


def widest_group(group_size):
    \"\"\"The group_size longest prompts among the full run's training rows: the group that pads widest.\"\"\"
    chosen = [FULL_TRAIN[i] for i in pb.longest_rows([len(ALL_IDS[i]) for i in FULL_TRAIN], group_size)]
    return {
        "ids": [ALL_IDS[i] for i in chosen],
        "allowed": [pb.letter_allowed(ALL_EXAMPLES[i]) for i in chosen],
        "gold": [ALL_EXAMPLES[i]["gold_index"] for i in chosen],
        "keys": [ALL_EXAMPLES[i]["key"] for i in chosen],
    }


LAYERS = lr.layers_to_record(lr.MODELS["4B"]["layers"])
CHECK_IDS = IDS["validation"][:RECORD_BATCH]  # every reading check reads these 8 decisions
DATA_COMMON = {
    "rows_file": ROWS_PATH,
    "rows_sha256": ROWS_SHA256,
    "rows by part and phase": COUNTS,
    "rows this run trains on": len(KEYS["train"]),
    "rows this run scores": len(KEYS["validation"]),
    "prompt word pieces": PROMPTS,
    "letter word pieces": dict(zip(pb.LETTERS, LETTER_IDS)),
    "reading-check limits, logits": {
        lr.KEPT: lr.KEPT_AGAINST_EVERYWHERE_LIMIT,
        lr.BATCH: lr.BATCH_AGAINST_ALONE_LIMIT,
        "float32 proof, each comparison": lr.PROOF_LIMIT,
    },
    "prompt, first validation row": ob.prompt_text(TOKENIZER, EXAMPLES["validation"][0]),
}
SETUP_END = time.time()
ENERGY_AT_SETUP_END = ENERGY["counter"].read()
print(json.dumps({key: DATA_COMMON[key] for key in ("rows this run trains on", "rows this run scores", "letter word pieces")}))
print(json.dumps(PROMPTS, indent=1))
print(DATA_COMMON["prompt, first validation row"])


def predictions_of(scores, calls):
    \"\"\"The validation rows' predictions, each with its own call's seconds.\"\"\"
    seconds = [call["seconds"] for call in calls if call["phase"] == "scoring"]
    return [
        pb.prediction(example, row[: len(example["moves"])], s, len(ids))
        for example, row, s, ids in zip(EXAMPLES["validation"], scores, seconds, IDS["validation"])
    ]


def head_only(run, run_dir, phase, calls, data, out):
    \"\"\"The model as 4-bit numbers: the reading checks, the hidden numbers at eight layers for every
    row this run trains on and scores, in groups of 8, then the untrained letter design on the
    validation rows one at a time.\"\"\"
    with phase("load"):
        model, _, architecture = pb.load_for("head_only", MODEL_DIR)
    data["architecture"] = architecture
    data["loaded model"] = lr.model_facts(model, lr.MODELS["4B"])
    data["layers by kind"] = ob.layer_census(model)
    with phase("reading_check"):
        data["reading check"] = {
            "letter scores": lr.check_letter_reading(model, CHECK_IDS, PAD_ID, LETTER_IDS),
            "hidden numbers": lr.check_layers(model, CHECK_IDS, PAD_ID, LETTER_IDS, LAYERS),
        }
    record_ids, record_keys = IDS["train"] + IDS["validation"], KEYS["train"] + KEYS["validation"]
    record_parts = [example["part"] for example in EXAMPLES["train"] + EXAMPLES["validation"]]
    with phase("recording"):
        numbers, _, recorded, difference = lr.record_plays(
            model, record_ids, record_keys, PAD_ID, LETTER_IDS, LAYERS, batch_size=RECORD_BATCH,
            counter=ENERGY["counter"], phase="recording", model_key="4B", condition=None, memory=card_memory,
            guard=within_cap,
        )
    for call in recorded:
        call["run"] = run
    calls += recorded
    data["recording: last layer against the output layer's input, largest difference"] = difference
    # Held in out until saved, so a stop at the next phase's cap check still saves them.
    out["numbers"] = (record_keys, record_parts, [len(ids) for ids in record_ids], numbers)
    del numbers
    with phase("save_numbers"):
        data["numbers"] = pb.save_numbers(run_dir / "numbers", *out["numbers"], rows_sha256=ROWS_SHA256)["files"]
        del out["numbers"]  # only once saved, so save_what_exists tries a failed save again
    with phase("scoring"):
        scores, scored = pb.score_calls(model, IDS["validation"], KEYS["validation"], PAD_ID, LETTER_IDS,
                                        warmup=WARMUP_CALLS, counter=ENERGY["counter"], run=run, memory=card_memory,
                                        guard=within_cap)
    calls += scored
    del model
    out["predictions"] = predictions_of(scores, scored)
    out["predictions file"] = "predictions_untrained.jsonl"


def lora(run, run_dir, phase, calls, data, out, method, seed):
    \"\"\"One LoRA method with one seed: load, add the adapters, train, check the reading, score the
    validation rows one at a time and, in the full run, save the adapters. In the trial, a method
    whose card memory passes the limit, or runs out, in groups of 8 tries groups of 4.\"\"\"
    with phase("load"):
        model, _, architecture = pb.load_for(method, MODEL_DIR)
        data["architecture"] = architecture
        data["loaded model"] = lr.model_facts(model, lr.MODELS["4B"])
        data["layers by kind"] = ob.layer_census(model)
        model, data["lora"] = pb.add_lora(model, seed, method)
    data["training"] = {
        "seed": seed, "rank": pb.METHODS[method]["rank"], "alpha": pb.METHODS[method]["alpha"],
        "use_rslora": pb.METHODS[method]["use_rslora"], "scale": pb.lora_scale(method), "dropout": LORA_DROPOUT,
        "rows per step": pb.ROWS_PER_STEP, "steps": TRAIN_STEPS, "learning_rate": LEARNING_RATE,
        "warmup_steps": WARMUP_STEPS, "lr_scheduler": LR_SCHEDULER, "weight_decay": WEIGHT_DECAY,
        "max_grad_norm": MAX_GRAD_NORM, "loss": "cross entropy over each decision's letters",
    }
    allowed = [pb.letter_allowed(example) for example in EXAMPLES["train"]]
    gold = [example["gold_index"] for example in EXAMPLES["train"]]
    attempts = out["attempts"] = []
    out["logs"] = {}  # each attempt's log and step seconds, by group size
    for group in (pb.trial_group_sizes(GROUP_SIZE) if TRIAL else (GROUP_SIZE,)):
        record, error = {"log": [], "seconds": {}, "calls": []}, None
        HEARTBEAT.watch_training(record["log"], TRAIN_STEPS)  # the note reads the step and loss from the log
        out["logs"][group] = (record["log"], record["seconds"])
        out["log"], out["step_seconds"] = record["log"], record["seconds"]
        try:
            with phase(f"training, groups of {group}"):
                pb.train_letters(
                    model, IDS["train"], allowed, gold, LETTER_IDS, PAD_ID, KEYS["train"], seed=seed, group_size=group,
                    steps=TRAIN_STEPS, learning_rate=LEARNING_RATE, warmup_steps=WARMUP_STEPS,
                    weight_decay=WEIGHT_DECAY, max_grad_norm=MAX_GRAD_NORM, counter=ENERGY["counter"], run=run,
                    memory=card_memory, guard=within_cap, longest=widest_group(group) if TRIAL else None,
                    record=record,
                )
        except RuntimeError as caught:  # torch.cuda.OutOfMemoryError is one
            if not (TRIAL and pb.ran_out_of_memory(caught)):
                raise
            error = f"{type(caught).__name__}: {str(caught)[:400]}"
        finally:
            calls += record["calls"]  # kept even when the cap stops training
        if error is not None:
            model.zero_grad(set_to_none=True)
            model.eval()
        attempts.append(pb.attempt_record(group, record["calls"], record["log"], record["seconds"], error,
                                          MEMORY_LIMIT_BYTES))
        fresh_card()  # frees what the attempt cached, so the next attempt's peak is its own
        if attempts[-1]["fits"]:
            break
    # In the trial, a second attempt goes on from the first one's adapters, so the scores follow
    # every attempt's steps; the trial's scores check the pipeline, they are not results.
    data["training"]["steps before scoring, every attempt"] = sum(a["losses"]["steps"] for a in attempts)
    if not TRIAL:
        # Saved before the reading check and the scoring, so a stop in either keeps the training;
        # held in out until saved, so a stop at this phase's own cap check still saves them.
        out["trained model"] = model
        with phase("save_adapters"):
            model.save_pretrained(str(run_dir / "model"))  # the LoRA adapters only
            del out["trained model"]
    with phase("reading_check_after_training"):
        data["reading check, after training"] = lr.check_letter_reading(model, CHECK_IDS, PAD_ID, LETTER_IDS)
    with phase("scoring"):
        scores, scored = pb.score_calls(model, IDS["validation"], KEYS["validation"], PAD_ID, LETTER_IDS,
                                        warmup=WARMUP_CALLS, counter=ENERGY["counter"], run=run, memory=card_memory,
                                        guard=within_cap)
    calls += scored
    out["predictions"] = predictions_of(scores, scored)
    del model


def save_work(run_dir, calls, out):
    \"\"\"Write a run's calls, with their energy and cost, its predictions, its training logs, the
    power trace so far and, last, its trained adapters or recorded numbers if not yet saved, so a
    failed save of either loses nothing else.\"\"\"
    lr.add_trace_energy(calls, SAMPLER.samples)
    lr.add_call_costs(calls, CU_PER_HOUR, USD_PER_CU)
    lr.write_calls(run_dir / "calls.jsonl", calls)
    if out.get("predictions") is not None:
        rm.write_jsonl(run_dir / out.get("predictions file", "predictions.jsonl"), out["predictions"])
    if out.get("log"):  # the last attempt's, which the scores follow
        rm.write_csv(run_dir / "train_log.csv", rm.train_log_rows(out["log"], out["step_seconds"]), rm.TRAIN_LOG_FIELDS)
    if len(out.get("logs") or {}) > 1:  # the trial tried two group sizes: each attempt's log too
        for group, (log, seconds) in out["logs"].items():
            rm.write_csv(run_dir / f"train_log_groups{group}.csv", rm.train_log_rows(log, seconds), rm.TRAIN_LOG_FIELDS)
    lr.write_trace(Path(OUT_DIR) / "power_trace.csv", SAMPLER.samples)
    if out.get("trained model") is not None:  # a stop before the adapters were saved
        out.pop("trained model").save_pretrained(str(run_dir / "model"))
    if out.get("numbers") is not None:
        pb.save_numbers(run_dir / "numbers", *out.pop("numbers"), rows_sha256=ROWS_SHA256)


def save_what_exists(run_dir, calls, out, phases, error):
    \"\"\"After a stop inside a run (the cap, or any error): write what the run has made, so the units
    it spent are not lost, and then stopped.json with the error, the phases so far and, if saving
    the work failed too, that error. A failure here is printed, never raised over the stop.\"\"\"
    stopped = {"error": f"{type(error).__name__}: {str(error)[:2000]}", "phases so far": phases.records}
    try:
        save_work(run_dir, calls, out)
    except Exception as save_error:
        print(f"Could not save the stopped run's work: {save_error!r}")
        stopped["error while saving the work"] = f"{type(save_error).__name__}: {str(save_error)[:2000]}"
    try:
        stopped["saved"] = sorted(path.name for path in run_dir.iterdir())
        rm.write_json(run_dir / "stopped.json", stopped)
    except Exception as write_error:
        print(f"Could not write stopped.json: {write_error!r}")


def one_run(method, seed):
    \"\"\"Load, train, score and save one run; return its summary.\"\"\"
    run = pb.run_name(method, seed)
    HEARTBEAT.begin_run(run, method, seed)
    run_dir = Path(OUT_DIR) / run
    run_dir.mkdir(parents=True, exist_ok=True)
    not_recorded, codecarbon, calls, out = dict(NOT_RECORDED), {}, [], {}
    allocated_at_start = fresh_card()
    phases = new_phases()
    data = DATA_COMMON | {"method": method, "seed": seed}

    def phase(label):
        return measured(phases, label, run, run_dir, not_recorded, codecarbon)

    try:
        if method == "head_only":
            head_only(run, run_dir, phase, calls, data, out)
        else:
            lora(run, run_dir, phase, calls, data, out, method, seed)
    except Exception as error:
        save_what_exists(run_dir, calls, out, phases, error)
        raise
    gc.collect()
    torch.cuda.empty_cache()

    # Save the run's work first, so a failure while gathering the metrics loses nothing else.
    HEARTBEAT.phase("save_records")
    save_work(run_dir, calls, out)
    HEARTBEAT.phase("metrics")
    setup = SETUP | {
        "card_allocated_bytes_at_run_start": allocated_at_start,
        "process_peak_resident_bytes, notebook so far": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    }
    metrics = pb.run_metrics(
        mode=MODE, part=PART, run=run, method=method, seed=seed, phases=phases.records, samples=SAMPLER.samples,
        calls=calls, codecarbon=codecarbon, cu_per_hour=CU_PER_HOUR, usd_per_cu=USD_PER_CU, setup=setup, data=data,
        not_recorded=not_recorded, energy_counter=ENERGY["counter"].record(), log=out.get("log"),
        step_seconds=out.get("step_seconds"), attempts=out.get("attempts"), predictions=out["predictions"],
    )
    rm.write_json(run_dir / "metrics.json", metrics)
    rm.RunGuard(run_dir).finish_ok()  # this run's finished.json, written last
    return pb.run_summary(metrics)


print("runs:", [pb.run_name(method, seed) for method, seed in RUNS])""".replace("__DOWNLOAD_FUNCTION__", _DOWNLOAD_FUNCTION)

PROOF = """# The float32 proof reading (request 228), batch 4's lr.proof_reading: the reading checks' 8
# decisions read in float32 at the kept positions, at every position and alone; both comparisons
# must match within lr.PROOF_LIMIT logits, so a real padding fault stops the run. It runs first, on an
# empty card. It loads only with 3 GB free beyond the 18.64 GB of float32 weights, and reads only if
# the card then holds the scores at every position plus 1 GB. A mismatch stops the run; a card too
# full, or any other failure to read, is recorded and the trial goes on, since the bfloat16 checks
# still run before every method's scores.
fresh_card()
with measured(BATCH_PHASES, "float32_proof", "setup", Path(OUT_DIR), BATCH_NOT_RECORDED, BATCH_CODECARBON):
    try:
        PROOF = pb.float32_proof(MODEL_DIR, CHECK_IDS, PAD_ID, LETTER_IDS)
    except pb.ReadingMismatch:
        raise
    except Exception as error:
        PROOF = {"ran": False, "reason": f"{type(error).__name__}: {str(error)[:500]}"}
fresh_card()
rm.write_json(Path(OUT_DIR) / "float32_proof.json", PROOF)
print(json.dumps(PROOF, indent=1))"""

RUN_ALL = """RESULTS = []
for method, seed in RUNS:
    with GUARD.step(f"7 run {pb.run_name(method, seed)}"):
        print(f"--- {pb.run_name(method, seed)}, started {time.strftime('%H:%M:%S')} UTC")
        RESULTS.append(one_run(method, seed))
        gc.collect()
        torch.cuda.empty_cache()
        print(json.dumps(RESULTS[-1], indent=1))"""

FINISH = """HEARTBEAT.phase("batch_metrics")
BATCH_END = time.time()
ENERGY_AT_END = ENERGY["counter"].read()
SAMPLER.stop()
if SAMPLER.errors:
    NOT_RECORDED["some card readings"] = f"{len(SAMPLER.errors)} readings failed, first: {SAMPLER.errors[0]}"
out = Path(OUT_DIR)
lr.write_trace(out / "power_trace.csv", SAMPLER.samples)
ADVICE, FORECAST = None, None
if TRIAL:
    # The group size for the full run, and the full run's cost at the trial's measured speeds.
    ADVICE = pb.group_size_advice(RESULTS)
    if ADVICE["group size"] is not None:
        try:
            FORECAST = pb.predict_full_run(
                RESULTS, setup_seconds=SETUP_END - START, cu_per_hour=CU_PER_HOUR, group_size=ADVICE["group size"],
                trial_units=COMPUTE_UNITS_SPENT_BEFORE + rm.compute_units(BATCH_END - START, CU_PER_HOUR),
            )
        except Exception as error:  # the forecast only advises; batch_metrics.json keeps the advice
            FORECAST = {"error": repr(error)}
BATCH_METRICS = pb.batch_metrics(
    mode=MODE,
    part=PART,
    times={"start": START, "setup_end": SETUP_END, "end": BATCH_END},
    runs=RESULTS,
    samples=SAMPLER.samples,
    cu_per_hour=CU_PER_HOUR,
    usd_per_cu=USD_PER_CU,
    compute_units_at_start=COMPUTE_UNITS_AT_START,
    spent_before=COMPUTE_UNITS_SPENT_BEFORE,
    energy={"start": ENERGY_AT_SETUP_END, "end": ENERGY_AT_END},
    not_recorded=NOT_RECORDED | BATCH_NOT_RECORDED,
    prompts=PROMPTS,
    download=DOWNLOAD,
    prediction=FORECAST,
    advice=ADVICE,
    setup_phases=lr.phase_report(BATCH_PHASES.records, SAMPLER.samples, BATCH_CODECARBON, CU_PER_HOUR, USD_PER_CU),
    proof=PROOF if TRIAL else None,
)
VERSIONS = {
    "python": sys.version,
    "packages": PACKAGES,
    "model": {"repo": MODEL_REPO, "revision": MODEL_REVISION, "files": PINNED_FILES["4B"]},
    "card": {"name": CARD_NAME, "memory": CARD_MEMORY, "driver": DRIVER_VERSION},
    "cuda": {"driver": SETUP["cuda, driver"], "torch": SETUP["cuda, torch"], "cudnn": SETUP["cudnn"]},
    "linear-attention kernels": SETUP["linear-attention kernels"],
    "modules, SHA-256": SETUP["modules, SHA-256"],
    "energy counter": ENERGY["counter"].record(),
}
rm.write_json(out / "batch_metrics.json", BATCH_METRICS)
rm.write_json(out / "versions.json", VERSIONS)
# The progress note's last version, "finished", goes before finished.json, which is written last.
print("progress note:", HEARTBEAT.stop("finished"))
GUARD.finish_ok()  # finished.json, written last
print(json.dumps({key: BATCH_METRICS[key] for key in ("seconds", "card_energy", "cost", "group size advice",
                                                      "full run forecast")}, indent=1))
print("saved to", out)"""


LAST_NOTE = (
    "The next cell runs every method and seed, writes the batch's metrics and `finished.json`, and then releases "
    "the runtime, so it stops costing compute units. It releases the runtime even when a run fails or the batch "
    "reaches its cap, and even if this tab has closed. When it has ended, read your compute-unit balance in Colab "
    "and tell Claude, with the name of the run folder."
)
LAST_CELL_HEAD = """# Steps 7 and 8 and the runtime's release share this one cell (request 349). Colab keeps Run all's
# queue in the browser: if this tab closes, the running cell goes on, but later cells may never
# start. Here the finally block releases the runtime whether the runs finish, fail or stop at the
# cap, after the progress note's last version and finished.json (and a stopped run's stopped.json).
# Only a stop you type leaves the runtime on.
"""


def last_cell_text():
    """The runs, the batch's metrics and Drive's flush inside try, and the release in finally."""
    body = RUN_ALL + "\n\n" + bn.guarded("8 gather the batch's metrics and write them", FINISH) + bn.UNMOUNT
    indented = "\n".join("    " + line if line.strip() else "" for line in body.split("\n"))
    return LAST_CELL_HEAD + "try:\n" + indented + "\nfinally:\n    GUARD.release_at_end(release_runtime)"


LORA_SENTENCE = (
    " Each LoRA model trains 170 steps of 32 rows, one pass over the 5,440 training rows, in groups of __GROUP_SIZE__ "
    "rows per forward pass (the trial's advice), and scores the 3,300 validation rows one at a time; its adapters are "
    "saved."
)
ONLY_WHAT = (
    "This notebook runs only __ONLY__ of part __PART__ of the full run, in a runtime of its own. In part __PART__ "
    "as a whole, __PART_RUNS__."
)


def intro_text(mode, part, spent_before, group_size, only=None):
    what = WHAT_IT_DOES[mode]
    names = only_names(mode, part, only)
    if names:
        what = swap(what, "This is part __PART__ of the full run: __PART_RUNS__.", ONLY_WHAT)
        what = what.replace("__ONLY__", " and ".join(f"`{name}`" for name in names))
        if all(pb.METHODS[method]["rank"] is None for method, _ in chosen_runs(mode, part, only)):
            what = swap(what, LORA_SENTENCE, "")  # no LoRA run: no training to describe
    if mode == "full":
        what = what.replace("__PART__", str(part)).replace("__PART_RUNS__", PART_RUNS[part])
    title = "trial run" if mode == "trial" else f"full run, part {part} of 3"
    text = INTRO
    if names:
        title += ", " + " and ".join(names) + " only"
        text = swap(text, "with one subfolder per run, such as `lora_4bit_seed3407`.",
                    "with one subfolder per run: " + ", ".join(f"`{name}`" for name in names) + ".")
    else:  # the example is one of this notebook's own runs: part 2's are lora_16bit_seed3407 and so on
        first = next(pb.run_name(method, seed) for method, seed in chosen_runs(mode, part) if seed is not None)
        text = swap(text, "such as `lora_4bit_seed3407`.", f"such as `{first}`.")
    return (
        text.replace("__TITLE__", title).replace("__WHAT__", what).replace("__FOLDER__", folder_label(mode, part, only))
        .replace("__SPENT_BEFORE__", f"{spent_before:g}").replace("__GROUP_SIZE__", str(group_size))
        .replace("__CAP__", f"{pb.COMPUTE_UNIT_CAP:g}")
    )


def build(mode, rows_sha256, part=1, group_size=pb.DEFAULT_GROUP_SIZE, spent_before=0.0, only=None):
    """One notebook. part picks the full run's part (the trial ignores it); group_size is the rows
    per forward pass while training; spent_before is the compute units the batch spent before
    this run; only, if given, names the part's runs to run, and the notebook runs just those."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
    rows_sha256 = bn.check_sha256(rows_sha256)
    part = None if mode == "trial" else check_part(part)
    pb.check_group_size(group_size)
    spent_before = pb.check_spent_before(spent_before)
    chosen_runs(mode, part, only)
    cells = [
        bn.markdown(intro_text(mode, part, spent_before, group_size, only)),
        bn.code(b2.INPUTS),
        bn.code(settings_text(mode, rows_sha256, part, group_size, spent_before, only)),
        bn.code(pins_text()),
        *[bn.code(bn.module_cell_text(name)) for name in MODULES],
        bn.code(GUARD_SETUP + bn.guarded("2 mount Drive and check the rows file", MOUNT)),
        bn.code(bn.guarded("3 install the pinned packages", INSTALL)),
        bn.code(bn.guarded("4 read the rows and check the cap", READ)),
        bn.code(bn.guarded("5 download the model, read the prompts and define the runs", PREPARE)),
    ]
    if mode == "trial":
        cells.append(bn.code(bn.guarded("6 the float32 proof reading", PROOF)))
    else:
        cells.append(bn.code("PROOF = None  # the float32 proof reading runs in the trial only"))
    cells += [
        bn.markdown(LAST_NOTE),
        bn.code(last_cell_text()),  # the runs, the metrics and the release: one cell (request 349)
    ]
    return {
        "cells": cells,
        "metadata": bn.build("trial", bn.PLACEHOLDER_SHA256)["metadata"],
        "nbformat": 4,
        "nbformat_minor": 4,  # 4, not 5: version 5 needs an id on every cell
    }


def notebook_name(mode, part=1, only=None):
    """The trial's notebook, or the full run's part, with only's runs if given, such as
    decision_model_batch5_full_part2.ipynb."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
    if mode == "full":
        check_part(part)
    return f"decision_model_batch5_{folder_label(mode, part, only)}.ipynb"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rows-sha256", required=True, help="the rows file's SHA-256, 64 hex characters")
    parser.add_argument("--part", type=int, default=1, help="the full run's part, 1, 2 or 3 (default 1)")
    parser.add_argument("--group-size", type=int, default=pb.DEFAULT_GROUP_SIZE,
                        help="rows per forward pass while training, 8 or 4; after the trial, its advice (default 8)")
    parser.add_argument("--units-spent-before", type=float, default=0.0,
                        help="compute units the batch spent before these runs (default 0)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="folder for the notebooks")
    parser.add_argument("--mode", choices=MODES, default=None,
                        help="write only this notebook, trial or full (default: both)")
    parser.add_argument("--only", nargs="+", default=None, metavar="RUN",
                        help="run only these of the part's runs, such as lora_4bit_seed3409, but not all of them; "
                             "writes only a full-run notebook, under its own name")
    args = parser.parse_args(argv)
    try:
        sha = bn.check_sha256(args.rows_sha256)
        check_part(args.part)
        pb.check_group_size(args.group_size)
        spent_before = pb.check_spent_before(args.units_spent_before)
        if args.only is not None:
            if args.mode == "trial":
                raise ValueError("--only picks runs of the full run's part; the trial has none")
            chosen_runs("full", args.part, args.only)
    except ValueError as error:
        parser.error(str(error))
    args.out.mkdir(parents=True, exist_ok=True)
    modes = ("full",) if args.only is not None else (args.mode,) if args.mode else MODES
    for mode in modes:
        path = args.out / notebook_name(mode, args.part, args.only)
        path.write_text(bn.text_of(build(mode, sha, args.part, args.group_size, spent_before, args.only)),
                        encoding="utf-8")
        print("wrote", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
