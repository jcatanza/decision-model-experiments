"""Batch 4: what the frozen model knows, at three sizes.

For Qwen3.5 at 0.8, 4 and 9 billion weights, on Condition A's and Condition B's prompts, one
forward pass per batch of 8 plays records the hidden numbers at the prompt's last word piece at
eight layers, and the untrained letter scores there. No model trains on Colab; the laptop fits the
heads later (fit_frozen_heads.py). In the trial and the full run, each model's latency is also
timed: 5 warm-up calls, then held-out plays one at a time. The held-out-alone run reads only the
held-out plays, each alone in its own forward pass, as batch 3 read its held-out plays; that
recording is itself the latency timing.

Every forward pass is one call, and each call's record holds its start and end times, its plays,
its word pieces with and without padding, the card's energy from NVML's total-energy counter read
before and after it, and the card's memory. A later report can rebuild any total from the calls.

The batch 4 notebooks carry this module word for word. It imports only the standard library at the
top; the parts that need torch, numpy or pynvml import them inside the function, so the laptop's
tests can import the rest without them.
"""

import contextlib
import csv
import json
import math
import statistics
import subprocess
import time
from pathlib import Path

try:  # in the notebook, the modules sit beside this file
    import own_build as ob
    import run_metrics as rm
except ImportError:  # on the laptop
    from decision_model import own_build as ob
    from decision_model import run_metrics as rm

# The three models, each at its pinned revision (the plan of 14 December 2026, section 1). The
# hidden numbers per layer and the layer counts are the models' own settings; the notebook stops
# if a loaded model differs. ties_embeddings is what the plan says of the output layer: the 9B
# keeps its own output layer, so it is not the input embedding; None means the plan says nothing.
MODELS = {
    "0.8B": {
        "repo": "unsloth/Qwen3.5-0.8B",
        "revision": "23c69c53358a07516b5827588b3fdb12ae78fd65",
        "layers": 24,
        "hidden": 1024,
        "ties_embeddings": None,
        "files, the plan's count": 16,
    },
    "4B": {
        "repo": "unsloth/Qwen3.5-4B",
        "revision": "3764fa359b9082ea5a1e4a5e3ac3aaf6e9671636",  # batch 3's
        "layers": 32,
        "hidden": 2560,
        "ties_embeddings": None,
        "files, the plan's count": 17,
    },
    "9B": {
        "repo": "unsloth/Qwen3.5-9B",
        "revision": "005429cee5cb648998cf2b70eebdd83175989c9a",
        "layers": 32,
        "hidden": 4096,
        "ties_embeddings": False,
        "files, the plan's count": 19,
    },
}
MODEL_ORDER = ("0.8B", "4B", "9B")  # smallest first, so the 9B's memory is tried last
CONDITIONS = ("A", "B")
# The runs: the trial, the full run, and the held-out-alone run of 15 December 2026. The full run
# read the held-out plays in batches of 8; batch 3 read them one at a time. The held-out-alone run
# reads them as batch 3 did, so its heads can be checked against batch 3's 0.177 points per play.
HELDOUT_ALONE = "heldout_alone"
RUN_MODES = ("trial", "full", HELDOUT_ALONE)
ONE_AT_A_TIME = "one at a time"
LAYERS_PER_MODEL = 8
BATCH_SIZE = 8
WARMUP_CALLS = 5
LATENCY_PLAYS = 100
TRIAL_TRAIN_PLAYS = 50  # the trial reads the first 50 training plays and the 50 trial plays
IDLE_SECONDS = 30
# The last recorded layer must equal the output layer's input, which batch 3 recorded. They are
# the same numbers, so any difference above this means a wrong index.
HIDDEN_CHECK_TOLERANCE = 1e-3
# The reading check's two comparisons of the letter scores of Condition B's first 8 plays, and the
# limit of each, in logits (check_letter_reading). Batch 3 held both to 0.5 (own_build.CHECK_TOLERANCE).
KEPT = "kept positions against every position"
BATCH = "in a batch against alone"
# The same hidden numbers through the output layer twice: once at the kept positions, once at all.
KEPT_AGAINST_EVERYWHERE_LIMIT = 0.5
# Each play read in the batch against the same play read alone. The 4-bit models sum in bfloat16,
# and a batch sums in a different order from a lone reading, so the gap builds up through the
# layers. The 0.8B model differed by 0.75 in its trial of 14 December 2026 (23:23 UTC). In the trial
# and the full run of 15 December 2026, its largest letter score was 21.375. Between 16 and 32,
# bfloat16 moves in steps of 0.125, and the model again differed by 0.75: six steps. So the gap is
# not rounding at scores between 32 and 64. In float32 the same 8 plays differed by 0.0000458
# (proof_float32), so it is not padding either: it comes from the batched 16-bit arithmetic. Batch
# 3's 4B model differed by 0.25. Every reading of batches 3 and 4 stays under the limit of 1.0; the
# 0.8B model's 0.75 is the largest.
BATCH_AGAINST_ALONE_LIMIT = 1.0
# The trial's 32-bit proof reading (proof_float32): the 0.8B model, every weight in float32, reads
# the same 8 plays in the batch and alone, with no bfloat16. float32's step at scores of 32 to 64 is
# 0.000004, and a tiny made-up Qwen3.5 network differed by 0.00000009, so correct padding stays far
# under 0.01. A wrong position or a pad word piece leaking into a play moves a score by whole
# logits, a hundred times the limit or more.
PROOF_MODEL = "0.8B"
PROOF_LIMIT = 0.01
PROOF_RECORD = "32-bit proof reading, float32"
PROOF_PHASE = "proof_float32"
LICENSE = "apache-2.0"
OUTPUT_TOKENS = "zero: the model reads each prompt and writes no text"
# The batch's cap in compute units: 6 in the plan of 14 December 2026 (sections 6 and 8), raised to
# 9 by Joseph on 15 December 2026, after the failed rerun's idle runtime. A run checks it before
# every phase and every call, and stops at the first check that finds the batch at the cap. A phase
# under way, such as a download, ends first, so the batch can pass the cap by its rest.
COMPUTE_UNIT_CAP = 9.0
# What each hidden_states index holds in transformers' output (output_hidden_states=True), as the
# notebook's reading check confirms on the card: index 0 is the word-piece embeddings, the input
# of layer 1; index k, for k from 1 to L - 1, is the output of layer k; index L, the last, is the
# output of layer L after the model's final norm, which is the output layer's input. Batch 3's
# frozen model read exactly that last one.
LAYER_MEANING = (
    "hidden_states[k] for layer k: the output of decoder layer k at the prompt's last word piece; "
    "for the last layer, after the model's final norm, so it is the output layer's input, the "
    "numbers batch 3's frozen model read"
)


def layers_to_record(n_layers, count=LAYERS_PER_MODEL):
    """Every (n_layers / count)-th layer, ending with the last: 3, 6, ..., 24 for 24 layers."""
    if n_layers % count:
        raise ValueError(f"{n_layers} layers do not split into {count} equal steps")
    step = n_layers // count
    return tuple(range(step, n_layers + 1, step))


def model_folder(key):
    """The run's subfolder for one model, such as qwen3.5-0.8b."""
    return f"qwen3.5-{key.lower()}"


def check_cap(start, cu_per_hour, *, spent_before=0.0, cap=COMPUTE_UNIT_CAP, clock=time.time):
    """The batch's compute units so far: those spent before this run, plus this run's hours since
    start times the rate. Stops the run (RuntimeError) once they reach the cap; the notebook's guard
    then writes finished.json "failed" and releases the runtime."""
    units = spent_before + rm.compute_units(clock() - start, cu_per_hour)
    if units >= cap:
        raise RuntimeError(
            f"The batch has used {units:.2f} compute units ({spent_before:.2f} before this run), which "
            f"reaches its cap of {cap:g}. The run stops here; ask Joseph before spending more."
        )
    return units


def check_models(models=MODELS, order=MODEL_ORDER):
    """Stop unless every model in the order is described, with eight layers to record."""
    if sorted(order) != sorted(models):
        raise ValueError(f"the model order {order} does not match the models {sorted(models)}")
    for key in order:
        spec = models[key]
        layers = layers_to_record(spec["layers"])
        if len(layers) != LAYERS_PER_MODEL or layers[-1] != spec["layers"]:
            raise ValueError(f"{key}: layers {layers} are not eight, ending with the last")
        if len(spec["revision"]) != 40:
            raise ValueError(f"{key}: the revision must be a full 40-character commit")
    return {key: layers_to_record(models[key]["layers"]) for key in order}


# ---------------------------------------------------------------------------- plays


def chosen_rows(rows, mode, train_plays=TRIAL_TRAIN_PLAYS):
    """The plays a run reads, in file order: in the trial, the first train_plays training plays and
    the trial plays; in the full run, every play; in the held-out-alone run, every held-out play.
    No 2026 play may appear anywhere in the rows."""
    if mode not in RUN_MODES:
        raise ValueError(f"mode must be one of {RUN_MODES}, not {mode!r}")
    out, train_seen = [], 0
    for row in rows:
        if str(row["game_id"]).startswith("2026") or str(row["play_key"]).startswith("2026"):
            raise ValueError(f"{row['play_key']}: a 2026 play; the 2026 plays stay unused")
        if mode == "full":
            out.append(row)
        elif mode == HELDOUT_ALONE:
            if row["split"] == "heldout":
                out.append(row)
        elif row["split"] == "train":
            if train_seen < train_plays:
                out.append(row)
            train_seen += 1
        elif row["trial"]:
            out.append(row)
    return out


def examples_of(rows):
    """own_build's examples for rows of both parts, in the rows' order, each with its split."""
    out = []
    for row in rows:
        example = ob.examples([row], row["split"])[0]
        example["split"] = row["split"]
        out.append(example)
    return out


def latency_indices(examples, plays=LATENCY_PLAYS):
    """The first `plays` held-out plays among the examples, as indices."""
    return [i for i, example in enumerate(examples) if example["split"] == "heldout"][:plays]


# ---------------------------------------------------------------------------- downloads


def sibling_pin(sibling):
    """A file's pin from Hugging Face's listing: size and SHA-256 for a large-file-storage file,
    size and git blob SHA-1 for any other file."""
    lfs = getattr(sibling, "lfs", None)
    if lfs:
        get = lfs.get if isinstance(lfs, dict) else (lambda name: getattr(lfs, name, None))
        size = get("size")
        return {"size": int(sibling.size if size is None else size), "sha256": get("sha256")}
    return {"size": int(sibling.size), "git_sha1": sibling.blob_id}


def license_of(info):
    """The license the model card states, or None."""
    data = getattr(info, "card_data", None)
    if data is None:
        return None
    value = data.get("license") if isinstance(data, dict) else getattr(data, "license", None)
    return value if isinstance(value, str) else None


def describe_files(folder, pinned, clock=time.perf_counter):
    """Check a downloaded model folder against its pins, and describe every pinned file: its bytes,
    its SHA-256 and the seconds that took. Returns (facts, problems). Any Python file is refused;
    the downloader's own ".cache" folder is ignored."""
    folder = Path(folder)
    problems = []
    for path in sorted(folder.rglob("*")):
        relative = path.relative_to(folder).as_posix()
        if relative.split("/")[0] == ".cache" or not path.is_file():
            continue
        if relative.endswith(".py"):
            problems.append(f"refused: {relative} is a Python file")
        elif relative not in pinned:
            problems.append(f"not in the pinned list: {relative}")
    files = {}
    for name, pin in sorted(pinned.items()):
        path = folder / name
        if not path.is_file():
            problems.append(f"missing: {name}")
            continue
        began = clock()
        fact = {"bytes": path.stat().st_size, "sha256": rm.sha256_file(path)}
        if fact["bytes"] != pin["size"]:
            problems.append(f"{name}: {fact['bytes']} bytes, pinned {pin['size']}")
        elif "sha256" in pin:
            if fact["sha256"] != pin["sha256"]:
                problems.append(f"{name}: SHA-256 {fact['sha256']}, pinned {pin['sha256']}")
        else:
            fact["git_sha1"] = rm.git_blob_sha1(path)
            if fact["git_sha1"] != pin["git_sha1"]:
                problems.append(f"{name}: git blob SHA-1 {fact['git_sha1']}, pinned {pin['git_sha1']}")
        fact["seconds to fingerprint"] = clock() - began
        files[name] = fact
    facts = {
        "files": files,
        "file count": len(files),
        "bytes": sum(fact["bytes"] for fact in files.values()),
        "seconds to fingerprint": sum(fact["seconds to fingerprint"] for fact in files.values()),
    }
    return facts, problems


# ---------------------------------------------------------------------------- the card's readings


class EnergyCounter:
    """The card's total-energy counter through NVML, in millijoules since the driver loaded.

    If NVML or the counter is unavailable, available is False, reason says why, and read() gives
    None: the run then falls back to the power trace and never stops for it."""

    def __init__(self, index=0, nvml=None):
        self.available, self.reason, self.failures, self.last_error = False, None, 0, None
        self.nvml, self.handle = None, None
        try:
            if nvml is None:
                import pynvml as nvml
            nvml.nvmlInit()
            self.nvml = nvml
            self.handle = nvml.nvmlDeviceGetHandleByIndex(index)
            nvml.nvmlDeviceGetTotalEnergyConsumption(self.handle)
            self.available = True
        except Exception as error:
            self.reason = f"NVML's total-energy counter is unavailable: {error!r}"

    def read(self):
        """The counter in millijoules, or None."""
        if not self.available:
            return None
        try:
            return int(self.nvml.nvmlDeviceGetTotalEnergyConsumption(self.handle))
        except Exception as error:
            self.failures += 1
            self.last_error = repr(error)
            return None

    def memory_used(self):
        """The card's memory in use, in bytes, from NVML, or None."""
        if self.handle is None:
            return None
        try:
            return int(self.nvml.nvmlDeviceGetMemoryInfo(self.handle).used)
        except Exception:
            return None

    def record(self):
        return {
            "available": self.available,
            "reason unavailable": self.reason,
            "failed reads": self.failures,
            "last error": self.last_error,
            "units": "millijoules since the driver loaded",
        }


def energy_mj(start, end):
    """Millijoules between two counter readings, or None if either is missing."""
    return None if start is None or end is None else end - start


# The power trace: one nvidia-smi reading a second, in a background thread (run_metrics.Sampler).
SMI_TRACE_QUERY = [
    "nvidia-smi",
    "--query-gpu=power.draw,memory.used,utilization.gpu,clocks.sm,temperature.gpu,power.limit",
    "--format=csv,noheader,nounits",
]
SMI_TRACE_FIELDS = (
    "card_watts", "card_memory_mib", "card_utilization_pct", "sm_clock_mhz", "card_temperature_c",
    "card_power_limit_watts",
)
TRACE_FIELDS = ("unix_time", "utc") + SMI_TRACE_FIELDS + ("system_memory_bytes", "card_energy_mj")


def parse_trace_line(text):
    """The six numbers of SMI_TRACE_QUERY's first line, by name; "[N/A]" gives None."""
    lines = [line for line in text.splitlines() if line.strip()]
    parts = lines[0].split(",") if lines else []
    if len(parts) != len(SMI_TRACE_FIELDS):
        return dict.fromkeys(SMI_TRACE_FIELDS)
    return {name: rm._number(part) for name, part in zip(SMI_TRACE_FIELDS, parts)}


def read_card_full(counter=None, run=subprocess.run):
    """One reading for the power trace: the six nvidia-smi numbers, system memory in use, and the
    energy counter if there is one. It carries run_metrics' keys, so its sums still work."""
    reading = dict.fromkeys(SMI_TRACE_FIELDS)
    try:
        smi = run(SMI_TRACE_QUERY, capture_output=True, text=True, timeout=10)
        reading.update(parse_trace_line(smi.stdout))
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        reading["system_memory_bytes"] = rm.parse_meminfo(Path("/proc/meminfo").read_text())
    except OSError:
        reading["system_memory_bytes"] = None
    reading["card_energy_mj"] = None if counter is None else counter.read()
    return reading


def write_trace(path, samples):
    """The power trace as a CSV file, one row per reading."""
    import datetime

    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(TRACE_FIELDS))
        writer.writeheader()
        for at, reading in list(samples):
            utc = datetime.datetime.fromtimestamp(at, datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")
            writer.writerow({"unix_time": f"{at:.3f}", "utc": utc, **{name: reading.get(name) for name in TRACE_FIELDS[2:]}})
    return len(samples)


def trace_watts(samples, start, end):
    """The power trace's mean watts between start and end, or None."""
    joules = rm.integrate_joules(samples, "card_watts", start, end)
    covered = rm.covered_seconds(samples, "card_watts", start, end)
    return None if joules is None or not covered else joules / covered


def idle_power(seconds, counter, sleep=time.sleep, clock=time.time):
    """Read the card at rest for `seconds`, with no model loaded. The trace's mean is added later."""
    energy_start, start = counter.read(), clock()
    sleep(seconds)
    end, energy_end = clock(), counter.read()
    used = energy_mj(energy_start, energy_end)
    return {
        "start": start,
        "end": end,
        "seconds": end - start,
        "card_energy_mj, counter": used,
        "card_watts, counter": None if used is None or end <= start else used / 1000 / (end - start),
    }


class Phases:
    """Each phase's start and end, the energy counter at both, and the card's memory peak.

    guard() runs before a phase starts, and may stop the run (the cost cap). reset_peak() runs as a
    phase starts; read_peak() as it ends, giving the peak bytes."""

    def __init__(self, counter, reset_peak=None, read_peak=None, clock=time.time, guard=None):
        self.counter, self.reset_peak, self.read_peak, self.clock = counter, reset_peak, read_peak, clock
        self.guard = guard
        self.records = {}

    @contextlib.contextmanager
    def phase(self, name):
        if name in self.records:
            raise ValueError(f"the phase {name!r} ran twice")
        if self.guard is not None:
            self.guard()
        if self.reset_peak is not None:
            self.reset_peak()
        record = {"start": self.clock(), "card_energy_mj_start": self.counter.read()}
        self.records[name] = record
        try:
            yield record
        finally:
            record["end"] = self.clock()
            record["card_energy_mj_end"] = self.counter.read()
            record["seconds"] = record["end"] - record["start"]
            record["card_energy_mj, counter"] = energy_mj(record["card_energy_mj_start"], record["card_energy_mj_end"])
            record["card_peak_allocated_bytes, torch"] = None if self.read_peak is None else self.read_peak()


# ---------------------------------------------------------------------------- reading the model (torch)


def text_config(config):
    """The language model's settings, for a config that may hold a vision part beside it."""
    getter = getattr(config, "get_text_config", None)
    if callable(getter):
        return getter()
    return getattr(config, "text_config", config)


def model_facts(model, spec):
    """The loaded model's size settings, checked against the plan's table. Stops on a difference:
    the eight layers to record depend on the layer count."""
    config = text_config(model.config)
    head, embed = model.get_output_embeddings(), model.get_input_embeddings()
    facts = {
        "hidden numbers per layer": getattr(config, "hidden_size", None),
        "layers": getattr(config, "num_hidden_layers", None),
        "tie_word_embeddings, config": getattr(model.config, "tie_word_embeddings", None),
        "tie_word_embeddings, language config": getattr(config, "tie_word_embeddings", None),
        "output layer is the input embedding": head.weight.data_ptr() == embed.weight.data_ptr(),
        "output layer kind": type(head).__name__,
        "output layer shape": list(head.weight.shape),
        "vocabulary": getattr(config, "vocab_size", None),
    }
    problems = []
    if facts["hidden numbers per layer"] != spec["hidden"]:
        problems.append(f"{facts['hidden numbers per layer']} hidden numbers per layer, the plan says {spec['hidden']}")
    if facts["layers"] != spec["layers"]:
        problems.append(f"{facts['layers']} layers, the plan says {spec['layers']}")
    if spec["ties_embeddings"] is not None and facts["output layer is the input embedding"] != spec["ties_embeddings"]:
        problems.append(
            f"the output layer {'is' if facts['output layer is the input embedding'] else 'is not'} the input "
            f"embedding; the plan says {'it is' if spec['ties_embeddings'] else 'it is not'}"
        )
    if facts["output layer kind"] == "Linear4bit":
        problems.append("the output layer loaded in 4-bit numbers; own_build keeps it in 16-bit")
    if problems:
        raise RuntimeError("The loaded model differs from the plan:\n" + "\n".join(problems))
    return facts


def read_layers(model, batch_ids, pad_id, letter_ids, layers):
    """One forward pass over a batch: each prompt's letter scores at its last word piece (plays x
    3, float32), the hidden numbers there at each layer asked for ({layer: plays x hidden, float32,
    on the processor}), and a check that the last layer equals the output layer's input.

    Run it under torch.no_grad() and own_build's bfloat16 autocast, as record_plays does."""
    import torch

    device = ob._device(model)
    input_ids, mask, last = ob._batch(batch_ids, pad_id, device)
    positions = torch.unique(last)  # sorted; the model computes scores only there
    keep, column = positions.to(device), torch.searchsorted(positions, last)
    captured = []
    handle = model.get_output_embeddings().register_forward_pre_hook(lambda module, args: captured.append(args[0]))
    try:
        out = model(
            input_ids=input_ids, attention_mask=mask, logits_to_keep=keep, use_cache=False, output_hidden_states=True
        )
    finally:
        handle.remove()
    hidden_states = out.hidden_states
    n_layers = len(hidden_states) - 1  # index 0 is the embeddings; LAYER_MEANING gives the rest
    wrong = [layer for layer in layers if not 1 <= layer <= n_layers]
    if wrong:
        raise RuntimeError(f"layers {wrong} are outside the model's {n_layers}")
    # The layers asked for end with the model's last (layers_to_record), and model_facts has checked
    # the layer count. A list of another length, such as one without the embeddings, would shift
    # every layer by one, so it stops the run here.
    if max(layers) != n_layers:
        raise RuntimeError(f"the model returned {len(hidden_states)} hidden-state lists for {max(layers)} layers")
    rows = torch.arange(len(batch_ids), device=device)
    column, last = column.to(device), last.to(device)
    scores = out.logits[rows, column][:, letter_ids].float().cpu()
    numbers = {layer: hidden_states[layer][rows, last].float().cpu() for layer in layers}
    head_input = captured[-1][rows, column].float()
    difference = float((hidden_states[n_layers][rows, last].float() - head_input).abs().max())
    if not difference <= HIDDEN_CHECK_TOLERANCE:
        raise RuntimeError(
            f"the last hidden numbers differ from the output layer's input by {difference}: the layer index is wrong"
        )
    return scores, numbers, {"layers in the output": n_layers, "last layer against the output layer's input": difference}


def check_letter_reading(model, batch_ids, pad_id, letter_ids, *, bfloat16=True, limits=None, label="reading check",
                         facts=None):
    """own_build.check_reading's two comparisons of the letter scores, each with its own limit in
    logits: the scores at the kept positions against the scores computed at every position, and
    each play read in the batch against the same play read alone. Both read through own_build's
    read_last and its right padding. bfloat16=False reads with no bfloat16 autocast, so a float32
    model computes in float32. Returns the record, with facts added. Stops the run (RuntimeError)
    when a difference passes its limit; the message then carries the whole record."""
    import torch

    limits = {KEPT: KEPT_AGAINST_EVERYWHERE_LIMIT, BATCH: BATCH_AGAINST_ALONE_LIMIT} if limits is None else limits
    precision = ob._bfloat16(ob._device(model)) if bfloat16 else contextlib.nullcontext()
    with torch.no_grad(), precision:
        kept, _ = ob.read_last(model, batch_ids, pad_id, letter_ids)
        everywhere, _ = ob.read_last(model, batch_ids, pad_id, letter_ids, every_position=True)
        alone = torch.cat([ob.read_last(model, [ids], pad_id, letter_ids)[0] for ids in batch_ids])
    differences = {KEPT: float((kept - everywhere).abs().max()), BATCH: float((kept - alone).abs().max())}
    record = {
        "plays": len(batch_ids),
        **differences,
        "limits, logits": dict(limits),
        "largest letter score, in the batch": float(kept.abs().max()),
        **(facts or {}),
    }
    failed = [
        f"{check} differ by {value} logits, above the limit of {limits[check]:g}"
        for check, value in differences.items() if not value <= limits[check]
    ]
    if failed:
        raise RuntimeError(f"{label} failed: {'; '.join(failed)}. The whole record: {json.dumps(record)}")
    return record


def linear_attention_kernels():
    """Whether transformers finds the fast kernels for Qwen3.5's linear-attention layers. Without
    them, as in batch 3's Colab runs, those layers run torch's own code, which strict_float32 keeps
    in float32; the fast kernels choose their own precision."""
    try:
        from transformers.utils import import_utils
    except ImportError as error:
        return {"error": repr(error)}
    found = {}
    for name in ("is_flash_linear_attention_available", "is_causal_conv1d_available"):
        check = getattr(import_utils, name, None)
        found[name] = None if check is None else bool(check())
    return found


@contextlib.contextmanager
def strict_float32():
    """torch's float32 matrix products and convolutions in full float32, not TF32, until the end."""
    import torch

    before = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = before


def proof_reading(model, batch_ids, pad_id, letter_ids, limit=PROOF_LIMIT):
    """The 32-bit proof reading on a model whose every weight is float32: check_letter_reading's
    two comparisons with no bfloat16 and no TF32, each held to limit. Stops the run when one passes
    it, or when a weight is not float32."""
    kinds = sorted({str(weight.dtype).replace("torch.", "") for weight in model.parameters()})
    if kinds != ["float32"]:
        raise RuntimeError(f"the 32-bit proof reading needs every weight in float32, not {kinds}")
    facts = {
        "weights": "float32",
        "bfloat16 autocast": "off",
        "TF32 in torch's matrix products and convolutions": "off",
        "linear-attention kernels": linear_attention_kernels(),
    }
    with strict_float32():
        return check_letter_reading(
            model, batch_ids, pad_id, letter_ids, bfloat16=False, limits={KEPT: limit, BATCH: limit},
            label="32-bit proof reading", facts=facts,
        )


def load_float32(model_dir):
    """The model with every weight in float32, no 4-bit numbers, in the class its config names, on
    the card, and its tokenizer: own_build.load_model without its 4-bit settings."""
    import torch
    import transformers

    config = transformers.AutoConfig.from_pretrained(model_dir)
    model = getattr(transformers, config.architectures[0]).from_pretrained(
        model_dir, dtype=torch.float32, device_map={"": 0}
    )
    model.config.use_cache = False
    return model, transformers.AutoTokenizer.from_pretrained(model_dir)


def proof_float32(model_dir, examples, limit=PROOF_LIMIT):
    """The trial's 32-bit proof reading: load the model in float32, read the examples' prompts in
    one batch and each alone (proof_reading), and let the model go; the caller then empties the
    card's cache. Returns the record, or stops the run when a difference passes limit."""
    model, tokenizer = load_float32(model_dir)
    try:
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        letters = {tuple(ob.letter_token_ids(tokenizer, example)) for example in examples}
        if len(letters) != 1:
            raise RuntimeError(f"the letters' word pieces differ between prompts: {sorted(letters)}")
        result = proof_reading(model, ob.encode(tokenizer, examples), pad_id, list(letters.pop()), limit)
    finally:
        del model
    return {"play_keys": [example["play_key"] for example in examples], **result}


def check_layers(model, batch_ids, pad_id, letter_ids, layers):
    """Before recording: each layer's numbers read in a batch against each play read alone, as the
    largest difference, and the last layer against the output layer's input. Only the second stops
    the run; the first is recorded, since bfloat16 sums in a different order differ a little."""
    import torch

    with torch.no_grad(), ob._bfloat16(ob._device(model)):
        _, batched, check = read_layers(model, batch_ids, pad_id, letter_ids, layers)
        alone = [read_layers(model, [ids], pad_id, letter_ids, layers)[1] for ids in batch_ids]
    return {
        "plays": len(batch_ids),
        "layers in the output": check["layers in the output"],
        "last layer against the output layer's input, largest difference": check["last layer against the output layer's input"],
        "in a batch against alone, largest difference by layer": {
            str(layer): float((batched[layer] - torch.cat([one[layer] for one in alone])).abs().max()) for layer in layers
        },
        "largest hidden number by layer": {str(layer): float(batched[layer].abs().max()) for layer in layers},
    }


def record_plays(model, ids, keys, pad_id, letter_ids, layers, *, batch_size, counter, phase, model_key,
                 condition, memory=None, guard=None):
    """Read every play in batches of batch_size, one forward pass per batch.

    Returns ({layer: plays x hidden float32 tensor}, plays x 3 letter scores, one record per call,
    and the largest difference between the last layer and the output layer's input in any call).
    A call's seconds run from the card's synchronization before the pass to the copy of its
    numbers to the processor; the energy counter is read just outside that window. guard() runs
    before every call, outside its timing, and may stop the run (the cost cap)."""
    import torch

    device = ob._device(model)
    model.eval()
    parts = {layer: [] for layer in layers}
    scores, calls, largest_difference = [], [], 0.0
    with torch.no_grad(), ob._bfloat16(device):
        for number, start in enumerate(range(0, len(ids), batch_size), start=1):
            batch = ids[start:start + batch_size]
            if guard is not None:
                guard()
            ob._sync(device)
            energy_start = counter.read()
            start_unix, began = time.time(), time.perf_counter()
            batch_scores, numbers, check = read_layers(model, batch, pad_id, letter_ids, layers)
            ob._sync(device)
            seconds = time.perf_counter() - began
            end_unix = time.time()
            energy_end = counter.read()
            largest_difference = max(largest_difference, check["last layer against the output layer's input"])
            for layer in layers:
                parts[layer].append(numbers[layer])
            scores.append(batch_scores)
            calls.append({
                "model": model_key,
                "condition": condition,
                "phase": phase,
                "call": number,
                "start_unix": start_unix,
                "end_unix": end_unix,
                "seconds": seconds,
                "play_keys": list(keys[start:start + batch_size]),
                "batch_size": len(batch),
                "word_pieces": [len(one) for one in batch],
                "word pieces, total": sum(len(one) for one in batch),
                "word pieces with padding, total": len(batch) * max(len(one) for one in batch),
                "card_energy_mj_start": energy_start,
                "card_energy_mj_end": energy_end,
                "card_energy_mj, counter": energy_mj(energy_start, energy_end),
                **({} if memory is None else memory()),
            })
    numbers = {layer: torch.cat(parts[layer]) for layer in layers}
    return numbers, torch.cat(scores), calls, largest_difference


def latency_timing(model, ids, keys, pad_id, letter_ids, layers, *, warmup, counter, model_key, condition, memory=None,
                   guard=None):
    """warmup calls on the first plays, then every play alone, as one decision is made. Returns the
    call records: phase "warm-up" for the first, "latency" for the timed plays."""
    count = min(warmup, len(ids))
    _, _, warm, _ = record_plays(
        model, ids[:count], keys[:count], pad_id, letter_ids, layers, batch_size=1, counter=counter,
        phase="warm-up", model_key=model_key, condition=condition, memory=memory, guard=guard,
    )
    _, _, timed, _ = record_plays(
        model, ids, keys, pad_id, letter_ids, layers, batch_size=1, counter=counter,
        phase="latency", model_key=model_key, condition=condition, memory=memory, guard=guard,
    )
    return warm + timed


def add_trace_energy(calls, samples):
    """Each call's card energy from the power trace too, in joules: the fallback when the counter
    is missing. Over a fraction of a second the once-a-second trace is a rough estimate."""
    for call in calls:
        call["card_energy_j, power trace"] = rm.integrate_joules(samples, "card_watts", call["start_unix"], call["end_unix"])
    return calls


def add_call_costs(calls, cu_per_hour, usd_per_cu):
    """Each call's cost and CO2: compute units and USD from its seconds at the rate typed, and grams
    of CO2-equivalent from its card energy (the counter's, or the power trace's when the counter is
    out). Run it after add_trace_energy."""
    for call in calls:
        counter_mj = call.get("card_energy_mj, counter")
        card_j = counter_mj / 1000 if counter_mj is not None else call.get("card_energy_j, power trace")
        call["compute_units"] = rm.compute_units(call["seconds"], cu_per_hour)
        call["usd"] = rm.cost_usd(call["seconds"], cu_per_hour, usd_per_cu)
        call["co2_g, card"] = None if card_j is None else rm.co2_grams(card_j / 3600)
        call["co2 from"] = None if card_j is None else ("the counter" if counter_mj is not None else "the power trace")
    return calls


# ---------------------------------------------------------------------------- saving


def save_numbers(folder, keys, splits, word_pieces, numbers, *, model_key, condition, rows_sha256):
    """Each layer's numbers as a float32 .npy file, with index.json: the play keys in order, their
    splits and word pieces, the layer numbers, and each file's shape and SHA-256."""
    import numpy as np

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    files = {}
    for layer, tensor in sorted(numbers.items()):
        array = np.ascontiguousarray(tensor.numpy(), dtype=np.float32)
        if array.shape[0] != len(keys):
            raise ValueError(f"layer {layer}: {array.shape[0]} rows for {len(keys)} plays")
        path = folder / f"layer{layer:02d}.npy"
        np.save(path, array, allow_pickle=False)
        files[str(layer)] = {
            "file": path.name, "shape": list(array.shape), "dtype": "float32",
            "bytes": path.stat().st_size, "sha256": rm.sha256_file(path),
        }
    index = {
        "model": model_key,
        "repo": MODELS[model_key]["repo"],
        "revision": MODELS[model_key]["revision"],
        "condition": condition,
        "rows_sha256": rows_sha256,
        "layers": sorted(numbers),
        "layer meaning": LAYER_MEANING,
        "plays": len(keys),
        "play_keys": list(keys),
        "splits": list(splits),
        "word_pieces": list(word_pieces),
        "files": files,
    }
    rm.write_json(folder / "index.json", index)
    return index


def letter_predictions(examples, scores, calls, word_pieces):
    """The untrained letter design's predictions, in the scorer's format, for every play read. A
    play's seconds are its batch's seconds shared equally among the batch's plays."""
    seconds = {}
    for call in calls:
        for key in call["play_keys"]:
            seconds[key] = call["seconds"] / call["batch_size"]
    return [
        ob.prediction(example, row[: len(example["names"])], seconds[example["play_key"]], pieces)
        for example, row, pieces in zip(examples, scores.tolist(), word_pieces)
    ]


# ---------------------------------------------------------------------------- metrics


def _mean(values):
    values = [v for v in values if v is not None]
    return statistics.fmean(values) if values else None


def _quantile(values, share):
    values = sorted(values)
    if not values:
        return None
    return values[min(len(values) - 1, max(0, math.ceil(share * len(values)) - 1))]


def calls_summary(calls):
    """Totals over some calls: plays, seconds, word pieces and card energy, with means per call and
    per play. Energy per play counts only the calls the counter measured."""
    if not calls:
        return {"calls": 0}
    seconds = [call["seconds"] for call in calls]
    plays = sum(call["batch_size"] for call in calls)
    measured = [call for call in calls if call.get("card_energy_mj, counter") is not None]
    traced = [call for call in calls if call.get("card_energy_j, power trace") is not None]
    counter_mj = sum(call["card_energy_mj, counter"] for call in measured)
    trace_j = sum(call["card_energy_j, power trace"] for call in traced)
    measured_plays = sum(call["batch_size"] for call in measured)
    traced_plays = sum(call["batch_size"] for call in traced)
    return {
        "calls": len(calls),
        "plays": plays,
        "seconds, total": sum(seconds),
        "seconds per call, mean": statistics.fmean(seconds),
        "seconds per call, median": statistics.median(seconds),
        "seconds per call, 90th percentile": _quantile(seconds, 0.9),
        "seconds per call, max": max(seconds),
        "seconds per play": sum(seconds) / plays,
        "word pieces, total": sum(call["word pieces, total"] for call in calls),
        "word pieces with padding, total": sum(call["word pieces with padding, total"] for call in calls),
        "calls the counter measured": len(measured),
        "card_j, counter, total": counter_mj / 1000 if measured else None,
        "card_j per play, counter": counter_mj / 1000 / measured_plays if measured_plays else None,
        "card_j, power trace, total": trace_j if traced else None,
        "card_j per play, power trace": trace_j / traced_plays if traced_plays else None,
    }


def usd_and_co2(seconds, card_j, plays, word_pieces, cu_per_hour, usd_per_cu):
    """Cost and CO2 for a span: compute units and USD from the time at the rate typed, per 1,000
    decisions and per million input tokens; grams of CO2-equivalent from the card's energy at the
    paper's factor, per decision and per 1,000 input tokens."""
    units = rm.compute_units(seconds, cu_per_hour)
    usd = rm.cost_usd(seconds, cu_per_hour, usd_per_cu)
    co2 = None if card_j is None else rm.co2_grams(card_j / 3600)
    return {
        "compute_units": units,
        "usd": usd,
        "usd per 1,000 decisions": rm.per_decision(usd * 1000, plays),
        "usd per million input tokens": rm.per_decision(usd * 1e6, word_pieces),
        "co2_g, card": co2,
        "co2_g per decision, card": rm.per_decision(co2, plays),
        "co2_g per 1,000 input tokens, card": rm.per_decision(None if co2 is None else co2 * 1000, word_pieces),
    }


def phase_report(phases, samples, codecarbon, cu_per_hour, usd_per_cu):
    """Each phase's seconds, card energy (counter and trace), memory peaks, CodeCarbon's figures,
    cost and CO2. The card's CO2 uses the counter's energy, or the trace's when the counter is out."""
    out = {}
    for name, record in phases.items():
        start, end = record["start"], record.get("end")
        trace_j = rm.integrate_joules(samples, "card_watts", start, end)
        counter_mj = record.get("card_energy_mj, counter")
        card_j = counter_mj / 1000 if counter_mj is not None else trace_j
        out[name] = {
            "start_unix": start,
            "end_unix": end,
            "seconds": record.get("seconds"),
            "card_wh, counter": None if counter_mj is None else counter_mj / 3.6e6,
            "card_wh, power trace": rm.watt_hours(trace_j),
            "card_watts, power trace mean": trace_watts(samples, start, end),
            "card_peak_allocated_bytes, torch": record.get("card_peak_allocated_bytes, torch"),
            "card_peak_used_mib, nvidia-smi": rm.peak(samples, "card_memory_mib", start, end),
            "system_peak_used_bytes, /proc/meminfo": rm.peak(samples, "system_memory_bytes", start, end),
            "codecarbon": rm.codecarbon_summary((codecarbon or {}).get(name)),
            **usd_and_co2(record.get("seconds") or 0.0, card_j, 0, 0, cu_per_hour, usd_per_cu),
        }
        for key in ("usd per 1,000 decisions", "usd per million input tokens", "co2_g per decision, card",
                    "co2_g per 1,000 input tokens, card"):
            out[name].pop(key)
    return out


# The per-decision figures the laptop's fitter sets beside each model's points given up.
PER_DECISION = "per decision"


def reading_label(calls):
    """How some calls read their plays: "one at a time" when every call read one play, else
    "batches of N" for the largest call. The trial's and the full run's recordings are "batches of
    8", although a last batch may be smaller."""
    largest = max(call["batch_size"] for call in calls)
    return ONE_AT_A_TIME if largest == 1 else f"batches of {largest}"


def per_decision_block(recording, latency, cu_per_hour, usd_per_cu, recording_label="batches of 8"):
    """For one model and condition: seconds, card energy and USD per decision, read as the recording
    read them (recording_label: "batches of 8" in the trial and the full run, "one at a time" in the
    held-out-alone run) and one at a time in the latency timing. If both read one at a time, the
    latency timing's figures go under "one at a time, latency timing"."""

    def card_j(summary):
        value = summary.get("card_j per play, counter")
        return value if value is not None else summary.get("card_j per play, power trace")

    latency_label = ONE_AT_A_TIME if recording_label != ONE_AT_A_TIME else f"{ONE_AT_A_TIME}, latency timing"
    block = {}
    for label, summary in ((recording_label, recording), (latency_label, latency)):
        if not summary.get("calls"):
            continue
        seconds = summary["seconds per play"]
        block[label] = {
            "seconds": seconds,
            "card_j": card_j(summary),
            "card_j, method": "NVML counter" if summary.get("card_j per play, counter") is not None else "power trace",
            "usd": rm.cost_usd(seconds, cu_per_hour, usd_per_cu),
            "input tokens": summary["word pieces, total"] / summary["plays"],
        }
    return block


def model_metrics(*, key, mode, phases, samples, calls, idle, download, facts, census, reading_check,
                  letter_ids, longest, cu_per_hour, usd_per_cu, codecarbon, not_recorded, setup, energy_counter):
    """One model's metrics.json: setup, download, idle power, phases, the recording and the latency
    timing by condition, cost and CO2, and what was not recorded."""
    spec = MODELS[key]
    missing = dict(not_recorded)
    if not energy_counter.get("available"):
        missing["card energy, NVML counter"] = energy_counter.get("reason unavailable") or "unavailable"
    missing.setdefault("output_tokens", OUTPUT_TOKENS)
    phase_out = phase_report(phases, samples, codecarbon, cu_per_hour, usd_per_cu)
    for name in phases:
        if not (codecarbon or {}).get(name):
            missing.setdefault(f"codecarbon, {name}", "CodeCarbon gave no figures")
    by_condition, recordings = {}, {}
    for condition in CONDITIONS:
        recorded = [c for c in calls if c["condition"] == condition and c["phase"] == "recording"]
        recording = calls_summary(recorded)
        warm = calls_summary([c for c in calls if c["condition"] == condition and c["phase"] == "warm-up"])
        latency = calls_summary([c for c in calls if c["condition"] == condition and c["phase"] == "latency"])
        if not recording.get("calls"):
            continue
        label = reading_label(recorded)  # "batches of 8", or "one at a time" in the held-out-alone run
        recordings[condition] = recording
        # The counter's total covers only the calls it measured, so it stands for every play only
        # when it measured every call; otherwise the power trace's total, which covers every call.
        card_j, energy_from = None, None
        if recording["calls the counter measured"] == recording["calls"]:
            card_j, energy_from = recording["card_j, counter, total"], "the counter"
        if card_j is None and recording["card_j, power trace, total"] is not None:
            card_j, energy_from = recording["card_j, power trace, total"], "the power trace"
        by_condition[condition] = {
            f"recording, {label}": recording,
            "recording, cost and co2": {
                "co2 from": energy_from,
                **usd_and_co2(
                    recording["seconds, total"], card_j, recording["plays"], recording["word pieces, total"],
                    cu_per_hour, usd_per_cu,
                ),
            },
            "latency timing, warm-up calls": warm,
            "latency timing, one play at a time": latency,
            PER_DECISION: per_decision_block(recording, latency, cu_per_hour, usd_per_cu, recording_label=label),
        }
    first_phase = min(phases.values(), key=lambda record: record["start"])
    last_phase = max(phases.values(), key=lambda record: record["end"])
    first, last = first_phase["start"], last_phase["end"]
    whole = last - first
    # One window for every whole-model figure: first phase's start to last phase's end. It holds
    # the work between phases too, such as encoding the prompts, which no phase covers.
    whole_counter_mj = energy_mj(first_phase.get("card_energy_mj_start"), last_phase.get("card_energy_mj_end"))
    whole_trace_j = rm.integrate_joules(samples, "card_watts", first, last)
    whole_card_j = whole_counter_mj / 1000 if whole_counter_mj is not None else whole_trace_j
    plays = sum(r["plays"] for r in recordings.values())  # decisions, both conditions
    words = sum(r["word pieces, total"] for r in recordings.values())
    return rm.json_safe({
        "mode": mode,
        "model": {"key": key, **spec, "layers recorded": list(layers_to_record(spec["layers"]))},
        "setup": setup,
        "loaded model": facts,
        "layers by kind": census,
        "letter word pieces": dict(zip(ob.LETTERS, letter_ids)),
        "prompt word pieces, longest": longest,
        "reading check": reading_check,
        "download": {k: v for k, v in download.items() if k != "files"},
        "idle power": idle,
        "energy counter": energy_counter,
        "phases": phase_out,
        "by condition": by_condition,
        "this model, all phases": {
            "seconds": whole,
            "card_wh, counter": None if whole_counter_mj is None else whole_counter_mj / 3.6e6,
            "card_wh, power trace": rm.watt_hours(whole_trace_j),
            "co2 from": "the counter" if whole_counter_mj is not None else "the power trace",
            **usd_and_co2(whole, whole_card_j, plays, words, cu_per_hour, usd_per_cu),
        },
        "output tokens": 0,
        "cost method": "hours x CU_PER_HOUR x USD_PER_CU",
        "co2 factor, g per kWh": rm.CO2_G_PER_KWH,
        "not_recorded": missing,
    })


def model_summary(key, metrics):
    """One line per model for the batch's metrics and the notebook's printout."""
    whole = metrics["this model, all phases"]
    out = {
        "model": key,
        "seconds": whole["seconds"],
        "compute_units": whole["compute_units"],
        "usd": whole["usd"],
        "card_wh, counter": whole["card_wh, counter"],
        "card_wh, power trace": whole["card_wh, power trace"],
        "download_seconds": metrics["phases"].get("download", {}).get("seconds"),
        # The 4-bit model's peak: the trial's float32 proof reading has its own line below.
        "card_peak_allocated_bytes": max(
            (p["card_peak_allocated_bytes, torch"] or 0 for name, p in metrics["phases"].items() if name != PROOF_PHASE),
            default=None,
        ),
    }
    proof = metrics.get("reading check", {}).get(PROOF_RECORD)
    if proof:
        for check in (KEPT, BATCH):
            out[f"32-bit proof reading, {check}"] = proof[check]
    phase = metrics["phases"].get(PROOF_PHASE)
    if phase:  # included in the model's totals above
        for name in ("seconds", "compute_units", "usd", "card_peak_allocated_bytes, torch"):
            out[f"32-bit proof reading, {name}"] = phase[name]
    for condition, block in metrics["by condition"].items():
        for label, figures in block[PER_DECISION].items():
            out[f"Condition {condition}, seconds per play, {label}"] = figures["seconds"]
            out[f"Condition {condition}, card_j per play, {label}"] = figures["card_j"]
    return out


def batch_metrics(*, mode, times, models, samples, cu_per_hour, usd_per_cu, compute_units_at_start, energy, not_recorded):
    """batch_metrics.json: the whole run's time, card energy and cost, and each model's line.
    times holds start (the settings cell), rows_end (the rows read) and end (the last model)."""
    wall = times["end"] - times["start"]
    missing = dict(not_recorded)
    if compute_units_at_start is None:
        missing["compute_units_at_start"] = "COMPUTE_UNITS_AT_START was left empty"
    used = energy_mj(energy.get("start"), energy.get("end"))
    return rm.json_safe({
        "mode": mode,
        "models": models,
        "seconds": {
            "wall, settings cell to the last model": wall,
            "setup: mount, install and the rows": times["rows_end"] - times["start"],
            "models": sum(model["seconds"] for model in models),
        },
        "card_energy": {
            "wh, counter, rows read to the end": None if used is None else used / 3.6e6,
            "wh, power trace, whole run": rm.watt_hours(rm.integrate_joules(samples, "card_watts", times["start"], times["end"])),
            "readings": len(samples),
        },
        "cost": {
            "method": "hours x CU_PER_HOUR x USD_PER_CU",
            "cu_per_hour": cu_per_hour,
            "usd_per_cu": usd_per_cu,
            "compute_units_at_start": compute_units_at_start,
            "compute_units_run": rm.compute_units(wall, cu_per_hour),
            "usd_run": rm.cost_usd(wall, cu_per_hour, usd_per_cu),
            "compute_units_setup": rm.compute_units(times["rows_end"] - times["start"], cu_per_hour),
        },
        "output tokens": 0,
        "not_recorded": missing,
    })


def write_calls(path, calls):
    """Every call's record, one JSON line each."""
    rm.write_jsonl(path, calls)
    return len(calls)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))
