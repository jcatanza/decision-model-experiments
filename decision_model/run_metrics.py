"""Metrics, file checks and the finished-marker file for the decision-model notebooks.

The notebooks gather the readings on Colab; the arithmetic lives here, so tests on the laptop can
check it with made-up numbers. This module imports only the standard library, so a notebook can
carry it word for word and import it before it installs anything.
"""

import contextlib
import csv
import datetime
import hashlib
import json
import math
import re
import statistics
import subprocess
import threading
import time
import traceback
from pathlib import Path

# ----------------------------------------------------------------------------- file fingerprints


def sha256_file(path, chunk=1 << 20):
    """The SHA-256 of a file, as lowercase hex."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def git_blob_sha1(path, chunk=1 << 20):
    """The git blob SHA-1 that Hugging Face lists for a file kept outside large-file storage."""
    digest = hashlib.sha1(f"blob {Path(path).stat().st_size}\0".encode())
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def check_listing(names, pinned):
    """Problems with a repository's file list: any Python file, and any name extra or missing."""
    names = set(names)
    problems = [f"refused: {name} is a Python file" for name in sorted(names) if name.endswith(".py")]
    problems += [f"not in the pinned list: {name}" for name in sorted(names - set(pinned))]
    problems += [f"missing from the repository: {name}" for name in sorted(set(pinned) - names)]
    return problems


def check_model_files(folder, pinned):
    """Problems with a downloaded model folder, checked against the pinned list.

    pinned maps each file name to {"size", "sha256"} for a large-file-storage file, or to
    {"size", "git_sha1"} for any other file. The downloader's own ".cache" folder is ignored."""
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
    for name, pin in sorted(pinned.items()):
        path = folder / name
        if not path.is_file():
            problems.append(f"missing: {name}")
            continue
        size = path.stat().st_size
        if size != pin["size"]:
            problems.append(f"{name}: {size} bytes, pinned {pin['size']}")
        elif "sha256" in pin:
            found = sha256_file(path)
            if found != pin["sha256"]:
                problems.append(f"{name}: SHA-256 {found}, pinned {pin['sha256']}")
        else:
            found = git_blob_sha1(path)
            if found != pin["git_sha1"]:
                problems.append(f"{name}: git blob SHA-1 {found}, pinned {pin['git_sha1']}")
    return problems


# ----------------------------------------------------------------------------- package versions


def normalized(name):
    """A package name in the form the Python package index compares: lowercase, runs of -_. as -."""
    return re.sub(r"[-_.]+", "-", name).lower()


def package_versions():
    """Every installed distribution's version, keyed by normalized name."""
    import importlib.metadata as metadata

    versions = {}
    for distribution in metadata.distributions():
        name = distribution.metadata["Name"]
        if name:
            versions[normalized(name)] = distribution.version
    return dict(sorted(versions.items()))


def check_versions(found, wanted):
    """Problems where an installed version differs from its pin. A local tag such as +cu128 is ignored."""
    problems = []
    for name, version in sorted(wanted.items()):
        have = found.get(normalized(name))
        if have is None:
            problems.append(f"{name} is not installed; pinned {version}")
        elif have.split("+")[0] != version:
            problems.append(f"{name} {have} is installed; pinned {version}")
    return problems


def vcs_commit(direct_url_text):
    """The commit a package was installed from, read from its direct_url.json, or None."""
    if not direct_url_text:
        return None
    try:
        data = json.loads(direct_url_text)
    except ValueError:
        return None
    return (data.get("vcs_info") or {}).get("commit_id")


# ----------------------------------------------------------------------------- readings


SMI_POWER_QUERY = ["nvidia-smi", "--query-gpu=power.draw,memory.used", "--format=csv,noheader,nounits"]


def _number(text):
    try:
        value = float(text.strip())
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def parse_power_memory(text):
    """(watts, MiB) from the first line of SMI_POWER_QUERY's output. "[N/A]" gives None."""
    lines = [line for line in text.splitlines() if line.strip()]
    parts = lines[0].split(",") if lines else []
    if len(parts) != 2:
        return None, None
    return _number(parts[0]), _number(parts[1])


def parse_meminfo(text):
    """Bytes of system memory in use, MemTotal minus MemAvailable, from /proc/meminfo's text."""
    values = {}
    for line in text.splitlines():
        name, _, rest = line.partition(":")
        fields = rest.split()
        if fields and fields[0].isdigit():
            values[name.strip()] = int(fields[0]) * 1024  # /proc/meminfo counts in kB
    if "MemTotal" in values and "MemAvailable" in values:
        return values["MemTotal"] - values["MemAvailable"]
    return None


def parse_cuda_version(text):
    """The CUDA version in nvidia-smi's header, such as "12.4", or None."""
    match = re.search(r"CUDA Version:\s*([0-9.]+)", text)
    return match.group(1) if match else None


def read_card_and_memory():
    """One reading: card power in watts, card memory in use in MiB, system memory in use in bytes."""
    reading = {"card_watts": None, "card_memory_mib": None, "system_memory_bytes": None}
    try:
        smi = subprocess.run(SMI_POWER_QUERY, capture_output=True, text=True, timeout=10)
        reading["card_watts"], reading["card_memory_mib"] = parse_power_memory(smi.stdout)
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        reading["system_memory_bytes"] = parse_meminfo(Path("/proc/meminfo").read_text())
    except OSError:
        pass
    return reading


class Sampler:
    """Takes a reading every `interval` seconds in a background thread.

    samples holds (time.time(), reading) pairs; errors holds the first 20 failed readings."""

    def __init__(self, read=read_card_and_memory, interval=1.0, clock=time.time):
        self.read, self.interval, self.clock = read, interval, clock
        self.samples, self.errors = [], []
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.is_set():
            began = time.monotonic()
            try:
                self.samples.append((self.clock(), self.read()))
            except Exception as error:  # one bad reading must not end the sampling
                if len(self.errors) < 20:
                    self.errors.append(repr(error))
            self._stop.wait(max(0.0, self.interval - (time.monotonic() - began)))

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=30)


def _series(samples, key):
    return sorted((t, reading[key]) for t, reading in samples if reading.get(key) is not None)


def _value_at(points, at):
    for (t0, v0), (t1, v1) in zip(points, points[1:]):
        if t0 <= at <= t1:
            return v0 if t1 == t0 else v0 + (v1 - v0) * (at - t0) / (t1 - t0)
    if points and points[0][0] == at:
        return points[0][1]
    return None


def window_points(samples, key, start=None, end=None):
    """The readings of `key` between start and end, with values interpolated at both edges.

    An edge outside the sampled span is left out, so the window shrinks to what was sampled."""
    points = _series(samples, key)
    if not points:
        return []
    start = points[0][0] if start is None else start
    end = points[-1][0] if end is None else end
    inside = [(t, v) for t, v in points if start < t < end]
    edges = [(at, _value_at(points, at)) for at in (start, end)]
    first = [edges[0]] if edges[0][1] is not None else []
    last = [edges[1]] if edges[1][1] is not None and end > start else []
    return first + inside + last


def integrate_joules(samples, key="card_watts", start=None, end=None):
    """Energy in joules: the trapezoid rule over readings in watts. None with under two readings."""
    points = window_points(samples, key, start, end)
    if len(points) < 2:
        return None
    return sum((t1 - t0) * (v0 + v1) / 2 for (t0, v0), (t1, v1) in zip(points, points[1:]))


def covered_seconds(samples, key="card_watts", start=None, end=None):
    """How many seconds of the window the readings cover."""
    points = window_points(samples, key, start, end)
    return points[-1][0] - points[0][0] if len(points) >= 2 else 0.0


def peak(samples, key, start=None, end=None):
    """The largest reading of `key` between start and end, or None."""
    values = [
        v
        for t, v in _series(samples, key)
        if (start is None or t >= start) and (end is None or t <= end)
    ]
    return max(values) if values else None


def watt_hours(joules):
    return None if joules is None else joules / 3600


# ----------------------------------------------------------------------------- probabilities


def softmax_named(names, logits, scale=1.0):
    """{name: probability}: softmax of logits / scale. scale is a calibration temperature."""
    if len(names) != len(logits):
        raise ValueError(f"{len(names)} names but {len(logits)} scores")
    if not scale > 0:
        raise ValueError(f"the temperature must be positive, not {scale}")
    scaled = [z / scale for z in logits]
    top = max(scaled)
    weights = [math.exp(z - top) for z in scaled]
    total = sum(weights)
    return {name: weight / total for name, weight in zip(names, weights)}


def prediction_record(play_key, order, order_seen, probs, probs_calibrated, seconds, prompt_tokens):
    """One line of predictions.jsonl.

    order is the option order the row asked for; order_seen is the order in the prompt the model read."""
    return {
        "play_key": play_key,
        "order": list(order),
        "order_seen": list(order_seen),
        "probs": dict(probs),
        "probs_calibrated": None if probs_calibrated is None else dict(probs_calibrated),
        "seconds": float(seconds),
        "prompt_tokens": int(prompt_tokens),
    }


def prompt_variety(pairs):
    """From (play_key, prompt token ids) pairs: how many distinct prompts each play's orders made."""
    prompts = {}
    for key, ids in pairs:
        prompts.setdefault(key, set()).add(tuple(ids))
    distinct = [len(seen) for seen in prompts.values()]
    return {
        "plays": len(prompts),
        "plays_with_one_prompt": sum(n == 1 for n in distinct),
        "plays_with_several_prompts": sum(n > 1 for n in distinct),
        "most_prompts_for_one_play": max(distinct, default=0),
    }


def decision_summary(predictions):
    """Counts, seconds and prompt tokens over the scored decisions."""
    seconds = [p["seconds"] for p in predictions]
    tokens = [p["prompt_tokens"] for p in predictions]
    if not predictions:
        return {"decisions": 0, "plays": 0}
    return {
        "decisions": len(predictions),
        "plays": len({p["play_key"] for p in predictions}),
        "seconds_mean": statistics.fmean(seconds),
        "seconds_median": statistics.median(seconds),
        "seconds_max": max(seconds),
        "prompt_tokens_mean": statistics.fmean(tokens),
        "prompt_tokens_max": max(tokens),
        "prompt_tokens_total": sum(tokens),
    }


# ----------------------------------------------------------------------------- training log

TRAIN_LOG_FIELDS = ("step", "epoch", "loss", "learning_rate", "grad_norm", "seconds")


def train_log_rows(log_history, step_seconds=None):
    """One row per logged training step, from the trainer's log_history, with the step's seconds."""
    step_seconds = step_seconds or {}
    rows = []
    for entry in log_history:
        if "loss" in entry and "step" in entry:
            step = int(entry["step"])
            rows.append(
                {
                    "step": step,
                    "epoch": entry.get("epoch"),
                    "loss": entry["loss"],
                    "learning_rate": entry.get("learning_rate"),
                    "grad_norm": entry.get("grad_norm"),
                    "seconds": step_seconds.get(step),
                }
            )
    return rows


def eval_log_rows(log_history):
    """The held-out evaluations the trainer logged, one per epoch."""
    return [
        {key: value for key, value in entry.items() if key in ("step", "epoch") or key.startswith("eval_")}
        for entry in log_history
        if "eval_loss" in entry
    ]


def step_seconds_summary(step_seconds):
    """Mean and median seconds per training step. The first step also warms up, so it stands apart."""
    values = [seconds for _, seconds in sorted(step_seconds.items())]
    if not values:
        return {"steps_timed": 0}
    return {
        "steps_timed": len(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "first": values[0],
        "mean_after_first": statistics.fmean(values[1:]) if len(values) > 1 else None,
    }


# ----------------------------------------------------------------------------- cost


def compute_units(seconds, cu_per_hour):
    """Compute units for a span of time: hours x rate."""
    return seconds / 3600 * cu_per_hour


def cost_usd(seconds, cu_per_hour, usd_per_cu):
    """Cost in US dollars: hours x CU_PER_HOUR x USD_PER_CU."""
    return compute_units(seconds, cu_per_hour) * usd_per_cu


def per_decision(total, decisions):
    return None if total is None or not decisions else total / decisions


# ----------------------------------------------------------------------------- CodeCarbon

CODECARBON_FIELDS = (
    "duration",
    "energy_consumed",
    "gpu_energy",
    "cpu_energy",
    "ram_energy",
    "gpu_power",
    "cpu_power",
    "ram_power",
    "emissions",
    "cpu_model",
    "gpu_model",
    "country_name",
    "region",
    "pue",
    "tracking_mode",
    "codecarbon_version",
)


def codecarbon_summary(data):
    """CodeCarbon's figures, labelled with their units, the processor and memory marked as estimates."""
    if not data:
        return None
    summary = {field: data[field] for field in CODECARBON_FIELDS if field in data}
    summary["units"] = "energy in kWh, power in W, emissions in kg CO2-equivalent, duration in seconds"
    summary["estimates"] = (
        "cpu_energy, cpu_power, ram_energy and ram_power are CodeCarbon's estimates for the processor "
        "and memory, not meter readings"
    )
    return summary


# The paper's carbon factor: the United States average in EcoLogits, 384 g of CO2-equivalent per kWh.
CO2_G_PER_KWH = 384.0
# The two parts of a run that CodeCarbon tracks, each with its own tracker.
CODECARBON_PHASES = ("training", "scoring")


def co2_grams(wh):
    """Grams of CO2-equivalent for an energy in Wh, at the paper's factor."""
    return None if wh is None else wh / 1000 * CO2_G_PER_KWH


def _kwh_to_wh(value):
    return float(value) * 1000 if isinstance(value, (int, float)) and math.isfinite(value) else None


def _ratio(top, bottom):
    return None if top is None or not bottom else top / bottom


def energy_comparison(card_joules, codecarbon, decisions):
    """For training and scoring: the card's energy from the once-a-second nvidia-smi readings beside
    CodeCarbon's figures for the card and for the whole machine, in Wh, with CO2 at the paper's
    factor. card_joules maps each phase to joules or None; codecarbon maps each phase to
    CodeCarbon's final figures (kWh) or None. Scoring also gives each value per decision."""
    out = {
        "units": f"Wh; grams of CO2-equivalent at {CO2_G_PER_KWH:g} g per kWh",
        "machine": "CodeCarbon's card, processor and memory; the processor and memory are its estimates",
    }
    for phase in CODECARBON_PHASES:
        data = (codecarbon or {}).get(phase) or {}
        readings_wh = watt_hours(card_joules.get(phase))
        card_wh = _kwh_to_wh(data.get("gpu_energy"))
        machine_wh = _kwh_to_wh(data.get("energy_consumed"))
        row = {
            "card_wh, nvidia-smi readings": readings_wh,
            "card_wh, codecarbon": card_wh,
            "card, codecarbon / readings": _ratio(card_wh, readings_wh),
            "machine_wh, codecarbon": machine_wh,
            "co2_g, card readings": co2_grams(readings_wh),
            "co2_g, codecarbon machine": co2_grams(machine_wh),
            "seconds, codecarbon": data.get("duration"),
        }
        if phase == "scoring":
            for key in list(row):
                if key.startswith(("card_wh", "machine_wh", "co2_g")):
                    row[f"{key}, per decision"] = per_decision(row[key], decisions)
        out[phase] = row
    return out


def json_safe(data):
    """A copy whose values JSON can write: other types become their text."""
    if isinstance(data, dict):
        return {str(key): json_safe(value) for key, value in data.items()}
    if isinstance(data, (list, tuple)):
        return [json_safe(value) for value in data]
    if data is None or isinstance(data, (str, bool, int)):
        return data
    if isinstance(data, float):
        return data if math.isfinite(data) else None
    return str(data)


# ----------------------------------------------------------------------------- metrics

NOT_APPLICABLE = {
    "time_to_first_token": "does not apply: the decision model scores the options in one forward pass and writes no text",
    "reasoning_tokens": "does not apply: the decision model writes no text",
    "output_tokens": "does not apply: the decision model writes no text",
}


def _span(times, name):
    start, end = times.get(f"{name}_start"), times.get(f"{name}_end")
    return None if start is None or end is None else end - start


def build_metrics(
    *,
    mode,
    times,
    samples,
    train_steps,
    step_seconds,
    predictions,
    cu_per_hour,
    usd_per_cu,
    compute_units_at_start,
    setup,
    data,
    torch_peaks,
    process_peak_rss_bytes,
    codecarbon,
    not_recorded,
):
    """metrics.json's content.

    times holds run_start and run_end (the settings cell and the metrics cell), and the starts and
    ends of training and prediction, as time.time() values; calibrate_start and calibrate_end may be
    None. samples are Sampler readings. codecarbon maps "training" and
    "scoring" to CodeCarbon's final figures, or is None."""
    wall = times["run_end"] - times["run_start"]
    training, prediction = _span(times, "train"), _span(times, "predict")
    decisions = len(predictions)
    energy = {
        name: integrate_joules(samples, "card_watts", times.get(f"{span}_start"), times.get(f"{span}_end"))
        for name, span in (("run", "run"), ("training", "train"), ("prediction", "predict"))
    }
    missing = dict(not_recorded)
    if energy["run"] is None:
        missing["card_energy"] = "fewer than two power readings from nvidia-smi"
    for phase in CODECARBON_PHASES:
        if not (codecarbon or {}).get(phase):
            missing.setdefault(f"codecarbon, {phase}", "CodeCarbon gave no figures")
    if compute_units_at_start is None:
        missing["compute_units_at_start"] = "COMPUTE_UNITS_AT_START was left empty"
    for key, reason in NOT_APPLICABLE.items():
        missing.setdefault(key, reason)

    def usd(seconds):
        return None if seconds is None else cost_usd(seconds, cu_per_hour, usd_per_cu)

    return json_safe(
        {
            "mode": mode,
            "setup": setup,
            "data": data,
            "seconds": {
                "wall, settings cell to metrics cell": wall,
                "training": training,
                "calibration": _span(times, "calibrate"),
                "prediction": prediction,
            },
            "training": {
                "steps": train_steps,
                "seconds_per_step, training time / steps": per_decision(training, train_steps),
                "step_seconds, timed by a callback": step_seconds_summary(step_seconds),
            },
            "decisions": decision_summary(predictions),
            "memory": {
                "card_peak_allocated_bytes, torch": torch_peaks.get("allocated"),
                "card_peak_reserved_bytes, torch": torch_peaks.get("reserved"),
                "card_peak_used_mib, nvidia-smi": peak(samples, "card_memory_mib"),
                "system_peak_used_bytes, /proc/meminfo": peak(samples, "system_memory_bytes"),
                "process_peak_resident_bytes": process_peak_rss_bytes,
            },
            "card_energy": {
                "method": "nvidia-smi power.draw read every second in a background thread, trapezoid rule",
                "wh_run": watt_hours(energy["run"]),
                "wh_training": watt_hours(energy["training"]),
                "wh_prediction": watt_hours(energy["prediction"]),
                "wh_per_decision, prediction": watt_hours(per_decision(energy["prediction"], decisions)),
                "seconds_covered_run": covered_seconds(samples, "card_watts", times["run_start"], times["run_end"]),
                "readings": len(samples),
            },
            "codecarbon": {phase: codecarbon_summary((codecarbon or {}).get(phase)) for phase in CODECARBON_PHASES},
            "energy_comparison": energy_comparison(
                {"training": energy["training"], "scoring": energy["prediction"]}, codecarbon, decisions
            ),
            "cost": {
                "method": "hours x CU_PER_HOUR x USD_PER_CU",
                "cu_per_hour": cu_per_hour,
                "usd_per_cu": usd_per_cu,
                "compute_units_at_start": compute_units_at_start,
                "compute_units_run": compute_units(wall, cu_per_hour),
                "usd_run": usd(wall),
                "usd_training": usd(training),
                "usd_prediction": usd(prediction),
                "usd_per_decision, prediction": per_decision(usd(prediction), decisions),
                "usd_per_decision, whole run": per_decision(usd(wall), decisions),
            },
            "not_recorded": missing,
        }
    )


# ----------------------------------------------------------------------------- writing


def write_json(path, data):
    Path(path).write_text(json.dumps(json_safe(data), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(json_safe(record), ensure_ascii=False) + "\n")


def write_csv(path, rows, fields):
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


# ----------------------------------------------------------------------------- the finished marker


def finished_record(status, step=None, error=None, now=None):
    """finished.json's content: status "ok" or "failed", the failed step and the error text."""
    now = now or datetime.datetime.now(datetime.timezone.utc)
    return {
        "status": status,
        "step": step,
        "error": error,
        "finished_utc": now.strftime("%Y-%m-%d %H:%M:%S"),
    }


class RunGuard:
    """Writes finished.json once: "ok" from finish_ok(), or "failed" when a guarded step raises.

    A failed step still raises, so Run all stops there. Without a mounted Drive, finished.json goes
    to fallback_dir. After a failure, flush() runs; release() runs too, but only when finished.json
    reached Drive and the failure was an error rather than a stop typed by the user."""

    def __init__(self, out_dir, is_mounted=lambda: True, fallback_dir=None, flush=None, release=None):
        self.out_dir = Path(out_dir)
        self.is_mounted = is_mounted
        self.fallback_dir = None if fallback_dir is None else Path(fallback_dir)
        self.flush, self.release = flush, release
        self.path, self.on_drive = None, False

    @contextlib.contextmanager
    def step(self, name):
        try:
            yield
        except BaseException as error:
            try:
                self.fail(name, error)
            except Exception as guard_error:  # never hide the step's own error
                print(f"Could not record the failure: {guard_error!r}")
            raise

    def fail(self, step, error):
        if self.path is not None:
            return self.path
        text = "".join(traceback.format_exception(type(error), error, error.__traceback__))
        path = self._write(finished_record("failed", step, text))
        print(text)
        print(f"Step {step!r} failed. finished.json is at {path}")
        if self.flush is not None:
            try:
                self.flush()
            except Exception as flush_error:
                print(f"Could not flush Drive: {flush_error!r}")
        if self.release is not None and self.on_drive and isinstance(error, Exception):
            print("Releasing the runtime, so it stops costing compute units.")
            self.release()
        return path

    def finish_ok(self):
        return self._write(finished_record("ok"))

    def _write(self, record):
        mounted = bool(self.is_mounted())
        folder = self.out_dir if mounted or self.fallback_dir is None else self.fallback_dir
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "finished.json"
        path.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        self.path, self.on_drive = path, mounted
        return path
