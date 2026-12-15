"""Check batch 4's trial from its saved records, and predict the full run's time and compute units.

From the repository root, with the trial's folder copied from Google Drive:

    python3 -I decision_model/batch4_trial_check.py \\
        --run <the trial's folder> --rows-a runs/batch2/rows_2025_condA.jsonl \\
        --rows-b runs/batch2/rows_2025_condB.jsonl --billed-units 0.50 --spent-before 4.20 \\
        --out <folder>

It reads only the trial's saved files and runs no model. It writes trial_check.json and prints a
summary. The checks:

1. The 32-bit proof reading's two gaps against their limit, and the reading check's two gaps for
   each model against theirs (1.0 logits for a play read in a batch against alone, 0.5 for the
   kept positions against every position), with each gap's share of its limit.
2. Each model's largest letter score and the bfloat16 step at that size. Only the reading
   check's 8 plays record letter scores in logits, and the full run's reading check reads the
   same 8 plays. predictions_untrained.jsonl keeps probabilities, which fix the gaps between a
   play's letter scores but not their size, so no other play's size can be checked.
3. The records: the energy counter, the power trace, every call's counter reading, every play's
   probabilities (the model writes no text, so no reply can be invalid; a missing or broken
   probability is the nearest fault), and each model's finished.json.

The prediction scales each phase of each model by the full run's count of what drives it: forward
passes of 8 plays for the recording, plays for the saving, timed plays for the latency timing. The
download, idle, load and reading-check phases, and the setup, keep the trial's times. The 32-bit
proof reading runs in the trial only. The billed time the notebook's clock does not see (the
runtime's start, the typed inputs, the Drive flush and the release) comes from the balance:
--billed-units minus the trial's clocked units. Low, central and high predictions differ only in
the assumptions listed in ASSUMPTIONS.
"""

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if __package__ in (None, ""):  # run as a script: python -I puts no folder of ours on the path
    sys.path.insert(0, str(ROOT))

from decision_model import layer_record as lr  # noqa: E402
from decision_model import rows as dr  # noqa: E402

CU_PER_HOUR = 2.73  # the L4's rate in compute units an hour, as the trial's settings cell had it
BALANCE_STEP = 0.01  # Colab shows the balance to 0.01 units, so each reading may be off by 0.005
# What the three predictions assume. Only the central one uses the trial's measured means alone.
ASSUMPTIONS = {
    "low": {
        "recording and latency calls": "the fastest full call of each model and condition in the trial",
        "downloads": 1.0, "saving to Drive": 1.0, "setup": 1.0,
        "billed time outside the notebook's clock": "the trial's, less the balance's rounding (0.01 units)",
    },
    "central": {
        "recording and latency calls": "the mean full call of each model and condition in the trial",
        "downloads": 1.0, "saving to Drive": 1.0, "setup": 1.0,
        "billed time outside the notebook's clock": "the trial's",
    },
    "high": {
        "recording and latency calls": (
            "the slowest call of each model and condition in the trial, plus 10% for a card that "
            "runs hotter for longer (the 4B and 9B recordings already ran at the L4's 72-watt limit)"
        ),
        "downloads": 2.0, "saving to Drive": 3.0, "setup": 1.5,
        "billed time outside the notebook's clock": (
            "the trial's, plus the balance's rounding (0.01 units), plus the full run's numbers "
            "flushed to Drive at 20 megabytes a second"
        ),
    },
}
HEAT_ALLOWANCE = 0.10
FLUSH_MB_PER_SECOND = 20.0


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


# ---------------------------------------------------------------------------- the checks


def reading_checks(metrics):
    """The reading check's gaps for one model, and the 32-bit proof reading's if it ran."""
    reading = metrics["reading check"]
    out = {}
    for name in ("letter scores", lr.PROOF_RECORD):
        record = reading.get(name)
        if record is None:
            continue
        gaps = {}
        for check in (lr.KEPT, lr.BATCH):
            value, limit = record[check], record["limits, logits"][check]
            gaps[check] = {"logits": value, "limit": limit, "share of the limit": value / limit}
        out[name] = {"gaps": gaps, "largest letter score": record["largest letter score, in the batch"]}
    hidden = reading["hidden numbers"]
    out["hidden numbers, in a batch against alone"] = hidden["in a batch against alone, largest difference by layer"]
    out["hidden numbers, largest by layer"] = hidden["largest hidden number by layer"]
    out["last layer against the output layer's input"] = {
        "reading check": hidden["last layer against the output layer's input, largest difference"],
        **{f"Condition {c}, every batch": reading[f"Condition {c}, every batch: last layer against the output layer's input"] for c in lr.CONDITIONS},
    }
    return out


def bfloat16_step(score):
    """The gap between neighbouring bfloat16 numbers at this size: 8 significant bits."""
    return 2.0 ** (math.floor(math.log2(abs(score))) - 7) if score else 0.0


def passes_64(score):
    """True from 64 up, in size: there bfloat16's step doubles from 0.25 to 0.5, so 64 itself counts."""
    return abs(score) >= 64


def letter_score_gaps(predictions):
    """The largest gap between two letter scores of one play, in logits, from its probabilities:
    log(p_i / p_j) is score_i minus score_j. Returns the gap and the count of broken plays."""
    largest, broken = 0.0, []
    for record in predictions:
        probs = list((record.get("probs") or {}).values())
        if not probs or any(p is None or not math.isfinite(p) or p <= 0 for p in probs) or abs(sum(probs) - 1) > 1e-6:
            broken.append(record.get("play_key"))
            continue
        largest = max(largest, math.log(max(probs) / min(probs)))
    return largest, broken


def records_check(run_dir, metrics_by_model, batch):
    """What the records hold and anything missing or odd."""
    run_dir = Path(run_dir)
    out = {"finished.json": read_json(run_dir / "finished.json")["status"], "models": {}}
    for key, metrics in metrics_by_model.items():
        folder = run_dir / lr.model_folder(key)
        calls = read_jsonl(folder / "calls.jsonl")
        unmeasured = [c["call"] for c in calls if c.get("card_energy_mj, counter") is None]
        conditions = {}
        for condition in lr.CONDITIONS:
            index = read_json(folder / f"cond{condition}" / "index.json")
            predictions = read_jsonl(folder / f"cond{condition}" / "predictions_untrained.jsonl")
            gap, broken = letter_score_gaps(predictions)
            conditions[condition] = {
                "plays recorded": index["plays"],
                "plays with probabilities": len(predictions),
                "plays missing": sorted(set(index["play_keys"]) - {p["play_key"] for p in predictions}),
                "plays with broken probabilities": broken,
                "largest gap between two letter scores of one play, logits": gap,
            }
        whole = metrics["this model, all phases"]
        out["models"][key] = {
            "finished.json": read_json(folder / "finished.json")["status"],
            "energy counter": metrics["energy counter"],
            "calls": len(calls),
            "calls without a counter reading": unmeasured,
            "card Wh, counter": whole["card_wh, counter"],
            "card Wh, power trace": whole["card_wh, power trace"],
            "counter over trace": _ratio(whole["card_wh, counter"], whole["card_wh, power trace"]),
            "conditions": conditions,
            "card peak allocated GB, torch": max(
                (p["card_peak_allocated_bytes, torch"] or 0) for name, p in metrics["phases"].items() if name != lr.PROOF_PHASE
            ) / 1e9,
            "card peak used MiB, nvidia-smi": max(
                (p["card_peak_used_mib, nvidia-smi"] or 0) for p in metrics["phases"].values()
            ),
            "card memory MiB": metrics["setup"]["card_memory"],
            "not recorded": metrics.get("not_recorded"),
        }
    out["batch not recorded"] = batch.get("not_recorded")
    out["power trace"] = power_trace_check(run_dir / "power_trace.csv", batch)
    return out


def _ratio(top, bottom):
    return top / bottom if top is not None and bottom else None


def _numbers(rows, key, keep=lambda row: True):
    """A trace column's readings as floats, skipping the blank cells a failed reading leaves."""
    return [float(row[key]) for row in rows if row.get(key) not in (None, "") and keep(row)]


def power_trace_check(path, batch):
    import csv

    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    times = _numbers(rows, "unix_time")
    gaps = [b - a for a, b in zip(times, times[1:])]
    with_counter = [r for r in rows if r.get("card_energy_mj") not in (None, "")]
    busy = _numbers(rows, "sm_clock_mhz", lambda r: r.get("card_utilization_pct") not in (None, "") and float(r["card_utilization_pct"]) > 90)
    return {
        "readings": len(rows),
        "readings, batch_metrics.json": batch["card_energy"]["readings"],
        "first reading, UTC": rows[0]["utc"],
        "last reading, UTC": rows[-1]["utc"],
        "longest gap, seconds": max(gaps, default=None),
        "gaps over 1.5 seconds": sum(g > 1.5 for g in gaps),
        "readings without the counter": len(rows) - len(with_counter),
        "first reading with the counter, UTC": with_counter[0]["utc"] if with_counter else None,
        "readings with a blank cell": sum(any(v in (None, "") for k, v in r.items() if k != "card_energy_mj") for r in rows),
        "card watts, largest": max(_numbers(rows, "card_watts"), default=None),
        "card power limit, watts": max(_numbers(rows, "card_power_limit_watts"), default=None),
        "card temperature C, largest": max(_numbers(rows, "card_temperature_c"), default=None),
        "card clock MHz while busy (over 90% use), lowest": min(busy, default=None),
        "card clock MHz, highest": max(_numbers(rows, "sm_clock_mhz"), default=None),
    }


# ---------------------------------------------------------------------------- the times


def phase_table(metrics_by_model, batch):
    """Seconds per model and phase, as the trial measured them."""
    table = {key: {name: p["seconds"] for name, p in m["phases"].items()} for key, m in metrics_by_model.items()}
    for key, m in metrics_by_model.items():
        table[key]["between phases"] = m["this model, all phases"]["seconds"] - sum(table[key].values())
        table[key]["all"] = m["this model, all phases"]["seconds"]
    seconds = batch["seconds"]
    table["run"] = {
        "setup: mount, install and the rows": seconds["setup: mount, install and the rows"],
        "models": seconds["models"],
        "after the last model": seconds["wall, settings cell to the last model"] - seconds["setup: mount, install and the rows"] - seconds["models"],
        "all, settings cell to the last model": seconds["wall, settings cell to the last model"],
    }
    return table


def full_run_counts(rows_by_condition):
    """Plays, forward passes and timed plays per model and condition in the full run."""
    out = {}
    for condition, rows in rows_by_condition.items():
        chosen = lr.chosen_rows(rows, "full")
        held = sum(row["split"] == "heldout" for row in chosen)
        out[condition] = {
            "plays": len(chosen),
            "full calls": len(chosen) // lr.BATCH_SIZE,
            "plays in the last, part-filled call": len(chosen) % lr.BATCH_SIZE,
            "timed plays, one at a time": min(lr.LATENCY_PLAYS, held),
            "warm-up calls": lr.WARMUP_CALLS,
        }
    return out


def _call_seconds(calls, model, condition, phase):
    return [c["seconds"] for c in calls if (c["model"], c["condition"], c["phase"]) == (model, condition, phase)]


def predict_model(metrics, calls, counts, case):
    """One model's predicted seconds per phase in the full run, for one case (low, central, high)."""
    phases = metrics["phases"]
    key = metrics["model"]["key"]
    pick = {"low": min, "central": statistics.fmean, "high": lambda xs: max(xs) * (1 + HEAT_ALLOWANCE)}[case]
    heat = 1 + HEAT_ALLOWANCE if case == "high" else 1.0  # the high case slows every call
    factor = ASSUMPTIONS[case]
    out = {
        "download": phases["download"]["seconds"] * factor["downloads"],
        "idle": phases["idle"]["seconds"],
        "load": phases["load"]["seconds"],
        "reading_check": phases["reading_check"]["seconds"],
    }
    for condition in lr.CONDITIONS:
        n = counts[condition]
        record = [c for c in calls if (c["model"], c["condition"], c["phase"]) == (key, condition, "recording")]
        full = [c["seconds"] for c in record if c["batch_size"] == lr.BATCH_SIZE]
        part = [c for c in record if c["batch_size"] < lr.BATCH_SIZE]
        if not full:
            raise ValueError(f"{key}, Condition {condition}: the trial made no full call of {lr.BATCH_SIZE} plays to scale from")
        name = f"record_cond{condition}"
        # The phase's own time outside its calls (tokenizing, moving numbers to the processor).
        # It keeps the trial's figure and is not scaled to the full run's calls, so every case
        # predicts it too low. The trial's recorded prediction came from this rule, so it stays.
        outside = phases[name]["seconds"] - sum(c["seconds"] for c in record)
        # The trial's part-filled call bounds the full run's from above when it held at least as
        # many plays; otherwise a full call does. The low case uses that upper bound too, as the
        # trial's recorded prediction did.
        leftover = n["plays in the last, part-filled call"]
        if not leftover:
            last = 0.0
        elif part and part[0]["batch_size"] >= leftover:
            last = part[0]["seconds"] * heat
        else:
            last = pick(full)
        out[name] = n["full calls"] * pick(full) + last + outside
        trial_plays = sum(c["batch_size"] for c in record)
        out[f"save_cond{condition}"] = phases[f"save_cond{condition}"]["seconds"] * n["plays"] / trial_plays * factor["saving to Drive"]
        timed = _call_seconds(calls, key, condition, "latency")
        warm = _call_seconds(calls, key, condition, "warm-up")
        name = f"latency_cond{condition}"
        outside = phases[name]["seconds"] - sum(timed) - sum(warm)
        out[name] = sum(warm) * heat + n["timed plays, one at a time"] * pick(timed) + outside
    out["between phases"] = metrics["this model, all phases"]["seconds"] - sum(p["seconds"] for p in phases.values())
    return out


def full_run_bytes(metrics_by_model, counts):
    """Bytes of numbers the full run writes to Drive: plays x hidden numbers x 4 bytes x 8 layers."""
    return sum(
        counts[c]["plays"] * m["model"]["hidden"] * 4 * len(m["model"]["layers recorded"])
        for m in metrics_by_model.values() for c in lr.CONDITIONS
    )


def predict(metrics_by_model, calls_by_model, batch, counts, billed_units, cu_per_hour=CU_PER_HOUR):
    """The full run's seconds and compute units, low, central and high."""
    seconds = batch["seconds"]
    setup = seconds["setup: mount, install and the rows"]
    after = seconds["wall, settings cell to the last model"] - setup - seconds["models"]
    clocked_units = batch["cost"]["compute_units_run"]
    unclocked_units = billed_units - clocked_units
    flush_seconds = full_run_bytes(metrics_by_model, counts) / 1e6 / FLUSH_MB_PER_SECOND
    out = {
        "trial, clocked compute units": clocked_units,
        "trial, billed compute units (the balance)": billed_units,
        "trial, billed but not clocked, compute units": unclocked_units,
        "trial, billed but not clocked, seconds": unclocked_units / cu_per_hour * 3600,
        "full run, numbers written to Drive, GB": full_run_bytes(metrics_by_model, counts) / 1e9,
        "cases": {},
    }
    for case in ("low", "central", "high"):
        models = {key: predict_model(m, calls_by_model[key], counts, case) for key, m in metrics_by_model.items()}
        clocked = setup * ASSUMPTIONS[case]["setup"] + sum(sum(p.values()) for p in models.values()) + after
        unclocked = unclocked_units + {"low": -BALANCE_STEP, "central": 0.0, "high": BALANCE_STEP}[case]
        if case == "high":
            unclocked += flush_seconds / 3600 * cu_per_hour
        units_clocked = clocked / 3600 * cu_per_hour
        out["cases"][case] = {
            "seconds by model and phase": models,
            "seconds by model": {key: sum(p.values()) for key, p in models.items()},
            "seconds, clocked": clocked,
            "minutes, clocked": clocked / 60,
            "compute units, clocked": units_clocked,
            "compute units, billed but not clocked": unclocked,
            "compute units, billed": units_clocked + unclocked,
            "minutes, billed": (units_clocked + unclocked) / cu_per_hour * 60,
        }
    return out


def budget(prediction, spent_before, cap, code_cap=lr.COMPUTE_UNIT_CAP):
    """The prediction against the batch's units left and against the notebook's own guard, which
    stops the run once the units spent before plus this run's clocked units reach its cap."""
    left = cap - spent_before
    out = {"batch cap": cap, "spent before the full run": spent_before, "left": left,
           "notebook guard's cap (layer_record.COMPUTE_UNIT_CAP)": code_cap,
           "clocked units the guard allows with this spent-before": code_cap - spent_before, "cases": {}}
    for case, p in prediction["cases"].items():
        out["cases"][case] = {
            "billed units": p["compute units, billed"],
            "share of the units left": p["compute units, billed"] / left,
            "fits in the units left": p["compute units, billed"] <= left,
            "batch total after the full run": spent_before + p["compute units, billed"],
            "clocked units": p["compute units, clocked"],
            "passes the notebook guard": spent_before + p["compute units, clocked"] < code_cap,
        }
    return out


# ---------------------------------------------------------------------------- the command


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, help="the trial's folder, copied from Google Drive")
    ap.add_argument("--rows-a", required=True, help="Condition A's rows file")
    ap.add_argument("--rows-b", required=True, help="Condition B's rows file")
    ap.add_argument("--billed-units", type=float, required=True, help="the trial's compute units from the balance")
    ap.add_argument("--spent-before", type=float, required=True, help="the batch's compute units before the full run")
    ap.add_argument("--cap", type=float, default=9.0, help="the batch's cap in compute units")
    ap.add_argument("--cu-per-hour", type=float, default=CU_PER_HOUR)
    ap.add_argument("--out", required=True, help="folder for trial_check.json")
    args = ap.parse_args(argv)

    run = Path(args.run)
    batch = read_json(run / "batch_metrics.json")
    metrics_by_model = {key: read_json(run / lr.model_folder(key) / "metrics.json") for key in lr.MODEL_ORDER}
    calls_by_model = {key: read_jsonl(run / lr.model_folder(key) / "calls.jsonl") for key in lr.MODEL_ORDER}
    rows = {"A": dr.read_rows(args.rows_a), "B": dr.read_rows(args.rows_b)}
    counts = full_run_counts(rows)

    checks = {}
    for key, metrics in metrics_by_model.items():
        check = reading_checks(metrics)
        largest = check["letter scores"]["largest letter score"]
        check["bfloat16 step at the largest letter score"] = bfloat16_step(largest)
        check["passes 64"] = passes_64(largest)
        checks[key] = check
    prediction = predict(metrics_by_model, calls_by_model, batch, counts, args.billed_units, args.cu_per_hour)
    result = {
        "run": run.name,
        "checks": checks,
        "records": records_check(run, metrics_by_model, batch),
        "seconds by model and phase, trial": phase_table(metrics_by_model, batch),
        "full run counts": counts,
        "assumptions": ASSUMPTIONS,
        "prediction": prediction,
        "budget": budget(prediction, args.spent_before, args.cap),
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "trial_check.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")

    for key, check in checks.items():
        gaps = check["letter scores"]["gaps"]
        print(f"{key}: largest letter score {check['letter scores']['largest letter score']!r} "
              f"(bfloat16 step {check['bfloat16 step at the largest letter score']!r}, passes 64: {check['passes 64']}); "
              f"in a batch against alone {gaps[lr.BATCH]['logits']!r} of {gaps[lr.BATCH]['limit']!r}; "
              f"kept against every position {gaps[lr.KEPT]['logits']!r} of {gaps[lr.KEPT]['limit']!r}")
        if lr.PROOF_RECORD in check:
            proof = check[lr.PROOF_RECORD]
            print(f"  32-bit proof: " + "; ".join(f"{k} {v['logits']!r} of {v['limit']!r}" for k, v in proof["gaps"].items())
                  + f"; largest letter score {proof['largest letter score']!r}")
    for case, p in prediction["cases"].items():
        b = result["budget"]["cases"][case]
        print(f"{case}: {p['minutes, clocked']!r} minutes clocked, {p['minutes, billed']!r} billed; "
              f"{p['compute units, billed']!r} units billed ({p['compute units, clocked']!r} clocked); "
              f"batch after: {b['batch total after the full run']!r}; fits in {result['budget']['left']!r} left: "
              f"{b['fits in the units left']}; passes the notebook guard: {b['passes the notebook guard']}")
    print("wrote", out / "trial_check.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
