"""Batch 2's helpers: several training runs in one notebook, one per condition and seed.

The batch 2 notebooks carry this module word for word, beside unsloth_rows.py and run_metrics.py,
which stay as batch 1 ran them. It calls no model. In the notebook it imports those two modules
from the notebook's own folder; on the laptop, from the decision_model package.
"""

try:  # in the notebook, the modules sit beside this file
    import run_metrics as rm
    import unsloth_rows as ur
except ImportError:  # on the laptop
    from decision_model import run_metrics as rm
    from decision_model import unsloth_rows as ur

# The runs, in order: (condition, seed). Batch 1 already trained Condition B with seed 3407.
RUNS = {
    "trial": (("A", 3407), ("B", 3408)),
    "full": (("A", 3407), ("A", 3408), ("A", 3409), ("B", 3408), ("B", 3409)),
}
SAMPLE_MARGIN_SECONDS = 2.0


def run_name(condition, seed):
    return f"cond{condition}_seed{seed}"


def check_runs(runs):
    """Stop on a repeated run or an unknown condition."""
    names = [run_name(condition, seed) for condition, seed in runs]
    if len(set(names)) != len(names):
        raise ValueError(f"a run appears twice: {names}")
    for condition, seed in runs:
        if condition not in ("A", "B") or not isinstance(seed, int):
            raise ValueError(f"run ({condition!r}, {seed!r}) needs condition A or B and a whole-number seed")
    return names


def check_rate(rate):
    """Stop unless the hourly rate is a number above 0; every cost in the run depends on it."""
    if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not rate > 0:
        raise ValueError(
            f"CU_PER_HOUR holds {rate!r}, not a rate. Type the rate Colab shows for the card into the "
            "first code cell's box, and press Run all again."
        )
    return rate


def check_same_plays(rows_by_condition):
    """Stop unless every condition's rows hold the same plays, split, options, gold answers and
    training orders, in the same order: only the state text may differ."""
    items = sorted(rows_by_condition.items())
    if not items:
        raise ValueError("no rows")
    (first, base), rest = items[0], items[1:]
    for condition, rows in rest:
        if len(rows) != len(base):
            raise ValueError(f"Condition {condition} has {len(rows)} rows, Condition {first} {len(base)}")
        for mine, theirs in zip(rows, base):
            if {k: v for k, v in mine.items() if k != "state"} != {k: v for k, v in theirs.items() if k != "state"}:
                raise ValueError(
                    f"{mine.get('play_key')}: Condition {condition}'s row differs from Condition "
                    f"{first}'s outside the state text"
                )
    return len(base)


def one_order_rows(rows, trial_only):
    """The held-out plays to score, each once, with its options in their fixed order.

    trial_only keeps the trial plays alone. Returns (labels, unsloth_rows) like
    unsloth_rows.scoring_rows, which scores every order instead."""
    ur.check_rows(rows)
    labels, out = [], []
    for row in rows:
        if row["split"] != "heldout" or (trial_only and not row["trial"]):
            continue
        order = ur.option_names(row)
        labels.append({"play_key": row["play_key"], "order": order})
        out.append(ur.unsloth_row(row, order))
    return labels, out


def check_one_prompt(variety):
    """Stop unless every play gave the model one prompt in every order. Scoring one order per
    play is sound only then."""
    if variety["plays"] == 0 or variety["plays_with_several_prompts"] != 0:
        raise RuntimeError(
            f"{variety['plays_with_several_prompts']} of {variety['plays']} plays gave the model "
            "different prompts in different orders, so one order per play is not enough. "
            "Stop and ask Claude."
        )
    return variety


def samples_between(samples, start, end, margin=SAMPLE_MARGIN_SECONDS):
    """The sampler's readings from start to end, with a margin each side for the edge readings."""
    return [(t, reading) for t, reading in list(samples) if start - margin <= t <= end + margin]


def relabel_run_metrics(metrics):
    """build_metrics names the wall time for batch 1's one run per notebook; in batch 2 it covers
    one run, from loading the model to gathering its metrics. The process's resident-memory peak
    never resets, so it covers the notebook so far, not this run alone."""
    seconds = metrics["seconds"]
    seconds["wall, this run: load to metrics"] = seconds.pop("wall, settings cell to metrics cell")
    memory = metrics["memory"]
    memory["process_peak_resident_bytes, notebook so far"] = memory.pop("process_peak_resident_bytes")
    return metrics


def run_summary(condition, seed, metrics):
    """One line per run for the batch's metrics and the notebook's printout."""
    calibration = metrics["data"].get("calibration") or {}
    eval_log = metrics["data"].get("eval_log") or []
    return {
        "run": run_name(condition, seed),
        "condition": condition,
        "seed": seed,
        "seconds": metrics["seconds"]["wall, this run: load to metrics"],
        "training_steps": metrics["training"]["steps"],
        "decisions": metrics["decisions"].get("decisions"),
        "compute_units": metrics["cost"]["compute_units_run"],
        "usd": metrics["cost"]["usd_run"],
        "card_wh_training": metrics["card_energy"]["wh_training"],
        "card_wh_prediction": metrics["card_energy"]["wh_prediction"],
        "last_eval_loss": eval_log[-1].get("eval_loss") if eval_log else None,
        "calibrated_accuracy": calibration.get("accuracy"),
    }


def batch_metrics(*, mode, times, runs, samples, cu_per_hour, usd_per_cu, compute_units_at_start, not_recorded):
    """batch_metrics.json's content. times holds start (the settings cell), setup_end (the model
    checked on disk) and end (the last run's metrics), as time.time() values."""
    wall = times["end"] - times["start"]
    setup = times["setup_end"] - times["start"]
    joules = rm.integrate_joules(samples, "card_watts", times["start"], times["end"])
    missing = dict(not_recorded)
    if compute_units_at_start is None:
        missing["compute_units_at_start"] = "COMPUTE_UNITS_AT_START was left empty"
    return rm.json_safe(
        {
            "mode": mode,
            "runs": runs,
            "seconds": {
                "wall, settings cell to the last run's metrics": wall,
                "setup: mount, install, download and check": setup,
                "runs": sum(run["seconds"] for run in runs),
            },
            "card_energy": {
                "method": "nvidia-smi power.draw read every second in a background thread, trapezoid rule",
                "wh_batch": rm.watt_hours(joules),
                "readings": len(samples),
            },
            "cost": {
                "method": "hours x CU_PER_HOUR x USD_PER_CU",
                "cu_per_hour": cu_per_hour,
                "usd_per_cu": usd_per_cu,
                "compute_units_at_start": compute_units_at_start,
                "compute_units_batch": rm.compute_units(wall, cu_per_hour),
                "usd_batch": rm.cost_usd(wall, cu_per_hour, usd_per_cu),
                "compute_units_setup": rm.compute_units(setup, cu_per_hour),
            },
            "not_recorded": missing,
        }
    )
