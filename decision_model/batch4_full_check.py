"""Check batch 4's full run from its saved records, and gather the report's numbers from the
laptop's fitted heads.

From the repository root, with the full run's folder copied from Google Drive and the heads fitted
by fit_frozen_heads.py:

    uvx --offline --with pandas --with numpy --with pyarrow --with torch python -I decision_model/batch4_full_check.py \\
        --run <the full run's folder> --trial-check records/batch4_trial_check_12-15-2026-rev01_results.json \\
        --heads <fit_frozen_heads.py's --out folder> \\
        --batch3-frozen <batch 3's frozen_seed3407/predictions.jsonl> \\
        --batch3-untrained-metrics <batch 3's untrained/metrics.json> \\
        --batch3-features <batch 3's untrained/features.pt> --billed-units 1.43 --spent-before 4.20 \\
        --heldout-run <the held-out-alone run's folder> --heads-alone <the fitter's --out folder with --heldout-run> \\
        --rows-a runs/batch2/rows_2025_condA.jsonl --rows-b runs/batch2/rows_2025_condB.jsonl --out <folder>

It runs no model. It writes full_check.json and prints a summary. --batch3-features needs torch
and fits four heads; without it, nothing is fitted and torch is not needed.

1. The run's checks, with batch4_trial_check.py's own functions: the reading limits, each model's
   largest letter score, the energy counter, the power trace, the plays and calls recorded, the
   memory peak and the time per model and phase. Each sits beside the trial's figure. The 32-bit
   proof reading runs in the trial only, so the full run has none.
2. The heads: each model and condition's best layer by the cross-check, its points given up per
   play on the held-out plays with a 95% range from redrawing whole games, and its paired
   differences with batch 3's frozen model, the heuristic rules, the coaches and the 4B model in
   the same condition. The redraws are run_report.py's: 10,000, seed 20261213.
   With --batch3-features, it also finds where the run's own 4B head on Condition B's last layer
   parts from batch 3's 0.177: batch 3 read its held-out plays one at a time, and batch 4 reads
   every play in groups of 8. It compares the two sets of numbers play by play and fits the same
   head on each mix of the two (reading_mode_check).
3. The cost of one decision: seconds and card energy per play, in batches of 8 and one at a time,
   beside batch 3's frozen model, whose decision is one pass of the untrained 4B model.
4. With --heldout-run and --heads-alone: the held-out-alone run, which read each held-out play
   alone, as batch 3 did. Its own checks (heldout_alone_checks); every head scored on its numbers,
   as in 2; each chosen head's score read one at a time against read in groups of 8
   (reading_against_reading); its cost of one decision over every held-out play; and, with
   --batch3-features, its held-out numbers against batch 3's and two more fits in reading_mode_check.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if __package__ in (None, ""):  # run as a script: python -I puts no folder of ours on the path
    sys.path.insert(0, str(ROOT))

from decision_model import batch4_trial_check as tc  # noqa: E402
from decision_model import fit_frozen_heads as ff  # noqa: E402
from decision_model import layer_record as lr  # noqa: E402
from decision_model import rows as dr  # noqa: E402
from decision_model import run_report as rr  # noqa: E402
from decision_model import scorer as sc  # noqa: E402

REFERENCE_MODEL = "4B"  # batch 3's model: the other sizes are compared with it
JOULES_PER_WH = 3600.0


# ---------------------------------------------------------------------------- 1. the run's checks


def expected_calls(counts):
    """Calls each model makes in the full run: full and part-filled recording calls, warm-up calls
    and timed plays, in both conditions. layer_record.latency_timing makes no more warm-up calls
    than it has timed plays. The reading check's calls are not in calls.jsonl."""
    return sum(
        c["full calls"] + (1 if c["plays in the last, part-filled call"] else 0)
        + min(c["warm-up calls"], c["timed plays, one at a time"]) + c["timed plays, one at a time"]
        for c in counts.values()
    )


def limits_held(check):
    """True when every recorded gap sits at or under its limit."""
    records = [check["letter scores"]] + ([check[lr.PROOF_RECORD]] if lr.PROOF_RECORD in check else [])
    return all(gap["logits"] <= gap["limit"] for record in records for gap in record["gaps"].values())


def against_trial(full, trial):
    """Each model's reading-check figures in the full run beside the trial's."""
    out = {}
    for key, check in full.items():
        before = trial["checks"][key]
        out[key] = {
            "largest letter score": {"full": check["letter scores"]["largest letter score"],
                                     "trial": before["letter scores"]["largest letter score"]},
            **{name: {"full": check["letter scores"]["gaps"][name]["logits"],
                      "trial": before["letter scores"]["gaps"][name]["logits"]} for name in (lr.BATCH, lr.KEPT)},
            "hidden numbers, in a batch against alone, same as the trial":
                check["hidden numbers, in a batch against alone"] == before["hidden numbers, in a batch against alone"],
        }
    return out


def bill(clocked, billed, spent_before, cap, cu_per_hour=tc.CU_PER_HOUR):
    """The balance's bill against the notebook's clock. The bill is the difference of two balance
    readings, each shown to 0.01 units, so it lies within 0.01 of the figure (tc.BALANCE_STEP)."""
    low, high = clocked - (billed + tc.BALANCE_STEP), clocked - (billed - tc.BALANCE_STEP)
    return {
        "billed units (the balance)": billed,
        "clocked units": clocked,
        "clock minus bill, units": clocked - billed,
        "clock minus bill, units, low and high": [low, high],
        "clock minus bill, minutes, low and high": [low / cu_per_hour * 60, high / cu_per_hour * 60],
        "batch before the full run": spent_before,
        "batch after the full run": spent_before + billed,
        "batch cap": cap,
    }


def run_checks(run_dir, trial, rows_by_condition):
    run_dir = Path(run_dir)
    batch = tc.read_json(run_dir / "batch_metrics.json")
    metrics_by_model = {key: tc.read_json(run_dir / lr.model_folder(key) / "metrics.json") for key in lr.MODEL_ORDER}
    checks = {}
    for key, metrics in metrics_by_model.items():
        check = tc.reading_checks(metrics)
        largest = check["letter scores"]["largest letter score"]
        check["bfloat16 step at the largest letter score"] = tc.bfloat16_step(largest)
        check["passes 64"] = largest > 64
        check["every limit held"] = limits_held(check)
        check["32-bit proof reading in this run"] = lr.PROOF_RECORD in check
        checks[key] = check
    records = tc.records_check(run_dir, metrics_by_model, batch)
    counts = tc.full_run_counts(rows_by_condition)
    calls = expected_calls(counts)
    for key, model in records["models"].items():
        model["calls expected"] = calls
        model["every play recorded"] = all(
            c["plays recorded"] == counts[name]["plays"] == c["plays with probabilities"]
            and not c["plays missing"] and not c["plays with broken probabilities"]
            for name, c in model["conditions"].items()
        )
    phases = tc.phase_table(metrics_by_model, batch)
    central = trial["prediction"]["cases"]
    wall = batch["seconds"]["wall, settings cell to the last model"]
    return {
        "run": run_dir.name,
        "finished": tc.read_json(run_dir / "finished.json"),
        "checks": checks,
        "every limit held": all(c["every limit held"] for c in checks.values()),
        "against the trial": against_trial(checks, trial),
        "trial's 32-bit proof reading": trial["checks"][lr.PROOF_MODEL][lr.PROOF_RECORD],
        "records": records,
        "full run counts": counts,
        "seconds by model and phase": phases,
        "trial's seconds by model and phase": trial["seconds by model and phase, trial"],
        "minutes, clocked": wall / 60,
        "compute units, clocked": batch["cost"]["compute_units_run"],
        "trial's prediction, clocked": {
            case: {"minutes": p["minutes, clocked"], "compute units": p["compute units, clocked"],
                   "compute units, billed": p["compute units, billed"]}
            for case, p in central.items()
        },
        "card Wh, whole run": batch["card_energy"],
        "per model": batch["models"],
        "cost": batch["cost"],
        "modules, SHA-256, the run's": tc.read_json(run_dir / "versions.json").get("modules, SHA-256"),
    }


def heldout_alone_checks(heldout_dir, rows_by_condition):
    """The held-out-alone run's records: its reading checks, its plays and calls, and its clock.
    Each model must read every held-out play of both conditions once, alone, in its own call."""
    heldout_dir = Path(heldout_dir)
    batch = tc.read_json(heldout_dir / "batch_metrics.json")
    metrics_by_model = {key: tc.read_json(heldout_dir / lr.model_folder(key) / "metrics.json") for key in lr.MODEL_ORDER}
    held = {condition: sum(row["split"] == "heldout" for row in rows) for condition, rows in rows_by_condition.items()}
    checks, calls = {}, {}
    for key, metrics in metrics_by_model.items():
        check = tc.reading_checks(metrics)
        check["every limit held"] = limits_held(check)
        checks[key] = check
        made = tc.read_jsonl(heldout_dir / lr.model_folder(key) / "calls.jsonl")
        calls[key] = {
            "calls": len(made),
            "calls expected": sum(held.values()),
            "calls reading more than one play": sum(call["batch_size"] != 1 for call in made),
            "calls outside the recording": sum(call["phase"] != "recording" for call in made),
        }
    records = tc.records_check(heldout_dir, metrics_by_model, batch)
    for model in records["models"].values():
        model["every held-out play recorded"] = all(
            c["plays recorded"] == held[name] == c["plays with probabilities"]
            and not c["plays missing"] and not c["plays with broken probabilities"]
            for name, c in model["conditions"].items()
        )
    return {
        "run": heldout_dir.name,
        "mode": batch.get("mode"),
        "finished": tc.read_json(heldout_dir / "finished.json"),
        "checks": checks,
        "every limit held": all(c["every limit held"] for c in checks.values()),
        "calls": calls,
        "every call read one play": all(
            c["calls"] == c["calls expected"] and not c["calls reading more than one play"] and not c["calls outside the recording"]
            for c in calls.values()
        ),
        "every held-out play recorded": all(m["every held-out play recorded"] for m in records["models"].values()),
        "records": records,
        "minutes, clocked": batch["seconds"]["wall, settings cell to the last model"] / 60,
        "compute units, clocked": batch["cost"]["compute_units_run"],
        "per model": batch["models"],
        "card Wh, whole run": batch["card_energy"],
        "modules, SHA-256, the run's": tc.read_json(heldout_dir / "versions.json").get("modules, SHA-256"),
    }


# ---------------------------------------------------------------------------- 2. the heads


def mean_with_range(per_play, plays):
    """The mean points given up over the plays, with its 95% range when whole games are redrawn:
    run_report.paired_difference against a way that gives up nothing, so the redraws are the same."""
    zero = {key: {"points": 0.0, "best": 0.0} for key in per_play}
    out = rr.paired_difference(per_play, zero, plays)
    return {"plays": out["plays"], "games": out["games"], "points given up": out["difference"],
            "range low": out["range low"], "range high": out["range high"]}


def per_play_of(predictions, rows, plays):
    """A predictions file's held-out plays: {play_key: points given up and best-action share}."""
    by_play = rr.held_out_predictions(rows, predictions, plays)
    return by_play, sc.score_model(by_play, plays, "probs")[1]


UNTRAINED_ALONE = "untrained letter design, points given up, held-out-alone run"


def check_fits(grouped_dir, alone_dir, run_dir, heldout_dir):
    """Each fit's comparison must name the runs given: the groups-of-8 fit scored on the full run's
    own held-out numbers, and the one-at-a-time fit trained on the full run and scored on the
    held-out-alone run. A fit written before the fitter recorded its runs names none; it passes
    only for the groups-of-8 fit, whose heads must then hold no other run's numbers."""
    grouped = tc.read_json(Path(grouped_dir) / "comparison.json")
    alone = tc.read_json(Path(alone_dir) / "comparison.json")
    run, held = Path(run_dir).name, Path(heldout_dir).name
    problems = []
    if grouped.get("held-out numbers from", run) != run or any(h.get("held-out numbers from") for h in grouped["heads"]):
        problems.append(f"--heads holds a fit that did not score on {run}'s own held-out numbers")
    if alone.get("training numbers from") != run:
        problems.append(f"--heads-alone holds a fit that did not train on {run}")
    if alone.get("held-out numbers from") != held or any(h.get("held-out numbers from") != held for h in alone["heads"]):
        problems.append(f"--heads-alone holds a fit that did not score on {held}")
    if problems:
        raise ValueError("; ".join(problems))


def head_numbers(heads_dir, rows_by_condition, plays, batch3_frozen):
    heads_dir = Path(heads_dir)
    comparison = tc.read_json(heads_dir / "comparison.json")
    batch3_by_play, batch3 = per_play_of(sc.read_predictions(batch3_frozen), rows_by_condition["B"], plays)
    ways = rr.ways_per_play(batch3_by_play, plays)
    rules, coaches = ways[sc.RULES], ways[sc.COACHES]
    best, per_play = {}, {}
    for label, chosen in comparison["best layer by the cross-check"].items():
        model, condition = label.split(", Condition ")
        name = ff.head_name(model, condition, chosen["layer"])
        predictions = sc.read_predictions(heads_dir / "heads" / f"{name}_predictions.jsonl")
        _, mine = per_play_of(predictions, rows_by_condition[condition], plays)
        per_play[(model, condition)] = mine
        summary = sc.summary_of(mine, plays)
        best[label] = {
            "head": name, "layer": chosen["layer"], "strength": chosen["strength"],
            **mean_with_range(mine, plays),
            "best action chosen": summary["best action chosen"],
            "by kind": summary["by kind"],
            "minus batch 3's frozen model": rr.paired_difference(mine, batch3, plays),
            "minus the heuristic rules": rr.paired_difference(mine, rules, plays),
            "minus the coaches": rr.paired_difference(mine, coaches, plays),
        }
    for (model, condition), mine in per_play.items():
        reference = per_play.get((REFERENCE_MODEL, condition))
        if model != REFERENCE_MODEL and reference is not None:
            best[f"{model}, Condition {condition}"][f"minus the {REFERENCE_MODEL} model"] = rr.paired_difference(mine, reference, plays)
    reproduction = comparison.get("batch 3 reproduction")
    if reproduction is not None:
        predictions = sc.read_predictions(heads_dir / "heads" / f"{reproduction['head']}_predictions.jsonl")
        _, mine = per_play_of(predictions, rows_by_condition["B"], plays)
        reproduction = dict(reproduction)
        reproduction["minus batch 3's frozen model, paired"] = rr.paired_difference(mine, batch3, plays)
    def other(per_play):
        summary = sc.summary_of(per_play, plays)
        return {**mean_with_range(per_play, plays), "best action chosen": summary["best action chosen"], "by kind": summary["by kind"]}

    return {
        "best layer by the cross-check": best,
        "batch 3's frozen model": other(batch3),
        "the heuristic rules": other(rules),
        "the coaches": other(coaches),
        "always trying for a first down": comparison["other ways of choosing"][sc.ALWAYS_TRY],
        "Condition A minus Condition B, best layers": comparison["Condition A minus Condition B, best layers"],
        # With --heldout-run, the fitter keeps the full run's untrained scores under the plain key and
        # the held-out-alone run's under their own; these heads scored on the held-out-alone run's.
        "untrained letter design, points given up": comparison.get(
            UNTRAINED_ALONE, comparison["untrained letter design, points given up"]),
        "heads with the strength at an end of the range": [h["head"] for h in comparison["heads"] if h["strength at an end of the range"]],
        "heads": [{k: h[k] for k in ("head", "model", "condition", "layer", "strength", "cross-check loss", "points given up",
                                     "best action chosen", "wall seconds, fitting", "processor seconds, fitting")}
                  for h in comparison["heads"]],
        "batch 3 reproduction": reproduction,
        "fitting": comparison["fitting"],
    }


def reading_against_reading(grouped_dir, alone_dir, rows_by_condition, plays):
    """The same heads scored on the held-out plays read in groups of 8 (grouped_dir) and read one
    at a time (alone_dir). Both fits train on the full run's numbers, so each head's strength and
    cross-check loss must agree, and so must each model and condition's chosen layer. For each
    chosen head of the one-at-a-time fit: one at a time minus groups of 8, play by play."""
    grouped = tc.read_json(Path(grouped_dir) / "comparison.json")
    alone = tc.read_json(Path(alone_dir) / "comparison.json")
    by_name = {head["head"]: head for head in grouped["heads"]}
    if set(by_name) != {head["head"] for head in alone["heads"]}:
        raise ValueError("the two fits hold different heads")
    heads, differ = [], []
    for head in alone["heads"]:
        other = by_name[head["head"]]
        if (head["strength"], head["cross-check loss"]) != (other["strength"], other["cross-check loss"]):
            differ.append(head["head"])
        heads.append({
            "head": head["head"], "model": head["model"], "condition": head["condition"], "layer": head["layer"],
            "points given up, groups of 8": other["points given up"],
            "points given up, one at a time": head["points given up"],
            "one at a time minus groups of 8": head["points given up"] - other["points given up"],
        })
    chosen = {}
    for label, entry in alone["best layer by the cross-check"].items():
        model, condition = label.split(", Condition ")
        name = ff.head_name(model, condition, entry["layer"])
        rows = rows_by_condition[condition]
        _, one = per_play_of(sc.read_predictions(Path(alone_dir) / "heads" / f"{name}_predictions.jsonl"), rows, plays)
        _, eight = per_play_of(sc.read_predictions(Path(grouped_dir) / "heads" / f"{name}_predictions.jsonl"), rows, plays)
        chosen[label] = {
            "head": name,
            "same layer chosen in both fits": grouped["best layer by the cross-check"][label]["layer"] == entry["layer"],
            **rr.paired_difference(one, eight, plays),
        }
    return {
        "heads": heads,
        "heads with the same strength and cross-check loss in both fits": len(heads) - len(differ),
        "heads whose strength or cross-check loss differs": differ,
        "chosen heads, one at a time minus groups of 8": chosen,
    }


# ---------------------------------------------------------------------------- 2b. the reproduction's reading


def reading_mode_check(run_dir, features_pt, rows_b, table, heldout_dir=None):
    """Where the run's own 4B head on Condition B's last layer parts from batch 3's 0.177.

    Batch 3 read its training plays in groups of 8 and its held-out plays one at a time
    (score_one_by_one); batch 4's full run reads every play in groups of 8. This compares the two
    sets of numbers play by play, then fits the same head on each mix of training and held-out
    numbers: batch 3's for both, batch 4's for both, and each crossed with the other. With
    heldout_dir, the held-out-alone run's held-out numbers, each play read alone, are compared with
    batch 3's too, and each head also scores on them."""
    import numpy as np

    model, condition, layer = ff.BATCH3_LAYER

    def the_layer(sources):
        return next(s for s in sources if (s["model"], s["condition"], s["layer"]) == (model, condition, layer))

    ours = the_layer(ff.run_sources(run_dir))
    theirs = ff.batch3_source(features_pt)
    keys = theirs["keys"]
    position = {key: i for i, key in enumerate(ours["keys"])}
    order = [position[key] for key in keys]
    numbers = {"batch 3": theirs["load"](), "batch 4": ours["load"]()[order]}
    split = {row["play_key"]: row["split"] for row in rows_b}
    same = np.all(numbers["batch 3"] == numbers["batch 4"], axis=1)
    gap = np.abs(numbers["batch 3"] - numbers["batch 4"]).max(axis=1)
    out = {"plays": len(keys), "plays with identical numbers, by split": {}, "largest difference": float(gap.max())}
    for name in ("train", "heldout"):
        chosen = [i for i, key in enumerate(keys) if split[key] == name]
        out["plays with identical numbers, by split"][name] = {
            "plays": len(chosen), "identical": int(same[chosen].sum()), "largest difference": float(gap[chosen].max())}
    held = np.array([split[key] == "heldout" for key in keys])
    scored_on = ("batch 3", "batch 4")
    if heldout_dir is not None:
        # The full run's training numbers with the held-out-alone run's held-out numbers, checked
        # play by play by mixed_sources; only its held-out plays are used below.
        name = "the held-out-alone run"
        numbers[name] = the_layer(ff.mixed_sources(run_dir, heldout_dir))["load"]()[order]
        alike = np.all(numbers[name][held] == numbers["batch 3"][held], axis=1)
        out["held-out plays, the held-out-alone run against batch 3"] = {
            "plays": int(held.sum()), "identical": int(alike.sum()),
            "largest difference": float(np.abs(numbers[name][held] - numbers["batch 3"][held]).max()),
        }
        scored_on += (name,)
    out["points given up, by the numbers each head trains and scores on"] = {}
    for train_from in ("batch 3", "batch 4"):
        for score_from in scored_on:
            features = np.where(held[:, None], numbers[score_from], numbers[train_from])
            fitted, predictions, _ = ff.fit_head(features, keys, None, rows_b)
            points = sc.score(table, rows_b, predictions)["ways of choosing"][sc.MODEL_RAW]["points given up"]
            out["points given up, by the numbers each head trains and scores on"][f"trains on {train_from}'s, scores on {score_from}'s"] = {
                "points given up": points, "strength": fitted["strength"]}
    return out


# ---------------------------------------------------------------------------- 3. the cost of one decision


def decision_costs(run_dir, batch3_metrics, heldout_dir=None):
    """Seconds and card joules per decision for each model and condition, in batches of 8 and one
    at a time, beside batch 3's frozen model, like against like.

    In batches of 8, batch 3's figures are its whole recording phase over its plays, the gaps
    between calls included. So batch 4's comparison uses its whole recording phase too ("whole
    phase"); its call figures count each call's own window only. One at a time, batch 3's seconds
    are its mean call and its energy its whole scoring phase over its decisions; that phase's time
    outside its calls is recorded beside them. Batch 4's comparison there uses its call figures,
    because its timing phase also holds the warm-up calls. A missing figure gives None.

    With heldout_dir, each model and condition also gets the held-out-alone run's figures, one at a
    time over every held-out play, as batch 3 timed its decisions; there the whole phase holds only
    those calls, so its figures come too."""
    batch3 = tc.read_json(batch3_metrics)
    recording = batch3["data"]["recording the training plays' numbers"]
    decisions = batch3["decisions"]
    reference = {
        "one at a time": {"seconds": decisions["seconds_mean"],
                          "card_j, power trace": batch3["card_energy"]["wh_per_decision, prediction"] * JOULES_PER_WH,
                          "decisions": decisions["decisions"],
                          "scoring phase's seconds outside its calls":
                              batch3["seconds"]["prediction"] - decisions["seconds_mean"] * decisions["decisions"]},
        "batches of 8": {"seconds": recording["seconds"] / recording["plays"],
                         "card_j, power trace": recording["card_wh"] * JOULES_PER_WH / recording["plays"],
                         "decisions": recording["plays"]},
    }
    out = {"batch 3's frozen model": reference, "models": {}}
    for key in lr.MODEL_ORDER:
        metrics = tc.read_json(Path(run_dir) / lr.model_folder(key) / "metrics.json")
        for condition, block in metrics["by condition"].items():
            entry = {}
            for mode, part in (("batches of 8", "recording, batches of 8"), ("one at a time", "latency timing, one play at a time")):
                record = block.get(part, {})
                entry[mode] = {
                    "decisions": record.get("plays"),
                    "calls": record.get("calls"),
                    "seconds": record.get("seconds per play"),
                    "seconds per call": record.get("seconds per call, mean"),
                    "card_j, counter": record.get("card_j per play, counter"),
                    "card_j, power trace": record.get("card_j per play, power trace"),
                    "usd": block[lr.PER_DECISION][mode]["usd"],
                    "input tokens": block[lr.PER_DECISION][mode]["input tokens"],
                }
            one = entry["one at a time"]
            one["seconds against batch 3's"] = tc._ratio(one["seconds"], reference["one at a time"]["seconds"])
            one["card energy against batch 3's, power trace"] = tc._ratio(
                one["card_j, power trace"], reference["one at a time"]["card_j, power trace"])
            grouped, phase = entry["batches of 8"], metrics["phases"][f"record_cond{condition}"]
            plays = grouped["decisions"]
            wh = phase.get("card_wh, power trace")
            grouped["seconds, whole phase"] = tc._ratio(phase["seconds"], plays)
            grouped["card_j, power trace, whole phase"] = tc._ratio(None if wh is None else wh * JOULES_PER_WH, plays)
            grouped["seconds against batch 3's, whole phase"] = tc._ratio(grouped["seconds, whole phase"], reference["batches of 8"]["seconds"])
            grouped["card energy against batch 3's, power trace, whole phase"] = tc._ratio(
                grouped["card_j, power trace, whole phase"], reference["batches of 8"]["card_j, power trace"])
            if heldout_dir is not None:
                entry[EVERY_HELD_OUT_PLAY] = alone_costs(heldout_dir, key, condition, reference["one at a time"])
            out["models"][f"{key}, Condition {condition}"] = entry
    return out


EVERY_HELD_OUT_PLAY = "one at a time, every held-out play"


def alone_costs(heldout_dir, key, condition, reference):
    """One model and condition's cost of one decision in the held-out-alone run, beside batch 3's."""
    metrics = tc.read_json(Path(heldout_dir) / lr.model_folder(key) / "metrics.json")
    block = metrics["by condition"][condition]
    record = block.get(f"recording, {lr.ONE_AT_A_TIME}")
    if record is None:  # some call read more than one play; heldout_alone_checks reports it
        return {"read one at a time": False}
    phase = metrics["phases"][f"record_cond{condition}"]
    plays = record.get("plays")
    wh = phase.get("card_wh, power trace")
    out = {
        "read one at a time": True,
        "decisions": plays,
        "calls": record.get("calls"),
        "seconds": record.get("seconds per play"),
        "seconds per call": record.get("seconds per call, mean"),
        "card_j, counter": record.get("card_j per play, counter"),
        "card_j, power trace": record.get("card_j per play, power trace"),
        "usd": block[lr.PER_DECISION][lr.ONE_AT_A_TIME]["usd"],
        "input tokens": block[lr.PER_DECISION][lr.ONE_AT_A_TIME]["input tokens"],
        "seconds, whole phase": tc._ratio(phase["seconds"], plays),
        "card_j, power trace, whole phase": tc._ratio(None if wh is None else wh * JOULES_PER_WH, plays),
    }
    out["seconds against batch 3's"] = tc._ratio(out["seconds"], reference["seconds"])
    out["card energy against batch 3's, power trace"] = tc._ratio(out["card_j, power trace"], reference["card_j, power trace"])
    out["card energy against batch 3's, power trace, whole phase"] = tc._ratio(
        out["card_j, power trace, whole phase"], reference["card_j, power trace"])
    return out


# ---------------------------------------------------------------------------- the command


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, help="the full run's folder, copied from Google Drive")
    ap.add_argument("--trial-check", required=True, help="the trial check's results JSON")
    ap.add_argument("--heads", required=True, help="fit_frozen_heads.py's --out folder for the full run")
    ap.add_argument("--batch3-frozen", required=True, help="batch 3's frozen_seed3407/predictions.jsonl")
    ap.add_argument("--batch3-untrained-metrics", required=True, help="batch 3's untrained/metrics.json")
    ap.add_argument("--batch3-features", help="batch 3's untrained/features.pt, for reading_mode_check (needs torch)")
    ap.add_argument("--heldout-run", help="the held-out-alone run's folder, copied from Google Drive")
    ap.add_argument("--heads-alone", help="fit_frozen_heads.py's --out folder for --run with --heldout-run")
    ap.add_argument("--rows-a", required=True, help="Condition A's rows file")
    ap.add_argument("--rows-b", required=True, help="Condition B's rows file")
    ap.add_argument("--data", default=str(ROOT / "data"), help="folder holding the three input files")
    ap.add_argument("--billed-units", type=float, help="the full run's compute units from the balance")
    ap.add_argument("--spent-before", type=float, help="the batch's compute units before the full run")
    ap.add_argument("--cap", type=float, default=9.0, help="the batch's cap in compute units")
    ap.add_argument("--out", required=True, help="folder for full_check.json")
    args = ap.parse_args(argv)
    if (args.billed_units is None) != (args.spent_before is None):
        ap.error("pass --billed-units and --spent-before together, or neither")
    if (args.heldout_run is None) != (args.heads_alone is None):
        ap.error("pass --heldout-run and --heads-alone together, or neither")
    if args.heldout_run is not None:
        try:
            check_fits(args.heads, args.heads_alone, args.run, args.heldout_run)
        except ValueError as error:
            ap.error(str(error))

    rows = {"A": dr.read_rows(args.rows_a), "B": dr.read_rows(args.rows_b)}
    published, components, pbp, _ = dr.load_inputs(args.data)
    table, _ = dr.play_table(published, components, pbp)
    plays = sc.play_records(table)
    run = run_checks(args.run, tc.read_json(args.trial_check), rows)
    if args.billed_units is not None:
        run["bill"] = bill(run["compute units, clocked"], args.billed_units, args.spent_before, args.cap)
    result = {
        "run": run,
        "heads": head_numbers(args.heads, rows, plays, args.batch3_frozen),
        "cost of one decision": decision_costs(args.run, args.batch3_untrained_metrics, args.heldout_run),
        "reproduction, by reading mode": (
            reading_mode_check(args.run, args.batch3_features, rows["B"], table, args.heldout_run)
            if args.batch3_features else None
        ),
        "rows files SHA-256": {"A": sc.sha256_of(args.rows_a), "B": sc.sha256_of(args.rows_b)},
        "batch 3's frozen predictions SHA-256": sc.sha256_of(args.batch3_frozen),
    }
    if args.heldout_run is not None:
        result["held-out-alone run"] = heldout_alone_checks(args.heldout_run, rows)
        result["heads, held-out plays read one at a time"] = head_numbers(args.heads_alone, rows, plays, args.batch3_frozen)
        result["one at a time against groups of 8"] = reading_against_reading(args.heads, args.heads_alone, rows, plays)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "full_check.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")

    run = result["run"]
    print(f"finished: {run['finished']['status']}; every limit held: {run['every limit held']}")
    for key, check in run["checks"].items():
        gaps = check["letter scores"]["gaps"]
        model = run["records"]["models"][key]
        print(f"{key}: largest letter score {check['letter scores']['largest letter score']!r}; "
              f"in a batch against alone {gaps[lr.BATCH]['logits']!r} of {gaps[lr.BATCH]['limit']!r}; "
              f"kept against every position {gaps[lr.KEPT]['logits']!r} of {gaps[lr.KEPT]['limit']!r}; "
              f"calls {model['calls']} of {model['calls expected']}; every play recorded: {model['every play recorded']}")
    for label, head in result["heads"]["best layer by the cross-check"].items():
        print(f"{label}: layer {head['layer']}, {head['points given up']:.4f} points per play "
              f"({head['range low']:.4f} to {head['range high']:.4f})")
    if args.heldout_run is not None:
        alone = result["held-out-alone run"]
        print(f"held-out-alone run: {alone['finished']['status']}; every limit held: {alone['every limit held']}; "
              f"every call read one play: {alone['every call read one play']}; "
              f"every held-out play recorded: {alone['every held-out play recorded']}")
        for label, head in result["heads, held-out plays read one at a time"]["best layer by the cross-check"].items():
            print(f"{label}, read one at a time: layer {head['layer']}, {head['points given up']:.4f} points per play "
                  f"({head['range low']:.4f} to {head['range high']:.4f})")
    mode = result["reproduction, by reading mode"]
    if mode is not None:
        for name, entry in mode["points given up, by the numbers each head trains and scores on"].items():
            print(f"4B, Condition B, layer 32, {name}: {entry['points given up']:.4f} points per play")
    print("wrote", out / "full_check.json")
    failed = [] if result["run"]["every limit held"] else ["the full run: every limit held"]
    if args.heldout_run is not None:
        alone = result["held-out-alone run"]
        failed += [f"the held-out-alone run: {name}" for name in
                   ("every limit held", "every call read one play", "every held-out play recorded") if not alone[name]]
    if failed:
        print("STOP: these checks failed: " + "; ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
