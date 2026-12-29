"""The results of one decision-model run on the held-out 2025 plays: paired differences with ranges
from redrawing whole games, the plays where the model gave up the most points, and a calibration
plot of the model's own probabilities.

From the repository root:
    uvx --offline --with pandas --with numpy --with pyarrow --with matplotlib \\
        python -I decision_model/run_report.py --predictions RUN/predictions.jsonl \\
        --rows runs/batch1/rows_2025_condB.jsonl --out runs/batch1/full_report

It writes run_report.json and calibration.png into the --out folder.

Paired differences: on each play, the model's points given up minus another way's. The mean is
over plays, every play counting the same. Its 95% range comes from redrawing whole games 10,000
times, as the nfl4th calibration check does. A negative difference means the model gave up fewer
points.

Calibration: on each play, the probability the model gave its chosen action, against whether
that action is nfl4th's best. A calibrated model that says 80% chooses nfl4th's best action on
80% of such plays.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if __package__ in (None, ""):  # run as a script: python -I puts no folder of ours on the path
    sys.path.insert(0, str(ROOT))

from calibration import nfl4th_calibration as cal  # noqa: E402
from decision_model import rows as dr  # noqa: E402
from decision_model import scorer as sc  # noqa: E402

SEED = 20261213  # seeds the redrawing of games only
N_BOOT = cal.N_BOOT
BIGGEST_MISSES = 10

PLOT_LABELS = {
    "diagonal": "dashed line: chose nfl4th's best\nas often as the model said",
    "said": "said",
    "came true": "chose best",
    "y axis": "Chose nfl4th's best action (%)",
    "x axis": "Model's probability for its choice (%)",
}


# ---------------------------------------------------------------- the plays and their scores


def held_out_predictions(rows, predictions, plays):
    """{play_key: predictions} for the held-out plays, checked as the scorer checks them."""
    rows_by_key = {r["play_key"]: r for r in rows}
    by_play, seen = defaultdict(list), set()
    for p in predictions:
        key = p.get("play_key")
        if key not in rows_by_key or key not in plays:
            raise ValueError(f"{key}: not a play of the rows file and the play table")
        row = rows_by_key[key]
        names = [o["name"] for o in row["options"]]
        if names != plays[key]["options"] or row["gold"] != plays[key]["gold"]:
            raise ValueError(f"{key}: the rows file and the plays disagree on this play")
        sc.check_prediction(p, names)
        pair = (key, tuple(p["order"]))
        if pair in seen:
            raise ValueError(f"{key}: two predictions for the order {p['order']}")
        seen.add(pair)
        if row["split"] == "heldout":
            by_play[key].append(p)
    if not by_play:
        raise ValueError("the predictions file holds no held-out play")
    sc.check_coverage(by_play, rows)
    return dict(by_play)


def fixed_per_play(keys, plays, choose):
    """{play_key: points given up and best-action share} for a way that picks one action per play."""
    out = {}
    for key in keys:
        action = choose(plays[key])
        out[key] = {
            "points": sc.points_given_up(plays[key]["wp"], (action,)),
            "best": float(action == plays[key]["gold"]),
        }
    return out


def ways_per_play(by_play, plays):
    """Each way of choosing's per-play scores, on the plays it can score."""
    keys = sorted(by_play)
    ways = {sc.MODEL_RAW: sc.score_model(by_play, plays, "probs")[1]}
    if all(p["probs_calibrated"] is not None for preds in by_play.values() for p in preds):
        ways[sc.MODEL_CALIBRATED] = sc.score_model(by_play, plays, "probs_calibrated")[1]
    coach_keys = [k for k in keys if plays[k]["coach"] in plays[k]["options"]]
    ways[sc.COACHES] = fixed_per_play(coach_keys, plays, lambda play: play["coach"])
    ways[sc.RULES] = fixed_per_play(keys, plays, lambda play: sc.rules_choice(sc.rules_situation(play)))
    ways[sc.ALWAYS_TRY] = fixed_per_play(keys, plays, lambda play: sc.TRY)
    return ways


def paired_difference(a, b, plays, n_boot=N_BOOT, seed=SEED):
    """a's points given up minus b's, on the plays both score: the mean over plays, its 95% range
    when whole games are redrawn, and the share of redraws in which the mean is below zero."""
    import numpy as np

    keys = sorted(set(a) & set(b))
    if not keys:
        raise ValueError("the two ways share no play")
    games, g = np.unique([plays[k]["game_id"] for k in keys], return_inverse=True)
    diff = np.array([a[k]["points"] - b[k]["points"] for k in keys])
    n, total = np.zeros(len(games)), np.zeros(len(games))
    np.add.at(n, g, 1.0)
    np.add.at(total, g, diff)
    w = cal.game_weights(len(games), n_boot, seed)
    means = (w @ total) / (w @ n)
    low, high = np.percentile(means, [2.5, 97.5])
    return {
        "plays": len(keys),
        "games": int(len(games)),
        "difference": float(diff.mean()),
        "range low": float(low),
        "range high": float(high),
        "share of redraws below zero": float((means < 0).mean()),
    }


def comparisons(ways, plays, n_boot=N_BOOT, seed=SEED):
    """The model's raw choices against each other way, overall and by kind of play. A kind with
    no play that both ways score is left out."""
    model = ways[sc.MODEL_RAW]
    out = {}
    for name in (sc.RULES, sc.COACHES, sc.ALWAYS_TRY):
        other = ways[name]
        entry = {"all plays": paired_difference(model, other, plays, n_boot, seed)}
        for kind in sc.KINDS:
            keys = [k for k in model if plays[k]["kind"] == kind and k in other]
            if keys:
                entry[kind] = paired_difference({k: model[k] for k in keys}, other, plays, n_boot, seed)
        out[f"model minus {name[0].lower()}{name[1:]}"] = entry
    return out


def biggest_misses(by_play, plays, per_play, field="probs", top=BIGGEST_MISSES):
    """The plays where the model gave up the most points, with what it chose and how sure it was."""
    keys = sorted(per_play, key=lambda k: (-per_play[k]["points"], k))[:top]
    out = []
    for key in keys:
        play, probs = plays[key], by_play[key][0][field]
        out.append(
            {
                "play_key": key,
                "kind": play["kind"],
                "yards to go": play.get("ydstogo"),
                "yards to the end zone": play.get("yardline_100"),
                "quarter": play.get("qtr"),
                "score difference": play.get("score_differential"),
                "chosen": "+".join(sc.choice(probs)),
                "model's probability": max(probs.values()),
                "nfl4th's best": play["gold"],
                "points given up": per_play[key]["points"],
            }
        )
    return out


# ---------------------------------------------------------------- calibration


def calibration_rows(by_play, plays, field):
    """One row per play: the probability the model gave its chosen action, and whether that action
    is nfl4th's best (a tie counts its share). Both are means over the play's orders."""
    import pandas as pd

    records = []
    for key in sorted(by_play):
        said, hit = [], []
        for p in by_play[key]:
            chosen = sc.choice(p[field])
            said.append(max(p[field].values()))
            hit.append((plays[key]["gold"] in chosen) / len(chosen))
        records.append(
            {
                "game_id": plays[key]["game_id"],
                "play_key": key,
                "kind": plays[key]["kind"],
                "predicted": sum(said) / len(said),
                "outcome": sum(hit) / len(hit),
            }
        )
    return pd.DataFrame(records)


def calibration_checks(by_play, plays, n_boot=N_BOOT, seed=SEED):
    """{"raw" and, when present, "calibrated": (summary, bins)} from the calibration check's code."""
    fields = {"raw": "probs"}
    if all(p["probs_calibrated"] is not None for preds in by_play.values() for p in preds):
        fields["calibrated"] = "probs_calibrated"
    return {
        name: cal.calibrate(calibration_rows(by_play, plays, field), n_boot=n_boot, seed=seed)
        for name, field in fields.items()
    }


# ---------------------------------------------------------------- the whole report


def report(table, rows, predictions, n_boot=N_BOOT, seed=SEED):
    plays = sc.play_records(table)
    by_play = held_out_predictions(rows, predictions, plays)
    ways = ways_per_play(by_play, plays)
    checks = calibration_checks(by_play, plays, n_boot, seed)
    return {
        "seed": seed,
        "redraws": n_boot,
        "plays": len(by_play),
        "games": len({plays[k]["game_id"] for k in by_play}),
        "ways of choosing": {name: sc.summary_of(per_play, plays) for name, per_play in ways.items()},
        "paired differences": comparisons(ways, plays, n_boot, seed),
        "biggest misses": biggest_misses(by_play, plays, ways[sc.MODEL_RAW]),
        "calibration": {name: {"summary": s, "bins": b} for name, (s, b) in checks.items()},
    }, checks


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--predictions", required=True, help="the run's predictions file, JSON Lines")
    ap.add_argument("--rows", required=True, help="the rows file the model was trained from")
    ap.add_argument("--out", required=True, help="folder for run_report.json and calibration.png")
    ap.add_argument("--data", default=str(ROOT / "data"), help="folder holding the three input files")
    args = ap.parse_args(argv)
    published, components, pbp, _ = dr.load_inputs(args.data)
    table, _ = dr.play_table(published, components, pbp)
    results, checks = report(table, dr.read_rows(args.rows), sc.read_predictions(args.predictions))
    results = {
        "predictions file SHA-256": sc.sha256_of(args.predictions),
        "rows file SHA-256": sc.sha256_of(args.rows),
        **results,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "run_report.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    headings = {"raw": "Raw probabilities", "calibrated": "Calibrated (fitted on these plays)"}
    panels = [(headings[name], s, b) for name, (s, b) in checks.items()]
    cal.plot_calibration(
        panels, out / "calibration.png", f"The decision model's probabilities, {results['plays']} held-out plays",
        labels=PLOT_LABELS,
    )
    print(json.dumps({k: results[k] for k in ("plays", "games", "paired differences")}, indent=1))


if __name__ == "__main__":
    main()
