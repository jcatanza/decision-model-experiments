"""Compare several decision-model runs on the held-out 2025 plays: Condition A against Condition B,
each over its seeds, and each condition against the heuristic rules, the coaches and always trying
for a first down.

From the repository root:
    uvx --offline --with pandas --with numpy --with pyarrow --with matplotlib \\
        python -I decision_model/compare_runs.py \\
        --run condA_seed3407=BATCH/condA_seed3407/predictions.jsonl ... \\
        --run condB_seed3407=BATCH1_FULL/predictions.jsonl \\
        --rows-a runs/batch2/rows_2025_condA.jsonl --rows-b runs/batch2/rows_2025_condB.jsonl \\
        --out runs/batch2/comparison

Each --run is NAME=PATH, where NAME is condA_seedN or condB_seedN. It writes comparison.json,
points.png and calibration.png into the --out folder.

A condition's score on a play is the mean, over its seeds, of the points each seed's model gave up
there. Every play counts the same. The 95% ranges come from redrawing whole games 10,000 times, as
in the run report. The seed-to-seed spread is the lowest and highest of the seeds' own means.

The calibration plot pools each condition's seeds: every play appears once per seed. The games are
still redrawn whole, so a play's seeds move together.
"""

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if __package__ in (None, ""):  # run as a script: python -I puts no folder of ours on the path
    sys.path.insert(0, str(ROOT))

from calibration import nfl4th_calibration as cal  # noqa: E402
from decision_model import rows as dr  # noqa: E402
from decision_model import run_report as rr  # noqa: E402
from decision_model import scorer as sc  # noqa: E402

RUN_NAME = re.compile(r"cond([AB])_seed(\d+)")
CONDITION_NAMES = {
    "A": "Condition A: the game state alone",
    "B": "Condition B: the game state and nfl4th's two probabilities",
}


def parse_run(text):
    """NAME=PATH into (name, condition, seed, path)."""
    name, sep, path = text.partition("=")
    match = RUN_NAME.fullmatch(name)
    if not sep or not path or not match:
        raise ValueError(f"--run takes condA_seedN=PATH or condB_seedN=PATH, not {text!r}")
    return name, match.group(1), int(match.group(2)), path


def run_scores(rows, predictions, plays):
    """One run's {play_key: {"points", "best"}} and its chosen actions, from its raw probabilities.

    The chosen action is the first scored order's; a run that scored several orders must choose
    the same action in all of them, or the seed agreement would depend on which order came first."""
    by_play = rr.held_out_predictions(rows, predictions, plays)
    _, per_play, chosen = sc.score_model(by_play, plays, "probs")
    picks = {}
    for key, preds in by_play.items():
        choices = {chosen[(key, tuple(p["order"]))] for p in preds}
        if len(choices) != 1:
            raise ValueError(f"{key}: the run chose differently in different orders: {sorted(choices)}")
        picks[key] = choices.pop()
    return by_play, per_play, picks


def mean_over_seeds(per_play_by_seed):
    """{play_key: {"points", "best"}}: each play's mean over the seeds."""
    keys = set.intersection(*(set(p) for p in per_play_by_seed))
    return {
        key: {field: statistics.fmean(p[key][field] for p in per_play_by_seed) for field in ("points", "best")}
        for key in sorted(keys)
    }


def seed_agreement(picks_by_seed):
    """How often the seeds chose the same action on a play."""
    keys = sorted(set.intersection(*(set(p) for p in picks_by_seed)))
    same = sum(len({p[key] for p in picks_by_seed}) == 1 for key in keys)
    return {"plays": len(keys), "same action from every seed": same, "share": same / len(keys) if keys else None}


def against_others(model, plays):
    """A condition's per-play means against the heuristic rules, the coaches and always trying."""
    keys = sorted(model)
    ways = {
        sc.MODEL_RAW: model,
        sc.RULES: rr.fixed_per_play(keys, plays, lambda play: sc.rules_choice(sc.rules_situation(play))),
        sc.COACHES: rr.fixed_per_play([k for k in keys if plays[k]["coach"] in plays[k]["options"]], plays,
                                      lambda play: play["coach"]),
        sc.ALWAYS_TRY: rr.fixed_per_play(keys, plays, lambda play: sc.TRY),
    }
    return ways, rr.comparisons(ways, plays)


def by_kind(a, b, plays):
    """a minus b, overall and on each kind of play."""
    out = {"all plays": rr.paired_difference(a, b, plays)}
    for kind in sc.KINDS:
        keys = [k for k in a if plays[k]["kind"] == kind and k in b]
        if keys:
            out[kind] = rr.paired_difference({k: a[k] for k in keys}, b, plays)
    return out


def compare(table, rows_by_condition, runs):
    """runs: [(name, condition, seed, predictions)]. Returns (results, pooled calibration checks)."""
    import pandas as pd

    plays = sc.play_records(table)
    names = [name for name, *_ in runs]
    if len(set(names)) != len(names):
        raise ValueError(f"a run appears twice: {names}")
    scored = {}
    for name, condition, seed, predictions in runs:
        by_play, per_play, picks = run_scores(rows_by_condition[condition], predictions, plays)
        scored[name] = {"condition": condition, "seed": seed, "by_play": by_play, "per_play": per_play, "picks": picks}
    held = {frozenset(s["per_play"]) for s in scored.values()}
    if len(held) != 1:
        raise ValueError("the runs did not score the same held-out plays")
    conditions = sorted({s["condition"] for s in scored.values()})
    if conditions != ["A", "B"]:
        raise ValueError(f"need runs of both conditions, found {conditions}")

    results = {"redraws": rr.N_BOOT, "seed for the redraws": rr.SEED, "runs": {}, "conditions": {}}
    for name, s in sorted(scored.items()):
        results["runs"][name] = {"condition": s["condition"], "seed": s["seed"], **sc.summary_of(s["per_play"], plays)}
    means, checks = {}, {}
    for condition in conditions:
        mine = [s for s in scored.values() if s["condition"] == condition]
        means[condition] = mean_over_seeds([s["per_play"] for s in mine])
        seed_means = [sc.summary_of(s["per_play"], plays)["points given up"] for s in mine]
        _, versus = against_others(means[condition], plays)
        pooled = pd.concat([rr.calibration_rows(s["by_play"], plays, "probs") for s in mine], ignore_index=True)
        checks[condition] = cal.calibrate(pooled, n_boot=rr.N_BOOT, seed=rr.SEED)
        results["conditions"][condition] = {
            "name": CONDITION_NAMES[condition],
            "seeds": sorted(s["seed"] for s in mine),
            "mean over seeds": sc.summary_of(means[condition], plays),
            "seed means, lowest and highest": [min(seed_means), max(seed_means)],
            "seed agreement": seed_agreement([s["picks"] for s in mine]),
            "paired differences": versus,
            "calibration, seeds pooled (each play counts once per seed)": {
                "summary": checks[condition][0], "bins": checks[condition][1],
            },
        }
    results["Condition A minus Condition B"] = by_kind(means["A"], means["B"], plays)
    ways, _ = against_others(means["A"], plays)
    results["other ways of choosing"] = {
        name: sc.summary_of(ways[name], plays) for name in (sc.RULES, sc.COACHES, sc.ALWAYS_TRY)
    }
    return results, checks


def plot_points(results, path):
    """Each seed's points given up, by condition, with the heuristic rules and the coaches as lines."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for x, condition in enumerate(sorted(results["conditions"])):
        seeds = sorted((r["seed"], r["points given up"]) for r in results["runs"].values() if r["condition"] == condition)
        for i, (seed, points) in enumerate(seeds):
            at = x + 0.17 * (i - (len(seeds) - 1) / 2)  # side by side, so close scores stay apart
            ax.scatter([at], [points], color="#4C72B0", s=36, zorder=3)
            ax.annotate(str(seed), (at, points), xytext=(0, 7), textcoords="offset points", fontsize=7, ha="center")
        mean = results["conditions"][condition]["mean over seeds"]["points given up"]
        ax.plot([x - 0.3, x + 0.3], [mean, mean], color="black", linewidth=2, zorder=2)
    for name, label, colour in ((sc.RULES, "heuristic rules", "#C44E52"), (sc.COACHES, "coaches", "#8172B2")):
        level = results["other ways of choosing"][name]["points given up"]
        ax.axhline(level, color=colour, linestyle="--", linewidth=1)
        ax.text(1.88, level, label, va="bottom", ha="right", fontsize=8, color=colour)
    ax.set_xticks([0, 1], ["Condition A\ngame state alone", "Condition B\nplus nfl4th's two probabilities"])
    ax.set_xlim(-0.6, 1.9)
    top = max(line.get_ydata()[0] for line in ax.get_lines())
    ax.set_ylim(0, max(ax.get_ylim()[1], top * 1.12))
    ax.set_ylabel("Points given up per play")
    plays = next(iter(results["runs"].values()))["plays"]
    ax.set_title(f"Each seed's model on the {plays} held-out plays (black bar: mean over the seeds)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", action="append", required=True, help="condA_seedN=PATH or condB_seedN=PATH")
    ap.add_argument("--rows-a", required=True, help="Condition A's rows file")
    ap.add_argument("--rows-b", required=True, help="Condition B's rows file")
    ap.add_argument("--out", required=True, help="folder for comparison.json and the plots")
    ap.add_argument("--data", default=str(ROOT / "data"), help="folder holding the three input files")
    args = ap.parse_args(argv)
    try:
        parsed = [parse_run(text) for text in args.run]
    except ValueError as error:
        ap.error(str(error))
    published, components, pbp, _ = dr.load_inputs(args.data)
    table, _ = dr.play_table(published, components, pbp)
    rows = {"A": dr.read_rows(args.rows_a), "B": dr.read_rows(args.rows_b)}
    runs = [(name, condition, seed, sc.read_predictions(path)) for name, condition, seed, path in parsed]
    results, checks = compare(table, rows, runs)
    results = {
        "rows files SHA-256": {"A": sc.sha256_of(args.rows_a), "B": sc.sha256_of(args.rows_b)},
        "predictions files SHA-256": {name: sc.sha256_of(path) for name, _, _, path in parsed},
        **results,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    plot_points(results, out / "points.png")
    panels = [(CONDITION_NAMES[c] + ", seeds pooled", s, b) for c, (s, b) in sorted(checks.items())]
    cal.plot_calibration(panels, out / "calibration.png",
                         "The decision model's probabilities by condition (counts: plays times seeds)",
                         labels=rr.PLOT_LABELS)
    print(json.dumps({"Condition A minus Condition B": results["Condition A minus Condition B"],
                      "conditions": {c: v["mean over seeds"] for c, v in results["conditions"].items()}}, indent=1))


if __name__ == "__main__":
    main()
