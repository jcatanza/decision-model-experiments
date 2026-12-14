"""Compare several decision-model runs on the held-out 2025 plays: Condition A against Condition B
(batch 2), or batch 3's designs against Unsloth's (all on Condition B), each over its seeds, and
each against the heuristic rules, the coaches and always trying for a first down.

From the repository root:
    uvx --offline --with pandas --with numpy --with pyarrow --with matplotlib \\
        python -I decision_model/compare_runs.py \\
        --run condA_seed3407=BATCH/condA_seed3407/predictions.jsonl ... \\
        --run condB_seed3407=BATCH1_FULL/predictions.jsonl \\
        --rows-a runs/batch2/rows_2025_condA.jsonl --rows-b runs/batch2/rows_2025_condB.jsonl \\
        --out runs/batch2/comparison

Each --run is NAME=PATH, where NAME is condA_seedN or condB_seedN. It writes comparison.json,
points.png and calibration.png into the --out folder.

For batch 3, NAME is untrained, letter_seedN, frozen_seedN or unsloth_seedN (Unsloth's Condition B
runs from batches 1 and 2), and only --rows-b is needed:
    ... --run untrained=BATCH3/untrained/predictions.jsonl --run letter_seed3407=... \\
        --run unsloth_seed3407=BATCH1_FULL/predictions.jsonl ... \\
        --rows-b runs/batch2/rows_2025_condB.jsonl --out runs/batch3/comparison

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
DESIGN_RUN_NAME = re.compile(r"(letter|frozen|unsloth)_seed(\d+)|(untrained)")
CONDITION_NAMES = {
    "A": "Condition A: the game state alone",
    "B": "Condition B: the game state and nfl4th's two probabilities",
}
# Batch 3's designs, in the order the report and the plot show them. All read Condition B's rows.
DESIGN_NAMES = {
    "unsloth": "Unsloth's decision model (batches 1 and 2)",
    "letter": "The letter design, trained with LoRA",
    "frozen": "The frozen model with a one-layer head",
    "untrained": "The letter design, untrained",
}
# The calibration plot's panel titles. Four panels sit side by side, so each title must stay short:
# the full names above ran into each other in batch 3's first plot.
DESIGN_PANELS = {
    "unsloth": "Unsloth's model, seeds pooled",
    "letter": "Letter design with LoRA, seeds pooled",
    "frozen": "Frozen model, one-layer head, seeds pooled",
    "untrained": "Letter design, untrained (one model)",
}
PANEL_TITLE_LIMIT = 45
DESIGN_DIFFERENCES = (("letter", "unsloth"), ("frozen", "unsloth"), ("frozen", "letter"), ("untrained", "letter"))


def parse_run(text):
    """NAME=PATH into (name, group, seed, path). The group is a condition, A or B, or one of batch
    3's designs; the untrained run has no seed."""
    name, sep, path = text.partition("=")
    match = RUN_NAME.fullmatch(name)
    if sep and path and match:
        return name, match.group(1), int(match.group(2)), path
    match = DESIGN_RUN_NAME.fullmatch(name)
    if sep and path and match:
        if match.group(3):
            return name, "untrained", None, path
        return name, match.group(1), int(match.group(2)), path
    raise ValueError(
        "--run takes condA_seedN=PATH, condB_seedN=PATH, untrained=PATH, letter_seedN=PATH, "
        f"frozen_seedN=PATH or unsloth_seedN=PATH, not {text!r}"
    )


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


def compare_groups(table, rows_by_group, runs, names, differences, group_key, groups_key):
    """The shared work of compare and compare_designs. runs: [(name, group, seed, predictions)];
    rows_by_group maps each group to its rows; names maps each group to its long name; differences
    lists (first, second) pairs of groups. group_key names the group in each run's entry ("condition"
    or "design"), and groups_key names the groups' section. Returns (results, pooled calibration
    checks), the differences keyed "first minus second"."""
    import pandas as pd

    plays = sc.play_records(table)
    run_names = [name for name, *_ in runs]
    if len(set(run_names)) != len(run_names):
        raise ValueError(f"a run appears twice: {run_names}")
    scored = {}
    for name, group, seed, predictions in runs:
        by_play, per_play, picks = run_scores(rows_by_group[group], predictions, plays)
        scored[name] = {"group": group, "seed": seed, "by_play": by_play, "per_play": per_play, "picks": picks}
    held = {frozenset(s["per_play"]) for s in scored.values()}
    if len(held) != 1:
        raise ValueError("the runs did not score the same held-out plays")
    groups = [group for group in names if any(s["group"] == group for s in scored.values())]

    results = {"redraws": rr.N_BOOT, "seed for the redraws": rr.SEED, "runs": {}, groups_key: {}}
    for name, s in sorted(scored.items()):
        results["runs"][name] = {group_key: s["group"], "seed": s["seed"], **sc.summary_of(s["per_play"], plays)}
    means, checks = {}, {}
    for group in groups:
        mine = [s for s in scored.values() if s["group"] == group]
        means[group] = mean_over_seeds([s["per_play"] for s in mine])
        seed_means = [sc.summary_of(s["per_play"], plays)["points given up"] for s in mine]
        _, versus = against_others(means[group], plays)
        pooled = pd.concat([rr.calibration_rows(s["by_play"], plays, "probs") for s in mine], ignore_index=True)
        checks[group] = cal.calibrate(pooled, n_boot=rr.N_BOOT, seed=rr.SEED)
        results[groups_key][group] = {
            "name": names[group],
            "seeds": sorted((s["seed"] for s in mine), key=lambda seed: (seed is None, seed)),
            "mean over seeds": sc.summary_of(means[group], plays),
            "seed means, lowest and highest": [min(seed_means), max(seed_means)],
            "seed agreement": seed_agreement([s["picks"] for s in mine]),
            "paired differences": versus,
            "calibration, seeds pooled (each play counts once per seed)": {
                "summary": checks[group][0], "bins": checks[group][1],
            },
        }
    for first, second in differences:
        if first in means and second in means:
            results[f"{first} minus {second}"] = by_kind(means[first], means[second], plays)
    ways, _ = against_others(means[groups[0]], plays)
    results["other ways of choosing"] = {
        name: sc.summary_of(ways[name], plays) for name in (sc.RULES, sc.COACHES, sc.ALWAYS_TRY)
    }
    return results, checks


def compare(table, rows_by_condition, runs):
    """Batch 2: runs: [(name, condition, seed, predictions)]. Returns (results, pooled calibration checks)."""
    conditions = sorted({condition for _, condition, _, _ in runs})
    if conditions != ["A", "B"]:
        raise ValueError(f"need runs of both conditions, found {conditions}")
    results, checks = compare_groups(
        table, rows_by_condition, runs, CONDITION_NAMES, [("A", "B")], "condition", "conditions"
    )
    results["Condition A minus Condition B"] = results.pop("A minus B")
    results["other ways of choosing"] = results.pop("other ways of choosing")  # keep batch 2's key order
    return results, checks


def compare_designs(table, rows_b, runs):
    """Batch 3: runs: [(name, design, seed, predictions)], every design on Condition B's rows.
    Returns (results, pooled calibration checks)."""
    unknown = sorted({design for _, design, _, _ in runs} - set(DESIGN_NAMES))
    if unknown:
        raise ValueError(f"unknown designs {unknown}; batch 3's are {list(DESIGN_NAMES)}")
    return compare_groups(
        table, {design: rows_b for design in DESIGN_NAMES}, runs, DESIGN_NAMES, DESIGN_DIFFERENCES, "design", "designs"
    )


CONDITION_TICKS = ("Condition A\ngame state alone", "Condition B\nplus nfl4th's two probabilities")
DESIGN_TICKS = {
    "unsloth": "Unsloth's\nmodel",
    "letter": "letter design\nwith LoRA",
    "frozen": "frozen model,\none-layer head",
    "untrained": "letter design,\nuntrained",
}


def plot_points(results, path):
    """Each seed's points given up, by condition or by design, with the heuristic rules and the
    coaches as lines."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if "conditions" in results:
        key, field, groups, ticks = "conditions", "condition", sorted(results["conditions"]), CONDITION_TICKS
    else:
        key, field = "designs", "design"
        groups = [design for design in DESIGN_NAMES if design in results["designs"]]
        ticks = [DESIGN_TICKS[design] for design in groups]
    right = len(groups) - 0.1
    fig, ax = plt.subplots(figsize=(6.4 if len(groups) <= 2 else 1.9 * len(groups) + 1.2, 4.2))
    for x, group in enumerate(groups):
        seeds = sorted(((r["seed"] or 0), r["points given up"]) for r in results["runs"].values() if r[field] == group)
        for i, (seed, points) in enumerate(seeds):
            at = x + 0.17 * (i - (len(seeds) - 1) / 2)  # side by side, so close scores stay apart
            ax.scatter([at], [points], color="#4C72B0", s=36, zorder=3)
            if seed:
                ax.annotate(str(seed), (at, points), xytext=(0, 7), textcoords="offset points", fontsize=7, ha="center")
        mean = results[key][group]["mean over seeds"]["points given up"]
        ax.plot([x - 0.3, x + 0.3], [mean, mean], color="black", linewidth=2, zorder=2)
    for name, label, colour in ((sc.RULES, "heuristic rules", "#C44E52"), (sc.COACHES, "coaches", "#8172B2")):
        level = results["other ways of choosing"][name]["points given up"]
        ax.axhline(level, color=colour, linestyle="--", linewidth=1)
        ax.text(right - 0.02, level, label, va="bottom", ha="right", fontsize=8, color=colour)
    ax.set_xticks(list(range(len(groups))), list(ticks))
    ax.set_xlim(-0.6, right)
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
    ap.add_argument("--run", action="append", required=True,
                    help="condA_seedN=PATH or condB_seedN=PATH; or, for batch 3, untrained=PATH, "
                         "letter_seedN=PATH, frozen_seedN=PATH or unsloth_seedN=PATH")
    ap.add_argument("--rows-a", help="Condition A's rows file (batch 2 only)")
    ap.add_argument("--rows-b", required=True, help="Condition B's rows file")
    ap.add_argument("--out", required=True, help="folder for comparison.json and the plots")
    ap.add_argument("--data", default=str(ROOT / "data"), help="folder holding the three input files")
    args = ap.parse_args(argv)
    try:
        parsed = [parse_run(text) for text in args.run]
    except ValueError as error:
        ap.error(str(error))
    designs = all(group in DESIGN_NAMES for _, group, _, _ in parsed)
    if not designs and not all(group in CONDITION_NAMES for _, group, _, _ in parsed):
        ap.error("give either condition runs (batch 2) or design runs (batch 3), not both")
    if not designs and not args.rows_a:
        ap.error("condition runs need --rows-a")
    published, components, pbp, _ = dr.load_inputs(args.data)
    table, _ = dr.play_table(published, components, pbp)
    runs = [(name, group, seed, sc.read_predictions(path)) for name, group, seed, path in parsed]
    if designs:
        results, checks = compare_designs(table, dr.read_rows(args.rows_b), runs)
        shas = {"B": sc.sha256_of(args.rows_b)}
        names, title = DESIGN_NAMES, "The decision models' probabilities by design (counts: plays times seeds)"
    else:
        rows = {"A": dr.read_rows(args.rows_a), "B": dr.read_rows(args.rows_b)}
        results, checks = compare(table, rows, runs)
        shas = {"A": sc.sha256_of(args.rows_a), "B": sc.sha256_of(args.rows_b)}
        names, title = CONDITION_NAMES, "The decision model's probabilities by condition (counts: plays times seeds)"
    results = {
        "rows files SHA-256": shas,
        "predictions files SHA-256": {name: sc.sha256_of(path) for name, _, _, path in parsed},
        **results,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    plot_points(results, out / "points.png")
    order = [group for group in names if group in checks]
    if designs:
        panels = [(DESIGN_PANELS[g], checks[g][0], checks[g][1]) for g in order]
    else:
        panels = [(names[g] + ", seeds pooled", checks[g][0], checks[g][1]) for g in order]
    cal.plot_calibration(panels, out / "calibration.png", title, labels=rr.PLOT_LABELS)
    groups_key = "designs" if designs else "conditions"
    print(json.dumps({
        "differences": {key: value["all plays"] for key, value in results.items() if " minus " in key},
        groups_key: {g: v["mean over seeds"]["points given up"] for g, v in results[groups_key].items()},
    }, indent=1))


if __name__ == "__main__":
    main()
