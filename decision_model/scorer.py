"""Score a decision model's predictions on the held-out 2025 plays against nfl4th.

From the repository root, with pyarrow for the play-by-play file and R's Rscript program for
nfl4th's published file:

    uvx --offline --with pandas --with numpy --with pyarrow \\
        python -I decision_model/scorer.py --predictions PRED.jsonl \\
        --rows runs/batch1/rows_2025_condB.jsonl --out runs/batch1

A prediction is one (play, order) pair: the model saw the play's actions in that order and gave
each a probability. The chosen action is the one with the highest probability. It gives up the
best action's win probability minus its own, times 100: points, in percentage points. When two
or more actions tie (within TIE_TOLERANCE of the highest), the pair scores the mean of their
points. A play's score is the mean over its orders, and every play counts the same.

The scorer takes the win probabilities from nfl4th's published file, as the gold answers do. It
scores only the held-out plays it finds in the predictions file, and on the same plays it scores
the coaches' actions, the heuristic rules and always trying for a first down. It writes
<predictions name>_scores.json and <predictions name>_scores.md into the --out folder.
"""

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if __package__ in (None, ""):  # run as a script: python -I puts no folder of ours on the path
    sys.path.insert(0, str(ROOT))

from calibration import nfl4th_calibration as cal  # noqa: E402
from decision_model import rows as dr  # noqa: E402

ACTIONS = cal.ACTIONS
TRY, FIELD_GOAL, PUNT = cal.TRY, cal.FIELD_GOAL, cal.PUNT
KINDS = ("close", "between", "clear")
TIE_TOLERANCE = 1e-9
PREDICTION_FIELDS = ("play_key", "order", "probs", "probs_calibrated", "seconds", "prompt_tokens")
MODEL_RAW = "Decision model, raw probabilities"
MODEL_CALIBRATED = "Decision model, calibrated probabilities"
MODEL_ON_COACH_PLAYS = "Decision model, raw probabilities, on the plays with a coach action"
COACHES = "The coaches' actions"
RULES = "The heuristic rules"
ALWAYS_TRY = "Always trying for a first down"
NO_COACH = "plays without a coach action, left out of the coaches' row"
COACH_NOT_OFFERED = "plays whose coach action is not offered, left out of the coaches' row"


# ---------------------------------------------------------------- the heuristic rules

# A faithful port of late_and_trailing() and rules_choice() in the earlier study's
# rules_page/rules_evidence.py (lines 110 to 115 and 181 to 193, commit aab8729): the program
# that follows the rules page approved on 13 November 2026, rule 6 first. It reads only the game
# situation and the offered actions. A play p is a dict with quarter, quarter_seconds, ydstogo,
# yardline_100, score_differential and offered (a set of action names).


def late_and_trailing(p, by_at_least, by_at_most=None):
    late = p["quarter"] == 4 and p["quarter_seconds"] <= 300
    behind = -p["score_differential"]
    return late and behind >= by_at_least and (by_at_most is None or behind <= by_at_most)


def rules_choice(p):
    """The rules page approved on 13 November 2026, followed literally; rule 6 comes first."""
    y, f = p["ydstogo"], p["yardline_100"]
    punt = PUNT if PUNT in p["offered"] else TRY
    if late_and_trailing(p, 4) or y <= 3:  # rules 6, 1 and 2
        return TRY
    if 41 <= f <= 50:  # rule 3
        return TRY if y <= 10 else punt
    if f <= 40:  # rule 4
        return FIELD_GOAL
    if y <= 6 and f <= 60:  # rule 5's exception: own 40 to own 49, 4 to 6 to go
        return TRY
    return punt  # rule 5


RULES_INPUTS = {  # the rules' name for each input: the play table's column
    "quarter": "qtr",
    "quarter_seconds": "quarter_seconds_remaining",
    "ydstogo": "ydstogo",
    "yardline_100": "yardline_100",
    "score_differential": "score_differential",
}


def rules_situation(play):
    """The heuristic rules' inputs for one play; stop if one is missing."""
    p = {}
    for name, col in RULES_INPUTS.items():
        v = play.get(col)
        if v is None or (isinstance(v, float) and math.isnan(v)):
            raise ValueError(f"{play['play_key']}: the heuristic rules need {col}, which is missing")
        p[name] = int(v)
    p["offered"] = set(play["options"])
    return p


# ---------------------------------------------------------------- one choice


def choice(probs, tol=TIE_TOLERANCE):
    """The actions within tol of the highest probability, in the order of ACTIONS."""
    top = max(probs.values())
    return tuple(a for a in ACTIONS if a in probs and top - probs[a] <= tol)


def points_given_up(wp, actions):
    """The mean, over the given actions, of the best action's win probability minus theirs, x 100."""
    best = max(wp.values())
    return sum((best - wp[a]) * 100 for a in actions) / len(actions)


def _mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else None


# ---------------------------------------------------------------- reading and checking


def read_predictions(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _check_probs(key, probs, names, field):
    if not isinstance(probs, dict) or set(probs) != set(names):
        raise ValueError(f"{key}: {field} must give a probability to each of {names}")
    for v in probs.values():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(f"{key}: {field} holds {v!r}, not a finite number")


def check_prediction(p, names):
    """Stop if a prediction breaks the shared format. names are the play's offered actions."""
    key = p.get("play_key")
    missing = [f for f in PREDICTION_FIELDS if f not in p]
    if missing:
        raise ValueError(f"{key}: a prediction lacks {missing}")
    if not isinstance(p["order"], list) or sorted(p["order"]) != sorted(names):
        raise ValueError(f"{key}: order {p['order']} is not an order of {names}")
    _check_probs(key, p["probs"], names, "probs")
    if p["probs_calibrated"] is not None:
        _check_probs(key, p["probs_calibrated"], names, "probs_calibrated")


def check_coverage(keys, rows):
    """Stop unless the predictions cover every held-out play, or exactly the trial's plays. A run
    that lost some of its plays would otherwise get a score from the rest, which looks complete."""
    held = {r["play_key"] for r in rows if r["split"] == "heldout"}
    trial = {r["play_key"] for r in rows if r["trial"]}
    keys = set(keys)
    if keys not in (held, trial):
        missing = sorted(held - keys)
        raise ValueError(f"the predictions cover {len(keys)} of the {len(held)} held-out plays, and are not the "
                         f"trial's {len(trial)}; {len(missing)} are missing, such as {', '.join(missing[:5])}")


def play_records(table):
    """{play_key: what the scorer needs about the play} from dr.play_table's table."""
    out = {}
    for r in table.to_dict("records"):
        coach = r.get("action_taken")
        out[r["play_key"]] = {
            **{col: r.get(col) for col in RULES_INPUTS.values()},
            "play_key": r["play_key"],
            "game_id": r["game_id"],
            "kind": r["kind"],
            "options": list(r["options"]),
            "gold": r["gold"],
            "wp": dr.win_probabilities(r),
            "coach": coach if isinstance(coach, str) else None,
        }
    return out


# ---------------------------------------------------------------- scoring


def summary_of(per_play, plays):
    """Every play counts the same: the means overall and by kind of play, with play counts."""
    keys = sorted(per_play)
    out = {
        "plays": len(keys),
        "games": len({plays[k]["game_id"] for k in keys}),
        "points given up": _mean(per_play[k]["points"] for k in keys),
        "best action chosen": _mean(per_play[k]["best"] for k in keys),
        "by kind": {},
    }
    for kind in KINDS:
        ks = [k for k in keys if plays[k]["kind"] == kind]
        out["by kind"][kind] = {"plays": len(ks), "points given up": _mean(per_play[k]["points"] for k in ks)}
    return out


def score_model(by_play, plays, field):
    """Score one set of probabilities ("probs" or "probs_calibrated")."""
    per_play, chosen = {}, {}
    pairs = ties = several = same = 0
    for key, preds in by_play.items():
        play = plays[key]
        points, best, picks = [], [], []
        for p in preds:
            c = choice(p[field])
            pairs += 1
            ties += len(c) > 1
            points.append(points_given_up(play["wp"], c))
            best.append((play["gold"] in c) / len(c))
            picks.append(c)
            chosen[(key, tuple(p["order"]))] = c
        per_play[key] = {"points": _mean(points), "best": _mean(best)}
        if len(preds) > 1:
            several += 1
            same += len(set(picks)) == 1
    out = summary_of(per_play, plays)
    out.update(
        {
            "play-order pairs": pairs,
            "ties": ties,
            "order consistency": {"plays with two or more orders": several, "same choice in every order": same},
        }
    )
    return out, per_play, chosen


def score_fixed(keys, plays, choose):
    """Score a way of choosing that gives one action per play, whatever the order."""
    per_play = {}
    for key in keys:
        a = choose(plays[key])
        per_play[key] = {"points": points_given_up(plays[key]["wp"], (a,)), "best": float(a == plays[key]["gold"])}
    return summary_of(per_play, plays)


def score(table, rows, predictions):
    """All the results as one dict. table comes from dr.play_table, rows from the rows file."""
    plays = play_records(table)
    rows_by_key = {r["play_key"]: r for r in rows}
    by_play, seen, left_out = defaultdict(list), set(), 0
    for p in predictions:
        key = p.get("play_key")
        if key not in rows_by_key:
            raise ValueError(f"{key}: not a play of the rows file")
        row = rows_by_key[key]
        names = [o["name"] for o in row["options"]]
        if key not in plays or names != plays[key]["options"] or row["gold"] != plays[key]["gold"]:
            raise ValueError(f"{key}: the rows file and the plays disagree on this play")
        check_prediction(p, names)
        pair = (key, tuple(p["order"]))
        if pair in seen:
            raise ValueError(f"{key}: two predictions for the order {p['order']}")
        seen.add(pair)
        if row["split"] != "heldout":
            left_out += 1
            continue
        by_play[key].append(p)
    if not by_play:
        raise ValueError("the predictions file holds no held-out play")
    check_coverage(by_play, rows)
    held = [p for preds in by_play.values() for p in preds]
    with_cal = sum(p["probs_calibrated"] is not None for p in held)
    if with_cal not in (0, len(held)):
        raise ValueError(f"{with_cal} of {len(held)} held-out predictions have calibrated probabilities")

    keys = sorted(by_play)
    ways = {}
    ways[MODEL_RAW], raw_per_play, raw_chosen = score_model(by_play, plays, "probs")
    changed = []
    if with_cal:
        ways[MODEL_CALIBRATED], _, cal_chosen = score_model(by_play, plays, "probs_calibrated")
        changed = sorted(pair for pair in raw_chosen if raw_chosen[pair] != cal_chosen[pair])

    with_coach = [k for k in keys if plays[k]["coach"] is not None]
    not_offered = [k for k in with_coach if plays[k]["coach"] not in plays[k]["options"]]
    coach_keys = [k for k in with_coach if k not in not_offered]
    ways[MODEL_ON_COACH_PLAYS] = summary_of({k: raw_per_play[k] for k in coach_keys}, plays)
    ways[COACHES] = score_fixed(coach_keys, plays, lambda play: play["coach"])
    ways[RULES] = score_fixed(keys, plays, lambda play: rules_choice(rules_situation(play)))
    ways[ALWAYS_TRY] = score_fixed(keys, plays, lambda play: TRY)

    orders = Counter(len(by_play[k]) for k in keys)
    return {
        "tie tolerance": TIE_TOLERANCE,
        "predictions": len(predictions),
        "predictions on training plays, left out": left_out,
        "held-out plays in the rows file": sum(r["split"] == "heldout" for r in rows),
        "held-out plays scored": len(keys),
        "games of the plays scored": len({plays[k]["game_id"] for k in keys}),
        "plays by number of orders": {str(n): orders[n] for n in sorted(orders)},
        NO_COACH: len(keys) - len(with_coach),
        COACH_NOT_OFFERED: len(not_offered),
        "calibration changes the chosen action": {
            "plays": len({k for k, _ in changed}),
            "play-order pairs": len(changed),
            "pairs": [{"play_key": k, "order": list(o)} for k, o in changed],
        }
        if with_cal
        else None,
        "ways of choosing": ways,
    }


# ---------------------------------------------------------------- the report


def _pts(x):
    return "-" if x is None else f"{x:.2f}"


def markdown(results, title="Points given up on the held-out 2025 plays"):
    """The results as a Markdown table with notes."""
    head = [
        "Way of choosing",
        "Plays",
        "Points given up, mean",
        "Close: points (plays)",
        "Between: points (plays)",
        "Clear: points (plays)",
        "Best action chosen",
    ]
    lines = [f"# {title}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, w in results["ways of choosing"].items():
        kinds = [f"{_pts(w['by kind'][k]['points given up'])} ({w['by kind'][k]['plays']:,})" for k in KINDS]
        best = "-" if w["best action chosen"] is None else f"{100 * w['best action chosen']:.0f}%"
        lines.append(f"| {name} | {w['plays']:,} | {_pts(w['points given up'])} | " + " | ".join(kinds) + f" | {best} |")
    r = results
    lines += [
        "",
        "Points given up are nfl4th's best action's win probability minus the chosen action's, in "
        "percentage points. Every play counts the same, and a play's score is the mean over its orders. "
        "Best action chosen is the share of plays on which the chosen action is nfl4th's best; a tie "
        "of two actions that includes the best counts as half.",
        "",
        f"- Held-out plays scored: {r['held-out plays scored']:,} of the "
        f"{r['held-out plays in the rows file']:,} in the rows file, from "
        f"{r['games of the plays scored']:,} games.",
        f"- Predictions read: {r['predictions']:,}; predictions on training plays, left out: "
        f"{r['predictions on training plays, left out']:,}.",
        "- Plays by number of orders: "
        + ", ".join(f"{n} order{'s' if n != '1' else ''}: {c:,}" for n, c in r["plays by number of orders"].items())
        + ".",
    ]
    for name in (MODEL_RAW, MODEL_CALIBRATED):
        w = r["ways of choosing"].get(name)
        if w is None:
            continue
        oc = w["order consistency"]
        lines += [
            f"- {name}: ties (two or more actions within {r['tie tolerance']:g} of the highest "
            f"probability) on {w['ties']:,} of {w['play-order pairs']:,} play-order pairs; the "
            f"chosen action is the same in every order on {oc['same choice in every order']:,} of "
            f"the {oc['plays with two or more orders']:,} plays with two or more orders.",
        ]
    ch = r["calibration changes the chosen action"]
    if ch is not None:
        lines.append(
            f"- Plays on which calibration changes the chosen action: {ch['plays']:,} "
            f"({ch['play-order pairs']:,} play-order pairs); the JSON file lists them."
        )
    lines += [
        "- Plays without a coach action (a penalty cancelled the play, or another play type): "
        f"{r[NO_COACH]:,}; plays whose coach action the play does not offer: "
        f"{r[COACH_NOT_OFFERED]:,}. The coaches' row leaves both out, and the row above it scores "
        "the decision model on the same plays.",
        "- The heuristic rules are the program that follows the rules page approved on 13 November "
        "2026. When a rule says punt and the play offers no punt, the program tries for a first down.",
        "",
    ]
    return "\n".join(lines)



def sha256_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--predictions", required=True, help="the predictions file, JSON Lines")
    ap.add_argument("--rows", required=True, help="the rows file the model was trained from")
    ap.add_argument("--out", required=True, help="folder for the JSON and Markdown results")
    ap.add_argument("--data", default=str(ROOT / "data"), help="folder holding the three input files")
    args = ap.parse_args(argv)
    published, components, pbp, _ = dr.load_inputs(args.data)
    table, _ = dr.play_table(published, components, pbp)
    results = score(table, dr.read_rows(args.rows), read_predictions(args.predictions))
    results = {
        "predictions file": Path(args.predictions).name,
        "predictions file SHA-256": sha256_of(args.predictions),
        "rows file": Path(args.rows).name,
        "rows file SHA-256": sha256_of(args.rows),
        **results,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(args.predictions).stem
    (out / f"{stem}_scores.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    text = markdown(results)
    (out / f"{stem}_scores.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
