"""Turn the 2025 training plays into rows for a decision model, in Condition B's words.

A row is one fourth down: the game state as Condition B's prompt states it (the game situation
and the two success chances), the actions the play offers, and nfl4th's best action among them,
the gold answer. A row holds no win probability and no other field from which the gold answer
can be read.

The plays are the 3,355 training plays of 2025 from 285 games, chosen by
calibration/nfl4th_calibration.py (training_plays and check_reproduction). No 2026 play is used.

One generator, numpy's default_rng(SPLIT_SEED), draws everything random, in this order:

    1. the held-out games: 20% of the games, from the games sorted by name;
    2. the trial plays: 50 of the held-out plays, from those plays sorted by game and play;
    3. each play's train_order, a random order of its actions, one play at a time in the
       rows' order (sorted by game and play).

The split is by game, never by play, so no game has plays on both sides.
"""

import hashlib
import json
import math
from pathlib import Path

from calibration import nfl4th_calibration as cal

ACTIONS = cal.ACTIONS
TRY, FIELD_GOAL, PUNT = cal.TRY, cal.FIELD_GOAL, cal.PUNT
KEYS = cal.KEYS

SPLIT_SEED = 20261213
HELDOUT_SHARE = 0.2
TRIAL_PLAYS = 50
ROWS_NAME = "rows_2025_condB.jsonl"
SUMMARY_NAME = "rows_summary.json"
CONDITIONS = ("A", "B")  # the paper's Condition A (game state only) and Condition B
ROW_FIELDS = ("play_key", "game_id", "split", "trial", "state", "options", "gold", "train_order")

# The game situation, from the play-by-play file.
SITUATION_COLUMNS = ["qtr", "quarter_seconds_remaining", "ydstogo", "yardline_100", "score_differential"]

# The punt is offered only on plays more than 30 yards from the opponent's goal line. The
# earlier study's cases/build_cases.py holds no yard-line rule: it offers the punt when nfl4th's
# published file has a punt win probability (build_cases.py lines 287, 321 and 521, commit
# aab8729). The 30-yard rule is the one scripts/python/punt_rule_all.py (lines 45 to 52, same
# commit) checks against that file: a punt estimate at 31 or more yards out, none at 30 or fewer.
PUNT_FROM_YARDLINE = 31  # yardline_100 counts the yards to the opponent's goal line

# The actions' descriptions, word for word from the earlier study's prompt draft
# football_prompt_draft_2026-11-07.txt (lines 5 to 7, commit aab8729); the punt's is also
# build_cases.py's PUNT_ACTION_LINE (line 119).
DESCRIPTIONS = {
    TRY: "run or pass to gain the yards needed for a first down.",
    FIELD_GOAL: "attempt a field goal.",
    PUNT: "kick the ball to the other team.",
}

# Condition B's game situation block and estimates block, without the instructions about the
# reply. The lines are the prompt draft's BASE section (lines 9 to 14) and COMPONENTS section
# (lines 19 to 22), with the slots build_cases.py puts in place of the example numbers
# (BASE_SLOTS and COMPONENTS_SLOTS, lines 94 to 113, commit aab8729). In the rendered prompt
# one blank line separates the two blocks. Condition A (the earlier study's "none" condition)
# shows the game situation block alone: the prompt draft's NONE section is empty.
SITUATION_BLOCK = (
    "Game situation:\n"
    "- Quarter: {quarter}\n"
    "- Time left in the quarter: {time_left}\n"
    "- Down and distance: 4th and {ydstogo}\n"
    "- Field position: {field_position}\n"
    "- Score: {score}"
)
ESTIMATES_BLOCK = (
    "Estimates from a statistical model:\n"
    "- Chance of making the first down: {first_down_pct}%\n"
    "- Chance the field goal is good: {field_goal_pct}%"
)
STATE_TEMPLATE = SITUATION_BLOCK + "\n\n" + ESTIMATES_BLOCK  # Condition B
STATE_TEMPLATES = {"A": SITUATION_BLOCK, "B": STATE_TEMPLATE}


def rows_name(condition="B"):
    return f"rows_2025_cond{condition}.jsonl"


def summary_name(condition="B"):
    """Batch 1's Condition B summary keeps its name; another condition's names its condition."""
    return SUMMARY_NAME if condition == "B" else f"rows_summary_cond{condition}.json"


# ---------------------------------------------------------------- Condition B's wording

# fmt_time, fmt_field_position, fmt_score and pct0 are copied unchanged from the earlier
# study's cases/build_cases.py (lines 158 to 184, commit aab8729).


def fmt_time(seconds):
    m, s = divmod(int(seconds), 60)
    return f"{m}:{s:02d}"


def fmt_field_position(yardline_100):
    """yardline_100 counts the yards to the opponent's goal line."""
    y = int(yardline_100)
    if not 1 <= y <= 99:
        raise ValueError(f"yardline_100 out of range: {yardline_100}")
    if y < 50:
        return f"opponent's {y}-yard line"
    if y == 50:
        return "50-yard line"
    return f"own {100 - y}-yard line"


def fmt_score(score_differential):
    d = int(score_differential)
    if d == 0:
        return "tied"
    n = abs(d)
    return f"your team {'leads' if d > 0 else 'trails'} by {n} {'point' if n == 1 else 'points'}"


def pct0(p):
    return f"{100 * p:.0f}"


def render_state(quarter, quarter_seconds, ydstogo, yardline_100, score_differential,
                 first_down_prob, fg_make_prob, condition="B"):
    """The game state as the condition's prompt states it, with the same checks as
    build_cases.render_prompts (lines 207 to 212): quarters 1 to 4 only, both chances finite.
    Condition A checks the chances too, so that both conditions keep the same plays."""
    if condition not in CONDITIONS:
        raise ValueError(f"condition {condition!r} is not one of {CONDITIONS}")
    if quarter not in (1, 2, 3, 4):
        raise ValueError(f"quarter {quarter} is not 1 to 4")
    if not all(math.isfinite(x) for x in (first_down_prob, fg_make_prob)):
        raise ValueError(f"a success chance is missing or not finite: {first_down_prob}, {fg_make_prob}")
    return STATE_TEMPLATES[condition].format(
        quarter=quarter,
        time_left=fmt_time(quarter_seconds),
        ydstogo=int(ydstogo),
        field_position=fmt_field_position(yardline_100),
        score=fmt_score(score_differential),
        first_down_pct=pct0(first_down_prob),
        field_goal_pct=pct0(fg_make_prob),
    )


# ---------------------------------------------------------------- the plays


def load_inputs(data_dir):
    """The three input files, after their fingerprint check: (published, components, pbp, reader)."""
    import pandas as pd

    paths = cal.check_files(data_dir)
    published, reader = cal.read_published(paths["pre_computed_go_boost.rds"])
    components = cal._read_exact(paths["components_2025.csv"])  # exact decimals, any pandas
    columns = list(dict.fromkeys(cal.PBP_COLUMNS + SITUATION_COLUMNS))
    pbp = pd.read_parquet(paths["pbp2025.parquet"], columns=columns)
    return published, components, pbp, reader


def play_key(game_id, play_id):
    return f"{game_id}:{int(play_id)}"


def offered_by_rule(yardline_100):
    """The offered actions under the 30-yard punt rule."""
    return list(ACTIONS) if int(yardline_100) >= PUNT_FROM_YARDLINE else [TRY, FIELD_GOAL]


def play_table(published, components, pbp, expected=cal.EXPECTED):
    """The training plays with their game situation, offered actions and gold answer.

    Returns (table, info). table has one row per play, sorted by game and play, with the
    published win probabilities (for scoring only; they never enter a row), the kind of play,
    the coach's action, the situation columns, "play_key", "options" and "gold". info holds
    the selection counts, the reproduction counts and the punt rule's disagreements.

    expected=None skips check_reproduction, for made-up plays. A play whose punt the 30-yard
    rule and the published file disagree on stops the run, because its gold answer is then not
    nfl4th's best action among the offered ones.
    """
    import numpy as np

    plays, counts = cal.training_plays(published, components, pbp)
    reproduced = cal.check_reproduction(plays, expected) if expected else cal.reproduction_counts(plays)

    s = pbp[KEYS + SITUATION_COLUMNS].copy()
    s["play_id"] = s.play_id.astype(int)
    t = plays.merge(s, on=KEYS, how="left", validate="1:1")
    for col in SITUATION_COLUMNS:  # the same check as build_cases.attach_state (lines 431 to 435)
        if t[col].isna().any() or (t[col] != t[col].round()).any():
            raise ValueError(f"{col} is missing or not a whole number on a training play")
        t[col] = t[col].astype(int)

    c = components[KEYS + ["punt_wp"]].rename(columns={"punt_wp": "components_punt_wp"})
    c["play_id"] = c.play_id.astype(int)
    t = t.merge(c, on=KEYS, how="left", validate="1:1")

    rule = (t.yardline_100 >= PUNT_FROM_YARDLINE).to_numpy()
    disagree = {
        "published file": int((rule != t.punt_wp.notna().to_numpy()).sum()),
        "components file": int((rule != t.components_punt_wp.notna().to_numpy()).sum()),
    }
    if disagree["published file"]:
        raise ValueError(
            f"the 30-yard punt rule and the published file's punt win probability disagree on "
            f"{disagree['published file']} training plays"
        )

    t = t.sort_values(KEYS).reset_index(drop=True)
    t["play_key"] = [play_key(g, p) for g, p in zip(t.game_id, t.play_id)]
    t["options"] = [offered_by_rule(y) for y in t.yardline_100]
    gold = []
    for opts, row in zip(t.options, t.itertuples(index=False)):
        wp = {a: float(getattr(row, cal.WP_COLUMN[a])) for a in opts}
        if any(np.isnan(v) for v in wp.values()):
            raise ValueError(f"an offered action has no win probability: {row.game_id} {row.play_id}")
        gold.append(max(opts, key=wp.get))  # ties go to the first in ACTIONS, as argmax does
    t["gold"] = gold
    if (t.gold != t.best_action).any():
        raise ValueError("the gold answer differs from training_plays' best action")
    info = {"selection": counts, "reproduced": reproduced, "punt rule disagreements": disagree}
    return t, info


def win_probabilities(row):
    """{action: published win probability} for the offered actions of one table row."""
    return {a: float(row[cal.WP_COLUMN[a]]) for a in row["options"]}


# ---------------------------------------------------------------- the rows


def make_rows(table, seed=SPLIT_SEED, heldout_share=HELDOUT_SHARE, trial_plays=TRIAL_PLAYS, condition="B"):
    """One row per play, in the table's order (sorted by game and play). The random draws do not
    depend on the condition, so both conditions get the same split, trial plays and orders."""
    import numpy as np

    rng = np.random.default_rng(seed)
    games = sorted(set(table.game_id))
    held = set(rng.choice(games, size=round(heldout_share * len(games)), replace=False).tolist())
    is_held = [g in held for g in table.game_id]
    held_index = [i for i, h in enumerate(is_held) if h]
    if len(held_index) < trial_plays:
        raise ValueError(f"only {len(held_index)} held-out plays, need {trial_plays} for the trial")
    trial = {held_index[i] for i in rng.choice(len(held_index), size=trial_plays, replace=False).tolist()}

    rows = []
    for i, r in enumerate(table.to_dict("records")):
        rows.append(
            {
                "play_key": r["play_key"],
                "game_id": str(r["game_id"]),
                "split": "heldout" if is_held[i] else "train",
                "trial": i in trial,
                "state": render_state(
                    r["qtr"], r["quarter_seconds_remaining"], r["ydstogo"], r["yardline_100"],
                    r["score_differential"], float(r["first_down_prob"]), float(r["fg_make_prob"]),
                    condition,
                ),
                "options": [{"name": a, "description": DESCRIPTIONS[a]} for a in r["options"]],
                "gold": r["gold"],
                "train_order": [str(a) for a in rng.permutation(r["options"]).tolist()],
            }
        )
    check_rows(rows, trial_plays, condition)
    return rows


def check_rows(rows, trial_plays=TRIAL_PLAYS, condition="B"):
    """Stop if a row breaks the shared format or could give the gold answer away."""
    split_of_game = {}
    for r in rows:
        if tuple(r) != ROW_FIELDS:
            raise ValueError(f"{r.get('play_key')}: fields {tuple(r)}, expected {ROW_FIELDS}")
        names = [o["name"] for o in r["options"]]
        if names not in (list(ACTIONS), list(ACTIONS[:2])):
            raise ValueError(f"{r['play_key']}: options {names}")
        if r["gold"] not in names or sorted(r["train_order"]) != sorted(names):
            raise ValueError(f"{r['play_key']}: gold or train_order is not among the options")
        if split_of_game.setdefault(r["game_id"], r["split"]) != r["split"]:
            raise ValueError(f"game {r['game_id']} has plays on both sides of the split")
        if r["trial"] and r["split"] != "heldout":
            raise ValueError(f"{r['play_key']}: a trial play is not held out")
        if any(isinstance(v, (int, float)) and not isinstance(v, bool) for v in r.values()):
            raise ValueError(f"{r['play_key']}: a row holds a number")
        if "win" in r["state"].lower():
            raise ValueError(f"{r['play_key']}: the state mentions winning")
        if condition == "A" and ("%" in r["state"] or "Estimates" in r["state"]):
            raise ValueError(f"{r['play_key']}: a Condition A state shows an estimate")
    if sum(r["trial"] for r in rows) != trial_plays:
        raise ValueError(f"{sum(r['trial'] for r in rows)} trial plays, expected {trial_plays}")


def rows_text(rows):
    """The rows file's text: JSON Lines, one row per line, UTF-8 without escapes."""
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def write_rows(rows, path):
    """Write the rows file and return its SHA-256."""
    data = rows_text(rows).encode("utf-8")
    Path(path).write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def read_rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def summarize(rows, info, rows_sha256, seed=SPLIT_SEED, condition="B"):
    """What the rows summary holds."""
    from collections import Counter

    out = {
        "condition": condition,
        "rows file": rows_name(condition),
        "rows file SHA-256": rows_sha256,
        "seed": seed,
        "held-out share of games": HELDOUT_SHARE,
        "plays": {},
        "games": {},
        "gold answers": {},
    }
    groups = {
        "train": [r for r in rows if r["split"] == "train"],
        "heldout": [r for r in rows if r["split"] == "heldout"],
        "trial": [r for r in rows if r["trial"]],
        "all": rows,
    }
    for name, rs in groups.items():
        out["plays"][name] = len(rs)
        out["games"][name] = len({r["game_id"] for r in rs})
        gold = Counter(r["gold"] for r in rs)
        out["gold answers"][name] = {a: gold.get(a, 0) for a in ACTIONS}
    n_opts = Counter(len(r["options"]) for r in rows)
    out["plays with 2 options"] = n_opts.get(2, 0)
    out["plays with 3 options"] = n_opts.get(3, 0)
    out["punt rule"] = (
        f"the punt is offered when the play is {PUNT_FROM_YARDLINE} or more yards from the "
        "opponent's goal line"
    )
    out["punt rule disagreements"] = info["punt rule disagreements"]
    out["training plays"] = info["reproduced"]
    out["selection"] = info["selection"]
    return out
