"""Check nfl4th's numbers against what really happened in the 2025 NFL season.

nfl4th gives three kinds of number for a fourth down:

    the chance of making the first down if the team tries        first_down_prob
    the chance that a field goal attempt is good                 fg_make_prob
    the team's chance of winning the game after each action      go_wp, fg_wp, punt_wp

A forecast is calibrated when its numbers come true as often as they say. Of the tries that
nfl4th gave about a 30% chance, about 30 in every 100 should make the first down. Two checks
compare nfl4th's numbers with real results:

    success check   On the plays where the team tried, did it make the first down? On the
                    plays where it kicked, was the field goal good?
    win check       On every play, did the team with the ball win the game? The number
                    checked is nfl4th's win probability for the action the team took. The
                    other actions' numbers have no result, so no check can test them.

The plays are the training plays of 2025, chosen by the earlier study's rules: the fourth
downs whose best action has a win probability between 5% and 95%, that offer two or three
actions, and that have both success chances. check_reproduction() compares the counts with
that study's report and stops on any difference. No 2026 play is used: the published file
holds 2026 rows, and training_plays() drops them as soon as it reads the file. The 2026 plays
stay held out for evaluation.

All the fourth downs of one game share one final result, and plays from one game are alike.
So every 95% range redraws whole games, not plays.

The win probabilities come from nfl4th's published file, the source of the earlier study's
answer key. The two success chances come from running nfl4th release 1.0.7, because the
published file does not hold them.
"""

import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path

SEASON = 2025
LIVE_LOW, LIVE_HIGH = 5.0, 95.0  # best action's win probability, in percent
CLOSE_BELOW, CLEAR_FROM = 2.0, 5.0  # gap between the two best actions, in points
TRY, FIELD_GOAL, PUNT = "try_for_first_down", "field_goal", "punt"
ACTIONS = (TRY, FIELD_GOAL, PUNT)
WP_COLUMN = {TRY: "go_wp", FIELD_GOAL: "fg_wp", PUNT: "punt_wp"}
OK_PATTERNS = {(True, True, False), (True, True, True)}  # try and kick, or all three
KEYS = ["game_id", "play_id"]

# The earlier study's report of its 2025 training plays (ml_baseline_scores.md, commit aab8729
# of the paper's repository). check_reproduction() must match every number.
EXPECTED = {
    "training plays": 3355,
    "games": 285,
    "best action try_for_first_down": 1351,
    "best action field_goal": 787,
    "best action punt": 1217,
    "close": 1780,
    "between": 1162,
    "clear": 413,
}

# The SHA-256 fingerprints of the three files the earlier study used.
EXPECTED_SHA256 = {
    "pbp2025.parquet": "c6ecedd6d678cc37ed316b23ef84ee1ec6abb69c514bb11868a7ebd5a367df29",
    "pre_computed_go_boost.rds": "4a02935d3858ba33cb11667e9e53dee1c3a3a010dc41396f9a04c4d46dbe6c0f",
    "components_2025.csv": "c7739a98f521f3c6dd4fd324470cf20214196d096bcb267694f7d106f402ee30",
}

PBP_COLUMNS = [
    "game_id",
    "play_id",
    "down",
    "play_type",
    "fourth_down_converted",
    "fourth_down_failed",
    "touchdown",
    "td_team",
    "field_goal_result",
    "posteam",
    "home_team",
    "away_team",
    "home_score",
    "away_score",
    "result",
]

BIN_EDGES = tuple(round(i / 10, 1) for i in range(11))  # 0.0, 0.1, ..., 1.0
N_BOOT = 10_000
SEED = 20261212  # seeds the redrawing of games only

# write.csv keeps only 15 significant digits, which could move a play across a line, so each
# number is written with 17, enough to read back the exact stored value.
R_FUNCTION = (
    "function(p, o) { "
    "x <- as.data.frame(readRDS(p)); "
    "n <- vapply(x, is.numeric, TRUE); "
    "x[n] <- lapply(x[n], function(v) ifelse(is.na(v), NA, sprintf('%.17g', v))); "
    "write.csv(x, o, row.names = FALSE) }"
)
R_TO_CSV = "a <- commandArgs(TRUE); (" + R_FUNCTION + ")(a[1], a[2])"


# ---------------------------------------------------------------- files


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_files(folder, expected=EXPECTED_SHA256):
    """Return each file's path; stop if a file is missing or its fingerprint differs."""
    folder = Path(folder)
    problems, paths = [], {}
    for name, want in expected.items():
        path = folder / name
        if not path.is_file():
            problems.append(f"{name}: missing from {folder}")
            continue
        got = sha256_of(path)
        if got != want:
            problems.append(f"{name}: SHA-256 {got}, expected {want}")
        paths[name] = path
    if problems:
        raise ValueError("Input files do not match:\n" + "\n".join(problems))
    return paths


def read_published(path):
    """Read nfl4th's published file, which is in R's own format, without installing anything.

    Tries R's Rscript program first, then the rpy2 package. Returns the table and the name
    of the reader used. If neither is present, it stops: ask Joseph before any install.
    """
    import pandas as pd

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "published.csv"
        rscript = shutil.which("Rscript")
        if rscript:
            done = subprocess.run(
                [rscript, "-e", R_TO_CSV, str(path), str(out)],
                capture_output=True,
                text=True,
            )
            if done.returncode != 0:
                raise RuntimeError(f"R could not read {path}:\n{done.stderr.strip()}")
            return pd.read_csv(out), "Rscript"
        try:
            import rpy2.robjects as ro
        except ImportError:
            raise RuntimeError(
                "Neither R's Rscript program nor the rpy2 package is on this machine. "
                "Install nothing: ask Joseph first."
            ) from None
        ro.r(R_FUNCTION)(str(path), str(out))
        return pd.read_csv(out), "rpy2"


# ---------------------------------------------------------------- the plays


def coach_action(play_type):
    """The action the team took, or None when the play-by-play records none."""
    return {"pass": TRY, "run": TRY, "field_goal": FIELD_GOAL, "punt": PUNT}.get(
        play_type
    )


def classify(w):
    """The earlier study's rule. w holds win probabilities in percent, one row per play,
    columns try, field goal, punt; a missing value means the action is not offered."""
    import numpy as np

    have = ~np.isnan(w)
    filled = np.where(have, w, -np.inf)
    srt = np.sort(filled, axis=1)[:, ::-1]
    with np.errstate(invalid="ignore"):
        best, gap = srt[:, 0], srt[:, 0] - srt[:, 1]
    return {
        "pick": filled.argmax(axis=1),
        "live": (best >= LIVE_LOW) & (best <= LIVE_HIGH),
        "kind": np.select(
            [gap < CLOSE_BELOW, gap >= CLEAR_FROM], ["close", "clear"], "between"
        ),
        "pattern": [tuple(bool(v) for v in row) for row in have],
    }


def training_plays(published, components, pbp, season=SEASON):
    """The training plays of one season, with nfl4th's numbers and what happened."""
    import numpy as np

    pub = published[published.game_id.astype(str).str[:4] == str(season)].copy()
    pub["play_id"] = pub.play_id.astype(int)
    comp = components[KEYS + ["first_down_prob", "fg_make_prob"]].copy()
    comp["play_id"] = comp.play_id.astype(int)
    m = pub.merge(comp, on=KEYS, how="left", validate="1:1")

    c = classify(m[[WP_COLUMN[a] for a in ACTIONS]].to_numpy(dtype=float) * 100)
    ok = np.array([p in OK_PATTERNS for p in c["pattern"]], dtype=bool)
    has = (m.first_down_prob.notna() & m.fg_make_prob.notna()).to_numpy()
    keep = c["live"] & ok & has
    counts = {
        f"published {season} plays": len(m),
        "not nearly decided": int(c["live"].sum()),
        "and offering two or three actions": int((c["live"] & ok).sum()),
        "and with both success chances (training plays)": int(keep.sum()),
    }

    sel = m[keep].copy()
    sel["kind"] = c["kind"][keep]
    sel["best_action"] = [ACTIONS[i] for i in c["pick"][keep]]
    p = pbp[PBP_COLUMNS].copy()
    p["play_id"] = p.play_id.astype(int)
    sel = sel.merge(p, on=KEYS, how="left", validate="1:1")
    if sel.down.isna().any() or (sel.down != 4).any():
        raise ValueError("a training play is missing from the play-by-play or is not a fourth down")
    if (sel.result != sel.home_score - sel.away_score).any():
        raise ValueError("the play-by-play's result differs from its final scores")
    sel["action_taken"] = [coach_action(t) for t in sel.play_type]
    return sel.reset_index(drop=True), counts


def reproduction_counts(plays):
    out = {"training plays": len(plays), "games": int(plays.game_id.nunique())}
    for a in ACTIONS:
        out[f"best action {a}"] = int((plays.best_action == a).sum())
    for k in ("close", "between", "clear"):
        out[k] = int((plays.kind == k).sum())
    return out


def check_reproduction(plays, expected=EXPECTED):
    got = reproduction_counts(plays)
    wrong = {k: (got.get(k), v) for k, v in expected.items() if got.get(k) != v}
    if wrong:
        lines = [f"{k}: {g} here, {v} in the earlier study" for k, (g, v) in wrong.items()]
        raise ValueError("The training plays differ from the earlier study's:\n" + "\n".join(lines))
    return got


# ---------------------------------------------------------------- what happened


def team_result(posteam, home_team, away_team, home_score, away_score):
    """1 if the team with the ball won the game, 0 if it lost, 0.5 for a tie."""
    if posteam == home_team:
        own, other = home_score, away_score
    elif posteam == away_team:
        own, other = away_score, home_score
    else:
        raise ValueError(f"team {posteam!r} is neither {home_team!r} nor {away_team!r}")
    return 1.0 if own > other else 0.0 if own < other else 0.5


def _rows(plays, predicted, outcome):
    import pandas as pd

    return pd.DataFrame(
        {
            "game_id": plays.game_id.to_numpy(),
            "play_id": plays.play_id.to_numpy(),
            "kind": plays.kind.to_numpy(),
            "action_taken": plays.action_taken.to_numpy(),
            "predicted": [float(v) for v in predicted],
            "outcome": [float(v) for v in outcome],
        }
    )


def first_down_rows(plays):
    """The tries: nfl4th's chance of making the first down, and whether the team made it.

    A touchdown by the team with the ball counts as made, whatever the conversion columns say,
    so that a scoring try can never drop out of the check.
    """
    t = plays[plays.action_taken == TRY]
    own_td = ((t.touchdown == 1) & (t.td_team == t.posteam)).to_numpy()
    made = (t.fourth_down_converted == 1).to_numpy() | own_td
    failed = (t.fourth_down_failed == 1).to_numpy() & ~made
    known = made | failed
    rows = _rows(t[known], t.first_down_prob[known], made[known])
    counts = {
        "tries": len(t),
        "with a recorded result": int(known.sum()),
        "of which touchdowns by the team with the ball": int(own_td.sum()),
        "touchdowns not marked as converted": int((own_td & (t.fourth_down_converted != 1).to_numpy()).sum()),
        "without one": int((~known).sum()),
    }
    return rows, counts


def field_goal_rows(plays):
    """The kicks: nfl4th's chance that the field goal is good, and whether it was."""
    k = plays[plays.action_taken == FIELD_GOAL]
    res = k.field_goal_result
    known = res.isin(["made", "missed", "blocked"]).to_numpy()
    rows = _rows(k[known], k.fg_make_prob[known], (res == "made").to_numpy()[known])
    counts = {
        "field goal attempts": len(k),
        "with a recorded result": int(known.sum()),
        "without one": int((~known).sum()),
    }
    return rows, counts


def win_rows(plays):
    """Every play with a recorded action: nfl4th's win probability for that action, and
    whether the team with the ball won (a tie counts as half a win)."""
    import math

    taken = plays[plays.action_taken.notna()]
    pred = [float(r[WP_COLUMN[r.action_taken]]) for _, r in taken.iterrows()]
    offered = [not math.isnan(v) for v in pred]
    t = taken[offered]
    outcome = [
        team_result(r.posteam, r.home_team, r.away_team, r.home_score, r.away_score)
        for _, r in t.iterrows()
    ]
    rows = _rows(t, [v for v, o in zip(pred, offered) if o], outcome)
    counts = {
        "plays": len(plays),
        "with a recorded action": len(taken),
        "without one (no play, or another play type)": len(plays) - len(taken),
        "action taken but not offered by nfl4th": len(taken) - len(t),
        "checked": len(t),
        "of which ties": int(sum(o == 0.5 for o in outcome)),
    }
    return rows, counts


# ---------------------------------------------------------------- calibration


def bin_index(predicted, edges=BIN_EDGES):
    """Bin i holds the numbers from edges[i] up to edges[i + 1]; the last bin includes 1.0."""
    import numpy as np

    i = np.searchsorted(np.asarray(edges), np.asarray(predicted, dtype=float), side="right") - 1
    return np.clip(i, 0, len(edges) - 2)


def game_weights(n_games, n_boot=N_BOOT, seed=SEED):
    """How often each game is drawn in each redraw of whole games, with replacement."""
    import numpy as np

    rng = np.random.default_rng(seed)
    return rng.multinomial(n_games, [1.0 / n_games] * n_games, size=n_boot)


def _sums(rows, edges):
    """Per game and bin: plays, outcomes and numbers added up."""
    import numpy as np

    games, g = np.unique(rows.game_id.to_numpy(), return_inverse=True)
    b = bin_index(rows.predicted, edges)
    shape = (len(games), len(edges) - 1)
    n, o, p = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    np.add.at(n, (g, b), 1.0)
    np.add.at(o, (g, b), rows.outcome.to_numpy(dtype=float))
    np.add.at(p, (g, b), rows.predicted.to_numpy(dtype=float))
    return n, o, p


def calibrate(rows, edges=BIN_EDGES, n_boot=N_BOOT, seed=SEED):
    """The calibration of one set of numbers against what happened.

    Each bin gets: plays, games, nfl4th's mean number, the share that came true, the
    difference (came true minus nfl4th's number) and that difference's 95% range when
    whole games are redrawn. The summary adds the same for all plays together, the
    calibration error (each bin's difference without its sign, weighted by its plays) and
    the Brier score (the mean squared distance between number and result).
    """
    import numpy as np

    if len(rows) == 0:
        raise ValueError("no plays to check")
    n, o, p = _sums(rows, edges)
    w = game_weights(n.shape[0], n_boot, seed)
    bn, bo, bp = w @ n, w @ o, w @ p
    bins = []
    for j in range(n.shape[1]):
        plays = n[:, j].sum()
        if plays == 0:
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            diff = bo[:, j] / bn[:, j] - bp[:, j] / bn[:, j]
        lo, hi = np.nanpercentile(diff, [2.5, 97.5])
        bins.append(
            {
                "from": edges[j],
                "to": edges[j + 1],
                "plays": int(plays),
                "games": int((n[:, j] > 0).sum()),
                "nfl4th said": p[:, j].sum() / plays,
                "came true": o[:, j].sum() / plays,
                "difference": o[:, j].sum() / plays - p[:, j].sum() / plays,
                "range low": float(lo),
                "range high": float(hi),
            }
        )
    total = n.sum()
    diff_all = bo.sum(axis=1) / bn.sum(axis=1) - bp.sum(axis=1) / bn.sum(axis=1)
    lo, hi = np.percentile(diff_all, [2.5, 97.5])
    pred = rows.predicted.to_numpy(dtype=float)
    out = rows.outcome.to_numpy(dtype=float)
    summary = {
        "plays": int(total),
        "games": int(n.shape[0]),
        "nfl4th said": p.sum() / total,
        "came true": o.sum() / total,
        "difference": o.sum() / total - p.sum() / total,
        "range low": float(lo),
        "range high": float(hi),
        "calibration error": sum(b["plays"] * abs(b["difference"]) for b in bins) / total,
        "Brier score": float(np.mean((pred - out) ** 2)),
    }
    return summary, bins


def run_checks(plays, n_boot=N_BOOT, seed=SEED):
    fd, fd_counts = first_down_rows(plays)
    fg, fg_counts = field_goal_rows(plays)
    win, win_counts = win_rows(plays)
    checks = {}
    for k, (name, rows, counts) in enumerate(
        [
            ("first down", fd, fd_counts),
            ("field goal", fg, fg_counts),
            ("win", win, win_counts),
        ]
    ):
        summary, bins = calibrate(rows, n_boot=n_boot, seed=seed + k)
        checks[name] = {"rows": rows, "counts": counts, "summary": summary, "bins": bins}
    by_action = {}
    for k, a in enumerate(ACTIONS):
        sub = win[win.action_taken == a]
        if len(sub):
            by_action[a] = calibrate(sub, n_boot=n_boot, seed=seed + 10 + k)[0]
    checks["win"]["by action"] = by_action
    return checks


# ---------------------------------------------------------------- the report


def _pct(x):
    return f"{100 * x:.1f}%"


def _pp(x):
    return f"{100 * x:+.1f}"


def markdown_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


SUMMARY_HEADER = [
    "Plays",
    "Games",
    "nfl4th said (mean)",
    "Came true",
    "Came true minus nfl4th, points",
    "95% range of that difference",
    "Calibration error, points",
    "Brier score",
]
BIN_HEADER = [
    "nfl4th's number",
    "Plays",
    "Games",
    "nfl4th said (mean)",
    "Came true",
    "Came true minus nfl4th, points",
    "95% range of that difference",
]


def _summary_row(s):
    return [
        f"{s['plays']:,}",
        f"{s['games']:,}",
        _pct(s["nfl4th said"]),
        _pct(s["came true"]),
        _pp(s["difference"]),
        f"{_pp(s['range low'])} to {_pp(s['range high'])}",
        f"{100 * s['calibration error']:.1f}",
        f"{s['Brier score']:.3f}",
    ]


def _bin_rows(bins):
    return [
        [
            f"{_pct(b['from'])} to {_pct(b['to'])}",
            f"{b['plays']:,}",
            f"{b['games']:,}",
            _pct(b["nfl4th said"]),
            _pct(b["came true"]),
            _pp(b["difference"]),
            f"{_pp(b['range low'])} to {_pp(b['range high'])}",
        ]
        for b in bins
    ]


TITLES = {
    "first down": "Success check: the chance of making the first down, on the tries",
    "field goal": "Success check: the chance that the field goal is good, on the kicks",
    "win": "Win check: the win probability of the action taken, against the game's result",
}


def report(checks, counts, reproduced, run):
    """The results as Markdown. run holds the run's record: date, time, memory, rate, cost."""
    out = [
        f"# nfl4th against what happened in {SEASON}",
        "",
        f"Run on {run['started_utc']} UTC. No {SEASON + 1} play was used: the published "
        f"file's {SEASON + 1} rows were dropped as soon as it was read.",
        "",
        "A number is calibrated when it comes true as often as it says. Each table compares "
        "nfl4th's number with the share of plays where it came true. A difference of +2.0 "
        "points means the event happened 2 points more often than nfl4th said. Each 95% range "
        f"redraws whole games {N_BOOT:,} times. The calibration error weights each bin's "
        "difference, without its sign, by the bin's plays. The Brier score is the mean squared "
        "distance between nfl4th's number and the result (0 or 1); lower is better.",
        "",
        "## The plays",
        "",
        markdown_table(["Step", "Plays"], [[k, f"{v:,}"] for k, v in counts.items()]),
        "",
        "These match the earlier study's training plays: "
        + ", ".join(f"{k} {v:,}" for k, v in reproduced.items())
        + ".",
    ]
    for name in ("first down", "field goal", "win"):
        c = checks[name]
        out += [
            "",
            f"## {TITLES[name]}",
            "",
            markdown_table(["Count", "Plays"], [[k, f"{v:,}"] for k, v in c["counts"].items()]),
            "",
            markdown_table(SUMMARY_HEADER, [_summary_row(c["summary"])]),
            "",
            markdown_table(BIN_HEADER, _bin_rows(c["bins"])),
        ]
        if name == "win":
            out += [
                "",
                "By the action taken:",
                "",
                markdown_table(
                    ["Action taken"] + SUMMARY_HEADER,
                    [[a] + _summary_row(s) for a, s in c["by action"].items()],
                ),
            ]
    out += [
        "",
        "## The run",
        "",
        markdown_table(["Item", "Value"], [[k, v] for k, v in run.items()]),
        "",
    ]
    return "\n".join(out)
