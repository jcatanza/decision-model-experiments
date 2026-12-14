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

The win check also runs on the seasons 2014 to 2024 (win_check() and season_checks()). Those
seasons have no success chances, so their plays need only be not nearly decided and offer two
or three actions, and the success check cannot run on them. compare_with_earlier_study()
compares their counts with the earlier study's, and compare_with_games() compares each game's
final score in the play-by-play with the schedule file games.csv. calibration/run_local.py runs
either kind of check on the laptop.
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

# The held-out test set: no play from this season on is read or used.
HELD_OUT_SEASON = 2026
EARLIER_SEASONS = tuple(range(2014, 2025))

# The earlier study's counts for 2014 to 2024 (results/rules_evidence.md, commit aab8729 of the
# paper's repository): fourth downs in the published file, plays counted (not nearly decided,
# try and field goal offered) and their games. Its rule is ours without the success chances.
EARLIER_STUDY_COUNTS = {
    2014: (4086, 3171, 267),
    2015: (4127, 3292, 267),
    2016: (4021, 3269, 267),
    2017: (4180, 3312, 267),
    2018: (3914, 3108, 267),
    2019: (3995, 3099, 266),
    2020: (3782, 2925, 269),
    2021: (4182, 3242, 285),
    2022: (4239, 3428, 284),
    2023: (4425, 3531, 285),
    2024: (4234, 3397, 285),
}

# The fingerprints of the files the 2014 to 2024 check read, recorded on 14 December 2026. The
# earlier study recorded none for them. The published file's fingerprint is in EXPECTED_SHA256.
EARLIER_SHA256 = {
    "games.csv": "3faff45b05c85f89041dbfcbb3eac541dc1825257d95f089768d7f3baa1b5a7c",
    "play_by_play_2014.parquet": "54c01408d8f0ff9e013a4ea51428b91d610101f72545d082e932f5710e2fb4f7",
    "play_by_play_2015.parquet": "01b5ae7d06633a2e66b418404461a3d4ff055ad2f3a87d453cebcc8d3fda7ed9",
    "play_by_play_2016.parquet": "95eba04e2145e3c1c8ca502f2a3a76cfb0a5990680c3fb480f02a74a45f54a3b",
    "play_by_play_2017.parquet": "84eacd963c1fdd45965f6222c62e9329a7f3412f029d92c1ac5e34a1bb4d3710",
    "play_by_play_2018.parquet": "2e6f2dce7c7ebd46e985cabe0c17eb72b39a77f98cb4478409294f50b5820150",
    "play_by_play_2019.parquet": "60c3067017db2d28a78f66a79b657268be8578d9a5288e6a827efdcd7fe42540",
    "play_by_play_2020.parquet": "8889f5d8782b5c5dce3c3644acdc0322b228a7e9cb13fa36cbac250e260e9f60",
    "play_by_play_2021.parquet": "333ad34378e5339d5172717cc83378e908daf02c8699416ab3e17c2ec10f78d8",
    "play_by_play_2022.parquet": "931121d8897779d7944e2a293e92ed8799c8e5cceef84096ac42339003fedc09",
    "play_by_play_2023.parquet": "bd3484731408def6b0ec93225bba2bd7b2c65769ca707a2b9444d891abdc6776",
    "play_by_play_2024.parquet": "3fd2896bc0b911b615142d2f1fabae54a4bbba5ab7b73b28187b118ef8af6a3b",
}
GAMES_COLUMNS = ["game_id", "season", "home_team", "away_team", "home_score", "away_score"]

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
# A group of plays from fewer games than this gets no 95% range: redrawing so few games does
# not give a reliable range, and one game gives a range with two equal ends.
MIN_GAMES = 5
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


def check_paths(paths, expected):
    """Like check_files(), for files in several folders: paths maps each file's name to its path.

    Returns each file's SHA-256. Stops if a file is missing, has no recorded fingerprint, or
    has a fingerprint that differs from the recorded one.
    """
    problems, got = [], {}
    for name, path in paths.items():
        if name not in expected:
            problems.append(f"{name}: no recorded fingerprint")
        elif not Path(path).is_file():
            problems.append(f"{name}: missing at {path}")
        else:
            got[name] = sha256_of(path)
            if got[name] != expected[name]:
                problems.append(f"{name}: SHA-256 {got[name]}, expected {expected[name]}")
    if problems:
        raise ValueError("Input files do not match:\n" + "\n".join(problems))
    return got


def _read_exact(path):
    """Read a CSV file, parsing every decimal number exactly.

    pandas before 3.0 reads a 17-digit number up to one unit in the last place off: with pandas
    2.3.2, 90,903 values of the published file came out 2.2e-16 or less away from the number R
    stored. Python's float() is exact, so the decimal columns are parsed again with it.
    """
    import math

    import pandas as pd

    table = pd.read_csv(path)
    text = pd.read_csv(path, dtype=str)
    for c in table.columns:
        if table[c].dtype.kind == "f":
            table[c] = [float(v) if isinstance(v, str) else math.nan for v in text[c]]
    return table


def read_published(path):
    """Read nfl4th's published file, which is in R's own format, without installing anything.

    Tries R's Rscript program first, then the rpy2 package. Returns the table and the name
    of the reader used. If neither is present, it stops: ask Joseph before any install.
    """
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
            return _read_exact(out), "Rscript"
        try:
            import rpy2.robjects as ro
        except ImportError:
            raise RuntimeError(
                "Neither R's Rscript program nor the rpy2 package is on this machine. "
                "Install nothing: ask Joseph first."
            ) from None
        ro.r(R_FUNCTION)(str(path), str(out))
        return _read_exact(out), "rpy2"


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


def drop_held_out(table):
    """Drop every row of the held-out season and later, judged by the season in game_id.

    Call it as soon as a table that may hold such rows is read: the published file and
    games.csv both hold 2026 rows.
    """
    season = table.game_id.astype(str).str[:4].astype(int)
    return table[season < HELD_OUT_SEASON].reset_index(drop=True)


def training_plays(published, components, pbp, season=SEASON):
    """The training plays of one season, with nfl4th's numbers and what happened.

    components is None for a season with no success chances (2014 to 2024). Its plays then
    need only be not nearly decided and offer two or three actions. Both success chances are
    left empty, so only win_check() can run on them; run_checks() refuses them.
    """
    import numpy as np

    if int(season) >= HELD_OUT_SEASON:
        raise ValueError(f"{season} is held out: no play from {HELD_OUT_SEASON} on may be used")
    pub = published[published.game_id.astype(str).str[:4] == str(season)].copy()
    pub["play_id"] = pub.play_id.astype(int)
    if components is None:
        m = pub.reset_index(drop=True).assign(first_down_prob=np.nan, fg_make_prob=np.nan)
    else:
        comp = components[KEYS + ["first_down_prob", "fg_make_prob"]].copy()
        comp["play_id"] = comp.play_id.astype(int)
        m = pub.merge(comp, on=KEYS, how="left", validate="1:1")

    c = classify(m[[WP_COLUMN[a] for a in ACTIONS]].to_numpy(dtype=float) * 100)
    ok = np.array([p in OK_PATTERNS for p in c["pattern"]], dtype=bool)
    if components is None:
        keep = c["live"] & ok
        counts = {
            f"published {season} plays": len(m),
            "not nearly decided": int(c["live"].sum()),
            "and offering two or three actions (selected plays)": int(keep.sum()),
        }
    else:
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


def compare_with_earlier_study(counts, plays, expected=EARLIER_STUDY_COUNTS):
    """Each season's counts beside the earlier study's. It reports differences; it never stops.

    counts and plays map a season to training_plays()'s two results. Returns one dict per
    season: published plays, selected plays and games, here and in the earlier study.
    """
    out = []
    for season in sorted(counts):
        mine = (
            counts[season][f"published {season} plays"],
            len(plays[season]),
            int(plays[season].game_id.nunique()),
        )
        theirs = expected.get(season)
        out.append({"season": season, "here": mine, "earlier study": theirs, "same": mine == theirs})
    return out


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


SCORE_COLUMNS = ["home_team", "away_team", "home_score", "away_score"]


def final_scores(plays):
    """One row per game: its teams and final score, as the play-by-play gives them.

    Stops if two plays of one game disagree, because every play of a game must share one result.
    """
    g = plays[["game_id"] + SCORE_COLUMNS].drop_duplicates()
    if g.game_id.duplicated().any():
        raise ValueError("two plays of one game give different teams or final scores")
    return g.sort_values("game_id").reset_index(drop=True)


# The play-by-play files name each team by its current abbreviation in every season, while
# games.csv keeps the abbreviation of the season. Three teams moved between 2014 and 2024.
MOVED_TEAMS = {"STL": "LA", "SD": "LAC", "OAK": "LV"}


def compare_with_games(plays, games):
    """Compare each game's teams and final score in the play-by-play with games.csv.

    A team counts as the same when games.csv gives a moved team's old abbreviation (MOVED_TEAMS).
    Returns counts and the games that still differ or are missing from games.csv. It reports
    differences and never changes a result. It stops only on a broken input: two plays of one
    game, or two rows of games.csv for one game, that disagree.
    """
    import numpy as np

    pbp = final_scores(plays)
    ref = games[["game_id"] + SCORE_COLUMNS].drop_duplicates()
    if ref.game_id.duplicated().any():
        raise ValueError("games.csv gives one game two different rows")
    m = pbp.merge(ref, on="game_id", how="left", suffixes=("", " in games.csv"), indicator=True)
    missing = (m["_merge"] == "left_only").to_numpy()
    score_differs = np.zeros(len(m), dtype=bool)
    for c in ("home_score", "away_score"):
        score_differs |= (m[c].astype(float) != m[f"{c} in games.csv"].astype(float)).to_numpy()
    old_name = np.zeros(len(m), dtype=bool)
    team_differs = np.zeros(len(m), dtype=bool)
    for c in ("home_team", "away_team"):
        theirs = m[f"{c} in games.csv"]
        old_name |= (m[c] != theirs).to_numpy() & theirs.isin(list(MOVED_TEAMS)).to_numpy()
        team_differs |= (m[c] != theirs.map(lambda t: MOVED_TEAMS.get(t, t))).to_numpy()
    found = ~missing
    counts = {
        "games": len(m),
        "missing from games.csv": int(missing.sum()),
        "with the same final score in both files": int((found & ~score_differs).sum()),
        "with a different final score": int((found & score_differs).sum()),
        "with a moved team's old abbreviation in games.csv": int((found & old_name).sum()),
        "with any other team difference": int((found & team_differs).sum()),
    }
    differs = missing | (found & (score_differs | team_differs))
    counts["differing in any other way, each game once"] = int(differs.sum())
    return counts, m[differs].drop(columns="_merge").reset_index(drop=True)


def not_offered(plays):
    """The plays whose recorded action has no win probability: nfl4th did not offer it."""
    import math

    taken = plays[plays.action_taken.notna()]
    gone = [math.isnan(float(r[WP_COLUMN[r.action_taken]])) for _, r in taken.iterrows()]
    return taken[gone][KEYS + ["play_type", "action_taken"]].reset_index(drop=True)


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
            share = bo[:, j] / bn[:, j]
            diff = share - bp[:, j] / bn[:, j]
        lo, hi = np.nanpercentile(diff, [2.5, 97.5])
        share_lo, share_hi = np.nanpercentile(share, [2.5, 97.5])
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
                "came true low": float(share_lo),
                "came true high": float(share_hi),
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


WIN_SEED_STEP = 2  # the win check's seed is SEED + 2, after the two success checks
ACTION_SEED_STEP = 10  # each action's seed is SEED + 10, + 11, + 12


def run_checks(plays, n_boot=N_BOOT, seed=SEED):
    if plays[["first_down_prob", "fg_make_prob"]].isna().any().any():
        raise ValueError("the success check needs both success chances on every play; use win_check()")
    checks = {}
    for k, (name, make) in enumerate([("first down", first_down_rows), ("field goal", field_goal_rows)]):
        rows, counts = make(plays)
        summary, bins = calibrate(rows, n_boot=n_boot, seed=seed + k)
        checks[name] = {"rows": rows, "counts": counts, "summary": summary, "bins": bins}
    checks["win"] = win_check(plays, n_boot=n_boot, seed=seed)
    return checks


def win_check(plays, n_boot=N_BOOT, seed=SEED):
    """The win check alone, all plays and by the action taken, with run_checks()'s seeds."""
    win, counts = win_rows(plays)
    summary, bins = calibrate(win, n_boot=n_boot, seed=seed + WIN_SEED_STEP)
    by_action = {}
    for k, a in enumerate(ACTIONS):
        sub = win[win.action_taken == a]
        if len(sub):
            s, b = calibrate(sub, n_boot=n_boot, seed=seed + ACTION_SEED_STEP + k)
            by_action[a] = {"summary": s, "bins": b}
    return {"rows": win, "counts": counts, "summary": summary, "bins": bins, "by action": by_action}


def season_checks(plays, n_boot=N_BOOT, seed=SEED):
    """The win check pooled over several seasons, and each season's own win check.

    plays maps a season to its selected plays. Game ids carry the season, so the pooled check
    redraws whole games across all the seasons. Each season uses the pooled check's seed.
    """
    import pandas as pd

    pooled = win_check(pd.concat([plays[s] for s in sorted(plays)], ignore_index=True), n_boot, seed)
    per_season = {}
    for s in sorted(plays):
        rows, counts = win_rows(plays[s])
        summary, bins = calibrate(rows, n_boot=n_boot, seed=seed + WIN_SEED_STEP)
        per_season[s] = {"counts": counts, "summary": summary, "bins": bins}
    return pooled, per_season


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


TOO_FEW = (
    f"A group of plays from fewer than {MIN_GAMES} games shows \"too few games\" instead of a "
    "range. A range from so few games is not reliable, and from one game it would have two "
    "equal ends."
)


def _range_cell(x):
    """The 95% range of a difference, or "too few games" when it comes from fewer than MIN_GAMES."""
    if x["games"] < MIN_GAMES:
        return "too few games"
    return f"{_pp(x['range low'])} to {_pp(x['range high'])}"


def _summary_row(s):
    return [
        f"{s['plays']:,}",
        f"{s['games']:,}",
        _pct(s["nfl4th said"]),
        _pct(s["came true"]),
        _pp(s["difference"]),
        _range_cell(s),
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
            _range_cell(b),
        ]
        for b in bins
    ]


TITLES = {
    "first down": "Success check: the chance of making the first down, on the tries",
    "field goal": "Success check: the chance that the field goal is good, on the kicks",
    "win": "Win check: the win probability of the action taken, against the game's result",
}


def report(checks, counts, reproduced, run, figures=None):
    """The results as Markdown. run holds the run's record: date, time, memory, rate, cost.
    figures, when given, maps "main" and "by action" to PNG files saved beside the report."""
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
        "distance between nfl4th's number and the result (0 or 1); lower is better. " + TOO_FEW,
        "",
        "## What we found",
        "",
    ]
    out += [f"- **{TITLES_SHORT[n]}.** {verdict(n, checks[n]['summary'])}" for n in TITLES_SHORT]
    if figures:
        out += ["", "## How to read the plots", ""] + [f"- {t}" for t in HOW_TO_READ]
        out += ["", f"![Calibration plots of the three checks]({Path(figures['main']).name})", ""]
        out += [f"![The win check by action]({Path(figures['by action']).name})"]
    out += [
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
                    [[a] + _summary_row(v["summary"]) for a, v in c["by action"].items()],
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


# ---------------------------------------------------------------- plots and the explanatory report

# The dataviz skill's reference palette: one series, so one hue, with recessive ink and grid.
COLORS = {
    "surface": "#ffffff",
    "ink": "#191919",
    "ink 2": "#666666",
    "series": "#257de0",
    "series light": "#84b9f3",
    "diagonal": "#9c9c9c",
    "grid": "#e8e8e8",
}

WHAT = {
    "first down": ("tries", "the team would make the first down"),
    "field goal": ("field goal attempts", "the kick would be good"),
    "win": ("plays", "the team with the ball would win the game"),
}
ACTION_NAMES = {TRY: "Tried for a first down", FIELD_GOAL: "Attempted a field goal", PUNT: "Punted"}


def verdict(name, s):
    """Two plain sentences on one check, written from its numbers."""
    plays, event = WHAT[name]
    if s["games"] < MIN_GAMES:
        return (
            f"On {s['plays']:,} {plays} in {s['games']:,} games, nfl4th said on average that "
            f"{event} {_pct(s['nfl4th said'])} of the time. It happened "
            f"{_pct(s['came true'])} of the time. These are too few games to judge."
        )
    first = (
        f"On {s['plays']:,} {plays} in {s['games']:,} games, nfl4th said on average that "
        f"{event} {_pct(s['nfl4th said'])} of the time. It happened {_pct(s['came true'])} of "
        f"the time, a difference of {_pp(s['difference'])} points "
        f"(95% range {_pp(s['range low'])} to {_pp(s['range high'])})."
    )
    if s["range low"] <= 0 <= s["range high"]:
        second = "The range includes zero, so these plays show no clear overall bias in nfl4th's numbers."
    elif s["range low"] > 0:
        second = "The range lies above zero, so this happened more often than nfl4th said."
    else:
        second = "The range lies below zero, so this happened less often than nfl4th said."
    return first + " " + second


def plot_calibration(panels, path, title, note=None, biggest=None, labels=None, columns=None):
    """Save one calibration plot per panel, side by side, as a PNG.

    panels holds (heading, summary, bins). In each panel a dot is one group of plays: across,
    nfl4th's mean number; up, the share that came true; its bar, that share's 95% range; its
    size, the plays in the group. A group from fewer than MIN_GAMES games is a hollow dot with
    no bar. Dots on the dashed diagonal came true exactly as often as nfl4th said. The strip
    below counts the plays in each group, on its own scale. note, when given, is printed
    on the figure itself, for example to mark made-up data. biggest, when given, is the group
    size drawn as the largest dot, so that two figures can share one scale. labels, when given,
    replaces any of the words in PLOT_LABELS, so that the plot can show another model's numbers.
    columns, when fewer than the panels, wraps them into rows of that many panels.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    c = COLORS
    words = {**PLOT_LABELS, **(labels or {})}
    n = len(panels)
    if columns is None or columns >= n:
        columns = n
        fig = plt.figure(figsize=(4.3 * n, 5.3), dpi=150, facecolor=c["surface"])
        grid = fig.add_gridspec(2, n, height_ratios=[4.2, 1], hspace=0.1, wspace=0.3)
        cells = [(grid[0, i], grid[1, i]) for i in range(n)]
    else:
        rows = -(-n // columns)
        fig = plt.figure(figsize=(4.3 * columns, 5.3 * rows), dpi=150, facecolor=c["surface"])
        # About 1.15 inches above the grid for the figure title and the first row's two headings.
        outer = fig.add_gridspec(rows, columns, hspace=0.3, wspace=0.3, top=1 - 1.15 / (5.3 * rows))
        cells = []
        for i in range(n):
            inner = outer[i // columns, i % columns].subgridspec(2, 1, height_ratios=[4.2, 1], hspace=0.1)
            cells.append((inner[0], inner[1]))
    biggest = biggest or max(b["plays"] for _, _, bins in panels for b in bins)
    for i, (heading, s, bins) in enumerate(panels):
        ax = fig.add_subplot(cells[i][0])
        strip = fig.add_subplot(cells[i][1], sharex=ax)
        x = [100 * b["nfl4th said"] for b in bins]
        y = [100 * b["came true"] for b in bins]
        size = [40 + 260 * b["plays"] / biggest for b in bins]
        sure = [b["games"] >= MIN_GAMES for b in bins]
        bx = [v for v, k in zip(x, sure) if k]
        by = [v for v, k in zip(y, sure) if k]
        low = [yy - 100 * b["came true low"] for yy, b, k in zip(y, bins, sure) if k]
        high = [100 * b["came true high"] - yy for yy, b, k in zip(y, bins, sure) if k]
        ax.plot([0, 100], [0, 100], ls="--", lw=1.5, color=c["diagonal"], zorder=1)
        ax.text(
            98, 3, words["diagonal"],
            ha="right", va="bottom", fontsize=7.5, color=c["ink 2"],
        )
        ax.plot(bx, by, lw=1.2, color=c["series"], alpha=0.5, zorder=2)  # joins only dots with a bar
        ax.errorbar(bx, by, yerr=[low, high], fmt="none", ecolor=c["series"], elinewidth=1.5, zorder=2)
        ax.scatter(
            x, y, s=size, zorder=3,
            color=[c["series"] if k else c["surface"] for k in sure],
            edgecolors=[c["surface"] if k else c["series"] for k in sure],
            linewidths=1.5,
            clip_on=False,  # a dot at 0% or 100% stays whole
        )
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.set_aspect("equal")
        ax.set_title(heading, fontsize=10.5, color=c["ink"], loc="left", pad=22)
        ax.text(
            0, 1.02,
            f"{words['said']} {_pct(s['nfl4th said'])}, {words['came true']} {_pct(s['came true'])}, "
            f"calibration error {100 * s['calibration error']:.1f} points",
            transform=ax.transAxes, fontsize=8, color=c["ink 2"],
        )
        if i % columns == 0:
            ax.set_ylabel(words["y axis"], color=c["ink"], fontsize=9)
        centers = [100 * (b["from"] + b["to"]) / 2 for b in bins]
        counts = [b["plays"] for b in bins]
        strip.bar(centers, counts, width=8, color=c["series light"])
        strip.set_ylim(0, max(counts) * 1.1)
        strip.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
        strip.set_xlabel(words["x axis"], color=c["ink"], fontsize=9)
        if i % columns == 0:
            strip.set_ylabel("Plays", color=c["ink"], fontsize=9)
        for a in (ax, strip):
            a.set_xticks(range(0, 101, 20))
            a.grid(color=c["grid"], lw=0.8)
            a.set_axisbelow(True)
            a.tick_params(colors=c["ink 2"], labelsize=8)
            for side in ("top", "right"):
                a.spines[side].set_visible(False)
            for side in ("left", "bottom"):
                a.spines[side].set_color(c["diagonal"])
        ax.set_yticks(range(0, 101, 20))
        plt.setp(ax.get_xticklabels(), visible=False)
    fig.suptitle(title, x=0.02, ha="left", fontsize=12, color=c["ink"])
    if note:
        fig.text(0.98, 0.985, note, ha="right", va="top", fontsize=11, color="#dc3c3d", weight="bold")
    fig.savefig(path, facecolor=c["surface"], bbox_inches="tight")
    plt.close(fig)
    return Path(path)


PLOT_LABELS = {
    "diagonal": "dashed line: came true\nas often as nfl4th said",
    "said": "said",
    "came true": "came true",
    "y axis": "Came true (%)",
    "x axis": "nfl4th said (%)",
}


def figure_panels(checks):
    """The two figures' panels: the three checks, then the win check by the action taken."""
    main = [(TITLES_SHORT[name], checks[name]["summary"], checks[name]["bins"]) for name in TITLES_SHORT]
    by_action = [
        (ACTION_NAMES[a], v["summary"], v["bins"]) for a, v in checks["win"]["by action"].items()
    ]
    return main, by_action


TITLES_SHORT = {
    "first down": "Chance of making the first down",
    "field goal": "Chance the field goal is good",
    "win": "Win probability of the action taken",
}

HOW_TO_READ = [
    "Each dot is a group of plays. Its place across shows nfl4th's mean number for the group, "
    "and its height shows the share of plays where the event happened.",
    "A dot on the dashed diagonal means the event happened exactly as often as nfl4th said. "
    "A dot above it means more often; below it, less often.",
    "The bar through a dot is the 95% range of that share when whole games are redrawn. "
    "A bigger dot holds more plays, and the strip below counts them.",
    f"A hollow dot comes from fewer than {MIN_GAMES} games. It has no bar, because a range from "
    "so few games is not reliable.",
    "The calibration error is the mean height of the dots above or below the diagonal, in "
    "percentage points, with each group weighted by its plays.",
]


def _html_table(header, rows):
    head = "".join(f"<th>{h}</th>" for h in header)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def report_html(checks, counts, reproduced, run, figures):
    """A self-contained HTML report: the verdicts, the plots inside the page, then the tables.

    figures maps "main" and "by action" to PNG paths.
    """
    import base64
    import html

    def img(path, alt):
        data = base64.b64encode(Path(path).read_bytes()).decode()
        return f'<img alt="{html.escape(alt)}" src="data:image/png;base64,{data}">'

    e = html.escape
    parts = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'>",
        f"<title>nfl4th against what happened in {SEASON}</title>",
        "<style>body{font-family:system-ui,sans-serif;color:#191919;max-width:1100px;margin:2em auto;"
        "padding:0 1em;line-height:1.45}img{max-width:100%}table{border-collapse:collapse;margin:.6em 0 1.4em;"
        "font-size:.9em}th,td{border-bottom:1px solid #e0e0e0;padding:.3em .7em;text-align:right}"
        "th:first-child,td:first-child{text-align:left}th{color:#666}h2{margin-top:1.8em}</style></head><body>",
        f"<h1>nfl4th against what happened in {SEASON}</h1>",
        f"<p>Run on {e(str(run.get('started_utc', '')))} UTC. No {SEASON + 1} play was used: the "
        f"published file's {SEASON + 1} rows were dropped as soon as it was read.</p>",
        "<p>A number is calibrated when it comes true as often as it says. This report checks three "
        f"of nfl4th's numbers on the {reproduced['training plays']:,} training plays of {SEASON}, "
        f"from {reproduced['games']:,} games.</p>",
        "<h2>What we found</h2><ul>",
    ]
    for name in ("first down", "field goal", "win"):
        parts.append(f"<li><b>{e(TITLES_SHORT[name])}.</b> {e(verdict(name, checks[name]['summary']))}</li>")
    parts += ["</ul>", "<h2>How to read the plots</h2><ul>"]
    parts += [f"<li>{e(t)}</li>" for t in HOW_TO_READ]
    parts += [
        "</ul>",
        img(figures["main"], "Calibration plots of the three checks"),
        "<p>The win check, split by the action the team took:</p>",
        img(figures["by action"], "Calibration plots of the win check by action"),
        "<h2>The tables</h2>",
        f"<p>{e(TOO_FEW)}</p>",
    ]
    for name in ("first down", "field goal", "win"):
        c = checks[name]
        parts += [
            f"<h3>{e(TITLES[name])}</h3>",
            _html_table(["Count", "Plays"], [[e(k), f"{v:,}"] for k, v in c["counts"].items()]),
            _html_table(SUMMARY_HEADER, [_summary_row(c["summary"])]),
            _html_table(BIN_HEADER, _bin_rows(c["bins"])),
        ]
    parts += [
        "<h3>Win check by the action taken</h3>",
        _html_table(
            ["Action taken"] + SUMMARY_HEADER,
            [[e(ACTION_NAMES[a])] + _summary_row(v["summary"]) for a, v in checks["win"]["by action"].items()],
        ),
        "<h3>The plays</h3>",
        _html_table(["Step", "Plays"], [[e(k), f"{v:,}"] for k, v in counts.items()]),
        "<h3>The run</h3>",
        _html_table(["Item", "Value"], [[e(k), e(str(v))] for k, v in run.items()]),
        "</body></html>",
    ]
    return "\n".join(parts)


# ---------------------------------------------------------------- the win check on several seasons

ACTION_PLURALS = {TRY: "tries for a first down", FIELD_GOAL: "field goal attempts", PUNT: "punts"}
ALL_PLAYS = "All checked plays"
# In 2025, 3,355 plays were not nearly decided and offered two or three actions, and all 3,355 had
# both success chances (the rev02 report's play counts). So that condition removed no play.
SUCCESS_CONDITION_2025 = (3355, 3355)
FILE_ROLES = {
    "pre_computed_go_boost.rds": "nfl4th's published win probabilities, 2014 to 2026; 2026 rows dropped on reading",
    "games.csv": "the schedule with final scores; read for the cross-check alone, 2026 rows dropped on reading",
}


def season_span(seasons):
    """"2014 to 2024" for seasons without a gap; otherwise each season, as in "2016 and 2019"."""
    seasons = sorted(seasons)
    if len(seasons) == 1:
        return str(seasons[0])
    if seasons[-1] - seasons[0] == len(seasons) - 1:
        return f"{seasons[0]} to {seasons[-1]}"
    return _join([str(s) for s in seasons])


def season_label(seasons):
    """The seasons for a file name: "2014_2024" without a gap; otherwise "2016_2019" lists each one."""
    seasons = sorted(seasons)
    if len(seasons) > 1 and seasons[-1] - seasons[0] == len(seasons) - 1:
        return f"{seasons[0]}_{seasons[-1]}"
    return "_".join(str(s) for s in seasons)


def side_of_zero(s):
    """Where a 95% range lies: "below" zero, "above" it, or "across" it (it includes zero)."""
    if s["range high"] < 0:
        return "below"
    if s["range low"] > 0:
        return "above"
    return "across"


def _difference_text(s):
    return f"{_pp(s['difference'])} points (95% range {_pp(s['range low'])} to {_pp(s['range high'])})"


def _halves(bins):
    """The play-weighted difference of the groups below 50% and of those from 50% up."""
    out = []
    for keep in (lambda b: b["to"] <= 0.5, lambda b: b["from"] >= 0.5):
        part = [b for b in bins if keep(b)]
        plays = sum(b["plays"] for b in part)
        out.append(sum(b["plays"] * b["difference"] for b in part) / plays if plays else 0.0)
    return out


def _join(words):
    words = list(words)
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def _pp_fine(x):
    """A difference in points with enough decimals to show its sign: -0.04 rather than -0.0."""
    for places in (1, 2, 3):
        if round(100 * x, places) != 0:
            return f"{100 * x:+.{places}f}"
    return f"{100 * x:+.3f}"


def chance_of_misses(seasons, misses, level=0.05):
    """The chance that at least `misses` of `seasons` 95% ranges exclude zero by chance alone."""
    from math import comb

    return 1 - sum(comb(seasons, i) * level**i * (1 - level) ** (seasons - i) for i in range(misses))


ACTION_VERBS = {TRY: "tried for a first down", FIELD_GOAL: "attempted a field goal", PUNT: "punted"}
ACTION_SINGULARS = {TRY: "a try", FIELD_GOAL: "a field goal attempt", PUNT: "a punt"}


def season_findings(pooled, per_season, earlier, games_counts, dropped):
    """The findings, one bullet each, written from the numbers."""
    seasons = sorted(per_season)
    span = season_span(seasons)
    s = pooled["summary"]
    side = side_of_zero(s) if s["games"] >= MIN_GAMES else None

    text = (
        f"On {s['plays']:,} plays in {s['games']:,} games, nfl4th gave the team with the ball a mean "
        f"win probability of {_pct(s['nfl4th said'])}. Those teams won {_pct(s['came true'])} of "
        "the time, a difference of "
        + (f"{_difference_text(s)}." if side else f"{_pp(s['difference'])} points.")
    )
    if side is None:
        text += " These are too few games to judge."
    elif side == "across":
        text += " The range includes zero, so these plays show no clear overall bias."
    else:
        edge = s["range high"] if side == "below" else s["range low"]
        text += (
            f" The range lies {side} zero, so the teams won {'less' if side == 'below' else 'more'} "
            f"often than nfl4th said. The range's end nearest zero is {_pp_fine(edge)} points."
        )
    text += (
        f" Out of every 1,000 such plays, nfl4th's numbers add up to about {1000 * s['nfl4th said']:.0f} "
        f"wins, and the teams won about {1000 * s['came true']:.0f}."
    )
    off_bins = [b for b in pooled["bins"] if b["games"] >= MIN_GAMES and side_of_zero(b) != "across"]
    if off_bins:
        named = "; ".join(
            f"{_pct(b['from'])} to {_pct(b['to'])}, {_difference_text(b)}" for b in off_bins
        )
        text += (
            f" Of the {len(pooled['bins'])} groups, {len(off_bins)} {'has a range' if len(off_bins) == 1 else 'have ranges'} "
            f"that {'excludes' if len(off_bins) == 1 else 'exclude'} zero: {named}."
        )
    out = [f"**All checked plays.** {text}"]

    off = {
        a: v["summary"] for a, v in pooled["by action"].items()
        if v["summary"]["games"] >= MIN_GAMES and side_of_zero(v["summary"]) != "across"
    }
    rest = [a for a in pooled["by action"] if a not in off]
    few = [ACTION_PLURALS[a] for a in rest if pooled["by action"][a]["summary"]["games"] < MIN_GAMES]
    if not off:
        text = (
            "No action's 95% range lies wholly above or below zero." if not few
            else "No judged action's 95% range lies wholly above or below zero."
        )
    else:
        parts = [
            f"On the {v['plays']:,} {ACTION_PLURALS[a]}, the difference is {_difference_text(v)}. "
            f"The teams that {ACTION_VERBS[a]} won {'less' if side_of_zero(v) == 'below' else 'more'} "
            "often than nfl4th said."
            for a, v in off.items()
        ]
        zero = [ACTION_PLURALS[a] for a in rest if ACTION_PLURALS[a] not in few]
        text = " ".join(parts)
        text += f" On the {_join(zero)}, the range includes zero." if zero else ""
    text += f" The {_join(few)} come from too few games to judge." if few else ""
    out.append(f"**By the action taken.** {text}")

    judged = [y for y in seasons if per_season[y]["summary"]["games"] >= MIN_GAMES]
    away = [y for y in judged if side_of_zero(per_season[y]["summary"]) != "across"]
    if away:
        named = "; ".join(f"{y}, {_difference_text(per_season[y]['summary'])}" for y in away)
        text = (
            f"The 95% range excludes zero in {len(away)} of {len(judged)} seasons: {named}. "
            f"Even if nfl4th were exactly calibrated, each season's range would miss zero about 1 time in 20. "
            f"Then at least {len(away)} of {len(judged)} would miss it "
            f"{100 * chance_of_misses(len(judged), len(away)):.0f}% of the time."
        )
    elif judged:
        text = f"The 95% range includes zero in all {len(judged)} seasons with at least {MIN_GAMES} games."
    else:
        text = f"Every season has fewer than {MIN_GAMES} games, too few to judge."
    errors = {y: per_season[y]["summary"]["calibration error"] for y in seasons}
    low, high = min(errors, key=errors.get), max(errors, key=errors.get)
    text += (
        f" Each season's calibration error lies between {100 * errors[low]:.1f} points ({low}) and "
        f"{100 * errors[high]:.1f} points ({high}), against {100 * s['calibration error']:.1f} for all "
        "seasons pooled. A season's groups hold far fewer plays, so chance alone moves them further "
        "from nfl4th's numbers."
    )
    below, above = _halves(per_season[high]["bins"])
    if below < 0 < above:
        text += (
            f" In {high}, teams that nfl4th gave under 50% won less often than it said. Teams it gave "
            "50% or more won more often."
        )
    elif above < 0 < below:
        text += (
            f" In {high}, teams that nfl4th gave under 50% won more often than it said. Teams it gave "
            "50% or more won less often."
        )
    out.append(f"**Season by season.** {text}")

    passed, kept = SUCCESS_CONDITION_2025
    text = (
        "A play is selected when the highest win probability nfl4th gives any action lies between 5% and "
        "95%. On that play, nfl4th must also offer a try and a field goal, with or without a punt. "
        "The 2025 check also needed both success chances, which these seasons lack. In 2025 that "
        f"condition removed {'no play' if kept == passed else f'{passed - kept:,} plays'}: "
        f"{kept:,} of the {passed:,} plays that met the other conditions had both chances."
    )
    total = [sum(r["here"][k] for r in earlier) for k in range(3)]
    if all(r["same"] for r in earlier):
        text += (
            f" The counts match the earlier study's in all {len(earlier)} seasons: {total[0]:,} plays "
            f"in the published file, {total[1]:,} selected plays and {total[2]:,} games."
        )
    else:
        wrong = [r for r in earlier if not r["same"]]
        text += " The counts differ from the earlier study's in " + "; ".join(
            f"{r['season']} (published, selected, games: {r['here']} here, {r['earlier study']} there)"
            for r in wrong
        ) + ". The table of plays gives every season."
    out.append(f"**The plays.** {text}")

    out.append(
        "**No success check.** The success check asks whether a try made the first down and a "
        "field goal was good. It needs nfl4th's chances of those two events. The study computed "
        f"them only for 2025 and the held-out 2026 plays, so the success check cannot run on {span}."
    )

    g = games_counts
    same = g["with the same final score in both files"]
    text = (
        "Each play's result comes from its season's play-by-play final score, as in 2025. The "
        "schedule file, games.csv, gives the same final score for "
        + (f"all {same:,} games." if same == g["games"] else f"{same:,} of the {g['games']:,} games.")
    )
    moved = g["with a moved team's old abbreviation in games.csv"]
    if moved:
        names = _join(f"{old} for {new}" for old, new in MOVED_TEAMS.items())
        text += (
            f" In {moved:,} games it gives a moved team's old abbreviation ({names}). "
            "The play-by-play uses the new one."
        )
    other = g["differing in any other way, each game once"]
    text += " No other difference turned up." if other == 0 else f" {other:,} games differ in another way; a table lists them."
    out.append(f"**The game results.** {text}")

    if len(dropped):
        n = len(dropped)
        named = _join(
            f"game {r.game_id}, play {int(r.play_id)} ({ACTION_SINGULARS[r.action_taken]})"
            for r in dropped.itertuples()
        )
        out.append(
            f"**Left out.** On {n} {'play' if n == 1 else 'plays'}, the team chose an action that "
            f"nfl4th did not offer, so nfl4th gave no win probability for it. "
            f"{'It is' if n == 1 else 'They are'} {named}."
        )
    out.append(
        "**Not checked.** We did not check which of these seasons nfl4th's models learned from. "
        "A season a model learned from checks it less strictly than a new season."
    )
    return out


SEASON_HOW_TO_READ = [
    "Each dot is a group of plays. Its place across shows nfl4th's mean win probability for the "
    "group. Its height shows the share of those plays whose team won.",
    "A dot on the dashed diagonal means the teams won exactly as often as nfl4th said. A dot "
    "above it means more often; below it, less often.",
    "The bar through a dot is the 95% range of that share when whole games are redrawn. A bigger "
    "dot holds more plays, and the strip below counts them.",
    f"A hollow dot comes from fewer than {MIN_GAMES} games. It has no bar, because a range from so "
    "few games is not reliable.",
    "The calibration error is the mean distance of the dots from the diagonal, in percentage "
    "points, with each group weighted by its plays.",
    "The first plot pools every season, then splits the plays by the action taken. The second "
    "gives each season its own panel. All panels share one dot scale.",
]


def _season_row(label, s):
    return [str(label)] + _summary_row(s)


def report_seasons(pooled, per_season, counts, earlier, games_counts, games_differ, dropped,
                   files, run, figures=None, byline=None):
    """The win check on several seasons as Markdown.

    counts maps a season to training_plays()'s counts; files maps each input file's name to
    its SHA-256; figures, when given, maps "main" and "by season" to PNG files saved beside it.
    """
    seasons = sorted(per_season)
    span = season_span(seasons)
    s = pooled["summary"]
    out = [f"# nfl4th's win probabilities against what happened, {span}", ""]
    if byline:
        out += [byline, ""]
    out += [
        f"Run on {run['started_utc']} UTC. No {HELD_OUT_SEASON} play was used. The published file's "
        f"and games.csv's {HELD_OUT_SEASON} rows were dropped as soon as each file was read, and the "
        f"{HELD_OUT_SEASON} play-by-play file was not read.",
        "",
        "A number is calibrated when it comes true as often as it says. When nfl4th gives teams a 30% "
        "chance of winning, about 30 in 100 of them should win. The win check takes nfl4th's win "
        "probability for the action the team took. It compares that number with whether the team "
        "with the ball won the game, and a tie counts as half a win.",
        "",
        "Plays are grouped by that number in steps of 10 percentage points: 0% to 10%, 10% to 20%, "
        "and so on. "
        "A difference of +2.0 points means the team won 2 percentage points more often than nfl4th "
        f"said. All plays of one game share one result, so each 95% range redraws whole games {N_BOOT:,} "
        "times. The calibration error weights each group's difference, without its sign, by the "
        "group's plays. The Brier score is the mean squared distance between nfl4th's number and the "
        "result (0, 0.5 or 1); lower is better. " + TOO_FEW,
        "",
        "## What we found",
        "",
    ]
    out += [f"- {t}" for t in season_findings(pooled, per_season, earlier, games_counts, dropped)]
    if figures:
        out += ["", "## How to read the plots", ""] + [f"- {t}" for t in SEASON_HOW_TO_READ]
        out += [
            "",
            f"![The win check on all checked plays and by the action taken]({Path(figures['main']).name})",
            "",
            f"![The win check season by season]({Path(figures['by season']).name})",
        ]
    out += [
        "",
        "## Season by season",
        "",
        markdown_table(
            ["Season", "Checked plays"] + SUMMARY_HEADER[1:],
            [_season_row(y, per_season[y]["summary"]) for y in seasons] + [_season_row(f"{span}, pooled", s)],
        ),
        "",
        f"## The win check on all checked plays, {span}",
        "",
        markdown_table(["Count", "Plays"], [[k, f"{v:,}"] for k, v in pooled["counts"].items()]),
        "",
        markdown_table(SUMMARY_HEADER, [_summary_row(s)]),
        "",
        markdown_table(BIN_HEADER, _bin_rows(pooled["bins"])),
        "",
        "By the action taken:",
        "",
        markdown_table(
            ["Action taken"] + SUMMARY_HEADER,
            [[ACTION_NAMES[a]] + _summary_row(v["summary"]) for a, v in pooled["by action"].items()],
        ),
        "",
        "## The plays, beside the earlier study's counts",
        "",
        "Each cell gives this check's count, then the earlier study's. The earlier study's counts come "
        "from its file results/rules_evidence.md, at commit aab8729 of its public repository.",
        "",
        markdown_table(
            ["Season", "Plays in the published file", "Selected plays", "Games", "Same?"],
            [
                [r["season"]]
                + [
                    f"{r['here'][k]:,} / " + (f"{r['earlier study'][k]:,}" if r["earlier study"] else "none")
                    for k in range(3)
                ]
                + ["yes" if r["same"] else "no"]
                for r in earlier
            ],
        ),
        "",
        "Each season's checked plays:",
        "",
        markdown_table(
            ["Season", "Selected plays", "With a recorded action", "Without one (no play, or another play type)",
             "Action taken but not offered by nfl4th", "Checked", "Of which ties"],
            [
                [y] + [f"{per_season[y]['counts'][k]:,}" for k in (
                    "plays", "with a recorded action", "without one (no play, or another play type)",
                    "action taken but not offered by nfl4th", "checked", "of which ties",
                )]
                for y in seasons
            ],
        ),
        "",
        "## Final scores against games.csv",
        "",
        markdown_table(["Count", "Games"], [[k, f"{v:,}"] for k, v in games_counts.items()]),
    ]
    if len(games_differ):
        out += ["", "The games that differ:", "", markdown_table(
            list(games_differ.columns), games_differ.astype(str).values.tolist())]
    out += [
        "",
        "## The input files",
        "",
        "Each file matched its recorded SHA-256 fingerprint before the run used it.",
        "",
        markdown_table(
            ["File", "What it holds", "SHA-256"],
            [[name, FILE_ROLES.get(name, "one season's play-by-play"), f"`{sha}`"] for name, sha in files.items()],
        ),
        "",
        "## The run",
        "",
        markdown_table(["Item", "Value"], [[k, v] for k, v in run.items()]),
        "",
    ]
    return "\n".join(out)


def season_panels(pooled, per_season):
    """The two figures' panels: all checked plays and each action, then one panel per season."""
    main = [(ALL_PLAYS, pooled["summary"], pooled["bins"])] + [
        (ACTION_NAMES[a], v["summary"], v["bins"]) for a, v in pooled["by action"].items()
    ]
    by_season = [(str(y), per_season[y]["summary"], per_season[y]["bins"]) for y in sorted(per_season)]
    return main, by_season
