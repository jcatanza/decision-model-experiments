"""Run the nfl4th calibration checks on the laptop and write the report, plots and row files.

Two kinds of run, chosen by --seasons:

    2025            Both checks (success and win) on the 2025 training plays, as the Colab
                    notebook makes them. The three input files sit in one folder (--data-dir, by
                    default the repository's data folder) and must match their recorded SHA-256
                    fingerprints. It writes the notebook's files: the report as Markdown and
                    HTML, two plots and one row file per check.
    2014 to 2024    The win check alone, on any of these seasons (for example 2014-2024 or
                    2016,2019), pooled and season by season. These seasons have no success
                    chances, so the success check cannot run. It reads nfl4th's published file,
                    each season's play_by_play_<season>.parquet from --pbp-dir and the schedule
                    games.csv (--games), after checking every fingerprint. It writes the report
                    as Markdown, two plots and the checked plays as a row file.

    uvx --offline --with pandas --with numpy --with matplotlib --with pyarrow \\
        python -I calibration/run_local.py --seasons 2025 --out calibration_2025

    uvx --offline --with pandas --with numpy --with matplotlib --with pyarrow \\
        python -I calibration/run_local.py --seasons 2014-2024 --out calibration_2014_2024 \\
        --pbp-dir <folder of play_by_play_<season>.parquet> --games <games.csv>

No season from 2026 on can be chosen: the 2026 plays are the held-out test set. The published
file's and games.csv's 2026 rows are dropped as soon as each file is read, and no 2026
play-by-play file is ever opened. 2025 cannot be mixed with earlier seasons, because its plays
are chosen by a stricter rule (they must also have both success chances).
"""

import argparse
import datetime
import platform
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if __package__ in (None, ""):  # run as a script: python -I puts no folder of ours on the path
    sys.path.insert(0, str(ROOT))

from calibration import nfl4th_calibration as cal  # noqa: E402

RUNTIME_TYPE = "laptop (WSL, 12 GB cap), not Colab"
RATE_UNITS_PER_HOUR = 0.0  # the laptop uses no Colab compute units
USD_PER_UNIT = 0.10


def default_name(out, label, started):
    """The notebook's naming: nfl4th_calibration_<label>_<MM-DD-YYYY>-revNN, the first rev free."""
    stamp = started.strftime("%m-%d-%Y")
    rev = 1
    while (Path(out) / f"nfl4th_calibration_{label}_{stamp}-rev{rev:02d}.md").exists():
        rev += 1
    return f"nfl4th_calibration_{label}_{stamp}-rev{rev:02d}"


def run_record(start, started, reader, runtime_type=RUNTIME_TYPE):
    """The notebook's record of the run, with the laptop's zero compute-unit rate."""
    import numpy as np
    import pandas as pd

    elapsed_s = time.time() - start
    units = elapsed_s / 3600 * RATE_UNITS_PER_HOUR
    return {
        "started_utc": started.strftime("%Y-%m-%d %H:%M"),
        "runtime type": runtime_type,
        "seconds from the settings cell to here": f"{elapsed_s:,.0f}",
        "peak memory of this Python process, MB": f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:,.0f}",
        "rate typed, compute units per hour": RATE_UNITS_PER_HOUR,
        "compute units for that time": f"{units:.3f}",
        "cost at 0.10 USD per unit, USD": f"{units * USD_PER_UNIT:.4f}",
        "R file read with": reader,
        "Python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
    }


def run_2025(args, start, started):
    """The notebook's RUN and WRITE cells, with the laptop's folders."""
    import pandas as pd

    paths = cal.check_files(args.data_dir)
    published, reader = cal.read_published(paths["pre_computed_go_boost.rds"])
    published = cal.drop_held_out(published)
    components = pd.read_csv(paths["components_2025.csv"])
    pbp = pd.read_parquet(paths["pbp2025.parquet"], columns=cal.PBP_COLUMNS)

    plays, counts = cal.training_plays(published, components, pbp)
    reproduced = cal.check_reproduction(plays)
    checks = cal.run_checks(plays, n_boot=args.n_boot)
    run = run_record(start, started, reader, args.runtime_type)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = args.name or default_name(out, "2025", started)
    # The tables are saved first, so that a plotting failure cannot lose them.
    (out / f"{name}.md").write_text(cal.report(checks, counts, reproduced, run))
    for check, c in checks.items():
        c["rows"].to_csv(out / f"{name}_{check.replace(' ', '_')}_rows.csv", index=False)

    main_panels, action_panels = cal.figure_panels(checks)
    biggest = max(b["plays"] for _, _, bins in main_panels for b in bins)  # one dot scale for both
    figures = {
        "main": cal.plot_calibration(
            main_panels, out / f"{name}_plot.png", "nfl4th's numbers against what happened: 2025 training plays",
            biggest=biggest,
        ),
        "by action": cal.plot_calibration(
            action_panels, out / f"{name}_plot_by_action.png", "Win probability of the action taken, by action: 2025",
            biggest=biggest,
        ),
    }
    (out / f"{name}.md").write_text(cal.report(checks, counts, reproduced, run, figures))
    (out / f"{name}.html").write_text(cal.report_html(checks, counts, reproduced, run, figures))
    return out / f"{name}.md"


def parse_seasons(text):
    """Seasons from text such as "2025", "2014-2024" or "2014,2016-2018", sorted, each once.

    Raises ValueError for a held-out season, a season outside 2014 to 2025, or 2025 mixed
    with earlier seasons.
    """
    seasons = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        first, dash, last = part.partition("-")
        if not first.strip().isdigit() or (dash and not last.strip().isdigit()):
            raise ValueError(f"{part!r} is not a season or a range of seasons such as 2014-2024")
        lo, hi = int(first), int(last or first)
        if lo > hi:
            raise ValueError(f"{part!r} runs backwards")
        seasons.update(range(lo, hi + 1))
    if not seasons:
        raise ValueError("no season given")
    held = sorted(s for s in seasons if s >= cal.HELD_OUT_SEASON)
    if held:
        raise ValueError(
            f"{held[0]} is held out: no season from {cal.HELD_OUT_SEASON} on may be used"
        )
    allowed = set(cal.EARLIER_SEASONS) | {cal.SEASON}
    outside = sorted(seasons - allowed)
    if outside:
        raise ValueError(f"{outside[0]} is not a season this check covers (2014 to 2025)")
    if cal.SEASON in seasons and len(seasons) > 1:
        raise ValueError(
            f"{cal.SEASON} cannot be mixed with earlier seasons: its plays are chosen by a "
            "stricter rule. Run it on its own."
        )
    return sorted(seasons)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seasons", required=True, help="2025, or seasons from 2014 to 2024 such as 2014-2024")
    ap.add_argument("--out", required=True, help="folder for the report, plots and row files")
    ap.add_argument("--name", help="file name stem; by default the notebook's dated name")
    ap.add_argument(
        "--data-dir", default=str(ROOT / "data"),
        help="folder holding pre_computed_go_boost.rds, pbp2025.parquet and components_2025.csv",
    )
    ap.add_argument(
        "--published", help="nfl4th's published file, for 2014 to 2024; by default the one in --data-dir"
    )
    ap.add_argument("--pbp-dir", help="folder of play_by_play_<season>.parquet, for 2014 to 2024")
    ap.add_argument("--games", help="games.csv, the schedule with final scores, for 2014 to 2024")
    ap.add_argument("--n-boot", type=int, default=cal.N_BOOT, help="redraws of whole games")
    ap.add_argument("--runtime-type", default=RUNTIME_TYPE, help="the run table's runtime type")
    ap.add_argument("--byline", help="a line under the title of the 2014 to 2024 report")
    args = ap.parse_args(argv)
    try:
        args.seasons = parse_seasons(args.seasons)
    except ValueError as e:
        ap.error(str(e))
    if args.seasons != [cal.SEASON]:
        missing = [f"--{k.replace('_', '-')}" for k in ("pbp_dir", "games") if not getattr(args, k)]
        if missing:
            ap.error(f"seasons before {cal.SEASON} need {' and '.join(missing)}")
    if args.seasons == [cal.SEASON] and args.published:
        ap.error(f"--published is for seasons before {cal.SEASON}; the {cal.SEASON} run reads it from --data-dir")
    if args.n_boot < 1:
        ap.error("--n-boot must be at least 1")
    return args


def season_run_record(start, started, reader, runtime_type, n_boot):
    """The record of a run on earlier seasons: time, memory, reader, redraws, seeds, versions."""
    import numpy as np
    import pandas as pd

    win_seed = cal.SEED + cal.WIN_SEED_STEP
    action_seed = cal.SEED + cal.ACTION_SEED_STEP
    return {
        "started_utc": started.strftime("%Y-%m-%d %H:%M"),
        "runtime type": runtime_type,
        "seconds from the start to here": f"{time.time() - start:,.0f}",
        "peak memory of this Python process, MB": f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:,.0f}",
        "R file read with": reader,
        "redraws of whole games": f"{n_boot:,}",
        "seeds of the redraws": (
            f"{win_seed} for all plays and for each season (the 2025 win check's); "
            f"{action_seed} to {action_seed + len(cal.ACTIONS) - 1} for the three actions"
        ),
        "Python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
    }


def season_files(args):
    """Every input file of a run on earlier seasons, by name; never a held-out season's file."""
    published = Path(args.published) if args.published else Path(args.data_dir) / "pre_computed_go_boost.rds"
    files = {"pre_computed_go_boost.rds": published, "games.csv": Path(args.games)}
    for s in args.seasons:
        if s >= cal.HELD_OUT_SEASON:  # parse_seasons() already refuses it; this guards the reads
            raise ValueError(f"{s} is held out")
        files[f"play_by_play_{s}.parquet"] = Path(args.pbp_dir) / f"play_by_play_{s}.parquet"
    return files


def run_seasons(args, start, started):
    """The win check on seasons from 2014 to 2024, pooled and season by season."""
    import pandas as pd

    files = season_files(args)
    fingerprints = cal.check_paths(files, {**cal.EXPECTED_SHA256, **cal.EARLIER_SHA256})
    published, reader = cal.read_published(files["pre_computed_go_boost.rds"])
    published = cal.drop_held_out(published)
    games = cal.drop_held_out(pd.read_csv(files["games.csv"], usecols=cal.GAMES_COLUMNS))
    games = games[games.season.isin(args.seasons)]

    plays, counts = {}, {}
    for s in args.seasons:
        pbp = pd.read_parquet(files[f"play_by_play_{s}.parquet"], columns=cal.PBP_COLUMNS)
        plays[s], counts[s] = cal.training_plays(published, None, pbp, season=s)
    # The cross-checks run before the redraws: a broken games.csv stops the run in seconds.
    every = pd.concat([plays[s] for s in args.seasons], ignore_index=True)
    earlier = cal.compare_with_earlier_study(counts, plays)
    games_counts, games_differ = cal.compare_with_games(every, games)
    dropped = cal.not_offered(every)
    pooled, per_season = cal.season_checks(plays, n_boot=args.n_boot)
    run = season_run_record(start, started, reader, args.runtime_type, args.n_boot)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    label = cal.season_label(args.seasons)
    name = args.name or default_name(out, label, started)
    parts = (pooled, per_season, counts, earlier, games_counts, games_differ, dropped, fingerprints, run)
    # The tables are saved first, so that a plotting failure cannot lose them.
    (out / f"{name}.md").write_text(cal.report_seasons(*parts, byline=args.byline))
    pooled["rows"].to_csv(out / f"{name}_win_rows.csv", index=False)

    main_panels, season_panels = cal.season_panels(pooled, per_season)
    span = cal.season_span(args.seasons)
    figures = {
        "main": cal.plot_calibration(
            main_panels, out / f"{name}_plot.png",
            f"Win probability of the action taken, against the game's result: {span}",
        ),
        "by season": cal.plot_calibration(
            season_panels, out / f"{name}_plot_by_season.png",
            f"Win probability of the action taken, season by season: {span}", columns=4,
        ),
    }
    (out / f"{name}.md").write_text(cal.report_seasons(*parts, figures=figures, byline=args.byline))
    return out / f"{name}.md"


def main(argv=None):
    start = time.time()
    started = datetime.datetime.now(datetime.timezone.utc)
    args = parse_args(argv)
    if args.seasons == [cal.SEASON]:
        path = run_2025(args, start, started)
    else:
        path = run_seasons(args, start, started)
    print("saved", path)


if __name__ == "__main__":
    main()
