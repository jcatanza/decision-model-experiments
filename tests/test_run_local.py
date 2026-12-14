"""Tests for the laptop runner of the nfl4th calibration check. Made-up data only; no model.

    uvx --offline --with pandas --with numpy --with matplotlib python -I -m unittest discover -s tests
"""

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from calibration import run_local as rl  # noqa: E402
from test_nfl4th_calibration import earlier_tables  # noqa: E402

cal = rl.cal


def parse_quietly(argv):
    """parse_args(), with argparse's usage message kept off the test output."""
    with contextlib.redirect_stderr(io.StringIO()):
        return rl.parse_args(argv)


class TestSeasons(unittest.TestCase):
    def test_accepted_seasons(self):
        self.assertEqual(rl.parse_seasons("2025"), [2025])
        self.assertEqual(rl.parse_seasons("2014-2024"), list(range(2014, 2025)))
        self.assertEqual(rl.parse_seasons("2019, 2014,2016-2017,2016"), [2014, 2016, 2017, 2019])

    def test_refused_seasons(self):
        for text in ("2026", "2024-2026", "2014,2027", "2013", "2010-2014", "2024,2025", "2014-2025",
                     "abc", "2020-2018", "", " , ", "2014-"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                rl.parse_seasons(text)

    def test_the_held_out_message_names_the_season(self):
        with self.assertRaises(ValueError) as caught:
            rl.parse_seasons("2024-2026")
        self.assertIn("2026 is held out", str(caught.exception))


class TestArguments(unittest.TestCase):
    def test_2025_needs_nothing_more(self):
        args = parse_quietly(["--seasons", "2025", "--out", "x"])
        self.assertEqual(args.seasons, [2025])
        self.assertEqual(args.n_boot, cal.N_BOOT)
        self.assertEqual(Path(args.data_dir), ROOT / "data")

    def test_earlier_seasons_need_the_play_by_play_folder_and_games(self):
        for extra in ([], ["--pbp-dir", "p"], ["--games", "g.csv"]):
            with self.subTest(extra=extra), self.assertRaises(SystemExit):
                parse_quietly(["--seasons", "2014-2024", "--out", "x"] + extra)
        args = parse_quietly(["--seasons", "2014-2016", "--out", "x", "--pbp-dir", "p", "--games", "g.csv"])
        self.assertEqual(args.seasons, [2014, 2015, 2016])

    def test_bad_arguments_stop_before_any_file_is_read(self):
        for argv in (
            ["--seasons", "2026", "--out", "x"],
            ["--seasons", "2025", "--out", "x", "--n-boot", "0"],
            ["--seasons", "2025"],
            ["--seasons", "2025", "--out", "x", "--published", "other.rds"],  # for earlier seasons only
        ):
            with self.subTest(argv=argv), self.assertRaises(SystemExit):
                parse_quietly(argv)

    def test_season_files_never_name_a_held_out_file(self):
        args = parse_quietly(["--seasons", "2014-2024", "--out", "x", "--pbp-dir", "p", "--games", "g.csv"])
        files = rl.season_files(args)
        self.assertEqual(len(files), 2 + 11)
        self.assertEqual(files["play_by_play_2024.parquet"], Path("p", "play_by_play_2024.parquet"))
        self.assertEqual(files["pre_computed_go_boost.rds"], ROOT / "data" / "pre_computed_go_boost.rds")
        self.assertFalse(any("2026" in name for name in files))
        args.seasons = [2014, cal.HELD_OUT_SEASON]  # as if parse_seasons() had been skipped
        with self.assertRaises(ValueError):
            rl.season_files(args)

    def test_default_name_takes_the_first_free_revision(self):
        import datetime

        started = datetime.datetime(2026, 12, 14, tzinfo=datetime.timezone.utc)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(rl.default_name(tmp, "2014_2024", started), "nfl4th_calibration_2014_2024_12-14-2026-rev01")
            Path(tmp, "nfl4th_calibration_2014_2024_12-14-2026-rev01.md").write_text("x")
            self.assertEqual(rl.default_name(tmp, "2014_2024", started), "nfl4th_calibration_2014_2024_12-14-2026-rev02")


class TestRunOnMadeUpSeasons(unittest.TestCase):
    def test_a_whole_run_on_one_made_up_season(self):
        published, pbp, games = earlier_tables()
        read = []

        def fake_parquet(path, columns=None):
            read.append(Path(path).name)
            return pbp[columns]

        with tempfile.TemporaryDirectory() as tmp:
            games_csv = Path(tmp, "games.csv")
            games.to_csv(games_csv, index=False)
            out = Path(tmp, "out")
            argv = ["--seasons", "2014", "--out", str(out), "--name", "made_up", "--pbp-dir", tmp,
                    "--games", str(games_csv), "--n-boot", "40", "--byline", "A made-up byline."]
            with mock.patch.object(cal, "check_paths", return_value={"pre_computed_go_boost.rds": "0" * 64}), \
                    mock.patch.object(cal, "read_published", return_value=(published, "made-up reader")), \
                    mock.patch("pandas.read_parquet", side_effect=fake_parquet), \
                    contextlib.redirect_stdout(io.StringIO()):
                rl.main(argv)
            text = (out / "made_up.md").read_text()
            names = sorted(p.name for p in out.iterdir())
        self.assertEqual(read, ["play_by_play_2014.parquet"])
        self.assertEqual(names, ["made_up.md", "made_up_plot.png", "made_up_plot_by_season.png", "made_up_win_rows.csv"])
        self.assertIn("A made-up byline.", text)
        self.assertIn("made-up reader", text)
        self.assertIn("No 2026 play was used", text)
        self.assertIn("| games | 2 |", text)
        self.assertIn("| with a moved team's old abbreviation in games.csv | 2 |", text)


if __name__ == "__main__":
    unittest.main()
