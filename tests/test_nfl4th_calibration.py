"""Tests for the nfl4th calibration check. They use small made-up tables and call no model.

    uvx --offline --with pandas --with numpy --with matplotlib python -I -m unittest discover -s tests
"""

import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "calibration"))

import build_notebook as bn  # noqa: E402
import nfl4th_calibration as cal  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

NAN = float("nan")
G1, G2 = "2025_01_AAA_BBB", "2025_01_CCC_DDD"


def made_up_tables():
    """Seven made-up plays. A, B and G are training plays; the others fail one rule each."""
    published = pd.DataFrame(
        [
            # game, play, go_boost, go_wp, punt_wp, fg_wp
            (G1, 1, 0.0, 0.60, 0.50, 0.54),  # A: best try, gap 6 points: clear
            (G1, 2, 0.0, 0.30, NAN, 0.33),  # B: best field goal, gap 3: between
            (G1, 3, 0.0, 0.97, 0.90, 0.80),  # C: nearly decided
            (G2, 1, 0.0, 0.40, 0.41, NAN),  # D: try and punt only, not a pattern used
            (G2, 2, 0.0, 0.50, 0.45, 0.40),  # E: no success chances
            (G2, 3, 0.0, 0.50, 0.48, 0.49),  # G: best try, gap 1: close
            ("2026_01_EEE_FFF", 1, 0.0, 0.5, 0.4, 0.3),  # F: another season
        ],
        columns=["game_id", "play_id", "go_boost", "go_wp", "punt_wp", "fg_wp"],
    )
    components = pd.DataFrame(
        [
            (G1, 1, 0.70, 0.80),
            (G1, 2, 0.20, 0.90),
            (G1, 3, 0.50, 0.50),
            (G2, 1, 0.40, 0.30),
            (G2, 2, NAN, 0.60),
            (G2, 3, 0.45, 0.85),
        ],
        columns=["game_id", "play_id", "first_down_prob", "fg_make_prob"],
    )
    # G1: the away team AAA lost 17 to 20; G2: a 10 to 10 tie.
    pbp = pd.DataFrame(
        [
            # game, play, down, play type, converted, failed, touchdown, td team, kick result,
            # team with the ball, home, away, home score, away score, result
            (G1, 1.0, 4, "run", 1.0, 0.0, 0.0, None, None, "AAA", "BBB", "AAA", 20, 17, 3),
            (G1, 2.0, 4, "field_goal", 0.0, 0.0, 0.0, None, "made", "BBB", "BBB", "AAA", 20, 17, 3),
            (G1, 3.0, 4, "punt", 0.0, 0.0, 0.0, None, None, "AAA", "BBB", "AAA", 20, 17, 3),
            (G2, 1.0, 4, "punt", 0.0, 0.0, 0.0, None, None, "CCC", "DDD", "CCC", 10, 10, 0),
            (G2, 2.0, 4, "pass", 0.0, 1.0, 0.0, None, None, "CCC", "DDD", "CCC", 10, 10, 0),
            (G2, 3.0, 4, "no_play", 0.0, 0.0, 0.0, None, None, "DDD", "DDD", "CCC", 10, 10, 0),
        ],
        columns=cal.PBP_COLUMNS,
    )
    return published, components, pbp


def made_up_plays():
    return cal.training_plays(*made_up_tables())


class TestSmallPieces(unittest.TestCase):
    def test_coach_action(self):
        self.assertEqual(cal.coach_action("run"), cal.TRY)
        self.assertEqual(cal.coach_action("pass"), cal.TRY)
        self.assertEqual(cal.coach_action("field_goal"), cal.FIELD_GOAL)
        self.assertEqual(cal.coach_action("punt"), cal.PUNT)
        self.assertIsNone(cal.coach_action("no_play"))
        self.assertIsNone(cal.coach_action(None))

    def test_team_result(self):
        self.assertEqual(cal.team_result("A", "A", "B", 21, 14), 1.0)
        self.assertEqual(cal.team_result("B", "A", "B", 21, 14), 0.0)
        self.assertEqual(cal.team_result("B", "A", "B", 14, 21), 1.0)
        self.assertEqual(cal.team_result("A", "A", "B", 10, 10), 0.5)
        with self.assertRaises(ValueError):
            cal.team_result("C", "A", "B", 10, 7)

    def test_bin_index(self):
        got = cal.bin_index([0.0, 0.05, 0.1, 0.35, 0.99, 1.0]).tolist()
        self.assertEqual(got, [0, 0, 1, 3, 9, 9])

    def test_game_weights(self):
        w = cal.game_weights(7, n_boot=50, seed=1)
        self.assertEqual(w.shape, (50, 7))
        self.assertTrue((w.sum(axis=1) == 7).all())
        self.assertTrue((w == cal.game_weights(7, n_boot=50, seed=1)).all())


class TestPlays(unittest.TestCase):
    def test_counts_follow_the_rules(self):
        plays, counts = made_up_plays()
        self.assertEqual(
            list(counts.values()), [6, 5, 4, 3]
        )  # C, then D, then E drop out; F is 2026
        self.assertEqual(sorted(plays.play_id.tolist()), [1, 2, 3])
        by_id = plays.set_index(["game_id", "play_id"])
        self.assertEqual(by_id.loc[(G1, 1), "kind"], "clear")
        self.assertEqual(by_id.loc[(G1, 2), "kind"], "between")
        self.assertEqual(by_id.loc[(G2, 3), "kind"], "close")
        self.assertEqual(by_id.loc[(G1, 2), "best_action"], cal.FIELD_GOAL)
        self.assertEqual(by_id.loc[(G1, 1), "action_taken"], cal.TRY)
        self.assertTrue(pd.isna(by_id.loc[(G2, 3), "action_taken"]))  # no play: no action

    def test_no_other_season_is_read(self):
        plays, _ = made_up_plays()
        self.assertTrue((plays.game_id.str[:4] == "2025").all())

    def test_a_play_that_is_not_a_fourth_down_stops_the_run(self):
        published, components, pbp = made_up_tables()
        pbp.loc[0, "down"] = 3
        with self.assertRaises(ValueError):
            cal.training_plays(published, components, pbp)

    def test_a_result_that_differs_from_the_scores_stops_the_run(self):
        published, components, pbp = made_up_tables()
        pbp.loc[0, "result"] = 4
        with self.assertRaises(ValueError):
            cal.training_plays(published, components, pbp)

    def test_check_reproduction(self):
        plays, _ = made_up_plays()
        want = cal.reproduction_counts(plays)
        self.assertEqual(cal.check_reproduction(plays, want), want)
        self.assertEqual(want["games"], 2)
        with self.assertRaises(ValueError):
            cal.check_reproduction(plays, dict(want, games=3))


class TestRows(unittest.TestCase):
    def setUp(self):
        self.plays, _ = made_up_plays()

    def test_first_down_rows(self):
        published, components, pbp = made_up_tables()
        pbp.loc[5, "play_type"] = "pass"  # play G becomes a try with no recorded result
        plays, _ = cal.training_plays(published, components, pbp)
        rows, counts = cal.first_down_rows(plays)
        self.assertEqual(counts["tries"], 2)
        self.assertEqual(counts["with a recorded result"], 1)
        self.assertEqual(counts["without one"], 1)
        self.assertEqual(rows.predicted.tolist(), [0.70])
        self.assertEqual(rows.outcome.tolist(), [1.0])

    def test_a_touchdown_by_the_team_with_the_ball_counts_as_made(self):
        published, components, pbp = made_up_tables()
        pbp.loc[5, ["play_type", "touchdown", "td_team"]] = ["pass", 1.0, "DDD"]  # not marked converted
        plays, _ = cal.training_plays(published, components, pbp)
        rows, counts = cal.first_down_rows(plays)
        self.assertEqual(counts["of which touchdowns by the team with the ball"], 1)
        self.assertEqual(counts["touchdowns not marked as converted"], 1)
        self.assertEqual(rows.set_index("play_id").loc[3, "outcome"], 1.0)

    def test_a_touchdown_by_the_defense_is_not_made(self):
        published, components, pbp = made_up_tables()
        pbp.loc[5, ["play_type", "fourth_down_failed", "touchdown", "td_team"]] = ["pass", 1.0, 1.0, "CCC"]
        plays, _ = cal.training_plays(published, components, pbp)
        rows, counts = cal.first_down_rows(plays)
        self.assertEqual(counts["of which touchdowns by the team with the ball"], 0)
        self.assertEqual(rows.set_index("play_id").loc[3, "outcome"], 0.0)

    def test_field_goal_rows(self):
        rows, counts = cal.field_goal_rows(self.plays)
        self.assertEqual(counts["with a recorded result"], 1)
        self.assertEqual(rows.predicted.tolist(), [0.90])
        self.assertEqual(rows.outcome.tolist(), [1.0])

    def test_win_rows_use_the_action_taken(self):
        rows, counts = cal.win_rows(self.plays)
        self.assertEqual(counts["with a recorded action"], 2)
        self.assertEqual(counts["without one (no play, or another play type)"], 1)
        got = dict(zip(rows.play_id, zip(rows.predicted, rows.outcome)))
        self.assertEqual(got[1], (0.60, 0.0))  # AAA tried, go_wp 0.60, AAA lost
        self.assertEqual(got[2], (0.33, 1.0))  # BBB kicked, fg_wp 0.33, BBB won

    def test_a_tie_counts_as_half_a_win(self):
        published, components, pbp = made_up_tables()
        pbp.loc[5, "play_type"] = "punt"  # play G, in a tie game
        plays, _ = cal.training_plays(published, components, pbp)
        rows, counts = cal.win_rows(plays)
        self.assertEqual(counts["of which ties"], 1)
        self.assertEqual(rows.set_index("play_id").loc[3, "outcome"], 0.5)


class TestCalibration(unittest.TestCase):
    def test_a_worked_example(self):
        # Two games. nfl4th says 15% twice and 85% twice; three of the four come true.
        rows = pd.DataFrame(
            {
                "game_id": ["g1", "g1", "g2", "g2"],
                "predicted": [0.15, 0.85, 0.15, 0.85],
                "outcome": [0.0, 1.0, 1.0, 1.0],
            }
        )
        summary, bins = cal.calibrate(rows, n_boot=500, seed=3)
        self.assertEqual([(b["from"], b["plays"], b["games"]) for b in bins], [(0.1, 2, 2), (0.8, 2, 2)])
        self.assertAlmostEqual(bins[0]["came true"], 0.5)
        self.assertAlmostEqual(bins[0]["difference"], 0.35)
        self.assertAlmostEqual(bins[1]["difference"], 0.15)
        self.assertAlmostEqual(summary["nfl4th said"], 0.5)
        self.assertAlmostEqual(summary["came true"], 0.75)
        self.assertAlmostEqual(summary["calibration error"], (2 * 0.35 + 2 * 0.15) / 4)
        self.assertAlmostEqual(summary["Brier score"], (0.15**2 + 0.15**2 + 0.15**2 + 0.85**2) / 4)
        self.assertLessEqual(summary["range low"], summary["range high"])
        self.assertTrue(all(math.isfinite(summary[k]) for k in ("range low", "range high")))

    def test_numbers_that_come_true_as_often_as_they_say(self):
        rng = np.random.default_rng(0)
        pred = rng.uniform(0.05, 0.95, 20000)
        rows = pd.DataFrame(
            {
                "game_id": [f"g{i // 10}" for i in range(len(pred))],
                "predicted": pred,
                "outcome": (rng.uniform(size=len(pred)) < pred).astype(float),
            }
        )
        summary, _ = cal.calibrate(rows, n_boot=300, seed=4)
        self.assertLess(abs(summary["difference"]), 0.02)
        self.assertLess(summary["range low"], 0.0)
        self.assertGreater(summary["range high"], 0.0)

    def test_no_rows_stops_the_run(self):
        with self.assertRaises(ValueError):
            cal.calibrate(pd.DataFrame({"game_id": [], "predicted": [], "outcome": []}))

    def test_run_checks_and_report(self):
        plays, counts = made_up_plays()
        checks = cal.run_checks(plays, n_boot=100)
        self.assertEqual(set(checks), {"first down", "field goal", "win"})
        text = cal.report(checks, counts, cal.reproduction_counts(plays), {"started_utc": "2026-12-12 13:00"})
        self.assertIn("No 2026 play was used", text)
        for title in cal.TITLES.values():
            self.assertIn(title, text)


class TestPlotsAndReport(unittest.TestCase):
    def setUp(self):
        plays, self.counts = made_up_plays()
        self.reproduced = cal.reproduction_counts(plays)
        self.checks = cal.run_checks(plays, n_boot=100)

    def test_bins_carry_the_range_of_the_share_that_came_true(self):
        for b in self.checks["win"]["bins"]:
            self.assertLessEqual(b["came true low"], b["came true high"])

    def test_verdicts(self):
        s = {"plays": 100, "games": 10, "nfl4th said": 0.5, "came true": 0.6, "difference": 0.1,
             "range low": 0.02, "range high": 0.18}
        self.assertIn("more often than nfl4th said", cal.verdict("first down", s))
        self.assertIn("less often", cal.verdict("win", dict(s, difference=-0.1, **{"range low": -0.18, "range high": -0.02})))
        self.assertIn("no clear overall bias", cal.verdict("field goal", dict(s, **{"range low": -0.01})))
        # the side comes from the range, not from the point difference
        self.assertIn("more often", cal.verdict("win", dict(s, difference=-0.001)))

    def test_groups_from_few_games_show_no_range(self):
        few = {"games": cal.MIN_GAMES - 1, "range low": 0.96, "range high": 0.96}
        many = dict(few, games=cal.MIN_GAMES, **{"range low": -0.02})
        self.assertEqual(cal._range_cell(few), "too few games")
        self.assertEqual(cal._range_cell(many), "-2.0 to +96.0")
        # the made-up plays come from two games, so every group is too small for a range
        text = cal.report(self.checks, self.counts, self.reproduced, {"started_utc": "x"})
        self.assertIn("| too few games |", text)
        self.assertIn("too few games to judge", cal.verdict("win", dict(few, plays=9, **{
            "nfl4th said": 0.5, "came true": 0.6, "difference": 0.1})))

    def test_plots_and_both_reports(self):
        main, by_action = cal.figure_panels(self.checks)
        self.assertEqual(len(main), 3)
        with tempfile.TemporaryDirectory() as tmp:
            figures = {
                "main": cal.plot_calibration(main, Path(tmp, "a.png"), "made-up", note="MADE-UP DATA"),
                "by action": cal.plot_calibration(by_action, Path(tmp, "b.png"), "made-up"),
            }
            self.assertEqual(Path(tmp, "a.png").read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            page = cal.report_html(self.checks, self.counts, self.reproduced, {"started_utc": "x"}, figures)
            text = cal.report(self.checks, self.counts, self.reproduced, {"started_utc": "x"}, figures)
        self.assertEqual(page.count("data:image/png;base64,"), 2)
        self.assertIn("What we found", page)
        self.assertIn("<table>", page)
        self.assertIn("](a.png)", text)
        self.assertIn("No 2026 play was used", page)
        self.assertIn("is not reliable", page)


class TestFiles(unittest.TestCase):
    def test_check_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "a.txt").write_text("hello")
            want = {"a.txt": cal.sha256_of(Path(tmp, "a.txt"))}
            self.assertEqual(cal.check_files(tmp, want), {"a.txt": Path(tmp, "a.txt")})
            with self.assertRaises(ValueError):
                cal.check_files(tmp, {"a.txt": "0" * 64})
            with self.assertRaises(ValueError):
                cal.check_files(tmp, {"missing.txt": "0" * 64})

    @unittest.skipUnless(shutil.which("Rscript"), "R is not installed")
    def test_read_published_through_rscript(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "x.rds")
            subprocess.run(
                [
                    "Rscript",
                    "-e",
                    "saveRDS(data.frame(game_id = '2025_01_AAA_BBB', play_id = 5, "
                    "go_wp = 0.61, punt_wp = NA, fg_wp = 0.1 + 0.2), commandArgs(TRUE)[1])",
                    str(path),
                ],
                check=True,
                capture_output=True,
            )
            table, reader = cal.read_published(path)
        self.assertEqual(reader, "Rscript")
        self.assertEqual(table.game_id.tolist(), ["2025_01_AAA_BBB"])
        self.assertEqual(int(table.play_id[0]), 5)
        self.assertAlmostEqual(table.go_wp[0], 0.61)
        self.assertTrue(math.isnan(table.punt_wp[0]))
        self.assertEqual(table.fg_wp[0], 0.1 + 0.2)  # every digit survives: 0.30000000000000004

    def test_decimal_numbers_are_read_exactly(self):
        # the last three are win probabilities from the published file that pandas 2.3.2's own
        # reader gets one unit in the last place wrong
        texts = ["0.30000000000000004", "0.33333333333333331", "0.99999999999999989",
                 "0.20594463571121432", "0.69463808763267199", "0.30308577889025379"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "x.csv")
            path.write_text("id,wp\n" + "".join(f"{i},{t}\n" for i, t in enumerate(texts)) + "9,\n")
            table = cal._read_exact(path)
        self.assertEqual(table.wp.tolist()[:-1], [float(t) for t in texts])
        self.assertTrue(math.isnan(table.wp.tolist()[-1]))
        self.assertEqual(table.id.dtype.kind, "i")

    @unittest.skipUnless(shutil.which("Rscript"), "R is not installed")
    def test_r_errors_reach_the_reader(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "not_r.rds")
            path.write_text("not an R file")
            with self.assertRaises(RuntimeError) as caught:
                cal.read_published(path)
        self.assertIn("R could not read", str(caught.exception))


E1, E2 = "2014_01_SD_ARI", "2014_02_STL_TB"


def earlier_tables():
    """Made-up 2014 plays, with no success chances. Three of the five 2014 plays are selected.

    The play-by-play names the moved teams by their new abbreviations (LAC, LA), as the real
    files do; the made-up games.csv keeps the old ones (SD, STL).
    """
    published = pd.DataFrame(
        [
            # game, play, go_boost, go_wp, punt_wp, fg_wp
            (E1, 1, 0.0, 0.60, 0.50, 0.54),  # selected: LAC tries
            (E1, 2, 0.0, 0.30, NAN, 0.33),  # selected: ARI kicks
            (E1, 3, 0.0, 0.97, 0.90, 0.80),  # nearly decided
            (E2, 1, 0.0, 0.40, 0.41, NAN),  # try and punt only
            (E2, 2, 0.0, 0.50, 0.45, 0.40),  # selected: TB punts; it would fail the 2025 rule
            ("2026_01_EEE_FFF", 1, 0.0, 0.5, 0.4, 0.3),  # held out
        ],
        columns=["game_id", "play_id", "go_boost", "go_wp", "punt_wp", "fg_wp"],
    )
    # E1: ARI (home) lost 17 to 18; E2: TB (home) lost 17 to 19.
    pbp = pd.DataFrame(
        [
            (E1, 1.0, 4, "run", 1.0, 0.0, 0.0, None, None, "LAC", "ARI", "LAC", 17, 18, -1),
            (E1, 2.0, 4, "field_goal", 0.0, 0.0, 0.0, None, "made", "ARI", "ARI", "LAC", 17, 18, -1),
            (E1, 3.0, 4, "punt", 0.0, 0.0, 0.0, None, None, "LAC", "ARI", "LAC", 17, 18, -1),
            (E2, 1.0, 4, "punt", 0.0, 0.0, 0.0, None, None, "LA", "TB", "LA", 17, 19, -2),
            (E2, 2.0, 4, "punt", 0.0, 0.0, 0.0, None, None, "TB", "TB", "LA", 17, 19, -2),
        ],
        columns=cal.PBP_COLUMNS,
    )
    games = pd.DataFrame(
        [(E1, 2014, "ARI", "SD", 17, 18), (E2, 2014, "TB", "STL", 17, 19), ("2026_01_EEE_FFF", 2026, "FFF", "EEE", 3, 0)],
        columns=cal.GAMES_COLUMNS,
    )
    return published, pbp, games


class TestEarlierSeasons(unittest.TestCase):
    def setUp(self):
        self.published, self.pbp, self.games = earlier_tables()
        self.plays, self.counts = cal.training_plays(self.published, None, self.pbp, season=2014)

    def test_drop_held_out(self):
        kept = cal.drop_held_out(self.published)
        self.assertEqual(len(kept), 5)
        self.assertFalse(kept.game_id.str.startswith("2026").any())
        self.assertEqual(len(cal.drop_held_out(self.games)), 2)

    def test_a_held_out_season_stops_the_run(self):
        for season in (cal.HELD_OUT_SEASON, cal.HELD_OUT_SEASON + 1):
            with self.assertRaises(ValueError):
                cal.training_plays(self.published, None, self.pbp, season=season)

    def test_the_rule_without_success_chances(self):
        self.assertEqual(
            self.counts,
            {
                "published 2014 plays": 5,
                "not nearly decided": 4,
                "and offering two or three actions (selected plays)": 3,
            },
        )
        self.assertEqual(sorted(zip(self.plays.game_id, self.plays.play_id)), [(E1, 1), (E1, 2), (E2, 2)])
        self.assertTrue(self.plays.first_down_prob.isna().all())

    def test_the_2025_rule_is_unchanged(self):
        # the made-up 2025 tables still lose play E for its missing success chance
        plays, counts = made_up_plays()
        self.assertEqual(list(counts.values()), [6, 5, 4, 3])

    def test_win_rows_on_an_earlier_season(self):
        rows, counts = cal.win_rows(self.plays)
        got = dict(zip(zip(rows.game_id, rows.play_id), zip(rows.predicted, rows.outcome)))
        self.assertEqual(got[(E1, 1)], (0.60, 1.0))  # LAC tried and won 18 to 17
        self.assertEqual(got[(E1, 2)], (0.33, 0.0))  # ARI kicked and lost
        self.assertEqual(got[(E2, 2)], (0.45, 0.0))  # TB punted and lost
        self.assertEqual(counts["checked"], 3)

    def test_the_success_check_refuses_plays_without_success_chances(self):
        with self.assertRaises(ValueError):
            cal.run_checks(self.plays, n_boot=20)

    def test_win_check_gives_run_checks_numbers(self):
        plays, _ = made_up_plays()
        both = cal.run_checks(plays, n_boot=50)["win"]
        alone = cal.win_check(plays, n_boot=50)
        self.assertEqual(both["summary"], alone["summary"])
        self.assertEqual(both["bins"], alone["bins"])
        self.assertEqual(both["by action"], alone["by action"])

    def test_season_checks_pool_whole_games(self):
        other = self.plays.assign(game_id=self.plays.game_id.str.replace("2014", "2015", n=1))
        pooled, per_season = cal.season_checks({2014: self.plays, 2015: other}, n_boot=50)
        self.assertEqual(pooled["summary"]["plays"], 6)
        self.assertEqual(pooled["summary"]["games"], 4)
        self.assertEqual(sorted(per_season), [2014, 2015])
        self.assertEqual(per_season[2014]["summary"]["games"], 2)
        self.assertEqual(per_season[2014]["summary"], per_season[2015]["summary"])  # same plays, same seed

    def test_compare_with_earlier_study(self):
        mine = cal.compare_with_earlier_study({2014: self.counts}, {2014: self.plays}, {2014: (5, 3, 2)})
        self.assertEqual(mine, [{"season": 2014, "here": (5, 3, 2), "earlier study": (5, 3, 2), "same": True}])
        off = cal.compare_with_earlier_study({2014: self.counts}, {2014: self.plays}, {2014: (5, 4, 2)})
        self.assertFalse(off[0]["same"])
        none = cal.compare_with_earlier_study({2014: self.counts}, {2014: self.plays}, {})
        self.assertIsNone(none[0]["earlier study"])

    def test_moved_teams_are_the_same_teams(self):
        counts, differ = cal.compare_with_games(self.plays, self.games)
        self.assertEqual(counts["games"], 2)
        self.assertEqual(counts["with the same final score in both files"], 2)
        self.assertEqual(counts["with a moved team's old abbreviation in games.csv"], 2)
        self.assertEqual(counts["with any other team difference"], 0)
        self.assertEqual(len(differ), 0)

    def test_a_different_score_or_team_or_missing_game_is_reported(self):
        games = self.games.copy()
        games.loc[0, "home_score"] = 20
        games.loc[1, "home_team"] = "NO"
        counts, differ = cal.compare_with_games(self.plays, games)
        self.assertEqual(counts["with a different final score"], 1)
        self.assertEqual(counts["with any other team difference"], 1)
        self.assertEqual(sorted(differ.game_id), [E1, E2])
        self.assertEqual(counts["differing in any other way, each game once"], 2)
        both = self.games.copy()  # one game with a different score and a different team counts once
        both.loc[0, "home_score"] = 20
        both.loc[0, "home_team"] = "NO"
        counts, differ = cal.compare_with_games(self.plays, both)
        self.assertEqual(counts["differing in any other way, each game once"], 1)
        self.assertEqual(len(differ), 1)
        counts, differ = cal.compare_with_games(self.plays, self.games.iloc[[0]])
        self.assertEqual(counts["missing from games.csv"], 1)
        self.assertEqual(differ.game_id.tolist(), [E2])

    def test_two_final_scores_for_one_game_stop_the_run(self):
        plays = self.plays.copy()
        plays.loc[plays.game_id == E1, "home_score"] = [17, 21]
        with self.assertRaises(ValueError):
            cal.final_scores(plays)

    def test_not_offered(self):
        plays = self.plays.copy()
        plays.loc[(plays.game_id == E1) & (plays.play_id == 2), "action_taken"] = cal.PUNT  # no punt_wp
        got = cal.not_offered(plays)
        self.assertEqual(list(zip(got.game_id, got.play_id, got.action_taken)), [(E1, 2, cal.PUNT)])
        self.assertEqual(cal.win_rows(plays)[1]["action taken but not offered by nfl4th"], 1)

    def test_small_helpers(self):
        self.assertEqual(cal._pp_fine(-0.0004), "-0.04")
        self.assertEqual(cal._pp_fine(0.012), "+1.2")
        self.assertAlmostEqual(cal.chance_of_misses(11, 1), 1 - 0.95**11)
        self.assertAlmostEqual(cal.chance_of_misses(11, 0), 1.0)
        base = {"range low": -0.01, "range high": 0.01}
        self.assertEqual(cal.side_of_zero(base), "across")
        self.assertEqual(cal.side_of_zero(dict(base, **{"range high": -0.001})), "below")
        self.assertEqual(cal.side_of_zero(dict(base, **{"range low": 0.001})), "above")
        self.assertEqual(cal.season_span([2016, 2014, 2015]), "2014 to 2016")
        self.assertEqual(cal.season_span([2019]), "2019")
        # A gap is listed, never shown as an unbroken span (code review, 14 Dec).
        self.assertEqual(cal.season_span([2019, 2016]), "2016 and 2019")
        self.assertEqual(cal.season_span([2014, 2015, 2017]), "2014, 2015 and 2017")
        self.assertEqual(cal.season_label(list(range(2014, 2025))), "2014_2024")
        self.assertEqual(cal.season_label([2019, 2016]), "2016_2019")
        self.assertEqual(cal.season_label([2014, 2015, 2017]), "2014_2015_2017")
        self.assertEqual(cal.season_label([2019]), "2019")

    def test_check_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp, "a.txt")
            a.write_text("hello")
            want = {"a.txt": cal.sha256_of(a)}
            self.assertEqual(cal.check_paths({"a.txt": a}, want), want)
            for paths, expected in (
                ({"a.txt": a}, {"a.txt": "0" * 64}),  # wrong fingerprint
                ({"a.txt": Path(tmp, "gone.txt")}, want),  # missing file
                ({"b.txt": a}, want),  # no recorded fingerprint
            ):
                with self.assertRaises(ValueError):
                    cal.check_paths(paths, expected)

    def test_every_earlier_season_has_a_recorded_fingerprint_and_count(self):
        for season in cal.EARLIER_SEASONS:
            self.assertIn(f"play_by_play_{season}.parquet", cal.EARLIER_SHA256)
            self.assertIn(season, cal.EARLIER_STUDY_COUNTS)
        self.assertNotIn(f"play_by_play_{cal.HELD_OUT_SEASON}.parquet", cal.EARLIER_SHA256)

    def test_report_and_plots(self):
        other = self.plays.assign(game_id=self.plays.game_id.str.replace("2014", "2015", n=1))
        plays = {2014: self.plays, 2015: other}
        counts = {2014: self.counts, 2015: {k.replace("2014", "2015"): v for k, v in self.counts.items()}}
        pooled, per_season = cal.season_checks(plays, n_boot=50)
        earlier = cal.compare_with_earlier_study(counts, plays)  # the real counts: they differ
        games = pd.concat([self.games, self.games.assign(game_id=self.games.game_id.str.replace("2014", "2015", n=1))])
        games_counts, games_differ = cal.compare_with_games(pd.concat(plays.values()), games)
        dropped = cal.not_offered(pd.concat(plays.values()))
        files = {"pre_computed_go_boost.rds": "a" * 64}
        run = {"started_utc": "2026-12-14 12:00"}
        main, by_season = cal.season_panels(pooled, per_season)
        self.assertEqual([p[0] for p in by_season], ["2014", "2015"])
        with tempfile.TemporaryDirectory() as tmp:
            figures = {
                "main": cal.plot_calibration(main, Path(tmp, "m.png"), "made-up", note="MADE-UP DATA"),
                "by season": cal.plot_calibration(
                    main[:3], Path(tmp, "s.png"), "made-up", note="MADE-UP DATA", columns=2
                ),
            }
            self.assertEqual(Path(tmp, "s.png").read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
        text = cal.report_seasons(
            pooled, per_season, counts, earlier, games_counts, games_differ, dropped, files, run,
            figures, byline="A made-up byline.",
        )
        self.assertIn("2014 to 2015", text.split("\n")[0])
        self.assertIn("A made-up byline.", text)
        self.assertIn("No 2026 play was used", text)
        self.assertIn("## What we found", text)
        self.assertIn("too few games to judge", text)  # two games a season, four in all
        by_action = next(line for line in text.split("\n") if line.startswith("- **By the action taken.**"))
        self.assertIn("come from too few games to judge", by_action)  # said even when no range is judged
        self.assertIn("The counts differ from the earlier study's in 2014", text)
        self.assertIn("](m.png)", text)
        self.assertIn("| 2014 to 2015, pooled |", text)
        self.assertNotIn("going for it", text)


class TestNotebook(unittest.TestCase):
    def test_the_notebook_matches_the_module(self):
        saved = bn.NOTEBOOK.read_text()
        self.assertEqual(saved, bn.text_of(bn.build()), "run calibration/build_notebook.py")

    def test_the_notebook_carries_the_module_and_ends_the_runtime(self):
        nb = json.loads(bn.NOTEBOOK.read_text())
        code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertEqual(code[1], bn.WRITEFILE + bn.MODULE.read_text())
        self.assertIn("runtime.unassign()", code[-1])

    def test_no_install_command(self):
        text = bn.NOTEBOOK.read_text()
        for word in ("pip install", "!pip", "%pip", "install.packages"):
            self.assertNotIn(word, text)


if __name__ == "__main__":
    unittest.main()
