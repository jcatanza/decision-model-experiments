"""Tests for the run report. They use made-up plays only and call no model.

    uvx --offline --with pandas --with numpy --with matplotlib python -I -m unittest discover -s tests
"""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from calibration import nfl4th_calibration as cal  # noqa: E402
from decision_model import run_report as rr  # noqa: E402
from decision_model import scorer as sc  # noqa: E402

TRY, FG, PUNT = sc.TRY, sc.FIELD_GOAL, sc.PUNT


def play(game, kind="close", gold=TRY, wp=None, coach=TRY, **situation):
    """A made-up play: 4th and 2 at the opponent's 30, early, tied, unless situation says otherwise."""
    p = {
        "game_id": game, "kind": kind, "gold": gold, "coach": coach,
        "options": [TRY, FG, PUNT],
        "wp": wp or {TRY: 0.60, FG: 0.55, PUNT: 0.50},
        "qtr": 1, "quarter_seconds_remaining": 900, "ydstogo": 2, "yardline_100": 30, "score_differential": 0,
    }
    p.update(situation)
    return p


def prediction(key, probs, order=(TRY, FG, PUNT), calibrated=None):
    return {"play_key": key, "order": list(order), "probs": probs, "probs_calibrated": calibrated,
            "seconds": 0.2, "prompt_tokens": 270}


class PairedDifferenceTests(unittest.TestCase):
    # Game G1 holds plays 1 and 2, game G2 holds play 3. The model minus the other way gives
    # -1, -1 and +2 points, so the mean over the three plays is 0.
    plays = {"p1": {"game_id": "G1"}, "p2": {"game_id": "G1"}, "p3": {"game_id": "G2"}}
    a = {"p1": {"points": 1.0}, "p2": {"points": 0.0}, "p3": {"points": 3.0}}
    b = {"p1": {"points": 2.0}, "p2": {"points": 1.0}, "p3": {"points": 1.0}}

    def test_the_mean_is_over_plays_and_the_range_holds_it(self):
        d = rr.paired_difference(self.a, self.b, self.plays, n_boot=500, seed=1)
        self.assertEqual((d["plays"], d["games"]), (3, 2))
        self.assertAlmostEqual(d["difference"], 0.0)
        self.assertLessEqual(d["range low"], 0.0)
        self.assertGreaterEqual(d["range high"], 0.0)
        # Drawing G1 twice gives -1; G2 twice gives +2; one of each gives 0. All lie in [-1, 2].
        self.assertGreaterEqual(d["range low"], -1.0)
        self.assertLessEqual(d["range high"], 2.0)

    def test_a_way_that_is_always_better_is_below_zero_in_every_redraw(self):
        better = {k: {"points": v["points"] - 0.5} for k, v in self.b.items()}
        d = rr.paired_difference(better, self.b, self.plays, n_boot=200, seed=1)
        self.assertAlmostEqual(d["difference"], -0.5)
        self.assertEqual(d["share of redraws below zero"], 1.0)

    def test_only_shared_plays_count(self):
        d = rr.paired_difference(self.a, {"p3": self.b["p3"]}, self.plays, n_boot=100, seed=1)
        self.assertEqual(d["plays"], 1)
        self.assertAlmostEqual(d["difference"], 2.0)
        with self.assertRaises(ValueError):
            rr.paired_difference(self.a, {}, self.plays)


class WaysAndMissesTests(unittest.TestCase):
    def setUp(self):
        self.plays = {
            # Trying is best by 5 points over the field goal and 10 over the punt.
            "k1": play("G1"),
            # Late, trailing by 7, 4th and 8 at own 40: the rules try; the field goal is best.
            "k2": play("G2", kind="clear", gold=FG, wp={TRY: 0.20, FG: 0.30, PUNT: 0.10}, coach=PUNT,
                       qtr=4, quarter_seconds_remaining=120, ydstogo=8, yardline_100=60, score_differential=-7),
        }
        self.by_play = {
            "k1": [prediction("k1", {TRY: 0.7, FG: 0.2, PUNT: 0.1})],
            "k2": [prediction("k2", {TRY: 0.6, FG: 0.3, PUNT: 0.1})],
        }

    def test_each_way_scores_its_own_choice(self):
        ways = rr.ways_per_play(self.by_play, self.plays)
        self.assertNotIn(sc.MODEL_CALIBRATED, ways)
        model, rules, coaches = ways[sc.MODEL_RAW], ways[sc.RULES], ways[sc.COACHES]
        self.assertAlmostEqual(model["k1"]["points"], 0.0)
        self.assertAlmostEqual(model["k2"]["points"], 10.0)  # tried: 0.30 - 0.20
        self.assertAlmostEqual(rules["k2"]["points"], 10.0)  # rule 6: late and trailing by 4 or more
        self.assertAlmostEqual(coaches["k2"]["points"], 20.0)  # punted: 0.30 - 0.10
        self.assertEqual(ways[sc.ALWAYS_TRY]["k2"]["best"], 0.0)

    def test_a_kind_with_no_plays_is_left_out(self):
        ways = rr.ways_per_play(self.by_play, self.plays)
        out = rr.comparisons(ways, self.plays, n_boot=50, seed=1)["model minus the heuristic rules"]
        self.assertEqual(sorted(out), ["all plays", "clear", "close"])  # no "between" play

    def test_a_repeated_order_or_a_disagreeing_row_stops_it(self):
        rows = [{"play_key": k, "split": "heldout", "trial": False, "gold": p["gold"],
                 "options": [{"name": a} for a in p["options"]]} for k, p in self.plays.items()]
        preds = [self.by_play["k1"][0], self.by_play["k2"][0]]
        self.assertEqual(sorted(rr.held_out_predictions(rows, preds, self.plays)), ["k1", "k2"])
        with self.assertRaises(ValueError):
            rr.held_out_predictions(rows, preds + [self.by_play["k1"][0]], self.plays)
        with self.assertRaisesRegex(ValueError, "cover 1 of the 2 held-out plays"):
            rr.held_out_predictions(rows, preds[:1], self.plays)
        rows[0]["gold"] = PUNT
        with self.assertRaises(ValueError):
            rr.held_out_predictions(rows, preds, self.plays)

    def test_the_biggest_miss_comes_first(self):
        ways = rr.ways_per_play(self.by_play, self.plays)
        misses = rr.biggest_misses(self.by_play, self.plays, ways[sc.MODEL_RAW])
        self.assertEqual([m["play_key"] for m in misses], ["k2", "k1"])
        self.assertEqual(misses[0]["chosen"], TRY)
        self.assertEqual(misses[0]["nfl4th's best"], FG)
        self.assertAlmostEqual(misses[0]["model's probability"], 0.6)


class CalibrationRowsTests(unittest.TestCase):
    def test_orders_are_averaged_and_a_tie_counts_its_share(self):
        plays = {"k1": play("G1", gold=TRY), "k2": play("G2", gold=FG)}
        by_play = {
            # Two orders; the model says trying at 0.8 and then 0.6, and trying is best.
            "k1": [prediction("k1", {TRY: 0.8, FG: 0.1, PUNT: 0.1}),
                   prediction("k1", {TRY: 0.6, FG: 0.3, PUNT: 0.1}, order=(FG, TRY, PUNT))],
            # A tie of trying and the field goal; the field goal is best, so half a hit.
            "k2": [prediction("k2", {TRY: 0.45, FG: 0.45, PUNT: 0.10})],
        }
        rows = rr.calibration_rows(by_play, plays, "probs").set_index("play_key")
        self.assertAlmostEqual(rows.loc["k1", "predicted"], 0.7)
        self.assertAlmostEqual(rows.loc["k1", "outcome"], 1.0)
        self.assertAlmostEqual(rows.loc["k2", "predicted"], 0.45)
        self.assertAlmostEqual(rows.loc["k2", "outcome"], 0.5)

    def test_the_plot_takes_the_models_labels(self):
        plays = {f"k{i}": play(f"G{i % 6}") for i in range(30)}
        by_play = {k: [prediction(k, {TRY: 0.5 + i / 70, FG: 0.3, PUNT: 0.2 - i / 70})] for i, k in enumerate(plays)}
        checks = rr.calibration_checks(by_play, plays, n_boot=50, seed=1)
        self.assertEqual(list(checks), ["raw"])
        with tempfile.TemporaryDirectory() as tmp:
            path = cal.plot_calibration(
                [("Raw", *checks["raw"])], Path(tmp, "c.png"), "made-up", note="MADE-UP DATA", labels=rr.PLOT_LABELS
            )
            self.assertGreater(path.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
