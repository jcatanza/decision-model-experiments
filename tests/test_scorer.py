"""Tests for the decision model's scorer. They use made-up plays only and call no model.

    uvx --offline --with pandas --with numpy --with matplotlib python -I -m unittest discover -s tests

One test compares the heuristic rules' port with the earlier study's own program at commit
aab8729. It looks for that study's folder checkpoint7/nfl-fourth-down in EARLIER_STUDY_DIR, or
else beside this repository, and is skipped when it is absent. It reads only that program.
"""

import copy
import hashlib
import importlib.util
import itertools
import json
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from decision_model import scorer as sc  # noqa: E402

NAN = float("nan")
TRY, FG, PUNT = sc.TRY, sc.FIELD_GOAL, sc.PUNT
ALL3, TWO = [TRY, FG, PUNT], [TRY, FG]
RULES_EVIDENCE_SHA256 = "af8bddf97bd3d5108b66ed9ef52959aa68e0a9fbd1d49a23df4e69a1dae18115"  # at aab8729


def earlier_study():
    """The earlier study's folder checkpoint7/nfl-fourth-down, or None."""
    env = os.environ.get("EARLIER_STUDY_DIR")
    path = Path(env) if env else (
        ROOT.parent / "energy-efficient-ai-nfl-fourth-down-decisions" / "checkpoint7" / "nfl-fourth-down"
    )
    return path if (path / "rules_page" / "rules_evidence.py").is_file() else None


def made_up_table():
    """Four made-up plays. A, B and C are held out; D is a training play.

    A: try 50%, field goal 44%, punt 40%; best try; gap 6 points, clear; the coach punted.
    B: try 30%, field goal 33%, no punt; best field goal; gap 3, between; no coach action.
    C: try 45%, field goal 40%, punt 46%; best punt; gap 1, close; the coach tried, late and
       trailing by 7, so the heuristic rules try too.
    D: try 50%, field goal 40%; best try; a training play.
    """
    return pd.DataFrame(
        [
            # play_key, game, kind, options, gold, go_wp, fg_wp, punt_wp, coach,
            # quarter, seconds left in it, to go, yards to the goal line, score difference
            ("G1:1", "G1", "clear", ALL3, TRY, 0.50, 0.44, 0.40, PUNT, 1, 600, 1, 60, 0),
            ("G1:2", "G1", "between", TWO, FG, 0.30, 0.33, NAN, None, 2, 400, 7, 25, -3),
            ("G2:1", "G2", "close", ALL3, PUNT, 0.45, 0.40, 0.46, TRY, 4, 200, 8, 70, -7),
            ("G3:1", "G3", "clear", TWO, TRY, 0.50, 0.40, NAN, TRY, 3, 100, 2, 35, 0),
        ],
        columns=[
            "play_key", "game_id", "kind", "options", "gold", "go_wp", "fg_wp", "punt_wp", "action_taken",
            "qtr", "quarter_seconds_remaining", "ydstogo", "yardline_100", "score_differential",
        ],
    )


def made_up_rows():
    split = {"G1": "heldout", "G2": "heldout", "G3": "train"}
    return [
        {"play_key": r.play_key, "game_id": r.game_id, "split": split[r.game_id], "trial": False,
         "state": "made up", "options": [{"name": a, "description": a} for a in r.options],
         "gold": r.gold, "train_order": list(r.options)}
        for r in made_up_table().itertuples()
    ]


def pred(key, order, probs, calibrated=None):
    return {"play_key": key, "order": order, "probs": probs, "probs_calibrated": calibrated,
            "seconds": 0.5, "prompt_tokens": 120}


def made_up_predictions(calibrated=False):
    """A: try in one order, punt in the other. B: a tie between try and the field goal in both
    orders. C: punt, in one order only. D: a training play, left out."""
    p = [
        pred("G1:1", ALL3, {TRY: 0.7, FG: 0.2, PUNT: 0.1}, {TRY: 0.3, FG: 0.5, PUNT: 0.2}),
        pred("G1:1", [PUNT, FG, TRY], {TRY: 0.2, FG: 0.1, PUNT: 0.7}, {TRY: 0.2, FG: 0.1, PUNT: 0.7}),
        pred("G1:2", TWO, {TRY: 0.5, FG: 0.5}, {TRY: 0.4, FG: 0.6}),
        pred("G1:2", [FG, TRY], {TRY: 0.5 + 1e-12, FG: 0.5}, {TRY: 0.4, FG: 0.6}),
        pred("G2:1", ALL3, {TRY: 0.3, FG: 0.1, PUNT: 0.6}, {TRY: 0.3, FG: 0.1, PUNT: 0.6}),
        pred("G3:1", TWO, {TRY: 0.9, FG: 0.1}, {TRY: 0.9, FG: 0.1}),
    ]
    if not calibrated:
        for x in p:
            x["probs_calibrated"] = None
    return p


def run(predictions, table=None, rows=None):
    table = made_up_table() if table is None else table
    return sc.score(table, made_up_rows() if rows is None else rows, predictions)


class TestOneChoice(unittest.TestCase):
    def test_choice_and_ties(self):
        self.assertEqual(sc.choice({TRY: 0.6, FG: 0.4}), (TRY,))
        self.assertEqual(sc.choice({PUNT: 0.5, TRY: 0.5}), (TRY, PUNT))
        self.assertEqual(sc.choice({TRY: 0.5, FG: 0.5 - 1e-10}), (TRY, FG))  # within 1e-9
        self.assertEqual(sc.choice({TRY: 0.5, FG: 0.5 - 1e-8}), (TRY,))

    def test_points_given_up(self):
        wp = {TRY: 0.50, FG: 0.44, PUNT: 0.40}
        self.assertEqual(sc.points_given_up(wp, (TRY,)), 0.0)
        self.assertAlmostEqual(sc.points_given_up(wp, (PUNT,)), 10.0)
        self.assertAlmostEqual(sc.points_given_up(wp, (FG, PUNT)), 8.0)


class TestScore(unittest.TestCase):
    def setUp(self):
        self.r = run(made_up_predictions())
        self.ways = self.r["ways of choosing"]

    def test_the_worked_example(self):
        m = self.ways[sc.MODEL_RAW]
        # A: (0 + 10) / 2 = 5; B: a tie in each order, (3 + 0) / 2 = 1.5; C: 0
        self.assertEqual(m["plays"], 3)
        self.assertEqual(m["games"], 2)
        self.assertAlmostEqual(m["points given up"], (5 + 1.5 + 0) / 3)
        self.assertAlmostEqual(m["best action chosen"], (0.5 + 0.5 + 1) / 3)
        self.assertAlmostEqual(m["by kind"]["clear"]["points given up"], 5)
        self.assertAlmostEqual(m["by kind"]["between"]["points given up"], 1.5)
        self.assertAlmostEqual(m["by kind"]["close"]["points given up"], 0)
        self.assertEqual([m["by kind"][k]["plays"] for k in sc.KINDS], [1, 1, 1])
        self.assertEqual(m["play-order pairs"], 5)
        self.assertEqual(m["ties"], 2)

    def test_order_consistency(self):
        oc = self.ways[sc.MODEL_RAW]["order consistency"]
        self.assertEqual(oc, {"plays with two or more orders": 2, "same choice in every order": 1})
        self.assertEqual(self.r["plays by number of orders"], {"1": 1, "2": 2})

    def test_training_plays_are_left_out(self):
        self.assertEqual(self.r["predictions"], 6)
        self.assertEqual(self.r["predictions on training plays, left out"], 1)
        self.assertEqual(self.r["held-out plays in the rows file"], 3)
        self.assertEqual(self.r["held-out plays scored"], 3)

    def test_the_comparison_rows(self):
        coach = self.ways[sc.COACHES]
        self.assertEqual(self.r[sc.NO_COACH], 1)  # B
        self.assertEqual(self.r[sc.COACH_NOT_OFFERED], 0)
        self.assertEqual(coach["plays"], 2)
        self.assertAlmostEqual(coach["points given up"], (10 + 1) / 2)  # A punted, C tried
        self.assertAlmostEqual(self.ways[sc.MODEL_ON_COACH_PLAYS]["points given up"], (5 + 0) / 2)
        rules = self.ways[sc.RULES]  # A: 4th and 1, try; B: the opponent's 25, field goal; C: late, try
        self.assertAlmostEqual(rules["points given up"], (0 + 0 + 1) / 3)
        self.assertAlmostEqual(rules["best action chosen"], 2 / 3)
        always = self.ways[sc.ALWAYS_TRY]
        self.assertAlmostEqual(always["points given up"], (0 + 3 + 1) / 3)
        self.assertEqual(always["plays"], 3)
        self.assertNotIn(sc.MODEL_CALIBRATED, self.ways)
        self.assertIsNone(self.r["calibration changes the chosen action"])

    def test_calibrated_probabilities_are_scored_apart(self):
        r = run(made_up_predictions(calibrated=True))
        raw, cal = r["ways of choosing"][sc.MODEL_RAW], r["ways of choosing"][sc.MODEL_CALIBRATED]
        self.assertAlmostEqual(raw["points given up"], (5 + 1.5 + 0) / 3)
        self.assertAlmostEqual(cal["points given up"], ((6 + 10) / 2 + 0 + 0) / 3)
        self.assertEqual(cal["ties"], 0)
        ch = r["calibration changes the chosen action"]
        self.assertEqual(ch["plays"], 2)
        self.assertEqual(ch["play-order pairs"], 3)  # A in its first order, B in both
        self.assertEqual(
            ch["pairs"],
            [{"play_key": "G1:1", "order": ALL3}, {"play_key": "G1:2", "order": [FG, TRY]},
             {"play_key": "G1:2", "order": TWO}],
        )

    def test_the_report(self):
        r = run(made_up_predictions(calibrated=True))
        text = sc.markdown(r)
        for name in r["ways of choosing"]:
            self.assertIn(f"| {name} |", text)
        self.assertIn("| Decision model, raw probabilities | 3 | 2.17 | 0.00 (1) | 1.50 (1) | 5.00 (1) | 67% |", text)
        self.assertIn("Plays without a coach action", text)
        self.assertIn("calibration changes the chosen action: 2", text)
        json.loads(json.dumps(r))  # the results are plain JSON


class TestBrokenInput(unittest.TestCase):
    def broken(self, change, table=None, rows=None):
        p = made_up_predictions()
        change(p)
        with self.assertRaises(ValueError):
            run(p, table, rows)

    def test_broken_predictions_stop_the_run(self):
        self.broken(lambda p: p[0].update(play_key="G9:9"))  # not in the rows file
        self.broken(lambda p: p[0].update(order=[TRY, FG]))  # not an order of the three actions
        self.broken(lambda p: p[0].update(probs={TRY: 0.7, FG: 0.3}))  # no punt
        self.broken(lambda p: p[0].update(probs={TRY: NAN, FG: 0.2, PUNT: 0.1}))
        self.broken(lambda p: p[0].update(probs={TRY: "0.7", FG: 0.2, PUNT: 0.1}))
        self.broken(lambda p: p.append(copy.deepcopy(p[0])))  # the same play and order twice
        self.broken(lambda p: p[0].pop("seconds"))
        self.broken(lambda p: p[0].update(probs_calibrated={TRY: 0.7, FG: 0.2, PUNT: 0.1}))  # only some

    def test_no_held_out_play_stops_the_run(self):
        self.broken(lambda p: p.__delitem__(slice(0, 5)))

    def test_a_missing_held_out_play_stops_the_run(self):
        with self.assertRaisesRegex(ValueError, "cover 2 of the 3 held-out plays.*G2:1"):
            run([p for p in made_up_predictions() if p["play_key"] != "G2:1"])

    def test_the_trial_s_plays_alone_are_enough(self):
        rows = made_up_rows()
        rows[0]["trial"] = rows[1]["trial"] = True
        some = [p for p in made_up_predictions() if p["play_key"] in ("G1:1", "G1:2")]
        self.assertEqual(run(some, rows=rows)["held-out plays scored"], 2)
        with self.assertRaisesRegex(ValueError, "cover 1 of the 3"):
            run(some[:2], rows=rows)

    def test_rows_that_disagree_with_the_plays_stop_the_run(self):
        rows = made_up_rows()
        rows[0]["gold"] = PUNT
        self.broken(lambda p: None, rows=rows)

    def test_a_missing_input_of_the_heuristic_rules_stops_the_run(self):
        table = made_up_table()
        table.loc[1, "ydstogo"] = NAN
        self.broken(lambda p: None, table=table)


class TestHeuristicRules(unittest.TestCase):
    @staticmethod
    def play(quarter=1, seconds=600, to_go=5, yards=60, diff=0, offered=ALL3):
        return {"quarter": quarter, "quarter_seconds": seconds, "ydstogo": to_go, "yardline_100": yards,
                "score_differential": diff, "offered": set(offered)}

    def test_each_rule(self):
        p = self.play
        self.assertEqual(sc.rules_choice(p(to_go=1, yards=90)), TRY)  # rule 1
        self.assertEqual(sc.rules_choice(p(to_go=3, yards=20)), TRY)  # rule 2
        self.assertEqual(sc.rules_choice(p(to_go=10, yards=45)), TRY)  # rule 3
        self.assertEqual(sc.rules_choice(p(to_go=11, yards=45)), PUNT)  # rule 3
        self.assertEqual(sc.rules_choice(p(to_go=7, yards=35, offered=TWO)), FG)  # rule 4
        self.assertEqual(sc.rules_choice(p(to_go=8, yards=80)), PUNT)  # rule 5
        self.assertEqual(sc.rules_choice(p(to_go=6, yards=55)), TRY)  # rule 5's exception
        self.assertEqual(sc.rules_choice(p(to_go=8, yards=70, quarter=4, seconds=300, diff=-4)), TRY)  # rule 6
        self.assertEqual(sc.rules_choice(p(to_go=8, yards=70, quarter=4, seconds=301, diff=-4)), PUNT)
        self.assertEqual(sc.rules_choice(p(to_go=8, yards=70, quarter=4, seconds=300, diff=-3)), PUNT)

    @unittest.skipUnless(earlier_study(), "the earlier study's folder is not here")
    def test_the_port_matches_rules_evidence(self):
        folder = earlier_study()
        path = folder / "rules_page" / "rules_evidence.py"
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), RULES_EVIDENCE_SHA256,
                         "rules_evidence.py differs from commit aab8729")
        saved_path, had = list(sys.path), "build_cases" in sys.modules
        before, sys.dont_write_bytecode = sys.dont_write_bytecode, True
        try:  # rules_evidence.py puts its cases folder on the path and imports build_cases
            spec = importlib.util.spec_from_file_location("earlier_rules_evidence", path)
            rev = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(rev)
        finally:
            sys.dont_write_bytecode = before
            sys.path[:] = saved_path
            if not had:
                sys.modules.pop("build_cases", None)
        n = 0
        for quarter, seconds, to_go, yards, diff, offered in itertools.product(
            (3, 4), (120, 300, 301), (1, 2, 3, 4, 6, 7, 10, 11, 15), range(1, 100), (-9, -4, -3, 0, 5), (ALL3, TWO)
        ):
            p = self.play(quarter, seconds, to_go, yards, diff, offered)
            self.assertEqual(sc.rules_choice(p), rev.rules_choice(p), p)
            n += 1
        self.assertEqual(n, 2 * 3 * 9 * 99 * 5 * 2)


if __name__ == "__main__":
    unittest.main()
