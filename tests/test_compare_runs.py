"""Tests for the comparison of several runs. They use made-up plays only and call no model.

    uvx --offline --with pandas --with numpy --with matplotlib python -I -m unittest discover -s tests

The worked example uses the scorer tests' made-up plays. Three are held out:
    G1:1 (clear)   try 50%, field goal 44%, punt 40%: best try.
    G1:2 (between) try 30%, field goal 33%: best field goal.
    G2:1 (close)   try 45%, field goal 40%, punt 46%: best punt.

Points given up per play, by run:
    condA_seed1: field goal 6.0, field goal 0.0, punt 0.0  -> mean 2.0
    condA_seed2: try 0.0,        try 3.0,        punt 0.0  -> mean 1.0
    condB_seed1: try 0.0,        field goal 0.0, punt 0.0  -> mean 0.0
    condB_seed2: try 0.0,        field goal 0.0, try 1.0   -> mean 1/3
Condition A's mean over its seeds is 3.0, 1.5 and 0.0 on the three plays, 1.5 overall; Condition
B's is 0.0, 0.0 and 0.5, 1/6 overall. A minus B is 4/3.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from decision_model import compare_runs as cr  # noqa: E402
from decision_model import scorer as sc  # noqa: E402
from test_scorer import ALL3, FG, PUNT, TRY, TWO, made_up_rows, made_up_table, pred  # noqa: E402

PICK = {TRY: {TRY: 0.8, FG: 0.1, PUNT: 0.1}, FG: {TRY: 0.1, FG: 0.8, PUNT: 0.1}, PUNT: {TRY: 0.1, FG: 0.1, PUNT: 0.8}}


def picks(g11, g12, g21):
    two = {a: p for a, p in PICK[g12].items() if a != PUNT}
    return [pred("G1:1", ALL3, PICK[g11]), pred("G1:2", TWO, two), pred("G2:1", ALL3, PICK[g21])]


RUNS = [
    ("condA_seed1", "A", 1, picks(FG, FG, PUNT)),
    ("condA_seed2", "A", 2, picks(TRY, TRY, PUNT)),
    ("condB_seed1", "B", 1, picks(TRY, FG, PUNT)),
    ("condB_seed2", "B", 2, picks(TRY, FG, TRY)),
]


class WorkedExampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rows = made_up_rows()
        cls.results, cls.checks = cr.compare(made_up_table(), {"A": rows, "B": rows}, RUNS)

    def test_each_run_scores_its_own_plays(self):
        runs = self.results["runs"]
        self.assertAlmostEqual(runs["condA_seed1"]["points given up"], 2.0)
        self.assertAlmostEqual(runs["condA_seed2"]["points given up"], 1.0)
        self.assertAlmostEqual(runs["condB_seed1"]["points given up"], 0.0)
        self.assertAlmostEqual(runs["condB_seed2"]["points given up"], 1 / 3)
        self.assertEqual(runs["condA_seed1"]["plays"], 3)  # the training play G3:1 is left out

    def test_a_condition_is_the_mean_over_its_seeds(self):
        a, b = self.results["conditions"]["A"], self.results["conditions"]["B"]
        self.assertAlmostEqual(a["mean over seeds"]["points given up"], 1.5)
        self.assertAlmostEqual(b["mean over seeds"]["points given up"], 1 / 6)
        for got, want in zip(a["seed means, lowest and highest"], (1.0, 2.0)):
            self.assertAlmostEqual(got, want)
        self.assertEqual(a["seeds"], [1, 2])
        self.assertAlmostEqual(a["mean over seeds"]["by kind"]["clear"]["points given up"], 3.0)

    def test_condition_a_minus_condition_b(self):
        d = self.results["Condition A minus Condition B"]
        self.assertAlmostEqual(d["all plays"]["difference"], 4 / 3)
        self.assertEqual((d["all plays"]["plays"], d["all plays"]["games"]), (3, 2))
        self.assertAlmostEqual(d["close"]["difference"], -0.5)
        self.assertAlmostEqual(d["between"]["difference"], 1.5)

    def test_seed_agreement(self):
        self.assertEqual(self.results["conditions"]["A"]["seed agreement"]["same action from every seed"], 1)
        self.assertEqual(self.results["conditions"]["B"]["seed agreement"]["same action from every seed"], 2)

    def test_each_condition_against_the_rules_and_the_others(self):
        versus = self.results["conditions"]["B"]["paired differences"]
        rules = self.results["other ways of choosing"][sc.RULES]["points given up"]
        self.assertAlmostEqual(
            versus["model minus the heuristic rules"]["all plays"]["difference"], 1 / 6 - rules
        )
        self.assertIn("model minus always trying for a first down", versus)
        self.assertEqual(self.results["other ways of choosing"][sc.COACHES]["plays"], 2)  # G1:2 has no coach

    def test_calibration_pools_the_seeds(self):
        summary, _ = self.checks["A"]
        self.assertIsNotNone(summary)
        self.assertIn("calibration, seeds pooled (each play counts once per seed)", self.results["conditions"]["A"])

    def test_a_run_that_chose_differently_across_orders_is_refused(self):
        rows = made_up_rows()
        mixed = picks(TRY, FG, PUNT) + [pred("G1:1", [PUNT, FG, TRY], PICK[FG])]
        with self.assertRaisesRegex(ValueError, "differently in different orders"):
            cr.compare(made_up_table(), {"A": rows, "B": rows}, RUNS[:3] + [("condB_seed2", "B", 2, mixed)])


DESIGN_RUNS = [
    ("unsloth_seed1", "unsloth", 1, picks(TRY, FG, PUNT)),
    ("unsloth_seed2", "unsloth", 2, picks(TRY, FG, TRY)),
    ("letter_seed1", "letter", 1, picks(FG, FG, PUNT)),
    ("letter_seed2", "letter", 2, picks(TRY, TRY, PUNT)),
    ("untrained", "untrained", None, picks(TRY, TRY, TRY)),
]


class DesignTests(unittest.TestCase):
    """Batch 3: the same worked example, with designs in place of conditions."""

    @classmethod
    def setUpClass(cls):
        cls.results, cls.checks = cr.compare_designs(made_up_table(), made_up_rows(), DESIGN_RUNS)

    def test_panel_titles_are_short_and_cover_every_design(self):
        self.assertEqual(set(cr.DESIGN_PANELS), set(cr.DESIGN_NAMES))
        for title in cr.DESIGN_PANELS.values():
            self.assertLessEqual(len(title), cr.PANEL_TITLE_LIMIT, title)

    def test_designs_are_means_over_their_seeds(self):
        designs = self.results["designs"]
        self.assertEqual(list(designs), ["unsloth", "letter", "untrained"])  # the report's order
        self.assertAlmostEqual(designs["letter"]["mean over seeds"]["points given up"], 1.5)
        self.assertAlmostEqual(designs["unsloth"]["mean over seeds"]["points given up"], 1 / 6)
        self.assertEqual(designs["untrained"]["seeds"], [None])
        self.assertEqual(self.results["runs"]["untrained"]["design"], "untrained")

    def test_the_differences_that_apply(self):
        self.assertAlmostEqual(self.results["letter minus unsloth"]["all plays"]["difference"], 4 / 3)
        self.assertIn("untrained minus letter", self.results)
        self.assertNotIn("frozen minus unsloth", self.results)  # no frozen-model runs here
        self.assertEqual(self.results["other ways of choosing"][sc.COACHES]["plays"], 2)

    def test_an_unknown_design_is_refused(self):
        with self.assertRaisesRegex(ValueError, "unknown designs"):
            cr.compare_designs(made_up_table(), made_up_rows(), DESIGN_RUNS + [("condA_seed1", "A", 1, picks(FG, FG, FG))])

    def test_the_design_plot_is_written(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "points.png"
            cr.plot_points(json.loads(json.dumps(self.results)), path)
            self.assertGreater(path.stat().st_size, 1000)


class GuardTests(unittest.TestCase):
    def test_parse_run(self):
        self.assertEqual(cr.parse_run("condA_seed3407=x/p.jsonl"), ("condA_seed3407", "A", 3407, "x/p.jsonl"))
        self.assertEqual(cr.parse_run("letter_seed3408=p"), ("letter_seed3408", "letter", 3408, "p"))
        self.assertEqual(cr.parse_run("unsloth_seed3407=p"), ("unsloth_seed3407", "unsloth", 3407, "p"))
        self.assertEqual(cr.parse_run("untrained=p"), ("untrained", "untrained", None, "p"))
        for bad in ("condC_seed1=x", "condA_seed1", "condA=x", "condA_seed1=", "letter=x", "untrained_seed1=x",
                    "frozen_seed1="):
            with self.assertRaises(ValueError):
                cr.parse_run(bad)

    def test_runs_must_cover_the_same_plays_and_both_conditions(self):
        rows = made_up_rows()
        short = picks(TRY, FG, PUNT)[:2]
        with self.assertRaisesRegex(ValueError, "cover 2 of the 3 held-out plays"):
            cr.compare(made_up_table(), {"A": rows, "B": rows}, RUNS[:3] + [("condB_seed2", "B", 2, short)])
        # Every run short of the same play: comparing the runs with each other cannot see it.
        all_short = [(name, group, seed, preds[:2]) for name, group, seed, preds in RUNS]
        with self.assertRaisesRegex(ValueError, "cover 2 of the 3 held-out plays"):
            cr.compare(made_up_table(), {"A": rows, "B": rows}, all_short)
        for row in rows[:2]:  # a trial run beside full ones
            row["trial"] = True
        with self.assertRaisesRegex(ValueError, "same held-out plays"):
            cr.compare(made_up_table(), {"A": rows, "B": rows}, RUNS[:3] + [("condB_seed2", "B", 2, short)])
        with self.assertRaisesRegex(ValueError, "both conditions"):
            cr.compare(made_up_table(), {"A": rows, "B": rows}, RUNS[:2])
        with self.assertRaisesRegex(ValueError, "twice"):
            cr.compare(made_up_table(), {"A": rows, "B": rows}, RUNS + RUNS[:1])

    def test_the_plot_is_written(self):
        rows = made_up_rows()
        results, _ = cr.compare(made_up_table(), {"A": rows, "B": rows}, RUNS)
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "points.png"
            cr.plot_points(json.loads(json.dumps(results)), path)
            self.assertGreater(path.stat().st_size, 1000)


if __name__ == "__main__":
    unittest.main()
