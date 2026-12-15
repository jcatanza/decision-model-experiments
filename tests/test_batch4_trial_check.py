"""Tests of batch4_trial_check.py's arithmetic, with made-up readings. They run no model.

    uvx --offline --with pandas --with numpy --with matplotlib --with torch python -I -m unittest discover -s tests
"""

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from decision_model import batch4_trial_check as tc  # noqa: E402


def made_up_rows(train, heldout, trial):
    rows = [{"play_key": f"2025_01_X_Y:{i}", "game_id": "2025_01_X_Y", "split": "train", "trial": False} for i in range(train)]
    rows += [{"play_key": f"2025_02_X_Y:{i}", "game_id": "2025_02_X_Y", "split": "heldout", "trial": False} for i in range(heldout)]
    rows += [{"play_key": f"2025_03_X_Y:{i}", "game_id": "2025_03_X_Y", "split": "heldout", "trial": True} for i in range(trial)]
    return rows


def made_up_model(key="4B"):
    """A trial of 28 plays per condition: three full calls of 8 and one of 4, then 1 warm-up and 2
    timed calls. Each full call takes 0.4 to 0.6 seconds."""
    calls, phases = [], {}
    for condition in ("A", "B"):
        calls += [
            {"model": key, "condition": condition, "phase": "recording", "batch_size": 8, "seconds": 0.5},
            {"model": key, "condition": condition, "phase": "recording", "batch_size": 8, "seconds": 0.4},
            {"model": key, "condition": condition, "phase": "recording", "batch_size": 8, "seconds": 0.6},
            {"model": key, "condition": condition, "phase": "recording", "batch_size": 4, "seconds": 0.3},
            {"model": key, "condition": condition, "phase": "warm-up", "batch_size": 1, "seconds": 0.2},
            {"model": key, "condition": condition, "phase": "latency", "batch_size": 1, "seconds": 0.1},
            {"model": key, "condition": condition, "phase": "latency", "batch_size": 1, "seconds": 0.3},
        ]
        phases[f"record_cond{condition}"] = {"seconds": 1.8 + 0.2}  # 0.2 seconds outside the calls
        phases[f"save_cond{condition}"] = {"seconds": 0.28}  # 28 plays
        phases[f"latency_cond{condition}"] = {"seconds": 0.6 + 0.1}
    phases.update({"download": {"seconds": 10.0}, "idle": {"seconds": 30.0}, "load": {"seconds": 5.0},
                   "reading_check": {"seconds": 2.0}})
    total = sum(p["seconds"] for p in phases.values()) + 1.0  # 1 second between phases
    metrics = {"model": {"key": key, "hidden": 16, "layers recorded": [1, 2]}, "phases": phases,
               "this model, all phases": {"seconds": total}}
    return metrics, calls


class TestChecks(unittest.TestCase):
    def test_bfloat16_step(self):
        self.assertEqual(tc.bfloat16_step(21.375), 0.125)  # 16 to 32
        self.assertEqual(tc.bfloat16_step(40.0), 0.25)  # 32 to 64
        self.assertEqual(tc.bfloat16_step(-70.0), 0.5)  # 64 to 128
        self.assertEqual(tc.bfloat16_step(0.0), 0.0)

    def test_64_itself_passes(self):
        # The flag marks where the step doubles to 0.5, and it doubles at 64 itself.
        self.assertEqual(tc.bfloat16_step(64.0), 0.5)
        self.assertEqual(tc.bfloat16_step(63.75), 0.25)
        self.assertTrue(tc.passes_64(64.0))
        self.assertTrue(tc.passes_64(-64.0))
        self.assertFalse(tc.passes_64(63.75))
        self.assertFalse(tc.passes_64(23.75))  # the full run's largest letter score

    def test_letter_score_gaps(self):
        good = {"play_key": "a", "probs": {"x": 0.5, "y": 0.25, "z": 0.25}}
        broken = {"play_key": "b", "probs": {"x": 0.5, "y": float("nan"), "z": 0.5}}
        missing = {"play_key": "c", "probs": None}
        gap, bad = tc.letter_score_gaps([good, broken, missing])
        self.assertAlmostEqual(gap, math.log(2))
        self.assertEqual(bad, ["b", "c"])


class TestPrediction(unittest.TestCase):
    def test_full_run_counts(self):
        rows = made_up_rows(train=20, heldout=5, trial=3)
        counts = tc.full_run_counts({"A": rows, "B": rows})
        self.assertEqual(counts["A"]["plays"], 28)
        self.assertEqual(counts["A"]["full calls"], 3)
        self.assertEqual(counts["A"]["plays in the last, part-filled call"], 4)
        self.assertEqual(counts["A"]["timed plays, one at a time"], 8)  # all 8 held-out plays, under 100

    def test_full_run_counts_refuses_2026(self):
        rows = made_up_rows(1, 1, 0) + [{"play_key": "2026_01_X_Y:1", "game_id": "2026_01_X_Y", "split": "train", "trial": False}]
        with self.assertRaises(ValueError):
            tc.full_run_counts({"A": rows})

    def test_predict_model_scales_each_phase(self):
        metrics, calls = made_up_model()
        counts = tc.full_run_counts({c: made_up_rows(20, 5, 3) for c in "AB"})  # 28 plays: 3 full calls and 4 plays
        central = tc.predict_model(metrics, calls, counts, "central")
        # 3 full calls at the mean 0.5 s, the part-filled call at the trial's 0.3 s, 0.2 s outside.
        self.assertAlmostEqual(central["record_condA"], 3 * 0.5 + 0.3 + 0.2)
        # The trial saved 28 plays in 0.28 s; the full run saves 28 too.
        self.assertAlmostEqual(central["save_condA"], 0.28)
        # 1 warm-up call of 0.2 s, 8 timed plays at the mean 0.2 s, 0.1 s outside.
        self.assertAlmostEqual(central["latency_condA"], 0.2 + 8 * 0.2 + 0.1)
        self.assertAlmostEqual(central["between phases"], 1.0)
        self.assertEqual(central["download"], 10.0)
        low = tc.predict_model(metrics, calls, counts, "low")
        self.assertAlmostEqual(low["record_condA"], 3 * 0.4 + 0.3 + 0.2)
        high = tc.predict_model(metrics, calls, counts, "high")
        self.assertAlmostEqual(high["record_condA"], 3 * 0.6 * 1.1 + 0.3 * 1.1 + 0.2)
        self.assertAlmostEqual(high["latency_condA"], 0.2 * 1.1 + 8 * 0.3 * 1.1 + 0.1)
        self.assertAlmostEqual(high["download"], 20.0)
        self.assertAlmostEqual(high["save_condA"], 0.84)

    def test_leftover_larger_than_the_trial_part_call(self):
        metrics, calls = made_up_model()
        counts = tc.full_run_counts({c: made_up_rows(20, 5, 5) for c in "AB"})  # 30 plays: 3 full calls and 6 plays
        central = tc.predict_model(metrics, calls, counts, "central")
        self.assertAlmostEqual(central["record_condA"], 3 * 0.5 + 0.5 + 0.2)  # 6 plays: a full call's time

    def test_no_full_call_is_refused(self):
        metrics, calls = made_up_model()
        calls = [c for c in calls if not (c["phase"] == "recording" and c["batch_size"] == 8)]
        counts = tc.full_run_counts({c: made_up_rows(20, 5, 3) for c in "AB"})
        with self.assertRaises(ValueError):
            tc.predict_model(metrics, calls, counts, "central")

    def test_ratio_and_blank_cells(self):
        self.assertIsNone(tc._ratio(None, 1.0))
        self.assertIsNone(tc._ratio(1.0, 0.0))
        self.assertEqual(tc._numbers([{"w": "1.5"}, {"w": ""}, {"w": "2"}], "w"), [1.5, 2.0])

    def test_budget_and_guard(self):
        prediction = {"cases": {"central": {"compute units, billed": 1.5, "compute units, clocked": 1.45}}}
        out = tc.budget(prediction, spent_before=4.2, cap=9.0, code_cap=6.0)
        self.assertAlmostEqual(out["left"], 4.8)
        self.assertTrue(out["cases"]["central"]["fits in the units left"])
        self.assertAlmostEqual(out["clocked units the guard allows with this spent-before"], 1.8)
        self.assertTrue(out["cases"]["central"]["passes the notebook guard"])
        prediction["cases"]["central"]["compute units, clocked"] = 1.85
        self.assertFalse(tc.budget(prediction, 4.2, 9.0, 6.0)["cases"]["central"]["passes the notebook guard"])


if __name__ == "__main__":
    unittest.main()
