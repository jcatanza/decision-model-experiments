"""Tests of batch4_full_check.py's arithmetic, with made-up readings. They run no model.

    uvx --offline --with pandas --with numpy --with matplotlib --with torch python -I -m unittest discover -s tests
"""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from decision_model import batch4_full_check as fc  # noqa: E402
from decision_model import layer_record as lr  # noqa: E402
from decision_model import rows as dr  # noqa: E402
from test_fit_frozen_heads import SIGNAL_LAYER, made_up_numbers  # noqa: E402
from test_rows import made_up_table  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None

try:
    import numpy  # noqa: F401

    HAVE_NUMPY = True
except ImportError:
    HAVE_NUMPY = False


def gaps(batch, kept, batch_limit=1.0, kept_limit=0.5):
    return {"gaps": {lr.BATCH: {"logits": batch, "limit": batch_limit}, lr.KEPT: {"logits": kept, "limit": kept_limit}}}


class TestChecks(unittest.TestCase):
    def test_expected_calls(self):
        # 3,355 plays: 419 full calls and one of 3; 5 warm-up calls; 100 timed plays; two conditions.
        counts = {c: {"full calls": 419, "plays in the last, part-filled call": 3, "warm-up calls": 5,
                      "timed plays, one at a time": 100} for c in "AB"}
        self.assertEqual(fc.expected_calls(counts), 2 * (419 + 1 + 5 + 100))
        counts["A"]["plays in the last, part-filled call"] = 0  # no part-filled call
        self.assertEqual(fc.expected_calls(counts), 2 * 525 - 1)
        counts["B"]["timed plays, one at a time"] = 3  # 3 held-out plays: 3 warm-up calls, not 5
        self.assertEqual(fc.expected_calls(counts), 524 + (419 + 1 + 3 + 3))

    def test_limits_held(self):
        self.assertTrue(fc.limits_held({"letter scores": gaps(0.75, 0.0)}))
        self.assertTrue(fc.limits_held({"letter scores": gaps(1.0, 0.5)}))  # at the limit holds
        self.assertFalse(fc.limits_held({"letter scores": gaps(1.125, 0.0)}))
        self.assertFalse(fc.limits_held({"letter scores": gaps(0.0, 0.625)}))
        proof = gaps(0.02, 0.0, batch_limit=0.01, kept_limit=0.01)
        self.assertFalse(fc.limits_held({"letter scores": gaps(0.75, 0.0), lr.PROOF_RECORD: proof}))

    def test_bill(self):
        out = fc.bill(clocked=1.4538, billed=1.43, spent_before=4.20, cap=9.0, cu_per_hour=2.73)
        self.assertAlmostEqual(out["clock minus bill, units"], 0.0238)
        low, high = out["clock minus bill, units, low and high"]
        self.assertAlmostEqual(low, 0.0138)
        self.assertAlmostEqual(high, 0.0338)
        self.assertAlmostEqual(out["clock minus bill, minutes, low and high"][0], 0.0138 / 2.73 * 60)
        self.assertAlmostEqual(out["batch after the full run"], 5.63)

    def test_against_trial(self):
        def check(largest, batch, hidden):
            return {"letter scores": {"largest letter score": largest, **gaps(batch, 0.0)},
                    "hidden numbers, in a batch against alone": hidden}
        out = fc.against_trial({"0.8B": check(21.375, 0.75, {"24": 0.8125})},
                               {"checks": {"0.8B": check(21.375, 0.75, {"24": 0.8125})}})
        self.assertEqual(out["0.8B"]["largest letter score"], {"full": 21.375, "trial": 21.375})
        self.assertEqual(out["0.8B"][lr.BATCH], {"full": 0.75, "trial": 0.75})
        self.assertTrue(out["0.8B"]["hidden numbers, in a batch against alone, same as the trial"])
        out = fc.against_trial({"0.8B": check(21.375, 0.75, {"24": 0.75})},
                               {"checks": {"0.8B": check(21.375, 0.75, {"24": 0.8125})}})
        self.assertFalse(out["0.8B"]["hidden numbers, in a batch against alone, same as the trial"])


@unittest.skipUnless(HAVE_NUMPY, "needs numpy")
class TestRanges(unittest.TestCase):
    def test_mean_with_range(self):
        # Two games: one play of 1.0 points in the first, two plays of 4.0 in the second.
        plays = {"a": {"game_id": "g1"}, "b": {"game_id": "g2"}, "c": {"game_id": "g2"}}
        per_play = {"a": {"points": 1.0}, "b": {"points": 4.0}, "c": {"points": 4.0}}
        out = fc.mean_with_range(per_play, plays)
        self.assertEqual((out["plays"], out["games"]), (3, 2))
        self.assertAlmostEqual(out["points given up"], 3.0)  # every play counts the same
        self.assertGreaterEqual(out["range low"], 1.0)
        self.assertLessEqual(out["range high"], 4.0)
        self.assertLess(out["range low"], out["range high"])

    def test_a_constant_has_no_spread(self):
        plays = {k: {"game_id": f"g{i}"} for i, k in enumerate("abcd")}
        out = fc.mean_with_range({k: {"points": 0.25} for k in plays}, plays)
        self.assertAlmostEqual(out["range low"], 0.25)
        self.assertAlmostEqual(out["range high"], 0.25)


class TestDecisionCosts(unittest.TestCase):
    def test_against_batch_3(self):
        batch3 = {
            "seconds": {"prediction": 0.4 * 651 + 0.5},  # 0.5 seconds outside the calls
            "decisions": {"seconds_mean": 0.4, "decisions": 651},
            "card_energy": {"wh_per_decision, prediction": 0.005},  # 18 joules
            "data": {"recording the training plays' numbers": {"plays": 100, "seconds": 8.0, "card_wh": 0.1}},
        }

        def part(seconds, joules, plays):
            return {"plays": plays, "calls": plays, "seconds per play": seconds, "seconds per call, mean": seconds,
                    "card_j per play, counter": joules, "card_j per play, power trace": joules * 0.99}

        block = {
            "recording, batches of 8": part(0.04, 1.8, 3355),
            "latency timing, one play at a time": part(0.2, 9.0, 100),
            lr.PER_DECISION: {"batches of 8": {"usd": 1e-6, "input tokens": 150.0},
                              "one at a time": {"usd": 2e-6, "input tokens": 150.0}},
        }
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for key in lr.MODEL_ORDER:
                (folder / lr.model_folder(key)).mkdir()
                # The whole recording phase: 3,355 plays in 167.75 seconds and 1.7 Wh by the trace.
                phases = {"record_condB": {"seconds": 167.75, "card_wh, power trace": 1.7}}
                (folder / lr.model_folder(key) / "metrics.json").write_text(
                    json.dumps({"by condition": {"B": block}, "phases": phases}))
            (folder / "batch3.json").write_text(json.dumps(batch3))
            out = fc.decision_costs(folder, folder / "batch3.json")
        reference = out["batch 3's frozen model"]
        self.assertAlmostEqual(reference["one at a time"]["card_j, power trace"], 18.0)
        self.assertAlmostEqual(reference["batches of 8"]["seconds"], 0.08)
        self.assertAlmostEqual(reference["batches of 8"]["card_j, power trace"], 3.6)
        one = out["models"]["0.8B, Condition B"]["one at a time"]
        self.assertAlmostEqual(one["seconds against batch 3's"], 0.5)
        self.assertAlmostEqual(one["card energy against batch 3's, power trace"], 9.0 * 0.99 / 18.0)
        self.assertAlmostEqual(reference["one at a time"]["scoring phase's seconds outside its calls"], 0.5)
        batched = out["models"]["9B, Condition B"]["batches of 8"]
        self.assertEqual(batched["decisions"], 3355)
        self.assertAlmostEqual(batched["seconds"], 0.04)  # the calls' own windows
        self.assertAlmostEqual(batched["seconds, whole phase"], 0.05)  # 167.75 / 3,355
        self.assertAlmostEqual(batched["seconds against batch 3's, whole phase"], 0.05 / 0.08)
        self.assertAlmostEqual(batched["card_j, power trace, whole phase"], 1.7 * 3600 / 3355)
        self.assertAlmostEqual(batched["card energy against batch 3's, power trace, whole phase"], 1.7 * 3600 / 3355 / 3.6)

    def test_a_missing_trace_gives_none(self):
        batch3 = {"seconds": {"prediction": 1.0}, "decisions": {"seconds_mean": 0.4, "decisions": 2},
                  "card_energy": {"wh_per_decision, prediction": 0.005},
                  "data": {"recording the training plays' numbers": {"plays": 100, "seconds": 8.0, "card_wh": 0.1}}}
        block = {
            "recording, batches of 8": {"plays": 16, "calls": 2, "seconds per play": 0.04, "seconds per call, mean": 0.32,
                                        "card_j per play, counter": None, "card_j per play, power trace": None},
            "latency timing, one play at a time": {"calls": 0},  # no timed call ran
            lr.PER_DECISION: {"batches of 8": {"usd": 1e-6, "input tokens": 150.0},
                              "one at a time": {"usd": None, "input tokens": None}},
        }
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for key in lr.MODEL_ORDER:
                (folder / lr.model_folder(key)).mkdir()
                phases = {"record_condB": {"seconds": 0.7, "card_wh, power trace": None}}
                (folder / lr.model_folder(key) / "metrics.json").write_text(
                    json.dumps({"by condition": {"B": block}, "phases": phases}))
            (folder / "batch3.json").write_text(json.dumps(batch3))
            out = fc.decision_costs(folder, folder / "batch3.json")
        entry = out["models"]["4B, Condition B"]
        self.assertIsNone(entry["one at a time"]["seconds against batch 3's"])
        self.assertIsNone(entry["batches of 8"]["card energy against batch 3's, power trace, whole phase"])
        self.assertAlmostEqual(entry["batches of 8"]["seconds against batch 3's, whole phase"], 0.7 / 16 / 0.08)


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TestReadingMode(unittest.TestCase):
    def test_the_held_out_numbers_alone_move_the_score(self):
        """Batch 3's numbers and the run's agree on every training play and differ on every
        held-out play, so the two heads that train on either score alike on the same numbers."""
        import torch

        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            table, _ = made_up_table(n_games=30)
            rows = dr.make_rows(table, trial_plays=5, condition="B")
            sha = dr.write_rows(rows, str(folder / "rows_2025_condB.jsonl"))
            numbers = made_up_numbers(rows, SIGNAL_LAYER, 8, seed=5)
            held = torch.tensor([row["split"] == "heldout" for row in rows])
            ours = numbers.clone()
            ours[held] += 2.0 * torch.randn(int(held.sum()), 8, generator=torch.Generator().manual_seed(1))
            lr.save_numbers(folder / "run" / lr.model_folder("4B") / "condB", [r["play_key"] for r in rows],
                            [r["split"] for r in rows], [40] * len(rows), {32: ours}, model_key="4B",
                            condition="B", rows_sha256=sha)
            torch.save({"train_keys": [r["play_key"] for r, h in zip(rows, held) if not h], "train": numbers[~held],
                        "score_keys": [r["play_key"] for r, h in zip(rows, held) if h], "score": numbers[held]},
                       folder / "features.pt")
            out = fc.reading_mode_check(folder / "run", folder / "features.pt", rows, table)
        counts = out["plays with identical numbers, by split"]
        self.assertEqual(counts["train"]["identical"], counts["train"]["plays"])
        self.assertEqual(counts["heldout"]["identical"], 0)
        points = {name: entry["points given up"] for name, entry in out["points given up, by the numbers each head trains and scores on"].items()}
        self.assertEqual(len(points), 4)
        for score_from in ("batch 3's", "batch 4's"):
            self.assertAlmostEqual(points[f"trains on batch 3's, scores on {score_from}"],
                                   points[f"trains on batch 4's, scores on {score_from}"])


if __name__ == "__main__":
    unittest.main()
