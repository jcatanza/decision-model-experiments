"""Tests of batch4_full_check.py's arithmetic, with made-up readings. They run no model.

    uvx --offline --with pandas --with numpy --with matplotlib --with torch python -I -m unittest discover -s tests
"""

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from decision_model import batch4_full_check as fc  # noqa: E402
from decision_model import fit_frozen_heads as ff  # noqa: E402
from decision_model import layer_record as lr  # noqa: E402
from decision_model import rows as dr  # noqa: E402
from decision_model import run_metrics as rm  # noqa: E402
from decision_model import scorer as sc  # noqa: E402
import test_fit_frozen_heads as tf  # noqa: E402  (a module, so its test classes do not run twice)
from test_fit_frozen_heads import FAST, LAYERS, SIGNAL_LAYER, made_up_numbers  # noqa: E402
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
            # per_decision_block leaves out a mode with no calls
            lr.PER_DECISION: {"batches of 8": {"usd": 1e-6, "input tokens": 150.0}},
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
        self.assertIsNone(entry["one at a time"]["usd"])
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
            # A held-out-alone run that read the held-out plays as batch 3 did, in reverse order.
            back = [i for i, h in enumerate(held) if h][::-1]
            lr.save_numbers(folder / "alone" / lr.model_folder("4B") / "condB", [rows[i]["play_key"] for i in back],
                            ["heldout"] * len(back), [40] * len(back), {32: numbers[back]}, model_key="4B",
                            condition="B", rows_sha256=sha)
            with_alone = fc.reading_mode_check(folder / "run", folder / "features.pt", rows, table, folder / "alone")
        alike = with_alone["held-out plays, the held-out-alone run against batch 3"]
        self.assertEqual((alike["identical"], alike["largest difference"]), (alike["plays"], 0.0))
        found = {name: entry["points given up"] for name, entry in with_alone["points given up, by the numbers each head trains and scores on"].items()}
        self.assertEqual(len(found), 6)
        for train_from in ("batch 3's", "batch 4's"):
            self.assertEqual(found[f"trains on {train_from}, scores on the held-out-alone run's"],
                             found[f"trains on {train_from}, scores on batch 3's"])
        counts = out["plays with identical numbers, by split"]
        self.assertEqual(counts["train"]["identical"], counts["train"]["plays"])
        self.assertEqual(counts["heldout"]["identical"], 0)
        points = {name: entry["points given up"] for name, entry in out["points given up, by the numbers each head trains and scores on"].items()}
        self.assertEqual(len(points), 4)
        for score_from in ("batch 3's", "batch 4's"):
            self.assertAlmostEqual(points[f"trains on batch 3's, scores on {score_from}"],
                                   points[f"trains on batch 4's, scores on {score_from}"])



class TestHeldOutAloneRun(unittest.TestCase):
    """heldout_alone_checks and alone_costs on a made-up held-out-alone run of 3 held-out plays."""

    def make_folder(self, folder, batch_size=1, recorded=3):
        folder = Path(folder)
        (folder / "finished.json").write_text(json.dumps({"status": "ok"}))
        (folder / "versions.json").write_text(json.dumps({"modules, SHA-256": {"layer_record.py": "ab"}}))
        (folder / "batch_metrics.json").write_text(json.dumps({
            "mode": "heldout_alone", "models": [], "seconds": {"wall, settings cell to the last model": 120.0},
            "cost": {"compute_units_run": 0.1}, "card_energy": {"readings": 10}}))
        for key in lr.MODEL_ORDER:
            model = folder / lr.model_folder(key)
            model.mkdir()
            calls = [{"phase": "recording", "condition": c, "batch_size": batch_size} for c in lr.CONDITIONS for _ in range(3)]
            (model / "calls.jsonl").write_text("".join(json.dumps(call) + "\n" for call in calls))
            block = {
                f"recording, {lr.ONE_AT_A_TIME}": {"plays": 3, "calls": 3, "seconds per play": 0.2, "seconds per call, mean": 0.2,
                                                   "card_j per play, counter": 9.0, "card_j per play, power trace": 9.0},
                lr.PER_DECISION: {lr.ONE_AT_A_TIME: {"usd": 2e-6, "input tokens": 150.0}},
            }
            phases = {f"record_cond{c}": {"seconds": 0.75, "card_wh, power trace": 0.0075} for c in lr.CONDITIONS}
            (model / "metrics.json").write_text(json.dumps({"by condition": {c: block for c in lr.CONDITIONS}, "phases": phases}))
        conditions = {c: {"plays recorded": recorded, "plays with probabilities": recorded, "plays missing": [],
                          "plays with broken probabilities": []} for c in lr.CONDITIONS}
        return {"finished.json": "ok", "models": {key: {"conditions": conditions} for key in lr.MODEL_ORDER}}

    def check(self, **kw):
        rows = {c: [{"split": "heldout"}] * 3 + [{"split": "train"}] * 5 for c in lr.CONDITIONS}
        with tempfile.TemporaryDirectory() as folder:
            records = self.make_folder(folder, **kw)
            with mock.patch.object(fc.tc, "records_check", lambda *args: records), \
                    mock.patch.object(fc.tc, "reading_checks", lambda metrics: {"letter scores": gaps(0.25, 0.0)}):
                return fc.heldout_alone_checks(folder, rows)

    def test_every_held_out_play_once_and_alone(self):
        out = self.check()
        self.assertTrue(out["every call read one play"])
        self.assertTrue(out["every held-out play recorded"])
        self.assertTrue(out["every limit held"])
        self.assertEqual(out["calls"]["4B"], {"calls": 6, "calls expected": 6, "calls reading more than one play": 0,
                                              "calls outside the recording": 0})
        self.assertAlmostEqual(out["minutes, clocked"], 2.0)
        self.assertEqual(out["mode"], "heldout_alone")

    def test_a_call_of_8_or_a_missing_play_is_flagged(self):
        self.assertFalse(self.check(batch_size=8)["every call read one play"])
        self.assertFalse(self.check(recorded=2)["every held-out play recorded"])

    def test_a_run_that_did_not_read_one_at_a_time_gives_no_cost(self):
        with tempfile.TemporaryDirectory() as folder:
            self.make_folder(folder)
            path = Path(folder) / lr.model_folder("4B") / "metrics.json"
            metrics = json.loads(path.read_text())
            metrics["by condition"]["B"]["recording, batches of 2"] = metrics["by condition"]["B"].pop(f"recording, {lr.ONE_AT_A_TIME}")
            path.write_text(json.dumps(metrics))
            self.assertEqual(fc.alone_costs(folder, "4B", "B", {"seconds": 0.4, "card_j, power trace": 18.0}),
                             {"read one at a time": False})

    def write_fit(self, folder, top, heads, costs=None):
        """A made-up comparison.json: the given top-level entries, heads (named "h" unless named), the
        rows files' SHA-256 and the decision costs of the made-up run (make_folder's), unless costs
        says otherwise."""
        cost = {lr.ONE_AT_A_TIME: {"usd": 2e-6, "input tokens": 150.0}} if costs is None else costs
        Path(folder).mkdir()
        (Path(folder) / "comparison.json").write_text(json.dumps({
            "rows files SHA-256": {"A": "a" * 64, "B": "b" * 64},
            "cost against quality": {f"{key}, Condition {c}": {"points given up, best layer": 0.2, **cost}
                                     for key in lr.MODEL_ORDER for c in lr.CONDITIONS},
            **top, "heads": [{"head": "h", **head} for head in heads]}))

    def test_the_fits_must_name_the_runs_given(self):
        rows_sha256 = {"A": "a" * 64, "B": "b" * 64}
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            run, held = folder / "full_run", folder / "alone_run"
            for made in (run, held):
                made.mkdir()
                self.make_folder(made)
            self.write_fit(folder / "old", {}, [{"head": "h"}])  # written before the fitter named its runs
            self.write_fit(folder / "grouped", {"held-out numbers from": "full_run"}, [{"held-out numbers from": None}])
            self.write_fit(folder / "alone", {"held-out numbers from": "alone_run", "training numbers from": "full_run"},
                           [{"held-out numbers from": "alone_run"}])
            self.write_fit(folder / "trial", {"held-out numbers from": "trial_run"}, [{"held-out numbers from": None}])
            for grouped in ("old", "grouped"):
                fc.check_fits(folder / grouped, run, rows_sha256, folder / "alone", held)
                fc.check_fits(folder / grouped, run, rows_sha256)  # without the held-out-alone run, --heads is still checked
            for grouped, alone, message in (("alone", "alone", "--heads holds"), ("trial", "alone", "--heads holds"),
                                            ("grouped", "grouped", "--heads-alone holds"), ("grouped", "old", "did not train")):
                with self.subTest(grouped=grouped, alone=alone), self.assertRaisesRegex(ValueError, message):
                    fc.check_fits(folder / grouped, run, rows_sha256, folder / alone, held)
            with self.assertRaisesRegex(ValueError, "--heads holds"):
                fc.check_fits(folder / "trial", run, rows_sha256)

    def test_the_fits_must_hold_the_runs_content_and_rows_files(self):
        rows_sha256 = {"A": "a" * 64, "B": "b" * 64}
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            run, held = folder / "full_run", folder / "alone_run"
            for made in (run, held):
                made.mkdir()
                self.make_folder(made)
            named = {"held-out numbers from": "full_run"}
            self.write_fit(folder / "grouped", named, [{"held-out numbers from": None}])
            # Another run's costs under the right folder name: the names pass, the content does not.
            self.write_fit(folder / "copied", named, [{"held-out numbers from": None}],
                           costs={lr.ONE_AT_A_TIME: {"usd": 3e-6, "input tokens": 150.0}})
            (folder / "bare").mkdir()  # a fit that recorded no decision costs
            (folder / "bare" / "comparison.json").write_text(json.dumps({**named, "rows files SHA-256": rows_sha256,
                                                                         "heads": [{"held-out numbers from": None}]}))
            fc.check_fits(folder / "grouped", run, rows_sha256)
            with self.assertRaisesRegex(ValueError, "differ from full_run's"):
                fc.check_fits(folder / "copied", run, rows_sha256)
            with self.assertRaisesRegex(ValueError, "are not recorded"):
                fc.check_fits(folder / "bare", run, rows_sha256)
            with self.assertRaisesRegex(ValueError, "other rows files"):
                fc.check_fits(folder / "grouped", run, {"A": "a" * 64, "B": "c" * 64})
            # A fit keeps the costs of its chosen models only; the run may hold more.
            path = folder / "grouped" / "comparison.json"
            fit = json.loads(path.read_text())
            fit["cost against quality"] = {k: v for k, v in fit["cost against quality"].items() if k.startswith("4B")}
            path.write_text(json.dumps(fit))
            fc.check_fits(folder / "grouped", run, rows_sha256)

    def test_the_two_fits_must_hold_the_same_heads(self):
        rows_sha256 = {"A": "a" * 64, "B": "b" * 64}
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            run, held = folder / "full_run", folder / "alone_run"
            for made in (run, held):
                made.mkdir()
                self.make_folder(made)
            self.write_fit(folder / "grouped", {"held-out numbers from": "full_run"},
                           [{"head": "h1", "held-out numbers from": None}, {"head": "h2", "held-out numbers from": None}])
            self.write_fit(folder / "alone", {"held-out numbers from": "alone_run", "training numbers from": "full_run"},
                           [{"head": "h1", "held-out numbers from": "alone_run"}])
            with self.assertRaisesRegex(ValueError, "different heads"):
                fc.check_fits(folder / "grouped", run, rows_sha256, folder / "alone", held)

    def test_the_cost_of_one_decision_over_every_held_out_play(self):
        reference = {"seconds": 0.4, "card_j, power trace": 18.0}
        with tempfile.TemporaryDirectory() as folder:
            self.make_folder(folder)
            out = fc.alone_costs(folder, "4B", "B", reference)
        self.assertEqual((out["decisions"], out["calls"]), (3, 3))
        self.assertAlmostEqual(out["seconds against batch 3's"], 0.5)
        self.assertAlmostEqual(out["card energy against batch 3's, power trace"], 0.5)
        self.assertAlmostEqual(out["seconds, whole phase"], 0.25)  # 0.75 seconds over 3 plays
        self.assertAlmostEqual(out["card_j, power trace, whole phase"], 0.0075 * 3600 / 3)
        self.assertAlmostEqual(out["card energy against batch 3's, power trace, whole phase"], 9.0 / 18.0)


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TestReadingAgainstReading(unittest.TestCase):
    """The same heads fitted twice, scored on the full run's held-out numbers and on the
    held-out-alone run's."""

    setUp, make_run = tf.FitterTests.setUp, tf.FitterTests.make_run
    make_heldout_run = tf.HeldOutAloneTests.make_heldout_run

    def fit(self, sources, name):
        heads = ff.fit_all(sources, self.rows, self.table, self.folder / name, log=lambda text: None, **FAST)
        comparison = ff.compare(heads, self.table, rows_sha256=self.shas, fitting=ff.fitting_record(heads, 1.0, 1.0, None, "none"))
        rm.write_json(self.folder / name / "comparison.json", comparison)
        return self.folder / name

    def test_one_at_a_time_minus_groups_of_8(self):
        full, alone = self.make_run(models=("4B",)), self.make_heldout_run(models=("4B",), shift=1.0)
        grouped = self.fit(ff.run_sources(full), "grouped")
        one = self.fit(ff.mixed_sources(full, alone), "one")
        plays = sc.play_records(self.table)
        out = fc.reading_against_reading(grouped, one, self.rows, plays)
        self.assertEqual(out["heads with the same strength and cross-check loss in both fits"], 2 * len(LAYERS))
        self.assertEqual(out["heads whose strength or cross-check loss differs"], [])
        for head in out["heads"]:
            self.assertAlmostEqual(head["one at a time minus groups of 8"],
                                   head["points given up, one at a time"] - head["points given up, groups of 8"])
        for entry in out["chosen heads, one at a time minus groups of 8"].values():
            self.assertTrue(entry["same layer chosen in both fits"])
            head = next(h for h in out["heads"] if h["head"] == entry["head"])
            self.assertAlmostEqual(entry["difference"], head["one at a time minus groups of 8"], places=9)
            self.assertLessEqual(entry["range low"], entry["difference"])
            self.assertLessEqual(entry["difference"], entry["range high"])
        same = self.fit(ff.run_sources(full), "same")
        none = fc.reading_against_reading(grouped, same, self.rows, plays)
        self.assertTrue(all(h["one at a time minus groups of 8"] == 0 for h in none["heads"]))


class TestSameFit(unittest.TestCase):
    def test_the_last_digits_of_a_loss_may_move(self):
        head = {"strength": 0.01, "cross-check loss": 0.4123456789}
        self.assertTrue(fc.same_fit(head, dict(head)))
        self.assertTrue(fc.same_fit(head, {**head, "cross-check loss": 0.4123456789 + 1e-7}))  # float32's last digits
        self.assertFalse(fc.same_fit(head, {**head, "cross-check loss": 0.4124}))
        self.assertFalse(fc.same_fit(head, {**head, "strength": 0.1}))


class TestMissingRecords(unittest.TestCase):
    def complete_run(self, folder):
        run = Path(folder) / "full_run"
        run.mkdir()
        for name in fc.RUN_RECORDS:
            (run / name).write_text("{}")
        for key in lr.MODEL_ORDER:
            (run / lr.model_folder(key)).mkdir()
            for name in fc.MODEL_RECORDS:
                (run / lr.model_folder(key) / name).write_text("{}")
        return run

    def argv(self, folder, run):
        rows = Path(folder) / "rows.jsonl"
        rows.write_text("")
        return ["--run", str(run), "--trial-check", "t.json", "--heads", str(Path(folder) / "heads"),
                "--batch3-frozen", "p.jsonl", "--batch3-untrained-metrics", "m.json",
                "--rows-a", str(rows), "--rows-b", str(rows), "--out", str(Path(folder) / "out")]

    def test_a_model_stopped_mid_run_is_named(self):
        with tempfile.TemporaryDirectory() as folder:
            run = self.complete_run(folder)
            self.assertEqual(fc.missing_records(run), [])
            (run / lr.model_folder("9B") / "finished.json").unlink()
            (run / "batch_metrics.json").unlink()
            self.assertEqual(fc.missing_records(run), ["full_run/batch_metrics.json", f"full_run/{lr.model_folder('9B')}/finished.json"])

    def test_main_stops_an_unfinished_run_with_status_1(self):
        with tempfile.TemporaryDirectory() as folder:
            run = self.complete_run(folder)
            (run / lr.model_folder("4B") / "metrics.json").unlink()
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(fc.main(self.argv(folder, run)), 1)
            self.assertIn("STOP", output.getvalue())
            self.assertFalse((Path(folder) / "out").exists())  # nothing written

    def test_main_names_a_malformed_fit(self):
        with tempfile.TemporaryDirectory() as folder:
            run = self.complete_run(folder)
            (Path(folder) / "heads").mkdir()
            (Path(folder) / "heads" / "comparison.json").write_text(json.dumps({"heads": None}))
            errors = io.StringIO()
            with contextlib.redirect_stderr(errors), self.assertRaises(SystemExit) as stop:
                fc.main(self.argv(folder, run))
            self.assertEqual(stop.exception.code, 2)
            self.assertIn("TypeError", errors.getvalue())


class TestFailures(unittest.TestCase):
    """failures: what makes main exit with status 1."""

    def result(self):
        model = {"finished.json": "ok", "calls": 1050, "calls expected": 1050, "every play recorded": True}
        alone_model = {"finished.json": "ok"}
        chosen = {"4B, Condition B": {"same layer chosen in both fits": True}}
        return {
            "run": {"finished": {"status": "ok"}, "every limit held": True,
                    "records": {"models": {key: dict(model) for key in lr.MODEL_ORDER}}},
            "held-out-alone run": {"finished": {"status": "ok"}, "every limit held": True, "every call read one play": True,
                                   "every held-out play recorded": True,
                                   "records": {"models": {key: dict(alone_model) for key in lr.MODEL_ORDER}}},
            "one at a time against groups of 8": {"heads whose strength or cross-check loss differs": [],
                                                  "chosen heads, one at a time minus groups of 8": chosen},
        }

    def test_a_clean_result_passes(self):
        self.assertEqual(fc.failures(self.result()), [])
        result = self.result()
        del result["held-out-alone run"], result["one at a time against groups of 8"]
        self.assertEqual(fc.failures(result), [])  # run without --heldout-run

    def test_each_failure_is_named(self):
        def changed(change):
            result = self.result()
            change(result)
            return fc.failures(result)

        cases = [
            (lambda r: r["run"]["finished"].update(status="failed"), "the full run: finished with status 'failed'"),
            (lambda r: r["run"]["records"]["models"]["9B"].update({"finished.json": "failed"}),
             "the full run, 9B: finished with status 'failed'"),
            (lambda r: r["run"].update({"every limit held": False}), "the full run: every limit held"),
            (lambda r: r["run"]["records"]["models"]["4B"].update(calls=1049), "the full run, 4B: 1049 calls of 1050 expected"),
            (lambda r: r["run"]["records"]["models"]["0.8B"].update({"every play recorded": False}),
             "the full run, 0.8B: every play recorded"),
            (lambda r: r["held-out-alone run"]["finished"].update(status="failed"),
             "the held-out-alone run: finished with status 'failed'"),
            (lambda r: r["held-out-alone run"].update({"every call read one play": False}),
             "the held-out-alone run: every call read one play"),
            (lambda r: r["held-out-alone run"].update({"every held-out play recorded": False}),
             "the held-out-alone run: every held-out play recorded"),
            (lambda r: r["one at a time against groups of 8"].update({"heads whose strength or cross-check loss differs": ["h"]}),
             "the two fits: strength or cross-check loss differs for h"),
            (lambda r: r["one at a time against groups of 8"]["chosen heads, one at a time minus groups of 8"]["4B, Condition B"]
             .update({"same layer chosen in both fits": False}), "the two fits: another layer chosen for 4B, Condition B"),
        ]
        for change, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(changed(change), [expected])


if __name__ == "__main__":
    unittest.main()
