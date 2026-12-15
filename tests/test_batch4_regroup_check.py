"""Tests of batch4_regroup_check.py on tiny made-up readings. They run no model.

    uvx --offline --with pandas --with numpy --with torch python -I -m unittest discover -s tests

The made-up readings follow the rule the script tests: a play's numbers depend on its own base
numbers, the count of plays in its group and which side of the cut its group's padded width
falls on. So the rule must sort every play without error, and a play changed by hand must show
up as an error. The end-to-end tests skip when torch is missing.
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

from decision_model import batch4_regroup_check as rg  # noqa: E402
from decision_model import fit_frozen_heads as ff  # noqa: E402
from decision_model import layer_record as lr  # noqa: E402
from decision_model import rows as dr  # noqa: E402
from decision_model import run_metrics as rm  # noqa: E402
from decision_model import scorer as sc  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None
CUT = 160
SIZE = 2  # plays per group in the made-up readings, so a handful of plays shows every case

# Eight training plays (t) and three held-out plays (h), in file order. In groups of 2, batch 3's
# groups are t0 t1 | t2 t3 | t4 t5 | t6 t7 and batch 4's are t0 h0 | t1 t2 | t3 h1 | t4 t5 | t6 h2 | t7.
# With these word pieces, each training play falls in one case:
#   t1, t4, t5: same padded width (158, 155, 155)
#   t3, t6: width changed on one side of 160 (170 to 175, 145 to 150)
#   t0: width rose across 160 (158 to 165); t2: width fell across it (170 to 158)
#   t7: its group shrank from 2 plays to 1
ORDER = ["t0", "h0", "t1", "t2", "t3", "h1", "t4", "t5", "t6", "h2", "t7"]
WORD_PIECES = {"t0": 150, "h0": 165, "t1": 158, "t2": 152, "t3": 170, "h1": 175, "t4": 150, "t5": 155,
               "t6": 140, "h2": 150, "t7": 145}
EXPECTED = {rg.SAME_WIDTH: ["t1", "t4", "t5"], rg.SAME_SIDE: ["t3", "t6"], rg.ROSE: ["t0"], rg.FELL: ["t2"],
            rg.COUNT_CHANGED: ["t7"]}


def base_numbers(keys, width=4, seed=7):
    import numpy as np

    return {key: row for key, row in zip(keys, np.random.default_rng(seed).normal(size=(len(keys), width)))}


def read_as(base, shape, cut=CUT):
    """A play's numbers as the made-up card reads them: one small factor per (plays in the group,
    side of the cut), so the same shape gives the same bits and another shape other bits."""
    import numpy as np

    _, plays, width = shape
    return np.asarray(base * (1 + 0.001 * plays + 0.01 * (width <= cut)), dtype=np.float32)


def made_up_readings(keys=ORDER, pieces=WORD_PIECES, size=SIZE):
    """Batch 3's training numbers, its held-out numbers read alone, and batch 4's numbers."""
    import numpy as np

    base = base_numbers(keys)
    train = [key for key in keys if key.startswith("t")]
    held = [key for key in keys if key.startswith("h")]
    three = rg.shapes(rg.groups(train, size), pieces)
    four = rg.shapes(rg.groups(keys, size), pieces)
    return {
        "train keys": train,
        "train": np.stack([read_as(base[k], three[k]) for k in train]),
        "score keys": held,
        "score": np.stack([read_as(base[k], (0, 1, pieces[k])) for k in held]),
        "numbers": np.stack([read_as(base[k], four[k]) for k in keys]),
        "splits": ["train" if k.startswith("t") else "heldout" for k in keys],
    }


class TestGroups(unittest.TestCase):
    def test_groups_slice_in_order_and_the_last_holds_the_rest(self):
        keys = [f"p{i}" for i in range(19)]
        found = rg.groups(keys, 8)
        self.assertEqual([len(g) for g in found], [8, 8, 3])
        self.assertEqual(sum(found, []), keys)
        self.assertEqual(rg.groups([], 8), [])

    def test_the_padded_width_is_the_longest_prompt_in_the_group(self):
        found = rg.shapes([["a", "b"], ["c"]], {"a": 150, "b": 162, "c": 140})
        self.assertEqual(found, {"a": (0, 2, 162), "b": (0, 2, 162), "c": (1, 1, 140)})

    def test_the_logged_calls_must_hold_the_rebuilt_groups(self):
        rebuilt = [["a", "b"], ["c"]]
        pieces = {"a": 150, "b": 162, "c": 140}

        def call(number, keys, condition="B", phase="recording", word_pieces=None):
            return {"call": number, "condition": condition, "phase": phase, "play_keys": keys,
                    "word_pieces": word_pieces or [pieces[k] for k in keys]}

        calls = [call(2, ["c"]), call(1, ["a", "b"]), call(1, ["a"], condition="A"), call(1, ["c"], phase="latency")]
        rg.check_logged(rebuilt, calls, "B", pieces)  # logged out of order, other conditions and phases ignored
        with self.assertRaisesRegex(ValueError, "other groups"):
            rg.check_logged(rebuilt, [call(1, ["a"]), call(2, ["b", "c"])], "B", pieces)
        with self.assertRaisesRegex(ValueError, "word pieces"):
            rg.check_logged(rebuilt, [call(1, ["a", "b"], word_pieces=[150, 161]), call(2, ["c"])], "B", pieces)


class TestDifferences(unittest.TestCase):
    def test_sizes_of_a_difference(self):
        import numpy as np

        first = np.array([[3.0, 4.0], [1.0, 2.0], [0.0, 0.0]], dtype=np.float32)
        second = np.array([[3.0, 4.5], [1.0, 2.0], [0.0, 0.0]], dtype=np.float32)
        identical, largest, relative, changed = rg.differences(first, second)
        self.assertEqual(identical.tolist(), [False, True, True])
        self.assertEqual(largest.tolist(), [0.5, 0.0, 0.0])
        self.assertAlmostEqual(relative[0], 0.1)  # 0.5 against a length of 5
        self.assertEqual(relative[1], 0.0)
        self.assertTrue(np.isnan(relative[2]))  # a row of zeros has no length to compare with
        self.assertEqual(changed.tolist(), [0.5, 0.0, 0.0])
        found = rg.regroup(["a"], np.zeros((1, 2), dtype=np.float32), ["a"], np.ones((1, 2), dtype=np.float32),
                           ["train"], [150], size=1)
        self.assertIsNone(found["differing plays"][0]["relative size"])  # stays valid JSON, unlike NaN
        self.assertIsNone(found["differing plays: relative size"])
        json.dumps(found, allow_nan=False)
        with self.assertRaisesRegex(ValueError, "shapes"):
            rg.differences(first, second[:2])

    def test_spread(self):
        self.assertEqual(rg.spread([3, 1, 2]), {"largest": 3.0, "median": 2.0, "smallest": 1.0})
        self.assertIsNone(rg.spread([]))
        self.assertEqual(rg.spread([float("nan"), 3, 1]),  # a row of zeros has no relative size
                         {"largest": 3.0, "median": 2.0, "smallest": 1.0, "values left out, not finite": 1})
        self.assertIsNone(rg.spread([float("nan")]))


class TestRule(unittest.TestCase):
    def test_each_case(self):
        self.assertEqual(rg.case_of((0, 8, 157), (5, 8, 157)), rg.SAME_WIDTH)
        self.assertEqual(rg.case_of((0, 8, 162), (5, 8, 166)), rg.SAME_SIDE)
        self.assertEqual(rg.case_of((0, 8, 157), (5, 8, 158)), rg.SAME_SIDE)
        self.assertEqual(rg.case_of((0, 8, 160), (5, 8, 161)), rg.ROSE)  # the cut itself is the narrow side
        self.assertEqual(rg.case_of((0, 8, 164), (5, 8, 158)), rg.FELL)
        self.assertEqual(rg.case_of((0, 8, 162), (5, 3, 162)), rg.COUNT_CHANGED)
        self.assertFalse(rg.predicted_to_differ((0, 8, 162), (5, 8, 166)))
        self.assertTrue(rg.predicted_to_differ((0, 8, 162), (5, 3, 162)))

    def test_rounding_to_blocks(self):
        self.assertFalse(rg.rounded_rule((0, 8, 157), (1, 8, 160), 8))  # both round up to 160
        self.assertTrue(rg.rounded_rule((0, 8, 160), (1, 8, 161), 8))  # 160 against 168
        self.assertTrue(rg.rounded_rule((0, 8, 157), (1, 8, 158), 1))
        self.assertTrue(rg.rounded_rule((0, 8, 157), (1, 3, 157), 64))


class TestRegroup(unittest.TestCase):
    def regroup(self, readings, **kw):
        return rg.regroup(readings["train keys"], readings["train"], ORDER, readings["numbers"], readings["splits"],
                          [WORD_PIECES[k] for k in ORDER], size=SIZE, cut=CUT,
                          score_keys=readings["score keys"], score_numbers=readings["score"], **kw)

    def test_the_rule_sorts_every_made_up_play(self):
        out = self.regroup(made_up_readings())
        rule = out["rule"]
        self.assertEqual(rule["errors"], 0)
        self.assertEqual(rule["predicted against found"], {"predicted equal, equal": 5, "predicted equal, differ": 0,
                                                           "predicted to differ, equal": 0, "predicted to differ, differ": 3})
        self.assertEqual({case: entry["plays"] for case, entry in rule["by case"].items()},
                         {case: len(keys) for case, keys in EXPECTED.items()})
        for case in (rg.SAME_WIDTH, rg.SAME_SIDE):
            self.assertEqual(rule["by case"][case]["differ"], 0)
        for case in (rg.ROSE, rg.FELL, rg.COUNT_CHANGED):
            self.assertEqual(rule["by case"][case]["identical"], 0)
        self.assertEqual([d["play"] for d in out["differing plays"]], ["t0", "t2", "t7"])
        self.assertEqual(out["differing plays"][0]["batch 3 group: plays, padded width"], [2, 158])
        self.assertEqual(out["differing plays"][0]["batch 4 group: plays, padded width"], [2, 165])
        self.assertEqual((out["training plays identical bit for bit"], out["training plays that differ"]), (5, 3))
        self.assertEqual(out["groups"], {"batch 3": 4, "batch 4": 6})
        self.assertEqual(out["plays in the last group"], {"batch 3": 2, "batch 4": 1})
        self.assertEqual(out["training plays that kept the same group-mates"], 2)  # t4 and t5
        self.assertEqual(out["groups holding a differing play"], {"batch 3": 3, "batch 4": 3})
        # Every width between 158 and 165 splits the plays the same way; so does any rounding block
        # that keeps 158 and 165 apart and 170 and 175 together, and 145 and 150.
        self.assertEqual(rule["cuts with no error"], list(range(158, 165)))
        self.assertEqual(rule["errors by rounding block"]["1"], 2)  # t3 and t6 changed width yet kept their numbers
        self.assertNotIn(1, rule["rounding blocks with no error"])
        alone = out["held-out plays, batch 3 alone against batch 4 in groups"]
        self.assertEqual((alone["plays"], alone["identical bit for bit"]), (3, 0))

    def test_a_play_that_differs_without_a_change_of_shape_is_an_error(self):
        readings = made_up_readings()
        readings["train"][readings["train keys"].index("t4"), 0] += 1.0
        rule = self.regroup(readings)["rule"]
        self.assertEqual(rule["errors"], 1)
        self.assertEqual(rule["predicted against found"]["predicted equal, differ"], 1)

    def test_batch_3_must_read_batch_4s_training_plays_in_its_order(self):
        readings = made_up_readings()
        readings["train keys"] = readings["train keys"][::-1]
        with self.assertRaisesRegex(ValueError, "not batch 4's training plays"):
            self.regroup(readings)


class TestEffect(unittest.TestCase):
    def full_check(self, scored_on):
        names = [f"trains on {a}, scores on {b}" for a in ("batch 3's", "batch 4's") for b in scored_on]
        points = dict(zip(names, (0.1773700981, 0.15, 0.17, 0.1836383061, 0.16, 0.18)))
        return {"reproduction, by reading mode": {"points given up, by the numbers each head trains and scores on":
                                                  {name: {"points given up": p} for name, p in points.items()}}}

    def test_the_gap_uses_unrounded_values(self):
        out = rg.effect(self.full_check(("the held-out-alone run's", "batch 4's", "batch 3's")))
        self.assertEqual(out["scored on"], "the held-out-alone run's")
        self.assertAlmostEqual(out["batch 4's minus batch 3's"], 0.1836383061 - 0.1773700981, places=12)
        out = rg.effect(self.full_check(("batch 3's", "batch 4's")))
        self.assertEqual(out["scored on"], "batch 3's")
        self.assertIsNone(rg.effect({"reproduction, by reading mode": None}))


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TestCommand(unittest.TestCase):
    """main on made-up runs: a full run, a trial and batch 3's features.pt."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.keys = [f"2025_01_AAA_BBB:{i}" for i in range(len(ORDER))]
        self.name = dict(zip(ORDER, self.keys))
        rows = [{"play_key": self.name[k], "game_id": "2025_01_AAA_BBB", "split": "train" if k.startswith("t") else "heldout",
                 "trial": k == "h0"} for k in ORDER]
        self.rows_path = self.folder / "rows_2025_condB.jsonl"
        self.rows_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        self.sha = sc.sha256_of(self.rows_path)
        self.readings = made_up_readings()
        self.revision = lr.MODELS["4B"]["revision"]
        rm.write_json(self.folder / "metrics.json", {"setup": {"model_revision": self.revision}})  # beside features.pt

    def write_run(self, name, mode, order, rows_sha256=None):
        """A made-up run of the 4B model: layer 32 in both conditions, read in groups of SIZE."""
        import numpy as np
        import torch

        run = self.folder / name
        if run.exists():  # written by an earlier call in the same test
            return run
        model = run / lr.model_folder("4B")
        model.mkdir(parents=True)
        rm.write_json(run / "batch_metrics.json", {"mode": mode})
        base = base_numbers(ORDER)
        shape = rg.shapes(rg.groups(order, SIZE), WORD_PIECES)
        calls = []
        for condition in lr.CONDITIONS:
            numbers = torch.tensor(np.stack([read_as(base[k], shape[k]) for k in order]))
            lr.save_numbers(model / f"cond{condition}", [self.name[k] for k in order],
                            ["train" if k.startswith("t") else "heldout" for k in order], [WORD_PIECES[k] for k in order],
                            {32: numbers}, model_key="4B", condition=condition, rows_sha256=rows_sha256 or self.sha)
            for number, group in enumerate(rg.groups(order, SIZE), start=1):
                calls.append({"condition": condition, "phase": "recording", "call": number, "batch_size": len(group),
                              "play_keys": [self.name[k] for k in group], "word_pieces": [WORD_PIECES[k] for k in group]})
        rm.write_jsonl(model / "calls.jsonl", calls)
        return run

    def write_features(self, change=None):
        import torch

        train = torch.tensor(self.readings["train"])
        if change is not None:
            train[self.readings["train keys"].index(change), 0] += 1.0
        torch.save({"train_keys": [self.name[k] for k in self.readings["train keys"]], "train": train,
                    "score_keys": [self.name[k] for k in self.readings["score keys"]],
                    "score": torch.tensor(self.readings["score"])}, self.folder / "features.pt")
        return self.folder / "features.pt"

    def run_main(self, *extra, change=None):
        full = self.write_run("full_run", "full", ORDER)
        argv = ["--run", str(full), "--batch3-features", str(self.write_features(change)), "--rows-b", str(self.rows_path),
                "--out", str(self.folder / "out"), *extra]
        with mock.patch.object(ff, "BATCH3_ROWS_SHA256", self.sha), contextlib.redirect_stdout(io.StringIO()):
            status = rg.main(argv)
        return status, json.loads((self.folder / "out" / "regroup_check.json").read_text())

    def test_the_command_finds_the_differing_plays_and_the_trial_inside_batch_4(self):
        trial_order = [k for k in ORDER if k.startswith("t") or k == "h0"]  # the training plays and the trial play
        trial = self.write_run("trial_run", "trial", trial_order)
        status, out = self.run_main("--trial-run", str(trial))
        self.assertEqual(status, 0)
        found = out["batch 3 against batch 4"]
        self.assertEqual((found["training plays"], found["training plays that differ"]), (8, 3))
        self.assertEqual(found["plays per group"], SIZE)
        self.assertEqual(out["run"], "full_run")  # folder names only, no paths
        inside = out["inside batch 4: the trial against the full run"]["4B, Condition B"]
        self.assertEqual(inside["plays read by both runs"], len(trial_order))
        self.assertTrue(inside["every layer gives the same counts"])
        # The trial's groups: t0 h0 | t1 t2 | t3 t4 | t5 t6 | t7. Against the full run's, t0, h0, t1
        # and t2 keep their groups; t3's width stays 170 to 175... the made-up card changes a play's
        # numbers only across 160 or with the count of plays, so every count must say so.
        # The trial's groups are t0 h0 | t1 t2 | t3 t4 | t5 t6 | t7, the full run's t0 h0 | t1 t2 | t3 h1 |
        # t4 t5 | t6 h2 | t7. Only t4's width crosses 160, from 170 to 155; t3's (170 to 175) and t6's
        # (155 to 150) change on one side of it.
        self.assertEqual(inside["counts by layer"]["32"], {"padded width changed: differ": 1, "padded width changed: identical": 2,
                                                           "same number of plays and padded width: identical": 6})
        self.assertEqual(inside["padded widths of the plays whose width changed, by layer"],
                         {"32": {"identical": {"155 to 150": 1, "170 to 175": 1}, "differ": {"170 to 155": 1}}})

    def test_a_play_the_rule_cannot_explain_exits_with_status_1(self):
        status, out = self.run_main(change="t4")
        self.assertEqual(status, 1)
        self.assertEqual(out["batch 3 against batch 4"]["rule"]["errors"], 1)

    def test_batch_3_must_have_read_the_same_model_revision(self):
        status, out = self.run_main()
        self.assertEqual(status, 0)
        self.assertEqual(out["model revision"]["batch 3, from its metrics.json beside features.pt"], self.revision)
        for setup in ({"model_revision": "0" * 40}, {}):  # another revision, or none recorded
            rm.write_json(self.folder / "metrics.json", {"setup": setup})
            with self.subTest(setup=setup), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                self.run_main()
        (self.folder / "metrics.json").unlink()
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.run_main()

    def test_a_trial_of_another_rows_file_stops_the_command(self):
        trial_order = [k for k in ORDER if k.startswith("t") or k == "h0"]
        trial = self.write_run("trial_run", "trial", trial_order, rows_sha256="0" * 64)
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit):
            self.run_main("--trial-run", str(trial))
        self.assertIn("--trial-run", stderr.getvalue())

    def test_a_run_without_a_mode_cannot_be_rebuilt(self):
        run = self.write_run("full_run", "full", ORDER)
        rm.write_json(run / "batch_metrics.json", {})
        with self.assertRaisesRegex(ValueError, "no run mode"):
            rg.run_groups(run, dr.read_rows(self.rows_path))

    def test_another_rows_file_stops_the_command(self):
        full = self.write_run("full_run", "full", ORDER)
        argv = ["--run", str(full), "--batch3-features", str(self.write_features()), "--rows-b", str(self.rows_path),
                "--out", str(self.folder / "out")]
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            rg.main(argv)  # the made-up rows file is not the one batch 3 read


if __name__ == "__main__":
    unittest.main()
