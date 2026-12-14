"""Tests of batch 4's laptop fitter, fit_frozen_heads.py, on made-up numbers. They run no model.

    uvx --offline --with pandas --with numpy --with matplotlib --with torch python -I -m unittest discover -s tests

A made-up run holds made-up plays and, for each model and condition, three layers of made-up
numbers: one layer whose numbers point to each play's best action, and two of noise. The fitter
must choose the informative layer by the cross-check alone. They skip when torch is missing.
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

from decision_model import fit_frozen_heads as ff  # noqa: E402
from decision_model import layer_record as lr  # noqa: E402
from decision_model import own_build as ob  # noqa: E402
from decision_model import rows as dr  # noqa: E402
from decision_model import run_metrics as rm  # noqa: E402
from decision_model import scorer as sc  # noqa: E402
from test_rows import made_up_table, made_up_tables  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None
SIGNAL_LAYER = 6
LAYERS = (3, SIGNAL_LAYER, 9)
FAST = {"strengths": (0.01, 1.0), "iterations": 40}


def made_up_numbers(rows, layer, width, seed):
    """plays x width numbers: for the signal layer, each play's best action's centre plus noise."""
    import torch

    g = torch.Generator().manual_seed(seed)
    centres = torch.randn(3, width, generator=g) * 3
    noise = torch.randn(len(rows), width, generator=g)
    if layer != SIGNAL_LAYER:
        return noise
    gold = torch.tensor([ob.ACTION_NAMES.index(row["gold"]) for row in rows])
    return centres[gold] + noise


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class FitterTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.table, _ = made_up_table(n_games=30)
        self.rows, self.rows_paths, self.shas = {}, {}, {}
        for condition in lr.CONDITIONS:
            self.rows[condition] = dr.make_rows(self.table, trial_plays=5, condition=condition)
            self.rows_paths[condition] = str(self.folder / f"rows_2025_cond{condition}.jsonl")
            self.shas[condition] = dr.write_rows(self.rows[condition], self.rows_paths[condition])

    def make_run(self, models=("0.8B", "9B"), layers=LAYERS):
        run = self.folder / "full_run"
        for m, model in enumerate(models):
            for c, condition in enumerate(lr.CONDITIONS):
                rows = self.rows[condition]
                numbers = {layer: made_up_numbers(rows, layer, 6, seed=10 * m + c + layer) for layer in layers}
                folder = run / lr.model_folder(model) / f"cond{condition}"
                lr.save_numbers(folder, [r["play_key"] for r in rows], [r["split"] for r in rows],
                                [40 + i % 7 for i in range(len(rows))], numbers, model_key=model,
                                condition=condition, rows_sha256=self.shas[condition])
                examples = [ob.examples([row], row["split"])[0] for row in rows]
                rm.write_jsonl(folder / "predictions_untrained.jsonl",
                               [ob.prediction(ex, [0.1 * len(ex["names"])] * len(ex["names"]), 0.01, 40) for ex in examples])
            per_decision = {
                condition: {lr.PER_DECISION: {
                    "batches of 8": {"seconds": 0.05 * (m + 1), "card_j": 3.0 * (m + 1), "usd": 1e-6, "input tokens": 200},
                    "one at a time": {"seconds": 0.3 * (m + 1), "card_j": 20.0 * (m + 1), "usd": 5e-6, "input tokens": 200},
                }}
                for condition in lr.CONDITIONS
            }
            rm.write_json(run / lr.model_folder(model) / "metrics.json", {"by condition": per_decision})
        return run

    def test_the_cross_check_finds_the_informative_layer_and_every_head_is_scored(self):
        run = self.make_run()
        sources = ff.run_sources(run)
        self.assertEqual(len(sources), 2 * 2 * len(LAYERS))
        heads = ff.fit_all(sources, self.rows, self.table, self.folder / "out", log=lambda text: None, **FAST)
        heldout = sum(r["split"] == "heldout" for r in self.rows["B"])
        self.assertTrue(all(h["held-out plays"] == heldout for h in heads))
        self.assertTrue(all(h["training plays"] == len(self.rows["B"]) - heldout for h in heads))
        best = ff.best_layers(heads)
        self.assertEqual({key: head["layer"] for key, head in best.items()},
                         {(m, c): SIGNAL_LAYER for m in ("0.8B", "9B") for c in lr.CONDITIONS})
        for (model, condition), head in best.items():
            noise = [h["points given up"] for h in heads if (h["model"], h["condition"]) == (model, condition)
                     and h["layer"] != SIGNAL_LAYER]
            self.assertLessEqual(head["points given up"], min(noise))
            self.assertGreater(head["best action chosen"], 0.8)
        for head in heads:
            self.assertGreaterEqual(head["wall seconds, fitting"], 0)
            self.assertGreaterEqual(head["processor seconds, fitting"], 0)
            self.assertIn(head["strength"], FAST["strengths"])
            predictions = sc.read_predictions(self.folder / "out" / "heads" / f"{head['head']}_predictions.jsonl")
            self.assertEqual(len(predictions), heldout)
            self.assertTrue(all(p["prompt_tokens"] >= 40 for p in predictions))

        comparison = ff.compare(
            heads, self.table, rows_sha256=self.shas,
            fitting=ff.fitting_record(heads, 1.0, 1.0, None, "CodeCarbon is not installed"),
            untrained=ff.untrained_scores(run, self.rows, self.table), costs=ff.run_costs(run),
        )
        self.assertEqual(set(comparison["best layer by the cross-check"]),
                         {f"{m}, Condition {c}" for m in ("0.8B", "9B") for c in lr.CONDITIONS})
        self.assertEqual(set(comparison["untrained letter design, points given up"]), set(comparison["best layer by the cross-check"]))
        for gap in comparison["Condition A minus Condition B, best layers"].values():
            self.assertLessEqual(gap["range low"], gap["difference"])
            self.assertLessEqual(gap["difference"], gap["range high"])
        for name in (sc.RULES, sc.COACHES):
            self.assertIn("points given up", comparison["other ways of choosing"][name])
        cost = comparison["cost against quality"]["9B, Condition A"]
        self.assertEqual(cost["one at a time"]["card_j"], 40.0)
        self.assertEqual(cost["points given up, best layer"], comparison["best layer by the cross-check"]["9B, Condition A"]["points given up"])
        self.assertFalse(any(key.startswith("_") for head in comparison["heads"] for key in head))
        json.dumps(rm.json_safe(comparison))
        ff.plot_layers(comparison, self.folder / "layers.png")
        ff.plot_cost(comparison, self.folder / "cost.png")
        for name in ("layers.png", "cost.png"):
            self.assertEqual((self.folder / name).read_bytes()[:4], b"\x89PNG")

    def test_only_the_training_plays_reach_the_fitting(self):
        import torch

        run = self.make_run(models=("4B",), layers=(SIGNAL_LAYER,))
        source = ff.run_sources(run)[0]
        seen = []
        real = ob.train_frozen_layer

        def spy(features, allowed, gold, games, seed, **kw):
            seen.append((features.shape[0], seed, set(games)))
            return real(features, allowed, gold, games, seed, **kw)

        with mock.patch.object(ob, "train_frozen_layer", spy):
            ff.fit_head(source["load"](), source["keys"], source["splits"], self.rows[source["condition"]], **FAST)
        train_games = {r["game_id"] for r in self.rows["A"] if r["split"] == "train"}
        self.assertEqual(seen, [(len([r for r in self.rows["A"] if r["split"] == "train"]), ff.SEED, train_games)])
        self.assertIsInstance(torch.as_tensor(source["load"]()), torch.Tensor)

    def test_a_changed_numbers_file_a_2026_play_or_a_wrong_split_is_refused(self):
        run = self.make_run(models=("0.8B",), layers=(SIGNAL_LAYER,))
        source = ff.run_sources(run)[0]
        path = run / "qwen3.5-0.8b" / "condA" / f"layer{SIGNAL_LAYER:02d}.npy"
        path.write_bytes(path.read_bytes()[:-4] + b"\x00\x00\x80\x3f")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            source["load"]()
        keys = [r["play_key"] for r in self.rows["A"]]
        splits = [r["split"] for r in self.rows["A"]]
        with self.assertRaisesRegex(ValueError, "2025 play"):
            ff.check_plays(keys + ["2026_01_XXX_YYY:1"], splits + ["train"], self.rows["A"])
        flipped = ["train" if s == "heldout" else "heldout" for s in splits]
        with self.assertRaisesRegex(ValueError, "recorded as"):
            ff.check_plays(keys, flipped, self.rows["A"])
        with self.assertRaisesRegex(ValueError, "twice"):
            ff.check_plays(keys + keys[:1], splits + splits[:1], self.rows["A"])
        with self.assertRaisesRegex(ValueError, "no recorded numbers"):
            ff.run_sources(self.folder / "empty")

    def batch3_features(self):
        import torch

        rows = self.rows["B"]
        train = [r for r in rows if r["split"] == "train"]
        held = [r for r in rows if r["split"] == "heldout"]
        numbers = made_up_numbers(train + held, SIGNAL_LAYER, 8, seed=5)
        path = self.folder / "features.pt"
        torch.save({"train_keys": [r["play_key"] for r in train], "train": numbers[: len(train)],
                    "score_keys": [r["play_key"] for r in held], "score": numbers[len(train):]}, path)
        return path

    def test_batch3_s_features_file_is_one_head_on_condition_b(self):
        source = ff.batch3_source(self.batch3_features())
        self.assertEqual((source["model"], source["condition"], source["layer"]), ("4B", "B", 32))
        heads = ff.fit_all([source], {"B": self.rows["B"]}, self.table, self.folder / "out3", log=lambda text: None, **FAST)
        record = ff.reproduction_record(heads)
        self.assertEqual(record["laptop's points given up"], heads[0]["points given up"])
        self.assertEqual(record["within the tolerance"], abs(record["difference"]) <= 0.005)
        self.assertEqual(record["strength picked"], heads[0]["strength"])

    def run_main(self, args):
        tables = made_up_tables(n_games=30)
        real_play_table = dr.play_table
        with mock.patch.object(dr, "load_inputs", lambda data: (*tables, None)), \
                mock.patch.object(dr, "play_table", lambda p, c, b: real_play_table(p, c, b, expected=None)), \
                contextlib.redirect_stdout(io.StringIO()):
            return ff.main(args)

    def test_the_command_writes_the_comparison_and_the_plots(self):
        run = self.make_run(models=("0.8B",), layers=(3, SIGNAL_LAYER))
        out = self.folder / "fitted"
        self.assertEqual(self.run_main(["--run", str(run), "--rows-a", self.rows_paths["A"],
                                        "--rows-b", self.rows_paths["B"], "--out", str(out)]), 0)
        comparison = json.loads((out / "comparison.json").read_text())
        self.assertEqual(len(comparison["heads"]), 4)
        self.assertEqual(comparison["rows files SHA-256"], self.shas)
        fitting = comparison["fitting"]
        self.assertEqual(fitting["heads"], 4)
        self.assertTrue(fitting["codecarbon, this process"] is not None or fitting["codecarbon, not recorded"])
        for name in ("points_by_layer.png", "cost_against_quality.png"):
            self.assertTrue((out / name).is_file())
        self.assertNotIn("batch 3 reproduction", comparison)

    def test_the_command_refuses_rows_the_run_did_not_read(self):
        run = self.make_run(models=("0.8B",), layers=(SIGNAL_LAYER,))
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.run_main(["--run", str(run), "--rows-a", self.rows_paths["B"], "--rows-b", self.rows_paths["B"],
                           "--out", str(self.folder / "x")])
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.run_main(["--run", str(run), "--rows-b", self.rows_paths["B"], "--out", str(self.folder / "y")])

    def test_the_command_checks_batch3_s_reproduction(self):
        out = self.folder / "reproduction"
        features = self.batch3_features()
        args = ["--features-pt", str(features), "--rows-b", self.rows_paths["B"], "--out", str(out)]
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.run_main(args)  # these made-up rows are not the ones batch 3 read
        with mock.patch.object(ff, "BATCH3_ROWS_SHA256", self.shas["B"]):
            self.assertEqual(self.run_main(args), 0)
        comparison = json.loads((out / "comparison.json").read_text())
        record = comparison["batch 3 reproduction"]
        self.assertEqual(record["features file SHA-256"], sc.sha256_of(features))
        self.assertEqual(record["batch 3's points given up"], 0.177)
        self.assertEqual(record["strength picked"], comparison["heads"][0]["strength"])
        self.assertTrue((out / "points_by_layer.png").is_file())

    def test_a_run_s_4b_last_layer_on_condition_b_checks_batch3_s_reproduction(self):
        run = self.make_run(models=("4B",), layers=(SIGNAL_LAYER, 32))
        args = ["--run", str(run), "--rows-a", self.rows_paths["A"], "--rows-b", self.rows_paths["B"]]
        heldout = sum(r["split"] == "heldout" for r in self.rows["B"])
        # These made-up rows hold fewer held-out plays than batch 3's 651: recorded, not comparable.
        self.assertEqual(self.run_main([*args, "--out", str(self.folder / "a")]), 0)
        record = json.loads((self.folder / "a" / "comparison.json").read_text())["batch 3 reproduction"]
        self.assertEqual(record["head"], "qwen3.5-4b_condB_layer32")
        self.assertEqual(record["held-out plays"], heldout)
        self.assertFalse(record["comparable: batch 3's 651 held-out plays"])
        self.assertFalse(record["the plan says stop and ask"])
        # On as many plays as batch 3 scored, a miss by more than 0.005 stops the command.
        with mock.patch.object(ff, "BATCH3_HELD_OUT_PLAYS", heldout), mock.patch.object(ff, "BATCH3_POINTS", 50.0):
            self.assertEqual(self.run_main([*args, "--out", str(self.folder / "b")]), 1)
        record = json.loads((self.folder / "b" / "comparison.json").read_text())["batch 3 reproduction"]
        self.assertTrue(record["the plan says stop and ask"])
        self.assertFalse(record["within the tolerance"])


if __name__ == "__main__":
    unittest.main()
