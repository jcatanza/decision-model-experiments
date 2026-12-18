"""Tests of batch 5's laptop head fitter, fit_poker_heads.py, on made-up rows and numbers. They run
no model.

    uvx --offline --with pandas --with numpy --with matplotlib --with torch python -I -m unittest discover -s tests

A made-up run holds made-up PokerBench rows and three layers of made-up numbers: one layer whose
numbers point to each row's gold kind of move, and two of noise. The fitter must choose the
informative layer by the cross-check within the training rows alone. They skip when torch or numpy
is missing.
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

from decision_model import fit_poker_heads as fp  # noqa: E402
from decision_model import poker_build as pb  # noqa: E402
from decision_model import poker_rows as pr  # noqa: E402
from decision_model import run_metrics as rm  # noqa: E402
from test_poker_rows import SMALL_SIZES, made_up_rows  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("numpy") is not None
SIGNAL_LAYER = 8
LAYERS = (4, SIGNAL_LAYER, 12)
WIDTH = 6
FAST = {"strengths": (0.01, 1.0), "iterations": 40}
TRIAL_VALIDATION = 12  # the trial's first validation rows, fewer than SMALL_SIZES' 20


def made_up_numbers(examples, layer, seed):
    """rows x WIDTH numbers: for the signal layer, each row's gold kind's centre plus noise."""
    import torch

    g = torch.Generator().manual_seed(seed)
    centres = torch.randn(len(pb.KINDS), WIDTH, generator=g) * 4
    noise = torch.randn(len(examples), WIDTH, generator=g)
    if layer != SIGNAL_LAYER:
        return noise
    return centres[torch.tensor([pb.gold_kind(example) for example in examples])] + noise


@unittest.skipUnless(HAS_TORCH, "torch or numpy is not installed")
class FitterTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        for patch in (mock.patch.object(pb, "PART_SIZES", SMALL_SIZES),
                      mock.patch.object(pb, "TRIAL_VALIDATION_ROWS", TRIAL_VALIDATION)):
            patch.start()
            self.addCleanup(patch.stop)
        (self.folder / "pokerbench").mkdir()
        self.rows, _ = made_up_rows(self.folder / "pokerbench")
        self.rows_path = self.folder / "rows.jsonl"
        self.sha = pr.write_rows(self.rows, self.rows_path)

    def make_run(self, mode="full", layers=LAYERS, name="run"):
        """A made-up run's folder holding head_only/ with numbers/, predictions_untrained.jsonl and
        metrics.json, as the notebook writes them."""
        training = "train" if mode == "full" else "trial"
        limit = None if mode == "full" else pb.TRIAL_VALIDATION_ROWS
        recorded = pb.chosen_rows(self.rows, training) + pb.chosen_rows(self.rows, "validation", limit=limit)
        examples = pb.examples(recorded)
        folder = self.folder / name / fp.HEAD_ONLY
        numbers = {layer: made_up_numbers(examples, layer, seed=layer) for layer in layers}
        pb.save_numbers(folder / fp.NUMBERS, [e["key"] for e in examples], [e["part"] for e in examples],
                        [280 + i % 9 for i in range(len(examples))], numbers, rows_sha256=self.sha)
        rm.write_jsonl(folder / fp.UNTRAINED, [pb.prediction(e, [0.0] * len(e["moves"]), 0.4, 300)
                                               for e in examples if e["part"] == "validation"])
        rm.write_json(folder / "metrics.json", {
            "this run, all phases": {"seconds": 70.0, "compute_units": 0.05, "usd": 0.005, "card_wh, counter": 1.2},
            "phases": {"load": {"seconds": 7.0}}, "card peak bytes, every call": 10**10,
        })
        return folder

    def recorded(self, folder):
        index, part, rows = fp.read_numbers(folder, self.rows, self.sha)
        examples = pb.examples(rows)
        train = [i for i, e in enumerate(examples) if e["part"] == part]
        held = [i for i, e in enumerate(examples) if e["part"] == "validation"]
        return index, part, examples, train, held

    def test_the_cross_check_finds_the_informative_layer_and_every_head_is_scored(self):
        folder = self.make_run()
        index, part, examples, train, held = self.recorded(folder)
        self.assertEqual(part, "train")
        self.assertEqual((len(train), len(held)), (40, 20))
        heads = fp.fit_all(folder, index, examples, train, held, self.folder / "out", log=lambda text: None, **FAST)
        self.assertEqual([h["layer"] for h in heads], list(LAYERS))
        best = fp.best_layer(heads)
        self.assertEqual(best["layer"], SIGNAL_LAYER)
        self.assertGreaterEqual(best["exact match"], 0.8)
        self.assertGreaterEqual(best["exact match"], max(h["exact match"] for h in heads if h["layer"] != SIGNAL_LAYER))
        for head in heads:
            self.assertEqual((head["training rows"], head["validation rows"], head["hidden numbers"]), (40, 20, WIDTH))
            self.assertEqual(head["weights"], pb.head_weight_count(WIDTH))
            self.assertIn(head["strength"], FAST["strengths"])
            predictions = [json.loads(line) for line in
                           (self.folder / "out" / "heads" / f"{head['head']}_predictions.jsonl").read_text().splitlines()]
            self.assertEqual([p["key"] for p in predictions], [examples[i]["key"] for i in held])
            self.assertEqual(head["validation scores"], pb.accuracy_summary(predictions))
            record = json.loads((self.folder / "out" / "heads" / f"{head['head']}_head.json").read_text())
            self.assertEqual(record["kinds"], list(pb.KINDS))
            self.assertEqual((len(record["weight"]), len(record["weight"][0])), (len(pb.KINDS), WIDTH))

    def test_only_the_training_rows_reach_the_fitting(self):
        import numpy as np

        folder = self.make_run(layers=(SIGNAL_LAYER,))
        index, _, examples, train, held = self.recorded(folder)
        seen = []
        real = pb.train_head

        def spy(features, masks, gold, seed=None, **kw):
            seen.append((features.numpy().copy(), list(gold), seed))
            return real(features, masks, gold, seed=seed, **kw)

        with mock.patch.object(pb, "train_head", spy):
            fp.fit_all(folder, index, examples, train, held, self.folder / "out", log=lambda text: None, **FAST)
        (features, gold, seed), = seen
        array = np.load(folder / fp.NUMBERS / f"layer{SIGNAL_LAYER:02d}.npy")
        np.testing.assert_array_equal(features, array[train])
        self.assertEqual(gold, [pb.gold_kind(examples[i]) for i in train])
        self.assertEqual(seed, 3407)

    def test_all_in_and_unlisted_kinds_get_no_probability(self):
        example = pb.examples([{"key": "k", "part": "validation", "phase": "preflop", "street": "preflop",
                                "prompt": "Your optimal action is:", "moves": ["allin", "call", "fold"],
                                "gold_index": 1, "source": {}}])[0]
        kind_scores = [0.0] * len(pb.KINDS)
        kind_scores[pb.KINDS.index("raise, larger")] = 50.0  # not listed: it must take no probability
        kind_scores[pb.KINDS.index("call")] = 1.0
        prediction = pb.prediction(example, fp.move_scores(kind_scores, example["moves"]), 0.0, 1)
        self.assertEqual(prediction["probs"][0], 0.0)
        for found, expected in zip(prediction["probs"], pb.move_probs_from_kinds(kind_scores, example["moves"])):
            self.assertAlmostEqual(found, expected)
        self.assertEqual(prediction["chosen_index"], 1)
        with self.assertRaises(ValueError):
            fp.move_scores(kind_scores, ["allin"])

    def test_a_changed_or_mislabelled_recording_is_refused(self):
        folder = self.make_run(layers=(SIGNAL_LAYER,))
        index, *_ = self.recorded(folder)
        path = folder / fp.NUMBERS / f"layer{SIGNAL_LAYER:02d}.npy"
        path.write_bytes(path.read_bytes()[:-4] + b"\x00\x00\x80\x3f")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            fp.load_layer(folder, index, SIGNAL_LAYER)
        with self.assertRaisesRegex(ValueError, "the run read"):
            fp.read_numbers(folder, self.rows, "0" * 64)
        index_path = folder / fp.NUMBERS / "index.json"
        good = json.loads(index_path.read_text())
        changes = {
            "notebook records": lambda i: i.update(keys=i["keys"][::-1]),
            "twice": lambda i: i.update(keys=i["keys"][:-1] + i["keys"][:1]),
            "recorded parts": lambda i: i.update(parts=["train"] * 3 + ["trial"] + i["parts"][4:]),
            "part differs": lambda i: i.update(parts=["validation"] + i["parts"][1:]),  # a training row as validation
            "pinned 4B model": lambda i: i.update(revision="main"),
        }
        for message, change in changes.items():
            index = json.loads(json.dumps(good))
            change(index)
            rm.write_json(index_path, index)
            with self.assertRaisesRegex(ValueError, message, msg=message):
                fp.read_numbers(folder, self.rows, self.sha)
        with self.assertRaisesRegex(ValueError, "no numbers"):
            fp.head_only_folder(self.folder / "empty")

    def test_a_number_that_is_not_finite_is_refused(self):
        import torch

        examples = pb.examples(pb.chosen_rows(self.rows, "train") + pb.chosen_rows(self.rows, "validation"))
        numbers = made_up_numbers(examples, 4, seed=1)
        numbers[3, 2] = float("nan")
        folder = self.folder / "nan" / fp.HEAD_ONLY
        index = pb.save_numbers(folder / fp.NUMBERS, [e["key"] for e in examples], [e["part"] for e in examples],
                                [300] * len(examples), {4: torch.as_tensor(numbers)}, rows_sha256=self.sha)
        with self.assertRaisesRegex(ValueError, "not finite"):
            fp.load_layer(folder, index, 4)

    def test_the_untrained_design_must_score_the_same_rows_moves_and_answers(self):
        folder = self.make_run(layers=(SIGNAL_LAYER,))
        _, _, examples, _, held = self.recorded(folder)
        chosen = [examples[i] for i in held]
        self.assertEqual(fp.untrained_scores(folder, chosen)["all"]["decisions"], len(held))
        with self.assertRaisesRegex(ValueError, "validation rows"):
            fp.untrained_scores(folder, chosen[::-1])
        lines = (folder / fp.UNTRAINED).read_text().splitlines()
        first = json.loads(lines[0])
        first["gold_index"] = (first["gold_index"] + 1) % len(first["moves"])  # a re-labelled answer
        (folder / fp.UNTRAINED).write_text("\n".join([json.dumps(first)] + lines[1:]) + "\n")
        with self.assertRaisesRegex(ValueError, "gold answers"):
            fp.untrained_scores(folder, chosen)
        (folder / fp.UNTRAINED).unlink()
        self.assertIsNone(fp.untrained_scores(folder, chosen))

    def test_a_diverged_fit_or_an_index_with_no_layers_is_refused(self):
        folder = self.make_run(layers=(SIGNAL_LAYER,))
        index, _, examples, train, held = self.recorded(folder)
        real = pb.train_head

        def diverged(*args, **kw):
            head = real(*args, **kw)
            head["cross-check loss by strength"] = {key: float("nan") for key in head["cross-check loss by strength"]}
            return head

        with mock.patch.object(pb, "train_head", diverged), self.assertRaisesRegex(ValueError, "diverged"):
            fp.fit_all(folder, index, examples, train, held, self.folder / "out", log=lambda text: None, **FAST)
        index_path = folder / fp.NUMBERS / "index.json"
        rm.write_json(index_path, {**json.loads(index_path.read_text()), "layers": [], "files": {}})
        with self.assertRaisesRegex(ValueError, "no layers"):
            fp.read_numbers(folder, self.rows, self.sha)

    def test_every_head_at_an_end_of_the_range_is_named_with_the_settings_used(self):
        folder = self.make_run()
        index, part, examples, train, held = self.recorded(folder)
        heads = fp.fit_all(folder, index, examples, train, held, self.folder / "out", log=lambda text: None, **FAST)
        heads[0]["strength at an end of the range"] = heads[1]["strength at an end of the range"] = True
        comparison = fp.compare(heads, index=index, training_part=part, rows_sha256=self.sha, train=train, held=held,
                                untrained=None, rule=fp.rule_scores(examples, train, held, index["word_pieces"]),
                                fitting={}, colab=None, **FAST, folds=5)
        self.assertEqual(comparison["strengths"], list(FAST["strengths"]))
        self.assertEqual((comparison["iterations"], comparison["folds"]), (FAST["iterations"], 5))
        named = [w for w in comparison["warnings"] if "0.01 to 1" in w]
        self.assertEqual(len(named), sum(h["strength at an end of the range"] for h in heads))
        chosen = comparison["head only, the layer the cross-check chose"]["layer"]
        for warning in named:
            self.assertEqual(warning.startswith(f"layer {chosen}'s"), "the cross-check chose this layer" in warning)

    def run_main(self, args):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return fp.main(args)

    def test_the_trial_command_fits_on_the_trial_rows_and_writes_the_comparison(self):
        folder = self.make_run(mode="trial")
        out = self.folder / "fitted"
        # The batch folder that holds head_only/, as copied from Drive.
        self.assertEqual(self.run_main(["--run", str(folder.parent), "--rows", str(self.rows_path), "--out", str(out)]), 0)
        comparison = json.loads((out / "comparison.json").read_text())
        self.assertEqual(comparison["training part"], "trial")
        self.assertEqual((comparison["training rows"], comparison["validation rows"]),
                         (sum(SMALL_SIZES["trial"].values()), TRIAL_VALIDATION))
        self.assertEqual(comparison["rows file SHA-256"], self.sha)
        self.assertEqual(comparison["seed for the folds"], 3407)
        self.assertEqual(len(comparison["heads"]), len(LAYERS))
        chosen = comparison["head only, the layer the cross-check chose"]
        lowest = min(comparison["heads"], key=lambda h: h["cross-check loss"])
        self.assertEqual(chosen["layer"], lowest["layer"])
        self.assertEqual(comparison["untrained letter design"]["all"]["decisions"], TRIAL_VALIDATION)
        trial_examples = pb.examples(pb.chosen_rows(self.rows, "trial"))
        counts = pb.kind_counts(trial_examples)
        self.assertEqual(comparison["most-common-move rule"]["counts of the solver's kinds, training rows"],
                         {kind: counts.get(kind, 0) for kind in pb.KINDS})
        self.assertEqual(comparison["most-common-move rule"]["all"]["decisions"], TRIAL_VALIDATION)
        self.assertEqual(comparison["Colab run, head only"]["compute units"], 0.05)
        self.assertEqual(comparison["fitting"]["heads"], len(LAYERS))
        self.assertTrue(comparison["fitting"]["codecarbon, this process"] is not None
                        or comparison["fitting"]["codecarbon, not recorded"])
        self.assertEqual((out / "exact_match_by_layer.png").read_bytes()[:4], b"\x89PNG")
        self.assertEqual(len(list((out / "heads").iterdir())), 2 * len(LAYERS))
        # head_only/ itself works too, into a new folder; a folder that already holds a fit is refused.
        self.assertEqual(self.run_main(["--run", str(folder), "--rows", str(self.rows_path), "--out", str(out / "again")]), 0)
        with self.assertRaises(SystemExit):
            self.run_main(["--run", str(folder), "--rows", str(self.rows_path), "--out", str(out)])

    def test_the_command_refuses_bad_inputs_before_any_fitting(self):
        folder = self.make_run(layers=(4, SIGNAL_LAYER))
        other = self.folder / "other_rows.jsonl"
        pr.write_rows(self.rows[::-1], other)
        index_path = folder / fp.NUMBERS / "index.json"
        good = index_path.read_text()
        cases = {
            "x": (["--rows", str(other)], None),  # rows the run did not read
            "y": (["--rows", str(self.rows_path)], "empty"),  # no recorded numbers
            "z": (["--rows", str(self.rows_path)], "no parts"),  # an index.json without its parts
            "w": (["--rows", str(self.rows_path)], "bad last layer"),  # a bad copy of the last layer's file
        }
        for out, (args, fault) in cases.items():
            run = self.folder / "empty" if fault == "empty" else folder
            index_path.write_text(good)
            if fault == "no parts":
                index_path.write_text(json.dumps({k: v for k, v in json.loads(good).items() if k != "parts"}))
            layer = folder / fp.NUMBERS / f"layer{SIGNAL_LAYER:02d}.npy"
            saved = layer.read_bytes()
            if fault == "bad last layer":
                layer.write_bytes(saved[:-4] + b"\x00\x00\x80\x3f")
            with mock.patch.object(fp, "fit_all") as fitting, self.assertRaises(SystemExit, msg=out):
                self.run_main(["--run", str(run), *args, "--out", str(self.folder / out)])
            fitting.assert_not_called()
            layer.write_bytes(saved)
            self.assertFalse((self.folder / out / "comparison.json").exists())


if __name__ == "__main__":
    unittest.main()
