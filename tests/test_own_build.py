"""Tests of batch 3's own build: prompts, the training plan, calibration and, with torch, the
reading, the training loop and the frozen-model layer on a tiny made-up network (no model)."""

import importlib.util
import math
import random
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from decision_model import own_build as ob  # noqa: E402
from decision_model import scorer  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None

DESCRIPTIONS = {
    "try_for_first_down": "run or pass to gain the yards needed for a first down.",
    "field_goal": "attempt a field goal.",
    "punt": "kick the ball to the other team.",
}


def row(key, game, split, names, gold, trial=False):
    return {
        "play_key": key,
        "game_id": game,
        "split": split,
        "trial": trial,
        "state": f"Game situation:\n- Play {key}",
        "options": [{"name": n, "description": DESCRIPTIONS[n]} for n in names],
        "gold": gold,
        "train_order": list(names),
    }


ROWS = [
    row("g1:1", "g1", "train", ["try_for_first_down", "field_goal", "punt"], "punt"),
    row("g1:2", "g1", "train", ["try_for_first_down", "punt"], "try_for_first_down"),
    row("g2:1", "g2", "heldout", ["punt", "try_for_first_down", "field_goal"], "field_goal", trial=True),
    row("g2:2", "g2", "heldout", ["try_for_first_down", "field_goal"], "field_goal"),
]


class RunsTests(unittest.TestCase):
    def test_the_planned_runs_pass(self):
        self.assertEqual(ob.check_runs(ob.RUNS["trial"]), ["untrained", "letter_seed3407", "frozen_seed3407"])
        self.assertEqual(len(ob.check_runs(ob.RUNS["full"])), 7)

    def test_bad_runs_stop(self):
        for runs in (
            (("letter", 3407),),                               # no untrained run first
            (("untrained", None), ("untrained", None)),        # a repeat
            (("untrained", 3407),),                            # a seed on the untrained run
            (("untrained", None), ("letter", None)),           # a trained run with no seed
            (("untrained", None), ("letter", True)),           # a seed that is not a number
            (("untrained", None), ("unsloth", 3407)),          # an unknown design
        ):
            with self.subTest(runs=runs), self.assertRaises(ValueError):
                ob.check_runs(runs)


class PromptTests(unittest.TestCase):
    def test_actions_are_sorted_and_lettered(self):
        message = ob.user_message(ROWS[0])
        self.assertTrue(message.startswith("Game situation:\n- Play g1:1\n\nActions:\n"))
        self.assertIn(
            "A. Field goal: attempt a field goal.\n"
            "B. Punt: kick the ball to the other team.\n"
            "C. Try for a first down: run or pass to gain the yards needed for a first down.\n\n"
            "Answer with the letter of the best action.",
            message,
        )
        self.assertIn("A. Punt: kick", ob.user_message(ROWS[1]))
        self.assertNotIn("C.", ob.user_message(ROWS[1]))

    def test_examples_pick_parts_and_gold(self):
        train = ob.examples(ROWS, "train")
        self.assertEqual([e["play_key"] for e in train], ["g1:1", "g1:2"])
        self.assertEqual([(e["names"], e["gold_index"]) for e in train],
                         [(["field_goal", "punt", "try_for_first_down"], 1), (["punt", "try_for_first_down"], 1)])
        self.assertEqual([e["play_key"] for e in ob.examples(ROWS, "heldout", trial_only=True)], ["g2:1"])
        self.assertEqual(len(ob.examples(ROWS, "train", limit=1)), 1)
        with self.assertRaises(ValueError):
            ob.examples(ROWS, "test")

    def test_masks_and_action_columns(self):
        two = ob.examples(ROWS, "train")[1]  # punt and trying for a first down
        self.assertEqual(ob.letter_allowed(two), [True, True, False])
        self.assertEqual(ob.action_allowed(two), [False, True, True])
        self.assertEqual(ob.action_gold(two), 2)
        self.assertEqual(ob.by_letter(two, [9.0, 1.0, 2.0]), [1.0, 2.0])

    def test_an_unknown_or_missing_action_stops(self):
        bad = row("g3:1", "g3", "train", ["punt", "field_goal"], "punt")
        bad["options"][0]["name"] = "kneel"
        with self.assertRaises(ValueError):
            ob.sorted_names(bad)
        missing = row("g3:2", "g3", "train", ["punt", "field_goal"], "try_for_first_down")
        with self.assertRaises(ValueError):
            ob.examples([missing], "train")


class PlanTests(unittest.TestCase):
    def test_batch_ones_full_run_is_170_steps(self):
        self.assertEqual(ob.steps_per_pass(2704, 8, 4), 85)
        plan = ob.step_plan(2704, 8, 4, 2, seed=3407)
        self.assertEqual(len(plan), 170)
        for start in (0, 85):  # each pass covers every play once
            plays = [i for step in plan[start:start + 85] for batch in step["batches"] for i in batch]
            self.assertEqual(sorted(plays), list(range(2704)))
        self.assertEqual(len(plan[84]["batches"]), 2)  # 338 batches: the pass ends with 2
        self.assertAlmostEqual(plan[84]["epoch"], 1.0)
        self.assertAlmostEqual(plan[-1]["epoch"], 2.0)

    def test_seed_and_max_steps(self):
        self.assertEqual(ob.step_plan(50, 8, 4, 2, seed=1), ob.step_plan(50, 8, 4, 2, seed=1))
        self.assertNotEqual(ob.step_plan(50, 8, 4, 2, seed=1), ob.step_plan(50, 8, 4, 2, seed=2))
        self.assertEqual(len(ob.step_plan(2704, 8, 4, 2, seed=1, max_steps=10)), 10)
        self.assertEqual(len(ob.step_plan(20, 8, 4, 2, seed=1, max_steps=5)), 5)  # 1 step a pass: 5 passes

    def test_cosine_schedule(self):
        rates = [ob.cosine_with_warmup(step, 10, 170) for step in range(171)]
        self.assertEqual(rates[0], 0.0)
        self.assertAlmostEqual(rates[5], 0.5)
        self.assertEqual(rates[10], 1.0)
        self.assertAlmostEqual(rates[90], 0.5)  # halfway through the 160 steps after the warm-up
        self.assertAlmostEqual(rates[170], 0.0)
        self.assertTrue(all(a >= b for a, b in zip(rates[10:], rates[11:])))

    def test_game_folds_keep_games_whole(self):
        games = [f"g{i // 3}" for i in range(60)]
        fold = ob.game_folds(games, 5, seed=7)
        for game in set(games):
            self.assertEqual(len({f for g, f in zip(games, fold) if g == game}), 1)
        self.assertEqual(sorted(set(fold)), [0, 1, 2, 3, 4])
        self.assertEqual(fold, ob.game_folds(games, 5, seed=7))


class CalibrationTests(unittest.TestCase):
    def test_softmax_and_nll(self):
        self.assertEqual(ob.softmax([0.0, 0.0]), [0.5, 0.5])
        p = ob.softmax([2.0, 0.0], temperature=2.0)
        self.assertAlmostEqual(p[0], 1 / (1 + math.exp(-1)))
        self.assertAlmostEqual(ob.mean_nll([[2.0, 0.0]], [0], 2.0), -math.log(p[0]))
        with self.assertRaises(ValueError):
            ob.softmax([1.0], temperature=0)

    def test_fit_temperature_finds_the_minimum(self):
        rng = random.Random(5)
        rows, gold = [], []
        for _ in range(400):  # scores drawn so that the truth is the softmax of scores / 2
            z = [rng.gauss(0, 3) for _ in range(3)]
            p = ob.softmax(z, 2.0)
            rows.append(z)
            gold.append(rng.choices(range(3), weights=p)[0])
        t = ob.fit_temperature(rows, gold)
        self.assertTrue(1.5 < t < 2.7, t)
        best = ob.mean_nll(rows, gold, t)
        for other in (0.5, 1.0, t * 0.9, t * 1.1, 4.0):
            self.assertLessEqual(best, ob.mean_nll(rows, gold, other) + 1e-9)
        self.assertAlmostEqual(ob.fit_temperature([[100.0, 0.0]] * 5, [0] * 5), 0.05, places=3)  # the bound

    def test_calibration_error_worked_example(self):
        # two plays at 0.95 (one right), two at 0.55 (both right): |0.5 - 0.95| x 0.5 + |1 - 0.55| x 0.5
        self.assertAlmostEqual(ob.calibration_error([0.95, 0.95, 0.55, 0.55], [True, False, True, True]), 0.45)

    def test_cross_check(self):
        self.assertIsNone(ob.cross_check([[1.0, 0.0]] * 9, [0] * 9))
        rows = [[1.0, 0.0, -1.0], [0.0, 2.0, 0.0]] * 10
        result = ob.cross_check(rows, [0, 1] * 10)
        self.assertEqual((result["items"], result["accuracy"]), (20, 1.0))
        self.assertEqual(len(result["temperatures, cross-check"]), 2)
        self.assertTrue(0.05 <= result["temperature"] <= 20)

    def test_prediction_matches_the_scorer_format(self):
        ex = ob.examples(ROWS, "heldout")[0]
        p = ob.prediction(ex, [1.0, 2.0, 0.5], seconds=0.2, prompt_tokens=300, temperature=1.5)
        scorer.check_prediction(p, ex["names"])
        self.assertAlmostEqual(sum(p["probs"].values()), 1.0)
        self.assertEqual(p["order"], ["field_goal", "punt", "try_for_first_down"])
        self.assertIsNone(ob.prediction(ex, [1.0, 2.0, 0.5], 0.2, 300)["probs_calibrated"])
        with self.assertRaises(ValueError):
            ob.prediction(ex, [1.0, 2.0], 0.2, 300)

    def test_run_summary(self):
        metrics = {
            "data": {"calibration": {"accuracy": 0.86}, "last_train_loss": 0.31},
            "seconds": {"wall, this run: load to metrics": 1300.0},
            "training": {"steps": 170},
            "decisions": {"decisions": 651},
            "cost": {"compute_units_run": 0.99, "usd_run": 0.099},
            "card_energy": {"wh_training": 21.0, "wh_prediction": 2.6},
        }
        s = ob.run_summary("letter", 3407, metrics)
        self.assertEqual((s["run"], s["design"], s["seed"], s["training_steps"]), ("letter_seed3407", "letter", 3407, 170))
        self.assertEqual((s["last_train_loss"], s["calibrated_accuracy"]), (0.31, 0.86))


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TorchTests(unittest.TestCase):
    """A tiny made-up network with the parts of a causal language model the build uses."""

    def setUp(self):
        import torch

        torch.manual_seed(0)

        class Tiny(torch.nn.Module):
            def __init__(self, vocab=40, width=16):
                super().__init__()
                self.embed = torch.nn.Embedding(vocab, width)
                self.mix = torch.nn.Linear(width, width)
                self.lm_head = torch.nn.Linear(width, vocab, bias=False)

            def get_input_embeddings(self):
                return self.embed

            def get_output_embeddings(self):
                return self.lm_head

            def forward(self, input_ids, attention_mask, logits_to_keep=0, use_cache=False):
                h = self.embed(input_ids) * attention_mask[..., None]
                h = torch.tanh(self.mix(torch.cumsum(h, dim=1)))  # each place sees only earlier places
                keep = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
                return SimpleNamespace(logits=self.lm_head(h[:, keep, :]))

        self.torch = torch
        self.model = Tiny()
        self.letters = [30, 31, 32]
        self.pad = 0

    def test_reading_kept_positions_matches_every_position_and_alone(self):
        ids = [[5, 6, 7, 8], [9, 10], [11, 12, 13]]
        check = ob.check_reading(self.model, ids, self.pad, self.letters)
        self.assertLess(check["kept positions against every position"], 1e-5)
        self.assertLess(check["in a batch against alone"], 1e-5)

    def test_features_are_the_output_layers_input(self):
        torch = self.torch
        ids = [[5, 6, 7], [9, 10]]
        with torch.no_grad():
            scores, hidden = ob.read_last(self.model, ids, self.pad, self.letters, features=True)
            again = hidden @ self.model.lm_head.weight[self.letters].T
        self.assertEqual(tuple(hidden.shape), (2, 16))
        self.assertTrue(torch.allclose(scores, again, atol=1e-5))
        self.assertEqual(tuple(ob.read_batched(self.model, ids * 5, self.pad, self.letters, batch_size=4).shape), (10, 16))

    def test_masked_scores(self):
        torch = self.torch
        out = ob.masked_scores(torch.zeros(2, 3), [[True, True, False], [True, True, True]])
        self.assertTrue(torch.isinf(out[0, 2]) and out[0, 2] < 0 and torch.isfinite(out[1]).all())

    def test_training_learns_a_toy_rule(self):
        # The prompt's token 20 + k says the answer is letter k; two-action plays never offer C.
        rng = random.Random(1)
        ids, allowed, gold = [], [], []
        for _ in range(64):
            k = rng.randrange(3)
            three = k == 2 or rng.random() < 0.5
            ids.append([rng.randrange(1, 20) for _ in range(rng.randrange(2, 6))] + [20 + k])
            allowed.append([True, True, three])
            gold.append(k)
        log, seconds = ob.train_letters(
            self.model, ids, allowed, gold, self.letters, self.pad, seed=3, batch_size=8, accumulation=2,
            passes=12, learning_rate=0.05, warmup_steps=2, weight_decay=0.0,
        )
        self.assertEqual(len(log), 12 * 4)
        self.assertEqual(sorted(seconds), list(range(1, 49)))
        self.assertLess(sum(e["loss"] for e in log[-4:]) / 4, 0.5 * sum(e["loss"] for e in log[:4]) / 4)
        reads = ob.score_one_by_one(self.model, ids, self.pad, self.letters)
        right = sum(max(range(3), key=lambda j: r["scores"][j] if allowed[i][j] else -1e9) == gold[i]
                    for i, r in enumerate(reads))
        self.assertGreater(right, 56)
        self.assertEqual(reads[0]["prompt_tokens"], len(ids[0]))

    def test_frozen_layer_picks_a_strength_and_separates_actions(self):
        torch = self.torch
        g = torch.Generator().manual_seed(2)
        centres = torch.randn(3, 12, generator=g) * 2
        gold = [i % 3 for i in range(150)]
        features = torch.stack([centres[k] + torch.randn(12, generator=g) for k in gold])
        allowed = [[True, True, True]] * 150
        games = [f"g{i // 5}" for i in range(150)]
        layer = ob.train_frozen_layer(features, allowed, gold, games, seed=4, iterations=50)
        self.assertIn(layer["strength"], ob.HEAD_STRENGTHS)
        self.assertEqual(layer["strength at an end of the range"],
                         layer["strength"] in (min(ob.HEAD_STRENGTHS), max(ob.HEAD_STRENGTHS)))
        edge = ob.train_frozen_layer(features, allowed, gold, games, seed=4, strengths=(1e-4, 1e-3), iterations=50)
        self.assertTrue(edge["strength at an end of the range"])  # two values: any pick is at an end
        self.assertEqual(ob.HEAD_STRENGTHS[-1], 1000.0)
        self.assertEqual(set(layer["cross-check loss by strength"]), {f"{s:g}" for s in ob.HEAD_STRENGTHS})
        scores = ob.layer_scores(layer, features)
        right = sum(max(range(3), key=row.__getitem__) == k for row, k in zip(scores, gold))
        self.assertGreater(right, 135)
        record = ob.layer_record(layer)
        self.assertEqual((len(record["weight"]), len(record["weight"][0]), len(record["bias"])), (3, 12, 3))


if __name__ == "__main__":
    unittest.main()
