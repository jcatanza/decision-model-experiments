"""Tests for batch 5's shared code: the seven kinds of move, the head, the scores, the runs, the cap,
the reading checks with their two limits, the float32 proof reading, the training loop and the
full run's forecast. They run no real model.

    uvx --offline --with pandas --with numpy --with matplotlib --with torch python -I -m unittest discover -s tests

The torch tests use a tiny made-up network and skip when torch is missing.
"""

import importlib.util
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from decision_model import layer_record as lr  # noqa: E402
from decision_model import own_build as ob  # noqa: E402
from decision_model import poker_build as pb  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None


def example(moves, gold_index=0, phase="postflop", key="k"):
    return {"key": key, "part": "validation", "phase": phase, "street": "flop" if phase == "postflop" else "preflop",
            "moves": [pb.move_text(m) for m in moves], "gold_index": gold_index, "message": "made-up"}


class SevenKindsTests(unittest.TestCase):
    def test_two_amounts_of_one_kind_are_smaller_and_larger(self):
        self.assertEqual(pb.kinds_of(["Check", "Bet 2", "Bet 4"]), ["check", "bet, smaller", "bet, larger"])
        self.assertEqual(pb.kinds_of(["Check", "Bet 4", "Bet 2"]), ["check", "bet, larger", "bet, smaller"])
        self.assertEqual(pb.kinds_of(["fold", "call", "raise 9", "raise 3.0"]),
                         ["fold", "call", "raise, larger", "raise, smaller"])
        self.assertEqual(pb.kinds_of(["Check", "Bet 3"]), ["check", "bet, smaller"])  # a lone bet is the smaller
        self.assertEqual(pb.kinds_of(["allin", "call", "fold"]), [None, "call", "fold"])

    def test_a_list_it_cannot_place_stops(self):
        for moves in (["Bet 2", "Bet 4", "Bet 8"], ["Check", "Check"], ["Bet 2", "bet 2.0"], ["fold", "shove"]):
            with self.assertRaises(ValueError, msg=moves):
                pb.kinds_of(moves)

    def test_the_head_has_17927_weights(self):
        self.assertEqual(len(pb.KINDS), 7)
        self.assertEqual(pb.head_weight_count(), 2560 * 7 + 7)
        self.assertEqual(pb.head_weight_count(), 17_927)
        self.assertEqual(pb.HIDDEN_4B, lr.MODELS["4B"]["hidden"])

    @unittest.skipUnless(HAS_TORCH, "torch is not installed")
    def test_the_head_s_real_shape_holds_17927_weights(self):
        import torch

        head = torch.nn.Linear(lr.MODELS["4B"]["hidden"], len(pb.KINDS))
        self.assertEqual(sum(p.numel() for p in head.parameters()), 17_927)
        self.assertEqual(sum(p.numel() for p in head.parameters()), pb.head_weight_count())

    def test_all_in_and_unlisted_kinds_get_no_probability(self):
        scores = [0.0] * 7
        scores[pb.KINDS.index("raise, larger")] = 50.0  # not listed below: it must not take any probability
        probs = pb.move_probs_from_kinds(scores, ["allin", "call", "fold"])
        self.assertEqual(probs[0], 0.0)
        self.assertAlmostEqual(sum(probs), 1.0)
        self.assertAlmostEqual(probs[1], 0.5)
        mask = pb.kind_mask(["allin", "call", "fold"])
        self.assertEqual([k for k, m in zip(pb.KINDS, mask) if m], ["fold", "call"])
        with self.assertRaises(ValueError):
            pb.move_probs_from_kinds(scores, ["allin"])

    def test_the_gold_kind_and_the_most_common_move_rule(self):
        self.assertEqual(pb.gold_kind(example(["Check", "Bet 2", "Bet 4"], 2)), pb.KINDS.index("bet, larger"))
        with self.assertRaises(ValueError):
            pb.gold_kind(example(["allin", "call"], 0))
        counts = pb.kind_counts([example(["fold", "call"], 1), example(["fold", "call"], 1), example(["fold", "call"], 0)])
        self.assertEqual(counts["call"], 2)
        self.assertEqual(pb.rule_choice(["allin", "fold", "call"], counts), 2)
        self.assertEqual(pb.rule_choice(["check", "bet 3"], counts), 0)  # a tie at 0 goes to the earlier kind

    @unittest.skipUnless(HAS_TORCH, "torch is not installed")
    def test_the_head_learns_a_clear_pattern_and_counts_its_weights(self):
        import torch

        torch.manual_seed(0)
        n, hidden = 120, 6
        features = torch.randn(n, hidden)
        lists = [["Check", "Bet 2", "Bet 4"]] * n
        gold = [0 if features[i, 0] < -0.4 else (1 if features[i, 0] < 0.4 else 2) for i in range(n)]
        masks = [pb.kind_mask(m) for m in lists]
        gold_kinds = [pb.KINDS.index(pb.kinds_of(m)[g]) for m, g in zip(lists, gold)]
        head = pb.train_head(features, masks, gold_kinds, strengths=(1e-3, 1e-2), folds=5, iterations=50)
        self.assertEqual(head["weights"], hidden * 7 + 7)
        scores = pb.head_kind_scores(head, features)
        chosen = [max(range(3), key=pb.move_probs_from_kinds(s, m).__getitem__) for s, m in zip(scores, lists)]
        self.assertGreater(sum(c == g for c, g in zip(chosen, gold)) / n, 0.9)


class ScoreTests(unittest.TestCase):
    def test_pre_flop_and_post_flop_are_scored_apart_and_together(self):
        rows = [
            pb.prediction(example(["fold", "call", "raise 3"], 1, "preflop", "a"), [0.0, 2.0, 1.0], 0.1, 300),
            pb.prediction(example(["fold", "call", "raise 3"], 2, "preflop", "b"), [0.0, 2.0, 1.0], 0.1, 300),
            pb.prediction(example(["Check", "Bet 2", "Bet 4"], 1, "postflop", "c"), [0.0, 0.0, 3.0], 0.1, 320),
            pb.prediction(example(["Check", "Bet 2"], 0, "postflop", "d"), [5.0, 0.0], 0.1, 320),
        ]
        summary = pb.accuracy_summary(rows)
        self.assertEqual(summary["all"], {"decisions": 4, "exact match": 0.5, "action accuracy": 0.75})
        self.assertEqual(summary["preflop"], {"decisions": 2, "exact match": 0.5, "action accuracy": 0.5})
        self.assertEqual(summary["postflop"], {"decisions": 2, "exact match": 0.5, "action accuracy": 1.0})
        self.assertEqual(set(summary["by the solver's kind of move"]), {"bet", "call", "check", "raise"})
        with self.assertRaises(ValueError):
            pb.prediction(example(["fold", "call"]), [1.0], 0.1, 10)


class RunTests(unittest.TestCase):
    def test_the_trial_and_the_three_parts(self):
        self.assertEqual(pb.check_runs(pb.runs_for("trial")),
                         ["head_only", "lora_4bit_seed3407", "lora_16bit_seed3407", "rslora_64_seed3407"])
        self.assertEqual(pb.check_runs(pb.runs_for("full", 1)),
                         ["head_only", "lora_4bit_seed3407", "lora_4bit_seed3408", "lora_4bit_seed3409"])
        self.assertEqual(pb.check_runs(pb.runs_for("full", 2)), [f"lora_16bit_seed{s}" for s in (3407, 3408, 3409)])
        self.assertEqual(pb.check_runs(pb.runs_for("full", 3)), [f"rslora_64_seed{s}" for s in (3407, 3408, 3409)])
        every = [run for part in pb.FULL_PARTS for run in pb.runs_for("full", part)]
        self.assertEqual(len(every), 10)  # head only and three seeds of three LoRA methods
        for bad in (("trial", 1), ("full", None), ("full", 4), ("both", None)):
            with self.assertRaises(ValueError):
                pb.runs_for(*bad)
        for runs in ([("head_only", 3407)], [("lora_4bit", None)], [("lora_8bit", 3407)],
                     [("lora_4bit", 3407), ("lora_4bit", 3407)], [("lora_4bit", True)]):
            with self.assertRaises(ValueError):
                pb.check_runs(runs)

    def test_the_methods_and_their_scales(self):
        self.assertEqual(pb.lora_scale("lora_4bit"), 1.0)
        self.assertEqual(pb.lora_scale("lora_16bit"), 1.0)
        self.assertEqual(pb.lora_scale("rslora_64"), 2.0)  # 16 / sqrt(64)
        self.assertIsNone(pb.lora_scale("head_only"))
        self.assertEqual(16 * pb.LORA_WEIGHTS_PER_RANK, 30_474_240)  # batch 3's count at rank 16
        self.assertEqual(pb.SEEDS, (3407, 3408, 3409))

    def test_group_sizes(self):
        self.assertEqual(pb.check_group_size(8), 4)
        self.assertEqual(pb.check_group_size(4), 8)
        for bad in (2, 16, True, "8"):
            with self.assertRaises(ValueError):
                pb.check_group_size(bad)
        self.assertEqual(pb.trial_group_sizes(8), (8, 4))
        self.assertEqual(pb.trial_group_sizes(4), (4,))
        self.assertEqual(sum(pb.PART_SIZES["train"].values()), pb.STEPS * pb.ROWS_PER_STEP)

    def test_longest_rows_pick_the_widest_group(self):
        self.assertEqual(pb.longest_rows([5, 9, 7, 9, 1], 3), [1, 3, 2])


class CapTests(unittest.TestCase):
    def test_the_cap_is_48_and_counts_the_units_spent_before(self):
        # 40 in request 219; Joseph raised it to 45 on 15 December 2026 (request 300), and to 48
        # on 20 December 2026 (request 373).
        self.assertEqual(pb.COMPUTE_UNIT_CAP, 48.0)
        clock = lambda: 3600.0  # noqa: E731  one hour after the start
        self.assertAlmostEqual(pb.check_cap(0.0, 2.73, spent_before=30.0, clock=clock), 32.73)
        self.assertAlmostEqual(pb.check_cap(0.0, 2.73, spent_before=43.0, clock=clock), 45.73)  # past the old cap of 45
        with self.assertRaisesRegex(RuntimeError, "cap of 48"):
            pb.check_cap(0.0, 2.73, spent_before=45.5, clock=clock)
        with self.assertRaisesRegex(RuntimeError, "cap of 48"):
            pb.check_cap(0.0, 48.0, clock=clock)  # reaching the cap exactly stops too

    def test_the_units_spent_before_must_be_under_the_cap(self):
        self.assertEqual(pb.check_spent_before(0), 0.0)
        self.assertEqual(pb.check_spent_before("12.5"), 12.5)
        self.assertEqual(pb.check_spent_before(0.74), 0.74)  # the trial's billed units
        self.assertEqual(pb.check_spent_before(45), 45.0)  # the old cap refused it
        for bad in (-0.1, 48, 49):
            with self.assertRaises(ValueError):
                pb.check_spent_before(bad)


class ReadingLimitTests(unittest.TestCase):
    def test_batch_5_keeps_no_limits_or_reading_check_of_its_own(self):
        # Batch 5 uses layer_record's reading checks and limits (pull request 7), with no second copy.
        for name in ("KEPT_POSITIONS_TOLERANCE", "BATCH_ALONE_TOLERANCE", "FLOAT32_TOLERANCE", "check_reading",
                     "load_model_float32"):
            self.assertFalse(hasattr(pb, name), name)
        self.assertEqual(lr.KEPT_AGAINST_EVERYWHERE_LIMIT, 0.5)
        self.assertEqual(lr.BATCH_AGAINST_ALONE_LIMIT, 1.0)
        self.assertEqual(lr.PROOF_LIMIT, 0.01)

    def test_the_proof_failure_prefix_is_layer_records_label(self):
        source = Path(lr.__file__).read_text()
        self.assertIn('label="32-bit proof reading"', source)
        self.assertIn('raise RuntimeError(f"{label} failed:', source)
        self.assertEqual(pb.PROOF_FAILED, "32-bit proof reading failed")


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class Float32ProofTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model_dir = Path(tmp.name)
        (self.model_dir / "model-00001-of-00002.safetensors").write_bytes(b"x" * 300)
        (self.model_dir / "model-00002-of-00002.safetensors").write_bytes(b"x" * 200)
        (self.model_dir / "config.json").write_text("{}")

    def test_the_weights_in_float32_take_twice_the_stored_bytes(self):
        self.assertEqual(pb.float32_need_bytes(self.model_dir), 1000)
        real = 5_329_398_688 + 3_990_429_408  # the 4B model's two stored files, batch 3's pins
        self.assertAlmostEqual(2 * real / 1e9, 18.64, places=2)

    def test_a_card_too_full_skips_the_proof_and_says_why(self):
        loads = []
        record = pb.float32_proof(self.model_dir, [[1, 2]], 0, [1, 2], margin=3e9, free=lambda: (2e9, 24e9),
                                  load=lambda d: loads.append(d))
        self.assertFalse(record["ran"])
        self.assertIn("did not run", record["reason"])
        self.assertEqual(loads, [])

    def test_a_card_without_room_for_the_scores_at_every_position_skips_the_read(self):
        from test_build_notebook_batch4 import VOCAB, tiny_layered_class

        ids = [[5, 6, 7, 8, 9], [10, 11]]
        scores_bytes = 2 * 5 * VOCAB * 4  # two prompts as wide as the longest, every row of the output layer
        free = iter([(24e9, 24e9), (scores_bytes + pb.READ_MARGIN_BYTES - 1, 24e9)])
        record = pb.float32_proof(self.model_dir, ids, 0, [1, 2, 3], margin=0, free=lambda: next(free),
                                  load=lambda d: (tiny_layered_class()(4, 8, tie=False), None))
        self.assertFalse(record["ran"])
        self.assertEqual(record["scores at every position, bytes"], scores_bytes)
        self.assertIn("scores at every position", record["reason"])
        self.assertNotIn("comparison", record)

    def test_a_sound_model_passes_in_float32_and_tf32_comes_back(self):
        import torch

        from test_build_notebook_batch4 import tiny_layered_class

        torch.manual_seed(0)
        model = tiny_layered_class()(4, 8, tie=False)
        before = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
        ids = [[5, 6, 7, 8, 9], [10, 11], [12, 13, 14]]
        record = pb.float32_proof(self.model_dir, ids, 0, [1, 2, 3], margin=0, free=lambda: (24e9, 24e9),
                                  load=lambda d: (model, None))
        self.assertTrue(record["ran"])
        self.assertLess(record["comparison"][lr.BATCH], 1e-5)
        self.assertLess(record["comparison"][lr.KEPT], 1e-5)
        self.assertEqual(record["comparison"]["limits, logits"], {lr.KEPT: lr.PROOF_LIMIT, lr.BATCH: lr.PROOF_LIMIT})
        self.assertEqual(record["comparison"]["bfloat16 autocast"], "off")
        self.assertEqual((torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32), before)

    def test_each_reading_of_the_free_bytes_first_empties_the_cache(self):
        import torch

        from test_build_notebook_batch4 import tiny_layered_class

        events = []

        def free():
            events.append("free")
            return 24e9, 24e9

        model = tiny_layered_class()(4, 8, tie=False)
        with mock.patch.object(torch.cuda, "empty_cache", lambda: events.append("empty")):
            pb.float32_proof(self.model_dir, [[5, 6, 7], [10, 11]], 0, [1, 2, 3], margin=0, free=free,
                             load=lambda d: (model, None))
        self.assertEqual(events[:4], ["empty", "free", "empty", "free"])  # before loading, then after

    def test_a_padding_fault_stops_the_run(self):
        import torch

        class Leaky(torch.nn.Module):
            """Every place sees the mean of the whole row, padding included: a padding fault."""

            def __init__(self):
                super().__init__()
                self.embed = torch.nn.Embedding(50, 4)
                self.out = torch.nn.Linear(4, 50)

            def get_input_embeddings(self):
                return self.embed

            def get_output_embeddings(self):
                return self.out

            def forward(self, input_ids, attention_mask, logits_to_keep=0, use_cache=False):
                h = self.embed(input_ids)
                h = h + h.mean(dim=1, keepdim=True)
                keep = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
                return type("Out", (), {"logits": self.out(h[:, keep, :]) * 20})()

        torch.manual_seed(0)
        with self.assertRaisesRegex(pb.ReadingMismatch, "in a batch against alone differ by"):
            pb.float32_proof(self.model_dir, [[5, 6, 7, 8, 9], [10, 11]], 0, [1, 2, 3], margin=0,
                             free=lambda: (24e9, 24e9), load=lambda d: (Leaky(), None))

    def test_a_model_not_in_float32_is_not_a_reading_mismatch(self):
        # Any failure other than a difference past the limit stays a plain error, which the trial
        # records before it goes on.
        import torch

        from test_build_notebook_batch4 import tiny_layered_class

        model = tiny_layered_class()(4, 8, tie=False).to(torch.bfloat16)
        with self.assertRaises(RuntimeError) as caught:
            pb.float32_proof(self.model_dir, [[5, 6, 7], [10, 11]], 0, [1, 2, 3], margin=0,
                             free=lambda: (24e9, 24e9), load=lambda d: (model, None))
        self.assertNotIsInstance(caught.exception, pb.ReadingMismatch)
        self.assertIn("needs every weight in float32", str(caught.exception))


class FakeCounter:
    def __init__(self):
        self.value = 0

    def read(self):
        self.value += 1000
        return self.value


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class TrainingTests(unittest.TestCase):
    def setUp(self):
        import torch

        from test_build_notebook_batch4 import tiny_layered_class

        torch.manual_seed(0)
        self.model = tiny_layered_class()(4, 8, tie=False)
        n = 40
        self.ids = [[(7 * i + j) % 900 + 10 for j in range(3 + i % 5)] for i in range(n)]
        self.allowed = [[True, True, i % 2 == 0, False] for i in range(n)]
        self.gold = [i % 2 for i in range(n)]
        self.keys = [f"k{i}" for i in range(n)]

    def train(self, **kwargs):
        settings = dict(seed=3407, group_size=8, steps=3, learning_rate=1e-2, warmup_steps=1, weight_decay=0.01,
                        max_grad_norm=1.0, counter=FakeCounter(), run="lora_4bit_seed3407")
        settings.update(kwargs)
        return pb.train_letters(self.model, self.ids, self.allowed, self.gold, [1, 2, 3, 4], 0, self.keys, **settings)

    def test_each_step_adds_up_32_rows_in_groups_and_logs_a_loss(self):
        record = self.train()
        self.assertEqual([entry["step"] for entry in record["log"]], [1, 2, 3])
        self.assertTrue(all(math.isfinite(entry["loss"]) for entry in record["log"]))
        training = [c for c in record["calls"] if c["phase"] == "training"]
        self.assertEqual([sum(c["batch_size"] for c in training if c["call"] == s) for s in (1, 2, 3)], [32, 8, 32])
        self.assertTrue(all(c["batch_size"] <= 8 for c in training))
        self.assertEqual(set(record["seconds"]), {1, 2, 3})
        self.assertFalse(self.model.training)

    def test_the_guard_runs_before_every_group_and_can_stop_training(self):
        seen = []
        record = self.train(guard=lambda: seen.append(1))
        self.assertEqual(len(seen), len(record["calls"]))

        def stop_at_the_fifth():
            seen.append(1)
            if len(seen) == 5:
                raise RuntimeError("made-up: the batch reaches its cap of 48")

        seen.clear()
        record = {"log": [], "seconds": {}, "calls": []}
        with self.assertRaisesRegex(RuntimeError, "cap of 48"):
            self.train(guard=stop_at_the_fifth, record=record)
        self.assertEqual(len(record["calls"]), 4)  # what ran before the stop is kept
        self.assertEqual(len(record["log"]), 1)

    def test_the_widest_group_trains_once_after_the_planned_steps(self):
        widest = pb.longest_rows([len(one) for one in self.ids], 8)
        longest = {"ids": [self.ids[i] for i in widest], "allowed": [self.allowed[i] for i in widest],
                   "gold": [self.gold[i] for i in widest], "keys": [self.keys[i] for i in widest]}
        record = self.train(longest=longest)
        last = record["calls"][-1]
        self.assertEqual((last["phase"], last["call"], last["batch_size"]), ("longest prompts", 4, 8))
        self.assertEqual(last["word pieces with padding, total"], 8 * max(len(one) for one in self.ids))
        self.assertEqual(len(record["log"]), 3)

    def test_the_widest_group_leaves_the_adapters_as_the_planned_steps_left_them(self):
        # With as many warm-up steps as planned steps, the schedule's multiplier is back at 1 after
        # them, so an update by the widest group would change the weights at the full rate.
        import copy

        import torch

        widest = pb.longest_rows([len(one) for one in self.ids], 8)
        longest = {"ids": [self.ids[i] for i in widest], "allowed": [self.allowed[i] for i in widest],
                   "gold": [self.gold[i] for i in widest], "keys": [self.keys[i] for i in widest]}
        start = copy.deepcopy(self.model)
        self.train(warmup_steps=3)
        planned_only = copy.deepcopy(self.model)
        self.model = start
        self.train(warmup_steps=3, longest=longest)
        for (name, a), (_, b) in zip(planned_only.named_parameters(), self.model.named_parameters()):
            self.assertTrue(torch.equal(a, b), name)

    def test_a_widest_group_whose_gradient_is_not_finite_leaves_the_adapters_unchanged(self):
        # Without the check, AdamW at a learning rate of 0 still writes 0 times NaN, which is NaN.
        import copy

        import torch

        widest = pb.longest_rows([len(one) for one in self.ids], 8)
        longest = {"ids": [self.ids[i] for i in widest], "allowed": [self.allowed[i] for i in widest],
                   "gold": [self.gold[i] for i in widest], "keys": [self.keys[i] for i in widest]}
        start = copy.deepcopy(self.model)
        self.train()
        planned_only = copy.deepcopy(self.model)
        self.model = start
        real, groups = pb._group_loss, []

        def nan_for_the_widest_group(model, ids, *args):
            groups.append(1)
            loss = real(model, ids, *args)
            return loss * float("nan") if len(groups) == 10 else loss  # 9 planned groups, then the widest

        with mock.patch.object(pb, "_group_loss", nan_for_the_widest_group):
            record = self.train(longest=longest)
        last = record["calls"][-1]
        self.assertEqual(last["phase"], "longest prompts")
        self.assertFalse(math.isfinite(last["grad_norm"]))
        self.assertFalse(last["optimizer step at a learning rate of 0"])
        for (name, a), (_, b) in zip(planned_only.named_parameters(), self.model.named_parameters()):
            self.assertTrue(torch.equal(a, b), name)

    def test_a_planned_step_whose_gradient_is_not_finite_stops_training_before_its_update(self):
        import copy

        import torch

        start = copy.deepcopy(self.model)
        self.train(steps=1)
        after_step_1 = copy.deepcopy(self.model)
        self.model = start
        real, groups = pb._group_loss, []

        def nan_in_step_2(model, ids, *args):
            groups.append(1)
            loss = real(model, ids, *args)
            return loss * float("nan") if len(groups) == 5 else loss  # step 1 has 4 groups, step 2 one

        record = {"log": [], "seconds": {}, "calls": []}
        with mock.patch.object(pb, "_group_loss", nan_in_step_2):
            with self.assertRaisesRegex(RuntimeError, "stopped at step 2: .* not finite"):
                self.train(record=record)
        self.assertEqual([entry["step"] for entry in record["log"]], [1, 2])
        self.assertFalse(math.isfinite(record["log"][-1]["grad_norm"]))
        self.assertEqual(set(record["seconds"]), {1, 2})
        for (name, a), (_, b) in zip(after_step_1.named_parameters(), self.model.named_parameters()):
            self.assertTrue(torch.equal(a, b), name)

    def test_a_finite_widest_group_records_its_step_at_a_learning_rate_of_0(self):
        widest = pb.longest_rows([len(one) for one in self.ids], 8)
        longest = {"ids": [self.ids[i] for i in widest], "allowed": [self.allowed[i] for i in widest],
                   "gold": [self.gold[i] for i in widest], "keys": [self.keys[i] for i in widest]}
        last = self.train(longest=longest)["calls"][-1]
        self.assertTrue(math.isfinite(last["grad_norm"]))
        self.assertTrue(last["optimizer step at a learning rate of 0"])

    def test_scoring_reads_each_decision_alone_after_untimed_warm_up_calls(self):
        seen = []
        scores, calls = pb.score_calls(self.model, self.ids[:6], self.keys[:6], 0, [1, 2, 3, 4], warmup=2,
                                       counter=FakeCounter(), run="r", guard=lambda: seen.append(1))
        self.assertEqual(len(scores), 6)
        self.assertEqual([c["phase"] for c in calls], ["warm-up"] * 2 + ["scoring"] * 6)
        self.assertEqual(len(seen), 8)
        self.assertTrue(all(c["batch_size"] == 1 for c in calls))
        self.assertEqual(calls[2]["card_energy_mj, counter"], 1000)


def attempt(size, per_row, fits=True, first=None):
    return {"group size": size, "fits": fits, "seconds per training row, after the first step": per_row,
            "step seconds": {"first": first if first is not None or per_row is None else 32 * per_row}}


def trial_run(method, phase_seconds, per_row=None, recording=None, scoring=0.05, attempts=None, recorded=250):
    return {
        "run": method, "method": method, "phase seconds": phase_seconds,
        "calls by phase, seconds per row": {k: v for k, v in (("recording", recording), ("scoring", scoring)) if v},
        "rows by phase": {"recording": recorded} if recording else {},
        "attempts": attempts if attempts is not None else (None if per_row is None else [attempt(8, per_row)]),
    }


class ForecastTests(unittest.TestCase):
    def test_each_part_costs_its_setup_and_its_models(self):
        runs = [
            trial_run("head_only", {"load": 60.0}, recording=0.02, scoring=0.04),
            trial_run("lora_4bit", {"load": 60.0}, per_row=0.1),
            trial_run("lora_16bit", {"load": 40.0}, per_row=0.06),
            trial_run("rslora_64", {"load": 40.0}, per_row=0.07),
        ]
        found = pb.predict_full_run(runs, setup_seconds=600.0, cu_per_hour=2.73, group_size=8, trial_units=1.5)
        head = 60 + 0.02 * 8740 + 0.04 * 3305
        lora_4bit = 60 + 170 * 32 * 0.1 + 0.05 * 3305 + 30
        self.assertAlmostEqual(found["minutes per model"]["head_only"], head / 60)
        self.assertAlmostEqual(found["minutes by part"][1], (600 + head + 3 * lora_4bit) / 60)
        part2 = 600 + 3 * (40 + 170 * 32 * 0.06 + 0.05 * 3305 + 30)
        self.assertAlmostEqual(found["compute units by part"][2], part2 / 3600 * 2.73)
        total = sum(found["compute units by part"].values())
        self.assertAlmostEqual(found["compute units, trial and full run"], total + 1.5)
        self.assertEqual(found["within the cap"], total + 1.5 < 48)
        self.assertEqual(set(found["seconds per training row, how found"].values()), {"measured in groups of 8"})

    def test_the_reading_checks_the_saved_numbers_and_the_first_step_count_too(self):
        runs = [
            trial_run("head_only", {"load": 60.0, "reading_check": 4.0, "save_numbers": 2.5}, recording=0.02,
                      scoring=0.04, recorded=250),
            trial_run("lora_4bit", {"load": 60.0, "reading_check_after_training": 5.0},
                      attempts=[attempt(8, 0.1, first=12.0)]),
            trial_run("lora_16bit", {"load": 40.0}, per_row=0.06),
            trial_run("rslora_64", {"load": 40.0}, per_row=0.07),
        ]
        found = pb.predict_full_run(runs, setup_seconds=600.0, cu_per_hour=2.73, group_size=8, trial_units=1.5)
        head = 60 + 4 + 0.02 * 8740 + 2.5 * 8740 / 250 + 0.04 * 3305
        lora_4bit = 60 + 170 * 32 * 0.1 + (12.0 - 3.2) + 5 + 0.05 * 3305 + 30
        self.assertAlmostEqual(found["minutes per model"]["head_only"], head / 60)
        self.assertAlmostEqual(found["minutes per model"]["lora_4bit"], lora_4bit / 60)

    def test_a_method_that_fit_in_8_takes_the_slowdown_of_those_that_needed_4(self):
        runs = [
            trial_run("head_only", {"load": 60.0}, recording=0.02, scoring=0.04),
            trial_run("lora_4bit", {"load": 60.0}, per_row=0.1),
            trial_run("lora_16bit", {"load": 40.0}, per_row=0.06),
            trial_run("rslora_64", {"load": 40.0}, attempts=[attempt(8, 0.07, fits=False), attempt(4, 0.077)]),
        ]
        found = pb.predict_full_run(runs, setup_seconds=600.0, cu_per_hour=2.73, group_size=4, trial_units=1.5)
        lora_4bit = 60 + 170 * 32 * 0.1 * 1.1 + 0.05 * 3305 + 30
        self.assertAlmostEqual(found["minutes per model"]["lora_4bit"], lora_4bit / 60)
        self.assertIn("groups of 8 x 1.100", found["seconds per training row, how found"]["lora_4bit"])
        self.assertEqual(found["seconds per training row, how found"]["rslora_64"], "measured in groups of 4")
        # A method that ran out of memory at 8 has no ratio; with no ratio at all, the slowdown is 1.
        runs[3]["attempts"] = [attempt(8, None, fits=False), attempt(4, 0.08)]
        found = pb.predict_full_run(runs, setup_seconds=600.0, cu_per_hour=2.73, group_size=4, trial_units=1.5)
        self.assertIn("assumed, none tried both", found["seconds per training row, how found"]["lora_16bit"])
        self.assertIsNone(found["within the cap"])
        self.assertIn("lora_4bit, lora_16bit ran only in groups of 8", found["within the cap, why not known"])

    def test_out_of_memory_is_torch_s_error_or_a_failed_allocation_s_text(self):
        class OutOfMemoryError(RuntimeError):
            """Stands in for torch.cuda.OutOfMemoryError, which the check knows by its name."""

        self.assertTrue(pb.ran_out_of_memory(OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")))
        self.assertTrue(pb.ran_out_of_memory(RuntimeError("CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling x")))
        self.assertTrue(pb.ran_out_of_memory(RuntimeError("CUDA error: out of memory")))
        self.assertFalse(pb.ran_out_of_memory(RuntimeError("mat1 and mat2 shapes cannot be multiplied")))
        self.assertFalse(pb.ran_out_of_memory(ValueError("out of memory")))  # not a RuntimeError

    def test_a_missing_method_or_step_time_stops_the_forecast(self):
        runs = [trial_run("head_only", {"load": 60.0}, recording=0.02), trial_run("lora_4bit", {"load": 60.0}, 0.1)]
        with self.assertRaises(ValueError):
            pb.predict_full_run(runs, setup_seconds=1, cu_per_hour=2.73, group_size=8, trial_units=0)
        runs += [trial_run("lora_16bit", {}, attempts=[attempt(8, None, fits=False)]), trial_run("rslora_64", {}, 0.07)]
        for size in (8, 4):  # out of memory at once in groups of 8, and never tried in groups of 4
            with self.assertRaisesRegex(ValueError, f"no step time for lora_16bit in groups of {size}"):
                pb.predict_full_run(runs, setup_seconds=1, cu_per_hour=2.73, group_size=size, trial_units=0)

    def test_seconds_per_row_leave_out_the_first_step_and_count_short_steps_by_their_rows(self):
        calls = [{"phase": "training", "call": step, "batch_size": size}
                 for step, sizes in ((1, (8, 8, 8, 8)), (2, (8, 8, 8, 8)), (3, (8,))) for size in sizes]
        calls.append({"phase": "longest prompts", "call": 4, "batch_size": 8})
        per_row = pb.seconds_per_training_row(calls, {1: 9.0, 2: 3.2, 3: 0.8})
        self.assertAlmostEqual(per_row, (3.2 + 0.8) / 40)
        self.assertIsNone(pb.seconds_per_training_row(calls[:4], {1: 9.0}))


class GroupSizeAdviceTests(unittest.TestCase):
    def attempt(self, size, peak, error=None):
        calls = [{"phase": "training", "call": 1, "batch_size": size, "card_used_bytes, nvml": peak}]
        return pb.attempt_record(size, calls, [{"loss": 1.0}], {1: 1.0}, error)

    def test_fits_needs_no_error_and_a_peak_within_21_gb(self):
        self.assertTrue(self.attempt(8, 21e9)["fits"])
        self.assertFalse(self.attempt(8, 21e9 + 1)["fits"])
        self.assertFalse(self.attempt(8, 10e9, error="OutOfMemoryError")["fits"])
        self.assertEqual(pb.card_peak_bytes([{"card_used_bytes, nvml": 5, "card_peak_reserved_bytes, torch, phase so far": 9}]), 9)

    def test_the_advice_is_8_then_4_then_ask(self):
        def runs(*attempt_lists):
            return [{"run": f"r{i}", "attempts": attempts} for i, attempts in enumerate(attempt_lists)] + [
                {"run": "head_only", "attempts": None}]

        ok8, big8, ok4, big4 = self.attempt(8, 15e9), self.attempt(8, 22e9), self.attempt(4, 18e9), self.attempt(4, 22e9)
        self.assertEqual(pb.group_size_advice(runs([ok8], [ok8], [ok8]))["group size"], 8)
        self.assertEqual(pb.group_size_advice(runs([ok8], [ok8], [big8, ok4]))["group size"], 4)
        advice = pb.group_size_advice(runs([ok8], [big8, ok4], [big8, big4]))
        self.assertIsNone(advice["group size"])
        self.assertIn("ask Joseph", advice["reason"])
        self.assertIsNone(pb.group_size_advice([{"run": "head_only", "attempts": None}])["group size"])


class WordPieceTests(unittest.TestCase):
    def test_the_summary_gives_the_longest_prompt_and_the_widest_group(self):
        found = pb.word_piece_summary({"train": [300, 340, 310], "validation": [357, 290]},
                                      {"train": ["flop", "river", "turn"], "validation": ["river", "preflop"]}, 2048)
        self.assertEqual(found["every row"]["longest"], 357)
        self.assertEqual(found["by street"]["river"]["longest"], 357)
        self.assertEqual(found["the 8 longest training prompts"], [340, 310, 300])
        self.assertEqual(found["MAX_SEQ_LENGTH"], 2048)


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class SaveNumbersTests(unittest.TestCase):
    def test_each_layer_saves_with_its_fingerprint(self):
        import numpy as np
        import torch

        from decision_model import run_metrics as rm

        with tempfile.TemporaryDirectory() as name:
            numbers = {4: torch.ones(3, 5), 8: torch.zeros(3, 5)}
            index = pb.save_numbers(Path(name) / "numbers", ["a", "b", "c"], ["trial", "trial", "validation"],
                                    [10, 11, 12], numbers, rows_sha256="f" * 64)
            self.assertEqual(index["layers"], [4, 8])
            path = Path(name) / "numbers" / "layer04.npy"
            self.assertEqual(np.load(path).shape, (3, 5))
            self.assertEqual(index["files"]["4"]["sha256"], rm.sha256_file(path))
            with self.assertRaises(ValueError):
                pb.save_numbers(Path(name) / "bad", ["a"], ["trial"], [1], numbers, rows_sha256="f" * 64)


class ModuleTests(unittest.TestCase):
    def test_the_module_imports_no_model_library_at_the_top(self):
        text = (ROOT / "decision_model" / "poker_build.py").read_text()
        top = text[: text.index("def ")]
        for library in ("torch", "transformers", "peft", "numpy"):
            self.assertNotRegex(top, rf"(?m)^(import|from) {library}\b")

    def test_the_pins_agree_with_batch_3(self):
        from decision_model import build_notebook as bn

        self.assertEqual((lr.MODELS["4B"]["repo"], lr.MODELS["4B"]["revision"]), (bn.MODEL_REPO, bn.MODEL_REVISION))


if __name__ == "__main__":
    unittest.main()
