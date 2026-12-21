"""Tests of batch 5's report script, batch5_report.py, on made-up runs. They run no model.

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

from decision_model import batch5_report as br  # noqa: E402
from decision_model import hosted_poker_scoring as hs  # noqa: E402
from decision_model import poker_build as pb  # noqa: E402
from decision_model import poker_rows as pr  # noqa: E402
from decision_model import run_metrics as rm  # noqa: E402
from test_poker_rows import SMALL_SIZES, made_up_rows  # noqa: E402

def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    rm.write_json(path, data)


HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None


def entry(key, moves, probs, gold, phase="postflop"):
    return {"key": key, "phase": phase, "moves": moves, "probs": probs, "gold_index": gold,
            "chosen_index": max(range(len(probs)), key=probs.__getitem__)}


class RangeTests(unittest.TestCase):
    def test_the_t_values_are_the_published_ones(self):
        for df, t in ((2, 4.3027), (4, 2.7764), (10, 2.2281), (1000, 1.9623)):
            self.assertAlmostEqual(br.t_quantile(0.975, df), t, places=3)

    def test_the_training_luck_range_repeats_batch_2s(self):
        # Batch 2's report: Condition A's and B's seeds, in points per play, and a range of -0.08 to +0.19.
        low, high = br.training_luck_range([0.182, 0.280, 0.284], [0.177, 0.200, 0.203])
        self.assertEqual((round(low, 2), round(high, 2)), (-0.08, 0.19))

    def test_a_single_score_adds_no_spread(self):
        low, high = br.training_luck_range([0.70, 0.69, 0.68], [0.60])
        self.assertAlmostEqual((low + high) / 2, 0.09)
        self.assertAlmostEqual((high - low) / 2, 4.3027 * 0.01 / 3 ** 0.5, places=5)
        self.assertIsNone(br.training_luck_range([0.7], [0.6]))

    def test_paired_differences_use_only_the_shared_decisions(self):
        first = [{"key": k, "phase": "postflop", "exact": e, "action": 1} for k, e in (("a", 1), ("b", 1), ("c", 0))]
        second = [{"key": k, "phase": "postflop", "exact": e, "action": 1} for k, e in (("b", 0), ("c", 0), ("d", 1))]
        block = br.paired(first, second)
        self.assertEqual((block["all"]["decisions"], block["all"]["exact match"]), (2, 0.5))
        self.assertEqual(block["all"]["exact match of each"], [0.5, 0])
        self.assertEqual(block["preflop"], {"decisions": 0, "exact match": None, "exact match range": None,
                                            "action accuracy": None, "action accuracy range": None})


class BettingTests(unittest.TestCase):
    MOVES = ["Check", "Bet 5", "Bet 8"]
    ENTRIES = [
        entry("a", MOVES, [0.2, 0.7, 0.1], 1),  # bets, and the solver makes the same bet
        entry("b", MOVES, [0.4, 0.3, 0.3], 2),  # betting is above one half, yet Check is the likeliest move
        entry("c", MOVES, [0.4, 0.5, 0.1], 0),  # bets where the solver checks
        entry("d", MOVES, [0.9, 0.05, 0.05], 0),
        entry("e", ["Call", "Fold"], [0.5, 0.5], 0),  # Check is not listed
    ]

    def test_betting_counts(self):
        block = br.betting(self.ENTRIES, {"a", "b", "c", "d"}, {"a", "b"})
        self.assertEqual(block["decisions"], 4)
        self.assertAlmostEqual(block["mean probability of betting"], 0.525)
        self.assertAlmostEqual(block["mean probability of betting, where the solver bets"], 0.7)
        self.assertAlmostEqual(block["mean probability of betting, where the solver checks"], 0.35)
        self.assertEqual(block["decisions with betting above one half"], 3)
        self.assertEqual((block["picks a bet"], block["picks a bet where the solver bets"], block["picks the solver's exact bet"]),
                         (2, 1, 1))
        self.assertAlmostEqual(block["pairs ordered rightly"], (2 + 1.5) / 4)  # a beats both; b ties c and beats d
        self.assertEqual(block["exact matches"], 2)  # a and d

    def test_forced_bets_share_a_tie_at_the_cut(self):
        # Two bets: a bets first, then b (solver bets 8, likeliest bet 5) and c (solver checks) tie at 0.6.
        block = br.betting(self.ENTRIES, {"a", "b", "c", "d"}, {"a", "b"})["forced to bet as often as the solver"]
        self.assertEqual((block["bets"], block["solver also bets"]), (2, 1.5))
        self.assertEqual(block["exact matches"], 1 + 0 + 0.5 + 1)  # a's bet, b never, c's check half the time, d's check

    def test_choices_alone(self):
        unread = dict(self.ENTRIES[0], chosen_index=None)
        block = br.betting_choices([unread, *self.ENTRIES[1:]], {"a", "b", "c", "d"}, {"a", "b"})
        self.assertEqual(block, {"decisions": 4, "picks a bet": 1, "picks a bet where the solver bets": 0, "exact matches": 1})

    def test_a_fold_beside_check_is_no_bet(self):
        self.assertAlmostEqual(br.bet_probability(entry("f", ["Raise 3.0", "Check", "Fold"], [0.3, 0.5, 0.2], 0)), 0.3)
        rows = [{"moves": ["3.0bb", "check", "fold"], "gold_index": i} for i in range(3)] + [{"moves": ["call", "fold"], "gold_index": 0}]
        self.assertEqual(br.solver_betting(rows), {"decisions with Check listed": 3, "solver bets or raises": 1, "share": 1 / 3})


class UnitsTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        for part, before, run in ((2, 1.0, 9.0), (3, 10.0, 5.0)):
            write_json(self.folder / f"part{part}" / "batch_metrics.json", {"part": part, "cost": {
                "compute units spent before this run": before, "compute_units_run": run, "cap": 48.0, "usd_per_cu": 0.1,
                "cu_per_hour": 2.73}})
        self.folders = [self.folder / "part2", self.folder / "part3"]

    def test_part_3_counts_by_its_clock_until_it_is_billed(self):
        clock = br.units_summary(self.folders, {"trial": 1.0, "part 1 and 2": 9.0})
        self.assertEqual((clock["batch 5 in all"], clock["part 3's rerun counted from"]), (15.0, "the clock"))
        billed = br.units_summary(self.folders, {"trial": 1.0, "part 1 and 2": 9.0, br.PART_3: 4.5})
        self.assertEqual((billed["batch 5 in all"], billed["part 3's rerun counted from"]), (14.5, "the balance"))

    def test_billed_units_that_miss_the_notebooks_count_stop(self):
        with self.assertRaisesRegex(ValueError, "add up to 9.00"):
            br.units_summary(self.folders, {"trial": 9.0})

    def test_billed_arguments(self):
        self.assertEqual(br.billed_units(["part 1=17.12", "trial=0.74"]), {"part 1": 17.12, "trial": 0.74})
        for bad in (["17.12"], ["a=1", "a=2"], ["a=b"]):
            with self.assertRaises(ValueError):
                br.billed_units(bad)


class WholeReportTests(unittest.TestCase):
    """The command on nine made-up LoRA runs, a made-up head-only run and made-up hosted replies."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        for patch in (mock.patch.object(pb, "PART_SIZES", SMALL_SIZES), mock.patch.object(hs, "BOOTSTRAP_SAMPLES", 200)):
            patch.start()
            self.addCleanup(patch.stop)
        (self.folder / "pokerbench").mkdir()
        self.rows, _ = made_up_rows(self.folder / "pokerbench")
        self.rows_path = self.folder / "rows.jsonl"
        self.sha = pr.write_rows(self.rows, self.rows_path)
        self.examples = pb.examples(pb.chosen_rows(self.rows, "validation"))
        self.runs = [self.folder / "first", self.folder / "second"]
        for name in [br.HEAD_ONLY] + [pb.run_name(m, s) for m in br.LORA_METHODS for s in pb.SEEDS]:
            self.make_run(self.runs[name.startswith("rslora")] / name, right=0 if name.startswith("rslora") else 15)
        write_json(self.runs[1] / "batch_metrics.json", {"part": 3, "cost": {
            "compute units spent before this run": 2.0, "compute_units_run": 1.0, "cap": 48.0, "usd_per_cu": 0.1, "cu_per_hour": 2.73}})
        self.make_fit()

    def predictions(self, right):
        """The solver's move on the first `right` decisions, and another listed move on the rest."""
        out = []
        for i, e in enumerate(self.examples):
            pick = e["gold_index"] if i < right else (e["gold_index"] + 1) % len(e["moves"])
            out.append(pb.prediction(e, [2.0 if j == pick else 0.0 for j in range(len(e["moves"]))], 0.4, 300))
        return out

    def make_run(self, folder, right):
        head_only = folder.name == br.HEAD_ONLY
        checks = {"in a batch against alone": 0.2, "kept positions against every position": 0.0,
                  "largest letter score, in the batch": 20.0,
                  "limits, logits": {"in a batch against alone": 1.0, "kept positions against every position": 0.5}}
        phase = {"seconds": 60.0, "card_wh, counter": 1.0, "compute_units": 0.05}
        write_json(folder / "finished.json", {"status": "ok"})
        write_json(folder / "metrics.json", {
            "phases": {"scoring": phase, "recording" if head_only else "training, groups of 8": phase},
            "calls by phase": {"scoring": {"calls": {"seconds per play": 0.4, "card_j per play, counter": 22.0},
                                           "cost and co2": {"usd per 1,000 decisions": 0.03}}},
            "card peak bytes, every call": 10**10,
            "data": {"reading check": {"letter scores": checks}} if head_only else {"reading check, after training": checks}})
        rm.write_jsonl(folder / ("predictions_untrained.jsonl" if head_only else "predictions.jsonl"), self.predictions(right))
        if not head_only:
            rm.write_csv(folder / "train_log.csv", [{"loss": 1 - i / 100} for i in range(20)], ["loss"])

    def make_fit(self):
        scores = {"layer": 8, "strength": 0.01, "cross-check loss": 0.9, "exact match": 0.5, "action accuracy": 0.5, "weights": 49}
        (self.folder / "fit" / "heads").mkdir(parents=True)
        rm.write_jsonl(self.folder / "fit" / "heads" / "layer08_predictions.jsonl", self.predictions(10))
        write_json(self.folder / "fit" / "comparison.json", {
            "rows file SHA-256": self.sha, "heads": [scores], "warnings": [], "fitting": {},
            "head only, the layer the cross-check chose": scores})

    def write_calls(self, name, models, decisions):
        records = []
        for model in models:
            for e in decisions:
                records.append({"model": model, "key": e["key"], "phase": e["phase"], "moves": e["moves"], "status": 200, "error": None,
                                "gold_index": e["gold_index"], "reply": pb.LETTERS[e["gold_index"]], "finish_reason": "stop"})
        rm.write_jsonl(self.folder / name, records)
        return str(self.folder / name)

    def command(self, *extra):
        argv = ["--runs", *map(str, self.runs), "--fit", str(self.folder / "fit"), "--rows", str(self.rows_path),
                "--hosted-calls", self.write_calls("hosted.jsonl", [br.GEMMA, br.QWEN], self.examples),
                "--opus-calls", self.write_calls("opus.jsonl", [br.OPUS], self.examples[:7]), "--billed", "all before=2.0",
                "--results", str(self.folder / "results.json"), "--scores-chart", str(self.folder / "scores.png"),
                "--betting-chart", str(self.folder / "betting.png"), *extra]
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                status = br.main(argv)
            except SystemExit as stop:
                status = stop.code
        return status, out.getvalue(), err.getvalue()

    @unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib is not installed")
    def test_it_writes_every_score_the_differences_and_the_charts(self):
        status, out, err = self.command("--example", self.examples[2]["key"])
        self.assertEqual(status, 0, err)
        results = json.loads((self.folder / "results.json").read_text())
        exact = {name: round(20 * block["all"]["exact match"], 6) for name, block in results["scores"].items()}
        alone = sum(len(e["moves"]) == 1 for e in self.examples[15:])  # a lone move is right whatever the pick
        self.assertEqual((exact["lora_4bit"], exact[br.GEMMA]), (15 + alone, 20))
        self.assertEqual(results["scores"][br.OPUS]["all"]["decisions"], 7)
        by_pair = {(d["first"], d["second"]): d for d in results["differences"]}
        self.assertEqual(by_pair["rslora_64", "lora_16bit"]["fixed in the plan"], True)
        self.assertAlmostEqual(by_pair["rslora_64", "lora_16bit"]["all"]["exact match"],
                               results["scores"]["rslora_64"]["all"]["exact match"] - results["scores"]["lora_16bit"]["all"]["exact match"])
        self.assertEqual(results["compute units"]["batch 5 in all"], 3.0)
        first_listed = results["decisions with the same pick as each heuristic rule"][br.FIRST_LISTED]
        self.assertEqual(first_listed["rslora_64_seed3407"], sum(p["chosen_index"] == 0 for p in self.predictions(0)))
        self.assertAlmostEqual(results["training loss"]["lora_4bit_seed3407"]["mean over the last 17 steps"], 0.89)
        self.assertIn("lora_4bit: exact match", out)
        head, lora = (results["cost per method"][m] for m in (br.HEAD_ONLY, "lora_4bit"))
        self.assertAlmostEqual(head["training one version, minutes on the card"], 40 / 60)  # 40 of the 60 rows recorded
        self.assertEqual(lora["training one version, minutes on the card"], 1.0)
        self.assertAlmostEqual(head["training one version, card Wh, share of lora_4bit"], 40 / 60)
        example = results["worked example"]
        self.assertEqual((example["key"], example["moves"]), (self.examples[2]["key"], self.examples[2]["moves"]))
        for chart in ("scores.png", "betting.png"):
            self.assertGreater((self.folder / chart).stat().st_size, 1000)

    def test_a_version_that_misses_a_decision_stops(self):
        path = self.runs[0] / "lora_4bit_seed3408" / "predictions.jsonl"
        rm.write_jsonl(path, self.predictions(5)[1:])
        status, _, err = self.command()
        self.assertEqual(status, 2)
        self.assertIn("19 decisions are not the 20 validation rows", err)

    def test_an_example_that_is_no_validation_decision_stops(self):
        status, _, err = self.command("--example", "preflop-none")
        self.assertEqual(status, 2)
        self.assertIn("no validation decision has this key", err)

    def test_a_run_that_did_not_finish_stops(self):
        (self.runs[0] / "lora_16bit_seed3409" / "finished.json").unlink()
        status, _, err = self.command()
        self.assertEqual(status, 2)
        self.assertIn("lora_16bit_seed3409: finished in 0 of the folders", err)


if __name__ == "__main__":
    unittest.main()
