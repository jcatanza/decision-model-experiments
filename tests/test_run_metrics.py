"""Tests for the decision-model notebooks' metrics, file checks and finished marker.

They use made-up numbers and files and call no model.

    uvx --offline --with pandas --with numpy --with matplotlib python -I -m unittest discover -s tests
"""

import ast
import contextlib
import csv
import hashlib
import io
import json
import math
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from decision_model import run_metrics as rm  # noqa: E402


def constant(watts, times):
    return [(t, {"card_watts": watts}) for t in times]


class FingerprintTests(unittest.TestCase):
    def test_sha256_and_git_blob_sha1(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "hello.txt"
            path.write_bytes(b"hello\n")
            self.assertEqual(rm.sha256_file(path), hashlib.sha256(b"hello\n").hexdigest())
            # `git hash-object` of "hello\n" is ce0136...: git prefixes "blob 6\0" before hashing.
            self.assertEqual(rm.git_blob_sha1(path), "ce013625030ba8dba906f756967f9e9ca394464a")

    def test_check_listing_refuses_python_files_and_differences(self):
        pinned = {"config.json": {}, "model.safetensors": {}}
        self.assertEqual(rm.check_listing(["config.json", "model.safetensors"], pinned), [])
        problems = rm.check_listing(["config.json", "modeling_x.py"], pinned)
        self.assertIn("refused: modeling_x.py is a Python file", problems)
        self.assertIn("not in the pinned list: modeling_x.py", problems)
        self.assertIn("missing from the repository: model.safetensors", problems)

    def make_folder(self, folder):
        (folder / "weights.bin").write_bytes(b"\x00" * 10)
        (folder / "config.json").write_bytes(b"{}\n")
        (folder / ".cache" / "huggingface").mkdir(parents=True)
        (folder / ".cache" / "huggingface" / "note.py").write_text("ignored: the downloader's own folder")
        return {
            "weights.bin": {"size": 10, "sha256": hashlib.sha256(b"\x00" * 10).hexdigest()},
            "config.json": {"size": 3, "git_sha1": hashlib.sha1(b"blob 3\0{}\n").hexdigest()},
        }

    def test_check_model_files_accepts_matching_files(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            pinned = self.make_folder(folder)
            self.assertEqual(rm.check_model_files(folder, pinned), [])

    def test_check_model_files_finds_each_kind_of_difference(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            pinned = self.make_folder(folder)
            (folder / "modeling_extra.py").write_text("print('no')")
            (folder / "config.json").write_bytes(b"[]\n")  # same size, other content
            pinned["weights.bin"]["size"] = 11
            pinned["tokenizer.json"] = {"size": 1, "git_sha1": "0" * 40}
            problems = rm.check_model_files(folder, pinned)
            self.assertIn("refused: modeling_extra.py is a Python file", problems)
            self.assertIn("weights.bin: 10 bytes, pinned 11", problems)
            self.assertTrue(any(p.startswith("config.json: git blob SHA-1") for p in problems))
            self.assertIn("missing: tokenizer.json", problems)
            self.assertEqual(len(problems), 4)


class VersionTests(unittest.TestCase):
    def test_normalized_names(self):
        self.assertEqual(rm.normalized("unsloth_zoo"), "unsloth-zoo")
        self.assertEqual(rm.normalized("Huggingface_Hub"), "huggingface-hub")

    def test_check_versions_ignores_the_local_tag(self):
        found = {"torch": "2.8.0+cu128", "transformers": "5.2.0", "trl": "0.23.0"}
        wanted = {"torch": "2.8.0", "transformers": "5.2.0", "trl": "0.22.2", "codecarbon": "3.3.3"}
        self.assertEqual(
            rm.check_versions(found, wanted),
            ["codecarbon is not installed; pinned 3.3.3", "trl 0.23.0 is installed; pinned 0.22.2"],
        )

    def test_vcs_commit(self):
        text = json.dumps({"url": "https://github.com/unslothai/unsloth", "vcs_info": {"vcs": "git", "commit_id": "abc123"}})
        self.assertEqual(rm.vcs_commit(text), "abc123")
        self.assertIsNone(rm.vcs_commit(None))
        self.assertIsNone(rm.vcs_commit("{not json"))
        self.assertIsNone(rm.vcs_commit(json.dumps({"url": "file:///x", "dir_info": {}})))


class ReadingTests(unittest.TestCase):
    def test_parse_power_memory(self):
        self.assertEqual(rm.parse_power_memory("72.35, 15000\n"), (72.35, 15000.0))
        self.assertEqual(rm.parse_power_memory("[N/A], 812\n"), (None, 812.0))
        self.assertEqual(rm.parse_power_memory(""), (None, None))

    def test_parse_meminfo(self):
        text = "MemTotal:       1000 kB\nMemFree:         100 kB\nMemAvailable:    400 kB\n"
        self.assertEqual(rm.parse_meminfo(text), 600 * 1024)
        self.assertIsNone(rm.parse_meminfo("MemTotal: 1000 kB\n"))

    def test_parse_cuda_version(self):
        header = "| NVIDIA-SMI 550.54.15    Driver Version: 550.54.15    CUDA Version: 12.4     |"
        self.assertEqual(rm.parse_cuda_version(header), "12.4")
        self.assertIsNone(rm.parse_cuda_version("no header"))

    def test_sampler_keeps_readings_and_errors(self):
        count = {"n": 0}
        enough = threading.Event()

        def read():
            count["n"] += 1
            if count["n"] == 2:
                raise OSError("made-up failed reading")
            if count["n"] >= 5:
                enough.set()
            return {"card_watts": 10.0}

        sampler = rm.Sampler(read=read, interval=0.001)
        sampler.start()
        self.assertTrue(enough.wait(timeout=10))
        sampler.stop()
        self.assertGreaterEqual(len(sampler.samples), 4)
        self.assertEqual(sampler.errors, ["OSError('made-up failed reading')"])
        settled = len(sampler.samples)
        time.sleep(0.02)
        self.assertEqual(len(sampler.samples), settled)  # stopped means stopped


class EnergyTests(unittest.TestCase):
    def test_constant_power_over_ten_seconds(self):
        samples = constant(100.0, range(11))  # 100 W read at 0, 1, ..., 10 s
        self.assertAlmostEqual(rm.integrate_joules(samples), 1000.0)
        self.assertAlmostEqual(rm.watt_hours(rm.integrate_joules(samples)), 1000 / 3600)

    def test_a_ramp_is_integrated_exactly_by_the_trapezoid_rule(self):
        samples = [(t, {"card_watts": float(t)}) for t in range(11)]  # t watts at t seconds
        self.assertAlmostEqual(rm.integrate_joules(samples), 50.0)  # area under t from 0 to 10
        # Window edges between readings are interpolated: the area under t from 2.5 to 4.5 is 7.
        self.assertAlmostEqual(rm.integrate_joules(samples, start=2.5, end=4.5), 7.0)

    def test_a_window_past_the_readings_shrinks_to_what_was_read(self):
        samples = constant(100.0, range(11))
        self.assertAlmostEqual(rm.integrate_joules(samples, start=-5, end=5), 500.0)
        self.assertAlmostEqual(rm.covered_seconds(samples, start=-5, end=5), 5.0)

    def test_missing_readings_are_skipped_and_too_few_give_none(self):
        samples = constant(100.0, [0, 1, 2]) + [(3, {"card_watts": None})] + constant(100.0, [4])
        self.assertAlmostEqual(rm.integrate_joules(samples), 400.0)
        self.assertIsNone(rm.integrate_joules(constant(100.0, [0])))
        self.assertIsNone(rm.integrate_joules([]))

    def test_peak_within_a_window(self):
        samples = [(t, {"card_memory_mib": m}) for t, m in [(0, 100), (1, 900), (2, 300), (3, 500)]]
        self.assertEqual(rm.peak(samples, "card_memory_mib"), 900)
        self.assertEqual(rm.peak(samples, "card_memory_mib", start=2), 500)
        self.assertIsNone(rm.peak(samples, "card_watts"))


class ProbabilityTests(unittest.TestCase):
    def test_softmax_named(self):
        self.assertEqual(rm.softmax_named(["a", "b"], [0.0, 0.0]), {"a": 0.5, "b": 0.5})
        probs = rm.softmax_named(["a", "b"], [0.0, math.log(3)])
        self.assertAlmostEqual(probs["a"], 0.25)
        self.assertAlmostEqual(probs["b"], 0.75)
        # A temperature of 2 halves the scores: log 9 / 2 = log 3, so the same 1 : 3.
        calibrated = rm.softmax_named(["a", "b"], [0.0, math.log(9)], scale=2.0)
        self.assertAlmostEqual(calibrated["b"], 0.75)
        big = rm.softmax_named(["a", "b", "c"], [1000.0, 1000.0, 999.0])
        self.assertAlmostEqual(sum(big.values()), 1.0)

    def test_softmax_refuses_bad_input(self):
        with self.assertRaises(ValueError):
            rm.softmax_named(["a"], [0.0, 1.0])
        with self.assertRaises(ValueError):
            rm.softmax_named(["a", "b"], [0.0, 1.0], scale=0)

    def test_prediction_record(self):
        record = rm.prediction_record(
            "K", ("punt", "field_goal"), ["field_goal", "punt"], {"punt": 0.7, "field_goal": 0.3}, None, 0.25, 412
        )
        self.assertEqual(
            record,
            {
                "play_key": "K",
                "order": ["punt", "field_goal"],
                "order_seen": ["field_goal", "punt"],
                "probs": {"punt": 0.7, "field_goal": 0.3},
                "probs_calibrated": None,
                "seconds": 0.25,
                "prompt_tokens": 412,
            },
        )

    def test_prompt_variety(self):
        pairs = [("A", [1, 2, 3])] * 6 + [("B", [1, 2]), ("B", [2, 1])]
        self.assertEqual(
            rm.prompt_variety(pairs),
            {"plays": 2, "plays_with_one_prompt": 1, "plays_with_several_prompts": 1, "most_prompts_for_one_play": 2},
        )

    def test_decision_summary(self):
        predictions = [
            {"play_key": "A", "seconds": 0.2, "prompt_tokens": 400},
            {"play_key": "A", "seconds": 0.4, "prompt_tokens": 400},
            {"play_key": "B", "seconds": 0.3, "prompt_tokens": 430},
        ]
        summary = rm.decision_summary(predictions)
        self.assertEqual(summary["decisions"], 3)
        self.assertEqual(summary["plays"], 2)
        self.assertAlmostEqual(summary["seconds_mean"], 0.3)
        self.assertAlmostEqual(summary["seconds_median"], 0.3)
        self.assertEqual(summary["prompt_tokens_total"], 1230)
        self.assertEqual(rm.decision_summary([]), {"decisions": 0, "plays": 0})


class TrainingLogTests(unittest.TestCase):
    HISTORY = [
        {"loss": 1.10, "grad_norm": 3.0, "learning_rate": 2e-5, "epoch": 0.1, "step": 1},
        {"loss": 0.90, "grad_norm": 2.0, "learning_rate": 4e-5, "epoch": 0.2, "step": 2},
        {"eval_loss": 0.85, "eval_runtime": 4.0, "epoch": 1.0, "step": 10},
        {"train_runtime": 60.0, "train_loss": 0.95, "epoch": 2.0, "step": 20},
    ]

    def test_one_row_per_logged_step_with_its_seconds(self):
        rows = rm.train_log_rows(self.HISTORY, {1: 4.5, 2: 3.0})
        self.assertEqual([r["step"] for r in rows], [1, 2])
        self.assertEqual(rows[1], {"step": 2, "epoch": 0.2, "loss": 0.90, "learning_rate": 4e-5, "grad_norm": 2.0, "seconds": 3.0})
        self.assertIsNone(rm.train_log_rows(self.HISTORY)[0]["seconds"])

    def test_eval_rows(self):
        self.assertEqual(rm.eval_log_rows(self.HISTORY), [{"eval_loss": 0.85, "eval_runtime": 4.0, "epoch": 1.0, "step": 10}])

    def test_step_seconds_summary(self):
        summary = rm.step_seconds_summary({1: 5.0, 2: 1.0, 3: 2.0})
        self.assertEqual(summary["steps_timed"], 3)
        self.assertAlmostEqual(summary["mean"], 8 / 3)
        self.assertEqual(summary["median"], 2.0)
        self.assertEqual(summary["first"], 5.0)
        self.assertAlmostEqual(summary["mean_after_first"], 1.5)
        self.assertEqual(rm.step_seconds_summary({}), {"steps_timed": 0})


class CostTests(unittest.TestCase):
    def test_cost_is_hours_times_rate_times_price(self):
        # Half an hour at 1.71 compute units per hour and 0.10 USD per unit.
        self.assertAlmostEqual(rm.compute_units(1800, 1.71), 0.855)
        self.assertAlmostEqual(rm.cost_usd(1800, 1.71, 0.10), 0.0855)

    def test_per_decision(self):
        self.assertAlmostEqual(rm.per_decision(0.0855, 300), 0.000285)
        self.assertIsNone(rm.per_decision(None, 3))
        self.assertIsNone(rm.per_decision(1.0, 0))


class CodeCarbonTests(unittest.TestCase):
    def test_summary_marks_processor_and_memory_as_estimates(self):
        data = {"energy_consumed": 0.05, "gpu_energy": 0.03, "cpu_energy": 0.01, "ram_energy": 0.01, "run_id": "x"}
        summary = rm.codecarbon_summary(data)
        self.assertEqual(summary["gpu_energy"], 0.03)
        self.assertNotIn("run_id", summary)
        self.assertIn("cpu_energy", summary["estimates"])
        self.assertIn("ram_energy", summary["estimates"])
        self.assertIn("kWh", summary["units"])
        self.assertIsNone(rm.codecarbon_summary(None))


class CarbonTests(unittest.TestCase):
    def test_the_papers_factor(self):
        self.assertEqual(rm.CO2_G_PER_KWH, 384.0)
        self.assertAlmostEqual(rm.co2_grams(1000.0), 384.0)  # 1 kWh
        self.assertAlmostEqual(rm.co2_grams(2.5), 0.96)
        self.assertIsNone(rm.co2_grams(None))


class BuildMetricsTests(unittest.TestCase):
    def metrics(self, **change):
        # A made-up run of 100 s at a steady 50 W: training 10 to 60 s, scoring 70 to 90 s.
        arguments = dict(
            mode="trial",
            times={
                "run_start": 0.0, "run_end": 100.0,
                "train_start": 10.0, "train_end": 60.0,
                "calibrate_start": None, "calibrate_end": None,
                "predict_start": 70.0, "predict_end": 90.0,
            },
            samples=[(float(t), {"card_watts": 50.0, "card_memory_mib": 9000.0 + t, "system_memory_bytes": 2e9}) for t in range(101)],
            train_steps=10,
            step_seconds={step: 5.0 for step in range(1, 11)},
            predictions=[{"play_key": k, "seconds": 0.5, "prompt_tokens": 400} for k in "AABB"],
            cu_per_hour=1.71,
            usd_per_cu=0.10,
            compute_units_at_start=None,
            setup={"card": "NVIDIA L4"},
            data={"counts": {"plays": 4}},
            torch_peaks={"allocated": 7e9, "reserved": 8e9},
            process_peak_rss_bytes=3e9,
            codecarbon=None,
            not_recorded={},
        )
        arguments.update(change)
        return rm.build_metrics(**arguments)

    def test_times_energy_and_cost(self):
        m = self.metrics()
        self.assertEqual(m["seconds"]["wall, settings cell to metrics cell"], 100.0)
        self.assertEqual(m["seconds"]["training"], 50.0)
        self.assertIsNone(m["seconds"]["calibration"])
        self.assertEqual(m["training"]["seconds_per_step, training time / steps"], 5.0)
        energy = m["card_energy"]
        self.assertAlmostEqual(energy["wh_run"], 50 * 100 / 3600)  # 5,000 J
        self.assertAlmostEqual(energy["wh_training"], 50 * 50 / 3600)  # 2,500 J
        self.assertAlmostEqual(energy["wh_prediction"], 50 * 20 / 3600)  # 1,000 J
        self.assertAlmostEqual(energy["wh_per_decision, prediction"], 250 / 3600)  # 4 decisions
        cost = m["cost"]
        self.assertAlmostEqual(cost["compute_units_run"], 100 / 3600 * 1.71)
        self.assertAlmostEqual(cost["usd_run"], 100 / 3600 * 1.71 * 0.10)
        self.assertAlmostEqual(cost["usd_prediction"], 20 / 3600 * 1.71 * 0.10)
        self.assertAlmostEqual(cost["usd_per_decision, prediction"], 20 / 3600 * 1.71 * 0.10 / 4)
        self.assertEqual(m["memory"]["card_peak_used_mib, nvidia-smi"], 9100.0)
        self.assertEqual(m["decisions"]["decisions"], 4)

    def test_what_could_not_be_recorded_is_listed(self):
        missing = self.metrics()["not_recorded"]
        for key in (
            "time_to_first_token", "reasoning_tokens", "codecarbon, training", "codecarbon, scoring",
            "compute_units_at_start",
        ):
            self.assertIn(key, missing)
        missing = self.metrics(samples=[], not_recorded={"codecarbon, training": "did not start"})["not_recorded"]
        self.assertEqual(missing["codecarbon, training"], "did not start")
        self.assertEqual(missing["codecarbon, scoring"], "CodeCarbon gave no figures")
        self.assertIn("card_energy", missing)

    def test_codecarbon_training_and_scoring_sit_beside_the_card_readings(self):
        # The made-up run draws 50 W: 2,500 J (0.694 Wh) in training and 1,000 J (0.278 Wh) in scoring.
        # CodeCarbon reports the card at 0.0007 kWh (0.7 Wh) in training and 0.0003 kWh in scoring.
        codecarbon = {
            "training": {"gpu_energy": 0.0007, "energy_consumed": 0.0010, "duration": 50.2},
            "scoring": {"gpu_energy": 0.0003, "energy_consumed": 0.0004, "duration": 20.1},
        }
        m = self.metrics(codecarbon=codecarbon)
        self.assertNotIn("codecarbon, training", m["not_recorded"])
        self.assertEqual(m["codecarbon"]["scoring"]["gpu_energy"], 0.0003)
        training = m["energy_comparison"]["training"]
        self.assertAlmostEqual(training["card_wh, nvidia-smi readings"], 2500 / 3600)
        self.assertAlmostEqual(training["card_wh, codecarbon"], 0.7)
        self.assertAlmostEqual(training["card, codecarbon / readings"], 0.7 / (2500 / 3600))
        self.assertAlmostEqual(training["machine_wh, codecarbon"], 1.0)
        self.assertAlmostEqual(training["co2_g, codecarbon machine"], 0.384)  # 1 Wh at 384 g per kWh
        self.assertNotIn("card_wh, codecarbon, per decision", training)
        scoring = m["energy_comparison"]["scoring"]
        self.assertAlmostEqual(scoring["card_wh, nvidia-smi readings, per decision"], 1000 / 3600 / 4)
        self.assertAlmostEqual(scoring["card_wh, codecarbon, per decision"], 0.3 / 4)
        self.assertAlmostEqual(scoring["co2_g, codecarbon machine, per decision"], 0.4 * 0.384 / 4)
        self.assertEqual(scoring["seconds, codecarbon"], 20.1)

    def test_a_missing_tracker_leaves_its_figures_empty(self):
        m = self.metrics(codecarbon={"training": {"gpu_energy": 0.0007}})
        self.assertIsNone(m["codecarbon"]["scoring"])
        self.assertIsNone(m["energy_comparison"]["scoring"]["card_wh, codecarbon"])
        self.assertIsNotNone(m["energy_comparison"]["scoring"]["card_wh, nvidia-smi readings"])
        self.assertIn("codecarbon, scoring", m["not_recorded"])

    def test_metrics_are_plain_json(self):
        m = self.metrics(setup={"odd value": float("nan"), "path": Path("x")})
        text = json.dumps(m, allow_nan=False)
        self.assertIn('"path": "x"', text)


class WritingTests(unittest.TestCase):
    def test_json_jsonl_and_csv(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            rm.write_json(folder / "m.json", {"a": 1.5, "b": None})
            self.assertEqual(json.loads((folder / "m.json").read_text()), {"a": 1.5, "b": None})
            rm.write_jsonl(folder / "p.jsonl", [{"k": 1}, {"k": 2}])
            self.assertEqual([json.loads(line) for line in (folder / "p.jsonl").read_text().splitlines()], [{"k": 1}, {"k": 2}])
            rm.write_csv(folder / "t.csv", [{"step": 1, "loss": 0.5}], rm.TRAIN_LOG_FIELDS)
            with open(folder / "t.csv", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[0]["step"], "1")
            self.assertEqual(rows[0]["seconds"], "")


class RunGuardTests(unittest.TestCase):
    def setUp(self):
        quiet = contextlib.redirect_stdout(io.StringIO())  # the guard prints the traceback
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

    def guard(self, folder, mounted=True, release=True):
        calls = []
        guard = rm.RunGuard(
            folder / "drive" / "run",
            is_mounted=lambda: mounted,
            fallback_dir=folder / "local",
            flush=lambda: calls.append("flush"),
            release=(lambda: calls.append("release")) if release else None,
        )
        return guard, calls

    def test_a_failed_step_writes_finished_json_and_still_raises(self):
        with tempfile.TemporaryDirectory() as name:
            guard, calls = self.guard(Path(name))
            with self.assertRaisesRegex(ValueError, "made-up failure"):
                with guard.step("6 train"):
                    raise ValueError("made-up failure")
            record = json.loads((Path(name) / "drive" / "run" / "finished.json").read_text())
            self.assertEqual(record["status"], "failed")
            self.assertEqual(record["step"], "6 train")
            self.assertIn("ValueError: made-up failure", record["error"])
            self.assertEqual(calls, ["flush", "release"])

    def test_without_drive_it_writes_locally_and_keeps_the_runtime(self):
        with tempfile.TemporaryDirectory() as name:
            guard, calls = self.guard(Path(name), mounted=False)
            with self.assertRaises(OSError):
                with guard.step("2 mount Drive and check the rows file"):
                    raise OSError("no Drive")
            self.assertTrue((Path(name) / "local" / "finished.json").is_file())
            self.assertFalse((Path(name) / "drive").exists())
            self.assertEqual(calls, ["flush"])

    def test_a_stop_typed_by_the_user_keeps_the_runtime(self):
        with tempfile.TemporaryDirectory() as name:
            guard, calls = self.guard(Path(name))
            with self.assertRaises(KeyboardInterrupt):
                with guard.step("6 train"):
                    raise KeyboardInterrupt
            record = json.loads((Path(name) / "drive" / "run" / "finished.json").read_text())
            self.assertEqual(record["status"], "failed")
            self.assertEqual(calls, ["flush"])

    def test_the_first_failure_is_the_one_recorded(self):
        with tempfile.TemporaryDirectory() as name:
            guard, _ = self.guard(Path(name), release=False)
            for message in ("first", "second"):
                with self.assertRaises(RuntimeError):
                    with guard.step(message):
                        raise RuntimeError(message)
            record = json.loads((Path(name) / "drive" / "run" / "finished.json").read_text())
            self.assertEqual(record["step"], "first")

    def test_a_failing_flush_does_not_hide_the_error(self):
        with tempfile.TemporaryDirectory() as name:
            def broken_flush():
                raise OSError("flush failed")

            guard = rm.RunGuard(Path(name) / "run", flush=broken_flush)
            with self.assertRaisesRegex(ValueError, "the real error"):
                with guard.step("9 gather the metrics"):
                    raise ValueError("the real error")
            self.assertTrue((Path(name) / "run" / "finished.json").is_file())

    def test_finish_ok(self):
        with tempfile.TemporaryDirectory() as name:
            guard, calls = self.guard(Path(name))
            with guard.step("10 write the results"):
                guard.finish_ok()
            record = json.loads((Path(name) / "drive" / "run" / "finished.json").read_text())
            self.assertEqual(record["status"], "ok")
            self.assertIsNone(record["error"])
            self.assertEqual(calls, [])


class StandardLibraryOnlyTests(unittest.TestCase):
    def test_the_module_imports_only_the_standard_library(self):
        tree = ast.parse((ROOT / "decision_model" / "run_metrics.py").read_text())
        names = {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
        names |= {node.module.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module}
        self.assertTrue(names <= set(sys.stdlib_module_names), names - set(sys.stdlib_module_names))


if __name__ == "__main__":
    unittest.main()
