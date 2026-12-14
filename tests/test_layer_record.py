"""Tests of batch 4's recording module, layer_record.py, with made-up readings. They run no model.

    uvx --offline --with pandas --with numpy --with matplotlib --with torch python -I -m unittest discover -s tests
"""

import hashlib
import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from decision_model import layer_record as lr  # noqa: E402
from decision_model import run_metrics as rm  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None


class FakeNvml:
    """NVML's calls the energy counter makes, with a card drawing 70 W from a made-up clock."""

    def __init__(self, fail_init=False, fail_reads=False, clock=None):
        self.fail_init, self.fail_reads = fail_init, fail_reads
        self.clock = clock or (lambda: 100.0)

    def nvmlInit(self):
        if self.fail_init:
            raise RuntimeError("NVML Shared Library Not Found")

    def nvmlDeviceGetHandleByIndex(self, index):
        return f"card{index}"

    def nvmlDeviceGetTotalEnergyConsumption(self, handle):
        if self.fail_reads:
            raise RuntimeError("Not Supported")
        return int(self.clock() * 70_000)  # 70 W is 70,000 mJ a second

    def nvmlDeviceGetMemoryInfo(self, handle):
        return SimpleNamespace(used=6 * 2**30)


class LayersAndModelsTests(unittest.TestCase):
    def test_eight_layers_ending_with_the_last(self):
        self.assertEqual(lr.layers_to_record(24), (3, 6, 9, 12, 15, 18, 21, 24))
        self.assertEqual(lr.layers_to_record(32), (4, 8, 12, 16, 20, 24, 28, 32))
        with self.assertRaises(ValueError):
            lr.layers_to_record(30)

    def test_the_plans_three_models(self):
        layers = lr.check_models()
        self.assertEqual(list(layers), ["0.8B", "4B", "9B"])
        self.assertEqual(layers["0.8B"], tuple(range(3, 25, 3)))
        self.assertEqual(layers["4B"], layers["9B"])
        self.assertEqual({k: (m["layers"], m["hidden"]) for k, m in lr.MODELS.items()},
                         {"0.8B": (24, 1024), "4B": (32, 2560), "9B": (32, 4096)})
        self.assertEqual(lr.MODELS["0.8B"]["revision"][:7], "23c69c5")
        self.assertEqual(lr.MODELS["4B"]["revision"][:7], "3764fa3")
        self.assertEqual(lr.MODELS["9B"]["revision"][:7], "005429c")
        self.assertIs(lr.MODELS["9B"]["ties_embeddings"], False)
        self.assertEqual(lr.model_folder("0.8B"), "qwen3.5-0.8b")
        with self.assertRaises(ValueError):
            lr.check_models(order=("0.8B", "4B"))


class PlaysTests(unittest.TestCase):
    def rows(self):
        out = []
        for i in range(80):
            split = "heldout" if i % 4 == 0 else "train"
            out.append({"play_key": f"2025_01_X_Y:{i}", "game_id": f"2025_01_G{i // 6}_H", "split": split,
                        "trial": split == "heldout" and i % 8 == 0})
        return out

    def test_trial_reads_the_first_training_plays_and_the_trial_plays_in_file_order(self):
        rows = self.rows()
        chosen = lr.chosen_rows(rows, "trial", train_plays=10)
        train = [r for r in rows if r["split"] == "train"][:10]
        trial = [r for r in rows if r["trial"]]
        self.assertEqual(len(chosen), 10 + len(trial))
        self.assertEqual({r["play_key"] for r in chosen}, {r["play_key"] for r in train + trial})
        order = [rows.index(r) for r in chosen]
        self.assertEqual(order, sorted(order))
        self.assertEqual(lr.chosen_rows(rows, "full"), rows)

    def test_a_2026_play_stops_the_run(self):
        rows = self.rows() + [{"play_key": "2026_01_A_B:1", "game_id": "2026_01_A_B", "split": "train", "trial": False}]
        for mode in ("trial", "full"):
            with self.assertRaisesRegex(ValueError, "2026"):
                lr.chosen_rows(rows, mode)
        with self.assertRaises(ValueError):
            lr.chosen_rows(self.rows(), "test")

    def test_latency_plays_are_the_first_held_out_plays(self):
        examples = [{"split": "train"}, {"split": "heldout"}, {"split": "heldout"}, {"split": "train"}, {"split": "heldout"}]
        self.assertEqual(lr.latency_indices(examples, 2), [1, 2])
        self.assertEqual(lr.latency_indices(examples, 100), [1, 2, 4])


class DownloadTests(unittest.TestCase):
    def test_a_files_pin_from_the_listing(self):
        lfs_object = SimpleNamespace(rfilename="model.safetensors", size=9, blob_id="x", lfs=SimpleNamespace(size=9, sha256="ab"))
        lfs_dict = SimpleNamespace(rfilename="model.safetensors", size=9, blob_id="x", lfs={"size": 9, "sha256": "ab"})
        plain = SimpleNamespace(rfilename="config.json", size=4, blob_id="c0ffee", lfs=None)
        self.assertEqual(lr.sibling_pin(lfs_object), {"size": 9, "sha256": "ab"})
        self.assertEqual(lr.sibling_pin(lfs_dict), {"size": 9, "sha256": "ab"})
        self.assertEqual(lr.sibling_pin(plain), {"size": 4, "git_sha1": "c0ffee"})

    def test_the_license(self):
        self.assertEqual(lr.license_of(SimpleNamespace(card_data=SimpleNamespace(license="apache-2.0"))), "apache-2.0")
        self.assertEqual(lr.license_of(SimpleNamespace(card_data={"license": "mit"})), "mit")
        self.assertIsNone(lr.license_of(SimpleNamespace(card_data=None)))

    def folder(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        (folder / "model.safetensors").write_bytes(b"weights")
        (folder / "config.json").write_bytes(b"{}")
        (folder / ".cache" / "huggingface").mkdir(parents=True)
        (folder / ".cache" / "huggingface" / "x.lock").write_bytes(b"")
        pins = {
            "model.safetensors": {"size": 7, "sha256": hashlib.sha256(b"weights").hexdigest()},
            "config.json": {"size": 2, "git_sha1": rm.git_blob_sha1(folder / "config.json")},
        }
        return folder, pins

    def test_every_file_is_described_and_checked(self):
        folder, pins = self.folder()
        facts, problems = lr.describe_files(folder, pins)
        self.assertEqual(problems, [])
        self.assertEqual(facts["file count"], 2)
        self.assertEqual(facts["bytes"], 9)
        self.assertEqual(facts["files"]["model.safetensors"]["sha256"], pins["model.safetensors"]["sha256"])
        self.assertEqual(facts["files"]["config.json"]["sha256"], hashlib.sha256(b"{}").hexdigest())
        self.assertIn("git_sha1", facts["files"]["config.json"])

    def test_a_python_file_a_stray_file_and_a_wrong_fingerprint_are_refused(self):
        folder, pins = self.folder()
        (folder / "modeling.py").write_text("print('hi')")
        (folder / "extra.bin").write_bytes(b"1")
        (folder / "model.safetensors").write_bytes(b"weightz")
        _, problems = lr.describe_files(folder, pins)
        self.assertIn("refused: modeling.py is a Python file", problems)
        self.assertIn("not in the pinned list: extra.bin", problems)
        self.assertTrue(any(p.startswith("model.safetensors: SHA-256") for p in problems))
        (folder / "config.json").unlink()
        _, problems = lr.describe_files(folder, pins)
        self.assertIn("missing: config.json", problems)


class ReadingsTests(unittest.TestCase):
    def test_the_counter_reads_millijoules_and_never_stops_the_run(self):
        now = [100.0]
        counter = lr.EnergyCounter(nvml=FakeNvml(clock=lambda: now[0]))
        self.assertTrue(counter.available)
        start = counter.read()
        now[0] += 2.0
        self.assertEqual(lr.energy_mj(start, counter.read()), 140_000)  # 70 W for 2 s is 140 J
        self.assertEqual(counter.memory_used(), 6 * 2**30)
        missing = lr.EnergyCounter(nvml=FakeNvml(fail_init=True))
        self.assertFalse(missing.available)
        self.assertIn("NVML Shared Library Not Found", missing.reason)
        self.assertIsNone(missing.read())
        self.assertIsNone(lr.energy_mj(None, 5))
        unsupported = lr.EnergyCounter(nvml=FakeNvml(fail_reads=True))
        self.assertFalse(unsupported.available)
        self.assertIn("Not Supported", unsupported.record()["reason unavailable"])

    def test_the_trace_reading(self):
        line = "71.52, 6120, 98, 2040, 61, 72.00\n"
        self.assertEqual(lr.parse_trace_line(line), {
            "card_watts": 71.52, "card_memory_mib": 6120.0, "card_utilization_pct": 98.0, "sm_clock_mhz": 2040.0,
            "card_temperature_c": 61.0, "card_power_limit_watts": 72.0,
        })
        self.assertIsNone(lr.parse_trace_line("[N/A], 6120, 98, 2040, 61, 72.00")["card_watts"])
        self.assertEqual(set(lr.parse_trace_line("")), set(lr.SMI_TRACE_FIELDS))

        def run(command, **kwargs):
            self.assertEqual(command, lr.SMI_TRACE_QUERY)
            return subprocess.CompletedProcess(command, 0, stdout=line, stderr="")

        reading = lr.read_card_full(lr.EnergyCounter(nvml=FakeNvml()), run=run)
        self.assertEqual(reading["card_watts"], 71.52)
        self.assertEqual(reading["card_energy_mj"], 7_000_000)

        def missing(command, **kwargs):
            raise FileNotFoundError("nvidia-smi")

        self.assertIsNone(lr.read_card_full(None, run=missing)["card_watts"])

    def test_the_trace_file_and_its_mean(self):
        samples = [(1000.0 + t, {"card_watts": 60.0 + t, "card_memory_mib": 100.0}) for t in range(5)]
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "power_trace.csv"
            self.assertEqual(lr.write_trace(path, samples), 5)
            lines = path.read_text().splitlines()
        self.assertEqual(lines[0].split(","), list(lr.TRACE_FIELDS))
        self.assertTrue(lines[1].startswith("1000.000,1970-01-01 00:16:40"))
        self.assertAlmostEqual(lr.trace_watts(samples, 1000.0, 1004.0), 62.0)
        self.assertIsNone(lr.trace_watts(samples, 1001.0, 1001.0))

    def test_idle_power(self):
        now = [50.0]
        counter = lr.EnergyCounter(nvml=FakeNvml(clock=lambda: now[0]))

        def sleep(seconds):
            now[0] += seconds

        idle = lr.idle_power(30, counter, sleep=sleep, clock=lambda: now[0])
        self.assertEqual(idle["seconds"], 30)
        self.assertEqual(idle["card_energy_mj, counter"], 2_100_000)
        self.assertAlmostEqual(idle["card_watts, counter"], 70.0)

    def test_phases(self):
        now = [10.0]
        counter = lr.EnergyCounter(nvml=FakeNvml(clock=lambda: now[0]))
        resets = []
        phases = lr.Phases(counter, reset_peak=lambda: resets.append(1), read_peak=lambda: 123, clock=lambda: now[0])
        with phases.phase("load"):
            now[0] += 4
        record = phases.records["load"]
        self.assertEqual((record["seconds"], record["card_energy_mj, counter"]), (4, 280_000))
        self.assertEqual(record["card_peak_allocated_bytes, torch"], 123)
        self.assertEqual(resets, [1])
        with self.assertRaises(ValueError):
            with phases.phase("load"):
                pass

    def test_the_cap_check_runs_before_each_phase_and_can_stop_it(self):
        counter = lr.EnergyCounter(nvml=FakeNvml())
        checks, resets = [], []

        def guard():
            checks.append(1)
            if len(checks) == 2:
                raise RuntimeError("made-up: the cap")

        phases = lr.Phases(counter, reset_peak=lambda: resets.append(1), guard=guard)
        with phases.phase("download"):
            pass
        with self.assertRaisesRegex(RuntimeError, "the cap"):
            with phases.phase("load"):
                self.fail("a phase past the cap must not start")
        self.assertEqual((len(checks), len(resets)), (2, 1))
        self.assertEqual(set(phases.records), {"download"})


class CapTests(unittest.TestCase):
    def test_the_run_stops_when_the_batch_reaches_its_cap(self):
        self.assertEqual(lr.COMPUTE_UNIT_CAP, 6.0)  # the plan of 14 December 2026, section 6
        # One hour at 2.73 units an hour, after 0.5 units spent before: 3.23 units, under the cap.
        self.assertAlmostEqual(lr.check_cap(0.0, 2.73, spent_before=0.5, clock=lambda: 3600.0), 3.23)
        # Two hours at the same rate, after 0.6 units: 6.06 units, past the cap.
        with self.assertRaisesRegex(RuntimeError, r"6\.06 compute units \(0\.60 before this run\).*cap of 6"):
            lr.check_cap(0.0, 2.73, spent_before=0.6, clock=lambda: 7200.0)
        with self.assertRaisesRegex(RuntimeError, "cap of 1"):
            lr.check_cap(0.0, 2.73, cap=1.0, clock=lambda: 3600.0)


class CallCostTests(unittest.TestCase):
    def test_each_call_gets_its_cost_and_co2(self):
        calls = [
            {"seconds": 0.5, "card_energy_mj, counter": 36_000, "card_energy_j, power trace": 40.0},
            {"seconds": 0.5, "card_energy_mj, counter": None, "card_energy_j, power trace": 36.0},
            {"seconds": 0.5, "card_energy_mj, counter": None, "card_energy_j, power trace": None},
        ]
        lr.add_call_costs(calls, 3.6, 0.10)
        for call in calls:
            self.assertAlmostEqual(call["compute_units"], 0.0005)  # 0.5 s at 3.6 units an hour
            self.assertAlmostEqual(call["usd"], 0.00005)
        # 36 J is 0.01 Wh, so 0.00384 g at 384 g per kWh, from the counter first, else the trace.
        self.assertAlmostEqual(calls[0]["co2_g, card"], 0.00384)
        self.assertEqual(calls[0]["co2 from"], "the counter")
        self.assertAlmostEqual(calls[1]["co2_g, card"], 0.00384)
        self.assertEqual(calls[1]["co2 from"], "the power trace")
        self.assertIsNone(calls[2]["co2_g, card"])
        self.assertIsNone(calls[2]["co2 from"])


class SumsTests(unittest.TestCase):
    def calls(self):
        # Two batches of 8 plays and one of 4: 1.0 s and 0.5 s per batch.
        out = []
        for number, (size, seconds, mj) in enumerate(((8, 1.0, 70_000), (8, 1.0, 70_000), (4, 0.5, None)), start=1):
            out.append({
                "call": number, "batch_size": size, "seconds": seconds, "word pieces, total": 100 * size,
                "word pieces with padding, total": 110 * size, "card_energy_mj, counter": mj,
                "card_energy_j, power trace": 35.0 * seconds,
            })
        return out

    def test_calls_summary(self):
        summary = lr.calls_summary(self.calls())
        self.assertEqual((summary["calls"], summary["plays"], summary["seconds, total"]), (3, 20, 2.5))
        self.assertEqual(summary["seconds per play"], 0.125)
        self.assertEqual(summary["word pieces, total"], 2000)
        self.assertEqual(summary["word pieces with padding, total"], 2200)
        self.assertEqual(summary["calls the counter measured"], 2)
        self.assertEqual(summary["card_j per play, counter"], 140 / 16)  # only the measured calls' plays
        self.assertEqual(summary["card_j per play, power trace"], 87.5 / 20)
        self.assertEqual(lr.calls_summary([]), {"calls": 0})

    def test_cost_and_co2(self):
        # 3,600 s at 2 compute units an hour and 0.10 USD each: 2 units, 0.20 USD; 1,000 plays and
        # 200,000 word pieces; 36,000 J of card energy is 10 Wh, 3.84 g of CO2 at 384 g per kWh.
        out = lr.usd_and_co2(3600, 36_000, 1000, 200_000, 2.0, 0.10)
        self.assertAlmostEqual(out["compute_units"], 2.0)
        self.assertAlmostEqual(out["usd"], 0.20)
        self.assertAlmostEqual(out["usd per 1,000 decisions"], 0.20)
        self.assertAlmostEqual(out["usd per million input tokens"], 1.0)
        self.assertAlmostEqual(out["co2_g, card"], 3.84)
        self.assertAlmostEqual(out["co2_g per decision, card"], 0.00384)
        self.assertAlmostEqual(out["co2_g per 1,000 input tokens, card"], 0.0192)
        self.assertIsNone(lr.usd_and_co2(10, None, 1, 1, 2.0, 0.1)["co2_g, card"])

    def condition_block(self, calls):
        calls = [dict(call, model="4B", condition="B", phase="recording") for call in calls]
        phases = {"record_condB": {"start": 0.0, "end": 2.5, "seconds": 2.5}}
        metrics = lr.model_metrics(
            key="4B", mode="trial", phases=phases, samples=[], calls=calls, idle={}, download={}, facts={},
            census={}, reading_check={}, letter_ids=[1, 2, 3], longest=10, cu_per_hour=2.0, usd_per_cu=0.10,
            codecarbon={}, not_recorded={}, setup={}, energy_counter={"available": True},
        )
        return metrics["by condition"]["B"]["recording, cost and co2"]

    def test_a_counter_that_missed_a_call_does_not_stand_for_every_play(self):
        # The counter measured 16 of the 20 plays (140 J). Spread over all 20, its total would put
        # the CO2 per decision 20% low, so the condition's energy comes from the power trace, which
        # covers every call: 35 + 35 + 17.5 = 87.5 J.
        block = self.condition_block(self.calls())
        self.assertEqual(block["co2 from"], "the power trace")
        self.assertAlmostEqual(block["co2_g, card"], rm.co2_grams(87.5 / 3600))
        self.assertAlmostEqual(block["co2_g per decision, card"], rm.co2_grams(87.5 / 3600) / 20)
        # Once the counter measures every call, its total: 70 + 70 + 35 = 175 J.
        measured = [dict(call, **{"card_energy_mj, counter": 70_000 * call["seconds"]}) for call in self.calls()]
        block = self.condition_block(measured)
        self.assertEqual(block["co2 from"], "the counter")
        self.assertAlmostEqual(block["co2_g, card"], rm.co2_grams(175 / 3600))

    def test_per_decision_uses_the_trace_when_the_counter_is_out(self):
        recording = lr.calls_summary(self.calls())
        latency = lr.calls_summary([dict(c, **{"card_energy_mj, counter": None}) for c in self.calls()])
        block = lr.per_decision_block(recording, latency, 2.0, 0.10)
        self.assertEqual(block["batches of 8"]["card_j, method"], "NVML counter")
        self.assertEqual(block["one at a time"]["card_j, method"], "power trace")
        self.assertEqual(block["one at a time"]["card_j"], 87.5 / 20)
        self.assertAlmostEqual(block["batches of 8"]["usd"], 0.125 / 3600 * 2.0 * 0.10)
        self.assertEqual(block["batches of 8"]["input tokens"], 100)


if __name__ == "__main__":
    unittest.main()
