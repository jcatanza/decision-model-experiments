"""Tests of batch 4's recording module, layer_record.py, with made-up readings. They run no model.

    uvx --offline --with pandas --with numpy --with matplotlib --with torch python -I -m unittest discover -s tests

The 32-bit proof reading's tests on a tiny made-up Qwen3.5 network, built here from transformers'
own Qwen3.5 code with random weights, need transformers too (add --with transformers); without it
they skip. Nothing is downloaded.
"""

import hashlib
import importlib.util
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from decision_model import layer_record as lr  # noqa: E402
from decision_model import run_metrics as rm  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None


def has_qwen3_5():
    """Whether this transformers has Qwen3.5's code; older releases lack it."""
    if not HAS_TORCH or importlib.util.find_spec("transformers") is None:
        return False
    try:
        from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig  # noqa: F401
    except ImportError:
        return False
    return True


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

    def test_the_held_out_alone_run_reads_every_held_out_play_in_file_order(self):
        rows = self.rows()
        chosen = lr.chosen_rows(rows, lr.HELDOUT_ALONE)
        self.assertEqual(chosen, [r for r in rows if r["split"] == "heldout"])
        self.assertEqual(len(chosen), 20)  # every fourth of the 80 plays, the trial plays among them
        self.assertTrue(any(r["trial"] for r in chosen))
        self.assertEqual(lr.RUN_MODES, ("trial", "full", "heldout_alone"))

    def test_a_2026_play_stops_the_run(self):
        rows = self.rows() + [{"play_key": "2026_01_A_B:1", "game_id": "2026_01_A_B", "split": "train", "trial": False}]
        for mode in lr.RUN_MODES:  # a 2026 training play stops even the run that reads only held-out plays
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
        self.assertEqual(lr.COMPUTE_UNIT_CAP, 9.0)  # the plan's 6, raised to 9 on 15 December 2026
        # One hour at 2.73 units an hour, after 0.5 units spent before: 3.23 units, under the cap.
        self.assertAlmostEqual(lr.check_cap(0.0, 2.73, spent_before=0.5, clock=lambda: 3600.0), 3.23)
        # Three hours at the same rate, after 0.9 units: 9.09 units, past the cap.
        with self.assertRaisesRegex(RuntimeError, r"9\.09 compute units \(0\.90 before this run\).*cap of 9"):
            lr.check_cap(0.0, 2.73, spent_before=0.9, clock=lambda: 10800.0)
        with self.assertRaisesRegex(RuntimeError, "cap of 1"):
            lr.check_cap(0.0, 2.73, cap=1.0, clock=lambda: 3600.0)


class LimitsTests(unittest.TestCase):
    def test_the_two_comparisons_have_their_own_limits(self):
        self.assertEqual(lr.KEPT_AGAINST_EVERYWHERE_LIMIT, 0.5)
        self.assertEqual(lr.BATCH_AGAINST_ALONE_LIMIT, 1.0)
        self.assertEqual(lr.PROOF_LIMIT, 0.01)
        self.assertEqual(lr.PROOF_MODEL, "0.8B")
        self.assertIn(lr.PROOF_MODEL, lr.MODELS)

    @unittest.skipUnless(HAS_TORCH, "torch is not installed")
    def test_each_limit_holds_its_own_comparison(self):
        import torch

        model = SimpleNamespace(get_input_embeddings=lambda: torch.nn.Embedding(2, 2))
        ids = [[40 + i] for i in range(8)]

        def reader(kept_shift, batch_shift):
            """Scores near the real model's (32 to 64): the batch reading moves by batch_shift, and the
            reading at every position by kept_shift more."""

            def read_last(model, batch_ids, pad_id, letter_ids, features=False, every_position=False):
                rows = torch.tensor([[float(one[0]), 35.0, 33.0] for one in batch_ids])
                if len(batch_ids) > 1:
                    rows = rows + batch_shift
                if every_position:
                    rows = rows + kept_shift
                return rows, None

            return mock.patch.object(lr.ob, "read_last", read_last)

        with reader(0.25, 0.75):  # the 0.8B model's trial of 14 December 2026: 0.75 now passes
            result = lr.check_letter_reading(model, ids, 0, [1, 2, 3])
        self.assertEqual((result["plays"], result[lr.KEPT], result[lr.BATCH]), (8, 0.25, 0.75))
        self.assertEqual(result["limits, logits"], {lr.KEPT: 0.5, lr.BATCH: 1.0})
        with reader(0.25, 1.25), self.assertRaisesRegex(
            RuntimeError, r"^reading check failed: in a batch against alone differ by 1\.25 logits, above the limit of 1\. "
        ):
            lr.check_letter_reading(model, ids, 0, [1, 2, 3])
        with reader(0.75, 0.25), self.assertRaisesRegex(
            RuntimeError, r"^reading check failed: kept positions against every position differ by 0\.75 logits, "
                          r"above the limit of 0\.5\. The whole record: .*\"in a batch against alone\": 0\.25"
        ):
            lr.check_letter_reading(model, ids, 0, [1, 2, 3])


@unittest.skipUnless(has_qwen3_5(), "torch, or a transformers with Qwen3.5, is not installed")
class ProofReadingTests(unittest.TestCase):
    """The 32-bit proof reading on a tiny made-up Qwen3.5 network: transformers' own Qwen3.5 code
    (three linear-attention layers and one full-attention layer, as in the real models) with random
    weights, in float32, on the processor."""

    LETTERS = [60, 61, 62]
    PAD = 0

    def setUp(self):
        import torch
        from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

        torch.manual_seed(0)
        config = Qwen3_5TextConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
            num_key_value_heads=2, head_dim=8, linear_key_head_dim=8, linear_value_head_dim=8,
            linear_num_key_heads=2, linear_num_value_heads=4, max_position_embeddings=256, pad_token_id=self.PAD,
        )
        self.assertIn("linear_attention", config.layer_types)
        self.assertIn("full_attention", config.layer_types)
        self.model = Qwen3_5ForCausalLM(config).eval()
        with torch.no_grad():
            self.model.lm_head.weight.mul_(100)  # letter scores in the tens of logits, as in the real models
        rng = random.Random(1)
        self.ids = [[rng.randrange(1, 60) for _ in range(n)] for n in (12, 30, 7, 19, 30, 25, 3, 16)]  # 8 plays
        self.torch = torch

    def broken(self, mask_padding, read_at_length):
        """own_build's _batch with the padding on the left: a deliberate padding fault. With
        mask_padding False the mask covers the pad word pieces, so they enter every shorter prompt;
        with read_at_length True the reading takes the place where right padding would put a
        prompt's last word piece, a wrong position."""
        torch = self.torch

        def batch(batch_ids, pad_id, device):
            width = max(len(ids) for ids in batch_ids)
            input_ids = torch.full((len(batch_ids), width), pad_id, dtype=torch.long)
            mask = torch.ones((len(batch_ids), width), dtype=torch.long)
            for i, ids in enumerate(batch_ids):
                input_ids[i, width - len(ids):] = torch.tensor(ids, dtype=torch.long)
                if mask_padding:
                    mask[i, : width - len(ids)] = 0
            last = [len(ids) - 1 if read_at_length else width - 1 for ids in batch_ids]
            return input_ids.to(device), mask.to(device), torch.tensor(last, dtype=torch.long)

        return mock.patch.object(lr.ob, "_batch", batch)

    def test_right_padding_passes_far_under_the_limit(self):
        result = lr.proof_reading(self.model, self.ids, self.PAD, self.LETTERS)
        self.assertGreater(result["largest letter score, in the batch"], 10)
        self.assertLess(result[lr.BATCH], lr.PROOF_LIMIT / 100)
        self.assertLess(result[lr.KEPT], lr.PROOF_LIMIT / 100)
        self.assertEqual(result["limits, logits"], {lr.KEPT: 0.01, lr.BATCH: 0.01})
        self.assertEqual((result["plays"], result["weights"], result["bfloat16 autocast"]), (8, "float32", "off"))
        self.assertEqual(set(result["linear-attention kernels"]),
                         {"is_flash_linear_attention_available", "is_causal_conv1d_available"})

    def test_a_deliberately_broken_padding_fails(self):
        for mask_padding, read_at_length, fault in ((False, False, "pad word pieces enter the prompts"),
                                                    (True, True, "a wrong position")):
            with self.subTest(fault=fault), self.broken(mask_padding, read_at_length), self.assertRaisesRegex(
                RuntimeError, r"^32-bit proof reading failed: in a batch against alone differ by \d+\.\d+ logits"
            ) as caught:
                lr.proof_reading(self.model, self.ids, self.PAD, self.LETTERS)
            value = float(str(caught.exception).split("differ by ")[1].split(" logits")[0])
            self.assertGreater(value, 100 * lr.PROOF_LIMIT)  # missed by a hundred times or more

    def test_a_model_not_in_float32_is_refused(self):
        with self.assertRaisesRegex(RuntimeError, r"needs every weight in float32, not \['bfloat16'\]"):
            lr.proof_reading(self.model.to(self.torch.bfloat16), self.ids, self.PAD, self.LETTERS)

    def test_tf32_is_off_during_the_reading_and_restored_after(self):
        torch = self.torch
        seen = []
        real = lr.ob.read_last

        def spy(*args, **kwargs):
            seen.append((torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32))
            return real(*args, **kwargs)

        before = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
        torch.backends.cudnn.allow_tf32 = True
        try:
            with mock.patch.object(lr.ob, "read_last", spy):
                lr.proof_reading(self.model, self.ids, self.PAD, self.LETTERS)
            self.assertEqual(set(seen), {(False, False)})
            self.assertTrue(torch.backends.cudnn.allow_tf32)
        finally:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = before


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

    def alone(self):
        # Four plays, each read alone: 0.25 s and 17,500 mJ per call.
        return [
            {"call": number, "batch_size": 1, "seconds": 0.25, "word pieces, total": 100,
             "word pieces with padding, total": 100, "card_energy_mj, counter": 17_500,
             "card_energy_j, power trace": 20.0, "model": "4B", "condition": "B", "phase": "recording"}
            for number in range(1, 5)
        ]

    def test_the_label_says_how_the_recording_read_its_plays(self):
        self.assertEqual(lr.reading_label(self.calls()), "batches of 8")  # its last batch held 4
        self.assertEqual(lr.reading_label(self.alone()), "one at a time")

    def test_a_recording_read_one_at_a_time_is_labelled_so(self):
        phases = {"record_condB": {"start": 0.0, "end": 1.0, "seconds": 1.0}}
        metrics = lr.model_metrics(
            key="4B", mode=lr.HELDOUT_ALONE, phases=phases, samples=[], calls=self.alone(), idle={}, download={},
            facts={}, census={}, reading_check={}, letter_ids=[1, 2, 3], longest=10, cu_per_hour=2.0,
            usd_per_cu=0.10, codecarbon={}, not_recorded={}, setup={}, energy_counter={"available": True},
        )
        block = metrics["by condition"]["B"]
        self.assertNotIn("recording, batches of 8", block)
        self.assertEqual(block["recording, one at a time"]["plays"], 4)
        self.assertEqual(block["latency timing, one play at a time"], {"calls": 0})
        self.assertEqual(set(block[lr.PER_DECISION]), {"one at a time"})
        self.assertEqual(block[lr.PER_DECISION]["one at a time"]["seconds"], 0.25)
        self.assertEqual(block[lr.PER_DECISION]["one at a time"]["card_j"], 17.5)
        self.assertEqual(block["recording, cost and co2"]["co2 from"], "the counter")
        self.assertAlmostEqual(metrics["this model, all phases"]["usd per 1,000 decisions"], 1.0 / 3600 * 2.0 * 0.10 * 1000 / 4)
        summary = lr.model_summary("4B", metrics)
        self.assertEqual(summary["Condition B, seconds per play, one at a time"], 0.25)
        self.assertNotIn("Condition B, seconds per play, batches of 8", summary)

    def test_a_latency_timing_beside_a_recording_read_alone_keeps_its_own_label(self):
        recording = lr.calls_summary(self.alone())
        latency = lr.calls_summary([dict(c, seconds=0.5) for c in self.alone()])
        block = lr.per_decision_block(recording, latency, 2.0, 0.10, recording_label="one at a time")
        self.assertEqual(block["one at a time"]["seconds"], 0.25)
        self.assertEqual(block["one at a time, latency timing"]["seconds"], 0.5)


if __name__ == "__main__":
    unittest.main()
