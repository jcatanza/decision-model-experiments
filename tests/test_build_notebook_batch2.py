"""Tests for batch 2's notebook builder and its helpers. They run no model.

    uvx --offline --with pandas --with numpy --with matplotlib python -I -m unittest discover -s tests

FakeRunTests runs the notebook's own run cells (steps 5 to 7) on made-up rows, with a fake Unsloth,
torch, transformers and Colab, so a wrong name or a broken hand-off between the cells shows up
here rather than on a paid card.
"""

import contextlib
import io
import json
import re
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from decision_model import batch_runs as br  # noqa: E402
from decision_model import build_notebook as bn  # noqa: E402
from decision_model import build_notebook_batch2 as b2  # noqa: E402
from decision_model import rows as dr  # noqa: E402
from decision_model import run_metrics as rm  # noqa: E402
from decision_model import unsloth_rows as ur  # noqa: E402
from test_build_notebook import fake_nvidia_smi, run_settings, sources  # noqa: E402
from test_rows import made_up_table  # noqa: E402

ZA, ZB = "a" * 64, "b" * 64


def cell(notebook, marker):
    found = [c for c in sources(notebook) if marker in c]
    if len(found) != 1:
        raise AssertionError(f"{len(found)} cells hold {marker!r}")
    return found[0]


class BuiltNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notebooks = {mode: b2.build(mode, ZA, ZB) for mode in b2.MODES}
        cls.texts = {mode: bn.text_of(nb) for mode, nb in cls.notebooks.items()}

    def test_every_code_cell_is_valid_python(self):
        for nb in self.notebooks.values():
            for index, text in enumerate(sources(nb)):
                if text.startswith("%%writefile"):
                    text = text.split("\n", 1)[1]
                compile(text, f"cell {index}", "exec")

    def test_settings_name_the_runs_and_both_rows_files(self):
        for mode, nb in self.notebooks.items():
            settings = cell(nb, "MODE = ")
            self.assertIn(f'MODE = "{mode}"', settings)
            self.assertIn(f"RUNS = {json.dumps([list(run) for run in br.RUNS[mode]])}", settings)
            self.assertIn(json.dumps({"A": ZA, "B": ZB}), settings)
            self.assertIn("batch2/rows_2025_condA.jsonl", settings)
            self.assertIn("batch2/rows_2025_condB.jsonl", settings)
            self.assertNotIn("batch1", settings)
            self.assertNotRegex(settings, r"(?m)^SEED = ")
            self.assertIn("TRIAL_STEPS = 10", settings)
            for placeholder in ("__MODE__", "__RUNS__", "__ROWS_SHA256__", "__TITLE__", "__WHAT__"):
                self.assertNotIn(placeholder, self.texts[mode])

    def test_the_runs_are_the_plans(self):
        self.assertEqual(br.RUNS["trial"], (("A", 3407), ("B", 3408)))
        self.assertEqual(
            br.RUNS["full"], (("A", 3407), ("A", 3408), ("A", 3409), ("B", 3408), ("B", 3409))
        )
        for runs in br.RUNS.values():
            br.check_runs(runs)

    def test_the_module_cells_carry_the_modules_word_for_word(self):
        cells = sources(self.notebooks["full"])
        for name in b2.MODULES:
            self.assertIn(f"%%writefile {name}\n" + (ROOT / "decision_model" / name).read_text(), cells)

    def test_four_more_packages_are_pinned_and_installed_at_their_pins(self):
        pins = cell(self.notebooks["full"], "PINNED_VERSIONS = ")
        self.assertIn(json.dumps(b2.PINNED_VERSIONS), pins)
        for name, version in (("bitsandbytes", "0.51.0"), ("torchvision", "0.23.0"), ("triton", "3.4.0"), ("torchao", "0.18.0")):
            self.assertEqual(b2.PINNED_VERSIONS[name], version)
        install = cell(self.notebooks["full"], "3 install the pinned packages")
        for name in ("triton", "torchvision", "bitsandbytes", "torchao"):
            self.assertIn(f"f\"{name}=={{PINNED_VERSIONS['{name}']}}\"", install)
        for loose in ('"triton>=', '"torchao>=', '"bitsandbytes",', '"torchvision",'):
            self.assertNotIn(loose, install)
        self.assertIn("rm.check_versions(PACKAGES, PINNED_VERSIONS)", install)

    def test_guarded_steps_in_order(self):
        cells = sources(self.notebooks["trial"])
        steps = [re.search(r"with GUARD\.step\((.+?)\):", c).group(1) for c in cells if "with GUARD.step(" in c]
        self.assertEqual(
            steps,
            [
                "'2 mount Drive and check the rows files'",
                "'3 install the pinned packages'",
                "'4 download and check the model'",
                "'5 read the rows and define one run'",
                "f\"6 train and score {br.run_name(condition, seed)}\"",
                '"7 gather the batch\'s metrics and write them"',
            ],
        )

    def test_the_model_is_downloaded_once_and_loaded_in_each_run(self):
        code = "\n".join(sources(self.notebooks["full"]))
        self.assertEqual(code.count("snapshot_download("), 1)
        self.assertEqual(code.count("FastDecisionModel.from_pretrained("), 1)
        one_run = cell(self.notebooks["full"], "def one_run(")
        self.assertIn("random_state=seed", one_run)
        self.assertIn("seed=seed", one_run)
        self.assertNotIn("SEED", one_run)

    def test_unsloth_is_imported_before_transformers(self):
        one_run = cell(self.notebooks["full"], "def one_run(")
        self.assertLess(one_run.index("from unsloth import"), one_run.index("from transformers import"))
        before = "\n".join(sources(self.notebooks["full"])[: sources(self.notebooks["full"]).index(one_run)])
        self.assertNotRegex(before, r"(?m)^\s*(from|import) transformers")

    def test_no_home_directory_path_or_shell_magic(self):
        patterns = (r"/ho[m]e/", r"/Use[r]s/", r"~/", r"[A-Za-z]:\\\\Use[r]s")
        for text in self.texts.values():
            for pattern in patterns:
                self.assertIsNone(re.search(pattern, text, re.IGNORECASE), pattern)
            self.assertNotIn('"!', text)
        for name in ("build_notebook_batch2.py", "batch_runs.py"):
            text = (ROOT / "decision_model" / name).read_text()
            for pattern in patterns:
                self.assertIsNone(re.search(pattern, text, re.IGNORECASE), f"{name}: {pattern}")

    def test_the_last_cell_releases_the_runtime_after_the_balance_note(self):
        for nb in self.notebooks.values():
            self.assertIn("runtime.unassign()", "".join(nb["cells"][-1]["source"]))
            self.assertIn("compute-unit balance", "".join(nb["cells"][-2]["source"]))

    def test_trial_and_full_differ_only_in_the_settings_and_intro(self):
        trial, full = sources(self.notebooks["trial"]), sources(self.notebooks["full"])
        self.assertEqual(trial[:1] + trial[2:], full[:1] + full[2:])

    L4 = "NVIDIA L4, 550.54.15, 23034 MiB\n"

    def inputs_and_settings(self, rate="0.0", balance="0.0"):
        nb = b2.build("trial", ZA, ZB)
        inputs = sources(nb)[0]
        self.assertEqual(inputs, b2.INPUTS)
        inputs = inputs.replace("CU_PER_HOUR = 0.0", f"CU_PER_HOUR = {rate}", 1)
        inputs = inputs.replace("COMPUTE_UNITS_AT_START = 0.0", f"COMPUTE_UNITS_AT_START = {balance}", 1)
        return inputs + "\n" + cell(nb, "MODE = ")

    def test_the_two_numbers_are_colab_form_fields_in_the_first_code_cell(self):
        for nb in self.notebooks.values():
            first = sources(nb)[0]
            self.assertIn('CU_PER_HOUR = 0.0  # @param {type:"number"}', first)
            self.assertIn('COMPUTE_UNITS_AT_START = 0.0  # @param {type:"number"}', first)
            self.assertNotRegex(cell(nb, "MODE = "), r"(?m)^(CU_PER_HOUR|COMPUTE_UNITS_AT_START) = ")

    def test_settings_cell_runs_and_names_the_batch_folder(self):
        namespace = run_settings(self.inputs_and_settings("2.73", "578.64"), fake_nvidia_smi(self.L4))
        self.assertTrue(namespace["OUT_DIR"].startswith(b2.DRIVE_FOLDER + "/trial_"))
        self.assertEqual(namespace["RUNS"], [["A", 3407], ["B", 3408]])
        self.assertEqual(namespace["ROWS_SHA256"], {"A": ZA, "B": ZB})
        self.assertEqual((namespace["CU_PER_HOUR"], namespace["COMPUTE_UNITS_AT_START"]), (2.73, 578.64))

    def test_a_missing_or_wrong_rate_stops_the_run_at_once(self):
        for rate in ("0.0", "-1", "None", "'2.73'", "True"):
            with self.assertRaisesRegex(ValueError, "CU_PER_HOUR holds"):
                run_settings(self.inputs_and_settings(rate), fake_nvidia_smi(self.L4))
        namespace = run_settings(self.inputs_and_settings("2.73", "0.0"), fake_nvidia_smi(self.L4))
        self.assertIsNone(namespace["COMPUTE_UNITS_AT_START"])  # an empty balance is noted, not fatal

    def test_step_two_checks_the_rate_again(self):
        self.assertIn("br.check_rate(CU_PER_HOUR)", cell(self.notebooks["full"], "2 mount Drive"))
        self.assertEqual(br.check_rate(2.73), 2.73)
        for bad in (None, 0, -2.0, "2.73", True):
            with self.assertRaises(ValueError):
                br.check_rate(bad)


class CommittedNotebookTests(unittest.TestCase):
    def test_the_committed_notebooks_match_the_builder(self):
        for mode in b2.MODES:
            saved = (b2.DEFAULT_OUT / b2.notebook_name(mode)).read_text()
            shas = json.loads(re.search(r'ROWS_SHA256 = (\{.*?\})\\n', saved).group(1).replace('\\"', '"'))
            self.assertEqual(saved, bn.text_of(b2.build(mode, shas["A"], shas["B"])),
                             "run decision_model/build_notebook_batch2.py")

    def test_batch_one_still_builds_as_it_ran(self):
        for mode in bn.MODES:
            saved = (bn.DEFAULT_OUT / bn.notebook_name(mode)).read_text()
            sha = re.search(r'ROWS_SHA256 = \\"([0-9a-f]{64})\\"', saved).group(1)
            self.assertEqual(saved, bn.text_of(bn.build(mode, sha)))


class HelperTests(unittest.TestCase):
    def setUp(self):
        table, _ = made_up_table(n_games=20)
        self.rows = {c: dr.make_rows(table, trial_plays=5, condition=c) for c in ("A", "B")}

    def test_check_same_plays(self):
        self.assertEqual(br.check_same_plays(self.rows), 120)
        broken = [dict(r) for r in self.rows["A"]]
        broken[3]["gold"] = "punt" if broken[3]["gold"] != "punt" else "field_goal"
        with self.assertRaisesRegex(ValueError, "outside the state text"):
            br.check_same_plays({"A": broken, "B": self.rows["B"]})
        with self.assertRaisesRegex(ValueError, "rows"):
            br.check_same_plays({"A": self.rows["A"][:-1], "B": self.rows["B"]})

    def test_one_order_rows_score_each_held_out_play_once(self):
        for trial_only, plays in ((True, 5), (False, 24)):
            labels, rows = br.one_order_rows(self.rows["A"], trial_only)
            self.assertEqual(len(labels), plays)
            self.assertEqual(len({label["play_key"] for label in labels}), plays)
            every_labels, _ = ur.scoring_rows(self.rows["A"], trial_only)
            self.assertEqual({l["play_key"] for l in labels}, {l["play_key"] for l in every_labels})
            for label, row in zip(labels, rows):
                self.assertEqual(list(row["questions"]["action"]["criteria"]), label["order"])

    def test_check_one_prompt(self):
        ok = {"plays": 3, "plays_with_one_prompt": 3, "plays_with_several_prompts": 0, "most_prompts_for_one_play": 1}
        self.assertEqual(br.check_one_prompt(ok), ok)
        with self.assertRaisesRegex(RuntimeError, "one order per play is not enough"):
            br.check_one_prompt(ok | {"plays_with_one_prompt": 2, "plays_with_several_prompts": 1})
        with self.assertRaises(RuntimeError):
            br.check_one_prompt(ok | {"plays": 0})

    def test_check_runs(self):
        self.assertEqual(br.check_runs([["A", 1], ["B", 1]]), ["condA_seed1", "condB_seed1"])
        with self.assertRaisesRegex(ValueError, "twice"):
            br.check_runs([("A", 1), ("A", 1)])
        with self.assertRaises(ValueError):
            br.check_runs([("C", 1)])

    def test_samples_between(self):
        samples = [(float(t), {"card_watts": 10.0}) for t in range(20)]
        self.assertEqual([t for t, _ in br.samples_between(samples, 5, 9)], [3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0])


# ----------------------------------------------------------------------------- a fake run


class FakeModel:
    def __init__(self):
        self.decision_config = {"load_in_4bit": True, "head_temperature": 1.0, "temperature": 1.25}

    def save_pretrained(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        Path(path, "adapter_model.safetensors").write_bytes(b"made-up")


class FakeFastDecisionModel:
    loads = 0

    @classmethod
    def from_pretrained(cls, model_name, max_seq_length, load_in_4bit):
        cls.loads += 1
        return FakeModel(), types.SimpleNamespace(pad_token_id=0)

    @staticmethod
    def get_peft_model(model, **kwargs):
        assert "random_state" in kwargs
        return model

    @staticmethod
    def build_dataset(rows, tokenizer, model):
        items = []
        for i, row in enumerate(rows):
            names = sorted(row["questions"]["action"]["criteria"])  # Unsloth sorts the options by name
            ids = [len(row["state"])] + [len(name) for name in names]
            record = types.SimpleNamespace(questions=[types.SimpleNamespace(option_ids=names)])
            items.append({"row": i, "input_ids": ids, "record": record})
        return items, {"skipped": 0, "reason": None}

    @staticmethod
    def calibrate(model, tokenizer, items):
        return {"accuracy": 0.9, "ece": 0.03}

    @staticmethod
    def for_inference(model):
        return model


class FakeTrainer:
    fail_on_call = None
    calls = 0

    def __init__(self, model, processing_class, train_dataset, eval_dataset, callbacks, args):
        self.callbacks, self.args = callbacks, args
        self.state = types.SimpleNamespace(global_step=0, log_history=[])

    def train(self):
        FakeTrainer.calls += 1
        if FakeTrainer.calls == FakeTrainer.fail_on_call:
            raise RuntimeError("made-up: training failed")
        for step in (1, 2):
            for callback in self.callbacks:
                callback.on_step_begin(self.args, self.state, None)
            self.state.global_step = step
            for callback in self.callbacks:
                callback.on_step_end(self.args, self.state, None)
            self.state.log_history.append({"loss": 0.5 / step, "step": step, "epoch": step / 2, "learning_rate": 1e-4})
        self.state.log_history.append({"eval_loss": 0.4, "step": 2, "epoch": 1.0})


def fake_modules(released):
    unsloth = types.ModuleType("unsloth")
    unsloth.DecisionTrainer, unsloth.FastDecisionModel = FakeTrainer, FakeFastDecisionModel
    unsloth.is_bfloat16_supported = lambda: True
    common = types.ModuleType("unsloth.models._decision_common")
    common._served_temperatures = lambda config, logits, questions: [config["temperature"]]
    decision = types.ModuleType("unsloth.models.decision")
    decision._clef_logits = lambda model, items, pad_id, n, tok: ([[0.1 * k for k in range(len(items[0]["record"].questions[0].option_ids))]], None)
    cuda = types.SimpleNamespace(
        empty_cache=lambda: None, reset_peak_memory_stats=lambda: None, memory_allocated=lambda: 0,
        synchronize=lambda: None, max_memory_allocated=lambda: 1, max_memory_reserved=lambda: 2,
    )
    torch = types.ModuleType("torch")
    torch.cuda = cuda
    torch.version = types.SimpleNamespace(cuda="12.8")
    torch.backends = types.SimpleNamespace(cudnn=types.SimpleNamespace(version=lambda: 91000))
    transformers = types.ModuleType("transformers")
    transformers.TrainerCallback = object
    transformers.TrainingArguments = lambda **kwargs: types.SimpleNamespace(**kwargs)
    colab = types.ModuleType("google.colab")
    colab.drive = types.SimpleNamespace(flush_and_unmount=lambda: None)
    colab.runtime = types.SimpleNamespace(unassign=lambda: released.append(True))
    google = types.ModuleType("google")
    google.colab = colab
    models = types.ModuleType("unsloth.models")
    return {
        "unsloth": unsloth, "unsloth.models": models, "unsloth.models._decision_common": common,
        "unsloth.models.decision": decision, "torch": torch, "transformers": transformers,
        "google": google, "google.colab": colab,
    }


class FakeSampler:
    def __init__(self, start):
        self.samples = [(start + t, {"card_watts": 70.0, "card_memory_mib": 6000.0, "system_memory_bytes": 1e9}) for t in range(-5, 600)]
        self.errors = []

    def stop(self):
        pass


class FakeRunTests(unittest.TestCase):
    def run_cells(self, mode, fail_on_call=None, rate=2.73):
        nb = b2.build(mode, ZA, ZB)
        cells = [cell(nb, "5 read the rows and define one run"), cell(nb, "RESULTS = []"),
                 cell(nb, "7 gather the batch's metrics")]
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        table, _ = made_up_table(n_games=20)
        paths, shas = {}, {}
        for condition in ("A", "B"):
            paths[condition] = str(folder / f"rows_2025_cond{condition}.jsonl")
            shas[condition] = dr.write_rows(dr.make_rows(table, trial_plays=5, condition=condition), paths[condition])
        released = []
        now = time.time()
        out_dir = folder / "drive" / f"{mode}_run"
        namespace = {
            "MODE": mode, "RUNS": [list(run) for run in br.RUNS[mode]], "ROWS_PATHS": paths, "ROWS_SHA256": shas,
            "OUT_DIR": str(out_dir), "MODEL_DIR": "/nowhere", "START": now - 300, "SETUP_END": now - 10,
            "CU_PER_HOUR": rate, "USD_PER_CU": 0.10, "COMPUTE_UNITS_AT_START": 500.0,
            "CARD_NAME": "NVIDIA L4", "CARD_MEMORY": "23034 MiB", "DRIVER_VERSION": "550.54.15",
            "MAX_SEQ_LENGTH": 2048, "LOAD_IN_4BIT": True, "LORA_R": 16, "LORA_ALPHA": 16, "LORA_DROPOUT": 0,
            "BATCH_SIZE": 8, "GRADIENT_ACCUMULATION_STEPS": 4, "WARMUP_STEPS": 10, "LEARNING_RATE": 2e-4,
            "LR_SCHEDULER": "cosine", "WEIGHT_DECAY": 0.01, "TRIAL_STEPS": 10, "FULL_EPOCHS": 2,
            "PACKAGES": {}, "INSTALLED_COMMITS": {}, "INSTALL_KERNELS": {}, "NOT_RECORDED": {},
            "UNSLOTH_COMMIT": bn.UNSLOTH_COMMIT, "UNSLOTH_ZOO_COMMIT": bn.UNSLOTH_ZOO_COMMIT,
            "MODEL_REPO": bn.MODEL_REPO, "MODEL_REVISION": bn.MODEL_REVISION, "MODEL_FILES": bn.MODEL_FILES,
            "SAMPLER": FakeSampler(now), "br": br, "rm": rm, "ur": ur, "sys": sys, "time": time, "Path": Path,
            "subprocess": subprocess,
            "GUARD": rm.RunGuard(out_dir, release=lambda: released.append(True)),
            "drive": types.SimpleNamespace(flush_and_unmount=lambda: None),
            "start_tracker": lambda phase, name, run_dir, not_recorded: None,
            "stop_tracker": lambda tracker, phase, codecarbon, not_recorded: None,
        }
        FakeTrainer.calls, FakeTrainer.fail_on_call = 0, fail_on_call
        FakeFastDecisionModel.loads = 0
        smi = fake_nvidia_smi("CUDA Version: 12.8\n")
        error = None
        with mock.patch.dict(sys.modules, fake_modules(released)), mock.patch("subprocess.run", smi), \
                contextlib.redirect_stdout(io.StringIO()):
            try:
                for index, text in enumerate(cells):
                    exec(compile(text, f"step {5 + index}", "exec"), namespace)
            except (RuntimeError, TypeError) as caught:
                error = caught
        return out_dir, namespace, released, error

    def test_a_trial_runs_two_models_in_turn(self):
        out_dir, namespace, released, error = self.run_cells("trial")
        self.assertIsNone(error)
        self.assertEqual(FakeFastDecisionModel.loads, 2)
        self.assertEqual(json.loads((out_dir / "finished.json").read_text())["status"], "ok")
        batch = json.loads((out_dir / "batch_metrics.json").read_text())
        self.assertEqual([run["run"] for run in batch["runs"]], ["condA_seed3407", "condB_seed3408"])
        self.assertAlmostEqual(batch["cost"]["compute_units_batch"], 300 / 3600 * 2.73, places=1)
        for name in ("condA_seed3407", "condB_seed3408"):
            run = out_dir / name
            self.assertEqual(json.loads((run / "finished.json").read_text())["status"], "ok")
            predictions = [json.loads(line) for line in (run / "predictions.jsonl").read_text().splitlines()]
            self.assertEqual(len(predictions), 5)  # the 5 trial plays, once each
            self.assertTrue(all(p["probs_calibrated"] is None for p in predictions))
            metrics = json.loads((run / "metrics.json").read_text())
            self.assertIn("wall, this run: load to metrics", metrics["seconds"])
            self.assertEqual(metrics["setup"]["training"]["seed"], int(name[-4:]))
            self.assertEqual(metrics["data"]["condition"], name[4])
            self.assertEqual(metrics["data"]["prompt_variety, every order"]["plays_with_several_prompts"], 0)
            self.assertFalse((run / "model").exists())
        state = json.loads((out_dir / "condA_seed3407" / "metrics.json").read_text())["data"]
        self.assertEqual(state["rows_sha256"], namespace["ROWS_SHA256"]["A"])
        self.assertEqual(released, [])

    def test_a_full_run_calibrates_scores_every_held_out_play_and_saves_each_model(self):
        out_dir, _, _, error = self.run_cells("full")
        self.assertIsNone(error)
        self.assertEqual(FakeFastDecisionModel.loads, 5)
        for name in ("condA_seed3407", "condA_seed3408", "condA_seed3409", "condB_seed3408", "condB_seed3409"):
            run = out_dir / name
            predictions = [json.loads(line) for line in (run / "predictions.jsonl").read_text().splitlines()]
            self.assertEqual(len(predictions), 24)
            self.assertEqual(len({p["play_key"] for p in predictions}), 24)
            self.assertTrue(all(p["probs_calibrated"] is not None for p in predictions))
            self.assertTrue((run / "model" / "adapter_model.safetensors").exists())

    def test_a_failed_run_stops_the_batch_and_keeps_the_finished_runs(self):
        out_dir, _, released, error = self.run_cells("trial", fail_on_call=2)
        self.assertIn("training failed", str(error))
        record = json.loads((out_dir / "finished.json").read_text())
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["step"], "6 train and score condB_seed3408")
        self.assertEqual(json.loads((out_dir / "condA_seed3407" / "finished.json").read_text())["status"], "ok")
        self.assertFalse((out_dir / "condB_seed3408" / "finished.json").exists())
        self.assertFalse((out_dir / "batch_metrics.json").exists())
        self.assertEqual(released, [True])

    def test_a_failure_while_gathering_metrics_keeps_the_runs_work(self):
        """The full run of 14 December 2026: no rate reached the run, and the metrics failed."""
        out_dir, _, released, error = self.run_cells("full", rate=None)
        self.assertIsInstance(error, TypeError)
        record = json.loads((out_dir / "finished.json").read_text())
        self.assertEqual((record["status"], record["step"]), ("failed", "6 train and score condA_seed3407"))
        run = out_dir / "condA_seed3407"
        self.assertEqual(len((run / "predictions.jsonl").read_text().splitlines()), 24)
        self.assertTrue((run / "train_log.csv").exists())
        self.assertTrue((run / "model" / "adapter_model.safetensors").exists())
        self.assertFalse((run / "finished.json").exists())
        self.assertEqual(released, [True])


class CommandLineTests(unittest.TestCase):
    def test_it_writes_both_notebooks_and_refuses_a_bad_fingerprint(self):
        script = str(ROOT / "decision_model" / "build_notebook_batch2.py")
        with tempfile.TemporaryDirectory() as name:
            ok = subprocess.run([sys.executable, "-I", script, "--rows-sha256-a", "AB" * 32,
                                 "--rows-sha256-b", "CD" * 32, "--out", name], capture_output=True, text=True)
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertEqual(sorted(p.name for p in Path(name).iterdir()),
                             [b2.notebook_name("full"), b2.notebook_name("trial")])
        with tempfile.TemporaryDirectory() as name:
            bad = subprocess.run([sys.executable, "-I", script, "--rows-sha256-a", "1234",
                                  "--rows-sha256-b", "CD" * 32, "--out", name], capture_output=True, text=True)
            self.assertEqual(bad.returncode, 2)
            self.assertEqual(list(Path(name).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
