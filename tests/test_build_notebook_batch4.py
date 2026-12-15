"""Tests for batch 4's notebook builder. They run no model.

    uvx --offline --with pandas --with numpy --with matplotlib --with torch python -I -m unittest discover -s tests

FakeRunTests runs the notebook's own cells from step 4 to step 6 on made-up rows, with real torch,
tiny made-up layered networks in place of the three Qwen3.5 models, a made-up tokenizer, a fake
Hugging Face download, a fake NVML energy counter and a fake Colab. A wrong name or a broken
hand-off between the cells shows up here rather than on a paid card. They skip when torch is
missing.
"""

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import types
import unittest
import weakref
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from decision_model import batch_runs as br  # noqa: E402
from decision_model import build_notebook as bn  # noqa: E402
from decision_model import build_notebook_batch2 as b2  # noqa: E402
from decision_model import build_notebook_batch3 as b3  # noqa: E402
from decision_model import build_notebook_batch4 as b4  # noqa: E402
from decision_model import layer_record as lr  # noqa: E402
from decision_model import own_build as ob  # noqa: E402
from decision_model import rows as dr  # noqa: E402
from decision_model import run_metrics as rm  # noqa: E402
from decision_model import scorer  # noqa: E402
from decision_model import step_guard as sg  # noqa: E402
from decision_model import unsloth_rows as ur  # noqa: E402
from test_build_notebook import fake_nvidia_smi, run_settings, sources  # noqa: E402
from test_build_notebook_batch3 import FakeSampler, FakeTokenizer, swapped_modules  # noqa: E402
from test_layer_record import FakeNvml  # noqa: E402
from test_rows import made_up_table  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None
ZA, ZB = "a" * 64, "b" * 64
L4 = "NVIDIA L4, 550.54.15, 23034 MiB\n"
ARCHITECTURE = "Qwen3_5ForConditionalGeneration"  # the class the real configs name


def cell(notebook, marker):
    found = [c for c in sources(notebook) if marker in c]
    if len(found) != 1:
        raise AssertionError(f"{len(found)} cells hold {marker!r}")
    return found[0]


def inputs_and_settings(mode="trial", rate="2.73", balance="571.5"):
    nb = b4.build(mode, ZA, ZB)
    inputs = sources(nb)[0]
    inputs = inputs.replace("CU_PER_HOUR = 0.0", f"CU_PER_HOUR = {rate}", 1)
    inputs = inputs.replace("COMPUTE_UNITS_AT_START = 0.0", f"COMPUTE_UNITS_AT_START = {balance}", 1)
    return inputs + "\n" + cell(nb, "MODE = ") + "\n" + cell(nb, "PINNED_VERSIONS = ")


class BuiltNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notebooks = {mode: b4.build(mode, ZA, ZB) for mode in b4.MODES}
        cls.texts = {mode: bn.text_of(nb) for mode, nb in cls.notebooks.items()}

    def test_every_code_cell_is_valid_python(self):
        for nb in self.notebooks.values():
            for index, text in enumerate(sources(nb)):
                if text.startswith("%%writefile"):
                    text = text.split("\n", 1)[1]
                compile(text, f"cell {index}", "exec")

    def test_settings_name_both_rows_files_and_the_batch_folder(self):
        for mode, nb in self.notebooks.items():
            settings = cell(nb, "MODE = ")
            self.assertIn(f'MODE = "{mode}"', settings)
            self.assertIn(f'ROWS_SHA256 = {{"A": "{ZA}", "B": "{ZB}"}}', settings)
            self.assertIn("batch4/rows_2025_condA.jsonl", settings)
            self.assertIn("batch4/rows_2025_condB.jsonl", settings)
            for old in ("batch1", "batch2", "batch3", "Unsloth trains", "LORA_R", "SEED = "):
                self.assertNotIn(old, settings)
            if mode == b4.HELDOUT_ALONE:  # each play alone; the reading check's 8 plays; no latency timing
                expected = (("BATCH_SIZE", 1), ("CHECK_PLAYS", 8), ("IDLE_SECONDS", 30))
                for gone in ("TRIAL_TRAIN_PLAYS", "LATENCY_PLAYS", "WARMUP_CALLS"):
                    self.assertNotRegex(settings, rf"(?m)^{gone} = ")
            else:
                expected = (("BATCH_SIZE", 8), ("TRIAL_TRAIN_PLAYS", 50), ("LATENCY_PLAYS", 100),
                            ("WARMUP_CALLS", 5), ("IDLE_SECONDS", 30))
            for name, value in expected:
                self.assertRegex(settings, rf"(?m)^{name} = {value}\b")
            for placeholder in ("__MODE__", "__ROWS_SHA256__", "__TITLE__", "__WHAT__", "__CAP__", "__SPENT_BEFORE__"):
                self.assertNotIn(placeholder, self.texts[mode])

    def test_the_module_cells_carry_the_modules_word_for_word(self):
        cells = sources(self.notebooks["full"])
        self.assertIn("layer_record.py", b4.MODULES)
        self.assertIn("step_guard.py", b4.MODULES)
        for name in b4.MODULES:
            self.assertIn(f"%%writefile {name}\n" + (ROOT / "decision_model" / name).read_text(), cells)

    def test_no_unsloth_code_no_torchao_and_every_package_pinned(self):
        code = "\n".join(c for c in sources(self.notebooks["full"]) if not c.startswith("%%writefile"))
        self.assertNotRegex(code, r"(?m)^\s*(from|import) unsloth(?!_rows)\b")
        self.assertNotIn("github.com/unslothai", code)
        install = cell(self.notebooks["full"], "3 install the pinned packages")
        self.assertIn("rm.check_versions(PACKAGES, PINNED_VERSIONS)", install)
        self.assertNotIn("torchao", b4.PINNED_VERSIONS)
        self.assertIn('"uninstall", "--python", sys.executable, "-q", "torchao"', install)
        self.assertIn("is still installed; batch 4 removes it", install)
        self.assertIn('"codecarbon", "nvidia-ml-py",', install)
        self.assertIn(f"IMPORT_CHECK = {b4.IMPORT_CHECK!r}", install)
        self.assertTrue(b4.IMPORT_CHECK.startswith(b3.IMPORT_CHECK) and b4.IMPORT_CHECK.endswith("import pynvml"))
        self.assertLess(install.index("IMPORT_CHECK"), install.index("ENERGY[\"counter\"] = lr.EnergyCounter()"))
        self.assertLess(install.index("lr.EnergyCounter()"), install.index("def start_tracker"))
        self.assertIn('project_name=f"decision_model_batch4_', install)
        self.assertEqual(b4.PINNED_VERSIONS, b3.PINNED_VERSIONS | {"nvidia-ml-py": b4.NVIDIA_ML_PY})
        self.assertRegex(b4.NVIDIA_ML_PY, r"^\d+\.\d+\.\d+$")
        for name, version in b4.PINNED_VERSIONS.items():
            self.assertRegex(version, r"^\d+(\.\d+)+$", name)
        pins = cell(self.notebooks["full"], "PINNED_VERSIONS = ")
        self.assertIn(json.dumps(b4.PINNED_VERSIONS), pins)
        namespace = {}
        exec(pins, namespace)
        self.assertEqual(namespace["PINNED_FILES"], {"4B": bn.MODEL_FILES})  # batch 3's pins

    def test_guarded_steps_in_order(self):
        cells = sources(self.notebooks["trial"])
        steps = [re.search(r"with GUARD\.step\((.+?)\):", c).group(1) for c in cells if "with GUARD.step(" in c]
        self.assertEqual(steps, [
            "'2 mount Drive and check the rows files'",
            "'3 install the pinned packages'",
            "'4 read the rows and define the recording'",
            'f"5 record {lr.model_folder(key)}"',
            '"6 gather the batch\'s metrics and write them"',
        ])
        mount = cell(self.notebooks["full"], "2 mount Drive")
        self.assertIn("br.check_rate(CU_PER_HOUR)", mount)
        self.assertIn("lr.check_models()", mount)
        self.assertIn("lr.read_card_full(ENERGY[\"counter\"])", mount)

    def test_each_model_downloads_once_refuses_python_files_and_trains_nothing(self):
        code = "\n".join(c for c in sources(self.notebooks["full"]) if not c.startswith("%%writefile"))
        self.assertEqual(code.count("snapshot_download("), 1)
        self.assertIn("rm.check_listing(", code)
        self.assertIn("lr.describe_files(model_dir, pinned)", code)
        self.assertIn("revision=spec[\"revision\"]", code)
        for training in ("train_letters", "add_lora", "train_frozen_layer", ".backward(", "optimizer"):
            self.assertNotIn(training, code)
        self.assertIn("output_hidden_states=True", (ROOT / "decision_model" / "layer_record.py").read_text())

    def test_no_home_directory_path_or_shell_magic(self):
        patterns = (r"/ho[m]e/", r"/Use[r]s/", r"~/", r"[A-Za-z]:\\\\Use[r]s")
        for text in self.texts.values():
            for pattern in patterns:
                self.assertIsNone(re.search(pattern, text, re.IGNORECASE), pattern)
            self.assertNotIn('"!', text)
        for name in ("build_notebook_batch4.py", "layer_record.py", "fit_frozen_heads.py"):
            text = (ROOT / "decision_model" / name).read_text()
            for pattern in patterns:
                self.assertIsNone(re.search(pattern, text, re.IGNORECASE), f"{name}: {pattern}")

    def test_the_study_s_words(self):
        for name in ("build_notebook_batch4.py", "layer_record.py", "fit_frozen_heads.py"):
            text = (ROOT / "decision_model" / name).read_text().lower()
            self.assertNotIn("going for it", text)
            self.assertNotIn("test a", text)

    def test_the_last_cell_releases_the_runtime_after_the_balance_note(self):
        for nb in self.notebooks.values():
            self.assertIn("runtime.unassign()", "".join(nb["cells"][-1]["source"]))
            self.assertIn("compute-unit balance", "".join(nb["cells"][-2]["source"]))

    def test_trial_and_full_differ_only_in_the_settings_intro_and_the_proof_reading(self):
        trial, full = sources(self.notebooks["trial"]), sources(self.notebooks["full"])
        step4 = full.index(cell(self.notebooks["full"], "4 read the rows and define the recording"))
        self.assertEqual(trial[:1] + trial[2:step4] + trial[step4 + 1:], full[:1] + full[2:step4] + full[step4 + 1:])
        # The trial's step 4 is the full run's, with the proof step and its record added.
        without = b4.one_model_text("trial").replace(b4.PROOF_STEP, "", 1).replace("reading_check = proof | {", "reading_check = {", 1)
        self.assertEqual(without, b4.ONE_MODEL)
        self.assertEqual(trial[step4], bn.guarded("4 read the rows and define the recording", b4.one_model_text("trial")))
        self.assertEqual(full[step4], bn.guarded("4 read the rows and define the recording", b4.ONE_MODEL))

    def test_the_trial_carries_the_32_bit_proof_reading_and_the_full_run_does_not(self):
        def steps(nb):  # every code cell but the modules', which both notebooks carry word for word
            return "\n".join(c for c in sources(nb) if not c.startswith("%%writefile"))

        trial, full = steps(self.notebooks["trial"]), steps(self.notebooks["full"])
        for marker in ("lr.proof_float32(", "phase(lr.PROOF_PHASE)", "proof_float32.json", "lr.PROOF_MODEL"):
            self.assertEqual(trial.count(marker), 1, marker)
            self.assertNotIn(marker, full)
        self.assertNotIn("proof", full)
        self.assertNotIn("proof", steps(self.notebooks[b4.HELDOUT_ALONE]))
        step = cell(self.notebooks["trial"], "4 read the rows and define the recording")
        # After the idle reading, before the 4-bit load, and the card freed in between.
        self.assertLess(step.index('phase("idle")'), step.index("phase(lr.PROOF_PHASE)"))
        self.assertLess(step.index("torch.cuda.empty_cache()", step.index("lr.proof_float32(")), step.index('phase("load")'))
        self.assertIn('lr.proof_float32(model_dir, EXAMPLES["B"][:BATCH_SIZE])', step)
        # Both notebooks read the bfloat16 check with its two limits, not batch 3's single one.
        for nb in self.notebooks.values():
            code = steps(nb)
            self.assertIn("lr.check_letter_reading(model, first, pad_id, letter_ids)", code)
            self.assertNotIn("ob.check_reading(", code)
        intro = {mode: sources(nb, "markdown")[0] for mode, nb in self.notebooks.items()}
        self.assertIn("32-bit proof reading", intro["trial"])
        self.assertIn("more than 0.01 logits", intro["trial"])
        self.assertNotIn("proof", intro["full"])

    def test_settings_cell_runs_and_names_the_batch_folder(self):
        namespace = run_settings(inputs_and_settings(), fake_nvidia_smi(L4))
        self.assertTrue(namespace["OUT_DIR"].startswith(b4.DRIVE_FOLDER + "/trial_"))
        self.assertEqual(namespace["ROWS_SHA256"], {"A": ZA, "B": ZB})
        self.assertEqual((namespace["CU_PER_HOUR"], namespace["COMPUTE_UNITS_AT_START"]), (2.73, 571.5))
        alone = run_settings(inputs_and_settings(b4.HELDOUT_ALONE), fake_nvidia_smi(L4))
        self.assertRegex(alone["OUT_DIR"], "^" + re.escape(b4.DRIVE_FOLDER) + r"/heldout_alone_\d\d-\d\d-\d{4}_\d{6}UTC$")
        self.assertEqual((alone["MODE"], alone["BATCH_SIZE"], alone["CHECK_PLAYS"]), ("heldout_alone", 1, 8))
        self.assertEqual((alone["COMPUTE_UNIT_CAP"], alone["ROWS_SHA256"]), (9.0, {"A": ZA, "B": ZB}))

    def test_the_held_out_alone_notebook_is_the_full_run_s_with_three_cells_swapped(self):
        full, alone = sources(self.notebooks["full"]), sources(self.notebooks[b4.HELDOUT_ALONE])
        self.assertEqual(len(full), len(alone))
        settings, step4 = (full.index(cell(self.notebooks["full"], marker))
                           for marker in ("MODE = ", "4 read the rows and define the recording"))
        same = [i for i in range(len(full)) if i not in (0, settings, step4)]
        # Every other cell, the modules, the mount, the install, the run of the models and the
        # finish among them, is the full run's word for word.
        self.assertEqual([full[i] for i in same], [alone[i] for i in same])
        expected = b4.ONE_MODEL
        for old, new in b4.ALONE_STEP_SWAPS:
            self.assertEqual(expected.count(old), 1, old)
            expected = expected.replace(old, new)
        self.assertEqual(alone[step4], bn.guarded("4 read the rows and define the recording", expected))
        self.assertEqual(alone[step4], bn.guarded("4 read the rows and define the recording", b4.one_model_text(b4.HELDOUT_ALONE)))
        step = alone[step4]
        for gone in ("latency_timing", "LATENCY", "WARMUP_CALLS", "TRIAL_TRAIN_PLAYS", "proof"):
            self.assertNotIn(gone, step)
        self.assertIn("lr.chosen_rows(rows, MODE)", step)
        self.assertIn('first = ids["B"][:CHECK_PLAYS]', step)
        self.assertIn("lr.check_letter_reading(model, first, pad_id, letter_ids)", step)
        self.assertIn("lr.check_layers(model, first, pad_id, letter_ids, layers)", step)
        self.assertIn("batch_size=BATCH_SIZE", step)
        self.assertIn("guard=within_cap", step)
        expected_settings = b4.settings_text("full", ZA, ZB)
        for old, new in b4.ALONE_SETTINGS_SWAPS:
            expected_settings = expected_settings.replace(old, new)
        self.assertEqual(alone[settings], expected_settings.replace('MODE = "full"', 'MODE = "heldout_alone"'))
        intro = sources(self.notebooks[b4.HELDOUT_ALONE], "markdown")[0]
        self.assertTrue(intro.startswith("# Decision model, batch 4: held-out-alone run\n"))
        self.assertIn("`MyDrive/decision-model-experiments/batch4/heldout_alone_<UTC date and time>UTC`", intro)
        self.assertIn("only the 651 held-out plays", intro)
        self.assertIn("each play alone", intro)

    def test_a_missing_or_wrong_rate_stops_the_run_at_once(self):
        for rate in ("0.0", "-1", "None", "'2.73'", "True"):
            with self.assertRaisesRegex(ValueError, "CU_PER_HOUR holds"):
                run_settings(inputs_and_settings(rate=rate), fake_nvidia_smi(L4))


class CommittedNotebookTests(unittest.TestCase):
    def test_the_committed_notebooks_match_the_builder(self):
        for mode in b4.MODES:
            saved = (b4.DEFAULT_OUT / b4.notebook_name(mode)).read_text()
            found = re.search(r'ROWS_SHA256 = \{\\"A\\": \\"([0-9a-f]{64})\\", \\"B\\": \\"([0-9a-f]{64})\\"\}', saved)
            spent = float(re.search(r"COMPUTE_UNITS_SPENT_BEFORE = ([0-9.]+)", saved).group(1))
            self.assertEqual(saved, bn.text_of(b4.build(mode, *found.groups(), spent)),
                             "run decision_model/build_notebook_batch4.py")

    def test_the_committed_notebooks_count_the_trial_and_both_reruns(self):
        # The trial of 14 December 2026, 23:23 to 23:26 UTC, stopped at the reading check. The Colab
        # balance fell from 563.58 to 563.36 units: 0.22. The rerun of 15 December 2026 stopped at
        # its Drive mount, and its runtime stayed on: 563.36 to 559.88, 3.48 more. The second rerun
        # finished ok at 02:32 UTC: 559.88 to 559.38, 0.50 more, 4.20 in all.
        for mode in b4.MODES:
            saved = (b4.DEFAULT_OUT / b4.notebook_name(mode)).read_text()
            spent = float(re.search(r"COMPUTE_UNITS_SPENT_BEFORE = ([0-9.]+)", saved).group(1))
            self.assertGreaterEqual(spent, 4.20, mode)

    def test_the_held_out_alone_notebook_counts_the_full_run_too(self):
        # Before the held-out-alone run: the trial (0.22), the two reruns (3.48 and 0.50) and the
        # full run of 15 December 2026 at 03:18 UTC (1.43), 5.63 units of the cap of 9.
        saved = (b4.DEFAULT_OUT / b4.notebook_name(b4.HELDOUT_ALONE)).read_text()
        spent = float(re.search(r"COMPUTE_UNITS_SPENT_BEFORE = ([0-9.]+)", saved).group(1))
        self.assertEqual(spent, round(0.22 + 3.48 + 0.50 + 1.43, 2))
        self.assertEqual(spent, 5.63)
        self.assertIn('MODE = \\"heldout_alone\\"', saved)
        self.assertIn("COMPUTE_UNIT_CAP = 9.0", saved)

    def test_the_settings_carry_the_batch_s_cap_and_the_units_spent_before(self):
        settings = cell(b4.build("full", ZA, ZB, 0.75), "MODE = ")
        self.assertIn("COMPUTE_UNIT_CAP = 9.0\n", settings)
        self.assertIn("COMPUTE_UNITS_SPENT_BEFORE = 0.75\n", settings)
        self.assertIn("COMPUTE_UNITS_SPENT_BEFORE = 0.0\n", cell(b4.build("trial", ZA, ZB), "MODE = "))
        for bad in (-0.1, 9.0, 10):
            with self.assertRaises(ValueError):
                b4.build("full", ZA, ZB, bad)


# ----------------------------------------------------------------------------- steps 2 and 3

@contextlib.contextmanager
def notebook_modules():
    """The notebook imports its modules by their own names from its own folder, as on Colab. Each
    test gets fresh copies, and the names go again afterwards."""
    names = ("batch_runs", "layer_record", "own_build", "run_metrics", "step_guard", "unsloth_rows")
    saved = {name: sys.modules.pop(name, None) for name in names}
    folder = str(ROOT / "decision_model")
    sys.path.insert(0, folder)
    try:
        yield
    finally:
        sys.path.remove(folder)
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


class MountAndInstallTests(unittest.TestCase):
    """The notebook's own cells for steps 2 and 3, run in turn as Run all runs them, with a fake
    Colab. On 15 December 2026, Drive failed to mount in step 2, step 3 still ran, installed the
    packages and stopped at a NameError (ENERGY), and the runtime stayed on."""

    def run_steps(self, mount, mounted, mode="trial"):
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, folder)
        rows = {}
        for condition in ("A", "B"):
            rows[condition] = folder / f"rows_2025_cond{condition}.jsonl"
            rows[condition].write_text(f'{{"condition": "{condition}"}}\n')
        released, commands, errors = [], [], {}
        colab = types.ModuleType("google.colab")
        colab.drive = types.SimpleNamespace(mount=mount, flush_and_unmount=lambda: None)
        colab.runtime = types.SimpleNamespace(unassign=lambda: released.append(True))
        google = types.ModuleType("google")
        google.colab = colab
        namespace = run_settings(inputs_and_settings(mode), fake_nvidia_smi(L4))
        namespace.update({
            "OUT_DIR": str(folder / "drive" / "trial_run"), "FALLBACK_DIR": str(folder / "run_record"),
            "ROWS_PATHS": {c: str(path) for c, path in rows.items()},
            "ROWS_SHA256": {c: hashlib.sha256(path.read_bytes()).hexdigest() for c, path in rows.items()},
        })
        real_ismount = os.path.ismount

        def ismount(path):
            return (mounted and path == "/content/drive") or real_ismount(path)

        def run(command, *args, **kwargs):
            commands.append(command)
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

        nb = b4.build(mode, ZA, ZB)
        output = io.StringIO()
        with notebook_modules(), swapped_modules({"google": google, "google.colab": colab}), \
                mock.patch("os.path.ismount", ismount), contextlib.redirect_stdout(output):
            try:
                exec(compile(cell(nb, "2 mount Drive and check the rows files"), "step 2", "exec"), namespace)
            except Exception as caught:
                errors["step 2"] = caught
            pins = {namespace["rm"].normalized(name): v for name, v in namespace["PINNED_VERSIONS"].items()}
            with mock.patch("subprocess.run", run), \
                    mock.patch.object(namespace["rm"], "package_versions", lambda: dict(pins)):
                try:
                    exec(compile(cell(nb, "3 install the pinned packages"), "step 3", "exec"), namespace)
                except Exception as caught:
                    errors["step 3"] = caught
            if "SAMPLER" in namespace:
                namespace["SAMPLER"].stop()
        return folder, namespace, errors, released, commands, output.getvalue()

    def check_a_stop_at_step_2(self, folder, namespace, errors, released, commands, printed):
        step_2 = "2 mount Drive and check the rows files"
        self.assertIsInstance(errors["step 2"], RuntimeError)
        self.assertEqual(str(errors["step 2"]), sg.DRIVE_NOT_MOUNTED)
        self.assertIn(f"Step {step_2!r} failed. RuntimeError: {sg.DRIVE_NOT_MOUNTED}", printed)
        record = json.loads((folder / "run_record" / "finished.json").read_text())
        self.assertEqual((record["status"], record["step"]), ("failed", step_2))
        self.assertIn(json.dumps(record, indent=1, ensure_ascii=False), printed)
        self.assertEqual(released, [True])
        self.assertFalse((folder / "drive").exists())
        # Even if step 3's cell runs after the failure, it stops before its first line.
        self.assertIsInstance(errors["step 3"], RuntimeError)
        self.assertTrue(str(errors["step 3"]).startswith(
            f"Step {step_2!r} failed, so step '3 install the pinned packages' does not start."))
        self.assertIn(sg.DRIVE_NOT_MOUNTED, str(errors["step 3"]))
        self.assertEqual(commands, [])
        self.assertNotIn("ENERGY", namespace)

    def test_a_failed_drive_mount_stops_the_run_releases_the_runtime_and_installs_nothing(self):
        def refused(path):
            raise ValueError("mount failed")  # what Colab's drive.mount raised on 15 December 2026

        found = self.run_steps(refused, mounted=False)
        self.check_a_stop_at_step_2(*found)
        self.assertEqual(str(found[2]["step 2"].__cause__), "mount failed")

    def test_a_mount_that_returns_without_drive_stops_the_same_way(self):
        self.check_a_stop_at_step_2(*self.run_steps(lambda path: None, mounted=False))

    def test_the_held_out_alone_run_stops_the_same_way_on_a_failed_mount(self):
        def refused(path):
            raise ValueError("mount failed")

        found = self.run_steps(refused, mounted=False, mode=b4.HELDOUT_ALONE)
        self.check_a_stop_at_step_2(*found)
        self.assertIn("Press Run all again, and complete all three of Google's approval steps", found[-1])

    def test_with_drive_mounted_steps_2_and_3_run_and_the_energy_counter_is_set(self):
        folder, namespace, errors, released, commands, _ = self.run_steps(lambda path: None, mounted=True)
        self.assertEqual(errors, {})
        self.assertIsNotNone(namespace["ENERGY"]["counter"])
        self.assertTrue((folder / "drive" / "trial_run").is_dir())
        self.assertFalse((folder / "drive" / "trial_run" / "finished.json").exists())
        self.assertEqual(released, [])
        self.assertTrue(any("install" in command for command in commands))


# ----------------------------------------------------------------------------- a fake run

# Small stand-ins for the three models: (layers, hidden numbers, output layer tied to the input
# embedding). The 4B stand-in has 16 layers, so it records every second one.
TINY_MODELS = {
    "0.8B": {**lr.MODELS["0.8B"], "layers": 8, "hidden": 8, "ties_embeddings": None},
    "4B": {**lr.MODELS["4B"], "layers": 16, "hidden": 12, "ties_embeddings": None},
    "9B": {**lr.MODELS["9B"], "layers": 8, "hidden": 16, "ties_embeddings": False},
}
VOCAB = 8000


def tiny_layered_class():
    import torch

    class TinyLayered(torch.nn.Module):
        """Embeddings, causal layers that each mix earlier places, a final scaling as the norm, and
        an output layer: the parts of a causal language model the recording uses."""

        def __init__(self, layers, width, tie):
            super().__init__()
            self.embed = torch.nn.Embedding(VOCAB, width)
            self.blocks = torch.nn.ModuleList(torch.nn.Linear(width, width) for _ in range(layers))
            self.norm = torch.nn.Parameter(torch.full((width,), 1.5))
            self.lm_head = torch.nn.Linear(width, VOCAB, bias=False)
            if tie:
                self.lm_head.weight = self.embed.weight
            self.config = types.SimpleNamespace(
                hidden_size=width, num_hidden_layers=layers, vocab_size=VOCAB, tie_word_embeddings=tie
            )

        def get_input_embeddings(self):
            return self.embed

        def get_output_embeddings(self):
            return self.lm_head

        def get_memory_footprint(self):
            return sum(p.numel() * p.element_size() for p in self.parameters())

        def forward(self, input_ids, attention_mask, logits_to_keep=0, use_cache=False, output_hidden_states=False):
            h = self.embed(input_ids) * attention_mask[..., None]
            states = [h]
            for block in self.blocks:
                h = torch.tanh(block(torch.cumsum(h, dim=1) / 50))  # each place sees only earlier places
                states.append(h)
            h = h * self.norm
            states[-1] = h  # as in transformers: the last entry is after the final norm
            keep = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
            return types.SimpleNamespace(
                logits=self.lm_head(h[:, keep, :]), hidden_states=tuple(states) if output_hidden_states else None
            )

    return TinyLayered


def made_up_listing(python_file=False):
    """Two small model files and their pins, as Hugging Face would list them."""
    contents = {"config.json": b'{"made_up": true}', "model.safetensors": b"made-up weights"}
    if python_file:
        contents["modeling_qwen.py"] = b"print('no')"
    siblings, pins = [], {}
    with tempfile.TemporaryDirectory() as name:
        for file, data in contents.items():
            Path(name, file).write_bytes(data)
            if file.endswith(".safetensors"):
                lfs = {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
                siblings.append(types.SimpleNamespace(rfilename=file, size=len(data), blob_id="x", lfs=lfs))
                pins[file] = {"size": len(data), "sha256": lfs["sha256"]}
            else:
                blob = rm.git_blob_sha1(Path(name, file))
                siblings.append(types.SimpleNamespace(rfilename=file, size=len(data), blob_id=blob, lfs=None))
                pins[file] = {"size": len(data), "git_sha1": blob}
    return contents, siblings, pins


@contextlib.contextmanager
def working_folder(path):
    """The notebook fingerprints its module files in its own folder; here that is decision_model/."""
    before = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(before)


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class FakeRunTests(unittest.TestCase):
    def run_cells(self, mode, nvml=None, fail_on=None, python_file=False, rows_2026=False, spent_before=None,
                  cap_check=None, leaky_proof=False):
        import torch

        torch.manual_seed(0)
        self.float32_loads, self.freed_before_4bit_load = [], []
        nb = b4.build(mode, ZA, ZB)
        cells = [cell(nb, "4 read the rows and define the recording"), cell(nb, "RESULTS = []"),
                 cell(nb, "6 gather the batch's metrics")]
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        table, _ = made_up_table(n_games=20)
        rows_paths, shas = {}, {}
        for condition in lr.CONDITIONS:
            rows = dr.make_rows(table, trial_plays=5, condition=condition)
            if rows_2026:
                rows.append(dict(rows[0], play_key="2026_01_XXX_YYY:1", game_id="2026_01_XXX_YYY"))
            rows_paths[condition] = str(folder / f"rows_2025_cond{condition}.jsonl")
            shas[condition] = dr.write_rows(rows, rows_paths[condition]) if not rows_2026 else "0" * 64
            if rows_2026:
                Path(rows_paths[condition]).write_text(dr.rows_text(rows))
        released, models, downloads = [], {}, []
        tokenizer = self.tokenizer = FakeTokenizer()
        Tiny = tiny_layered_class()
        contents, siblings, pins = made_up_listing(python_file)

        class Leaky(Tiny):
            """A made-up padding fault: each pad word piece in a prompt's row moves its scores by 0.05."""

            def forward(self, input_ids, attention_mask, **kwargs):
                out = super().forward(input_ids, attention_mask, **kwargs)
                pads = (attention_mask == 0).sum(dim=1).to(out.logits.dtype)
                out.logits = out.logits + 0.05 * pads[:, None, None]
                return out

        def fake_load(model_dir):
            size = next(k for k in lr.MODEL_ORDER if model_dir.endswith(lr.model_folder(k)))
            # Whether every float32 model is gone from memory when the 4-bit load starts.
            self.freed_before_4bit_load.append(all(ref() is None for _, ref in self.float32_loads))
            if size == fail_on:
                raise RuntimeError("made-up: CUDA out of memory")
            spec = TINY_MODELS[size]
            models[size] = Tiny(spec["layers"], spec["hidden"], tie=spec["ties_embeddings"] is not False)
            return models[size], tokenizer, ARCHITECTURE

        def fake_load_float32(model_dir):
            size = next(k for k in lr.MODEL_ORDER if model_dir.endswith(lr.model_folder(k)))
            spec = TINY_MODELS[size]
            model = (Leaky if leaky_proof else Tiny)(spec["layers"], spec["hidden"], tie=spec["ties_embeddings"] is not False)
            self.float32_loads.append((size, weakref.ref(model)))
            return model, tokenizer

        class HfApi:
            def model_info(self, repo, revision, files_metadata):
                assert files_metadata is True
                return types.SimpleNamespace(sha=revision, siblings=siblings,
                                             card_data=types.SimpleNamespace(license="apache-2.0"))

        def snapshot_download(repo, revision, local_dir, allow_patterns):
            downloads.append((repo, revision))
            Path(local_dir).mkdir(parents=True, exist_ok=True)
            for name in allow_patterns:
                Path(local_dir, name).write_bytes(contents[name])

        hub = types.ModuleType("huggingface_hub")
        hub.HfApi, hub.snapshot_download = HfApi, snapshot_download
        colab = types.ModuleType("google.colab")
        colab.drive = types.SimpleNamespace(flush_and_unmount=lambda: None)
        colab.runtime = types.SimpleNamespace(unassign=lambda: released.append(True))
        google = types.ModuleType("google")
        google.colab = colab
        now = time.time()
        out_dir = folder / "drive" / f"{mode}_run"
        namespace = run_settings(inputs_and_settings(mode), fake_nvidia_smi(L4))
        namespace.update({
            "ROWS_PATHS": rows_paths, "ROWS_SHA256": shas, "OUT_DIR": str(out_dir),
            "MODELS_ROOT": str(folder / "models"), "IDLE_SECONDS": 0, "START": now - 300,
            "PACKAGES": {}, "NOT_RECORDED": {}, "PINNED_FILES": {"4B": pins},
            "SAMPLER": FakeSampler(now), "ENERGY": {"counter": lr.EnergyCounter(nvml=nvml or FakeNvml(clock=time.time))},
            "br": br, "ob": ob, "rm": rm, "ur": ur, "lr": lr, "sys": sys, "time": time, "Path": Path,
            "subprocess": subprocess,
            "GUARD": sg.StopOnFailure(out_dir, release=lambda: released.append(True)),
            "drive": types.SimpleNamespace(flush_and_unmount=lambda: None),
            "start_tracker": lambda phase, name, run_dir, not_recorded: None,
            "stop_tracker": lambda tracker, phase, codecarbon, not_recorded: None,
        })
        if spent_before is not None:
            namespace["COMPUTE_UNITS_SPENT_BEFORE"] = spent_before
        if not nvml:
            self.assertTrue(namespace["ENERGY"]["counter"].available)
        smi = fake_nvidia_smi("CUDA Version: 12.8\n")
        error = None
        cuda = torch.cuda
        with swapped_modules({"huggingface_hub": hub, "google": google, "google.colab": colab}), \
                mock.patch.object(lr, "check_cap", cap_check or lr.check_cap), \
                mock.patch.dict(lr.MODELS, TINY_MODELS), mock.patch.object(ob, "load_model", fake_load), \
                mock.patch.object(lr, "load_float32", fake_load_float32), \
                mock.patch.object(cuda, "empty_cache", lambda: None), \
                mock.patch.object(cuda, "reset_peak_memory_stats", lambda: None), \
                mock.patch.object(cuda, "memory_allocated", lambda: 0), \
                mock.patch.object(cuda, "memory_reserved", lambda: 0), \
                mock.patch.object(cuda, "max_memory_allocated", lambda: 1), \
                mock.patch.object(cuda, "is_bf16_supported", lambda: True), \
                mock.patch("subprocess.run", smi), contextlib.redirect_stdout(io.StringIO()), \
                working_folder(ROOT / "decision_model"):
            try:
                for index, text in enumerate(cells):
                    exec(compile(text, f"step {4 + index}", "exec"), namespace)
            except Exception as caught:
                error = caught
        return out_dir, namespace, released, models, downloads, error

    def lines(self, path):
        return [json.loads(line) for line in Path(path).read_text().splitlines()]

    def check_model(self, out_dir, key, plays, latency, rows, proof=False, batch_size=8):
        import numpy as np

        spec = TINY_MODELS[key]
        run = out_dir / lr.model_folder(key)
        self.assertEqual(json.loads((run / "finished.json").read_text())["status"], "ok")
        download = json.loads((run / "download.json").read_text())
        self.assertEqual(set(download["files"]), {"config.json", "model.safetensors"})
        self.assertTrue(all(len(fact["sha256"]) == 64 for fact in download["files"].values()))
        self.assertEqual(download["revision"], lr.MODELS[key]["revision"])
        layers = list(lr.layers_to_record(spec["layers"]))
        self.assertEqual(len(layers), 8)
        calls = self.lines(run / "calls.jsonl")
        by_condition = {}
        for condition in lr.CONDITIONS:
            index = json.loads((run / f"cond{condition}" / "index.json").read_text())
            self.assertEqual(index["layers"], layers)
            self.assertEqual(index["plays"], plays)
            self.assertFalse(any(k.startswith("2026") for k in index["play_keys"]))
            for layer in layers:
                path = run / f"cond{condition}" / f"layer{layer:02d}.npy"
                array = np.load(path, allow_pickle=False)
                self.assertEqual((array.shape, array.dtype), ((plays, spec["hidden"]), np.float32))
                self.assertEqual(index["files"][str(layer)]["sha256"], rm.sha256_file(path))
            predictions = self.lines(run / f"cond{condition}" / "predictions_untrained.jsonl")
            self.assertEqual([p["play_key"] for p in predictions], index["play_keys"])
            names = {row["play_key"]: [o["name"] for o in row["options"]] for row in rows}
            for p in predictions:
                scorer.check_prediction(p, names[p["play_key"]])
            by_condition[condition] = index
            mine = [c for c in calls if c["condition"] == condition]
            recording = [c for c in mine if c["phase"] == "recording"]
            self.assertEqual(len(recording), -(-plays // batch_size))
            self.assertEqual(max(c["batch_size"] for c in recording), batch_size)
            self.assertEqual(sum(c["batch_size"] for c in recording), plays)
            self.assertEqual([k for c in recording for k in c["play_keys"]], index["play_keys"])
            self.assertEqual(len([c for c in mine if c["phase"] == "warm-up"]), min(5, latency))
            self.assertEqual(len([c for c in mine if c["phase"] == "latency"]), latency)
            for c in mine:
                self.assertGreaterEqual(c["word pieces with padding, total"], c["word pieces, total"])
                self.assertEqual(c["word pieces, total"], sum(c["word_pieces"]))
                self.assertLessEqual(c["start_unix"], c["end_unix"])
                for field in ("card_energy_mj_start", "card_energy_mj, counter", "card_energy_j, power trace",
                              "card_allocated_bytes, torch", "card_used_bytes, nvml", "co2_g, card", "co2 from"):
                    self.assertIn(field, c)
                self.assertAlmostEqual(c["compute_units"], c["seconds"] / 3600 * 2.73)  # the rate typed in the test
                self.assertAlmostEqual(c["usd"], c["compute_units"] * 0.10)
        self.assertEqual(by_condition["A"]["play_keys"], by_condition["B"]["play_keys"])
        metrics = json.loads((run / "metrics.json").read_text())
        self.assertEqual(set(metrics["phases"]), {
            "download", "idle", "load", "reading_check", "record_condA", "save_condA", "record_condB", "save_condB",
        } | ({"latency_condA", "latency_condB"} if latency else set()) | ({"proof_float32"} if proof else set()))
        self.assertEqual(metrics["setup"]["batch size"], batch_size)
        if proof:
            found = metrics["reading check"][lr.PROOF_RECORD]
            self.assertEqual(found, json.loads((run / "proof_float32.json").read_text()))
            self.assertEqual(found["plays"], 8)
            recorded_b = [c for c in calls if (c["condition"], c["phase"]) == ("B", "recording")]
            self.assertEqual(found["play_keys"], recorded_b[0]["play_keys"])  # the bfloat16 check's 8 plays
            self.assertLess(found[lr.BATCH], 1e-4)  # float32 on a tiny network: rounding alone
            self.assertLess(found[lr.KEPT], 1e-4)
            self.assertEqual(found["limits, logits"], {lr.KEPT: 0.01, lr.BATCH: 0.01})
            self.assertEqual(found["weights"], "float32")
            self.assertIn("card_allocated_bytes after freeing, torch", found)
            phase = metrics["phases"]["proof_float32"]  # its time, energy, units, USD and CO2, like every phase
            for field in ("seconds", "card_wh, counter", "card_wh, power trace", "compute_units", "usd", "co2_g, card"):
                self.assertIsNotNone(phase[field], field)
            self.assertAlmostEqual(phase["compute_units"], phase["seconds"] / 3600 * 2.73)
            self.assertLess(phase["end_unix"], metrics["phases"]["load"]["start_unix"] + 1e-6)
            self.assertGreater(phase["start_unix"], metrics["phases"]["idle"]["end_unix"] - 1e-6)
        else:
            self.assertNotIn(lr.PROOF_RECORD, metrics["reading check"])
            self.assertFalse((run / "proof_float32.json").exists())
        self.assertEqual(metrics["reading check"]["letter scores"]["limits, logits"], {lr.KEPT: 0.5, lr.BATCH: 1.0})
        whole = metrics["this model, all phases"]
        self.assertEqual(whole["co2 from"], "the counter")
        self.assertGreater(whole["card_wh, counter"], 0)
        self.assertIsNotNone(whole["co2_g, card"])
        self.assertIsNotNone(whole["co2_g per decision, card"])
        check = metrics["reading check"]["hidden numbers"]
        self.assertEqual(check["last layer against the output layer's input, largest difference"], 0.0)
        self.assertEqual(check["layers in the output"], spec["layers"])
        self.assertLess(max(check["in a batch against alone, largest difference by layer"].values()), 1e-5)
        self.assertLess(metrics["reading check"]["letter scores"]["in a batch against alone"], 1e-4)
        self.assertEqual(metrics["reading check"]["letter scores"]["plays"], 8)  # the check reads 8 plays in every run
        self.assertEqual(check["plays"], 8)
        self.assertEqual(metrics["loaded model"]["output layer is the input embedding"], spec["ties_embeddings"] is not False)
        label = "one at a time" if batch_size == 1 else f"batches of {batch_size}"
        for condition in lr.CONDITIONS:
            block = metrics["by condition"][condition]
            self.assertEqual(block[f"recording, {label}"]["plays"], plays)
            self.assertEqual(set(block[lr.PER_DECISION]), {label, "one at a time"})
            self.assertGreater(block["recording, cost and co2"]["usd per 1,000 decisions"], 0)
            self.assertGreater(block["recording, cost and co2"]["usd per million input tokens"], 0)
        self.assertEqual(metrics["output tokens"], 0)
        self.assertFalse((out_dir.parent.parent / "models" / lr.model_folder(key)).exists())  # removed after use
        return metrics

    def test_a_trial_records_three_models_in_both_conditions(self):
        out_dir, namespace, released, models, downloads, error = self.run_cells("trial")
        self.assertIsNone(error)
        self.assertEqual(released, [])
        self.assertEqual(namespace["PLAYS"]["plays per model and condition"], 55)  # 50 training plays and 5 trial plays
        self.assertEqual((namespace["PLAYS"]["training plays"], namespace["PLAYS"]["held-out plays"]), (50, 5))
        rows = ur.read_rows(namespace["ROWS_PATHS"]["B"])
        for key in lr.MODEL_ORDER:
            metrics = self.check_model(out_dir, key, plays=55, latency=5, rows=rows, proof=key == lr.PROOF_MODEL)
            self.assertTrue(metrics["energy counter"]["available"])
            self.assertNotIn("card energy, NVML counter", metrics["not_recorded"])
        self.assertEqual(downloads, [(lr.MODELS[k]["repo"], lr.MODELS[k]["revision"]) for k in lr.MODEL_ORDER])
        # One float32 model, the 0.8B's, gone from memory before any 4-bit load.
        self.assertEqual([size for size, _ in self.float32_loads], ["0.8B"])
        self.assertEqual(self.freed_before_4bit_load, [True, True, True])
        self.assertEqual(json.loads((out_dir / "finished.json").read_text())["status"], "ok")
        batch = json.loads((out_dir / "batch_metrics.json").read_text())
        self.assertEqual([m["model"] for m in batch["models"]], list(lr.MODEL_ORDER))
        self.assertLess(batch["models"][0][f"32-bit proof reading, {lr.BATCH}"], 1e-4)
        self.assertNotIn(f"32-bit proof reading, {lr.BATCH}", batch["models"][1])
        first = batch["models"][0]
        self.assertGreater(first["32-bit proof reading, seconds"], 0)
        self.assertAlmostEqual(first["32-bit proof reading, compute_units"], first["32-bit proof reading, seconds"] / 3600 * 2.73)
        self.assertIn("32-bit proof reading, usd", first)
        self.assertGreater(batch["cost"]["usd_run"], 0)
        versions = json.loads((out_dir / "versions.json").read_text())
        self.assertEqual(set(versions["modules, SHA-256"]), set(b4.MODULES))
        trace = (out_dir / "power_trace.csv").read_text().splitlines()
        self.assertEqual(trace[0].split(","), list(lr.TRACE_FIELDS))
        self.assertEqual(len(trace) - 1, len(namespace["SAMPLER"].samples))

    def test_the_saved_numbers_are_each_play_read_alone(self):
        import numpy as np
        import torch

        out_dir, namespace, _, models, _, error = self.run_cells("trial")
        self.assertIsNone(error)
        model, layers = models["4B"], lr.layers_to_record(TINY_MODELS["4B"]["layers"])
        folder = out_dir / "qwen3.5-4b" / "condA"
        index = json.loads((folder / "index.json").read_text())
        example = namespace["EXAMPLES"]["A"][3]
        self.assertEqual(index["play_keys"][3], example["play_key"])
        ids = ob.encode(self.tokenizer, [example])[0]  # the run's tokenizer, which numbered every word
        self.assertEqual(index["word_pieces"][3], len(ids))
        with torch.no_grad():
            _, alone, _ = lr.read_layers(model, [ids], 0, [1, 2, 3], layers)
        for layer in layers:
            saved = np.load(folder / f"layer{layer:02d}.npy")
            self.assertTrue(np.allclose(saved[3], alone[layer][0].numpy(), atol=1e-5), layer)

    def test_a_full_run_reads_every_play(self):
        out_dir, namespace, _, _, _, error = self.run_cells("full")
        self.assertIsNone(error)
        rows = ur.read_rows(namespace["ROWS_PATHS"]["A"])
        heldout = sum(row["split"] == "heldout" for row in rows)
        for key in lr.MODEL_ORDER:
            self.check_model(out_dir, key, plays=len(rows), latency=heldout, rows=rows)
        self.assertEqual(self.float32_loads, [])  # the full run makes no 32-bit proof reading

    def test_a_held_out_alone_run_reads_each_held_out_play_alone(self):
        import numpy as np
        import torch

        seen = []
        real = lr.check_cap

        def spy(*args, **kwargs):
            seen.append(kwargs)
            return real(*args, **kwargs)

        out_dir, namespace, released, models, downloads, error = self.run_cells(
            b4.HELDOUT_ALONE, spent_before=5.63, cap_check=spy)
        self.assertIsNone(error)
        self.assertEqual(released, [])  # the last cell, not run here, releases the runtime after a good run
        rows = ur.read_rows(namespace["ROWS_PATHS"]["B"])
        heldout = [row["play_key"] for row in rows if row["split"] == "heldout"]
        self.assertGreater(len(heldout), 8)
        self.assertEqual(namespace["PLAYS"]["plays per model and condition"], len(heldout))
        self.assertEqual((namespace["PLAYS"]["training plays"], namespace["PLAYS"]["plays per forward pass"]), (0, 1))
        for key in lr.MODEL_ORDER:
            self.check_model(out_dir, key, plays=len(heldout), latency=0, rows=rows, batch_size=1)
            for condition in lr.CONDITIONS:
                index = json.loads((out_dir / lr.model_folder(key) / f"cond{condition}" / "index.json").read_text())
                self.assertEqual(index["play_keys"], heldout)  # every held-out play, in file order
                self.assertEqual(set(index["splits"]), {"heldout"})
        self.assertEqual(downloads, [(lr.MODELS[k]["repo"], lr.MODELS[k]["revision"]) for k in lr.MODEL_ORDER])
        self.assertEqual(self.float32_loads, [])  # no 32-bit proof reading
        # The reading check's prompt is the first held-out play's, as in batch 3's check.
        metrics = json.loads((out_dir / "qwen3.5-4b" / "metrics.json").read_text())
        first = namespace["EXAMPLES"]["B"][0]
        self.assertEqual(first["play_key"], heldout[0])
        self.assertEqual(metrics["reading check"]["prompt, first held-out play"]["B"], ob.prompt_text(self.tokenizer, first))
        # The cap: once as the recording is defined, then before every phase and every call, with
        # the 5.63 units spent before.
        phases = sum(len(json.loads((out_dir / lr.model_folder(k) / "metrics.json").read_text())["phases"])
                     for k in lr.MODEL_ORDER)
        calls = sum(len(self.lines(out_dir / lr.model_folder(k) / "calls.jsonl")) for k in lr.MODEL_ORDER)
        self.assertEqual(calls, 3 * 2 * len(heldout))  # one call per play, model and condition
        self.assertEqual(len(seen), 1 + phases + calls)
        self.assertTrue(all(k == {"spent_before": 5.63, "cap": 9.0} for k in seen))
        self.assertEqual(json.loads((out_dir / "finished.json").read_text())["status"], "ok")
        batch = json.loads((out_dir / "batch_metrics.json").read_text())
        self.assertEqual(batch["mode"], b4.HELDOUT_ALONE)
        self.assertIn("Condition B, seconds per play, one at a time", batch["models"][1])
        self.assertNotIn("Condition B, seconds per play, batches of 8", batch["models"][1])
        # Each saved row is that play read alone by the same reading, to the last bit.
        model, layers = models["4B"], lr.layers_to_record(TINY_MODELS["4B"]["layers"])
        folder = out_dir / "qwen3.5-4b" / "condA"
        ids = ob.encode(self.tokenizer, namespace["EXAMPLES"]["A"])
        with torch.no_grad():
            alone = [lr.read_layers(model, [one], 0, [1, 2, 3], layers)[1] for one in ids]
        for layer in layers:
            saved = np.load(folder / f"layer{layer:02d}.npy")
            self.assertTrue(np.array_equal(saved, torch.cat([one[layer] for one in alone]).numpy()), layer)

    def test_a_padding_fault_in_the_proof_reading_stops_the_run_before_any_4_bit_load(self):
        out_dir, _, released, models, downloads, error = self.run_cells("trial", leaky_proof=True)
        self.assertRegex(str(error), r"^32-bit proof reading failed: in a batch against alone differ by \d+\.\d+ "
                                     r"logits, above the limit of 0\.01\. The whole record: \{")
        self.assertIn('"largest letter score, in the batch"', str(error))  # every figure kept for the diagnosis
        record = json.loads((out_dir / "finished.json").read_text())
        self.assertEqual((record["status"], record["step"]), ("failed", "5 record qwen3.5-0.8b"))
        self.assertIn("32-bit proof reading failed", record["error"])
        self.assertEqual(downloads, [(lr.MODELS["0.8B"]["repo"], lr.MODELS["0.8B"]["revision"])])
        self.assertEqual((models, self.freed_before_4bit_load), ({}, []))  # no 4-bit load
        self.assertFalse((out_dir / "qwen3.5-0.8b" / "proof_float32.json").exists())
        self.assertFalse((out_dir / "qwen3.5-0.8b" / "finished.json").exists())
        self.assertEqual(released, [True])

    def test_without_the_energy_counter_the_run_uses_the_power_trace(self):
        out_dir, _, released, _, _, error = self.run_cells("trial", nvml=FakeNvml(fail_init=True))
        self.assertIsNone(error)
        self.assertEqual(released, [])
        metrics = json.loads((out_dir / "qwen3.5-9b" / "metrics.json").read_text())
        self.assertFalse(metrics["energy counter"]["available"])
        self.assertIn("NVML Shared Library Not Found", metrics["not_recorded"]["card energy, NVML counter"])
        self.assertEqual(metrics["by condition"]["B"][lr.PER_DECISION]["batches of 8"]["card_j, method"], "power trace")
        self.assertEqual(metrics["this model, all phases"]["co2 from"], "the power trace")
        calls = self.lines(out_dir / "qwen3.5-9b" / "calls.jsonl")
        self.assertTrue(all(c["card_energy_mj, counter"] is None for c in calls))
        self.assertTrue(all(c["card_energy_j, power trace"] is not None for c in calls))

    def test_a_model_that_fails_to_load_stops_the_batch_and_keeps_the_others(self):
        out_dir, _, released, _, _, error = self.run_cells("trial", fail_on="9B")
        self.assertIn("out of memory", str(error))
        record = json.loads((out_dir / "finished.json").read_text())
        self.assertEqual((record["status"], record["step"]), ("failed", "5 record qwen3.5-9b"))
        for key in ("0.8B", "4B"):
            self.assertEqual(json.loads((out_dir / lr.model_folder(key) / "finished.json").read_text())["status"], "ok")
        self.assertFalse((out_dir / "qwen3.5-9b" / "finished.json").exists())
        self.assertFalse((out_dir / "batch_metrics.json").exists())
        self.assertEqual(released, [True])

    def test_a_python_file_in_the_listing_stops_the_download(self):
        out_dir, _, released, _, downloads, error = self.run_cells("trial", python_file=True)
        self.assertIn("refused: modeling_qwen.py is a Python file", str(error))
        self.assertEqual(downloads, [])
        self.assertEqual(json.loads((out_dir / "finished.json").read_text())["step"], "5 record qwen3.5-0.8b")
        self.assertEqual(released, [True])

    def test_a_2026_play_stops_the_run_before_any_model(self):
        out_dir, _, _, _, downloads, error = self.run_cells("trial", rows_2026=True)
        self.assertIn("2026", str(error))
        self.assertEqual(downloads, [])
        self.assertEqual(json.loads((out_dir / "finished.json").read_text())["step"], "4 read the rows and define the recording")

    def test_the_cap_is_checked_before_every_phase_and_every_call(self):
        seen = []
        real = lr.check_cap

        def spy(*args, **kwargs):
            seen.append(kwargs)
            return real(*args, **kwargs)

        out_dir, _, released, _, _, error = self.run_cells("trial", cap_check=spy)
        self.assertIsNone(error)
        self.assertEqual(released, [])
        phases = sum(len(json.loads((out_dir / lr.model_folder(k) / "metrics.json").read_text())["phases"])
                     for k in lr.MODEL_ORDER)
        calls = sum(len(self.lines(out_dir / lr.model_folder(k) / "calls.jsonl")) for k in lr.MODEL_ORDER)
        self.assertEqual(len(seen), 1 + phases + calls)  # once as the recording is defined, then every phase and call
        self.assertTrue(all(k == {"spent_before": 0.0, "cap": 9.0} for k in seen))

    def test_a_batch_already_at_its_cap_stops_before_any_model(self):
        # 300 seconds at 2.73 units an hour is 0.23 units; with 8.9 spent before, the batch is past 9.
        out_dir, _, released, _, downloads, error = self.run_cells("trial", spent_before=8.9)
        self.assertIn("cap of 9", str(error))
        self.assertEqual(downloads, [])
        record = json.loads((out_dir / "finished.json").read_text())
        self.assertEqual((record["status"], record["step"]), ("failed", "4 read the rows and define the recording"))
        self.assertEqual(released, [True])

    def test_reaching_the_cap_mid_model_stops_the_run_and_releases_the_runtime(self):
        seen = []

        def cap_at_the_twentieth_check(*args, **kwargs):
            seen.append(1)
            if len(seen) == 20:
                raise RuntimeError("made-up: the batch reaches its cap of 9")
            return 1.0

        out_dir, _, released, _, downloads, error = self.run_cells("trial", cap_check=cap_at_the_twentieth_check)
        self.assertIn("cap of 9", str(error))
        self.assertEqual(len(seen), 20)
        self.assertEqual(downloads, [(lr.MODELS["0.8B"]["repo"], lr.MODELS["0.8B"]["revision"])])
        record = json.loads((out_dir / "finished.json").read_text())
        self.assertEqual((record["status"], record["step"]), ("failed", "5 record qwen3.5-0.8b"))
        self.assertFalse((out_dir / "qwen3.5-0.8b" / "finished.json").exists())
        self.assertEqual(released, [True])


class CommandLineTests(unittest.TestCase):
    def test_it_writes_both_notebooks_and_refuses_a_bad_fingerprint(self):
        script = str(ROOT / "decision_model" / "build_notebook_batch4.py")
        with tempfile.TemporaryDirectory() as name:
            ok = subprocess.run([sys.executable, "-I", script, "--rows-sha256-a", "AB" * 32, "--rows-sha256-b", "CD" * 32,
                                 "--out", name], capture_output=True, text=True)
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertEqual(sorted(p.name for p in Path(name).iterdir()),
                             [b4.notebook_name("full"), b4.notebook_name("trial")])
        with tempfile.TemporaryDirectory() as name:
            bad = subprocess.run([sys.executable, "-I", script, "--rows-sha256-a", "1234", "--rows-sha256-b", "CD" * 32,
                                  "--out", name], capture_output=True, text=True)
            self.assertNotEqual(bad.returncode, 0)

    def test_the_units_spent_before_go_into_both_notebooks_and_must_be_under_the_cap(self):
        script = str(ROOT / "decision_model" / "build_notebook_batch4.py")
        shas = ["--rows-sha256-a", "AB" * 32, "--rows-sha256-b", "CD" * 32]
        with tempfile.TemporaryDirectory() as name:
            ok = subprocess.run([sys.executable, "-I", script, *shas, "--units-spent-before", "0.62", "--out", name],
                                capture_output=True, text=True)
            self.assertEqual(ok.returncode, 0, ok.stderr)
            for mode in b4.DEFAULT_MODES:
                self.assertIn("COMPUTE_UNITS_SPENT_BEFORE = 0.62", (Path(name) / b4.notebook_name(mode)).read_text())
        with tempfile.TemporaryDirectory() as name:
            bad = subprocess.run([sys.executable, "-I", script, *shas, "--units-spent-before", "9", "--out", name],
                                 capture_output=True, text=True)
            self.assertNotEqual(bad.returncode, 0)
            self.assertEqual(list(Path(name).iterdir()), [])

    def test_a_named_mode_writes_that_notebook_alone(self):
        # The held-out-alone notebook carries 5.63 units spent before; the trial and full notebooks,
        # which carry 4.2, stay as they are.
        script = str(ROOT / "decision_model" / "build_notebook_batch4.py")
        shas = ["--rows-sha256-a", "AB" * 32, "--rows-sha256-b", "CD" * 32]
        with tempfile.TemporaryDirectory() as name:
            ok = subprocess.run([sys.executable, "-I", script, *shas, "--units-spent-before", "5.63",
                                 "--mode", "heldout_alone", "--out", name], capture_output=True, text=True)
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertEqual([p.name for p in Path(name).iterdir()], [b4.notebook_name(b4.HELDOUT_ALONE)])
            saved = (Path(name) / b4.notebook_name(b4.HELDOUT_ALONE)).read_text()
            self.assertEqual(saved, bn.text_of(b4.build(b4.HELDOUT_ALONE, "ab" * 32, "cd" * 32, 5.63)))
        for bad_args in (["--mode", "test"], ["--mode", "heldout_alone"]):  # an unknown mode; no units spent before
            with tempfile.TemporaryDirectory() as name:
                bad = subprocess.run([sys.executable, "-I", script, *shas, *bad_args, "--out", name],
                                     capture_output=True, text=True)
                self.assertNotEqual(bad.returncode, 0, bad_args)
                self.assertEqual(list(Path(name).iterdir()), [], bad_args)
        self.assertIn("--mode heldout_alone needs --units-spent-before", bad.stderr)

    def test_the_units_spent_so_far_reach_the_trial_notebook(self):
        script = str(ROOT / "decision_model" / "build_notebook_batch4.py")
        shas = ["--rows-sha256-a", "AB" * 32, "--rows-sha256-b", "CD" * 32]
        with tempfile.TemporaryDirectory() as name:
            ok = subprocess.run([sys.executable, "-I", script, *shas, "--units-spent-before", "4.20", "--out", name],
                                capture_output=True, text=True)
            self.assertEqual(ok.returncode, 0, ok.stderr)
            nb = json.loads((Path(name) / b4.notebook_name("trial")).read_text())
        self.assertIn("COMPUTE_UNITS_SPENT_BEFORE = 4.2\n", cell(nb, "MODE = "))
        self.assertIn("the units the batch spent before this run (4.2)", sources(nb, "markdown")[0])
        self.assertIn("The batch's cap is 9 compute units.", sources(nb, "markdown")[0])
        self.assertIn("spent_before=COMPUTE_UNITS_SPENT_BEFORE", cell(nb, "def within_cap"))
        # Run the trial's settings: 4.80 of the 9 units are left before it starts.
        namespace = run_settings(sources(nb)[0].replace("CU_PER_HOUR = 0.0", "CU_PER_HOUR = 2.73", 1) + "\n"
                                 + cell(nb, "MODE = ") + "\n" + cell(nb, "PINNED_VERSIONS = "), fake_nvidia_smi(L4))
        self.assertEqual(namespace["COMPUTE_UNITS_SPENT_BEFORE"], 4.2)
        self.assertAlmostEqual(namespace["COMPUTE_UNIT_CAP"] - namespace["COMPUTE_UNITS_SPENT_BEFORE"], 4.80)


if __name__ == "__main__":
    unittest.main()
