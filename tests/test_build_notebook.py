"""Tests for the decision-model notebook builder. They build the notebooks and run no model.

    uvx --offline --with pandas --with numpy --with matplotlib python -I -m unittest discover -s tests
"""

import contextlib
import io
import json
import re
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from decision_model import build_notebook as bn  # noqa: E402

ZEROS = bn.PLACEHOLDER_SHA256
STEPS = [
    "2 mount Drive and check the rows file",
    "3 install the pinned packages",
    "4 download, check and load the model",
    "5 turn our rows into Unsloth's rows",
    "6 train",
    "7 calibrate on the held-out plays",
    "8 score the held-out plays in every order",
    "9 gather the metrics",
    "10 write the results",
]


def sources(notebook, kind="code"):
    return ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == kind]


def settings_of(notebook):
    return sources(notebook)[0]


def fake_nvidia_smi(stdout=None, missing=False):
    def run(command, *args, **kwargs):
        if missing:
            raise FileNotFoundError("nvidia-smi")
        return subprocess.CompletedProcess(command, 0, stdout=stdout, stderr="")

    return run


def run_settings(text, smi):
    namespace = {}
    with mock.patch("subprocess.run", smi), contextlib.redirect_stdout(io.StringIO()):
        exec(compile(text, "settings", "exec"), namespace)
    return namespace


class BuiltNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notebooks = {mode: bn.build(mode, ZEROS) for mode in bn.MODES}
        cls.texts = {mode: bn.text_of(nb) for mode, nb in cls.notebooks.items()}

    def test_valid_json_notebooks(self):
        for mode, text in self.texts.items():
            nb = json.loads(text)
            self.assertEqual(nb["nbformat"], 4)
            for cell in nb["cells"]:
                self.assertIn(cell["cell_type"], ("markdown", "code"))
                self.assertIsInstance(cell["source"], list)
            self.assertIn(f'MODE = "{mode}"', settings_of(nb))
            self.assertIn(f'ROWS_SHA256 = "{ZEROS}"', settings_of(nb))
            self.assertNotIn("__MODE__", text)
            self.assertNotIn("__ROWS_SHA256__", text)

    def test_every_code_cell_is_valid_python(self):
        for nb in self.notebooks.values():
            for index, text in enumerate(sources(nb)):
                if text.startswith("%%writefile"):
                    text = text.split("\n", 1)[1]
                compile(text, f"cell {index}", "exec")

    def test_the_module_cells_carry_the_modules_word_for_word(self):
        cells = sources(self.notebooks["trial"])
        for name in bn.MODULES:
            expected = f"%%writefile {name}\n" + (ROOT / "decision_model" / name).read_text()
            self.assertIn(expected, cells)

    def test_the_pins_are_present(self):
        text = self.texts["full"]
        pins = sources(self.notebooks["full"])[1]
        for value in (bn.UNSLOTH_COMMIT, bn.UNSLOTH_ZOO_COMMIT, bn.MODEL_REVISION, bn.MODEL_REPO):
            self.assertIn(f'"{value}"', pins)
        self.assertIn('"torch": "2.8.0"', pins)
        self.assertIn('"transformers": "5.2.0"', pins)
        self.assertIn('"trl": "0.22.2"', pins)
        self.assertIn('"codecarbon": "3.3.3"', pins)
        for name, pin in bn.MODEL_FILES.items():
            self.assertIn(json.dumps(name), pins)
            self.assertIn(pin.get("sha256") or pin["git_sha1"], pins)
        self.assertEqual(len(bn.MODEL_FILES), 17)
        self.assertFalse(any(name.endswith(".py") for name in bn.MODEL_FILES))
        # The install takes Unsloth from the pinned commits and checks them afterwards.
        self.assertIn("git+https://github.com/unslothai/unsloth@{UNSLOTH_COMMIT}", text)
        self.assertIn("git+https://github.com/unslothai/unsloth-zoo@{UNSLOTH_ZOO_COMMIT}", text)
        self.assertIn("rm.check_versions(PACKAGES, PINNED_VERSIONS)", text)
        self.assertIn("rm.check_model_files(MODEL_DIR, MODEL_FILES)", text)
        self.assertIn("revision=MODEL_REVISION", text)

    def test_steps_two_to_ten_are_guarded_in_order(self):
        cells = sources(self.notebooks["trial"])
        guarded = [c for c in cells if "with GUARD.step(" in c]
        self.assertEqual(len(guarded), len(STEPS))
        for cell, step in zip(guarded, STEPS):
            self.assertIn(f"with GUARD.step({step!r}):", cell)
            body = cell.split(f"with GUARD.step({step!r}):\n", 1)[1]
            body = body.split("\n\ndrive.flush_and_unmount()")[0]  # the last cell unmounts after its block
            for line in body.split("\n"):
                self.assertTrue(line == "" or line.startswith("    "), f"{step}: {line!r} is outside the guard")
            self.assertNotRegex(body, r"(?m)^\s*[!%]", f"{step}: a shell or magic line would not run inside the guard")

    def test_finished_json_is_written_last(self):
        write = [c for c in sources(self.notebooks["full"]) if "GUARD.step('10 write the results')" in c][0]
        last_write = max(write.index(f'"{name}"') for name in ("predictions.jsonl", "metrics.json", "train_log.csv", "versions.json"))
        self.assertGreater(write.index("GUARD.finish_ok()"), last_write)
        self.assertGreater(write.index("drive.flush_and_unmount()"), write.index("GUARD.finish_ok()"))

    def test_codecarbon_tracks_training_and_scoring_apart_offline(self):
        for nb in self.notebooks.values():
            code = "\n".join(sources(nb))
            self.assertIn("OfflineEmissionsTracker(", code)
            self.assertIn('country_iso_code="USA"', code)
            self.assertNotIn("TRACKER", code)  # the one whole-run tracker is gone
            train = [c for c in sources(nb) if "trainer.train()" in c][0]
            self.assertLess(train.index('start_tracker("training")'), train.index("trainer.train()"))
            self.assertGreater(train.index('stop_tracker(tracker, "training")'), train.index("TRAIN_END = time.time()"))
            score = [c for c in sources(nb) if "PREDICT_START = time.time()" in c][0]
            self.assertLess(score.index('start_tracker("scoring")'), score.index("PREDICT_START = time.time()"))
            self.assertGreater(score.index('stop_tracker(tracker, "scoring")'), score.index("PREDICT_END = time.time()"))
            self.assertIn("codecarbon=CODECARBON", code)

    def test_the_full_run_saves_the_trained_model_before_finishing(self):
        write = [c for c in sources(self.notebooks["full"]) if "GUARD.step('10 write the results')" in c][0]
        save = write.index('model.save_pretrained(str(out / "model"))')
        self.assertGreater(save, write.index('if MODE == "full":'))
        self.assertGreater(write.index("GUARD.finish_ok()"), save)

    def test_the_last_cell_releases_the_runtime_after_the_balance_note(self):
        for nb in self.notebooks.values():
            self.assertEqual(nb["cells"][-1]["cell_type"], "code")
            self.assertIn("runtime.unassign()", "".join(nb["cells"][-1]["source"]))
            self.assertEqual(nb["cells"][-2]["cell_type"], "markdown")
            self.assertIn("compute-unit balance", "".join(nb["cells"][-2]["source"]))

    def test_trial_and_full_differ_only_where_they_should(self):
        trial, full = self.notebooks["trial"], self.notebooks["full"]
        self.assertEqual(sources(trial)[1:], sources(full)[1:])  # one code path, switched by MODE
        self.assertIn("20 steps", sources(trial, "markdown")[0])
        self.assertIn("calibrates", sources(full, "markdown")[0])

    # Bracketed letters keep these patterns from matching themselves in tools/precheck.py.
    HOME_PATTERNS = (r"/ho[m]e/", r"/Use[r]s/", r"~/", r"[A-Za-z]:\\\\Use[r]s")

    def test_no_home_directory_path_or_shell_magic(self):
        for text in self.texts.values():
            for pattern in self.HOME_PATTERNS:
                self.assertIsNone(re.search(pattern, text, re.IGNORECASE), pattern)
            self.assertNotIn('"!', text)  # shell lines ignore failures; the notebook uses subprocess
        for name in ("build_notebook.py", "unsloth_rows.py", "run_metrics.py", "UNSLOTH_NOTES.md"):
            text = (ROOT / "decision_model" / name).read_text()
            for pattern in self.HOME_PATTERNS:
                self.assertIsNone(re.search(pattern, text, re.IGNORECASE), f"{name}: {pattern}")


class SettingsCellTests(unittest.TestCase):
    L4 = "NVIDIA L4, 550.54.15, 23034 MiB\n"

    def settings(self, rate=None):
        text = settings_of(bn.build("trial", ZEROS))
        if rate is not None:
            text = text.replace("CU_PER_HOUR = None", f"CU_PER_HOUR = {rate}", 1)
        return text

    def test_the_run_stops_until_the_rate_is_typed(self):
        with self.assertRaisesRegex(ValueError, "CU_PER_HOUR"):
            run_settings(self.settings(), fake_nvidia_smi(self.L4))
        namespace = run_settings(self.settings(rate=1.71), fake_nvidia_smi(self.L4))
        self.assertEqual(namespace["CARD_NAME"], "NVIDIA L4")
        self.assertEqual(namespace["USD_PER_CU"], 0.10)
        self.assertTrue(namespace["OUT_DIR"].startswith(namespace["OUT_ROOT"] + "/trial_"))
        self.assertTrue(namespace["OUT_DIR"].endswith("UTC"))

    def test_a_t4_stops_the_run_even_with_a_rate(self):
        with self.assertRaisesRegex(RuntimeError, "T4 lacks bfloat16"):
            run_settings(self.settings(rate=1.2), fake_nvidia_smi("Tesla T4, 550.54.15, 15360 MiB\n"))

    def test_another_card_or_no_card_stops_the_run(self):
        with self.assertRaisesRegex(RuntimeError, "not an L4"):
            run_settings(self.settings(rate=5), fake_nvidia_smi("NVIDIA A100-SXM4-40GB, 550.54.15, 40960 MiB\n"))
        with self.assertRaisesRegex(RuntimeError, "No GPU card"):
            run_settings(self.settings(rate=1.71), fake_nvidia_smi(missing=True))


class FailurePathTests(unittest.TestCase):
    def test_a_failure_in_step_two_writes_finished_json(self):
        """Runs the built notebook's step-2 cell with a Drive that cannot mount."""
        cell = [c for c in sources(bn.build("trial", ZEROS)) if "with GUARD.step('2 mount" in c][0]

        def refuse(*args, **kwargs):
            raise OSError("made-up: Drive cannot mount here")

        colab = types.ModuleType("google.colab")
        colab.drive = types.SimpleNamespace(mount=refuse, flush_and_unmount=lambda: None)
        colab.runtime = types.SimpleNamespace(unassign=lambda: self.fail("must not release without Drive"))
        google = types.ModuleType("google")
        google.colab = colab
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            namespace = {
                "OUT_DIR": str(folder / "drive" / "run"),
                "FALLBACK_DIR": str(folder / "local"),
                "RELEASE_RUNTIME_ON_FAILURE": True,
                "ROWS_PATH": str(folder / "rows.jsonl"),
                "ROWS_SHA256": ZEROS,
            }
            modules = {"google": google, "google.colab": colab}
            with mock.patch.dict(sys.modules, modules), mock.patch.object(
                sys, "path", [str(ROOT / "decision_model")] + sys.path
            ), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(OSError, "cannot mount"):
                    exec(compile(cell, "step 2", "exec"), namespace)
            record = json.loads((folder / "local" / "finished.json").read_text())
            self.assertEqual(record["status"], "failed")
            self.assertEqual(record["step"], "2 mount Drive and check the rows file")
            self.assertIn("Drive cannot mount here", record["error"])


class CommittedNotebookTests(unittest.TestCase):
    def test_the_committed_notebooks_match_the_builder(self):
        for mode in bn.MODES:
            path = bn.DEFAULT_OUT / bn.notebook_name(mode)
            saved = path.read_text()
            sha = re.search(r'ROWS_SHA256 = \\"([0-9a-f]{64})\\"', saved).group(1)
            self.assertEqual(saved, bn.text_of(bn.build(mode, sha)), "run decision_model/build_notebook.py")


class CommandLineTests(unittest.TestCase):
    def run_builder(self, *args):
        return subprocess.run(
            [sys.executable, "-I", str(ROOT / "decision_model" / "build_notebook.py"), *args],
            capture_output=True,
            text=True,
        )

    def test_it_writes_both_notebooks(self):
        with tempfile.TemporaryDirectory() as name:
            result = self.run_builder("--rows-sha256", "AB" * 32, "--out", name)
            self.assertEqual(result.returncode, 0, result.stderr)
            for mode in bn.MODES:
                nb = json.loads((Path(name) / bn.notebook_name(mode)).read_text())
                self.assertIn('ROWS_SHA256 = "' + "ab" * 32 + '"', settings_of(nb))

    def test_it_refuses_a_bad_fingerprint(self):
        with tempfile.TemporaryDirectory() as name:
            result = self.run_builder("--rows-sha256", "1234", "--out", name)
            self.assertEqual(result.returncode, 2)
            self.assertIn("64 hexadecimal", result.stderr)
            self.assertEqual(list(Path(name).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
