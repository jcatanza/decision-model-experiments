"""Tests for batch 3's notebook builder. They run no model.

    uvx --offline --with pandas --with numpy --with matplotlib --with torch python -I -m unittest discover -s tests

FakeRunTests runs the notebook's own run cells (steps 5 to 7) on made-up rows, with real torch, a
tiny made-up network in place of Qwen3.5-4B, a made-up tokenizer and a fake Colab, so a wrong name
or a broken hand-off between the cells shows up here rather than on a paid card. They skip when
torch is missing.
"""

import contextlib
import importlib.util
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
from decision_model import build_notebook_batch3 as b3  # noqa: E402
from decision_model import own_build as ob  # noqa: E402
from decision_model import rows as dr  # noqa: E402
from decision_model import run_metrics as rm  # noqa: E402
from decision_model import scorer  # noqa: E402
from decision_model import unsloth_rows as ur  # noqa: E402
from test_build_notebook import fake_nvidia_smi, run_settings, sources  # noqa: E402
from test_rows import made_up_table  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None
ZB = "b" * 64
ARCHITECTURE = "Qwen3_5ForConditionalGeneration"  # the class the real config names


def cell(notebook, marker):
    found = [c for c in sources(notebook) if marker in c]
    if len(found) != 1:
        raise AssertionError(f"{len(found)} cells hold {marker!r}")
    return found[0]


class BuiltNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notebooks = {mode: b3.build(mode, ZB) for mode in b3.MODES}
        cls.texts = {mode: bn.text_of(nb) for mode, nb in cls.notebooks.items()}

    def test_every_code_cell_is_valid_python(self):
        for nb in self.notebooks.values():
            for index, text in enumerate(sources(nb)):
                if text.startswith("%%writefile"):
                    text = text.split("\n", 1)[1]
                compile(text, f"cell {index}", "exec")

    def test_settings_name_the_runs_and_the_rows_file(self):
        for mode, nb in self.notebooks.items():
            settings = cell(nb, "MODE = ")
            self.assertIn(f'MODE = "{mode}"', settings)
            self.assertIn(f"RUNS = {[list(run) for run in ob.RUNS[mode]]!r}", settings)
            self.assertNotIn("null", settings)
            self.assertIn(f'ROWS_SHA256 = "{ZB}"', settings)
            self.assertIn("batch3/rows_2025_condB.jsonl", settings)
            self.assertNotIn("batch1", settings)
            self.assertNotIn("batch2", settings)
            self.assertNotRegex(settings, r"(?m)^SEED = ")
            self.assertIn("TRIAL_STEPS = 10", settings)
            self.assertIn("TRIAL_HEAD_TRAIN_PLAYS = 200", settings)
            for placeholder in ("__MODE__", "__RUNS__", "__ROWS_SHA256__", "__TITLE__", "__WHAT__"):
                self.assertNotIn(placeholder, self.texts[mode])

    def test_the_module_cells_carry_the_modules_word_for_word(self):
        cells = sources(self.notebooks["full"])
        for name in b3.MODULES:
            self.assertIn(f"%%writefile {name}\n" + (ROOT / "decision_model" / name).read_text(), cells)

    def test_no_unsloth_code_and_every_package_pinned(self):
        code = "\n".join(c for c in sources(self.notebooks["full"]) if not c.startswith("%%writefile"))
        self.assertNotRegex(code, r"(?m)^\s*(from|import) unsloth(?!_rows)\b")
        self.assertNotIn("github.com/unslothai", code)
        install = cell(self.notebooks["full"], "3 install the pinned packages")
        self.assertIn("rm.check_versions(PACKAGES, PINNED_VERSIONS)", install)
        self.assertIn("an Unsloth package is installed", install)
        # The trial of 14 December 2026: torchao 0.18.0 needs a newer torch and broke the model's loading.
        self.assertNotIn("torchao", b3.PINNED_VERSIONS)
        self.assertIn('"uninstall", "--python", sys.executable, "-q", "torchao"', install)
        self.assertIn("is still installed; batch 3 removes it", install)
        self.assertNotIn("__IMPORT_CHECK__", install)
        self.assertIn(f"IMPORT_CHECK = {b3.IMPORT_CHECK!r}", install)
        self.assertLess(install.index("IMPORT_CHECK"), install.index("def start_tracker"))
        self.assertIn("import transformers.modeling_utils", b3.IMPORT_CHECK)
        self.assertIn("from transformers.models.qwen3_5 import modeling_qwen3_5", b3.IMPORT_CHECK)
        compile(b3.IMPORT_CHECK, "import check", "exec")
        pins = cell(self.notebooks["full"], "PINNED_VERSIONS = ")
        self.assertIn(json.dumps(b3.PINNED_VERSIONS), pins)
        for name in ("torch", "transformers", "peft", "accelerate", "bitsandbytes"):
            self.assertIn(name, b3.PINNED_VERSIONS)
        self.assertEqual((b3.PINNED_VERSIONS["peft"], b3.PINNED_VERSIONS["transformers"]), ("0.22.0", "5.2.0"))
        self.assertIn(f"MODEL_REVISION = {json.dumps(bn.MODEL_REVISION)}", pins)

    def test_guarded_steps_in_order(self):
        cells = sources(self.notebooks["trial"])
        steps = [re.search(r"with GUARD\.step\((.+?)\):", c).group(1) for c in cells if "with GUARD.step(" in c]
        self.assertEqual(
            steps,
            [
                "'2 mount Drive and check the rows file'",
                "'3 install the pinned packages'",
                "'4 download and check the model'",
                "'5 read the rows and define the runs'",
                "f\"6 run {ob.run_name(design, seed)}\"",
                '"7 gather the batch\'s metrics and write them"',
            ],
        )

    def test_the_model_is_downloaded_once(self):
        code = "\n".join(sources(self.notebooks["full"]))
        self.assertEqual(code.count("snapshot_download("), 1)
        self.assertIn("ob.check_runs(RUNS)", cell(self.notebooks["full"], "2 mount Drive"))
        self.assertIn("br.check_rate(CU_PER_HOUR)", cell(self.notebooks["full"], "2 mount Drive"))

    def test_no_home_directory_path_or_shell_magic(self):
        patterns = (r"/ho[m]e/", r"/Use[r]s/", r"~/", r"[A-Za-z]:\\\\Use[r]s")
        for text in self.texts.values():
            for pattern in patterns:
                self.assertIsNone(re.search(pattern, text, re.IGNORECASE), pattern)
            self.assertNotIn('"!', text)
        for name in ("build_notebook_batch3.py", "own_build.py"):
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
        nb = b3.build("trial", ZB)
        inputs = sources(nb)[0]
        self.assertEqual(inputs, b2.INPUTS)
        inputs = inputs.replace("CU_PER_HOUR = 0.0", f"CU_PER_HOUR = {rate}", 1)
        inputs = inputs.replace("COMPUTE_UNITS_AT_START = 0.0", f"COMPUTE_UNITS_AT_START = {balance}", 1)
        return inputs + "\n" + cell(nb, "MODE = ")

    def test_settings_cell_runs_and_names_the_batch_folder(self):
        namespace = run_settings(self.inputs_and_settings("2.73", "571.5"), fake_nvidia_smi(self.L4))
        self.assertTrue(namespace["OUT_DIR"].startswith(b3.DRIVE_FOLDER + "/trial_"))
        self.assertEqual(namespace["RUNS"], [["untrained", None], ["letter", 3407], ["frozen", 3407]])
        self.assertEqual(namespace["ROWS_SHA256"], ZB)
        self.assertEqual((namespace["CU_PER_HOUR"], namespace["COMPUTE_UNITS_AT_START"]), (2.73, 571.5))
        self.assertEqual(ob.check_runs(namespace["RUNS"]), ["untrained", "letter_seed3407", "frozen_seed3407"])

    def test_a_missing_or_wrong_rate_stops_the_run_at_once(self):
        for rate in ("0.0", "-1", "None", "'2.73'", "True"):
            with self.assertRaisesRegex(ValueError, "CU_PER_HOUR holds"):
                run_settings(self.inputs_and_settings(rate), fake_nvidia_smi(self.L4))


class CommittedNotebookTests(unittest.TestCase):
    def test_the_committed_notebooks_match_the_builder(self):
        for mode in b3.MODES:
            saved = (b3.DEFAULT_OUT / b3.notebook_name(mode)).read_text()
            sha = re.search(r'ROWS_SHA256 = \\"([0-9a-f]{64})\\"', saved).group(1)
            self.assertEqual(saved, bn.text_of(b3.build(mode, sha)), "run decision_model/build_notebook_batch3.py")


# ----------------------------------------------------------------------------- a fake run


class FakeTokenizer:
    """Splits on spaces and line breaks and numbers each new word as it first meets it."""

    pad_token_id = 0

    def __init__(self):
        self.vocab = {}

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        assert (tokenize, add_generation_prompt, enable_thinking) == (False, True, False)
        return f"<|im_start|>user\n{messages[0]['content']}<|im_end|>\n" + ob.THINKING_OFF_TAIL

    def __call__(self, text, add_special_tokens):
        assert add_special_tokens is False
        return {"input_ids": [self.vocab.setdefault(word, len(self.vocab) + 1) for word in text.split()]}


def tiny_model_class():
    import torch

    class Tiny(torch.nn.Module):
        def __init__(self, vocab=4000, width=16):
            super().__init__()
            self.embed = torch.nn.Embedding(vocab, width)
            self.mix = torch.nn.Linear(width, width)
            self.lm_head = torch.nn.Linear(width, vocab, bias=False)

        def get_input_embeddings(self):
            return self.embed

        def get_output_embeddings(self):
            return self.lm_head

        def get_memory_footprint(self):
            return sum(p.numel() * p.element_size() for p in self.parameters())

        def save_pretrained(self, path):
            Path(path).mkdir(parents=True, exist_ok=True)
            Path(path, "adapter_model.safetensors").write_bytes(b"made-up")

        def forward(self, input_ids, attention_mask, logits_to_keep=0, use_cache=False):
            h = self.embed(input_ids) * attention_mask[..., None]
            h = torch.tanh(self.mix(torch.cumsum(h, dim=1) / 50))
            keep = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
            return types.SimpleNamespace(logits=self.lm_head(h[:, keep, :]))

    return Tiny


@contextlib.contextmanager
def swapped_modules(fakes):
    """Put fake modules in sys.modules and restore only those names afterwards. mock.patch.dict would
    also drop every module imported meanwhile, such as torch._dynamo, and torch cannot import that
    one twice in a process."""
    saved = {name: sys.modules.get(name) for name in fakes}
    sys.modules.update(fakes)
    try:
        yield
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


class FakeSampler:
    def __init__(self, start):
        self.samples = [(start + t, {"card_watts": 70.0, "card_memory_mib": 6000.0, "system_memory_bytes": 1e9})
                        for t in range(-5, 900)]
        self.errors = []

    def stop(self):
        pass


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class FakeRunTests(unittest.TestCase):
    def run_cells(self, mode, fail_on_load=None):
        import torch

        torch.manual_seed(0)
        nb = b3.build(mode, ZB)
        cells = [cell(nb, "5 read the rows and define the runs"), cell(nb, "RESULTS = []"),
                 cell(nb, "7 gather the batch's metrics")]
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        table, _ = made_up_table(n_games=20)
        rows_path = str(folder / "rows_2025_condB.jsonl")
        sha = dr.write_rows(dr.make_rows(table, trial_plays=5, condition="B"), rows_path)
        released, loads = [], []
        tokenizer = FakeTokenizer()
        Tiny = tiny_model_class()

        def fake_load(model_dir):
            loads.append(model_dir)
            if len(loads) == fail_on_load:
                raise RuntimeError("made-up: loading failed")
            return Tiny(), tokenizer, ARCHITECTURE

        def fake_lora(model, seed, r, alpha, dropout):
            return model, {"lora modules": 0, "trainable parameters": 1, "all parameters": 1}

        transformers = types.ModuleType("transformers")
        transformers.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda path: tokenizer)
        colab = types.ModuleType("google.colab")
        colab.drive = types.SimpleNamespace(flush_and_unmount=lambda: None)
        colab.runtime = types.SimpleNamespace(unassign=lambda: released.append(True))
        google = types.ModuleType("google")
        google.colab = colab
        now = time.time()
        out_dir = folder / "drive" / f"{mode}_run"
        namespace = {
            "MODE": mode, "RUNS": [list(run) for run in ob.RUNS[mode]], "ROWS_PATH": rows_path, "ROWS_SHA256": sha,
            "OUT_DIR": str(out_dir), "MODEL_DIR": "/content/model", "START": now - 300, "SETUP_END": now - 10,
            "CU_PER_HOUR": 2.73, "USD_PER_CU": 0.10, "COMPUTE_UNITS_AT_START": 570.0,
            "CARD_NAME": "NVIDIA L4", "CARD_MEMORY": "23034 MiB", "DRIVER_VERSION": "550.54.15",
            "MAX_SEQ_LENGTH": 2048, "LOAD_IN_4BIT": True, "LORA_R": 16, "LORA_ALPHA": 16, "LORA_DROPOUT": 0,
            "BATCH_SIZE": 8, "GRADIENT_ACCUMULATION_STEPS": 4, "WARMUP_STEPS": 10, "LEARNING_RATE": 2e-4,
            "LR_SCHEDULER": "cosine", "WEIGHT_DECAY": 0.01, "TRIAL_STEPS": 10, "FULL_EPOCHS": 2,
            "TRIAL_HEAD_TRAIN_PLAYS": 40,
            "PACKAGES": {}, "NOT_RECORDED": {}, "PINNED_VERSIONS": b3.PINNED_VERSIONS,
            "MODEL_REPO": bn.MODEL_REPO, "MODEL_REVISION": bn.MODEL_REVISION, "MODEL_FILES": bn.MODEL_FILES,
            "SAMPLER": FakeSampler(now), "br": br, "ob": ob, "rm": rm, "ur": ur, "sys": sys, "time": time,
            "Path": Path, "subprocess": subprocess,
            "GUARD": rm.RunGuard(out_dir, release=lambda: released.append(True)),
            "drive": types.SimpleNamespace(flush_and_unmount=lambda: None),
            "start_tracker": lambda phase, name, run_dir, not_recorded: None,
            "stop_tracker": lambda tracker, phase, codecarbon, not_recorded: None,
        }
        smi = fake_nvidia_smi("CUDA Version: 12.8\n")
        error = None
        cuda = torch.cuda
        with swapped_modules({"transformers": transformers, "google": google, "google.colab": colab}), \
                mock.patch.object(ob, "load_model", fake_load), mock.patch.object(ob, "add_lora", fake_lora), \
                mock.patch.object(cuda, "empty_cache", lambda: None), \
                mock.patch.object(cuda, "reset_peak_memory_stats", lambda: None), \
                mock.patch.object(cuda, "memory_allocated", lambda: 0), \
                mock.patch.object(cuda, "max_memory_allocated", lambda: 1), \
                mock.patch.object(cuda, "max_memory_reserved", lambda: 2), \
                mock.patch.object(cuda, "is_bf16_supported", lambda: True), \
                mock.patch("subprocess.run", smi), contextlib.redirect_stdout(io.StringIO()):
            try:
                for index, text in enumerate(cells):
                    exec(compile(text, f"step {5 + index}", "exec"), namespace)
            except RuntimeError as caught:
                error = caught
        return out_dir, namespace, released, loads, error

    def predictions(self, run):
        return [json.loads(line) for line in (run / "predictions.jsonl").read_text().splitlines()]

    def test_a_trial_runs_the_three_designs(self):
        out_dir, namespace, released, loads, error = self.run_cells("trial")
        self.assertIsNone(error)
        self.assertEqual(len(loads), 2)  # the untrained and letter runs load the model; frozen does not
        self.assertEqual(json.loads((out_dir / "finished.json").read_text())["status"], "ok")
        batch = json.loads((out_dir / "batch_metrics.json").read_text())
        self.assertEqual([run["run"] for run in batch["runs"]], ["untrained", "letter_seed3407", "frozen_seed3407"])
        rows = ur.read_rows(namespace["ROWS_PATH"])
        names = {row["play_key"]: [o["name"] for o in row["options"]] for row in rows}
        for name in ("untrained", "letter_seed3407", "frozen_seed3407"):
            run = out_dir / name
            self.assertEqual(json.loads((run / "finished.json").read_text())["status"], "ok")
            predictions = self.predictions(run)
            self.assertEqual(len(predictions), 5)  # the 5 trial plays, once each
            for p in predictions:
                scorer.check_prediction(p, names[p["play_key"]])
                self.assertIsNone(p["probs_calibrated"])  # under 10 plays: no temperature
            self.assertFalse((run / "model").exists())
        letter = json.loads((out_dir / "letter_seed3407" / "metrics.json").read_text())
        self.assertEqual(letter["training"]["steps"], 10)
        self.assertEqual(letter["setup"]["training"]["seed"], 3407)
        self.assertEqual(len((out_dir / "letter_seed3407" / "train_log.csv").read_text().splitlines()), 11)
        untrained = json.loads((out_dir / "untrained" / "metrics.json").read_text())
        self.assertEqual(untrained["training"]["steps"], 0)
        self.assertIsNone(untrained["card_energy"]["wh_training"])
        self.assertLess(untrained["data"]["reading check"]["kept positions against every position"], 1e-4)
        self.assertEqual(untrained["data"]["recording the training plays' numbers"]["plays"], 40)
        features = __import__("torch").load(out_dir / "untrained" / "features.pt")
        self.assertEqual(tuple(features["train"].shape), (40, 16))
        self.assertEqual(len(features["score_keys"]), 5)
        frozen_data = json.loads((out_dir / "frozen_seed3407" / "metrics.json").read_text())["data"]
        forward_pass = frozen_data["forward pass per decision, untrained run"]
        self.assertGreater(forward_pass["card_wh"], 0)
        self.assertGreater(forward_pass["usd"], 0)
        head = json.loads((out_dir / "frozen_seed3407" / "head.json").read_text())
        self.assertEqual(len(head["bias"]), 3)
        frozen = self.predictions(out_dir / "frozen_seed3407")
        forward = {p["play_key"]: p["seconds"] for p in self.predictions(out_dir / "untrained")}
        self.assertTrue(all(p["seconds"] >= forward[p["play_key"]] for p in frozen))
        self.assertEqual(released, [])

    def test_a_full_run_calibrates_scores_every_held_out_play_and_saves_the_adapters(self):
        out_dir, _, _, loads, error = self.run_cells("full")
        self.assertIsNone(error)
        self.assertEqual(len(loads), 4)
        for name in ob.check_runs(ob.RUNS["full"]):
            run = out_dir / name
            predictions = self.predictions(run)
            self.assertEqual(len(predictions), 24)
            self.assertEqual(len({p["play_key"] for p in predictions}), 24)
            self.assertTrue(all(p["probs_calibrated"] is not None for p in predictions))
            metrics = json.loads((run / "metrics.json").read_text())
            self.assertEqual(metrics["data"]["calibration"]["items"], 24)
            self.assertEqual((run / "model" / "adapter_model.safetensors").exists(), name.startswith("letter"))
        letter = json.loads((out_dir / "letter_seed3409" / "metrics.json").read_text())
        self.assertEqual(letter["training"]["steps"], ob.steps_per_pass(96, 8, 4) * 2)

    def test_a_failed_run_stops_the_batch_and_keeps_the_finished_runs(self):
        out_dir, _, released, _, error = self.run_cells("trial", fail_on_load=2)
        self.assertIn("loading failed", str(error))
        record = json.loads((out_dir / "finished.json").read_text())
        self.assertEqual((record["status"], record["step"]), ("failed", "6 run letter_seed3407"))
        self.assertEqual(json.loads((out_dir / "untrained" / "finished.json").read_text())["status"], "ok")
        self.assertFalse((out_dir / "letter_seed3407" / "finished.json").exists())
        self.assertFalse((out_dir / "batch_metrics.json").exists())
        self.assertEqual(released, [True])


class CommandLineTests(unittest.TestCase):
    def test_it_writes_both_notebooks_and_refuses_a_bad_fingerprint(self):
        script = str(ROOT / "decision_model" / "build_notebook_batch3.py")
        with tempfile.TemporaryDirectory() as name:
            ok = subprocess.run([sys.executable, "-I", script, "--rows-sha256", "AB" * 32, "--out", name],
                                capture_output=True, text=True)
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertEqual(sorted(p.name for p in Path(name).iterdir()),
                             [b3.notebook_name("full"), b3.notebook_name("trial")])
        with tempfile.TemporaryDirectory() as name:
            bad = subprocess.run([sys.executable, "-I", script, "--rows-sha256", "1234", "--out", name],
                                 capture_output=True, text=True)
            self.assertNotEqual(bad.returncode, 0)


if __name__ == "__main__":
    unittest.main()
