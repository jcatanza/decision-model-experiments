"""Tests for batch 5's notebook builder. They run no model.

    uvx --offline --with pandas --with numpy --with matplotlib --with torch python -I -m unittest discover -s tests

FakeRunTests runs the notebook's own cells from step 4 to step 8 on made-up PokerBench rows, with
real torch, a tiny made-up layered network in place of Qwen3.5-4B, a made-up tokenizer, a fake
Hugging Face download, fake LoRA adapters (peft is not on the laptop), a fake NVML energy counter
and a fake Colab. A wrong name or a broken hand-off between the cells shows up here rather than on
a paid card. They skip when torch is missing.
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
import textwrap
import time
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from decision_model import batch_runs as br  # noqa: E402
from decision_model import build_notebook as bn  # noqa: E402
from decision_model import build_notebook_batch4 as b4  # noqa: E402
from decision_model import build_notebook_batch5 as b5  # noqa: E402
from decision_model import heartbeat as hb  # noqa: E402
from decision_model import layer_record as lr  # noqa: E402
from decision_model import own_build as ob  # noqa: E402
from decision_model import poker_build as pb  # noqa: E402
from decision_model import poker_rows as pr  # noqa: E402
from decision_model import run_metrics as rm  # noqa: E402
from decision_model import step_guard as sg  # noqa: E402
from decision_model import unsloth_rows as ur  # noqa: E402
from test_build_notebook import fake_nvidia_smi, run_settings, sources  # noqa: E402
from test_build_notebook_batch3 import FakeSampler, FakeTokenizer, swapped_modules  # noqa: E402
from test_build_notebook_batch4 import cell, made_up_listing, tiny_layered_class, working_folder  # noqa: E402
from test_layer_record import FakeNvml  # noqa: E402
from test_poker_rows import SMALL_SIZES, made_up_rows  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None
ZA = "a" * 64
L4 = "NVIDIA L4, 550.54.15, 23034 MiB\n"
ARCHITECTURE = "Qwen3_5ForConditionalGeneration"


def inputs_and_settings(mode="trial", rate="2.73", balance="571.5", **build):
    nb = b5.build(mode, ZA, **build)
    inputs = sources(nb)[0]
    inputs = inputs.replace("CU_PER_HOUR = 0.0", f"CU_PER_HOUR = {rate}", 1)
    inputs = inputs.replace("COMPUTE_UNITS_AT_START = 0.0", f"COMPUTE_UNITS_AT_START = {balance}", 1)
    return inputs + "\n" + cell(nb, "MODE = ") + "\n" + cell(nb, "PINNED_VERSIONS = ")


class BuiltNotebookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notebooks = {"trial": b5.build("trial", ZA), **{f"full{p}": b5.build("full", ZA, p) for p in pb.FULL_PARTS}}
        cls.texts = {name: bn.text_of(nb) for name, nb in cls.notebooks.items()}

    def test_every_code_cell_is_valid_python(self):
        for nb in self.notebooks.values():
            for index, text in enumerate(sources(nb)):
                if text.startswith("%%writefile"):
                    text = text.split("\n", 1)[1]
                compile(text, f"cell {index}", "exec")

    def test_the_settings_name_the_rows_file_the_runs_and_the_batch_folder(self):
        for name, nb in self.notebooks.items():
            settings = cell(nb, "MODE = ")
            mode, part = ("trial", None) if name == "trial" else ("full", int(name[-1]))
            self.assertIn(f'MODE = "{mode}"', settings)
            self.assertIn(f"PART = {part!r}", settings)
            self.assertIn(f"RUNS = {[list(run) for run in pb.runs_for(mode, part)]!r}", settings)
            self.assertIn(f'ROWS_SHA256 = "{ZA}"', settings)
            self.assertIn('ROWS_PATH = "/content/drive/MyDrive/decision-model-experiments/batch5/rows_pokerbench_batch5.jsonl"',
                          settings)
            self.assertIn("trial_" if mode == "trial" else f"full_part{part}_", settings)
            for old in ("batch1", "batch2", "batch3", "batch4", "Unsloth trains", "LORA_R"):
                self.assertNotIn(old, settings)
            for setting, value in (("GROUP_SIZE", 8), ("RECORD_BATCH", 8), ("WARMUP_CALLS", 5),
                                   ("TRAIN_STEPS", 10 if mode == "trial" else 170), ("COMPUTE_UNIT_CAP", 48.0),
                                   ("COMPUTE_UNITS_SPENT_BEFORE", 0.0), ("MEMORY_LIMIT_BYTES", 21e9)):
                self.assertRegex(settings, rf"(?m)^{setting} = {re.escape(repr(value))}\b")
            for placeholder in ("__MODE__", "__PART__", "__RUNS__", "__ROWS_SHA256__", "__TITLE__", "__WHAT__",
                                "__FOLDER__", "__GROUP_SIZE__", "__TRAIN_STEPS__", "__SPENT_BEFORE__", "__PART_RUNS__", "__CAP__",
                                "__DOWNLOAD_FUNCTION__"):
                self.assertNotIn(placeholder, self.texts[name])

    def test_the_module_cells_carry_the_modules_word_for_word(self):
        cells = sources(self.notebooks["full1"])
        self.assertIn("poker_build.py", b5.MODULES)
        self.assertIn("step_guard.py", b5.MODULES)
        for name in b5.MODULES:
            self.assertIn(f"%%writefile {name}\n" + (ROOT / "decision_model" / name).read_text(), cells)

    def test_every_notebook_writes_the_progress_note(self):
        # Request 348: heartbeat.json from the moment Drive mounts, at every phase, and last before
        # finished.json, in the trial, every part and a notebook that runs some of a part's runs.
        notebooks = dict(self.notebooks, only=b5.build("full", ZA, 1, spent_before=13.45, only=["lora_4bit_seed3409"]))
        for name, nb in notebooks.items():
            with self.subTest(notebook=name):
                cells = sources(nb)
                self.assertIn("%%writefile heartbeat.py\n" + (ROOT / "decision_model" / "heartbeat.py").read_text(), cells)
                guard = cell(nb, "GUARD = hb.StopOnFailure(")
                self.assertLess(guard.index("HEARTBEAT = hb.Heartbeat("), guard.index("GUARD = hb.StopOnFailure("))
                self.assertIn("    heartbeat=HEARTBEAT,\n)", guard)
                self.assertIn("SAMPLER.start()\n    HEARTBEAT.start()", cell(nb, self.mount_marker))
                self.assertIn('HEARTBEAT.phase("install")', cell(nb, "3 install the pinned packages"))
                read = cell(nb, "4 read the rows and check the cap")
                self.assertIn('HEARTBEAT.phase("read_rows")', read)
                self.assertIn("HEARTBEAT.phase(phase)  # after the phase's cap check\n                yield", read)
                prepare = cell(nb, "5 download the model")
                for text in ('HEARTBEAT.phase("word_pieces")', 'HEARTBEAT.watch_training(record["log"], TRAIN_STEPS)',
                             "HEARTBEAT.begin_run(run, method, seed)", 'HEARTBEAT.phase("save_records")',
                             'HEARTBEAT.phase("metrics")'):
                    self.assertIn(text, prepare)
                finish = cell(nb, "8 gather the batch's metrics")
                self.assertIn('with GUARD.step("8 gather the batch\'s metrics and write them"):\n        '
                              'HEARTBEAT.phase("batch_metrics")\n', finish)
                self.assertLess(finish.index('HEARTBEAT.stop("finished")'), finish.index("GUARD.finish_ok()"))
                self.assertIn("`heartbeat.json`, a progress note rewritten every 5 minutes", sources(nb, "markdown")[0])
        for path in sorted(b5.DEFAULT_OUT.glob("decision_model_batch5_*.ipynb")):
            with self.subTest(committed=path.name):
                saved = path.read_text(encoding="utf-8")
                for text in ("%%writefile heartbeat.py", "HEARTBEAT.start()", 'HEARTBEAT.stop(\\"finished\\")'):
                    self.assertIn(text, saved)

    mount_marker = "2 mount Drive and check the rows file"

    def test_pinned_packages_and_model_with_no_unsloth_code_and_no_torchao(self):
        code = "\n".join(c for c in sources(self.notebooks["full1"]) if not c.startswith("%%writefile"))
        self.assertNotRegex(code, r"(?m)^\s*(from|import) unsloth(?!_rows)\b")
        install = cell(self.notebooks["full1"], "3 install the pinned packages")
        self.assertIn("rm.check_versions(PACKAGES, PINNED_VERSIONS)", install)
        self.assertIn("is still installed; batch 5 removes it", install)
        self.assertIn('project_name=f"decision_model_batch5_', install)
        self.assertEqual(b5.PINNED_VERSIONS, b4.PINNED_VERSIONS)
        self.assertEqual(b5.PINNED_VERSIONS["torch"], "2.8.0")
        namespace = {}
        exec(cell(self.notebooks["full1"], "PINNED_VERSIONS = "), namespace)
        self.assertEqual(namespace["PINNED_FILES"], {"4B": bn.MODEL_FILES})  # batch 3's pins
        self.assertEqual((namespace["MODEL_REPO"], namespace["MODEL_REVISION"]), (bn.MODEL_REPO, bn.MODEL_REVISION))
        self.assertEqual(code.count("snapshot_download("), 1)
        self.assertIn("lr.describe_files(model_dir, pinned)", code)

    def test_guarded_steps_in_order(self):
        steps = {name: [step for c in sources(nb) for step in re.findall(r"with GUARD\.step\((.+?)\):", c)]
                 for name, nb in self.notebooks.items()}  # steps 7 and 8 share the last cell (request 349)
        common = ["'2 mount Drive and check the rows file'", "'3 install the pinned packages'",
                  "'4 read the rows and check the cap'", "'5 download the model, read the prompts and define the runs'"]
        tail = ['f"7 run {pb.run_name(method, seed)}"', '"8 gather the batch\'s metrics and write them"']
        self.assertEqual(steps["trial"], common + ["'6 the float32 proof reading'"] + tail)
        self.assertEqual(steps["full2"], common + tail)
        mount = cell(self.notebooks["trial"], "2 mount Drive")
        for text in ("pb.check_runs(RUNS)", "br.check_rate(CU_PER_HOUR)", 'lr.read_card_full(ENERGY["counter"])'):
            self.assertIn(text, mount)

    def test_the_cap_is_checked_before_every_phase_and_every_forward_pass(self):
        code = "\n".join(c for c in sources(self.notebooks["trial"]) if not c.startswith("%%writefile"))
        self.assertIn("pb.check_cap(START, CU_PER_HOUR, spent_before=COMPUTE_UNITS_SPENT_BEFORE, cap=COMPUTE_UNIT_CAP)", code)
        self.assertEqual(code.count("guard=within_cap"), 5)
        self.assertIn("read_peak=torch.cuda.max_memory_allocated, guard=within_cap)", code)  # every phase
        self.assertRegex(code, r"condition=None, memory=card_memory,\s+guard=within_cap,")  # every recording call
        self.assertIn("memory=card_memory, guard=within_cap, longest=", code)  # every training group
        self.assertEqual(len(re.findall(r"guard=within_cap\)\s+calls \+= scored", code)), 2)  # both scorings, every call

    def test_no_home_directory_path_or_shell_magic(self):
        patterns = (r"/ho[m]e/", r"/Use[r]s/", r"~/", r"[A-Za-z]:\\\\Use[r]s")
        for text in self.texts.values():
            for pattern in patterns:
                self.assertIsNone(re.search(pattern, text, re.IGNORECASE), pattern)
            self.assertNotIn('"!', text)
        for name in ("build_notebook_batch5.py", "poker_build.py", "poker_rows.py"):
            text = (ROOT / "decision_model" / name).read_text()
            for pattern in patterns:
                self.assertIsNone(re.search(pattern, text, re.IGNORECASE), f"{name}: {pattern}")

    def test_the_study_s_words_and_no_claim_that_pre_flop_follows_the_solver_s_mix(self):
        for name in ("build_notebook_batch5.py", "poker_build.py", "poker_rows.py"):
            text = (ROOT / "decision_model" / name).read_text().lower()
            self.assertNotIn("going for it", text)
            self.assertNotIn("test a", text)
            self.assertNotRegex(text, r"pre-?flop[^.\n]{0,60}(follows|keeps|matches) the solver's mix")
        for text in self.texts.values():
            self.assertNotIn("test split's rows", text)

    def test_the_runs_the_metrics_and_the_release_share_the_last_cell(self):
        # Request 349: Colab keeps Run all's queue in the browser, so a closed tab could leave the
        # metrics and the release unrun. One cell holds them, with the release in its finally block.
        notebooks = dict(self.notebooks, only=b5.build("full", ZA, 1, spent_before=13.45, only=["lora_4bit_seed3409"]))
        for name, nb in notebooks.items():
            with self.subTest(notebook=name):
                last = "".join(nb["cells"][-1]["source"])
                self.assertEqual(nb["cells"][-1]["cell_type"], "code")
                body, release = last.split("\nfinally:\n")
                self.assertEqual(release, "    GUARD.release_at_end(release_runtime)")
                runs, metrics, flush = (body.index(text) for text in (
                    '\n    RESULTS = []\n    for method, seed in RUNS:\n        with GUARD.step(f"7 run {pb.run_name(method, seed)}"):',
                    '\n    with GUARD.step("8 gather the batch\'s metrics and write them"):',
                    "\n    drive.flush_and_unmount()"))
                self.assertLess(body.index("\ntry:\n"), runs)
                self.assertLess(runs, metrics)
                self.assertLess(metrics, flush)
                compile(last, "the last cell", "exec")
                # No other cell runs the methods, the metrics or the release; module cells only define them.
                for other in (c for c in sources(nb)[:-1] if not c.startswith("%%writefile")):
                    for text in ("GUARD.step(f\"7 run", "8 gather the batch's metrics", "release_at_end",
                                 "runtime.unassign()\n"):
                        self.assertNotIn(text, other.replace("    runtime.unassign()\n\n\n", ""))  # the guard's own
                note = "".join(nb["cells"][-2]["source"])
                self.assertEqual(nb["cells"][-2]["cell_type"], "markdown")
                self.assertIn("compute-unit balance", note)
                self.assertIn("even if this tab has closed", note)

    def test_the_parts_differ_only_in_the_settings_and_intro(self):
        one, two = sources(self.notebooks["full1"]), sources(self.notebooks["full2"])
        self.assertEqual(one[:1] + one[2:], two[:1] + two[2:])

    def test_the_group_size_and_the_units_spent_before_come_from_the_builder(self):
        settings = cell(b5.build("full", ZA, 3, group_size=4, spent_before=5.25), "MODE = ")
        self.assertIn("GROUP_SIZE = 4\n", settings)
        self.assertIn("GROUPS_PER_STEP = 32 // GROUP_SIZE", settings)
        self.assertIn("COMPUTE_UNITS_SPENT_BEFORE = 5.25\n", settings)
        for bad in ({"group_size": 2}, {"group_size": 16}, {"spent_before": 48}, {"spent_before": -1}, {"part": 4}):
            with self.assertRaises(ValueError, msg=bad):
                b5.build("full", ZA, **{"part": 1, **bad})

    def test_the_full_run_checks_the_raised_cap_of_48_and_counts_the_trials_billed_units(self):
        # Joseph raised the cap from 40 to 45 on 15 December 2026 (request 300), because every
        # forecast of the full run passed 40, and to 48 on 20 December 2026 (request 373), so that
        # part 3 can finish. Colab billed the trial 0.74 units (557.95 to 557.21).
        nb = b5.build("full", ZA, 1, group_size=8, spent_before=0.74)
        settings = cell(nb, "MODE = ")
        self.assertIn("COMPUTE_UNIT_CAP = 48.0\n", settings)
        self.assertIn("COMPUTE_UNITS_SPENT_BEFORE = 0.74\n", settings)
        self.assertIn("pb.check_cap(START, CU_PER_HOUR, spent_before=COMPUTE_UNITS_SPENT_BEFORE, cap=COMPUTE_UNIT_CAP)",
                      cell(nb, "def within_cap"))
        intro = sources(nb, "markdown")[0]
        self.assertIn("The batch's cap is 48 compute units.", intro)
        self.assertIn("spent before this run (0.74). If the sum reaches 48, it stops", intro)
        self.assertNotIn("cap is 45", intro)
        b5.build("full", ZA, 1, spent_before=47.99)  # units the old cap of 45 refused are now allowed
        with self.assertRaises(ValueError):
            b5.build("full", ZA, 1, spent_before=48.0)

    def test_only_runs_the_named_runs_of_the_part_into_their_own_folder(self):
        # Part 1 stopped during 4-bit LoRA's seed 3409 on 15 December 2026; seed 3409 runs again
        # alone, with the 0.74 units of the trial and the 12.71 of part 1 counted before it.
        only = b5.build("full", ZA, 1, spent_before=13.45, only=["lora_4bit_seed3409"])
        settings = cell(only, "MODE = ")
        self.assertIn("RUNS = [['lora_4bit', 3409]]", settings)
        self.assertIn('OUT_DIR = f"{OUT_ROOT}/full_part1_lora_4bit_seed3409_{STARTED_UTC:%m-%d-%Y_%H%M%S}UTC"', settings)
        self.assertIn("COMPUTE_UNITS_SPENT_BEFORE = 13.45\n", settings)
        self.assertIn("COMPUTE_UNIT_CAP = 48.0\n", settings)
        namespace = run_settings(inputs_and_settings("full", part=1, spent_before=13.45, only=["lora_4bit_seed3409"]),
                                 fake_nvidia_smi(L4))
        self.assertEqual(namespace["RUNS"], [["lora_4bit", 3409]])
        self.assertTrue(namespace["OUT_DIR"].startswith(b5.DRIVE_FOLDER + "/full_part1_lora_4bit_seed3409_"))
        intro = sources(only, "markdown")[0]
        self.assertIn("full run, part 1 of 3, lora_4bit_seed3409 only", intro)
        self.assertIn("This notebook runs only `lora_4bit_seed3409` of part 1 of the full run", intro)
        self.assertIn("one subfolder per run: `lora_4bit_seed3409`.", intro)
        self.assertIn("spent before this run (13.45)", intro)
        # Every cell but the intro and the settings is part 1's, so the run is part 1's code.
        whole = sources(b5.build("full", ZA, 1, spent_before=13.45))
        self.assertEqual(sources(only)[:1] + sources(only)[2:], whole[:1] + whole[2:])  # code cells; 1 is the settings
        # The part's order, whatever the order named; the trial, a run of another part, a repeat
        # and an empty list stop the build.
        two = cell(b5.build("full", ZA, 1, only=["lora_4bit_seed3409", "head_only"]), "MODE = ")
        self.assertIn("RUNS = [['head_only', None], ['lora_4bit', 3409]]", two)
        self.assertEqual(b5.notebook_name("full", 1, ["lora_4bit_seed3409"]),
                         "decision_model_batch5_full_part1_lora_4bit_seed3409.ipynb")
        every = [pb.run_name(*run) for run in pb.runs_for("full", 1)]
        for mode, part, bad in (("trial", 1, ["lora_4bit_seed3407"]), ("full", 1, ["lora_16bit_seed3409"]),
                                ("full", 1, ["lora_4bit_seed3409"] * 2), ("full", 1, []), ("full", 2, ["head_only"]),
                                ("full", 1, every)):
            with self.assertRaises(ValueError, msg=(mode, part, bad)):
                b5.build(mode, ZA, part, only=bad)
            with self.assertRaises(ValueError, msg=(mode, part, bad)):
                b5.notebook_name(mode, part, bad)
        # Head only alone trains nothing, so its intro describes no LoRA training.
        head = sources(b5.build("full", ZA, 1, only=["head_only"]), "markdown")[0]
        self.assertIn("This notebook runs only `head_only` of part 1", head)
        self.assertNotIn("Each LoRA model trains", head)
        self.assertIn("Each LoRA model trains", intro)

    def test_no_call_looks_up_a_hugging_face_token(self):
        # Request 333: a call given no token looks one up, last in Colab's secrets, and Colab stops
        # the run with a dialog while the runtime bills. The model is public, so none needs one.
        notebooks = dict(self.notebooks, only=b5.build("full", ZA, 1, spent_before=13.45, only=["lora_4bit_seed3409"]))
        for name, nb in notebooks.items():
            code = "\n".join(sources(nb))
            for lookup in ("userdata", "HF_TOKEN", "get_token(", "login(", "huggingface-cli"):
                self.assertNotIn(lookup, code, (name, lookup))
            self.assertIn("hub_auth._get_token_from_google_colab = lambda: None", code)  # Colab's reader, replaced
            # Each call, from its name to the end of its statement (a call may hold another call).
            calls = [code[m.start():code.index(")\n", m.start()) + 1]
                     for m in re.finditer(r"HfApi\(|\.model_info\(|snapshot_download\(", code)]
            self.assertEqual(len(calls), 3, name)  # HfApi(...), .model_info(...) and snapshot_download(...)
            for call in calls:
                self.assertIn("token=False", call, (name, call))
            prepare = cell(nb, "5 download the model")
            self.assertLess(prepare.index("constants.HF_HUB_DISABLE_IMPLICIT_TOKEN = True"),
                            prepare.index("DOWNLOAD = download_model("))

    @unittest.skipUnless(importlib.util.find_spec("huggingface_hub"), "huggingface_hub is not installed")
    def test_the_notebook_s_lines_stop_huggingface_hub_s_own_lookup(self):
        # The real library, at the version installed here (Colab installs the pinned one, which the
        # laptop's cache lacks): the notebook's own lines, run against it, on a made-up Colab.
        import inspect

        from huggingface_hub import constants
        from huggingface_hub.utils import _auth, _headers, build_hf_headers

        prepare = cell(self.notebooks["full1"], "5 download the model")
        first = prepare.rindex("\n", 0, prepare.index("from huggingface_hub import HfApi")) + 1
        lines = textwrap.dedent(prepare[first:prepare.index("def download_model")])  # the step's guard indents them
        read, looked = [], []
        userdata = types.ModuleType("google.colab.userdata")
        userdata.get = lambda name: read.append(name) or "a made-up secret"
        userdata.NotebookAccessError = userdata.SecretNotFoundError = LookupError
        colab = types.ModuleType("google.colab")
        colab.userdata = userdata
        errors = types.ModuleType("google.colab.errors")
        errors.Error = RuntimeError
        google = types.ModuleType("google")
        google.colab = colab
        # get_token reaches Colab's reader through the module's own name, so replacing it holds.
        self.assertIn("_get_token_from_google_colab()", inspect.getsource(_auth.get_token))
        reader = _auth._get_token_from_google_colab
        with swapped_modules({"google": google, "google.colab": colab, "google.colab.userdata": userdata,
                              "google.colab.errors": errors}), \
                mock.patch.object(_auth, "is_google_colab", lambda: True), \
                mock.patch.object(_auth, "is_colab_enterprise", lambda: False), \
                mock.patch.object(_auth, "_IS_GOOGLE_COLAB_CHECKED", False), \
                mock.patch.object(_auth, "_GOOGLE_COLAB_SECRET", None), \
                mock.patch.object(_auth, "_get_token_from_google_colab", reader), \
                mock.patch.object(_headers, "get_token", lambda: looked.append(True)), \
                mock.patch.object(constants, "HF_HUB_DISABLE_IMPLICIT_TOKEN", False):
            build_hf_headers()
            self.assertEqual(len(looked), 1)  # without the notebook's lines, a call given no token looks one up
            self.assertEqual(reader(), "a made-up secret")  # and Colab's reader reads the secret: the dialog
            self.assertEqual(read, ["HF_TOKEN"])
            read.clear()
            _auth._IS_GOOGLE_COLAB_CHECKED = False  # so the reader would read again
            exec(lines, {"__name__": "notebook"})
            self.assertTrue(constants.HF_HUB_DISABLE_IMPLICIT_TOKEN)
            build_hf_headers()
            build_hf_headers(token=False)
            self.assertEqual(len(looked), 1)  # the switch and token=False: no further lookup
            self.assertIsNone(_auth._get_token_from_google_colab())
            self.assertEqual(read, [])  # Colab's secrets never read
        self.assertFalse(constants.HF_HUB_DISABLE_IMPLICIT_TOKEN)  # the library restored for later tests
        self.assertIs(_auth._get_token_from_google_colab, reader)

    def test_settings_cell_runs_and_a_missing_rate_stops_the_run(self):
        namespace = run_settings(inputs_and_settings(), fake_nvidia_smi(L4))
        self.assertTrue(namespace["OUT_DIR"].startswith(b5.DRIVE_FOLDER + "/trial_"))
        self.assertEqual((namespace["CU_PER_HOUR"], namespace["GROUPS_PER_STEP"]), (2.73, 4))
        self.assertEqual(namespace["RUNS"], [list(run) for run in pb.runs_for("trial")])
        for rate in ("0.0", "-1", "None", "'2.73'", "True"):
            with self.assertRaisesRegex(ValueError, "CU_PER_HOUR holds"):
                run_settings(inputs_and_settings(rate=rate), fake_nvidia_smi(L4))


# The committed notebooks whose runs are done, with each file's SHA-256. They are records, so a later
# change to the modules or the cap leaves them as they are: part 3's keeps the cap of 48, the others
# 45. Part 2's and part 3's are the files that ran on Colab. The other three were last rebuilt on 18
# December 2026, after their runs. A notebook built from here on joins them once it has run.
NOTEBOOKS_THAT_HAVE_RUN = {
    b5.notebook_name("trial"): "951aad609d34a7167d42f46a5c539355fd5235c579fbbc1b660f59091f003d51",
    b5.notebook_name("full", 1): "30f1babd9aad4f21abceeb15613a4a27cc0faf886ad9b77d4a6a22de81a5b9f2",
    b5.notebook_name("full", 1, ["lora_4bit_seed3409"]): "0bab5ad09630f13be52a6bffd73bd096875e1c08275405046ad895927a9ade7e",
    b5.notebook_name("full", 2): "43ab3431dbf850899196d2069d6c2f46f984dfa815789bca3a2927fbddb11c17",
    b5.notebook_name("full", 3): "3be4b8e1619ce8351d57c69ba9d5ce9f3771be1ff006bbd57a3c1717e8ae9c47",
}


class CommittedNotebookTests(unittest.TestCase):
    def test_the_notebooks_that_have_run_stay_as_they_are(self):
        for name, fingerprint in NOTEBOOKS_THAT_HAVE_RUN.items():
            with self.subTest(notebook=name):
                self.assertEqual(hashlib.sha256((b5.DEFAULT_OUT / name).read_bytes()).hexdigest(), fingerprint,
                                 "this notebook is a record of a run; restore it, and build with --mode full")

    def test_part_3_has_the_cap_of_48_and_counts_the_units_spent_before_it(self):
        # By the billed balances: 31.06 units through part 2, and 2.36 for part 3's run of 20 December,
        # which stopped before it saved a version, are 33.42.
        saved = json.loads((b5.DEFAULT_OUT / b5.notebook_name("full", 3)).read_text(encoding="utf-8"))
        settings = cell(saved, "MODE = ")
        for text in ("PART = 3 ", "RUNS = [['rslora_64', 3407], ['rslora_64', 3408], ['rslora_64', 3409]]", "GROUP_SIZE = 8\n",
                     "TRAIN_STEPS = 170 ", "COMPUTE_UNIT_CAP = 48.0\n", "COMPUTE_UNITS_SPENT_BEFORE = 33.42\n"):
            self.assertIn(text, settings)

    def test_the_committed_notebooks_yet_to_run_match_the_builder(self):
        # None waits now that all three parts have run; the loop checks any notebook built later.
        paths = [path for path in sorted(b5.DEFAULT_OUT.glob("decision_model_batch5_*.ipynb"))
                 if path.name not in NOTEBOOKS_THAT_HAVE_RUN]
        for path in paths:
            saved = path.read_text()
            mode = "trial" if path.name == b5.notebook_name("trial") else "full"
            sha = re.search(r'ROWS_SHA256 = \\"([0-9a-f]{64})\\"', saved).group(1)
            part = int(re.search(r"PART = (\d)", saved).group(1)) if mode == "full" else 1
            group = int(re.search(r"GROUP_SIZE = (\d)", saved).group(1))
            spent = float(re.search(r"COMPUTE_UNITS_SPENT_BEFORE = ([0-9.]+)", saved).group(1))
            runs = [tuple(run) for run in json.loads(re.search(r"RUNS = (\[.*?\]\])", saved).group(1)
                                                     .replace("'", '"').replace("None", "null"))]
            only = None if runs == list(pb.runs_for(mode, None if mode == "trial" else part)) else [
                pb.run_name(*run) for run in runs]
            self.assertEqual(path.name, b5.notebook_name(mode, part, only))
            self.assertEqual(saved, bn.text_of(b5.build(mode, sha, part, group, spent, only)),
                             "run decision_model/build_notebook_batch5.py")


# ----------------------------------------------------------------------------- steps 2 and 3

@contextlib.contextmanager
def notebook_modules():
    """The notebook imports its modules by their own names from its own folder, as on Colab. Each
    test gets fresh copies, and the names go again afterwards."""
    names = ("batch_runs", "heartbeat", "layer_record", "own_build", "poker_build", "run_metrics", "step_guard",
             "unsloth_rows")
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
    Colab: batch 4's protection (step_guard.StopOnFailure and the plain line on a failed mount)."""

    step_2 = "2 mount Drive and check the rows file"

    def run_steps(self, mount, mounted):
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, folder)
        rows = folder / b5.ROWS_NAME
        rows.write_text('{"key": "made-up"}\n')
        released, commands, errors = [], [], {}
        colab = types.ModuleType("google.colab")
        colab.drive = types.SimpleNamespace(mount=mount, flush_and_unmount=lambda: None)
        colab.runtime = types.SimpleNamespace(unassign=lambda: released.append(True))
        google = types.ModuleType("google")
        google.colab = colab
        namespace = run_settings(inputs_and_settings(), fake_nvidia_smi(L4))
        namespace.update({
            "OUT_DIR": str(folder / "drive" / "trial_run"), "FALLBACK_DIR": str(folder / "run_record"),
            "ROWS_PATH": str(rows), "ROWS_SHA256": hashlib.sha256(rows.read_bytes()).hexdigest(),
        })
        real_ismount = os.path.ismount

        def ismount(path):
            return (mounted and path == "/content/drive") or real_ismount(path)

        def run(command, *args, **kwargs):
            commands.append(command)
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

        nb = b5.build("trial", ZA)
        output = io.StringIO()
        with notebook_modules(), swapped_modules({"google": google, "google.colab": colab}), \
                mock.patch("os.path.ismount", ismount), contextlib.redirect_stdout(output):
            try:
                exec(compile(cell(nb, self.step_2), "step 2", "exec"), namespace)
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
            if "HEARTBEAT" in namespace:
                namespace["HEARTBEAT"].stop("finished")
        return folder, namespace, errors, released, commands, output.getvalue()

    def check_a_stop_at_step_2(self, folder, namespace, errors, released, commands, printed):
        self.assertIsInstance(errors["step 2"], RuntimeError)
        self.assertEqual(str(errors["step 2"]), sg.DRIVE_NOT_MOUNTED)
        self.assertIn(f"Step {self.step_2!r} failed. RuntimeError: {sg.DRIVE_NOT_MOUNTED}", printed)
        record = json.loads((folder / "run_record" / "finished.json").read_text())
        self.assertEqual((record["status"], record["step"]), ("failed", self.step_2))
        self.assertIn(json.dumps(record, indent=1, ensure_ascii=False), printed)
        self.assertEqual(released, [True])
        self.assertFalse((folder / "drive").exists())
        # Even if step 3's cell runs after the failure, it stops before its first line.
        self.assertIsInstance(errors["step 3"], RuntimeError)
        self.assertTrue(str(errors["step 3"]).startswith(
            f"Step {self.step_2!r} failed, so step '3 install the pinned packages' does not start."))
        self.assertIn(sg.DRIVE_NOT_MOUNTED, str(errors["step 3"]))
        self.assertEqual(commands, [])
        self.assertNotIn("ENERGY", namespace)
        # The progress note never started, so it wrote nothing anywhere; the failure ended it.
        self.assertIsNone(namespace["HEARTBEAT"]._thread)
        self.assertEqual(namespace["HEARTBEAT"].status, "stopped")
        self.assertFalse((folder / "run_record" / "heartbeat.json").exists())

    def test_a_failed_drive_mount_stops_the_run_releases_the_runtime_and_installs_nothing(self):
        def refused(path):
            raise ValueError("mount failed")  # what Colab's drive.mount raised on 15 December 2026

        found = self.run_steps(refused, mounted=False)
        self.check_a_stop_at_step_2(*found)
        self.assertEqual(str(found[2]["step 2"].__cause__), "mount failed")

    def test_a_mount_that_returns_without_drive_stops_the_same_way(self):
        self.check_a_stop_at_step_2(*self.run_steps(lambda path: None, mounted=False))

    def test_with_drive_mounted_steps_2_and_3_run_and_the_energy_counter_is_set(self):
        folder, namespace, errors, released, commands, _ = self.run_steps(lambda path: None, mounted=True)
        self.assertEqual(errors, {})
        self.assertIsNotNone(namespace["ENERGY"]["counter"])
        self.assertTrue((folder / "drive" / "trial_run").is_dir())
        self.assertFalse((folder / "drive" / "trial_run" / "finished.json").exists())
        self.assertEqual(released, [])
        self.assertTrue(any("install" in command for command in commands))
        # The progress note started once Drive mounted; step 3 named its phase.
        note = json.loads((folder / "drive" / "trial_run" / "heartbeat.json").read_text())
        self.assertEqual((note["status"], note["mode"], note["part"], note["phase"], note["phase, the notebook's name"]),
                         ("finished", "trial", None, "setup", "install"))
        self.assertEqual(note["runs in this notebook"], 4)
        self.assertEqual(note["failed writes"], 0)


# ----------------------------------------------------------------------------- a fake run

TINY_4B = {**lr.MODELS["4B"], "layers": 16, "hidden": 12, "ties_embeddings": None}


def tiny_model(seed=0):
    import torch

    torch.manual_seed(seed)

    class TinyWithAdapters(tiny_layered_class()):
        def save_pretrained(self, path):
            Path(path).mkdir(parents=True, exist_ok=True)
            Path(path, "adapter_model.safetensors").write_bytes(b"made-up")

    return TinyWithAdapters(TINY_4B["layers"], TINY_4B["hidden"], tie=True)


def fake_add_lora(model, seed, method):
    """Train only the last layer, as a stand-in for LoRA's adapters."""
    for name, parameter in model.named_parameters():
        parameter.requires_grad = name.startswith(f"blocks.{TINY_4B['layers'] - 1}.")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return model, {"rank": pb.METHODS[method]["rank"], "scale, expected": pb.lora_scale(method),
                   "trainable parameters": trainable, "made-up": True}


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class FakeRunTests(unittest.TestCase):
    def run_cells(self, mode, part=1, nvml=None, cap_check=None, spent_before=None, peak=None, oom_at=None,
                  free=24e9, read_last=None, train_steps=None, only=None, unmount=None):
        """peak(group rows) gives torch's reserved peak after a training call; oom_at(method, rows)
        says whether a training group runs out of memory; unmount replaces Drive's flush and unmount.
        released gets True when the guard releases the runtime after a failure and "the last cell"
        when the last cell's finally block does; self.at_release says what was on Drive then."""
        import torch

        nb = b5.build(mode, ZA, part, only=only)
        cells = [cell(nb, "4 read the rows and check the cap"), cell(nb, "5 download the model"),
                 cell(nb, "6 the float32 proof reading") if mode == "trial" else cell(nb, "PROOF = None"),
                 cell(nb, "GUARD.release_at_end(release_runtime)")]  # the runs, the metrics and the release
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        (folder / "data").mkdir()
        rows, _ = made_up_rows(folder / "data")
        rows_path = folder / "rows.jsonl"
        sha = pr.write_rows(rows, rows_path)
        released, downloads, loads = [], [], []
        tokenizer = self.tokenizer = FakeTokenizer()
        contents, siblings, pins = made_up_listing()
        state = {"method": None, "rows": 0}

        def fake_load_4bit(model_dir):
            loads.append(("4-bit", model_dir))
            return tiny_model(), tokenizer, ARCHITECTURE

        def fake_load_16bit(model_dir):
            loads.append(("16-bit", model_dir))
            return tiny_model(), tokenizer, ARCHITECTURE

        def fake_load_float32(model_dir):
            loads.append(("float32", model_dir))
            return tiny_model(), tokenizer

        def adding(model, seed, method):
            state["method"] = method
            return fake_add_lora(model, seed, method)

        real_group_loss = pb._group_loss

        def group_loss(model, ids, *args):
            state["rows"] = len(ids)
            if oom_at is not None and oom_at(state["method"], len(ids)):
                raise torch.cuda.OutOfMemoryError("made-up: CUDA out of memory")
            return real_group_loss(model, ids, *args)

        tokens = self.tokens = []  # the token argument of every call to Hugging Face

        class HfApi:
            def __init__(self, token=None):
                tokens.append(("HfApi", token))

            def model_info(self, repo, revision, files_metadata, token=None):
                tokens.append(("model_info", token))
                return types.SimpleNamespace(sha=revision, siblings=siblings,
                                             card_data=types.SimpleNamespace(license="apache-2.0"))

        def snapshot_download(repo, revision, local_dir, allow_patterns, token=None):
            tokens.append(("snapshot_download", token))
            downloads.append((repo, revision))
            Path(local_dir).mkdir(parents=True, exist_ok=True)
            for name in allow_patterns:
                Path(local_dir, name).write_bytes(contents[name])

        hub = types.ModuleType("huggingface_hub")
        hub.HfApi, hub.snapshot_download = HfApi, snapshot_download
        hub.constants = self.hub_constants = types.SimpleNamespace(HF_HUB_DISABLE_IMPLICIT_TOKEN=False)
        hub_utils = types.ModuleType("huggingface_hub.utils")
        hub_auth = self.hub_auth = types.ModuleType("huggingface_hub.utils._auth")
        hub_auth._get_token_from_google_colab = lambda: "a made-up secret"  # Colab's reader, faked
        hub.utils, hub_utils._auth = hub_utils, hub_auth
        transformers = types.ModuleType("transformers")
        transformers.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda model_dir: tokenizer)
        colab = types.ModuleType("google.colab")
        colab.drive = types.SimpleNamespace(flush_and_unmount=lambda: None)
        colab.runtime = types.SimpleNamespace(unassign=lambda: released.append(True))
        google = types.ModuleType("google")
        google.colab = colab
        now = time.time()
        out_dir = folder / "drive" / f"{mode}_run"
        out_dir.mkdir(parents=True)  # step 2, which the test skips, makes it on Colab
        namespace = run_settings(inputs_and_settings(mode, part=part, only=only), fake_nvidia_smi(L4))
        namespace.update({
            "ROWS_PATH": str(rows_path), "ROWS_SHA256": sha, "OUT_DIR": str(out_dir), "MODEL_DIR": str(folder / "model"),
            "START": now - 300, "PACKAGES": {}, "NOT_RECORDED": {}, "PINNED_FILES": {"4B": pins},
            "SAMPLER": FakeSampler(now), "ENERGY": {"counter": lr.EnergyCounter(nvml=nvml or FakeNvml(clock=time.time))},
            "br": br, "ob": ob, "rm": rm, "ur": ur, "lr": lr, "pb": pb, "sys": sys, "time": time, "Path": Path,
            "subprocess": subprocess,
            "drive": types.SimpleNamespace(flush_and_unmount=unmount or (lambda: None)),
            "start_tracker": lambda phase, name, run_dir, not_recorded: None,
            "stop_tracker": lambda tracker, phase, codecarbon, not_recorded: None,
        })
        if spent_before is not None:
            namespace["COMPUTE_UNITS_SPENT_BEFORE"] = spent_before
        if train_steps is not None:
            namespace["TRAIN_STEPS"] = train_steps
        # Step 2, which the test skips, starts the progress note; the guard ends it on a failure.
        heartbeat = hb.Heartbeat(
            out_dir, mode=mode, part=namespace["PART"], runs=[pb.run_name(*run) for run in namespace["RUNS"]],
            start=now - 300, cu_per_hour=namespace["CU_PER_HOUR"], spent_before=namespace["COMPUTE_UNITS_SPENT_BEFORE"],
            cap=namespace["COMPUTE_UNIT_CAP"], memory=lambda: hb.card_memory_mib(namespace["SAMPLER"].samples),
            log=lambda text: None,
        )
        namespace["HEARTBEAT"] = heartbeat
        self.at_release = []

        def releasing(label):
            def release():
                released.append(label)
                note = out_dir / "heartbeat.json"
                self.at_release.append({
                    "finished.json": json.loads((out_dir / "finished.json").read_text())["status"]
                    if (out_dir / "finished.json").exists() else None,
                    "stopped.json": sorted(path.parent.name for path in out_dir.glob("*/stopped.json")),
                    "note": json.loads(note.read_text())["status"] if note.exists() else None,
                })
            return release

        namespace["GUARD"] = hb.StopOnFailure(out_dir, release=releasing(True), heartbeat=heartbeat)
        namespace["release_runtime"] = releasing("the last cell")
        heartbeat.start()
        self.addCleanup(heartbeat.stop, "stopped")
        smi = fake_nvidia_smi("CUDA Version: 12.8\n")
        error = None
        cuda = torch.cuda
        reserved = (lambda: peak(state["rows"])) if peak else (lambda: 0)
        patches = [
            swapped_modules({"huggingface_hub": hub, "huggingface_hub.utils": hub_utils, "huggingface_hub.utils._auth": hub_auth,
                             "transformers": transformers, "google": google, "google.colab": colab}),
            mock.patch.object(lr, "check_cap", cap_check or lr.check_cap),
            mock.patch.dict(lr.MODELS, {"4B": TINY_4B}),
            mock.patch.object(pb, "PART_SIZES", SMALL_SIZES),
            mock.patch.object(ob, "load_model", fake_load_4bit),
            mock.patch.object(pb, "load_model_16bit", fake_load_16bit),
            mock.patch.object(lr, "load_float32", fake_load_float32),
            mock.patch.object(pb, "add_lora", adding),
            mock.patch.object(pb, "_group_loss", group_loss),
            mock.patch.object(ob, "read_last", read_last or ob.read_last),
            mock.patch.object(cuda, "empty_cache", lambda: None),
            mock.patch.object(cuda, "reset_peak_memory_stats", lambda: None),
            mock.patch.object(cuda, "memory_allocated", lambda: 0),
            mock.patch.object(cuda, "memory_reserved", lambda: 0),
            mock.patch.object(cuda, "max_memory_allocated", lambda: 1),
            mock.patch.object(cuda, "max_memory_reserved", reserved),
            mock.patch.object(cuda, "mem_get_info", lambda: (free, 24e9)),
            mock.patch.object(cuda, "is_bf16_supported", lambda: True),
            mock.patch("subprocess.run", smi),
            contextlib.redirect_stdout(io.StringIO()),
            working_folder(ROOT / "decision_model"),
        ]
        with contextlib.ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            try:
                for index, text in enumerate(cells):
                    exec(compile(text, f"cell {index}", "exec"), namespace)
            except BaseException as caught:  # a stop typed by the user too
                error = caught
        return out_dir, namespace, released, downloads, loads, error

    def lines(self, path):
        return [json.loads(line) for line in Path(path).read_text().splitlines()]

    def note(self, out_dir):
        note = json.loads((Path(out_dir) / "heartbeat.json").read_text())
        self.assertEqual(note["failed writes"], 0)
        self.assertGreaterEqual(note["notes written"], 2)  # the first, then at least the last
        return note

    def check_calls(self, calls):
        for c in calls:
            self.assertGreaterEqual(c["word pieces with padding, total"], c["word pieces, total"])
            self.assertEqual(c["word pieces, total"], sum(c["word_pieces"]))
            self.assertLessEqual(c["start_unix"], c["end_unix"])
            for field in ("card_energy_mj, counter", "card_energy_j, power trace", "card_used_bytes, nvml",
                          "card_peak_reserved_bytes, torch, phase so far", "co2_g, card", "compute_units", "usd"):
                self.assertIn(field, c)
            self.assertAlmostEqual(c["compute_units"], c["seconds"] / 3600 * 2.73)  # the rate typed in the test
            self.assertAlmostEqual(c["usd"], c["compute_units"] * 0.10)

    def test_a_trial_runs_the_proof_head_only_and_each_lora_method_once(self):
        out_dir, namespace, released, downloads, loads, error = self.run_cells("trial")
        self.assertIsNone(error)
        self.assertEqual(released, ["the last cell"])
        self.assertEqual(downloads, [(TINY_4B["repo"], TINY_4B["revision"])])
        # No call to Hugging Face looks a token up (request 333).
        self.assertEqual(self.tokens, [("HfApi", False), ("model_info", False), ("snapshot_download", False)])
        self.assertTrue(self.hub_constants.HF_HUB_DISABLE_IMPLICIT_TOKEN)
        self.assertIsNone(self.hub_auth._get_token_from_google_colab())  # the reader of Colab's secrets, replaced
        self.assertEqual([kind for kind, _ in loads], ["float32", "4-bit", "4-bit", "16-bit", "16-bit"])
        proof = json.loads((out_dir / "float32_proof.json").read_text())
        self.assertTrue(proof["ran"])
        self.assertLess(proof["comparison"][lr.BATCH], lr.PROOF_LIMIT)
        self.assertLess(proof["comparison"][lr.KEPT], lr.PROOF_LIMIT)
        for run in ("head_only", "lora_4bit_seed3407", "lora_16bit_seed3407", "rslora_64_seed3407"):
            self.assertEqual(json.loads((out_dir / run / "finished.json").read_text())["status"], "ok")
            calls = self.lines(out_dir / run / "calls.jsonl")
            self.check_calls(calls)
            metrics = json.loads((out_dir / run / "metrics.json").read_text())
            scores = metrics["validation scores"]
            self.assertEqual(scores["all"]["decisions"], 20)
            self.assertEqual(scores["preflop"]["decisions"] + scores["postflop"]["decisions"], 20)
            self.assertEqual(metrics["data"]["reading-check limits, logits"]["in a batch against alone"], 1.0)
        versions = json.loads((out_dir / "versions.json").read_text())
        self.assertEqual(set(versions["modules, SHA-256"]), set(b5.MODULES))
        head = out_dir / "head_only"
        index = json.loads((head / "numbers" / "index.json").read_text())
        self.assertEqual(index["rows"], 16 + 20)  # the trial's training rows and the validation rows it scores
        self.assertEqual(len(self.lines(head / "predictions_untrained.jsonl")), 20)
        lora = json.loads((out_dir / "lora_4bit_seed3407" / "metrics.json").read_text())
        self.assertEqual(lora["training"]["steps"], 10)
        attempts = lora["training"]["attempts"]
        self.assertEqual([(a["group size"], a["fits"]) for a in attempts], [(8, True)])
        calls = self.lines(out_dir / "lora_4bit_seed3407" / "calls.jsonl")
        widest = [c for c in calls if c["phase"] == "longest prompts"]
        self.assertEqual([c["batch_size"] for c in widest], [8])
        lengths = [len(ids) for ids, example in zip(namespace["ALL_IDS"], namespace["ALL_EXAMPLES"])
                   if example["part"] == "train"]
        self.assertEqual(sorted(widest[0]["word_pieces"], reverse=True), sorted(lengths, reverse=True)[:8])
        self.assertFalse((out_dir / "lora_4bit_seed3407" / "model").exists())  # the trial saves no adapters
        batch = json.loads((out_dir / "batch_metrics.json").read_text())
        self.assertEqual(batch["group size advice"]["group size"], 8)
        forecast = batch["full run forecast"]
        self.assertEqual(set(forecast["compute units by part"]), {"1", "2", "3"})
        self.assertEqual(forecast["cap"], 48.0)
        self.assertTrue(batch["float32 proof reading"]["ran"])
        self.assertEqual(set(batch["setup phases"]), {"download", "float32_proof"})
        self.assertEqual(batch["prompts"]["every row"]["rows"], len(namespace["ROWS"]))
        self.assertEqual(json.loads((out_dir / "finished.json").read_text())["status"], "ok")
        note = self.note(out_dir)
        self.assertEqual((note["status"], note["run"], note["phase"]), ("finished", "rslora_64_seed3407", "metrics"))

    def test_a_full_part_trains_170_steps_and_saves_the_adapters(self):
        out_dir, namespace, released, _, loads, error = self.run_cells("full", part=2)
        self.assertIsNone(error)
        # The last cell released the runtime after the note's last version and finished.json.
        self.assertEqual(released, ["the last cell"])
        self.assertEqual(self.at_release, [{"finished.json": "ok", "stopped.json": [], "note": "finished"}])
        self.assertEqual([kind for kind, _ in loads], ["16-bit"] * 3)
        for seed in pb.SEEDS:
            run = out_dir / f"lora_16bit_seed{seed}"
            metrics = json.loads((run / "metrics.json").read_text())
            self.assertEqual(metrics["training"]["steps"], 170)
            self.assertEqual([a["group size"] for a in metrics["training"]["attempts"]], [8])
            self.assertEqual(metrics["validation scores"]["all"]["decisions"], 20)
            self.assertTrue((run / "model" / "adapter_model.safetensors").exists())
            self.assertEqual(len((run / "train_log.csv").read_text().splitlines()), 1 + 170)
        batch = json.loads((out_dir / "batch_metrics.json").read_text())
        self.assertIsNone(batch["full run forecast"])
        self.assertIsNone(batch["float32 proof reading"])
        note = self.note(out_dir)
        expected = {"status": "finished", "mode": "full", "part": 2, "run": "lora_16bit_seed3409", "method": "lora_16bit",
                    "seed": 3409, "run number": 3, "runs in this notebook": 3, "phase": "metrics",
                    "phase, the notebook's name": "batch_metrics", "training steps done": None, "next note due, utc": None,
                    "card memory in use, MiB": 6000.0, "cap, compute units": 48.0}
        self.assertEqual({key: note[key] for key in expected}, expected)
        self.assertIsInstance(note["last training loss"], float)
        self.assertNotIn("error", note)

    def test_only_seed_3409_runs_just_that_seed_and_finishes(self):
        out_dir, _, released, _, loads, error = self.run_cells("full", part=1, train_steps=3, only=["lora_4bit_seed3409"])
        self.assertIsNone(error)
        self.assertEqual(released, ["the last cell"])
        self.assertEqual([kind for kind, _ in loads], ["4-bit"])
        self.assertEqual(sorted(p.name for p in out_dir.iterdir() if p.is_dir()), ["lora_4bit_seed3409"])
        run = out_dir / "lora_4bit_seed3409"
        self.assertEqual(json.loads((run / "metrics.json").read_text())["seed"], 3409)
        self.assertTrue((run / "model" / "adapter_model.safetensors").exists())
        batch = json.loads((out_dir / "batch_metrics.json").read_text())
        self.assertEqual([r["run"] for r in batch["runs"]], ["lora_4bit_seed3409"])
        self.assertEqual(json.loads((out_dir / "finished.json").read_text())["status"], "ok")

    def test_part_1_records_every_training_and_validation_row(self):
        out_dir, _, _, _, _, error = self.run_cells("full", part=1, train_steps=3)
        self.assertIsNone(error)
        index = json.loads((out_dir / "head_only" / "numbers" / "index.json").read_text())
        self.assertEqual(index["rows"], 40 + 20)
        self.assertEqual(sorted(set(index["parts"])), ["train", "validation"])

    def test_groups_of_8_above_21_gb_make_the_trial_try_groups_of_4(self):
        out_dir, _, _, _, _, error = self.run_cells("trial", peak=lambda rows: 22e9 if rows == 8 else 19e9)
        self.assertIsNone(error)
        metrics = json.loads((out_dir / "rslora_64_seed3407" / "metrics.json").read_text())
        attempts = metrics["training"]["attempts"]
        self.assertEqual([(a["group size"], a["fits"]) for a in attempts], [(8, False), (4, True)])
        self.assertEqual(metrics["data"]["training"]["steps before scoring, every attempt"], 20)
        batch = json.loads((out_dir / "batch_metrics.json").read_text())
        self.assertEqual(batch["group size advice"]["group size"], 4)
        self.assertEqual(batch["full run forecast"]["group size"], 4)

    def test_running_out_of_memory_in_groups_of_8_is_recorded_and_4_goes_on(self):
        out_dir, _, _, _, _, error = self.run_cells("trial", oom_at=lambda method, rows: method == "rslora_64" and rows == 8)
        self.assertIsNone(error)
        attempts = json.loads((out_dir / "rslora_64_seed3407" / "metrics.json").read_text())["training"]["attempts"]
        self.assertIn("out of memory", attempts[0]["out of memory"])
        self.assertEqual([(a["group size"], a["fits"]) for a in attempts], [(8, False), (4, True)])
        for group in (8, 4):
            self.assertTrue((out_dir / "rslora_64_seed3407" / f"train_log_groups{group}.csv").exists())
        batch = json.loads((out_dir / "batch_metrics.json").read_text())
        self.assertEqual(batch["group size advice"]["group size"], 4)
        # The two methods that fit in groups of 8 never tried 4; the forecast still stands, but with
        # the slowdown assumed it cannot say whether the run stays within the cap.
        forecast = batch["full run forecast"]
        how = forecast["seconds per training row, how found"]
        self.assertTrue(how["lora_4bit"].startswith("groups of 8 x 1.000"))
        self.assertEqual(how["rslora_64"], "measured in groups of 4")
        self.assertIsNone(forecast["within the cap"])
        self.assertIn("lora_4bit, lora_16bit ran only in groups of 8", forecast["within the cap, why not known"])

    def test_a_cublas_allocation_failure_in_groups_of_8_counts_as_out_of_memory(self):
        # cuBLAS's own allocation fails as a plain RuntimeError, not torch's OutOfMemoryError.
        def cublas(method, rows):
            if method == "lora_16bit" and rows == 8:
                raise RuntimeError("CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling cublasCreate(handle)")
            return False

        out_dir, _, _, _, _, error = self.run_cells("trial", oom_at=cublas)
        self.assertIsNone(error)
        attempts = json.loads((out_dir / "lora_16bit_seed3407" / "metrics.json").read_text())["training"]["attempts"]
        self.assertIn("CUBLAS_STATUS_ALLOC_FAILED", attempts[0]["out of memory"])
        self.assertEqual([(a["group size"], a["fits"]) for a in attempts], [(8, False), (4, True)])

    def test_another_runtime_error_in_training_stops_the_trial(self):
        def other(method, rows):
            if method == "lora_16bit":
                raise RuntimeError("made-up: a shape that does not match")
            return False

        out_dir, _, released, _, _, error = self.run_cells("trial", oom_at=other)
        self.assertIn("does not match", str(error))
        self.assertEqual(json.loads((out_dir / "finished.json").read_text())["step"], "7 run lora_16bit_seed3407")
        self.assertEqual(released, [True])

    def test_groups_of_4_too_big_ask_joseph(self):
        out_dir, _, _, _, _, error = self.run_cells("trial", peak=lambda rows: 22e9)
        self.assertIsNone(error)
        batch = json.loads((out_dir / "batch_metrics.json").read_text())
        self.assertIsNone(batch["group size advice"]["group size"])
        self.assertIn("ask Joseph", batch["group size advice"]["reason"])
        self.assertIsNone(batch["full run forecast"])

    def test_running_out_of_memory_in_the_full_run_stops_it(self):
        out_dir, _, released, _, _, error = self.run_cells("full", part=3, train_steps=3,
                                                           oom_at=lambda method, rows: True)
        self.assertIn("out of memory", str(error))
        self.assertEqual(json.loads((out_dir / "finished.json").read_text())["step"], "7 run rslora_64_seed3407")
        self.assertEqual(released, [True])

    def test_a_card_too_full_for_the_proof_records_why_and_the_trial_goes_on(self):
        out_dir, _, _, _, loads, error = self.run_cells("trial", free=2e9)  # under the 3 GB margin
        self.assertIsNone(error)
        self.assertNotIn("float32", [kind for kind, _ in loads])
        proof = json.loads((out_dir / "float32_proof.json").read_text())
        self.assertFalse(proof["ran"])
        self.assertIn("did not run", proof["reason"])

    def test_a_reading_mismatch_in_the_proof_stops_the_trial(self):
        import torch

        real = ob.read_last

        def faulty(model, batch_ids, pad_id, letter_ids, features=False, every_position=False):
            scores, hidden = real(model, batch_ids, pad_id, letter_ids, features, every_position)
            if len(batch_ids) > 1 and next(model.parameters()).dtype == torch.float32 and not torch.is_autocast_enabled():
                scores = scores + 0.5  # a made-up padding fault: the batch reads half a logit apart
            return scores, hidden

        out_dir, _, released, downloads, loads, error = self.run_cells("trial", read_last=faulty)
        self.assertIsInstance(error, pb.ReadingMismatch)
        self.assertEqual(json.loads((out_dir / "finished.json").read_text())["step"], "6 the float32 proof reading")
        self.assertEqual([kind for kind, _ in loads], ["float32"])
        self.assertEqual(released, [True])

    def test_the_cap_is_checked_before_every_phase_and_every_call(self):
        seen = []
        real = lr.check_cap

        def spy(*args, **kwargs):
            seen.append(kwargs)
            return real(*args, **kwargs)

        out_dir, _, released, _, _, error = self.run_cells("trial", cap_check=spy)
        self.assertIsNone(error)
        runs = [p.name for p in out_dir.iterdir() if (p / "metrics.json").exists()]
        phases = sum(len(json.loads((out_dir / r / "metrics.json").read_text())["phases"]) for r in runs)
        phases += len(json.loads((out_dir / "batch_metrics.json").read_text())["setup phases"])
        calls = sum(len(self.lines(out_dir / r / "calls.jsonl")) for r in runs)
        self.assertEqual(len(seen), 1 + phases + calls)  # once as the rows are read, then every phase and call
        self.assertTrue(all(k["spent_before"] == 0.0 and k["cap"] == 48.0 for k in seen))

    def test_a_batch_already_at_its_cap_stops_before_the_download(self):
        # 300 seconds at 2.73 units an hour is 0.23 units; with 47.9 spent before, the batch is past 48.
        out_dir, _, released, downloads, _, error = self.run_cells("trial", spent_before=47.9)
        self.assertIn("cap of 48", str(error))
        self.assertEqual(downloads, [])
        record = json.loads((out_dir / "finished.json").read_text())
        self.assertEqual((record["status"], record["step"]), ("failed", "4 read the rows and check the cap"))
        self.assertEqual(released, [True])
        note = self.note(out_dir)
        self.assertEqual((note["status"], note["stopped at step"], note["phase, the notebook's name"]),
                         ("stopped", "4 read the rows and check the cap", "read_rows"))
        self.assertIn("cap of 48", note["error"])

    def test_the_full_run_passes_45_units_under_the_raised_cap_of_48(self):
        # With 44.9 spent before, the first check finds 44.9 + 0.23 = 45.13 units: the old cap of 45
        # stopped there, and the cap of 48 lets the run go on. A made-up stop at the second check
        # ends the test early.
        seen = []
        real = lr.check_cap

        def check_then_stop(*args, **kwargs):
            seen.append((kwargs, real(*args, **kwargs)))
            if len(seen) == 2:
                raise RuntimeError("made-up: stop at the second check")
            return seen[-1][1]

        out_dir, _, released, _, _, error = self.run_cells("full", part=1, spent_before=44.9, cap_check=check_then_stop)
        self.assertIn("made-up: stop at the second check", str(error))
        self.assertEqual([(k["cap"], k["spent_before"]) for k, _ in seen], [(48.0, 44.9)] * 2)
        self.assertTrue(45 < seen[0][1] < 45.5)
        self.assertEqual(json.loads((out_dir / "finished.json").read_text())["status"], "failed")
        self.assertEqual(released, [True])

    def test_reaching_the_cap_mid_training_stops_the_run_and_releases_the_runtime(self):
        seen = []

        def cap_at_the_hundredth_check(*args, **kwargs):
            seen.append(1)
            if len(seen) == 100:
                raise RuntimeError("made-up: the batch reaches its cap of 48")
            return 1.0

        out_dir, _, released, _, _, error = self.run_cells("trial", cap_check=cap_at_the_hundredth_check)
        self.assertIn("cap of 48", str(error))
        record = json.loads((out_dir / "finished.json").read_text())
        self.assertEqual(record["status"], "failed")
        self.assertTrue(record["step"].startswith("7 run "))
        self.assertEqual(released, [True])
        note = self.note(out_dir)
        self.assertEqual((note["status"], note["stopped at step"]), ("stopped", record["step"]))
        self.assertIn("cap of 48", note["error"])

    def stop_at(self, phase_name):
        """A cap check that stops the run as the named phase starts."""
        def check(*args, **kwargs):
            frame = sys._getframe(1)
            while frame is not None:
                if frame.f_code.co_name == "phase" and frame.f_locals.get("name") == phase_name:
                    raise RuntimeError("made-up: the batch reaches its cap of 48")
                frame = frame.f_back
            return 1.0
        return check

    def test_a_stop_before_saving_the_adapters_keeps_the_training_log_and_the_adapters(self):
        out_dir, _, released, _, _, error = self.run_cells("full", part=2, train_steps=3,
                                                           cap_check=self.stop_at("save_adapters"))
        self.assertIn("cap of 48", str(error))
        run = out_dir / "lora_16bit_seed3407"
        calls = self.lines(run / "calls.jsonl")
        self.assertEqual({c["phase"] for c in calls}, {"training"})
        self.check_calls(calls)
        self.assertEqual(len((run / "train_log.csv").read_text().splitlines()), 1 + 3)
        stopped = json.loads((run / "stopped.json").read_text())
        self.assertIn("cap of 48", stopped["error"])
        self.assertNotIn("save_adapters", stopped["phases so far"])  # the check runs before a phase starts
        self.assertFalse((run / "finished.json").exists())
        # The trained adapters wait in out until saved, so the stop still saves them.
        self.assertTrue((run / "model" / "adapter_model.safetensors").exists())
        self.assertIn("model", stopped["saved"])
        self.assertFalse((run / "predictions.jsonl").exists())
        self.assertEqual(json.loads((out_dir / "finished.json").read_text())["step"], "7 run lora_16bit_seed3407")
        self.assertEqual(released, [True])

    def test_a_stop_while_scoring_keeps_the_trained_adapters(self):
        # The adapters are saved before the reading check and the scoring, so a stop at the cap
        # during the scoring loses no training.
        in_scoring = []

        def stop_in_scoring(*args, **kwargs):
            frame = sys._getframe(1)
            while frame is not None and frame.f_code.co_name != "score_calls":
                frame = frame.f_back
            if frame is not None:
                in_scoring.append(1)
                if len(in_scoring) == 4:  # the fourth call of the scoring loop
                    raise RuntimeError("made-up: the batch reaches its cap of 48")
            return 1.0

        out_dir, _, released, _, _, error = self.run_cells("full", part=2, train_steps=3, cap_check=stop_in_scoring)
        self.assertIn("cap of 48", str(error))
        run = out_dir / "lora_16bit_seed3407"
        self.assertTrue((run / "model" / "adapter_model.safetensors").exists())
        stopped = json.loads((run / "stopped.json").read_text())
        self.assertIn("save_adapters", stopped["phases so far"])
        self.assertIn("scoring", stopped["phases so far"])
        self.assertFalse((run / "finished.json").exists())
        self.assertEqual(released, [True])

    def test_a_stop_before_saving_the_numbers_still_saves_them(self):
        import numpy as np

        out_dir, _, _, _, _, error = self.run_cells("full", part=1, cap_check=self.stop_at("save_numbers"))
        self.assertIn("cap of 48", str(error))
        index = json.loads((out_dir / "head_only" / "numbers" / "index.json").read_text())
        self.assertEqual(index["rows"], 40 + 20)
        self.assertEqual(np.load(out_dir / "head_only" / "numbers" / "layer16.npy").shape, (60, TINY_4B["hidden"]))
        self.assertTrue((out_dir / "head_only" / "stopped.json").exists())
        self.assertFalse((out_dir / "head_only" / "predictions_untrained.jsonl").exists())

    def test_a_save_of_the_numbers_that_fails_twice_still_writes_stopped_json(self):
        def failing_save(*args, **kwargs):
            raise OSError("made-up: the Drive folder is full")

        with mock.patch.object(pb, "save_numbers", failing_save):
            out_dir, _, released, _, _, error = self.run_cells("full", part=1)
        self.assertIn("Drive folder is full", str(error))  # the first failure, in the save_numbers phase
        run = out_dir / "head_only"
        stopped = json.loads((run / "stopped.json").read_text())
        self.assertIn("Drive folder is full", stopped["error"])
        self.assertIn("Drive folder is full", stopped["error while saving the work"])  # the second failure
        self.assertIn("save_numbers", stopped["phases so far"])
        self.assertIn("calls.jsonl", stopped["saved"])
        self.assertTrue((out_dir / "power_trace.csv").exists())  # written before the numbers' second try
        self.assertFalse((run / "finished.json").exists())
        self.assertEqual(released, [True])

    def test_a_failure_in_a_run_releases_the_runtime_once_after_finished_json_and_stopped_json(self):
        # Request 349: the release comes after the note's last version, finished.json and the
        # stopped run's stopped.json, and only once: the guard releases, and the last cell's
        # finally block sees it has.
        out_dir, _, released, _, _, error = self.run_cells("full", part=2, train_steps=3, cap_check=self.stop_at("scoring"))
        self.assertIn("cap of 48", str(error))
        self.assertEqual(released, [True])
        self.assertEqual(self.at_release, [{"finished.json": "failed", "stopped.json": ["lora_16bit_seed3407"],
                                            "note": "stopped"}])
        self.assertFalse((out_dir / "lora_16bit_seed3408").exists())  # no later run started

    def test_an_error_after_the_metrics_still_releases_the_runtime(self):
        def unmount():
            raise OSError("made-up: Drive would not flush")

        out_dir, _, released, _, _, error = self.run_cells("full", part=2, train_steps=3, unmount=unmount)
        self.assertIn("Drive would not flush", str(error))
        self.assertEqual(released, ["the last cell"])
        self.assertEqual(self.at_release, [{"finished.json": "ok", "stopped.json": [], "note": "finished"}])

    def test_a_stop_typed_by_the_user_leaves_the_runtime_on(self):
        def typed_stop_in_scoring(*args, **kwargs):  # the user presses Stop as the first run scores
            frame = sys._getframe(1)
            while frame is not None:
                if frame.f_code.co_name == "phase" and frame.f_locals.get("name") == "scoring":
                    raise KeyboardInterrupt
                frame = frame.f_back
            return 1.0

        out_dir, _, released, _, _, error = self.run_cells("full", part=2, train_steps=3, cap_check=typed_stop_in_scoring)
        self.assertIsInstance(error, KeyboardInterrupt)
        self.assertEqual(released, [])
        self.assertTrue((out_dir / "lora_16bit_seed3407" / "model" / "adapter_model.safetensors").exists())
        self.assertEqual(json.loads((out_dir / "finished.json").read_text())["status"], "failed")
        self.assertEqual(json.loads((out_dir / "heartbeat.json").read_text())["status"], "stopped")

    def test_a_stop_mid_training_keeps_the_calls_it_made(self):
        out_dir, _, _, _, _, error = self.run_cells("full", part=3, train_steps=3, cap_check=self.stop_at("scoring"))
        self.assertIn("cap of 48", str(error))
        calls = self.lines(out_dir / "rslora_64_seed3407" / "calls.jsonl")
        self.assertEqual(len(calls), 9)  # 40 rows make steps of 4, 1 and 4 groups of 8
        self.assertFalse((out_dir / "rslora_64_seed3407" / "predictions.jsonl").exists())

    def test_without_the_energy_counter_the_run_uses_the_power_trace(self):
        out_dir, _, released, _, _, error = self.run_cells("trial", nvml=FakeNvml(fail_init=True))
        self.assertIsNone(error)
        metrics = json.loads((out_dir / "lora_16bit_seed3407" / "metrics.json").read_text())
        self.assertFalse(metrics["energy counter"]["available"])
        self.assertEqual(metrics["this run, all phases"]["co2 from"], "the power trace")
        calls = self.lines(out_dir / "lora_16bit_seed3407" / "calls.jsonl")
        self.assertTrue(all(c["card_energy_j, power trace"] is not None for c in calls))


class CommandLineTests(unittest.TestCase):
    def test_it_writes_both_notebooks_and_refuses_bad_settings(self):
        script = str(ROOT / "decision_model" / "build_notebook_batch5.py")
        with tempfile.TemporaryDirectory() as name:
            ok = subprocess.run([sys.executable, "-I", script, "--rows-sha256", "AB" * 32, "--part", "2",
                                 "--group-size", "4", "--units-spent-before", "3.5", "--out", name],
                                capture_output=True, text=True)
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertEqual(sorted(p.name for p in Path(name).iterdir()),
                             ["decision_model_batch5_full_part2.ipynb", b5.notebook_name("trial")])
            self.assertEqual(b5.notebook_name("full", 2), "decision_model_batch5_full_part2.ipynb")
            full = (Path(name) / b5.notebook_name("full", 2)).read_text()
            for text in ("PART = 2", "GROUP_SIZE = 4", "COMPUTE_UNITS_SPENT_BEFORE = 3.5"):
                self.assertIn(text, full)
        for bad in (["--rows-sha256", "1234"], ["--part", "4"], ["--group-size", "16"], ["--units-spent-before", "48"],
                    ["--mode", "heldout_alone"]):
            with tempfile.TemporaryDirectory() as name:
                args = {"--rows-sha256": "AB" * 32}
                args.update(dict(zip(bad[::2], bad[1::2])))
                run = subprocess.run([sys.executable, "-I", script, *[x for kv in args.items() for x in kv], "--out", name],
                                     capture_output=True, text=True)
                self.assertNotEqual(run.returncode, 0, bad)
                self.assertEqual(list(Path(name).iterdir()), [])

    def test_only_writes_one_notebook_under_its_own_name(self):
        script = str(ROOT / "decision_model" / "build_notebook_batch5.py")
        with tempfile.TemporaryDirectory() as name:
            ok = subprocess.run([sys.executable, "-I", script, "--rows-sha256", "AB" * 32, "--units-spent-before", "13.45",
                                 "--only", "lora_4bit_seed3409", "--out", name], capture_output=True, text=True)
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertEqual([p.name for p in Path(name).iterdir()],
                             ["decision_model_batch5_full_part1_lora_4bit_seed3409.ipynb"])
            saved = (Path(name) / "decision_model_batch5_full_part1_lora_4bit_seed3409.ipynb").read_text(encoding="utf-8")
            self.assertEqual(saved, bn.text_of(b5.build("full", "ab" * 32, 1, 8, 13.45, ["lora_4bit_seed3409"])))
        for bad in (["--only", "lora_4bit_seed3409", "--mode", "trial"], ["--only", "lora_16bit_seed3409"],
                    ["--only", "lora_4bit_seed3409", "--part", "2"]):
            with tempfile.TemporaryDirectory() as name:
                run = subprocess.run([sys.executable, "-I", script, "--rows-sha256", "AB" * 32, *bad, "--out", name],
                                     capture_output=True, text=True)
                self.assertNotEqual(run.returncode, 0, bad)
                self.assertEqual(list(Path(name).iterdir()), [])

    def test_mode_writes_only_the_notebook_named(self):
        # The full run is rebuilt with the units spent before it; the trial notebook beside it keeps
        # the settings it was built with.
        script = str(ROOT / "decision_model" / "build_notebook_batch5.py")
        with tempfile.TemporaryDirectory() as name:
            trial = Path(name) / b5.notebook_name("trial")
            trial.write_text("the trial notebook as built", encoding="utf-8")
            ok = subprocess.run([sys.executable, "-I", script, "--rows-sha256", "AB" * 32, "--mode", "full",
                                 "--units-spent-before", "0.74", "--out", name], capture_output=True, text=True)
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertEqual(trial.read_text(encoding="utf-8"), "the trial notebook as built")
            full = (Path(name) / b5.notebook_name("full")).read_text(encoding="utf-8")
            self.assertEqual(full, bn.text_of(b5.build("full", "ab" * 32, 1, 8, 0.74)))


if __name__ == "__main__":
    unittest.main()
