"""Tests that the check scripts in tools/ still name the same data folders. No data read.

    uvx --offline --with pandas --with numpy --with matplotlib python -I -m unittest discover -s tests

The scripts take every data folder from the command line. The home folder appears
only in their usage text, written as "~" so that no home-folder path is committed.
A shell expands "~/data/x" to the home folder's data/x, the folder the usage text
named before.
"""

import ast
import os
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS = ROOT / "tools"

# The data folders each script's usage text names, relative to the home folder.
EXPECTED = {
    "crowd_forecast_check.py": ["data/forecasting/manifold_dumps_2024-07"],
    "forecastbench_count.py": ["data/forecasting/forecastbench_2026-12-21"],
    "forecastbench_practice_check.py": [
        "data/forecasting/forecastbench_2026-12-21", "data/models/all-MiniLM-L6-v2",
        "data/forecasting/forecastbench_embeddings", "data/forecasting/forecastbench_2026-12-21",
        "data/forecasting/forecastbench_embeddings"],
    "pokerbench_data_check.py": ["data/pokerbench"],
    "pokerbench_fingerprint_check.py": ["data/pokerbench"],
    "sprout_knn_check.py": ["data/sprout", "data/models/all-MiniLM-L6-v2", "data/sprout_embeddings"],
    "sprout_rule_check.py": ["data/sprout"],
}
TILDE_RE = re.compile(r"~/data/[^\s\\]+")
# The repository's own home-path check, so that the two cannot drift apart.
sys.path.insert(0, str(TOOLS))
from precheck import HOME_PATH_RE as HOME_RE  # noqa: E402


def read_module(name: str) -> tuple[str, list[str]]:
    """Return a script's module docstring and every other string constant in its code."""
    tree = ast.parse((TOOLS / name).read_text(encoding="utf-8"))
    doc = ast.get_docstring(tree, clean=False) or ""
    others = [
        node.value for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value != doc
    ]
    return doc, others


class TestToolPaths(unittest.TestCase):
    def test_usage_text_names_the_same_folders(self):
        for name, folders in EXPECTED.items():
            with self.subTest(script=name):
                doc, _ = read_module(name)
                found = TILDE_RE.findall(doc)
                self.assertEqual(found, [f"~/{folder}" for folder in folders])
                for word, folder in zip(found, folders):
                    self.assertEqual(Path(os.path.expanduser(word)), Path.home() / folder)

    @unittest.skipUnless(shutil.which("sh"), "needs a POSIX shell")
    def test_a_shell_expands_the_usage_words_to_the_home_folder(self):
        for name, folders in EXPECTED.items():
            with self.subTest(script=name):
                words = TILDE_RE.findall(read_module(name)[0])
                done = subprocess.run(
                    ["sh", "-c", 'printf "%s\\n" ' + " ".join(words)],
                    env={**os.environ, "HOME": str(Path.home())},
                    capture_output=True, text=True, timeout=30, check=True,
                )
                self.assertEqual([Path(line) for line in done.stdout.splitlines()],
                                 [Path.home() / folder for folder in folders])

    def test_the_code_takes_data_folders_only_from_the_command_line(self):
        # The data folders, as paths; a model's Hugging Face name such as
        # "sentence-transformers/all-MiniLM-L6-v2" is not a folder and may appear.
        folders = {folder for listed in EXPECTED.values() for folder in listed}
        for name in EXPECTED:
            with self.subTest(script=name):
                _, others = read_module(name)
                for text in others:
                    self.assertNotIn("~/", text)
                    for folder in folders:
                        self.assertNotIn(folder, text)

    def test_no_script_writes_out_a_home_folder(self):
        for path in sorted(TOOLS.glob("*.py")):
            with self.subTest(script=path.name):
                self.assertEqual(HOME_RE.findall(path.read_text(encoding="utf-8")), [])


if __name__ == "__main__":
    unittest.main()
