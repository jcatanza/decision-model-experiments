"""Tests for the home-path check of tools/precheck.py. No git, no network.

    uvx --offline --with pandas --with numpy --with matplotlib python -I -m unittest discover -s tests

Claude Code names each project's folder under ~/.claude/projects after the
project's full path, with every character other than a letter or a digit turned
into a dash, so the folder's name holds the user name in dashed form. These tests
check that the home-path check finds that dashed form as well as the plain one,
and that it passes a placeholder in place of the user name and ordinary words.

Every test path is built from pieces, so that this file does not match the
check it tests; the last test makes sure of that.
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import precheck  # noqa: E402

NAME = "alice"  # a made-up user name
SLASH = "/"
BACKSLASH = "\\"


def dashed(*parts: str) -> str:
    """Join parts with dashes, as Claude Code does when it names a project folder."""
    return "-".join(parts)


def memory_folder(project: str) -> str:
    """A memory folder path of the shape the records held, for a project under the home folder."""
    return "~/.claude/projects/" + dashed("", "home", NAME, "projects", project) + "/memory/"


class TestHomePathPattern(unittest.TestCase):
    def assert_found(self, text: str) -> None:
        self.assertNotEqual(precheck.HOME_PATH_RE.findall(text), [], text)

    def assert_not_found(self, text: str) -> None:
        self.assertEqual(precheck.HOME_PATH_RE.findall(text), [], text)

    def test_the_plain_forms_still_count(self):
        for text in (
            SLASH.join(["", "home", NAME, "projects"]),
            SLASH.join(["", "mnt", "c", "Users", NAME]),
            "C:" + BACKSLASH + "Users" + BACKSLASH + NAME,
            "c:" + BACKSLASH * 2 + "users" + BACKSLASH * 2 + NAME,
            "C:" + SLASH + "Users" + SLASH + NAME,
            BACKSLASH * 2 + "wsl.localhost" + BACKSLASH + "Ubuntu",
        ):
            with self.subTest(text=text):
                self.assert_found(text)

    def test_the_dashed_forms_count(self):
        for text in (
            dashed("", "home", NAME, "projects", "decision", "model", "experiments"),
            dashed("", "mnt", "c", "Users", NAME, "Documents"),
            dashed("C", "", "Users", NAME, "projects"),
            dashed("", "", "wsl", "localhost", "Ubuntu", "home", NAME),
            dashed("", "", "wsl", "", "Ubuntu", "home", NAME),  # the dollar sign after wsl becomes a dash
        ):
            with self.subTest(text=text):
                self.assert_found(text)

    def test_the_dashed_forms_count_in_any_letter_case(self):
        for text in (
            dashed("", "HOME", "Alice", "x"),
            dashed("", "MNT", "D", "USERS", "Alice"),
            dashed("c", "", "users", "Alice"),
            dashed("", "", "WSL", "localhost"),
        ):
            with self.subTest(text=text):
                self.assert_found(text)

    def test_the_shapes_the_records_held_count(self):
        # The memory folder inside backticks, inside brackets and at a sentence's end.
        for text in (
            "search the names in `" + memory_folder("an-earlier-project") + "`).",
            "a project memory (" + memory_folder("decision-model-experiments").rstrip("/") + ").",
            "and a 16-line index to " + memory_folder("decision-model-experiments") + ".",
            "| Memory, the only copy | `" + memory_folder("decision-model-experiments") + "` |",
            "CONFIDENTIAL_NAMES_FILE=" + memory_folder("x") + "names.md python3 -I tools/precheck.py",
        ):
            with self.subTest(text=text):
                self.assert_found(text)

    def test_a_placeholder_in_place_of_the_user_name_passes(self):
        for text in (
            "~/.claude/projects/" + dashed("", "home", "<user>", "projects", "x") + "/memory/",
            "~/.claude/projects/<this project's memory folder>",
            dashed("", "mnt", "c", "Users", "<user>"),
            dashed("C", "", "Users", "<user>", "projects"),
        ):
            with self.subTest(text=text):
                self.assert_not_found(text)

    def test_ordinary_words_pass(self):
        for text in (
            "take-home pay and take-home-pay",
            "a stay-at-home-parent",
            "home-field advantage for the home team",
            "the home-and-away series",
            "~/projects/decision-model-experiments",
            "Ubuntu-home-" + NAME,  # a letter before the dash; a whole share path counts by its wsl part
            "a dash-mnt-c-users-x word",
            "abc--users-x and nsc--wsl-x",
            "run it with --home-dir and ---wsl-x",  # a dash before the first dash
        ):
            with self.subTest(text=text):
                self.assert_not_found(text)


class TestCheckHomePaths(unittest.TestCase):
    def test_a_dashed_path_in_an_added_line_fails_the_check(self):
        line = precheck.AddedLine("records/notes.md", 7, "copied to `" + memory_folder("x") + "`")
        result = precheck.check_home_paths(precheck.Changes(lines=[line]))
        self.assertFalse(result.passed)
        self.assertEqual(result.detail, "1 hits in 1 places")
        self.assertIn("records/notes.md:7:", result.output)

    def test_a_dashed_path_in_a_file_path_fails_the_check(self):
        path = "notes/" + dashed("", "home", NAME, "projects", "x") + "/memory.md"
        result = precheck.check_home_paths(precheck.Changes(paths=[path]))
        self.assertFalse(result.passed)
        self.assertIn("in the file path", result.output)

    def test_masked_lines_pass_the_check(self):
        masked = "~/.claude/projects/" + dashed("", "home", "<user>", "projects", "x") + "/memory/"
        line = precheck.AddedLine("records/notes.md", 7, "copied to `" + masked + "`")
        result = precheck.check_home_paths(precheck.Changes(lines=[line], paths=["records/notes.md"]))
        self.assertTrue(result.passed, result.output)
        self.assertEqual(result.detail, "no home paths")


class TestTheseFilesPassTheirOwnCheck(unittest.TestCase):
    def test_precheck_and_this_test_file_hold_no_home_path(self):
        for path in (ROOT / "tools" / "precheck.py", Path(__file__)):
            with self.subTest(file=path.name):
                text = path.read_text(encoding="utf-8")
                self.assertEqual(precheck.HOME_PATH_RE.findall(text), [])


if __name__ == "__main__":
    unittest.main()
