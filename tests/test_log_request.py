"""Tests for tools/log_request.py, the request log's command. No model, no network.

    uvx --offline --with pandas --with numpy --with matplotlib python -I -m unittest discover -s tests

The real request log and state page are private and live outside this repository.
Each test writes made-up ones to a temporary folder and passes it as DM_LOG_DIR.
"""

import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "tools" / "log_request.py"
REQUESTS_NAME = "requests_decision_models_12-13-2026-rev01.md"
STATE_NAME = "state_decision_models_12-13-2026-rev01.md"
MARKER = "<!-- newest first: entries go below this line -->"
NEXT_RE = re.compile(r"^\*\*Next request number:\*\* (\d+)$", re.M)
LAST_RE = re.compile(r"^\*\*Last logged:\*\* (.*)$", re.M)
LISTING = f"# Requests\n\n{MARKER}\n\n**REQUEST 11 DONE 01 Jan 00:00 UTC (4:00 PM PST 31 Dec):** A made-up older entry.\n"
STATE_TEXT = """# State

**Next request number:** 12
**Last logged:** 01 Jan 00:00 UTC (4:00 PM PST 31 Dec), request 11 DONE

Made-up text below the two lines.
"""


def next_number(state_text: str) -> int:
    found = NEXT_RE.findall(state_text)
    if len(found) != 1:
        raise AssertionError(f"expected one 'Next request number' line, found {len(found)}")
    return int(found[0])


def first_entry(listing: str) -> str:
    """Return the first non-empty line below the marker."""
    below = listing.split(MARKER, 1)[1]
    return next(line for line in below.splitlines() if line.strip())


def clean_env() -> dict[str, str]:
    """The test's environment without any log path of the caller."""
    return {k: v for k, v in os.environ.items() if k not in ("DM_LOG_DIR", "DM_REQUESTS", "DM_STATE")}


class TestLogRequest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.requests = Path(tmp.name) / REQUESTS_NAME
        self.state = Path(tmp.name) / STATE_NAME
        self.requests.write_text(LISTING, encoding="utf-8")
        self.state.write_text(STATE_TEXT, encoding="utf-8")
        self.env = clean_env()
        self.env["DM_LOG_DIR"] = tmp.name

    def run_log(self, *args: str, stdin: str | None = None, env=None) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-I", str(SCRIPT), *args],
            input=stdin, env=self.env if env is None else env,
            capture_output=True, text=True, timeout=60,
        )

    def test_new_entry_lands_under_the_marker_and_the_number_rises(self):
        before = next_number(self.state.read_text(encoding="utf-8"))
        done = self.run_log("new", "-", stdin="Joseph's made-up test request,\n  on two lines.")
        self.assertEqual(done.returncode, 0, done.stderr)

        listing = self.requests.read_text(encoding="utf-8")
        self.assertEqual(listing.count(MARKER), 1)
        entry = first_entry(listing)
        self.assertRegex(entry, rf"^\*\*UPDATE \d\d \w{{3}} \d\d:\d\d UTC \(.+\)\. REQUEST {before}:\*\* ")
        self.assertIn("Joseph's made-up test request, on two lines.", entry)
        self.assertTrue(entry.endswith(f"Next request number {before + 1}."), entry)
        self.assertEqual(done.stdout.strip(), entry)
        self.assertEqual(listing.replace(f"{MARKER}\n\n{entry}", MARKER, 1), LISTING)

        state = self.state.read_text(encoding="utf-8")
        self.assertEqual(next_number(state), before + 1)
        self.assertTrue(LAST_RE.search(state).group(1).endswith(f", request {before}"))

        again = self.run_log("new", "A second made-up request.")
        self.assertEqual(again.returncode, 0, again.stderr)
        self.assertIn(f"REQUEST {before + 1}:**", first_entry(self.requests.read_text(encoding="utf-8")))
        self.assertEqual(next_number(self.state.read_text(encoding="utf-8")), before + 2)

    def test_note_adds_an_entry_and_keeps_the_number(self):
        before = next_number(self.state.read_text(encoding="utf-8"))
        done = self.run_log("note", str(before - 1), "DONE", "A made-up note.")
        self.assertEqual(done.returncode, 0, done.stderr)
        entry = first_entry(self.requests.read_text(encoding="utf-8"))
        self.assertRegex(entry, rf"^\*\*REQUEST {before - 1} DONE \d\d \w{{3}} \d\d:\d\d UTC \(.+\):\*\* A made-up note\.$")
        state = self.state.read_text(encoding="utf-8")
        self.assertEqual(next_number(state), before)
        self.assertTrue(LAST_RE.search(state).group(1).endswith(f", request {before - 1} DONE"))

    def test_a_dry_run_writes_nothing(self):
        done = self.run_log("--dry-run", "new", "A made-up request.")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("REQUEST 12:** A made-up request. Next request number 13.", done.stdout)
        self.assertEqual(self.requests.read_text(encoding="utf-8"), LISTING)
        self.assertEqual(self.state.read_text(encoding="utf-8"), STATE_TEXT)

    def test_without_a_log_folder_it_stops(self):
        # No default: the logs are private and this repository is public.
        done = self.run_log("new", "A made-up request.", env=clean_env())
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("DM_LOG_DIR", done.stderr)

    def test_a_folder_without_the_logs_stops(self):
        with tempfile.TemporaryDirectory() as empty:
            done = self.run_log("new", "A made-up request.", env={**clean_env(), "DM_LOG_DIR": empty})
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("DM_LOG_DIR holds no", done.stderr)

    def test_the_two_path_overrides_win_over_the_folder(self):
        env = {**clean_env(), "DM_LOG_DIR": "/nonexistent",
               "DM_REQUESTS": str(self.requests), "DM_STATE": str(self.state)}
        done = self.run_log("new", "A made-up request.", env=env)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(next_number(self.state.read_text(encoding="utf-8")), 13)

    def test_no_working_log_is_committed_here(self):
        prefixes = ("requests_", "state_", "handoff_", "new_session_prompt_", "workflow_plan_")
        found = [p.name for p in (ROOT / "records").iterdir() if p.name.startswith(prefixes)]
        self.assertEqual(found, [])

    def test_a_missing_marker_stops_without_writing(self):
        self.requests.write_text("# Requests\n\nno marker here\n", encoding="utf-8")
        state_before = self.state.read_bytes()
        done = self.run_log("new", "A made-up request.")
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("marker", done.stderr)
        self.assertEqual(self.requests.read_text(encoding="utf-8"), "# Requests\n\nno marker here\n")
        self.assertEqual(self.state.read_bytes(), state_before)


if __name__ == "__main__":
    unittest.main()
