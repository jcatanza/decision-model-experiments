"""Tests for batch 4's step guard, step_guard.StopOnFailure. They need nothing beyond Python.

    python3 -I -m unittest discover -s tests -p test_step_guard.py
"""

import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from decision_model import step_guard as sg  # noqa: E402

STEP_2, STEP_3 = "2 mount Drive and check the rows files", "3 install the pinned packages"


class StopOnFailureTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.folder)
        self.events = []
        self.output = io.StringIO()

    def guard(self, mounted=False, out_dir=None, fallback=True):
        return sg.StopOnFailure(
            out_dir or self.folder / "drive" / "run",
            is_mounted=lambda: mounted,
            fallback_dir=self.folder / "run_record" if fallback else None,
            flush=lambda: self.events.append("flush"),
            release=lambda: self.events.append("release"),
        )

    def fail_step_2(self, guard, error):
        with self.assertRaises(type(error)) as caught, contextlib.redirect_stdout(self.output):
            with guard.step(STEP_2):
                raise error
        self.assertIs(caught.exception, error)  # the step's own error reaches the cell

    def test_a_failure_without_drive_prints_the_record_then_releases_the_runtime(self):
        # The trial rerun of 15 December 2026: Drive did not mount, so finished.json could only go
        # to the runtime's own disk, and the old guard left the runtime running.
        guard = self.guard(mounted=False)
        self.fail_step_2(guard, ValueError("mount failed"))
        record = json.loads((self.folder / "run_record" / "finished.json").read_text())
        self.assertEqual((record["status"], record["step"]), ("failed", STEP_2))
        self.assertIn("ValueError: mount failed", record["error"])
        printed = self.output.getvalue()
        self.assertIn(json.dumps(record, indent=1, ensure_ascii=False), printed)  # nothing depends on the lost disk
        self.assertLess(printed.index('"status": "failed"'), printed.index("Releasing the runtime"))
        self.assertTrue(printed.rstrip().endswith("Releasing the runtime, so it stops costing compute units."))
        self.assertEqual(self.events, ["flush", "release"])
        self.assertFalse((self.folder / "drive").exists())

    def test_a_failure_with_drive_writes_to_drive_flushes_then_releases(self):
        guard = self.guard(mounted=True)
        self.fail_step_2(guard, ValueError("wrong fingerprint"))
        self.assertEqual(json.loads((self.folder / "drive" / "run" / "finished.json").read_text())["step"], STEP_2)
        self.assertEqual(self.events, ["flush", "release"])

    def test_after_a_failure_no_later_step_starts_and_each_names_the_failed_step_s_error(self):
        guard = self.guard()
        error = ValueError("mount failed")
        self.fail_step_2(guard, error)
        ran = []
        for name in (STEP_3, "4 read the rows and define the recording"):
            with self.assertRaises(RuntimeError) as caught, contextlib.redirect_stdout(self.output):
                with guard.step(name):
                    ran.append(name)
            self.assertEqual(
                str(caught.exception),
                f"Step {STEP_2!r} failed, so step {name!r} does not start. "
                f"Step {STEP_2!r}'s error: ValueError: mount failed",
            )
            self.assertIs(caught.exception.__cause__, error)
        self.assertEqual(ran, [])
        self.assertEqual(self.events, ["flush", "release"])  # released once, at the failure
        record = json.loads((self.folder / "run_record" / "finished.json").read_text())
        self.assertEqual(record["step"], STEP_2)  # the first failure's record stays

    def test_a_stop_typed_by_the_user_releases_nothing_and_leaves_later_steps_free(self):
        guard = self.guard()
        self.fail_step_2(guard, KeyboardInterrupt())
        self.assertEqual(self.events, ["flush"])
        self.assertIn("The runtime is still on", self.output.getvalue())
        self.assertEqual(json.loads((self.folder / "run_record" / "finished.json").read_text())["step"], STEP_2)
        ran = []
        with contextlib.redirect_stdout(self.output):
            with guard.step("6 gather the batch's metrics and write them"):  # by hand, to save what finished
                ran.append(True)
        self.assertEqual(ran, [True])

    def test_a_record_that_cannot_be_written_still_releases_the_runtime(self):
        blocker = self.folder / "a_file"
        blocker.write_text("not a folder")
        guard = self.guard(mounted=True, out_dir=blocker / "run")
        self.fail_step_2(guard, ValueError("mount failed"))
        self.assertIn("finished.json, written to nowhere, because it could not be written", self.output.getvalue())
        self.assertEqual(self.events, ["flush", "release"])

    def test_a_good_run_releases_nothing_and_finishes_ok(self):
        guard = self.guard(mounted=True)
        with contextlib.redirect_stdout(self.output):
            for name in (STEP_2, STEP_3):
                with guard.step(name):
                    pass
            guard.finish_ok()
        self.assertEqual(json.loads((self.folder / "drive" / "run" / "finished.json").read_text())["status"], "ok")
        self.assertEqual(self.events, [])
        self.assertEqual(self.output.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
