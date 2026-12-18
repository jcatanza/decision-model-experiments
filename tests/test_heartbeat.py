"""Tests for batch 5's progress note, heartbeat.json. A fake clock sets the note's times; a
temporary folder stands in for the run's Drive folder."""

import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from decision_model import heartbeat as hb  # noqa: E402

START = 1_797_400_000.0  # 2026-12-16 05:46:40 UTC


class FakeClock:
    def __init__(self, now=START):
        self.now = now

    def __call__(self):
        return self.now


def wait_for(condition, seconds=5.0):
    """Poll until condition() holds; the note's thread writes on its own time."""
    deadline = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("the condition did not hold in time")
        time.sleep(0.01)


class NoteCase(unittest.TestCase):
    """A fake clock, a fake Drive folder and a heartbeat for each test."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "full_part2_12-18-2026_200000UTC"
        self.folder.mkdir()
        self.clock = FakeClock()
        self.logged = []

    def heartbeat(self, **changes):
        settings = dict(
            mode="full", part=2, runs=["lora_16bit_seed3407", "lora_16bit_seed3408", "lora_16bit_seed3409"],
            start=START, cu_per_hour=2.70, spent_before=17.86, cap=45.0, memory=lambda: 17000.0,
            clock=self.clock, log=self.logged.append,
        )
        settings.update(changes)
        beat = hb.Heartbeat(self.folder, **settings)
        self.addCleanup(beat.stop, hb.STOPPED)
        return beat

    def note(self):
        return json.loads((self.folder / hb.NOTE_NAME).read_text(encoding="utf-8"))


class NoteTests(NoteCase):
    def test_a_note_says_where_the_run_is(self):
        beat = self.heartbeat()
        beat.begin_run("lora_16bit_seed3408", "lora_16bit", 3408)
        self.clock.now = START + 540
        beat.phase("training, groups of 8")
        log = [{"step": n, "loss": 1.5 - n / 100} for n in range(1, 58)]
        beat.watch_training(log, 170)
        self.clock.now = START + 600
        self.assertTrue(beat.write())
        note = self.note()
        expected = {
            "status": "running", "utc": "2026-12-16 05:56:40", "next note due, utc": "2026-12-16 06:01:40",
            "mode": "full", "part": 2, "run": "lora_16bit_seed3408", "method": "lora_16bit", "seed": 3408,
            "run number": 2, "runs in this notebook": 3, "phase": "training",
            "phase, the notebook's name": "training, groups of 8", "training steps done": 57,
            "training steps, total": 170, "cap, compute units": 45.0, "card memory in use, MiB": 17000.0,
            "notes written": 1, "failed writes": 0,
        }
        self.assertEqual({key: note[key] for key in expected}, expected)
        # 10 minutes at 2.70 units an hour is 0.45 units; the batch had 17.86 before.
        self.assertAlmostEqual(note["elapsed minutes"], 10.0)
        self.assertAlmostEqual(note["minutes in this phase"], 1.0)
        self.assertAlmostEqual(note["last training loss"], 0.93)
        self.assertAlmostEqual(note["compute units, this notebook, by its clock"], 0.45)
        self.assertAlmostEqual(note["compute units, batch so far"], 18.31)
        self.assertNotIn("error", note)
        self.assertEqual(sorted(p.name for p in self.folder.iterdir()), [hb.NOTE_NAME])  # no temporary file left

        # Out of training, the step goes, and the run's last loss stays.
        log.append({"step": 58, "loss": 0.5})
        beat.phase("scoring")
        beat.write()
        note = self.note()
        self.assertEqual((note["phase"], note["training steps done"], note["training steps, total"]), ("scoring", None, None))
        self.assertEqual((note["last training loss"], note["notes written"]), (0.5, 2))
        # A new run starts with no loss.
        beat.begin_run("lora_16bit_seed3409", "lora_16bit", 3409)
        beat.phase("load")
        beat.write()
        note = self.note()
        self.assertEqual((note["run number"], note["phase"], note["last training loss"]), (3, "load", None))

    def test_before_the_first_run_the_note_says_setup(self):
        beat = self.heartbeat(memory=None, cu_per_hour=None)
        beat.write()
        note = self.note()
        self.assertEqual((note["phase"], note["run"], note["run number"]), ("setup", None, None))
        self.assertIsNone(note["card memory in use, MiB"])
        self.assertIsNone(note["compute units, this notebook, by its clock"])
        self.assertIsNone(note["compute units, batch so far"])

    def test_the_kinds_of_phase(self):
        for label, kind in (("training, groups of 4", "training"), ("save_adapters", "saving"),
                            ("save_numbers", "saving"), ("reading_check_after_training", "reading check"),
                            ("download", "setup"), ("batch_metrics", "metrics"), ("something new", "something new")):
            self.assertEqual(hb.phase_kind(label), kind)

    def test_a_failed_write_is_logged_counted_and_skipped(self):
        beat = self.heartbeat()
        self.assertTrue(beat.write())
        first = (self.folder / hb.NOTE_NAME).read_text(encoding="utf-8")
        self.clock.now += 300
        real = Path.write_text

        def half_then_fail(path, text, *args, **kwargs):
            real(path, text[: len(text) // 2], *args, **kwargs)
            raise OSError("made-up: Drive is full")

        with mock.patch.object(Path, "write_text", half_then_fail):
            self.assertFalse(beat.write())
        # The reader still sees the whole first note, never half of the second.
        self.assertEqual((self.folder / hb.NOTE_NAME).read_text(encoding="utf-8"), first)
        self.assertEqual(beat.counts(), {"notes written": 1, "failed writes": 1})
        self.assertEqual(len(self.logged), 1)
        self.assertIn("Drive is full", self.logged[0])
        self.assertTrue(beat.write())
        note = self.note()
        self.assertEqual((note["notes written"], note["failed writes"]), (2, 1))
        second = (self.folder / hb.NOTE_NAME).read_text(encoding="utf-8")
        # A rename that always fails is a failed write too, never raises, and keeps the last note.
        self.clock.now += 300
        with mock.patch("os.replace", side_effect=OSError("made-up: Drive refused the rename")):
            self.assertFalse(beat.write())
        self.assertEqual(beat.counts(), {"notes written": 2, "failed writes": 2})
        self.assertIn("Drive refused the rename", self.logged[-1])
        self.assertEqual((self.folder / hb.NOTE_NAME).read_text(encoding="utf-8"), second)

    def test_a_new_note_that_cannot_be_renamed_puts_the_old_one_back(self):
        beat = self.heartbeat()
        self.assertTrue(beat.write())
        first = (self.folder / hb.NOTE_NAME).read_text(encoding="utf-8")
        real = os.replace

        def refuse_the_new_note(source, target):
            if str(source).endswith(".tmp"):
                raise OSError("made-up: Drive refused the new note")
            real(source, target)

        self.clock.now += 300
        with mock.patch("os.replace", refuse_the_new_note):
            self.assertFalse(beat.write())
        self.assertEqual((self.folder / hb.NOTE_NAME).read_text(encoding="utf-8"), first)
        self.assertFalse((self.folder / (hb.NOTE_NAME + ".old")).exists())
        self.assertEqual(beat.counts(), {"notes written": 1, "failed writes": 1})

    def test_a_folder_that_cannot_rename_over_a_file_moves_the_old_note_aside(self):
        real = os.replace

        def no_rename_over(source, target):
            if Path(target).exists():
                raise OSError("made-up: the target exists")
            real(source, target)

        beat = self.heartbeat()
        with mock.patch("os.replace", no_rename_over):
            for _ in range(3):
                self.assertTrue(beat.write())
                self.clock.now += 300
        note = self.note()
        self.assertEqual((note["notes written"], note["failed writes"]), (3, 0))
        self.assertEqual(beat.moved_aside, 2)
        self.assertEqual(len(self.logged), 1)  # said once
        self.assertIn("cannot rename over a file", self.logged[0])
        self.assertEqual(sorted(p.name for p in self.folder.iterdir()), [hb.NOTE_NAME])

    def test_a_missing_folder_or_a_broken_logger_never_raises(self):
        beat = self.heartbeat(log=lambda text: 1 / 0)
        beat.folder = self.folder / "not there"
        self.assertFalse(beat.write())
        self.assertEqual(beat.counts(), {"notes written": 0, "failed writes": 1})

    def test_a_memory_reading_that_fails_leaves_a_word_in_its_place(self):
        def broken():
            raise RuntimeError("made-up")

        beat = self.heartbeat(memory=broken)
        self.assertTrue(beat.write())
        self.assertEqual(self.note()["card memory in use, MiB"], "not read: RuntimeError")

    def test_the_card_memory_comes_from_the_power_trace_s_latest_reading(self):
        samples = [(1.0, {"card_memory_mib": 15000.0}), (2.0, {"card_memory_mib": 16000.0}), (3.0, {"card_memory_mib": None})]
        self.assertEqual(hb.card_memory_mib(samples), 16000.0)
        self.assertIsNone(hb.card_memory_mib([]))

    def test_the_notebook_s_calls_write_nothing_themselves(self):
        # Only the note's thread writes, so a slow Drive never holds up the run's own thread.
        beat = self.heartbeat()
        beat.begin_run("lora_16bit_seed3407", "lora_16bit", 3407)
        beat.phase("load")
        beat.watch_training([], 170)
        self.assertEqual(list(self.folder.iterdir()), [])
        # A heartbeat that never started writes nothing at its stop: Drive may not be mounted.
        self.assertEqual(beat.stop(hb.STOPPED, step="2 mount Drive and check the rows file"),
                         {"notes written": 0, "failed writes": 0})
        self.assertEqual(list(self.folder.iterdir()), [])
        with self.assertRaises(ValueError):
            self.heartbeat().stop("ok")


class ThreadTests(NoteCase):
    def test_the_thread_writes_at_once_at_each_phase_change_and_last_at_the_stop(self):
        beat = self.heartbeat(interval=3600)  # no timed note in this test
        beat.start()
        wait_for(lambda: beat.written == 1)
        beat.begin_run("lora_16bit_seed3407", "lora_16bit", 3407)
        beat.phase("load")
        wait_for(lambda: beat.written == 2)
        self.assertEqual(self.note()["phase"], "load")
        self.clock.now = START + 286.4 * 60
        counts = beat.stop(hb.FINISHED)
        self.assertFalse(beat._thread.is_alive())
        note = self.note()
        self.assertEqual((note["status"], note["next note due, utc"]), ("finished", None))
        self.assertEqual(note["notes written"], counts["notes written"])
        self.assertEqual(counts["failed writes"], 0)
        # A repeat does nothing; the last note stays as it is.
        text = (self.folder / hb.NOTE_NAME).read_text(encoding="utf-8")
        self.assertEqual(beat.stop(hb.FINISHED), counts)
        self.assertEqual((self.folder / hb.NOTE_NAME).read_text(encoding="utf-8"), text)

    def test_the_thread_rewrites_the_note_every_interval(self):
        beat = self.heartbeat(interval=0.02)
        beat.start()
        wait_for(lambda: beat.written >= 4)
        beat.stop(hb.FINISHED)
        self.assertEqual(self.note()["status"], "finished")

    def test_a_slow_drive_holds_up_only_the_note(self):
        release = threading.Event()
        real = Path.write_text

        def slow(path, *args, **kwargs):
            release.wait(10)
            return real(path, *args, **kwargs)

        beat = self.heartbeat(interval=3600, stop_wait=0.2)
        with mock.patch.object(Path, "write_text", slow):
            beat.start()  # the first note now waits on Drive
            began = time.monotonic()
            for label in ("load", "training, groups of 8", "scoring"):
                beat.phase(label)
            self.assertLess(time.monotonic() - began, 0.1)
            beat.stop(hb.FINISHED)  # gives up after stop_wait and says so
            self.assertLess(time.monotonic() - began, 2.0)
            self.assertIn("has not ended after 0.2 seconds", self.logged[-1])
            release.set()
            beat._thread.join(5)
        self.assertEqual(self.note()["status"], "finished")

    def test_a_failed_step_ends_the_note_before_finished_json(self):
        beat = self.heartbeat(interval=3600)
        order, released = [], []
        real_write = beat.write

        def write():
            order.append("note")
            return real_write()

        beat.write = write
        guard = hb.StopOnFailure(self.folder, release=lambda: released.append(True), heartbeat=beat)
        real_finished = guard._write

        def finished(record):
            order.append("finished.json")
            return real_finished(record)

        guard._write = finished
        beat.start()
        wait_for(lambda: beat.written == 1)
        beat.begin_run("lora_16bit_seed3408", "lora_16bit", 3408)
        beat.phase("training, groups of 8")
        beat.watch_training([{"step": 1, "loss": 1.2}], 170)
        with self.assertRaises(RuntimeError), mock.patch("builtins.print"):
            with guard.step("7 run lora_16bit_seed3408"):
                raise RuntimeError("made-up: the batch reaches its cap of 45")
        self.assertEqual(order[-2:], ["note", "finished.json"])
        note = self.note()
        self.assertEqual((note["status"], note["stopped at step"], note["phase"], note["training steps done"]),
                         ("stopped", "7 run lora_16bit_seed3408", "training", 1))
        self.assertEqual(note["error"], "RuntimeError: made-up: the batch reaches its cap of 45")
        self.assertEqual(json.loads((self.folder / "finished.json").read_text())["status"], "failed")
        self.assertEqual(released, [True])

    def test_a_stop_typed_by_the_user_also_ends_the_note(self):
        beat = self.heartbeat(interval=3600)
        guard = hb.StopOnFailure(self.folder, release=lambda: None, heartbeat=beat)
        beat.start()
        with self.assertRaises(KeyboardInterrupt), mock.patch("builtins.print"):
            with guard.step("7 run lora_16bit_seed3407"):
                raise KeyboardInterrupt
        note = self.note()
        self.assertEqual((note["status"], note["error"]), ("stopped", "KeyboardInterrupt: "))


    def test_stopped_replaces_finished_and_finished_never_replaces_stopped(self):
        # finished.json can still fail after the note said finished; the note then says stopped.
        beat = self.heartbeat(interval=3600)
        beat.start()
        beat.stop(hb.FINISHED)
        beat.stop(hb.STOPPED, step="8 gather the batch's metrics and write them", error=OSError("made-up"))
        self.assertFalse(beat._thread.is_alive())
        note = self.note()
        self.assertEqual((note["status"], note["stopped at step"], note["error"]),
                         ("stopped", "8 gather the batch's metrics and write them", "OSError: made-up"))
        written = beat.written
        self.assertEqual(beat.stop(hb.FINISHED)["notes written"], written)
        self.assertEqual(self.note()["status"], "stopped")

    def test_a_stop_during_a_slow_last_write_still_reaches_the_note(self):
        # Step 8's "finished" note waits on a slow Drive past stop()'s wait; finished.json then
        # fails, and "stopped" must still replace "finished" once the write ends.
        release = threading.Event()
        real = Path.write_text
        composing = []

        def slow(path, text, *args, **kwargs):
            if '"status": "finished"' in text:
                composing.append(True)
                release.wait(10)
            return real(path, text, *args, **kwargs)

        beat = self.heartbeat(interval=3600, stop_wait=0.1)
        beat.start()
        wait_for(lambda: beat.written == 1)
        with mock.patch.object(Path, "write_text", slow):
            beat.stop(hb.FINISHED)  # gives up waiting; the thread is still writing "finished"
            self.assertEqual(composing, [True])
            beat.stop(hb.STOPPED, step="8 gather the batch's metrics and write them", error=OSError("made-up"))
            release.set()
            beat._thread.join(5)
        self.assertFalse(beat._thread.is_alive())
        note = self.note()
        self.assertEqual(note["status"], "stopped")
        self.assertEqual(note["stopped at step"], "8 gather the batch's metrics and write them")

    def test_resume_writes_notes_again_after_a_stop(self):
        beat = self.heartbeat(interval=3600)
        beat.resume()  # before start: nothing
        self.assertIsNone(beat._thread)
        beat.start()
        beat.stop(hb.STOPPED, step="7 run lora_16bit_seed3407", error=KeyboardInterrupt())
        self.assertEqual(self.note()["status"], "stopped")
        beat.resume()
        wait_for(lambda: self.note()["status"] == "running")
        note = self.note()
        self.assertNotIn("error", note)
        beat.phase("load")
        wait_for(lambda: self.note()["phase"] == "load")
        beat.stop(hb.FINISHED)
        self.assertEqual(self.note()["status"], "finished")


class GuardTests(NoteCase):
    """heartbeat.StopOnFailure: the note ends before finished.json, and the last cell's release."""

    def guard(self, release=True, **heartbeat):
        self.order = []
        beat = self.heartbeat(interval=3600, **heartbeat)
        real_write = beat.write

        def write():
            done = real_write()
            self.order.append(("note", json.loads((self.folder / hb.NOTE_NAME).read_text())["status"]))
            return done

        beat.write = write
        guard = hb.StopOnFailure(self.folder, heartbeat=beat,
                                 release=(lambda: self.order.append("released by the guard")) if release else None)
        real_finished = guard._write

        def finished(record):
            self.order.append(("finished.json", record["status"]))
            return real_finished(record)

        guard._write = finished
        beat.start()
        wait_for(lambda: beat.written == 1)
        return guard, beat

    def last_cell(self, guard, body):
        """The last cell's shape: the runs and the metrics in try, the release in finally."""
        try:
            body()
        finally:
            guard.release_at_end(lambda: self.order.append("released at the end"))

    def test_a_good_run_ends_the_note_writes_finished_json_and_then_releases(self):
        guard, beat = self.guard()

        def body():
            with guard.step("7 run lora_16bit_seed3407"):
                beat.phase("training, groups of 8")
            with guard.step("8 gather the batch's metrics and write them"):
                beat.stop(hb.FINISHED)
                guard.finish_ok()

        with mock.patch("builtins.print"):
            self.last_cell(guard, body)
        self.assertEqual(self.order[-3:], [("note", "finished"), ("finished.json", "ok"), "released at the end"])
        self.assertTrue(guard.released)

    def test_a_failed_step_ends_the_note_before_finished_json_and_releases_once(self):
        guard, beat = self.guard()

        def body():
            with guard.step("7 run lora_16bit_seed3408"):
                beat.begin_run("lora_16bit_seed3408", "lora_16bit", 3408)
                beat.phase("training, groups of 8")
                beat.watch_training([{"step": 1, "loss": 1.2}], 170)
                raise RuntimeError("made-up: the batch reaches its cap of 45")
            with guard.step("8 gather the batch's metrics and write them"):
                raise AssertionError("step 8 must not start")

        with self.assertRaises(RuntimeError), mock.patch("builtins.print"):
            self.last_cell(guard, body)
        self.assertEqual(self.order[-3:], [("note", "stopped"), ("finished.json", "failed"), "released by the guard"])
        self.assertEqual(self.order.count("released at the end"), 0)
        note = self.note()
        self.assertEqual((note["status"], note["stopped at step"], note["phase"], note["training steps done"]),
                         ("stopped", "7 run lora_16bit_seed3408", "training", 1))
        self.assertEqual(note["error"], "RuntimeError: made-up: the batch reaches its cap of 45")

    def test_an_error_outside_the_steps_still_releases_after_the_note(self):
        guard, beat = self.guard()

        def body():
            raise OSError("made-up: Drive would not unmount")

        with self.assertRaises(OSError), mock.patch("builtins.print"):
            self.last_cell(guard, body)
        self.assertEqual(self.order[-2:], [("note", "stopped"), "released at the end"])
        self.assertEqual(self.note()["error"], "OSError: made-up: Drive would not unmount")

    def test_a_stop_typed_by_the_user_keeps_the_runtime_and_a_step_by_hand_resumes_the_note(self):
        guard, beat = self.guard()

        def body():
            with guard.step("7 run lora_16bit_seed3407"):
                raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt), mock.patch("builtins.print"):
            self.last_cell(guard, body)
        self.assertEqual(self.order[-2:], [("note", "stopped"), ("finished.json", "failed")])
        self.assertNotIn("released at the end", self.order)
        self.assertNotIn("released by the guard", self.order)
        self.assertEqual(self.note()["error"], "KeyboardInterrupt: ")
        # A step run by hand afterwards writes notes again.
        with guard.step("7 run lora_16bit_seed3408"):
            wait_for(lambda: self.note()["status"] == "running")

    def test_a_second_stop_while_the_note_ends_still_writes_finished_json_and_releases(self):
        guard, beat = self.guard()

        def interrupted(*args, **kwargs):
            raise KeyboardInterrupt  # the user presses Stop again while the guard waits for the note

        beat.stop = interrupted
        with self.assertRaises(RuntimeError), mock.patch("builtins.print"):
            with guard.step("7 run lora_16bit_seed3407"):
                raise RuntimeError("made-up")
        self.assertEqual(self.order[-2:], [("finished.json", "failed"), "released by the guard"])

    def test_a_guard_set_to_keep_the_runtime_after_a_failure_keeps_it(self):
        guard, beat = self.guard(release=False)

        def body():
            with guard.step("7 run lora_16bit_seed3407"):
                raise RuntimeError("made-up")

        with self.assertRaises(RuntimeError), mock.patch("builtins.print"):
            self.last_cell(guard, body)
        self.assertNotIn("released at the end", self.order)


if __name__ == "__main__":
    unittest.main()
