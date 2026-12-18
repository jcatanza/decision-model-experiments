"""Batch 5's progress note, heartbeat.json in the run's Drive folder, and the last cell's release.

While a seed trains, batch 5's notebook writes nothing to Drive for about 73 minutes: part 1's
4-bit LoRA seeds trained for 72.4 and 72.8 minutes, and their calls, logs and power trace reach
Drive only when the seed ends. From outside, a working run and a dead one then look alike. On
15 December 2026 that silence led Claude to call a healthy run dead (request 320). Joseph approved
the note on 18 December 2026 (request 348).

Heartbeat runs a background thread that rewrites heartbeat.json every 5 minutes, and once more at
each phase change and at the end. The note says the time, the mode and part, the run (method and
seed), the phase, the training step when training, the minutes and compute units so far by the
notebook's clock, the card's memory in use, the last training loss and how many notes have been
written. A note whose time is well past its "next note due, utc" belongs to a run that has stopped
or lost its runtime.

The note never stops the run, and slows it only at a failure, by at most 15 seconds:

- The notebook's own thread only changes a few fields under a lock; the note's thread does every
  write, so a slow Drive delays only the note.
- Each note goes to heartbeat.json.tmp first and then replaces heartbeat.json, so a reader never
  sees half a file. If the folder cannot rename over a file, the old note moves aside first, and
  comes back if the rename still fails.
- A write that fails is printed and counted, and the next note tries again.
- stop() writes the last note, which says finished or stopped, and waits at most 15 seconds for
  it; the thread then ends. A later stop with "stopped" replaces an earlier "finished".
- After a stop, resume() starts the notes again, for a step run by hand after a stop typed by the
  user.

StopOnFailure is step_guard.StopOnFailure with three additions:

- A failed step first ends the note with "stopped", the step and the error, so finished.json is
  still the last file written. A second stop typed while it waits cannot skip finished.json or the
  release.
- Each step resumes a note that a stop typed by the user ended.
- release_at_end() is the last cell's release (request 349). Colab keeps Run all's queue in the
  browser: if the tab closes, the running cell goes on, but later cells may never start. So the
  runs, the metrics and the release share one cell, whose finally block calls release_at_end().
  It ends the note if it still runs, then releases the runtime, unless the guard has already
  released it after a failure, the user typed a stop, or the notebook is set to keep the runtime
  after a failure.

The notebook loads this file beside step_guard.py; on the laptop it comes from the decision_model
package.
"""

import contextlib
import datetime
import json
import os
import sys
import threading
import time
from pathlib import Path

try:  # in the notebook, the modules sit beside this file
    import run_metrics as rm
    import step_guard as sg
except ImportError:  # on the laptop
    from decision_model import run_metrics as rm
    from decision_model import step_guard as sg

NOTE_NAME = "heartbeat.json"
INTERVAL_SECONDS = 300.0  # 5 minutes between notes
STOP_WAIT_SECONDS = 15.0  # the longest stop() waits for the last note
RUNNING, FINISHED, STOPPED = "running", "finished", "stopped"

# The notebook's names for its phases, and the kind of phase each one is.
PHASE_KINDS = {
    "setup": "setup",
    "install": "setup",
    "read_rows": "setup",
    "download": "setup",
    "word_pieces": "setup",
    "float32_proof": "setup",
    "load": "load",
    "reading_check": "reading check",
    "reading_check_after_training": "reading check",
    "recording": "recording",
    "save_numbers": "saving",
    "save_adapters": "saving",
    "save_records": "saving",
    "scoring": "scoring",
    "metrics": "metrics",
    "batch_metrics": "metrics",
}


def phase_kind(label):
    """The kind of a phase the notebook names: "training, groups of 8" is training."""
    if label.startswith("training"):
        return "training"
    return PHASE_KINDS.get(label, label)


def utc_text(unix_time):
    return datetime.datetime.fromtimestamp(unix_time, datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def card_memory_mib(samples, look_back=10):
    """The card's memory in use, in MiB, from the power trace's latest reading that has it, or None.
    The power trace reads nvidia-smi once a second in its own thread, so the note asks the card
    nothing itself."""
    for _, reading in reversed(samples[-look_back:]):
        value = reading.get("card_memory_mib")
        if value is not None:
            return value
    return None


def _units(seconds, cu_per_hour):
    if isinstance(cu_per_hour, bool) or not isinstance(cu_per_hour, (int, float)) or cu_per_hour <= 0:
        return None
    return rm.compute_units(seconds, cu_per_hour)


class Heartbeat:
    """The progress note. start() begins the thread; begin_run(), phase() and watch_training() tell
    it where the run is; stop() writes the last note and ends the thread; resume() begins it again
    after a stop."""

    def __init__(self, folder, *, mode, part, runs, start, cu_per_hour, spent_before, cap, memory=None,
                 interval=INTERVAL_SECONDS, stop_wait=STOP_WAIT_SECONDS, clock=time.time, log=print):
        self.folder = Path(folder)
        self.mode, self.part, self.runs = mode, part, list(runs)
        self.start_time, self.cu_per_hour = start, cu_per_hour
        self.spent_before, self.cap = spent_before, cap
        self.memory, self.interval, self.stop_wait = memory, interval, stop_wait
        self.clock, self.log = clock, log
        self.written, self.failed = 0, 0
        self.moved_aside = 0  # notes that had to move the old note aside before the rename
        self._composed_status = None  # the status of the note last composed for writing
        self.status = RUNNING
        self._state = {"run": None, "method": None, "seed": None, "label": "setup", "phase started": start,
                       "training log": None, "training steps": None, "stopped at step": None, "error": None}
        self._lock = threading.Lock()  # guards _state, status and the thread's fields
        self._write_lock = threading.Lock()  # one write at a time
        # Each thread has its own two signals: wake (write a note now) and stopping (write the last
        # note and end), so a thread ending after a stop never answers for the next one.
        self._thread = self._wake = self._stopping = None

    # --------------------------------------------------------------- what the notebook calls

    def start(self):
        """Begin the thread, which writes the first note at once. A second call does nothing."""
        with self._lock:
            if self._thread is None:
                self.status = RUNNING
                self._launch()

    def resume(self):
        """Begin writing notes again after a stop. Does nothing before start() or while running."""
        with self._lock:
            if self._thread is None or self.status == RUNNING:
                return
            self.status = RUNNING
            self._state.update({"stopped at step": None, "error": None})
            self._launch()

    def begin_run(self, run, method, seed):
        """A new run: its name, method and seed. Its training log and loss start empty."""
        with self._lock:
            self._state.update({"run": run, "method": method, "seed": seed, "training log": None,
                                "training steps": None})

    def phase(self, label):
        """A new phase, named as the notebook names it. The thread writes a note at once."""
        with self._lock:
            self._state.update({"label": label, "phase started": self.clock()})
            wake = self._wake
        if wake is not None:
            wake.set()

    def watch_training(self, log, total_steps):
        """The training log that train_letters fills, one line per step, and the planned steps."""
        with self._lock:
            self._state.update({"training log": log, "training steps": total_steps})

    def stop(self, status=FINISHED, *, step=None, error=None):
        """Write the last note, saying finished or stopped, and end the thread. A repeat does
        nothing, and neither does "finished" after "stopped"; "stopped" after "finished" writes
        one more note. A heartbeat that never started writes nothing, since Drive may not be
        mounted. Returns the counts of notes written and of failed writes."""
        if status not in (FINISHED, STOPPED):
            raise ValueError(f"the last note says {FINISHED!r} or {STOPPED!r}, not {status!r}")
        with self._lock:
            if self.status == status or (self.status == STOPPED and status == FINISHED):
                return self.counts()
            self.status = status
            if status == STOPPED:
                self._state.update({"stopped at step": step,
                                    "error": None if error is None else f"{type(error).__name__}: {str(error)[:500]}"})
            if self._thread is None:
                return self.counts()
            if self._thread.is_alive():
                self._stopping.set()
            else:  # the thread ended at an earlier stop: one more writes the new last note
                self._launch(last=True)
            thread, wake = self._thread, self._wake
        wake.set()
        thread.join(timeout=self.stop_wait)
        if thread.is_alive():
            self.log(f"The progress note's last write has not ended after {self.stop_wait:g} seconds; "
                     "the run goes on without waiting for it.")
        return self.counts()

    def counts(self):
        return {"notes written": self.written, "failed writes": self.failed}

    # --------------------------------------------------------------- the note

    def note(self):
        """The note as it stands now."""
        now = self.clock()
        with self._lock:
            state = dict(self._state)
            status = self.status
        log = state["training log"]
        steps_done = None if log is None else len(log)
        last_loss = log[-1].get("loss") if log else None
        kind = phase_kind(state["label"])
        training = kind == "training"
        elapsed = now - self.start_time
        units = _units(elapsed, self.cu_per_hour)
        try:
            memory = None if self.memory is None else self.memory()
        except Exception as error:  # the note goes out without it
            memory = f"not read: {type(error).__name__}"
        run = state["run"]
        note = {
            "status": status,
            "utc": utc_text(now),
            "next note due, utc": utc_text(now + self.interval) if status == RUNNING else None,
            "mode": self.mode,
            "part": self.part,
            "run": run,
            "method": state["method"],
            "seed": state["seed"],
            "run number": self.runs.index(run) + 1 if run in self.runs else None,
            "runs in this notebook": len(self.runs),
            "phase": kind,
            "phase, the notebook's name": state["label"],
            "minutes in this phase": (now - state["phase started"]) / 60,
            "training steps done": steps_done if training else None,
            "training steps, total": state["training steps"] if training else None,
            "last training loss": last_loss,
            "elapsed minutes": elapsed / 60,
            "compute units, this notebook, by its clock": units,
            "compute units, batch so far": None if units is None else self.spent_before + units,
            "cap, compute units": self.cap,
            "card memory in use, MiB": memory,
            "notes written": self.written + 1,  # this one included
            "failed writes": self.failed,
        }
        if status == STOPPED:
            note["stopped at step"] = state["stopped at step"]
            note["error"] = state["error"]
        return note

    def write(self):
        """Write one note: first to heartbeat.json.tmp, then rename it over heartbeat.json, so a
        reader never sees half a file. A failure is printed and counted, never raised. Returns
        whether the note was written."""
        with self._write_lock:
            temporary = self.folder / (NOTE_NAME + ".tmp")
            try:
                note = self.note()
                self._composed_status = note["status"]
                text = json.dumps(rm.json_safe(note), indent=1, ensure_ascii=False) + "\n"
                temporary.write_text(text, encoding="utf-8")
                self._replace(temporary)
            except Exception as error:
                self.failed += 1
                try:
                    self.log(f"Could not write {NOTE_NAME} (failure {self.failed}); the run goes on: {error!r}")
                except Exception:
                    pass
                return False
            self.written += 1
            return True

    def _replace(self, temporary):
        target = self.folder / NOTE_NAME
        try:
            os.replace(temporary, target)
            return
        except OSError:
            if not target.exists():
                raise
        # A folder that cannot rename over a file: move the old note aside, rename, then remove
        # the old note. If the rename still fails, the old note comes back, so a reader finds it
        # missing for a moment at most, and never half written.
        aside = self.folder / (NOTE_NAME + ".old")
        aside.unlink(missing_ok=True)
        os.replace(target, aside)
        try:
            os.replace(temporary, target)
        except OSError:
            os.replace(aside, target)
            raise
        aside.unlink(missing_ok=True)
        if not self.moved_aside:
            self.log(f"{NOTE_NAME}: this folder cannot rename over a file, so each note moves the old one aside first.")
        self.moved_aside += 1

    def _launch(self, last=False):
        """Start a thread with its own signals; with last, it writes one note and ends. Call it
        holding the lock."""
        wake, stopping = threading.Event(), threading.Event()
        if last:
            stopping.set()
        self._thread = threading.Thread(target=self._loop, args=(wake, stopping), name="heartbeat", daemon=True)
        self._wake, self._stopping = wake, stopping
        self._thread.start()

    def _loop(self, wake, stopping):
        while True:
            wake.clear()
            last = stopping.is_set()
            self.write()
            if last:
                # A stop during a slow last write can change the status, "finished" to "stopped":
                # then the last note is written once more.
                if self._composed_status == self.status:
                    return
                continue
            wake.wait(self.interval)


class StopOnFailure(sg.StopOnFailure):
    """step_guard.StopOnFailure, whose failure first ends the progress note with "stopped", the step
    and the error, before finished.json is written. Each step resumes a note that a stop typed by
    the user ended; release_at_end() is the last cell's release."""

    def __init__(self, *args, heartbeat=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.heartbeat = heartbeat
        self.released = False  # whether this guard has released the runtime
        self.stopped_by_user = False  # whether the last step ended with a stop typed by the user
        if self.release is not None:
            release = self.release

            def release_once():
                self.released = True
                release()

            self.release = release_once

    @contextlib.contextmanager
    def step(self, name):
        if self.failed is None:  # later steps after an error stop at once, in step_guard's step
            self.stopped_by_user = False
            if self.heartbeat is not None:
                self.heartbeat.resume()  # a step run by hand after a stop writes notes again
        with super().step(name):
            yield

    def fail(self, step, error):
        self.stopped_by_user = not isinstance(error, Exception)
        if self.heartbeat is not None:
            try:
                self.heartbeat.stop(STOPPED, step=step, error=error)
            except BaseException as note_error:  # never skip finished.json or the release
                print(f"Could not end the progress note: {note_error!r}")
        return super().fail(step, error)

    def release_at_end(self, release):
        """The last cell's finally block (request 349): end the progress note if it still runs, then
        release the runtime with release(), whether the runs finished, failed or stopped at the
        cap. It releases nothing more if this guard has already released the runtime after a
        failure, if the user typed a stop, or if a failure found the guard set to keep the runtime
        (no release given to it). Returns what it did."""
        in_flight = sys.exc_info()[1]  # inside the finally block, the error that ends the cell, if any
        by_user = self.stopped_by_user or (in_flight is not None and not isinstance(in_flight, Exception))
        finished = self.failed is None and not by_user and self.path is not None
        if self.heartbeat is not None:
            try:
                self.heartbeat.stop(FINISHED if finished else STOPPED, step="the last cell", error=in_flight)
            except BaseException as note_error:  # never skip the release
                print(f"Could not end the progress note: {note_error!r}")
        if self.released:
            return "released after the failure"
        if by_user:
            print("You stopped the run, so the runtime is still on and costing compute units: release it with "
                  "Runtime, then Disconnect and delete runtime, when you are done.")
            return "kept on: stopped by the user"
        if self.failed is not None and self.release is None:
            print("The notebook is set to keep the runtime after a failure, so it is still on.")
            return "kept on: set to keep it after a failure"
        print("Releasing the runtime, so it stops costing compute units.")
        sys.stdout.flush()  # the output above reaches the page before the runtime goes
        self.released = True
        release()
        return "released at the end"
