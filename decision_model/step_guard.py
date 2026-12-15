"""Batch 4's guard around the notebook's steps: a failed step stops the whole run.

run_metrics.RunGuard writes finished.json when a guarded step fails, then raises the step's error
again. The batch 4 trial rerun of 15 December 2026 found two gaps in it. In step 2, Google Drive
did not mount (ValueError: mount failed). finished.json therefore went to the runtime's own disk,
and the guard did not release the runtime, because it releases one only when finished.json has
reached Drive. The install cell then ran all the same and stopped at a NameError. The runtime
stayed on until it was deleted by hand, and the rerun cost 3.48 compute units.

StopOnFailure closes both gaps:

- After an error in a step, every later step stops before its first line, with that error.
- Every error prints itself and finished.json's text into the cell's output, with Drive mounted
  or not, so nothing depends on a record left on the runtime's disk. It then releases the runtime.

A stop typed by the user (KeyboardInterrupt) is not an error: it writes finished.json, releases
nothing, says the runtime is still on, and leaves later steps free to run by hand.

The notebook loads this file beside run_metrics.py; on the laptop it comes from the decision_model
package. Batches 1 to 3 keep RunGuard as it is, since their finished notebooks carry
run_metrics.py word for word.
"""

import contextlib
import json
import sys
import traceback

try:  # in the notebook, the modules sit beside this file
    import run_metrics as rm
except ImportError:  # on the laptop
    from decision_model import run_metrics as rm

DRIVE_NOT_MOUNTED = (
    "Drive is not mounted, so the run stops before it installs anything. Press Run all again, "
    "and complete all three of Google's approval steps for Drive."
)


class StopOnFailure(rm.RunGuard):
    """RunGuard, with two changes: an error in a step stops every later step, and every error
    releases the runtime after printing itself and finished.json's text."""

    failed = None  # (step, error) of the first step that raised an error

    @contextlib.contextmanager
    def step(self, name):
        if self.failed is not None:
            step, error = self.failed
            raise RuntimeError(
                f"Step {step!r} failed, so step {name!r} does not start. "
                f"Step {step!r}'s error: {type(error).__name__}: {error}"
            ) from error
        try:
            yield
        except BaseException as error:
            if isinstance(error, Exception):
                self.failed = (name, error)
            try:
                self.fail(name, error)
            except Exception as guard_error:  # never hide the step's own error
                print(f"Could not record the failure: {guard_error!r}")
            raise

    def fail(self, step, error):
        """Print the error, write finished.json (to Drive if it is mounted, else to fallback_dir)
        and print its text, flush Drive, then release the runtime unless the user typed a stop.
        A record already written, such as finish_ok's, stays as it is."""
        text = "".join(traceback.format_exception(type(error), error, error.__traceback__))
        print(text)
        if self.path is None:
            record = rm.finished_record("failed", step, text)
            try:
                where = self._write(record)
            except Exception as write_error:
                where = f"nowhere, because it could not be written: {write_error!r}"
            print(f"finished.json, written to {where}:")
            print(json.dumps(record, indent=1, ensure_ascii=False))
        else:
            print(f"finished.json already holds its record, at {self.path}")
        if self.flush is not None:
            try:
                self.flush()
            except Exception as flush_error:
                print(f"Could not flush Drive: {flush_error!r}")
        print(f"Step {step!r} failed. {type(error).__name__}: {error}")
        if not isinstance(error, Exception):
            print("You stopped the run. The runtime is still on and costing compute units: release it "
                  "with Runtime, then Disconnect and delete runtime, when you are done.")
        elif self.release is not None:
            print("Releasing the runtime, so it stops costing compute units.")
            sys.stdout.flush()  # the output above reaches the page before the runtime goes
            self.release()
        return self.path
