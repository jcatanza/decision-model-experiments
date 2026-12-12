"""Build nfl4th_calibration_2025.ipynb from nfl4th_calibration.py.

The notebook carries the module's source in one cell, word for word, so Colab needs no other
file from this repository. Edit the module or this builder, never the notebook, then run:

    python3 -I calibration/build_notebook.py

The tests fail when the notebook no longer matches the module.
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODULE = HERE / "nfl4th_calibration.py"
NOTEBOOK = HERE / "nfl4th_calibration_2025.ipynb"
WRITEFILE = "%%writefile nfl4th_calibration.py\n"

INTRO = """# nfl4th against what happened in 2025

This notebook checks whether nfl4th's numbers come true as often as they say. It uses no 2026 play, because the 2026 plays stay held out for evaluation. The published file holds 2026 rows, and the notebook drops them as soon as it reads the file.

It makes two checks on the 3,355 training plays of 2025:

- **Success check:** on the plays where the team tried for a first down, did it make it? On the plays where it attempted a field goal, was the kick good?
- **Win check:** did the team with the ball win the game? The number checked is nfl4th's win probability for the action the team took.

**Before you run it**

1. Choose a runtime with a processor only: Runtime, then Change runtime type, then CPU.
2. Put the three input files into the Google Drive folder `MyDrive/decision-model-experiments/data`: `pbp2025.parquet`, `pre_computed_go_boost.rds` and `components_2025.csv`.
3. Type the compute-unit rate from Colab's Resources panel into the settings cell.
4. Run the cells in order. The report opens best as the HTML file in Google Drive, with its plots inside. The last cell ends the runtime.

The notebook checks each file's SHA-256 fingerprint and stops if one differs. It also stops if the training plays differ from the earlier study's. It installs nothing. If it cannot read the R file, it stops, and you ask Claude before installing anything.

`calibration/build_notebook.py` builds this notebook from `calibration/nfl4th_calibration.py`. Edit those files, not this notebook."""

SETTINGS = """import datetime
import time

START = time.time()
STARTED_UTC = datetime.datetime.now(datetime.timezone.utc)

# Type the rate shown in Colab's Resources panel, in compute units per hour.
RATE_UNITS_PER_HOUR = None
USD_PER_UNIT = 0.10
RUNTIME_TYPE = "CPU"

DATA_DIR = "/content/drive/MyDrive/decision-model-experiments/data"
OUT_DIR = "/content/drive/MyDrive/decision-model-experiments/calibration_2025"

if RATE_UNITS_PER_HOUR is None:
    raise ValueError("Type the rate from the Resources panel into RATE_UNITS_PER_HOUR first.")"""

LOAD = """from google.colab import drive

drive.mount("/content/drive")

import importlib

import nfl4th_calibration as cal

importlib.reload(cal)
paths = cal.check_files(DATA_DIR)
for name, path in paths.items():
    print("fingerprint matches:", name)"""

RUN = """import pandas as pd

published, reader = cal.read_published(paths["pre_computed_go_boost.rds"])
components = pd.read_csv(paths["components_2025.csv"])
pbp = pd.read_parquet(paths["pbp2025.parquet"], columns=cal.PBP_COLUMNS)

plays, counts = cal.training_plays(published, components, pbp)
reproduced = cal.check_reproduction(plays)
checks = cal.run_checks(plays)
print("R file read with", reader)
print(reproduced)"""

WRITE = """import platform
import resource
from pathlib import Path

import numpy as np

elapsed_s = time.time() - START
units = elapsed_s / 3600 * RATE_UNITS_PER_HOUR
run = {
    "started_utc": STARTED_UTC.strftime("%Y-%m-%d %H:%M"),
    "runtime type": RUNTIME_TYPE,
    "seconds from the settings cell to here": f"{elapsed_s:,.0f}",
    "peak memory of this Python process, MB": f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:,.0f}",
    "rate typed, compute units per hour": RATE_UNITS_PER_HOUR,
    "compute units for that time": f"{units:.3f}",
    "cost at 0.10 USD per unit, USD": f"{units * USD_PER_UNIT:.4f}",
    "R file read with": reader,
    "Python": platform.python_version(),
    "pandas": pd.__version__,
    "numpy": np.__version__,
}
out = Path(OUT_DIR)
out.mkdir(parents=True, exist_ok=True)
stamp = STARTED_UTC.strftime("%m-%d-%Y")
rev = 1
while (out / f"nfl4th_calibration_2025_{stamp}-rev{rev:02d}.md").exists():
    rev += 1
name = f"nfl4th_calibration_2025_{stamp}-rev{rev:02d}"

# The tables are saved first, so that a plotting failure cannot lose them.
(out / f"{name}.md").write_text(cal.report(checks, counts, reproduced, run))
for check, c in checks.items():
    c["rows"].to_csv(out / f"{name}_{check.replace(' ', '_')}_rows.csv", index=False)

main_panels, action_panels = cal.figure_panels(checks)
biggest = max(b["plays"] for _, _, bins in main_panels for b in bins)  # one dot scale for both
figures = {
    "main": cal.plot_calibration(
        main_panels, out / f"{name}_plot.png", "nfl4th's numbers against what happened: 2025 training plays",
        biggest=biggest,
    ),
    "by action": cal.plot_calibration(
        action_panels, out / f"{name}_plot_by_action.png", "Win probability of the action taken, by action: 2025",
        biggest=biggest,
    ),
}
text = cal.report(checks, counts, reproduced, run, figures)
(out / f"{name}.md").write_text(text)
(out / f"{name}.html").write_text(cal.report_html(checks, counts, reproduced, run, figures))
print("saved to", out / f"{name}.html", "and", out / f"{name}.md")

from IPython.display import Image, display

display(Image(str(figures["main"])))
display(Image(str(figures["by action"])))
print(text)"""

END_NOTE = "Run this last, after the previous cell saves the report and the plots in Google Drive. It ends the session and frees the runtime."

END = """from google.colab import runtime

runtime.unassign()"""


def _lines(text):
    lines = text.split("\n")
    return [line + "\n" for line in lines[:-1]] + [lines[-1]]


def markdown(text):
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(text)}


def code(text):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(text),
    }


def module_cell_text(module_source):
    return WRITEFILE + module_source


def build(module_path=MODULE):
    source = Path(module_path).read_text()
    return {
        "cells": [
            markdown(INTRO),
            code(SETTINGS),
            code(module_cell_text(source)),
            code(LOAD),
            code(RUN),
            code(WRITE),
            markdown(END_NOTE),
            code(END),
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,  # 4, not 5: version 5 needs an id on every cell
    }


def text_of(notebook):
    return json.dumps(notebook, indent=1, ensure_ascii=False) + "\n"


def main():
    NOTEBOOK.write_text(text_of(build()))
    print("wrote", NOTEBOOK)


if __name__ == "__main__":
    main()
