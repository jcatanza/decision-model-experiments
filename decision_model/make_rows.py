"""Write the decision model's rows for the 2025 training plays, and their summary.

From the repository root, with pyarrow for the play-by-play file and R's Rscript program for
nfl4th's published file:

    uvx --offline --with pandas --with numpy --with pyarrow \\
        python -I decision_model/make_rows.py --out runs/batch1 [--condition A]

It checks the three input files' fingerprints and the training plays' counts, then writes
rows_2025_condB.jsonl and rows_summary.json into the --out folder, or for Condition A
rows_2025_condA.jsonl and rows_summary_condA.json. It calls no model and reads
no 2026 play. Running it as a module (python -m decision_model.make_rows) also works when the
repository root is on Python's path; python -I leaves it off, hence the script form above.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if __package__ in (None, ""):  # run as a script: python -I puts no folder of ours on the path
    sys.path.insert(0, str(ROOT))

from calibration import nfl4th_calibration as cal  # noqa: E402
from decision_model import rows as dr  # noqa: E402


def build(published, components, pbp, out_dir, expected=cal.EXPECTED, trial_plays=dr.TRIAL_PLAYS,
          extra=None, condition="B"):
    """Make, check and write the rows and the summary; return the summary."""
    table, info = dr.play_table(published, components, pbp, expected)
    rows = dr.make_rows(table, trial_plays=trial_plays, condition=condition)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / dr.rows_name(condition)
    sha = dr.write_rows(rows, path)
    if dr.read_rows(path) != rows:
        raise ValueError("the rows file does not read back as written")
    summary = dr.summarize(rows, info, sha, condition=condition)
    summary.update(extra or {})
    (out / dr.summary_name(condition)).write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                                       encoding="utf-8")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, help="folder for the rows file and its summary")
    ap.add_argument("--data", default=str(ROOT / "data"), help="folder holding the three input files")
    ap.add_argument("--condition", choices=dr.CONDITIONS, default="B", help="the paper's condition A or B")
    args = ap.parse_args(argv)
    published, components, pbp, reader = dr.load_inputs(args.data)
    extra = {"input files SHA-256 (checked)": cal.EXPECTED_SHA256, "published file read with": reader}
    summary = build(published, components, pbp, args.out, extra=extra, condition=args.condition)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
