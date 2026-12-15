#!/usr/bin/env python3
"""Log a decision-models request, with the clock read at the moment of writing.

Two commands:

  new TEXT    Takes the next request number from the state file, puts
              **UPDATE 13 Dec 00:30 UTC (4:30 PM PST 12 Dec). REQUEST 163:** TEXT Next request number 164.
              at the top of the request list, and raises the state file's
              "Next request number" and "Last logged" lines.

  note N LABEL TEXT
              Puts **REQUEST N LABEL 13 Dec 00:41 UTC (4:41 PM PST 12 Dec):** TEXT
              at the top of the request list, with no new number. Use it for
              DONE lines and later notes, for example: note 163 DONE "...".

TEXT may be "-" to read it from standard input, which avoids shell quoting
trouble with apostrophes. --dry-run prints the line and changes nothing.
The environment variables DM_REQUESTS and DM_STATE override the two file
paths, for testing on copies.

Run from the repository root: python3 -I tools/log_request.py new - <<'EOF' ... EOF
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

RECORDS = Path(__file__).resolve().parent.parent / "records"
REQUESTS = Path(os.environ.get("DM_REQUESTS", RECORDS / "requests_decision_models_12-13-2026-rev01.md"))
STATE = Path(os.environ.get("DM_STATE", RECORDS / "state_decision_models_12-13-2026-rev01.md"))
MARKER = "<!-- newest first: entries go below this line -->"
NEXT_RE = re.compile(r"^\*\*Next request number:\*\* (\d+)$", re.M)
LAST_RE = re.compile(r"^\*\*Last logged:\*\* .*$", re.M)


def stamp() -> str:
    """Return the time as '13 Dec 00:30 UTC (4:30 PM PST 12 Dec)'."""
    now = datetime.now(timezone.utc)
    pt = now.astimezone(ZoneInfo("America/Los_Angeles"))
    utc = f"{now:%d %b %H:%M} UTC"
    pacific = f"{pt.strftime('%I:%M %p').lstrip('0')} {pt.tzname()} {pt.day} {pt:%b}"
    return f"{utc} ({pacific})"


def write_atomic(path: Path, text: str) -> None:
    """Replace a file's contents in one step, so a crash never leaves half a file."""
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
        tmp.write(text)
    os.replace(tmp.name, path)


def read_text(arg: str) -> str:
    text = sys.stdin.read() if arg == "-" else arg
    text = " ".join(text.split())
    if not text:
        sys.exit("log_request: empty text")
    return text


def add_entry(listing: str, line: str) -> str:
    if listing.count(MARKER) != 1:
        sys.exit(f"log_request: {REQUESTS.name} must hold the marker line exactly once")
    return listing.replace(MARKER, f"{MARKER}\n\n{line}", 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dry-run", action="store_true")
    sub = parser.add_subparsers(dest="cmd", required=True)
    new = sub.add_parser("new")
    new.add_argument("text")
    note = sub.add_parser("note")
    note.add_argument("number", type=int)
    note.add_argument("label")
    note.add_argument("text")
    args = parser.parse_args()

    state = STATE.read_text(encoding="utf-8")
    listing = REQUESTS.read_text(encoding="utf-8")
    found = NEXT_RE.findall(state)
    if len(found) != 1 or len(LAST_RE.findall(state)) != 1:
        sys.exit(f"log_request: {STATE.name} must hold one 'Next request number' and one 'Last logged' line")
    when = stamp()

    if args.cmd == "new":
        number = int(found[0])
        line = f"**UPDATE {when}. REQUEST {number}:** {read_text(args.text)} Next request number {number + 1}."
        state = NEXT_RE.sub(f"**Next request number:** {number + 1}", state)
        state = LAST_RE.sub(f"**Last logged:** {when}, request {number}", state)
    else:
        line = f"**REQUEST {args.number} {args.label} {when}:** {read_text(args.text)}"
        state = LAST_RE.sub(f"**Last logged:** {when}, request {args.number} {args.label}", state)

    print(line)
    if args.dry_run:
        return
    write_atomic(REQUESTS, add_entry(listing, line))
    write_atomic(STATE, state)


if __name__ == "__main__":
    main()
