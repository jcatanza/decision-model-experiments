#!/usr/bin/env python3
"""Run every pre-commit check at the same time and print one summary table.

Run it from anywhere inside the git repository:

    CONFIDENTIAL_NAMES_FILE=<path> python3 -I tools/precheck.py [--range A..B]

Without --range it checks what is staged for the next commit. With --range A..B
(for example origin/main..HEAD) it checks the commits in that range instead,
for use before a push. It uses only the Python standard library and never
downloads anything.

The five checks:

1. tests (current pandas): the unit tests in tests/, run on a copy of the
   staged files (exported from the git index into a temporary folder, so
   unstaged edits and untracked files cannot change the result) or, with
   --range A..B, on a copy of the files at B, whatever is checked out or
   staged, with the newest pandas already in the uv cache:
       uvx --offline --with pandas --with numpy --with matplotlib --with torch \\
           python -I -m unittest discover -s tests
   torch runs batch 3's tests on a tiny made-up network; without it they skip.
2. tests (pandas<3): the same command with --with 'pandas<3' in place of
   --with pandas. Offline this gets the newest cached pandas 2.x (2.3.2 on
   13 December 2026), not Colab's 2.2.3, which is not in the cache.
3. gitleaks: scans the staged changes for secrets with
       gitleaks git --pre-commit --staged --redact --no-banner --no-color --verbose .
   or, with --range, the commits in the range with
       gitleaks git --log-opts=A..B --redact --no-banner --no-color --verbose .
4. confidential names: counts case-insensitive whole-word matches of two
   confidential names in the added lines of the staged diff (with --range: the
   added lines and the commit messages of the commits in the range) and in the
   staged file paths. A "word" here is a run of letters, so a name followed by
   a digit or an underscore still counts. The names come only from the file
   named by the environment variable CONFIDENTIAL_NAMES_FILE. That file holds
   YAML front matter between its first two '---' lines, then a body; the names
   are the first two **bold** spans on the first non-empty body line, and each
   must be letters only. The check fails if the variable is unset, the file
   cannot be read or the names cannot be found, even when nothing is staged.
   The names are never printed: the report gives "name 1: N hits, name 2: M
   hits" and the file and line of each hit, and every line this script prints
   has the names masked as [name 1] and [name 2] as a second safeguard.
5. home paths: finds personal folder paths in the same added lines and paths,
   in any letter case: the Linux home folder (slash, "home", slash), the
   Windows user folders seen from WSL (/mnt/<drive letter>/Users), the Windows
   user folders themselves (C, colon, one or two backslashes or slashes,
   "Users") and WSL shares seen from Windows (two backslashes, then "wsl").
   It also finds the dashed form of each, which Claude Code uses to name a
   project's folder under ~/.claude/projects: dash, "home", dash; dash, "mnt",
   dash, drive letter, dash, "Users", dash; C, two dashes, "Users", dash; and
   two dashes, "wsl", dash. A dashed form counts only when no letter, digit or
   dash comes right before its first dash; the first three also need a letter,
   digit or underscore right after their last dash, where the user name goes.

When nothing is staged (and there is no --range), checks 3 to 5 pass with the
note "nothing staged". Every check has a timeout. The table gives each check's
result, run time in seconds and a one-line detail; below it come the last 30
lines of output of each failed check. The exit status is 0 only when every
check passes (1 otherwise, 2 for a usage error or when run outside a git
repository).
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

TEST_TIMEOUT = 900  # seconds; a cold uv cache can make the first run slow
GITLEAKS_TIMEOUT = 300
GIT_TIMEOUT = 60
TAIL_LINES = 30
DETAIL_WIDTH = 90
NEXT_STEP = "Next: run /code-review high on the diff before committing."

# The patterns are written so that this file does not match its own check:
# "[m]", "[s]" and "[a-z]" break up the literal strings the check looks for.
#
# Claude Code names each project's folder under ~/.claude/projects after the
# project's full path, with every character other than a letter or a digit
# turned into a dash, so the user name survives in dashed form. The dashed
# patterns need no letter, digit or dash right before the first dash, so words
# such as "take-home-pay" and flags such as "--home-dir" do not count. The three with a user name right after them
# also need a letter, digit or underscore there, so a placeholder such as
# "<user>" in place of the name does not count either.
HOME_PATH_RE = re.compile(
    r"/ho[m]e/"  # Linux home folder
    r"|/mnt/[a-z]/users"  # Windows user folders seen from WSL
    r"|c:[\\/]{1,2}users"  # Windows user folders, also with escaped backslashes
    r"|[\\]{2}wsl"  # WSL shares seen from Windows
    r"|(?<![a-z0-9-])-ho[m]e-(?=\w)"  # dashed Linux home folder
    r"|(?<![a-z0-9-])-mnt-[a-z]-users-(?=\w)"  # dashed Windows user folders seen from WSL
    r"|(?<![a-z0-9-])c--u[s]ers-(?=\w)"  # dashed Windows user folders
    r"|(?<![a-z0-9-])--w[s]l-",  # dashed WSL shares seen from Windows
    re.IGNORECASE,
)
HUNK_RE = re.compile(r"^@@ -\d+(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
DIFF_OPTIONS = [
    "-U0",
    "--no-color",
    "--no-ext-diff",
    "--no-textconv",
    "--src-prefix=a/",
    "--dst-prefix=b/",
]


@dataclass
class Result:
    """The outcome of one check."""

    name: str
    passed: bool
    detail: str
    output: str = ""
    seconds: float = 0.0


@dataclass
class AddedLine:
    """One added line, with where it is: 'path' or 'commit path', and its line number."""

    where: str
    line: int
    text: str


@dataclass
class Changes:
    """What checks 3 to 5 look at: the staged changes or the commits in a range."""

    lines: list[AddedLine] = field(default_factory=list)
    paths: list[str] = field(default_factory=list)
    empty_note: str | None = None  # set when there is nothing to check
    error: str | None = None  # set when the changes could not be read


class NamesError(Exception):
    """The confidential names could not be loaded. The message never holds a name."""


# ---------------------------------------------------------------- helpers


def find_tool(name: str) -> str | None:
    """Return the path of a command on PATH, or in ~/.local/bin, or None."""
    found = shutil.which(name)
    if found:
        return found
    fallback = Path.home() / ".local" / "bin" / name
    return str(fallback) if fallback.is_file() else None


def run(cmd: list[str], cwd: Path, timeout: float) -> tuple[int | None, str]:
    """Run a command and return (exit code, stdout and stderr together).

    The exit code is None when the command timed out. The command runs in its
    own process group so that a timeout also stops its child processes.
    """
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        out, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        out, _ = proc.communicate()
        return None, out.decode("utf-8", "replace")
    return proc.returncode, out.decode("utf-8", "replace")


def git(repo: Path, *args: str, index: Path | None = None) -> str:
    """Run a git command and return its stdout; raise RuntimeError if it fails.

    With index, git uses that file in place of the repository's own index.
    """
    proc = subprocess.run(
        ["git", "-c", "core.quotePath=false", *args],
        cwd=repo,
        env={**os.environ, "GIT_INDEX_FILE": str(index)} if index else None,
        capture_output=True,
        timeout=GIT_TIMEOUT,
    )
    if proc.returncode != 0:
        message = proc.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError(f"git {args[0]} failed: {message}")
    return proc.stdout.decode("utf-8", "replace")


def split_nul(text: str) -> list[str]:
    """Split NUL-separated git output into its non-empty items."""
    return [item for item in text.split("\0") if item.strip()]


def last_line(text: str) -> str:
    """Return the last non-empty line of some output."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else "(no output)"


def one_line(text: str) -> str:
    """Shorten a detail to one line of at most DETAIL_WIDTH characters."""
    first = text.strip().splitlines()[0] if text.strip() else ""
    return first if len(first) <= DETAIL_WIDTH else first[: DETAIL_WIDTH - 3] + "..."


# ------------------------------------------------- reading the changes


def clean_diff_path(text: str) -> str:
    """Turn the text after '+++ ' in a diff into a plain path."""
    path = text.rstrip("\t")
    if len(path) >= 2 and path.startswith('"') and path.endswith('"'):
        path = path[1:-1]  # git quotes paths with unusual characters
    return path[2:] if path.startswith("b/") else path


def added_lines(diff: str) -> list[AddedLine]:
    """Return the added lines of a git diff or git log -p, with new-file line numbers.

    Hunk headers give how many old and new lines each hunk holds, so a line is
    read as diff content only while the current hunk still has lines left. In
    git log -p output, lines of the form 'commit <hash>' (from the --format
    option) mark where each commit starts.
    """
    found: list[AddedLine] = []
    commit = ""
    path = "?"
    old_left = new_left = 0  # lines still to read in the current hunk
    line_no = 0  # line number in the new file of the next added line
    for raw in diff.split("\n"):
        if old_left > 0 or new_left > 0:
            tag, text = raw[:1], raw[1:]
            if tag == "+":
                where = f"{commit} {path}" if commit else path
                found.append(AddedLine(where, line_no, text))
                line_no += 1
                new_left -= 1
            elif tag == "-":
                old_left -= 1
            elif tag == " ":
                old_left -= 1
                new_left -= 1
                line_no += 1
            elif tag != "\\":  # anything else means the hunk is over
                old_left = new_left = 0
            continue
        if raw.startswith("commit "):
            commit = raw[len("commit ") :].strip()
        elif raw.startswith("+++ "):
            path = clean_diff_path(raw[4:])
        elif match := HUNK_RE.match(raw):
            old_count, new_start, new_count = match.groups()
            old_left = int(old_count) if old_count is not None else 1
            new_left = int(new_count) if new_count is not None else 1
            line_no = int(new_start)
    return found


def message_lines(repo: Path, rev_range: str) -> list[AddedLine]:
    """Return every line of every commit message in the range."""
    out = git(repo, "log", "--format=%x1e%h%x1f%B", rev_range)
    lines: list[AddedLine] = []
    for entry in out.split("\x1e")[1:]:
        commit, _, body = entry.partition("\x1f")
        for number, text in enumerate(body.split("\n"), start=1):
            lines.append(AddedLine(f"{commit} (commit message)", number, text))
    return lines


def collect_changes(repo: Path, rev_range: str | None) -> Changes:
    """Read the staged changes, or the commits in rev_range, once for checks 3 to 5."""
    if rev_range is None:
        if not split_nul(git(repo, "diff", "--cached", "--name-only", "-z")):
            return Changes(empty_note="nothing staged")
        diff = git(repo, "diff", "--cached", *DIFF_OPTIONS)
        paths = git(repo, "diff", "--cached", "--name-only", "-z", "--diff-filter=d")
        return Changes(lines=added_lines(diff), paths=split_nul(paths))

    if int(git(repo, "rev-list", "--count", rev_range).strip()) == 0:
        return Changes(empty_note="no commits in range")
    log = git(
        repo, "log", "-p", "--diff-merges=first-parent", "--format=commit %h", *DIFF_OPTIONS, rev_range
    )
    paths = git(repo, "log", "--format=", "--name-only", "-z", "--diff-filter=d", rev_range)
    return Changes(
        lines=added_lines(log) + message_lines(repo, rev_range),
        paths=sorted(set(split_nul(paths))),
    )


# ------------------------------------------------- confidential names


def load_names() -> list[str]:
    """Read the two confidential names from the file named by CONFIDENTIAL_NAMES_FILE."""
    location = os.environ.get("CONFIDENTIAL_NAMES_FILE")
    if not location:
        raise NamesError(
            "CONFIDENTIAL_NAMES_FILE is not set; set it to the path of the names file"
        )
    try:
        text = Path(location).read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        reason = getattr(exc, "strerror", None) or type(exc).__name__
        raise NamesError(
            f"cannot read the file named by CONFIDENTIAL_NAMES_FILE: {reason}"
        ) from None

    lines = text.splitlines()
    fences = [i for i, line in enumerate(lines) if line.strip() == "---"]
    if len(fences) >= 2:
        body = lines[fences[1] + 1 :]
        first = next((line for line in body if line.strip()), "")
        names = re.findall(r"\*\*(.+?)\*\*", first)[:2]
        if len(names) == 2 and all(re.fullmatch(r"[A-Za-z]+", n) for n in names):
            return names
    raise NamesError("could not read the two names")


def word_pattern(name: str) -> re.Pattern[str]:
    """Match the name as a whole word: no letter right before or right after it."""
    return re.compile(rf"(?<![A-Za-z]){re.escape(name)}(?![A-Za-z])", re.IGNORECASE)


def make_scrubber(names: list[str]) -> Callable[[str], str]:
    """Return a function that replaces every occurrence of a name with [name N]."""
    patterns = [
        (re.compile(re.escape(name), re.IGNORECASE), f"[name {number}]")
        for number, name in enumerate(names, start=1)
    ]

    def scrub(text: str) -> str:
        for pattern, label in patterns:
            text = pattern.sub(label, text)
        return text

    return scrub


# ---------------------------------------------------------------- checks


def export_files(repo: Path, rev_range: str | None, folder: Path) -> None:
    """Copy the files to test into folder: the staged files or, with a range A..B, the files at B."""
    if rev_range is None:
        # Export the index: exactly what the next commit holds, nothing else.
        git(repo, "checkout-index", "--all", "--force", f"--prefix={folder}/")
        return
    end = git(repo, "rev-parse", "--verify", "--end-of-options", rev_range.rsplit("..", 1)[1] + "^{commit}").strip()
    with tempfile.TemporaryDirectory(prefix="precheck-index-") as tmp:
        index = Path(tmp) / "index"  # a separate index, so the repository's own stays as it is
        git(repo, "read-tree", end, index=index)
        git(repo, "checkout-index", "--all", "--force", f"--prefix={folder}/", index=index)


def check_tests(name: str, repo: Path, pandas_spec: str, rev_range: str | None) -> Result:
    """Checks 1 and 2: run the unit tests under one pandas version, on the staged files or the range's end."""
    uvx = find_tool("uvx")
    if uvx is None:
        return Result(name, False, "uvx not found on PATH or in ~/.local/bin")
    cmd = [
        uvx, "--offline", "--with", pandas_spec, "--with", "numpy",
        "--with", "matplotlib", "--with", "torch", "python", "-I", "-m", "unittest", "discover", "-s", "tests",
    ]
    with tempfile.TemporaryDirectory(prefix="precheck-") as tmp:
        export_files(repo, rev_range, Path(tmp))
        code, out = run(cmd, Path(tmp), TEST_TIMEOUT)
    if code is None:
        return Result(name, False, f"timed out after {TEST_TIMEOUT} s", out)
    ran = re.findall(r"^Ran (\d+) tests? in", out, re.MULTILINE)
    verdict = re.findall(r"^(?:OK|FAILED|NO TESTS RAN)\b.*$", out, re.MULTILINE)
    if ran and verdict:
        detail = f"ran {ran[-1]} tests: {verdict[-1].strip()}"
    else:
        detail = f"exit code {code}: {last_line(out)}"
    return Result(name, code == 0, detail, out)


def check_gitleaks(repo: Path, changes: Changes, rev_range: str | None) -> Result:
    """Check 3: scan the staged changes, or the commits in the range, for secrets."""
    name = "gitleaks"
    if changes.error:
        return Result(name, False, changes.error, changes.error)
    if changes.empty_note:
        return Result(name, True, changes.empty_note)
    exe = find_tool("gitleaks")
    if exe is None:
        return Result(name, False, "gitleaks not found on PATH or in ~/.local/bin")
    if rev_range:
        target = [f"--log-opts={rev_range}"]
    else:
        target = ["--pre-commit", "--staged"]
    cmd = [exe, "git", *target, "--redact", "--no-banner", "--no-color", "--verbose", "."]
    code, out = run(cmd, repo, GITLEAKS_TIMEOUT)
    if code is None:
        return Result(name, False, f"timed out after {GITLEAKS_TIMEOUT} s", out)
    leaks = re.search(r"leaks found: (\d+)", out)
    if code == 0:
        detail = "no leaks found"
    elif leaks:
        detail = f"{leaks.group(1)} leaks found (secrets redacted below)"
    else:
        detail = f"gitleaks exit code {code}: {last_line(out)}"
    return Result(name, code == 0, detail, out)


def check_names(
    changes: Changes,
    names: list[str],
    names_error: str | None,
    scrub: Callable[[str], str],
) -> Result:
    """Check 4: count the confidential names, reporting only counts and locations."""
    name = "confidential names"
    if names_error:
        return Result(name, False, names_error, names_error)
    if changes.error:
        return Result(name, False, changes.error, changes.error)
    if changes.empty_note:
        return Result(name, True, changes.empty_note)

    counts: list[int] = []
    report: list[str] = []
    for number, pattern in enumerate((word_pattern(n) for n in names), start=1):
        total = 0
        for item in changes.lines:
            hits = len(pattern.findall(item.text))
            if hits:
                total += hits
                times = f" ({hits} hits)" if hits > 1 else ""
                report.append(f"name {number}: {scrub(item.where)}:{item.line}{times}")
        for path in changes.paths:
            hits = len(pattern.findall(path))
            if hits:
                total += hits
                report.append(f"name {number}: in the file path {scrub(path)}")
        counts.append(total)
    detail = f"name 1: {counts[0]} hits, name 2: {counts[1]} hits"
    return Result(name, sum(counts) == 0, detail, "\n".join(report))


def check_home_paths(changes: Changes) -> Result:
    """Check 5: find personal folder paths in the added lines and the file paths."""
    name = "home paths"
    if changes.error:
        return Result(name, False, changes.error, changes.error)
    if changes.empty_note:
        return Result(name, True, changes.empty_note)

    total = 0
    report: list[str] = []
    for item in changes.lines:
        found = HOME_PATH_RE.findall(item.text)
        if found:
            total += len(found)
            report.append(f"{item.where}:{item.line}: {', '.join(found)}")
    for path in changes.paths:
        found = HOME_PATH_RE.findall(path)
        if found:
            total += len(found)
            report.append(f"in the file path {path}: {', '.join(found)}")
    if total == 0:
        return Result(name, True, "no home paths")
    return Result(name, False, f"{total} hits in {len(report)} places", "\n".join(report))


# ------------------------------------------------------------------ main


def rev_range_arg(value: str) -> str:
    """Accept a range of the form A..B with no spaces and no leading dash."""
    if not re.fullmatch(r"[^\s-]\S*\.\.\S+", value):
        raise argparse.ArgumentTypeError("expected A..B, for example origin/main..HEAD")
    return value


def timed(name: str, job: Callable[[], Result]) -> Result:
    """Run one check, time it, and turn a crash into a failed result."""
    start = time.monotonic()
    try:
        result = job()
    except Exception as exc:  # a crash in one check must not hide the others
        result = Result(name, False, f"check crashed: {type(exc).__name__}: {exc}")
    result.seconds = time.monotonic() - start
    return result


def summary(results: list[Result]) -> str:
    """Build the table, the output of each failed check and the closing line."""
    rows = [("Check", "Result", "Seconds", "Detail")]
    for r in results:
        rows.append((r.name, "PASS" if r.passed else "FAIL", f"{r.seconds:.1f}", one_line(r.detail)))
    w0, w1, w2 = (max(len(row[i]) for row in rows) for i in range(3))
    lines = [f"{a:<{w0}}  {b:<{w1}}  {c:>{w2}}  {d}" for a, b, c, d in rows]
    for r in results:
        if not r.passed and r.output.strip():
            lines += ["", f"--- {r.name}: last {TAIL_LINES} lines of output ---"]
            lines += r.output.rstrip().splitlines()[-TAIL_LINES:]
    lines += ["", NEXT_STEP]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run every pre-commit check at the same time and print one summary."
    )
    parser.add_argument(
        "--range",
        dest="rev_range",
        type=rev_range_arg,
        metavar="A..B",
        help="check the commits in this range instead of the staged changes",
    )
    args = parser.parse_args(argv)

    try:
        repo = Path(git(Path.cwd(), "rev-parse", "--show-toplevel").strip())
    except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
        print(f"precheck: not inside a git repository ({exc})", file=sys.stderr)
        return 2

    names: list[str] = []
    names_error: str | None = None
    try:
        names = load_names()
    except NamesError as exc:
        names_error = str(exc)
    scrub = make_scrubber(names)

    try:
        changes = collect_changes(repo, args.rev_range)
    except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as exc:
        changes = Changes(error=f"could not read the changes: {exc}")

    jobs: list[tuple[str, Callable[[], Result]]] = [
        ("tests (current pandas)", lambda: check_tests("tests (current pandas)", repo, "pandas", args.rev_range)),
        ("tests (pandas<3)", lambda: check_tests("tests (pandas<3)", repo, "pandas<3", args.rev_range)),
        ("gitleaks", lambda: check_gitleaks(repo, changes, args.rev_range)),
        ("confidential names", lambda: check_names(changes, names, names_error, scrub)),
        ("home paths", lambda: check_home_paths(changes)),
    ]
    print(f"precheck: running {len(jobs)} checks at the same time...", file=sys.stderr, flush=True)
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        results = list(pool.map(lambda job: timed(*job), jobs))

    # Every printed line passes through scrub, so no name can reach the screen
    # even if it turns up in test output, gitleaks output or an error message.
    print(scrub(summary(results)))
    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
