#!/usr/bin/env python3
"""Count ForecastBench's practice and test questions, and keep the test answers sealed.

ForecastBench is a public contest that tests language models on forecasting. This
script gives every question count in the approved design,
records/forecastbench_test_design_decision_models_12-21-2026-rev01.md. It never
counts, prints or stores a yes-or-no total, a mean answer or a price beside an
answer. tools/forecastbench_practice_check.py reads the data through it.

THE RULE. The answers of the test questions stay unread until after 31 January
2027. The answer is the field "resolved_to". The class PracticeAnswers is the only
code that reads it, and it reads it only for the practice questions, which dates
alone admit. Asking it for any other question's answer raises SealedAnswer. Every
other reader drops the field while the file is being parsed. PracticeAnswers works
out for itself which questions may be read, so no caller can widen the set.

THE SETS, from the design:
  Practice: a question's first freeze date is 28 February 2026 or earlier, and so
    is the close date listed that day. It is usable if it was resolved after that
    freeze date and by 28 February 2026, with the value 0 or 1.
  Test: the question's first freeze date after 1 March 2026, with a close date
    listed that day of 31 January 2027 or earlier. It is usable, so far, if it was
    resolved after that freeze date and by 31 January 2027.
A question answered by 28 February 2026 never enters the test set, even if it was
priced again later. The freeze date is the day ForecastBench recorded the crowd's price.
Combination questions and data series (such as stock prices) are left out.

ONE CHANGE FROM THE EARLIER COUNT. The design names the script count_options.py. It
also looked at each test answer, to see that it was exactly 0 or 1, and printed
nothing about it. This version does not look. It counts a test question as usable
from the "resolved" flag and the dates. The counts are the same, because the
earlier count found no resolved question with another value.

EVENTS. merged_groups joins questions that seem to ask about one event. It joins
two questions when any of three estimates does: the event named in the link, the
question text without numbers and dates, or the text without the rival's name in
"Will <name> win the X?". The functions come from the count of 21 December 2026.

HOW TO RUN. DATA is a folder outside every repository that holds ForecastBench's
question_sets/ and resolution_sets/ and a MANIFEST.txt with one row for each file,
"file name | bytes | SHA-256":

    python3 -I tools/forecastbench_count.py ~/data/forecasting/forecastbench_2026-12-21

ForecastBench's files carry the CC BY-SA 4.0 licence and stay out of git.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

MARKETS = ("polymarket", "metaculus", "manifold", "infer", "kalshi")
PRACTICE_END = "2026-02-28"      # last freeze, listed close and answer date of the practice set
TEST_AFTER = "2026-03-01"        # a test question's freeze date is later than this day
TEST_CLOSE = "2027-01-31"        # last listed close and answer date of the test set
FILES_RUN_TO = "2026-12-19"      # the day that the resolution files run to
MONTHS = ("january|february|march|april|may|june|july|august|september|october|november|december|"
          "jan|feb|mar|apr|jun|jul|aug|sept|sep|oct|nov|dec")

Key = tuple[str, str]            # source site and question id


class SealedAnswer(Exception):
    """Raised when code asks for the answer of a question that is not a practice question."""


# --------------------------------------------------------------------------
# Reading the files
# --------------------------------------------------------------------------

def check_manifest(data: Path) -> dict[str, str]:
    """Check every file against MANIFEST.txt. Returns each file's SHA-256."""
    out = {}
    for line in (data / "MANIFEST.txt").read_text(encoding="utf-8").splitlines():
        parts = [part.strip() for part in line.split("|")]
        if len(parts) != 3 or not re.fullmatch(r"[0-9a-f]{64}", parts[2]):
            continue
        raw = (data / parts[0]).read_bytes()
        if len(raw) != int(parts[1]) or hashlib.sha256(raw).hexdigest() != parts[2]:
            raise ValueError(f"{parts[0]} does not match MANIFEST.txt")
        out[parts[0]] = parts[2]
    if not out:
        raise ValueError("MANIFEST.txt lists no file")
    for sub in ("question_sets", "resolution_sets"):
        for path in (data / sub).glob("20*.json"):
            if f"{sub}/{path.name}" not in out:
                raise ValueError(f"{sub}/{path.name} is not in MANIFEST.txt")
    return out


def is_single(row: dict) -> bool:
    """One question from a prediction market or forecasting site, not a combination."""
    return row["source"] in MARKETS and isinstance(row["id"], str)


def read_questions(data: Path) -> dict[Key, list[dict]]:
    """Each question's records, one per question set that holds it, earliest first."""
    out: dict[Key, list[dict]] = defaultdict(list)
    for path in sorted((data / "question_sets").glob("20*.json")):
        for q in json.loads(path.read_text(encoding="utf-8"))["questions"]:
            if is_single(q):
                out[(q["source"], q["id"])].append({
                    "source": q["source"], "id": q["id"], "url": q["url"], "set": path.name,
                    "question": q["question"], "background": q["background"] or "",
                    "decided": q["freeze_datetime"][:10],
                    "close": str(q["market_info_close_datetime"])[:10],
                    "price": float(q["freeze_datetime_value"])})
    for records in out.values():
        records.sort(key=lambda r: (r["decided"], "human" in r["set"], r["set"]))
    return dict(out)


def _resolution_rows(data: Path, with_practice_answers: bool = False):
    """The resolution files' single-question rows. The answer value is dropped while the
    file is being parsed. With with_practice_answers, the practice questions keep theirs;
    this function works out for itself, from dates alone, which questions those are."""
    may_read = frozenset(practice_by_dates(read_questions(data), read_answer_dates(data))
                         if with_practice_answers else ())

    def seal(row: dict) -> dict:
        if "resolved_to" in row:
            key = row.get("id")
            if isinstance(key, list) or (row.get("source"), key) not in may_read:
                del row["resolved_to"]
        return row
    for path in sorted((data / "resolution_sets").glob("20*.json")):
        text = path.read_text(encoding="utf-8")
        for row in json.loads(text, object_hook=seal)["resolutions"]:
            if is_single(row):
                yield row


def read_answer_dates(data: Path) -> dict[Key, str]:
    """The answer date of every question marked resolved. Reads no answer value."""
    out: dict[Key, str] = {}
    for row in _resolution_rows(data):
        if row["resolved"] is True:
            key, day = (row["source"], row["id"]), row["resolution_date"][:10]
            if out.setdefault(key, day) != day:
                raise ValueError("two resolution files give one question different answer dates")
    return out


# --------------------------------------------------------------------------
# The two sets, from dates alone
# --------------------------------------------------------------------------

def practice_entered(questions: dict[Key, list[dict]]) -> dict[Key, dict]:
    """Practice questions as they entered, each with its first record."""
    return {k: r[0] for k, r in questions.items()
            if r[0]["decided"] <= PRACTICE_END and r[0]["close"] <= PRACTICE_END}


def practice_by_dates(questions: dict[Key, list[dict]], dates: dict[Key, str]) -> dict[Key, dict]:
    """Practice questions with an answer dated after the freeze date and by 28 February 2026."""
    return {k: r for k, r in practice_entered(questions).items()
            if k in dates and r["decided"] < dates[k] <= PRACTICE_END}


def later_entered(questions: dict[Key, list[dict]], dates: dict[Key, str],
                  close: str = TEST_CLOSE) -> dict[Key, dict]:
    """Test questions as they entered, each with its first record after 1 March 2026.
    A question answered by 28 February 2026 never enters."""
    out = {}
    for k, records in questions.items():
        if k in dates and dates[k] <= PRACTICE_END:
            continue
        later = [r for r in records if r["decided"] > TEST_AFTER]
        if later and later[0]["close"] <= close:
            out[k] = later[0]
    return out


def later_resolved(entered: dict[Key, dict], dates: dict[Key, str], by: str = TEST_CLOSE) -> set[Key]:
    """Test questions marked resolved after their freeze date and by a day."""
    return {k for k, r in entered.items() if k in dates and r["decided"] < dates[k] <= by}


class PracticeAnswers:
    """The answers of the practice questions, and of no other question."""

    def __init__(self, data: Path) -> None:
        questions, dates = read_questions(data), read_answer_dates(data)
        self.admitted = frozenset(practice_by_dates(questions, dates))
        self._value: dict[Key, int] = {}
        self.not_yes_or_no: set[Key] = set()
        for row in _resolution_rows(data, with_practice_answers=True):
            key = (row["source"], row["id"])
            if key not in self.admitted or row["resolved"] is not True:
                continue
            value = row["resolved_to"]
            if value not in (0, 1):
                self.not_yes_or_no.add(key)
            elif self._value.setdefault(key, int(value)) != value:
                raise ValueError("two resolution files give one practice question different answers")

    def usable(self) -> frozenset[Key]:
        """The practice questions with a clear yes or no."""
        return frozenset(set(self._value) - self.not_yes_or_no)

    def value(self, key: Key) -> int:
        """1 for yes and 0 for no. Raises SealedAnswer for any question outside the practice set."""
        if key not in self.admitted:
            raise SealedAnswer("this question is not a practice question, so its answer stays unread")
        if key not in self.usable():
            raise KeyError("this practice question has no clear yes or no")
        return self._value[key]


# --------------------------------------------------------------------------
# Events: an estimate of which questions ask about one thing
# --------------------------------------------------------------------------

def plain(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def text_group(q: dict) -> str:
    """Question text with every word that holds a digit, and every month name, removed."""
    t = re.sub(r"\S*\d\S*", " ", q["question"].lower())
    t = re.sub(rf"\b({MONTHS})\b", " ", t)
    return q["source"] + "|t|" + re.sub(r"[^a-z]+", " ", t).strip()


def address_group(q: dict) -> str:
    """The event in the link or the id. Only Kalshi's link names one.

    Polymarket's link names the single market, so its thresholds and trailing serial
    numbers are removed and its dates are kept: one ladder of thresholds for one date
    is one group. Metaculus, Manifold and INFER give each question its own page."""
    s, last = q["source"], q["url"].rstrip("/").split("/")[-1].lower()
    if s == "kalshi":
        return s + "|a|" + last
    if s == "polymarket":
        words, keep = last.split("-"), []
        for i, word in enumerate(words):
            if (not re.search(r"\d", word) or re.fullmatch(r"20[2-4]\d", word)
                    or (i and re.fullmatch(MONTHS, words[i - 1]) and re.fullmatch(r"\d{1,2}", word))):
                keep.append(word)
        return s + "|a|" + "-".join(keep)
    return s + "|a|" + q["id"]


def predicate_group(q: dict) -> str:
    """'Will <name> win the X?' becomes 'win the X', so rival names in one contest join."""
    t = re.sub(r"\[yes:.*$", "", q["question"].lower())
    m = re.match(r"\s*will (.+?) \b(win|be|become|finish|have|lead|advance|qualify|make|get|leave|"
                 r"receive|reach|announce|release|sign|host|perform)\b (.+)", t)
    if not m or len(plain(m.group(3)).split()) < 3:
        return q["source"] + "|q|" + plain(q["question"])
    return q["source"] + "|p|" + m.group(2) + " " + plain(m.group(3))


def merged_groups(qs: list[dict]) -> dict[Key, Key]:
    """Join two questions when any of the three estimates joins them. Each question gets
    its event's name, which is the first key, in sorted order, among the event's questions."""
    parent: dict[str, str] = {}

    def find(a: str) -> str:
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for q in qs:
        a = find(address_group(q))
        for other in (text_group(q), predicate_group(q)):
            parent[find(other)] = a
            a = find(a)
    name: dict[str, Key] = {}
    for q in sorted(qs, key=lambda q: (q["source"], q["id"])):
        name.setdefault(find(address_group(q)), (q["source"], q["id"]))
    return {(q["source"], q["id"]): name[find(address_group(q))] for q in qs}


# --------------------------------------------------------------------------
# The counts
# --------------------------------------------------------------------------

def by_source(keys) -> dict[str, int]:
    c = Counter(k[0] for k in keys)
    return {s: c[s] for s in MARKETS if c[s]}


def count(data: Path) -> dict:
    """Every count in the design's table of sets."""
    questions, dates = read_questions(data), read_answer_dates(data)
    entered = practice_entered(questions)
    usable = PracticeAnswers(data).usable()
    test = later_entered(questions, dates)
    closed = later_entered(questions, dates, FILES_RUN_TO)
    events = merged_groups([entered[k] for k in usable])
    sizes = Counter(events.values())
    return {
        "different questions": len(questions),
        "practice": {
            "entered": len(entered), "usable": len(usable), "usable by source": by_source(usable),
            "events among the usable": len(sizes),
            "questions in the largest event": max(sizes.values(), default=0),
            "events of one question": sum(n == 1 for n in sizes.values()),
            "not usable": len(entered) - len(usable),
            "not usable, by source": by_source(set(entered) - usable)},
        "test, answers unread": {
            "entered so far": len(test), "marked resolved so far": len(later_resolved(test, dates)),
            "listed close by 19 December 2026": len(closed),
            "of them, marked resolved by that day": len(later_resolved(closed, dates, FILES_RUN_TO))},
        "in both sets as entered": len(set(entered) & set(test)),
        "usable in practice and also entered in the test set": len(usable & set(test)),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Count ForecastBench's practice and test questions.")
    ap.add_argument("data", type=Path, help="the folder with question_sets/ and resolution_sets/")
    args = ap.parse_args(argv)
    print("files that match their SHA-256:", len(check_manifest(args.data)))
    print(json.dumps(count(args.data), indent=1))


if __name__ == "__main__":
    main()
