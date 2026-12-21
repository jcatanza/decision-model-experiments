#!/usr/bin/env python3
"""Crowd-forecast check on Manifold's yes-or-no questions (a candidate fourth testbed).

The question: does trusting the crowd's own forecast leave room for something
better? Manifold is a prediction market with play money, and each yes-or-no
question has a crowd probability. If simple rules fitted on older questions
cannot beat the crowd's price on newer ones, forecasting questions look like a
poor testbed for a trained decision model. No language model runs here.

The data are two of Manifold's own free files, from the public page
https://docs.manifold.markets/data : "Bets data 2024-07-04" and "Markets data
2024-07-06". They are for personal and non-commercial use only.

THE DESIGN, fixed on 20 December 2026 (request 382), before the files were
downloaded and before any figure was seen:
  1. Decision time: 7 days after the question's creation. Second looks: 1 day
     and 30 days after creation. A question's inclusion and its forecast use
     nothing later than its decision time: not its resolution time, its final
     number of bettors, its final volume or a close date edited later.
  2. Questions: yes-or-no, still unresolved and still open for betting at the
     decision time, with at least 10 different bettors by then, counted from
     the bets file. The scores use those that later resolved YES or NO. Those
     that resolved another way, or were unresolved when the file was made, are
     counted by month of creation. The main result is repeated on questions
     created before 1 January 2024, where fewer are unresolved.
  3. The crowd's forecast: the market's probability just before the decision
     time, rebuilt from the last bet before it.
  4. Fitting set: decision time and resolution both before 1 July 2023,
     00:00 UTC. Held-out set: decision time on or after that date. Nothing is
     tuned on the held-out set.
  5. Options at each question: bet yes, bet no, or no bet, for one share at the
     crowd's price p. Bet yes pays 1 - p if YES and -p if NO. Bet no pays p if
     NO and -(1 - p) if YES. No bet pays 0. The payoffs ignore fees and the way
     a real bet moves the price, so they are higher than a real bettor's.
  6. Rules, fitted on the fitting set only, each setting chosen by a 5-fold
     cross-check whose folds are 5 consecutive blocks in resolution order (each
     block held out once, the rule fitted on the other four):
       calibration rule: 10 equal bins of p, each bin's YES rate from the
         fitting set; bet the side whose rate beats p by more than m;
       long-shot rule: bet no when p < t, bet yes when p > 1 - t;
       recalibration curve: q = sigmoid(a * logit(p) + b), fitted by maximum
         likelihood; bet the side of q when |q - p| > m.
  7. Report on the held-out set: the crowd's Brier score (the mean squared gap
     between forecast and outcome) and its calibration table; the recalibrated
     forecast's Brier score and the paired difference; each rule's number of
     bets and its mean payoff per question and per bet; 95% ranges from 10,000
     bootstrap samples that redraw whole question creators; and the smallest
     mean payoff that the held-out set could detect 80% of the time at the 5%
     level.
  8. The reading, fixed in advance: "room found" if a rule's mean payoff per
     question on the held-out set has a 95% range wholly above zero at the
     7-day decision time; "no room found by simple rules" otherwise. Simple
     rules that fail do not prove that a trained model would fail.

CHOICES made where the design is silent, also before the download:
  a. The markets file holds one close date per question, the last one set, and
     no history of edits. A question counts as closed when that date is at or
     before the decision time. A question that was open at the decision time
     cannot be dropped by a later edit, unless the edit set a date already
     past. The file cannot show a question that was closed at the decision
     time and reopened later; it is wrongly kept. So the 7-day look is also run
     with the close date ignored, which no edit of any kind can change.
  b. A bettor counts from the first moment one of their bets was filled, at
     least in part. A limit order (a standing offer at a set price) counts
     from its first fill, not from when it was placed. Redemptions (paired yes
     and no shares cancelled by the site) and a market's opening stake do not
     count. The question's creator and automated accounts count like anyone.
  c. Every bet record carries the price before and after it, unfilled orders
     and redemptions included. The forecast is the price after the last record
     created strictly before the decision time. When several share that last
     millisecond, it is the price that no other one of them starts from, and
     failing that the last in the file's order.
  d. A question needs a decision time no later than the last bet in the bets
     file, because its price is unknown after that.
  e. Only markets with Manifold's standard market maker for yes-or-no questions
     ("cpmm-1") and its play money enter. Early 2022's older market type did
     not sell shares at the crowd's price. The others are counted.
  f. Settings tried: m in 0.30, 0.20, 0.15, 0.10, 0.075, 0.05, 0.03, 0.02, 0.01
     and 0; t in 0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40 and 0.50.
     A tie goes to the setting that bets less. A bin with no fitting question
     never bets. The recalibration curve clips p to 0.0001 and 0.9999, and a
     tiny penalty (0.000001) keeps its fit finite.
  g. Each look has its own fitting set, rules and held-out set. The repeat on
     questions created before 1 January 2024 keeps the fitted rules and drops
     later questions from the held-out set.
  h. The bootstrap always redraws creators, with seed 20261215, and takes the
     2.5th and 97.5th percentiles. Every figure of one held-out set uses the
     same redraws, so differences are paired. A sample in which a rule places
     no bet is left out of its range per bet, and counted.
  i. The smallest detectable mean payoff is 2.80 (1.96 + 0.84) times the
     bootstrap standard error: once for each rule's own bets, and once for a
     rule that bets yes on every held-out question.
  j. The reading passes if any one of the three rules passes, which gives luck
     three chances. The 1-day and 30-day looks, the repeat on older questions
     and the run without close dates are reported beside it and do not decide it.
  k. A question whose record lacks an id, a creator or a creation time, or that
     resolved with no resolution time, is dropped and counted. A question that
     was resolved, reopened and resolved again carries only its last resolution
     time, and the file cannot show it.
  l. The price before the first bet at or after the decision time is saved too.
     It checks the rebuilt forecast, which it should equal, and does nothing else.

CHANGED AFTER THE DOWNLOAD, from the two files' field names, times and record
counts, before any outcome or score was seen. Each change is to the reading:
  b. The bets file flags no redemption and no opening stake. It flags 791
     records as isLiquidityProvision: money added to a market's pool, which
     leaves the price where it was. They do not count as bets. A scan found no
     record with a redemption's shape (shares given up, price unchanged, no
     fills) that is anyone's first bet on a question, so unflagged redemptions
     add no bettor. 90 people's first bet is a sale of shares after they added
     money to the pool; a sale is a trade, so they count.
  c. Two records on these questions give a price outside 0 to 1. Such a record
     carries no forecast, and is counted.
  e. Manifold later turned its older markets into the standard type, and the
     markets file labels them with the new type. The field cfmmConversionTime
     says when. A question whose conversion came after its decision time was
     still the older type then, so choice (e) leaves it out.

ADDED AFTER THE RESULTS were seen, on 21 December 2026. These figures sit under
"after_the_results" in results.json. They are outside the design and do not
decide the reading:
  - each rule's payoff minus the payoff of always betting no, on the same
    questions;
  - how much the bets on unresolved questions would have to lose, on average,
    to cancel each rule's payoff on the resolved ones;
  - how far prices moved from day 7 to day 30, on questions that later resolved
    and on those still unresolved when the file was made;
  - the 7-day look with the converted markets of change (e) kept.

HOW TO RUN. DATA is the folder ~/data/forecasting/manifold_dumps_2024-07 outside
every repository. It holds the two zip files and a MANIFEST.txt with one row
for each, "file name | bytes | SHA-256". OUT is a results folder under runs/. Run the
script from the repository, never from inside DATA.

  List what each zip holds, before anything is read:
      python3 -I tools/crowd_forecast_check.py list DATA
  Read both files as streams, without unpacking them to disk:
      python3 -I tools/crowd_forecast_check.py extract DATA --out OUT
  Fit the rules and score them:
      uvx --offline --with numpy --with matplotlib python -I \\
          tools/crowd_forecast_check.py analyse OUT

The extract step writes questions.jsonl (one row per yes-or-no question: ids,
times, outcome and the state at each decision time) and extract.json (counts).
It saves no question text, no user name and no bettor's id. The analysis writes
results.json and calibration.png. All of it stays out of git.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import math
import re
import stat
import sys
import zipfile
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

MARKETS_ZIP = "manifold-contracts-20240706.json.zip"
BETS_ZIP = "manifold-dump-bets-04072024.json.zip"

DAY_MS = 86_400_000
LOOKS = {"day7": 7, "day1": 1, "day30": 30}   # days after creation; day7 decides the reading
MAIN_LOOK = "day7"
SPLIT = "2023-07-01"
OLDER_BEFORE = "2024-01-01"
MIN_BETTORS = 10

SEED = 20261215
N_BOOT = 10_000
BOOT_CHUNK = 200
N_FOLDS = 5
N_BINS = 10
M_GRID = (0.30, 0.20, 0.15, 0.10, 0.075, 0.05, 0.03, 0.02, 0.01, 0.0)   # fewest bets first
T_GRID = (0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)    # fewest bets first
RULES = ("calibration", "long_shot", "recalibration")
Z95 = 1.959963984540054
Z80 = 0.8416212335729143

READ_CHARS = 1 << 24           # characters read from a zip at a time
MAX_OBJECT_CHARS = 1 << 28     # one record longer than this means a broken file
DATA_SUFFIXES = (".json", ".jsonl", ".ndjson")
SEPARATORS = re.compile(r"[\s,\[\]]*")
SAME_PRICE = 1e-9


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------

def utc_ms(day: str) -> int:
    """Milliseconds since 1970 at 00:00 UTC of an ISO date such as 2023-07-01."""
    d = dt.datetime.fromisoformat(day).replace(tzinfo=dt.timezone.utc)
    return int(d.timestamp() * 1000)


def iso(ms: int | None) -> str | None:
    if ms is None:
        return None
    return dt.datetime.fromtimestamp(ms / 1000, dt.timezone.utc).isoformat(timespec="seconds")


def month(ms: int) -> str:
    return dt.datetime.fromtimestamp(ms / 1000, dt.timezone.utc).strftime("%Y-%m")


def as_ms(value) -> int | None:
    """A time in milliseconds, or None. Anything but a number stops the run."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"a time is a {type(value).__name__}, not a number of milliseconds")
    return int(value)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------
# Reading the two zip files, as untrusted data
# --------------------------------------------------------------------------

def read_manifest(path: Path) -> dict[str, tuple[int, str]]:
    """Each file's size and SHA-256 from MANIFEST.txt's 'name | bytes | SHA-256' rows."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = [p.strip() for p in line.split("|")]
        if len(parts) >= 3 and re.fullmatch(r"[0-9a-f]{64}", parts[2]):
            out[parts[0]] = (int(parts[1]), parts[2])
    return out


def check_fingerprint(path: Path, manifest: dict[str, tuple[int, str]]) -> str:
    if path.name not in manifest:
        sys.exit(f"{path.name}: MANIFEST.txt has no row for it")
    size, want = manifest[path.name]
    got = sha256_file(path)
    if path.stat().st_size != size or got != want:
        sys.exit(f"{path.name}: size or SHA-256 does not match MANIFEST.txt")
    return got


def is_mac_litter(name: str) -> bool:
    """The hidden entries a Mac adds to a zip. They are never read."""
    last = name.rsplit("/", 1)[-1]
    return name.startswith("__MACOSX/") or last == ".DS_Store"


def data_members(z: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    """The zip's data files. Stops at a script, a link, an encrypted entry or a
    path that leads outside the zip's own folder."""
    members = []
    for info in z.infolist():
        name = info.filename
        if (name.startswith("/") or "\\" in name or re.match(r"[A-Za-z]:", name)
                or ".." in name.split("/")):
            raise ValueError(f"path outside the zip's folder: {name!r}")
        if stat.S_ISLNK(info.external_attr >> 16):
            raise ValueError(f"a link, not a file: {name!r}")
        if info.flag_bits & 0x1:
            raise ValueError(f"encrypted: {name!r}")
        if info.is_dir() or is_mac_litter(name):
            continue
        if not name.lower().endswith(DATA_SUFFIXES):
            raise ValueError(f"not a data file: {name!r}")
        members.append(info)
    if not members:
        raise ValueError("the zip holds no data file")
    return members


def stream_objects(raw, read_chars: int = READ_CHARS,
                   max_chars: int = MAX_OBJECT_CHARS) -> Iterator[dict]:
    """Each record of a JSON file, one at a time: a list of objects, or one
    object per line. Holds only the text not yet decoded."""
    text = io.TextIOWrapper(raw, encoding="utf-8")
    decode = json.JSONDecoder().raw_decode
    buf, pos, ended = "", 0, False
    while True:
        pos = SEPARATORS.match(buf, pos).end()
        if pos < len(buf):
            try:
                obj, pos = decode(buf, pos)
            except json.JSONDecodeError:
                if ended or len(buf) - pos > max_chars:
                    raise ValueError("a record is broken, or the file is one giant object") from None
            else:
                if not isinstance(obj, dict):
                    raise ValueError(f"expected an object per record, found a {type(obj).__name__}")
                yield obj
                continue
        elif ended:
            return
        more = text.read(read_chars)
        ended = not more
        buf, pos = buf[pos:] + more, 0


def zip_records(path: Path) -> Iterator[dict]:
    """Every record of every data file in a zip, read without unpacking it to disk."""
    with zipfile.ZipFile(path) as z:
        for info in data_members(z):
            with z.open(info) as raw:
                yield from stream_objects(raw)


# --------------------------------------------------------------------------
# One question's state at each decision time
# --------------------------------------------------------------------------

class Question:
    """What the two files say about one question.

    times, last, after and traded_by hold the state at each decision time. They
    never read the question's close date, resolution or final counts.
    """

    __slots__ = ("id", "creator", "created", "close", "resolved", "outcome", "converted",
                 "times", "last", "after", "traders", "bets", "file_bettors")

    def __init__(self, id, creator, created, close=None, resolved=None, outcome="unresolved",
                 converted=None, file_bettors=None):
        self.id, self.creator, self.created = id, creator, created
        self.close, self.resolved, self.outcome = close, resolved, outcome
        self.converted = converted          # when an older market became the standard type
        self.times = [created + days * DAY_MS for days in LOOKS.values()]
        self.last = [None] * len(LOOKS)     # [time, [(price before, price after), ...]]
        self.after = [None] * len(LOOKS)    # the same for the first record from the decision time on
        self.traders = {}                   # bettor's number in this run -> time of the first fill
        self.bets = 0
        self.file_bettors = file_bettors    # the markets file's final count: a data check only


def outcome_of(m: dict) -> str:
    """YES, NO, another way (such as N/A or a percentage), or unresolved."""
    resolution = m.get("resolution")
    if resolution in ("YES", "NO"):
        return resolution
    return "other" if resolution is not None or m.get("isResolved") else "unresolved"


def read_market(m: dict) -> tuple[str, Question | None]:
    """Why a market is left out of the yes-or-no questions, or "kept" and the question."""
    if m.get("outcomeType") != "BINARY":
        return "not a yes-or-no question", None
    if m.get("mechanism") != "cpmm-1" or m.get("token") not in (None, "MANA"):
        return "not the standard play-money market maker", None
    created, resolved = as_ms(m.get("createdTime")), as_ms(m.get("resolutionTime"))
    if not m.get("id") or not m.get("creatorId") or created is None:
        return "record lacks an id, a creator or a creation time", None
    outcome = outcome_of(m)
    if outcome != "unresolved" and resolved is None:
        return "resolved with no resolution time", None
    if outcome == "unresolved":
        resolved = None
    return "kept", Question(m["id"], m["creatorId"], created, as_ms(m.get("closeTime")),
                            resolved, outcome, as_ms(m.get("cfmmConversionTime")),
                            m.get("uniqueBettorCount"))


def fill_time(bet: dict) -> int | None:
    """When a bet was first filled, at least in part, or None if it never was.

    A limit order's record is updated as later bets fill it, so its amount says
    nothing about the decision time. Each fill carries its own time.
    """
    if bet.get("isLiquidityProvision") or bet.get("isRedemption") or bet.get("isAnte"):
        return None
    placed, fills = as_ms(bet["createdTime"]), bet.get("fills")
    if fills:
        times = [as_ms(f.get("timestamp")) for f in fills if f.get("amount")]
        times = [t for t in times if t is not None]
        return max(placed, min(times)) if times else None
    if fills is None and bet.get("limitProb") is None:   # a plain bet from before limit orders
        return placed if bet.get("amount") else None
    return None


def has_prices(bet: dict) -> bool:
    """Whether a record's prices before and after it are both between 0 and 1."""
    return all(p is not None and 0 <= p <= 1 for p in (bet.get("probBefore"), bet.get("probAfter")))


def add_bet(q: Question, bet: dict, bettors: dict[str, int]) -> int:
    """Add one bet record to its question's state; returns the record's time."""
    t = as_ms(bet["createdTime"])
    q.bets += 1
    if has_prices(bet):
        pair = (float(bet["probBefore"]), float(bet["probAfter"]))
        for i, decision in enumerate(q.times):
            if t < decision:
                kept = q.last[i]
                if kept is None or t > kept[0]:
                    q.last[i] = [t, [pair]]
                elif t == kept[0]:
                    kept[1].append(pair)
            else:
                kept = q.after[i]
                if kept is None or t < kept[0]:
                    q.after[i] = [t, [pair]]
                elif t == kept[0]:
                    kept[1].append(pair)
    filled = fill_time(bet)
    if filled is not None and filled < max(q.times):
        who = bettors.setdefault(bet["userId"], len(bettors))
        if filled < q.traders.get(who, filled + 1):
            q.traders[who] = filled
    return t


def chain_end(pairs: list[tuple[float, float]], end: int) -> float:
    """Of the records that share one millisecond, the price the last one leaves
    (end = 1) or the first one starts from (end = 0)."""
    other = 1 - end
    for i in range(len(pairs) - 1, -1, -1) if end else range(len(pairs)):
        linked = any(j != i and abs(pairs[j][other] - pairs[i][end]) < SAME_PRICE
                     for j in range(len(pairs)))
        if not linked:
            return pairs[i][end]
    return pairs[-1 if end else 0][end]


def question_row(q: Question) -> dict:
    """The saved row of one question: ids, times, outcome and each decision time's state."""
    looks = {}
    for i, look in enumerate(LOOKS):
        t, last, after = q.times[i], q.last[i], q.after[i]
        looks[look] = {"t": t,
                       "price": chain_end(last[1], 1) if last else None,
                       "price_time": last[0] if last else None,
                       "bettors": sum(1 for first in q.traders.values() if first < t),
                       "check_next_price": chain_end(after[1], 0) if after else None}
    return {"id": q.id, "creator": q.creator, "created": q.created, "close": q.close,
            "resolved": q.resolved, "outcome": q.outcome, "converted": q.converted, "looks": looks}


def build_questions(markets, bets) -> tuple[list[dict], dict]:
    """One row per yes-or-no question, and the counts, from two streams of records."""
    questions: dict[str, Question] = {}
    left_out, repeated = Counter(), 0
    market_ids = set()
    n_markets = 0
    for m in markets:
        n_markets += 1
        market_ids.add(m.get("id"))
        why, q = read_market(m)
        left_out[why] += 1
        if q is not None:
            repeated += q.id in questions
            questions[q.id] = q       # a repeated id keeps its last record
    bettors: dict[str, int] = {}
    n_bets = used = priceless = liquidity = homeless = 0
    data_start = data_end = None
    for bet in bets:
        n_bets += 1
        liquidity += bool(bet.get("isLiquidityProvision"))
        homeless += bet.get("contractId") not in market_ids
        q = questions.get(bet.get("contractId"))
        if q is None:
            t = as_ms(bet.get("createdTime"))
        else:
            used += 1
            priceless += not has_prices(bet)
            t = add_bet(q, bet, bettors)
        if t is not None and (data_end is None or t > data_end):
            data_end = t
        if t is not None and (data_start is None or t < data_start):
            data_start = t
    converted = [q.created for q in questions.values() if q.converted is not None]
    silent = sum(1 for q in questions.values() if not q.bets and (q.file_bettors or 0) >= MIN_BETTORS)
    summary = {"markets_in_file": n_markets, "markets_by_result": dict(left_out),
               "repeated_market_ids": repeated, "questions": len(questions),
               "bets_in_file": n_bets, "bets_on_these_questions": used,
               "bets_with_a_price_missing_or_outside_0_to_1": priceless,
               "bets_on_markets_missing_from_the_markets_file": homeless,
               "records_that_only_add_money_to_a_market": liquidity,
               "first_bet_utc": iso(data_start), "last_bet_ms": data_end, "last_bet_utc": iso(data_end),
               "questions_converted_from_the_older_type": len(converted),
               "last_creation_of_a_converted_question_utc": iso(max(converted, default=None)),
               "questions_with_10_bettors_in_the_markets_file_but_no_bet_in_the_bets_file": silent}
    return [question_row(q) for q in questions.values()], summary


def extract(data_dir: Path, out_dir: Path) -> dict:
    manifest = read_manifest(data_dir / "MANIFEST.txt")
    paths = {name: data_dir / name for name in (MARKETS_ZIP, BETS_ZIP)}
    fingerprints = {name: check_fingerprint(path, manifest) for name, path in paths.items()}
    rows, summary = build_questions(zip_records(paths[MARKETS_ZIP]), zip_records(paths[BETS_ZIP]))
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "questions.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    summary["inputs_sha256"] = fingerprints
    summary["questions_sha256"] = sha256_file(out)
    write_json(out_dir / "extract.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return summary


# --------------------------------------------------------------------------
# Which questions enter each look
# --------------------------------------------------------------------------

def left_out_at(row: dict, look: str, data_end: int, use_close: bool = True) -> str | None:
    """Why a question is left out at its decision time, or None if it enters.

    Reads only what was known then. The resolution time says only whether the
    question was still unresolved; choice (a) covers the close date.
    """
    state = row["looks"][look]
    t = state["t"]
    if t > data_end:
        return "decision time after the bets file ends"
    if row["converted"] is not None and row["converted"] > t:
        return "still the older market type"
    if row["resolved"] is not None and row["resolved"] <= t:
        return "already resolved"
    if use_close and row["close"] is not None and row["close"] <= t:
        return "closed for betting"
    if state["bettors"] < MIN_BETTORS:
        return "fewer than 10 bettors"
    if state["price"] is None:
        return "no price"
    return None


def side_of_split(row: dict, look: str, split: int) -> str:
    """fitting, held_out, or between: decided before the split, resolved after it."""
    if row["looks"][look]["t"] >= split:
        return "held_out"
    return "fitting" if row["resolved"] is not None and row["resolved"] < split else "between"


OUTCOMES = ("YES", "NO", "other", "unresolved")


def choose(rows: list[dict], look: str, data_end: int, split: int, use_close: bool = True) -> dict:
    """The fitting and held-out questions of one look, and every count on the way."""
    left_out, sides = Counter(), {}
    months: dict[str, dict[str, Counter]] = {}
    sets = {"fitting": [], "held_out": []}
    close_contradicted = 0
    for row in rows:
        why = left_out_at(row, look, data_end, use_close)
        if why is not None:
            left_out[why] += 1
            price_time = row["looks"][look]["price_time"]
            close_contradicted += (why == "closed for betting" and price_time is not None
                                   and price_time > row["close"])
            continue
        side = side_of_split(row, look, split)
        sides.setdefault(side, Counter())[row["outcome"]] += 1
        by_month = months.setdefault(side, {})
        by_month.setdefault(month(row["created"]), Counter())[row["outcome"]] += 1
        if side in sets and row["outcome"] in ("YES", "NO"):
            sets[side].append(row)
    entered = sum(sum(c.values()) for c in sides.values())
    counts = {"questions": len(rows), "left_out_at_the_decision_time": dict(left_out),
              "entered": entered,
              "entered_by_side_and_outcome": {s: {o: c[o] for o in OUTCOMES} for s, c in sides.items()},
              "entered_by_side_creation_month_and_outcome": {
                  s: {m: {o: c[o] for o in OUTCOMES} for m, c in sorted(by_month.items())}
                  for s, by_month in months.items()},
              "closed_ones_with_a_bet_after_their_close_date": close_contradicted}
    return {"counts": counts, **sets}


# --------------------------------------------------------------------------
# The rules (numpy)
# --------------------------------------------------------------------------

def payoff(decision, p, y):
    """decision is +1 (bet yes), -1 (bet no) or 0 (no bet), per question."""
    return decision * (y - p)


def bin_index(p, np):
    return np.minimum((p * N_BINS).astype(int), N_BINS - 1)


def fit_bins(p, y, np):
    """Each bin's YES rate; NaN for an empty bin (which then never bets)."""
    idx = bin_index(p, np)
    n = np.bincount(idx, minlength=N_BINS)
    s = np.bincount(idx, weights=y, minlength=N_BINS)
    return np.where(n > 0, s / np.maximum(n, 1), np.nan)


def decide_from_estimate(q, p, m, np):
    """Bet the side the estimate q favours when it differs from p by more than m."""
    d = np.where(q - p > m, 1, np.where(p - q > m, -1, 0))
    return np.where(np.isnan(q), 0, d)


def decide_calibration(rates, p, m, np):
    return decide_from_estimate(rates[bin_index(p, np)], p, m, np)


def decide_longshot(p, t, np):
    return np.where(p < t, -1, np.where(p > 1 - t, 1, 0))


def logit(p, np):
    q = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(q / (1 - q))


def fit_recalibration(p, y, np, ridge=1e-6, iters=100):
    """Maximum-likelihood a and b of y ~ sigmoid(a * logit(p) + b), by Newton's method.

    A tiny penalty keeps the estimates finite when a fold's data are separable.
    Each step is halved until the penalised loss does not rise, because a full
    step can overshoot. A fit that has not settled after iters steps stops the run.
    """
    X = np.column_stack([logit(p, np), np.ones_like(p)])

    def loss(w):
        z = X @ w
        return float((np.logaddexp(0, z) - y * z).sum() + ridge / 2 * (w @ w))

    w = np.array([1.0, 0.0])
    now = loss(w)
    for _ in range(iters):
        q = 1 / (1 + np.exp(-(X @ w)))
        g = X.T @ (q - y) + ridge * w
        H = (X * (q * (1 - q))[:, None]).T @ X + ridge * np.eye(2)
        step = np.linalg.solve(H, g)
        new = loss(w - step)
        while new > now + 1e-12 * (1 + abs(now)):
            step = step / 2
            new = loss(w - step)
        w, now = w - step, new
        if np.max(np.abs(step)) < 1e-8:
            return float(w[0]), float(w[1])
    raise RuntimeError("the recalibration curve did not settle")


def apply_recalibration(a, b, p, np):
    return 1 / (1 + np.exp(-(a * logit(p, np) + b)))


def time_folds(order_key, np, k=N_FOLDS):
    """Fold number of each question: k consecutive blocks in the order of order_key."""
    order = np.argsort(order_key, kind="stable")
    fold = np.empty(len(order_key), dtype=int)
    for f, block in enumerate(np.array_split(order, k)):
        fold[block] = f
    return fold


def fit_rule(rule, setting, p, y, np):
    """Return a function from p to decisions, fitted on (p, y)."""
    if rule == "calibration":
        rates = fit_bins(p, y, np)
        return lambda q: decide_calibration(rates, q, setting, np)
    if rule == "long_shot":
        return lambda q: decide_longshot(q, setting, np)
    if rule == "recalibration":
        a, b = fit_recalibration(p, y, np)
        return lambda q: decide_from_estimate(apply_recalibration(a, b, q, np), q, setting, np)
    raise ValueError(rule)


def grid(rule):
    return {"calibration": M_GRID, "long_shot": T_GRID, "recalibration": M_GRID}[rule]


def cross_check(rule, p, y, fold, np):
    """Mean payoff of each setting over the fitting questions, each question
    scored by the rule fitted without its fold. Returns (best setting, scores).
    The grid runs from fewest bets to most, and only a strictly higher score
    replaces the current best, so ties go to the setting that bets less."""
    scores = {}
    for s in grid(rule):
        pay = np.zeros(len(p))
        for f in range(fold.max() + 1):
            out = fold == f
            decide = fit_rule(rule, s, p[~out], y[~out], np)
            pay[out] = payoff(decide(p[out]), p[out], y[out])
        scores[s] = float(pay.mean())
    best = None
    for s in grid(rule):
        if best is None or scores[s] > scores[best]:
            best = s
    return best, scores


# --------------------------------------------------------------------------
# Scoring (numpy)
# --------------------------------------------------------------------------

def resampled_totals(columns, clusters, np, n_boot=N_BOOT, seed=SEED):
    """Each column's total in each of n_boot samples that redraw whole clusters
    with replacement. Every column shares the same redraws, so figures made from
    them are paired. Returns an array with one row per sample."""
    _, cid = np.unique(clusters, return_inverse=True)
    c = int(cid.max()) + 1
    sums = np.column_stack([np.bincount(cid, weights=col, minlength=c) for col in columns])
    rng = np.random.default_rng(seed)
    out = np.empty((n_boot, len(columns)))
    for start in range(0, n_boot, BOOT_CHUNK):
        k = min(BOOT_CHUNK, n_boot - start)
        draw = rng.integers(0, c, size=(k, c)) + c * np.arange(k)[:, None]
        times_drawn = np.bincount(draw.ravel(), minlength=k * c).reshape(k, c).astype(float)
        out[start:start + k] = times_drawn @ sums
    return out


def ratio_summary(top, bottom, value, np):
    """A ratio's value with its 95% range and standard error over the samples.
    Samples whose bottom total is zero are left out and counted."""
    ok = bottom > 0
    if not ok.any():
        return {"mean": value, "low": None, "high": None, "se": None, "samples_left_out": int((~ok).sum())}
    r = top[ok] / bottom[ok]
    low, high = np.percentile(r, [2.5, 97.5])
    return {"mean": value, "low": float(low), "high": float(high),
            "se": float(r.std(ddof=1)) if r.size > 1 else None,
            "samples_left_out": int((~ok).sum())}


def arrays(rows, look, np):
    p = np.array([r["looks"][look]["price"] for r in rows], dtype=float)
    y = np.array([1.0 if r["outcome"] == "YES" else 0.0 for r in rows])
    return p, y


def fit(rows, look, np) -> dict:
    """Every rule's setting and fit, from the fitting questions alone."""
    rows = sorted(rows, key=lambda r: (r["resolved"], r["id"]))
    p, y = arrays(rows, look, np)
    fold = time_folds(np.array([r["resolved"] for r in rows]), np)
    a, b = fit_recalibration(p, y, np)
    out = {"questions": len(rows), "creators": len({r["creator"] for r in rows}),
           "yes_share": float(y.mean()), "crowd_brier": float(((p - y) ** 2).mean()),
           "recalibration_a": a, "recalibration_b": b,
           "bin_yes_rates": [None if math.isnan(v) else float(v) for v in fit_bins(p, y, np)],
           "bin_questions": [int(n) for n in np.bincount(bin_index(p, np), minlength=N_BINS)],
           "settings": {}, "cross_check_mean_payoff": {}}
    decide = {}
    for rule in RULES:
        best, scores = cross_check(rule, p, y, fold, np)
        out["settings"][rule] = best
        out["cross_check_mean_payoff"][rule] = {str(k): v for k, v in scores.items()}
        decide[rule] = fit_rule(rule, best, p, y, np)
    return {"record": out, "decide": decide, "a": a, "b": b, "yes_share": float(y.mean())}


def score(rows, look, fitted, np, n_boot=N_BOOT) -> dict:
    """The crowd, the recalibrated forecast and every rule on one held-out set."""
    p, y = arrays(rows, look, np)
    creators = np.array([r["creator"] for r in rows])
    _, per_creator = np.unique(creators, return_counts=True)
    n = len(rows)
    q = apply_recalibration(fitted["a"], fitted["b"], p, np)
    crowd, recal = (p - y) ** 2, (q - y) ** 2
    base = (fitted["yes_share"] - y) ** 2
    columns = {"n": np.ones(n), "crowd": crowd, "recalibrated": recal, "difference": recal - crowd,
               "base": base, "bet_yes_on_all": y - p}
    decisions = {}
    for rule in RULES:
        d = decisions[rule] = fitted["decide"][rule](p)
        columns[f"pay {rule}"] = payoff(d, p, y)
        columns[f"bets {rule}"] = (d != 0).astype(float)
    idx = bin_index(p, np)
    for b in range(N_BINS):
        columns[f"n bin {b}"] = (idx == b).astype(float)
        columns[f"gap bin {b}"] = (idx == b) * (y - p)
    names = list(columns)
    totals = resampled_totals([columns[k] for k in names], creators, np, n_boot)
    drawn = {k: totals[:, i] for i, k in enumerate(names)}

    def per(top, bottom="n"):
        total = float(columns[bottom].sum())
        value = float(columns[top].sum()) / total if total else None
        return ratio_summary(drawn[top], drawn[bottom], value, np)

    everything = per("bet_yes_on_all")
    out = {"questions": n, "creators": int(len(per_creator)),
           "largest_creator_share": float(per_creator.max() / n), "yes_share": float(y.mean()),
           "crowd_brier": per("crowd"), "recalibrated_brier": per("recalibrated"),
           "recalibrated_minus_crowd_brier": per("difference"),
           "brier_of_the_fitting_sets_yes_share": per("base"),
           "mean_gap_between_price_and_outcome": float(np.abs(y - p).mean()),
           "bet_yes_on_every_question": everything,
           "smallest_detectable_mean_payoff_betting_on_every_question": detectable(everything["se"]),
           "calibration_table": [], "rules": {}}
    for b in range(N_BINS):
        sel = idx == b
        out["calibration_table"].append(
            {"bin": f"{b / N_BINS:.1f} to {(b + 1) / N_BINS:.1f}", "questions": int(sel.sum()),
             "mean_price": float(p[sel].mean()) if sel.any() else None,
             "yes_rate": float(y[sel].mean()) if sel.any() else None,
             "yes_rate_minus_price": per(f"gap bin {b}", f"n bin {b}")})
    for rule in RULES:
        d = decisions[rule]
        pay = per(f"pay {rule}")
        out["rules"][rule] = {
            "setting": fitted["record"]["settings"][rule], "bets": int((d != 0).sum()),
            "bets_yes": int((d == 1).sum()), "bets_no": int((d == -1).sum()),
            "payoff_per_question": pay, "smallest_detectable_mean_payoff": detectable(pay["se"]),
            "payoff_per_bet": per(f"pay {rule}", f"bets {rule}")}
    return out


def detectable(se: float | None) -> float | None:
    """None when the payoff never varies: a rule with no bets can detect nothing."""
    return (Z95 + Z80) * se if se else None


def reading(scored: dict) -> dict:
    """The reading fixed in advance, from the 7-day look's held-out set."""
    passed = [rule for rule in RULES if scored["rules"][rule]["payoff_per_question"]["low"] > 0]
    return {"reading": "room found" if passed else "no room found by simple rules",
            "rules_with_a_range_above_zero": passed}


def price_check(rows, look) -> dict:
    """How far each rebuilt price is from the price the next bet record starts from."""
    gaps = [abs(r["looks"][look]["price"] - r["looks"][look]["check_next_price"]) for r in rows
            if r["looks"][look]["check_next_price"] is not None]
    return {"questions": len(rows), "with_a_later_bet": len(gaps),
            "within_0.001": sum(g <= 0.001 for g in gaps), "within_0.01": sum(g <= 0.01 for g in gaps),
            "largest_gap": max(gaps, default=None)}


def analyse_look(rows, look, data_end, np, use_close=True, n_boot=N_BOOT) -> dict:
    split, older = utc_ms(SPLIT), utc_ms(OLDER_BEFORE)
    chosen = choose(rows, look, data_end, split, use_close)
    fitting, held_out = chosen["fitting"], chosen["held_out"]
    out = {"days_after_creation": LOOKS[look], "close_date_used": use_close, "counts": chosen["counts"],
           "price_check": {"fitting": price_check(fitting, look), "held_out": price_check(held_out, look)}}
    if len(fitting) < N_FOLDS or not held_out:
        return {**out, "skipped": "too few questions"}
    fitted = fit(fitting, look, np)
    out["fitting"] = fitted["record"]
    out["held_out"] = score(held_out, look, fitted, np, n_boot)
    old = [r for r in held_out if r["created"] < older]
    if old:
        out["held_out_created_before_2024"] = score(old, look, fitted, np, n_boot)
    return out


# --------------------------------------------------------------------------
# Added after the results were seen: outside the design
# --------------------------------------------------------------------------

def entered_held_out(rows, look, data_end) -> list[dict]:
    """Every question that entered on the held-out side, unresolved ones included."""
    split = utc_ms(SPLIT)
    return [r for r in rows if left_out_at(r, look, data_end) is None
            and side_of_split(r, look, split) == "held_out"]


def against_always_no(rows, look, fitted, np, n_boot=N_BOOT) -> dict:
    """Always betting no, and each rule's payoff minus it on the same questions."""
    p, y = arrays(rows, look, np)
    no = payoff(-1, p, y)
    columns = [np.ones(len(rows)), no]
    columns += [payoff(fitted["decide"][rule](p), p, y) - no for rule in RULES]
    totals = resampled_totals(columns, np.array([r["creator"] for r in rows]), np, n_boot)

    def per(i):
        return ratio_summary(totals[:, i], totals[:, 0], float(columns[i].mean()), np)
    return {"questions": len(rows), "always_bet_no": per(1),
            "rule_minus_always_bet_no": {rule: per(i) for i, rule in enumerate(RULES, 2)}}


def weight_of_unresolved(entered, look, fitted, np) -> dict:
    """How much the bets on unresolved questions must lose, on average, to cancel
    each rule's total payoff on the questions that resolved YES or NO."""
    p, y = arrays(entered, look, np)
    outcome = np.array([r["outcome"] for r in entered])
    done, waiting = np.isin(outcome, ("YES", "NO")), outcome == "unresolved"
    out = {"entered": len(entered), **{o: int((outcome == o).sum()) for o in OUTCOMES}, "rules": {}}
    decisions = {"always_bet_no": -np.ones(len(p), dtype=int)}
    decisions.update({rule: fitted["decide"][rule](p) for rule in RULES})
    for name, d in decisions.items():
        total, bets = float(payoff(d, p, y)[done].sum()), int((d[waiting] != 0).sum())
        out["rules"][name] = {"total_payoff_on_resolved": total, "bets_on_unresolved": bets,
                              "mean_loss_per_unresolved_bet_that_cancels_it": total / bets if bets else None}
    return out


def price_moves(entered, data_end, np, n_boot=N_BOOT) -> dict:
    """The mean price move from day 7 to day 30, on questions unresolved at day 30."""
    out = {}
    for name, outcomes in (("later_resolved_yes_or_no", ("YES", "NO")), ("unresolved", ("unresolved",))):
        part = [r for r in entered if r["outcome"] in outcomes and r["looks"]["day30"]["t"] <= data_end
                and (r["resolved"] is None or r["resolved"] > r["looks"]["day30"]["t"])]
        if not part:
            continue
        move = np.array([r["looks"]["day30"]["price"] - r["looks"]["day7"]["price"] for r in part])
        totals = resampled_totals([move, np.ones(len(part))], np.array([r["creator"] for r in part]), np, n_boot)
        out[name] = {"questions": len(part),
                     "mean_move": ratio_summary(totals[:, 0], totals[:, 1], float(move.mean()), np)}
    return out


def after_the_results(rows, data_end, np, n_boot=N_BOOT) -> dict:
    split, older, out = utc_ms(SPLIT), utc_ms(OLDER_BEFORE), {"looks": {}}
    for look in LOOKS:
        chosen = choose(rows, look, data_end, split)
        if len(chosen["fitting"]) < N_FOLDS or not chosen["held_out"]:
            continue
        fitted = fit(chosen["fitting"], look, np)
        p, y = arrays(chosen["fitting"], look, np)
        entered = entered_held_out(rows, look, data_end)
        r = out["looks"][look] = {"always_bet_no_on_the_fitting_set": float(payoff(-1, p, y).mean())}
        for name, before in (("held_out", math.inf), ("held_out_created_before_2024", older)):
            scored = [q for q in chosen["held_out"] if q["created"] < before]
            if scored:
                r[name] = {**against_always_no(scored, look, fitted, np, n_boot),
                           "unresolved": weight_of_unresolved([q for q in entered if q["created"] < before],
                                                              look, fitted, np)}
    out["price_moves_from_day_7_to_day_30"] = price_moves(
        entered_held_out(rows, MAIN_LOOK, data_end), data_end, np, n_boot)
    out["converted_markets_kept"] = analyse_look([{**r, "converted": None} for r in rows], MAIN_LOOK,
                                                 data_end, np, n_boot=n_boot)
    return out


def plot_calibration(results: dict, path: Path) -> bool:
    try:
        import matplotlib
    except ImportError:
        return False
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    looks = [k for k in LOOKS if "held_out" in results["looks"][k]]
    if not looks:
        return False
    fig, axes = plt.subplots(1, len(looks), figsize=(5 * len(looks), 5.3), squeeze=False)
    for ax, look in zip(axes[0], looks):
        r = results["looks"][look]["held_out"]
        bins = [b for b in r["calibration_table"] if b["questions"]]
        ax.plot([0, 1], [0, 1], color="0.6", lw=1, label="perfect calibration")
        ax.scatter([b["mean_price"] for b in bins], [b["yes_rate"] for b in bins], color="C0", zorder=3)
        for b in bins:
            ax.annotate(str(b["questions"]), (b["mean_price"], b["yes_rate"]),
                        textcoords="offset points", xytext=(6, -11), fontsize=8)
        days = "1 day" if LOOKS[look] == 1 else f"{LOOKS[look]} days"
        ax.set_title(f"{days} after creation: {r['questions']} held-out questions,\n"
                     f"Brier score {r['crowd_brier']['mean']:.3f}", fontsize=10)
        ax.set_xlabel("crowd's price (mean of each tenth)")
        ax.set_ylabel("share that resolved YES")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.legend(loc="upper left", fontsize=8)
    fig.text(0.01, 0.01, "The number beside each dot counts the held-out questions in that tenth.", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def print_scores(title: str, r: dict) -> None:
    def rng(x, digits=4):
        if x["low"] is None:
            return "none"
        return f"{x['mean']:+.{digits}f} ({x['low']:+.{digits}f} to {x['high']:+.{digits}f})"
    print(f"\n{title}: {r['questions']} held-out questions, {r['creators']} creators, "
          f"{r['yes_share']:.3f} resolved YES")
    print(f"  crowd's Brier score {rng(r['crowd_brier'])}; recalibrated {rng(r['recalibrated_brier'])};"
          f" difference {rng(r['recalibrated_minus_crowd_brier'], 5)}")
    for rule, x in r["rules"].items():
        smallest = x["smallest_detectable_mean_payoff"]
        print(f"  {rule:14s} setting {x['setting']:<5} bets {x['bets']:6d} (yes {x['bets_yes']}, no {x['bets_no']})"
              f"  per question {rng(x['payoff_per_question'], 5)}  per bet {rng(x['payoff_per_bet'])}"
              f"  detectable {'none' if smallest is None else format(smallest, '.5f')}")


def analyse(out_dir: Path, n_boot: int = N_BOOT) -> dict:
    import numpy as np
    summary = json.loads((out_dir / "extract.json").read_text(encoding="utf-8"))
    questions = out_dir / "questions.jsonl"
    if sha256_file(questions) != summary["questions_sha256"]:
        sys.exit("questions.jsonl does not match the SHA-256 in extract.json; run extract again")
    with questions.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    data_end = summary["last_bet_ms"]
    results = {"extract": summary, "seed": SEED, "bootstrap_samples": n_boot, "split_utc": SPLIT,
               "looks": {look: analyse_look(rows, look, data_end, np, n_boot=n_boot) for look in LOOKS}}
    results["close_date_ignored"] = analyse_look(rows, MAIN_LOOK, data_end, np, use_close=False, n_boot=n_boot)
    main = results["looks"][MAIN_LOOK]
    results["reading"] = reading(main["held_out"]) if "held_out" in main else {"reading": "too few questions"}
    results["after_the_results"] = after_the_results(rows, data_end, np, n_boot)
    results["plot_written"] = plot_calibration(results, out_dir / "calibration.png")
    write_json(out_dir / "results.json", results)
    for name, r in [*results["looks"].items(), ("day7, close date ignored", results["close_date_ignored"])]:
        for part in ("held_out", "held_out_created_before_2024"):
            if part in r:
                print_scores(f"{name}, {part}", r[part])
    print(f"\nReading: {results['reading']}")
    return results


def list_zips(data_dir: Path) -> None:
    for name in (MARKETS_ZIP, BETS_ZIP):
        with zipfile.ZipFile(data_dir / name) as z:
            print(f"{name}: {len(z.infolist())} entries")
            for info in z.infolist()[:50]:
                print(f"  {info.filename!r}  {info.file_size} bytes unpacked, {info.compress_size} packed")
            print(f"  passes the checks; data files: {len(data_members(z))}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="step", required=True)
    a = sub.add_parser("list", help="list what each zip holds and check it, reading no record")
    a.add_argument("data_dir", type=Path)
    a = sub.add_parser("extract", help="read both files and write each question's state")
    a.add_argument("data_dir", type=Path)
    a.add_argument("--out", type=Path, required=True)
    a = sub.add_parser("analyse", help="fit the rules and score them on the held-out questions")
    a.add_argument("out_dir", type=Path)
    args = ap.parse_args(argv)
    if args.step == "list":
        list_zips(args.data_dir)
    elif args.step == "extract":
        extract(args.data_dir, args.out)
    else:
        analyse(args.out_dir)


if __name__ == "__main__":
    main()
