#!/usr/bin/env python3
"""Fail when a data step added, dropped or changed a row that nobody declared. No model runs.

A data step reads one set of rows and writes another. This script compares the two by row ID and
by content hash. Any difference must be declared, with its count and a reason, or the check fails.
A declared change that did not happen fails too. It uses only the standard library.

Three commands:

1. Before a step that edits a file, save what the file holds:
       python3 -I tools/data_step_check.py snapshot <file> --key play_key --out <before.json>
2. After the step, compare. BEFORE is a snapshot or a data file (.jsonl, .json list or .csv):
       python3 -I tools/data_step_check.py compare <before> <after file> --key play_key \\
           [--declare <declaration.json>]
   A declaration names every difference the step was meant to make, and why:
       {"reason": "why, and the request that approved it",
        "removed": 202, "added": 0, "changed": {"state": 3355}, "reordered": false,
        "removed_ids_sha256": "<hex>", "added_ids_sha256": "<hex>",
        "changed_ids_sha256": {"state": "<hex>"}}
   Any key but "reason" may be left out, which declares no such difference. The hashes are needed
   whenever rows are removed, added or changed: a count alone would pass if the wrong rows were
   touched. The failed check prints them.
3. Check this project's own files, each against the one it was made from:
       python3 -I tools/data_step_check.py audit [--rows-b <file>] [--rows-a <file>] \\
           [--poker-rows <file>] [--poker-data <folder of PokerBench's training files>] \\
           [--predictions <predictions.jsonl> ...]
   Every step prints PASS, FAIL or NOT CHECKED.

The exit status is 0 when everything passes, 1 when a check fails, and 2 when nothing failed but
a file was not given, so a partial audit never looks like a clean one.

What it cannot see: a change made before the snapshot, or one written into the declaration. Read
the declaration's diff; that is the point of it.
"""

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from decision_model import poker_build as pb  # noqa: E402

SNAPSHOT = "data step snapshot, version 1"
DECLARATION_KEYS = {"reason", "removed", "added", "changed", "reordered", "removed_ids_sha256", "added_ids_sha256",
                    "changed_ids_sha256"}
SHOWN = 5  # how many IDs a failure names

# The fingerprints and counts the project's records and notebooks already state.
ROWS_B_SHA256 = "f1d0af31cc5df86cbd3214f43de508f5d41940718c8bb4b9690a88323509c95b"
ROWS_A_SHA256 = "c87e62a0d8964c0a8d9745ea3a30fb9815c420d2feaab50f30b08e9d9acf186b"
POKER_ROWS_SHA256 = "30e07b483c7b67bbb50084746f802306e92a631f1ed92fee848812c4626f979f"
FOOTBALL_COUNTS = {"plays": 3355, "games": 285, "train": 2704, "heldout": 651, "trial": 50,
                   "gold try_for_first_down": 1351, "gold field_goal": 787, "gold punt": 1217}
POKER_FILES = {"preflop": ("preflop_60k_train_set_prompt_and_label.json", 63200),
               "postflop": ("postflop_500k_train_set_prompt_and_label.json", 500000)}
POKER_CONFLICTS = {"rows": 202, "prompts": 101}  # request 223


# ---------------------------------------------------------------- reading and hashing


def digest(value):
    """The SHA-256 of a value's JSON text, with sorted keys, so equal values hash alike."""
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def no_repeats(pairs):
    """A JSON object as a dict. Stops on a repeated field: Python would keep only the last one."""
    out = dict(pairs)
    if len(out) != len(pairs):
        counts = Counter(name for name, _ in pairs)
        raise ValueError(f"a record repeats a field: {[name for name, n in counts.items() if n > 1]}")
    return out


def read_rows(path):
    """The rows of a .jsonl, .json (a list) or .csv file, as dicts. Stops on a repeated field name."""
    path = Path(path)
    kind = path.suffix.lower()
    if kind == ".csv":
        with path.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f, restkey="(extra cells)")
            no_repeats([(name, None) for name in reader.fieldnames or []])
            rows = list(reader)
    elif kind == ".jsonl":
        with path.open(encoding="utf-8") as f:
            rows = [json.loads(line, object_pairs_hook=no_repeats) for line in f if line.strip()]
    elif kind == ".json":
        rows = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=no_repeats)
    else:
        raise ValueError(f"{path.name}: only .jsonl, .json and .csv files can be read")
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise ValueError(f"{path.name}: not a list of records")
    return rows


def row_id(row, keys):
    """The row's ID: the key field's value, or the values of several key fields joined with '|'."""
    missing = [k for k in keys if row.get(k) in (None, "")]
    if missing:
        raise ValueError(f"a row has no {', '.join(missing)}: {str(row)[:120]}")
    return "|".join(str(row[k]) for k in keys)


def snapshot(rows, keys):
    """What the rows hold: their IDs in order, and each field's hash. Stops on a repeated ID, since
    a repeat would hide one row behind another."""
    ids = [row_id(r, keys) for r in rows]
    repeated = [i for i, n in Counter(ids).items() if n > 1]
    if repeated:
        raise ValueError(f"{len(repeated)} IDs appear more than once: {_some(repeated)}")
    fields = {i: {name: digest(value) for name, value in r.items()} for i, r in zip(ids, rows)}
    return {"kind": SNAPSHOT, "key": list(keys), "rows": len(ids), "ids_sha256": digest(sorted(ids)),
            "content_sha256": digest(fields), "ids": ids, "fields": fields}


def load(path, keys):
    """A saved snapshot, checked against its own hashes, or a new one of a data file."""
    if Path(path).suffix.lower() == ".json":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if isinstance(data, dict) and data.get("kind") == SNAPSHOT:
            if data["key"] != list(keys):
                raise ValueError(f"{Path(path).name}: its key is {data['key']}, not {list(keys)}")
            if (data["rows"], data["ids_sha256"], data["content_sha256"]) != (
                    len(data["ids"]), digest(sorted(data["ids"])), digest(data["fields"])):
                raise ValueError(f"{Path(path).name}: the snapshot does not match its own hashes")
            return data
    return snapshot(read_rows(path), keys)


def _some(ids):
    ids = sorted(ids)
    return ", ".join(ids[:SHOWN]) + (f" and {len(ids) - SHOWN} more" if len(ids) > SHOWN else "")


# ---------------------------------------------------------------- comparing


def differences(before, after):
    """What the step did: rows removed, added and changed (by field), and whether the rows both
    hold kept their order."""
    old, new = before["fields"], after["fields"]
    changed = defaultdict(list)
    for i in old.keys() & new.keys():
        for name in old[i].keys() | new[i].keys():
            if old[i].get(name) != new[i].get(name):
                changed[name].append(i)
    return {
        "removed": sorted(old.keys() - new.keys()),
        "added": sorted(new.keys() - old.keys()),
        "changed": {name: sorted(ids) for name, ids in sorted(changed.items())},
        "reordered": [i for i in before["ids"] if i in new] != [i for i in after["ids"] if i in old],
    }


def check_declaration(declared):
    """Stop on a declaration that is misspelt, or that declares a change without a reason."""
    if not isinstance(declared, dict):
        raise ValueError("the declaration is not a JSON object")
    unknown = set(declared) - DECLARATION_KEYS
    if unknown:
        raise ValueError(f"the declaration holds unknown keys: {sorted(unknown)}")
    if any(v for k, v in declared.items() if k != "reason") and not str(declared.get("reason") or "").strip():
        raise ValueError("the declaration gives no reason")


def unexplained(found, declared=None):
    """Every way in which what the step did differs from what was declared. Empty means it passes."""
    declared = declared or {}
    check_declaration(declared)
    problems = []
    for what in ("removed", "added"):
        ids, want = found[what], declared.get(what, 0)
        if len(ids) != want:
            problems.append(f"{len(ids)} rows {what}, {want} declared" + (f": {_some(ids)}" if ids else ""))
        if ids and declared.get(f"{what}_ids_sha256") != digest(ids):
            problems.append(f"the {what} rows' IDs hash to {digest(ids)}, "
                            f"declared {declared.get(f'{what}_ids_sha256')}")
    want = declared.get("changed", {})
    for name in sorted(found["changed"].keys() | want.keys()):
        ids = found["changed"].get(name, [])
        if len(ids) != want.get(name, 0):
            problems.append(f"field {name!r} changed on {len(ids)} rows, {want.get(name, 0)} declared"
                            + (f": {_some(ids)}" if ids else ""))
        hashes = declared.get("changed_ids_sha256", {})
        if ids and hashes.get(name) != digest(ids):
            problems.append(f"the rows where {name!r} changed hash to {digest(ids)}, declared {hashes.get(name)}")
    if found["reordered"] != bool(declared.get("reordered", False)):
        problems.append("the rows' order changed, undeclared" if found["reordered"]
                        else "a new order was declared, but the order is the same")
    return problems


# ---------------------------------------------------------------- this project's steps


def _differs(what, found, expected):
    return [] if found == expected else [f"{what}: {found}, expected {expected}"]


def check_football_rows(rows, sha256):
    """Condition B's rows file against its recorded fingerprint and the earlier study's counts."""
    gold = Counter(r["gold"] for r in rows)
    split = Counter(r["split"] for r in rows)
    found = {"plays": len({r["play_key"] for r in rows}), "games": len({r["game_id"] for r in rows}),
             "train": split["train"], "heldout": split["heldout"], "trial": sum(r["trial"] for r in rows),
             **{f"gold {a}": gold[a] for a in ("try_for_first_down", "field_goal", "punt")}}
    return _differs("SHA-256", sha256, ROWS_B_SHA256) + _differs("counts", found, FOOTBALL_COUNTS)


def check_condition_a(rows_b, rows_a, sha256, expected_sha256=ROWS_A_SHA256):
    """Condition A's rows against Condition B's: the same plays, splits and answers in the same
    order. Only the state may differ, and only by losing its last block, the two chances."""
    found = differences(snapshot(rows_b, ["play_key"]), snapshot(rows_a, ["play_key"]))
    problems = _differs("SHA-256", sha256, expected_sha256)
    problems += unexplained(found, {"reason": "Condition A shows the game situation alone",
                                    "changed": {"state": len(rows_b)},
                                    "changed_ids_sha256": {"state": digest(sorted(r["play_key"] for r in rows_b))}})
    state_a = {r["play_key"]: r["state"] for r in rows_a}
    wrong = [r["play_key"] for r in rows_b
             if r["play_key"] in state_a and r["state"].split("\n\n")[0] != state_a[r["play_key"]]]
    if wrong:
        problems.append(f"{len(wrong)} states are not Condition B's game situation: {_some(wrong)}")
    return problems


def check_poker_rows(rows, prompts_by_kind, sha256, *, expected_sha256=POKER_ROWS_SHA256,
                     sizes=pb.PART_SIZES, conflicts=POKER_CONFLICTS, totals=None):
    """The poker rows file against PokerBench's prompt files, read again here without the code that
    built the rows. Every row must carry its source record's prompt and gold answer unchanged. The
    prompts with two different answers are found again: exactly those may be missing on purpose."""
    totals = totals or {kind: n for kind, (_, n) in POKER_FILES.items()}
    problems = _differs("SHA-256", sha256, expected_sha256)
    problems += _differs("prompt records", {k: len(v) for k, v in prompts_by_kind.items()}, totals)
    snapshot(rows, ["key"])  # stops on a repeated key
    found = {part: dict.fromkeys(sizes[part], 0) for part in sizes}
    for r in rows:
        found.setdefault(r["part"], {}).setdefault(r["phase"], 0)
        found[r["part"]][r["phase"]] += 1
    problems += _differs("rows by part and phase", found, sizes)

    answers = defaultdict(set)
    for records in prompts_by_kind.values():
        for p in records:
            answers[p["instruction"]].add(pb.parse_move(p["output"])[:2])
    bad = {prompt for prompt, found_answers in answers.items() if len(found_answers) > 1}
    dropped = sum(p["instruction"] in bad for records in prompts_by_kind.values() for p in records)
    problems += _differs("prompts with two answers", {"rows": dropped, "prompts": len(bad)}, conflicts)

    wrong = defaultdict(list)
    for r in rows:
        records, at = prompts_by_kind[r["phase"]], r["source"]["prompt_file_row"]
        if r["key"] != f"{r['phase']}-{at:06d}" or not 0 <= at < len(records):
            wrong["name a source record that does not fit their key"].append(r["key"])
            continue
        if r["prompt"] != records[at]["instruction"]:
            wrong["have another prompt than their source record"].append(r["key"])
        if not pb.same_move(r["moves"][r["gold_index"]], records[at]["output"]):
            wrong["have another gold answer than their source record"].append(r["key"])
        if r["prompt"] in bad:
            wrong["carry a prompt with two answers"].append(r["key"])
    return problems + [f"{len(keys)} rows {what}: {_some(keys)}" for what, keys in wrong.items()]


def check_predictions(predictions, football=None, poker=None):
    """A run's predictions against the rows it scored: every held-out row, or every trial row,
    with its choices and gold answer unchanged. Returns (problems, which rows it covers), or None
    when the rows file it needs was not given."""
    if not predictions:
        return ["the file holds no prediction"], "no rows"
    if "play_key" in predictions[0]:
        if football is None:
            return None
        sets = {"every held-out play": [r for r in football if r["split"] == "heldout"],
                "every trial play": [r for r in football if r["trial"]]}
        by_key = {r["play_key"]: r for r in football}
        keys = [p["play_key"] for p in predictions]
        repeats = Counter((p["play_key"], tuple(p["order"])) for p in predictions)  # one per order

        def fits(p, r):
            names = sorted(o["name"] for o in r["options"])
            return sorted(p["order"]) == names and sorted(p["probs"]) == names
        name = "play_key"
    else:
        if poker is None:
            return None
        validation = [r for r in poker if r["part"] == "validation"]
        sets = {"every validation decision": validation,
                "the trial's validation decisions": validation[:pb.TRIAL_VALIDATION_ROWS]}
        by_key = {r["key"]: r for r in poker}
        keys = [p["key"] for p in predictions]
        repeats = Counter(keys)

        def fits(p, r):
            return p["moves"] == [pb.move_text(m) for m in r["moves"]] and p["gold_index"] == r["gold_index"]
        name = "key"
    problems = []
    if name == "play_key":  # a play scored in some of its orders only has lost a prediction
        orders = Counter(keys)
        full = {k: math.factorial(len(by_key[k]["options"])) for k in orders if k in by_key}
        if set(orders.values()) != {1} and any(orders[k] != full[k] for k in full):
            short = [k for k in full if orders[k] != full[k]]
            problems.append(f"{len(short)} plays lack some of their orders: {_some(short)}")
    twice = [str(k) for k, n in repeats.items() if n > 1]
    if twice:
        problems.append(f"{len(twice)} predictions appear more than once: {_some(twice)}")
    # Training plays beside a full set of held-out plays are fine: the scorer leaves them out.
    held = set(keys) - ({r["play_key"] for r in football if r["split"] == "train"} if name == "play_key" else set())
    covers = next((what for what, rs in sets.items() if {r[name] for r in rs} == held), None)
    if covers is None:
        what, rs = next(iter(sets.items()))
        wanted = {r[name] for r in rs}
        missing, extra = wanted - held, held - wanted
        problems.append(f"not {what}: {len(missing)} missing" + (f" ({_some(missing)})" if missing else "")
                        + f", {len(extra)} extra" + (f" ({_some(extra)})" if extra else ""))
    altered = {k for k, p in zip(keys, predictions) if k in by_key and not fits(p, by_key[k])}
    if altered:
        problems.append(f"{len(altered)} predictions hold other choices or answers than their rows: {_some(altered)}")
    return problems, covers or "an incomplete set"


def recorded_in(sha256, folder=ROOT / "records"):
    """The committed records that state this fingerprint."""
    return [p.name for p in sorted(Path(folder).glob("*"))
            if p.suffix in (".json", ".md") and sha256 in p.read_text(encoding="utf-8")]


def audit(args):
    """[(step, problems or None when not checked, note)] for the files given."""
    out = []
    football = read_rows(args.rows_b) if args.rows_b else None
    poker = read_rows(args.poker_rows) if args.poker_rows else None
    out.append(("Condition B's rows file", check_football_rows(football, file_sha256(args.rows_b))
                if football is not None else None, "needs --rows-b"))
    ready = football is not None and args.rows_a
    out.append(("Condition B's rows to Condition A's",
                check_condition_a(football, read_rows(args.rows_a), file_sha256(args.rows_a)) if ready else None,
                "needs --rows-a and --rows-b"))
    problems = None
    if poker is not None and args.poker_data:
        prompts = {kind: read_rows(Path(args.poker_data) / name) for kind, (name, _) in POKER_FILES.items()}
        problems = check_poker_rows(poker, prompts, file_sha256(args.poker_rows))
    out.append(("PokerBench's prompt files to the poker rows", problems, "needs --poker-rows and --poker-data"))
    if not args.predictions:
        out.append(("Rows to predictions", None, "needs --predictions"))
    for path in args.predictions:
        result = check_predictions(read_rows(path), football, poker)
        step = f"Rows to predictions, {'/'.join(Path(path).parts[-3:])}"
        if result is None:
            out.append((step, None, "needs its rows file: --rows-b or --poker-rows"))
            continue
        problems, covers = result
        places = recorded_in(file_sha256(path))
        out.append((step, problems, f"{covers}; fingerprint " + (
            f"stated in {places[0]}" if places else "stated in no committed record")))
    return out


# ---------------------------------------------------------------- the commands


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    snap = sub.add_parser("snapshot", help="save what a file holds before a step")
    snap.add_argument("file")
    snap.add_argument("--out", required=True, help="the new snapshot file; it never replaces one")
    comp = sub.add_parser("compare", help="compare a file with what it was before")
    comp.add_argument("before", help="a snapshot or a data file")
    comp.add_argument("after", help="the data file the step wrote")
    comp.add_argument("--declare", help="JSON file naming the changes the step was meant to make")
    for p in (snap, comp):
        p.add_argument("--key", action="append", required=True, help="the ID field; repeat it for several")
    aud = sub.add_parser("audit", help="check this project's own files")
    for name in ("rows-a", "rows-b", "poker-rows", "poker-data"):
        aud.add_argument(f"--{name}")
    aud.add_argument("--predictions", nargs="+", action="extend", default=[])
    args = parser.parse_args(argv)
    try:
        if args.command == "snapshot":
            data = snapshot(read_rows(args.file), args.key)
            with open(args.out, "x", encoding="utf-8") as f:
                json.dump(data, f)
            print(f"{data['rows']} rows, IDs {data['ids_sha256']}, content {data['content_sha256']}")
            return 0
        if args.command == "compare":
            before, after = load(args.before, args.key), load(args.after, args.key)
            declared = None
            if args.declare:
                text = Path(args.declare).read_text(encoding="utf-8")
                declared = json.loads(text, object_pairs_hook=no_repeats)
            print(f"rows: {before['rows']} before, {after['rows']} after")
            steps = [("the step", unexplained(differences(before, after), declared), "")]
        else:
            steps = audit(args)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"FAIL: {type(error).__name__}: {error}")
        return 1
    for step, problems, note in steps:
        state = "NOT CHECKED" if problems is None else "FAIL" if problems else "PASS"
        print(f"{state}: {step}" + (f" ({note})" if note and (problems is None or args.command == "audit"
                                                              and "predictions" in step) else ""))
        for problem in problems or []:
            print(f"  - {problem}")
    if any(problems for _, problems, _ in steps):
        return 1
    return 2 if any(problems is None for _, problems, _ in steps) else 0


if __name__ == "__main__":
    sys.exit(main())
