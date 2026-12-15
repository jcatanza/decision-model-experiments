"""Data checks on PokerBench's four training files, for batch 5 (request 219).

Run with the interpreter's isolated mode, from outside the data folder:

    python3 -I tools/pokerbench_data_check.py ~/data/pokerbench records/OUT.json

The script reads only the downloaded files and calls no model. It answers
the checks that batch 5's plan leaves for after the download:

a. rows per file, and which files hold the rows beyond 560,000;
b. whether each prompt file lines up with its file of legal moves;
c. whether one decision can list two or more amounts, and how often;
d. prompt length in characters (the tokenizer is not on the laptop);
e. repeated prompts, empty answers, and gold answers missing from the list.

Each prompt file is a JSON list of {"instruction", "output"} records. Each
moves file is a CSV with one row per decision. The two share no key column,
so the script builds a key from the facts both carry: the cards, the seat,
the earlier actions, the pot and the gold answer. Section b compares the
keys row by row (same order) and as two collections (same rows, any order).
"""

from __future__ import annotations

import ast
import collections
import csv
import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

RANKS = {
    "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
    "seven": "7", "eight": "8", "nine": "9", "ten": "T", "jack": "J",
    "queen": "Q", "king": "K", "ace": "A",
}
SUITS = {"spade": "s", "heart": "h", "diamond": "d", "club": "c"}

CARD = r"(\w+) [oO]f (\w+)"
HOLDING_RE = re.compile(
    r"your position is (\w+), and your holding is \[" + CARD + " and " + CARD + r"\]"
)
POT_RE = re.compile(r"current pot size is ([0-9.]+) chips")
PREFLOP_ACTIONS_RE = re.compile(r"Before the flop, (.*?)\. Assume that all other players")
FLOP_RE = re.compile(r"The flop comes " + CARD + ", " + CARD + ", and " + CARD)
TURN_RE = re.compile(r"The turn comes " + CARD)
RIVER_RE = re.compile(r"The river comes " + CARD)
SPLIT_RE = re.compile(r", and |, | and ")
NUMBER_RE = re.compile(r"[0-9]+(?:\.[0-9]+)?")

# The plan's assumption for converting characters to word pieces, and its
# allowance for the listed moves and the letter template (section 7, item 4).
CHARS_PER_PIECE = (3.5, 4.0)
TEMPLATE_PIECES = 25
MEMORY_LIMIT_PIECES = 426


def card(rank: str, suit: str) -> str:
    return RANKS[rank.lower()] + SUITS[suit.lower().rstrip("s")]


def split_cards(text: str) -> list[str]:
    return [text[i : i + 2] for i in range(0, len(text), 2)]


def number(text: str) -> float:
    return round(float(text), 2)


def move(text: str) -> tuple:
    """Normalise one move: ('raise', 2.5), ('bet', 18.0), ('fold',), ('allin',)."""
    t = text.strip().lower()
    if t.endswith("bb"):  # pre-flop moves file writes a raise as '2.5bb'
        return ("raise", number(t[:-2]))
    if t in ("allin", "all in"):
        return ("allin",)
    parts = t.split()
    if len(parts) == 2 and parts[0] in ("bet", "raise"):
        return (parts[0], number(parts[1]))
    if len(parts) == 1:
        return (parts[0],)
    return ("UNPARSED", t)


def preflop_json_actions(text: str) -> tuple:
    """'UTG raise 2.0, CO call, and BTN call' -> (('UTG','raise',2.0), ...)."""
    if text.strip().lower() == "there has been no action yet":
        return ()  # the moves file writes an empty prev_line here
    out = []
    for item in SPLIT_RE.split(text):
        item = item.replace(" chips", "").strip()
        seat, _, rest = item.partition(" ")
        out.append((seat,) + move(rest))
    return tuple(out)


def preflop_csv_actions(prev_line: str) -> tuple:
    """'UTG/2.0bb/CO/call' -> (('UTG','raise',2.0), ('CO','call'))."""
    tokens = prev_line.split("/")
    return tuple((tokens[i],) + move(tokens[i + 1]) for i in range(0, len(tokens) - 1, 2))


POSTFLOP_ORDER = ["SB", "BB", "UTG", "HJ", "CO", "BTN"]  # first to act after the flop


def postflop_json_streets(prompt: str) -> tuple:
    """Each street's actions after its cards, as (action, amount) without seats."""
    streets = []
    for line in prompt.split("\n"):
        if line.startswith(("The flop comes", "The turn comes", "The river comes")):
            _, _, acts = line.partition(", then ")
            acts = acts.rstrip(".").strip()
            items = [a for a in SPLIT_RE.split(acts) if a] if acts else []
            streets.append(
                tuple(move(a.replace(" chips", "").partition(" ")[2]) for a in items)
            )
    return tuple(streets)


def postflop_csv_streets(text: str) -> tuple:
    """'OOP_CHECK/IP_BET_1/OOP_CALL/dealcards/4d/OOP_CHECK' -> per-street moves."""
    streets: list[list] = [[]]
    tokens = text.split("/") if text else []
    i = 0
    while i < len(tokens):
        if tokens[i] == "dealcards":
            streets.append([])
            i += 2
            continue
        parts = tokens[i].split("_")
        act = parts[1].lower()
        streets[-1].append((act, number(parts[2])) if len(parts) == 3 else (act,))
        i += 1
    return tuple(tuple(s) for s in streets)


def json_key(kind: str, prompt: str, output: str) -> tuple | None:
    m = HOLDING_RE.search(prompt)
    pot = POT_RE.search(prompt)
    if not m or not pot:
        return None
    seat = m.group(1)
    hole = tuple(sorted((card(m.group(2), m.group(3)), card(m.group(4), m.group(5)))))
    gold = move(output)
    if kind == "preflop":
        acts = PREFLOP_ACTIONS_RE.search(prompt)
        if not acts:
            return None
        return (seat, hole, preflop_json_actions(acts.group(1)), number(pot.group(1)), gold)
    flop = FLOP_RE.search(prompt)
    if not flop:
        return None
    board = tuple(sorted(card(flop.group(i), flop.group(i + 1)) for i in (1, 3, 5)))
    turn = TURN_RE.search(prompt)
    river = RIVER_RE.search(prompt)
    turn_c = card(*turn.groups()) if turn else ""
    river_c = card(*river.groups()) if river else ""
    acts = PREFLOP_ACTIONS_RE.search(prompt)
    pre = preflop_json_actions(acts.group(1)) if acts else None
    return (
        seat, hole, board, turn_c, river_c, pre,
        postflop_json_streets(prompt), number(pot.group(1)), gold,
    )


def csv_key(kind: str, row: dict) -> tuple:
    gold = move(row["correct_decision"])
    if kind == "preflop":
        hole = tuple(sorted(split_cards(row["hero_holding"])))
        acts = preflop_csv_actions(row["prev_line"])
        return (row["hero_pos"], hole, acts, number(row["pot_size"]), gold)
    hole = tuple(sorted(split_cards(row["holding"])))
    board = tuple(sorted(split_cards(row["board_flop"])))
    # The moves file stores the turn and river cards even for a decision
    # made before they are dealt; the prompt shows only the cards dealt so far.
    street = row["evaluation_at"]
    turn = row["board_turn"] if street in ("Turn", "River") else ""
    river = row["board_river"] if street == "River" else ""
    pre = preflop_csv_actions(row["preflop_action"])
    # The moves file names the hero IP (acts last) or OOP (acts first);
    # the prompt names the seat. Of the two seats left, the later one in
    # the post-flop order is IP.
    folded = {a[0] for a in pre if a[1] == "fold"}
    seats = sorted({a[0] for a in pre} - folded, key=POSTFLOP_ORDER.index)
    seat = seats[-1] if row["hero_position"] == "IP" else seats[0]
    return (
        seat, hole, board, turn, river, pre,
        postflop_csv_streets(row["postflop_action"]), number(row["pot_size"]), gold,
    )


def quantiles(values: list[float]) -> dict:
    ordered = sorted(values)
    n = len(ordered)

    def q(p: float) -> float:
        return ordered[min(n - 1, int(round(p * (n - 1))))]

    return {
        "n": n,
        "median": statistics.median(ordered),
        "p95": q(0.95),
        "p99": q(0.99),
        "max": ordered[-1],
        "min": ordered[0],
        "mean": round(statistics.fmean(ordered), 1),
    }


def check_kind(folder: Path, kind: str, stem: str) -> dict:
    prompts = json.loads((folder / f"{stem}_prompt_and_label.json").read_text(encoding="utf-8"))
    with (folder / f"{stem}_game_scenario_information.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    res: dict = {"json_rows": len(prompts), "csv_rows": len(rows)}

    # a. answer mix in each file
    res["json_answer_kinds"] = dict(collections.Counter(move(p["output"])[0] for p in prompts))
    res["csv_answer_kinds"] = dict(collections.Counter(move(r["correct_decision"])[0] for r in rows))
    res["csv_index_is_0_to_n"] = [r[""] for r in rows] == [str(i) for i in range(len(rows))]

    # e. empty answers and empty fields
    res["json_empty_outputs"] = sum(not p["output"].strip() for p in prompts)
    res["json_empty_prompts"] = sum(not p["instruction"].strip() for p in prompts)
    res["csv_empty_answers"] = sum(not r["correct_decision"].strip() for r in rows)
    res["csv_empty_move_lists"] = 0

    # c. legal-move lists: length, kinds, two or more amounts
    lists = []
    for r in rows:
        moves = [move(x) for x in ast.literal_eval(r["available_moves"])]
        lists.append(moves)
        res["csv_empty_move_lists"] += not moves
    res["list_length"] = dict(sorted(collections.Counter(len(m) for m in lists).items()))
    res["move_kinds_in_lists"] = dict(
        collections.Counter(k for m in lists for k in {x[0] for x in m})
    )
    sized = [sum(len(x) == 2 for x in m) for m in lists]
    same_kind_two = [
        any(c >= 2 for c in collections.Counter(x[0] for x in m if len(x) == 2).values())
        for m in lists
    ]
    res["lists_with_2plus_amounts_any_kind"] = sum(s >= 2 for s in sized)
    res["lists_with_2plus_amounts_same_kind"] = sum(same_kind_two)
    res["lists_with_repeated_entry"] = sum(len(set(m)) != len(m) for m in lists)
    res["lists_with_check_and_raise"] = sum(
        {"check", "raise"} <= {x[0] for x in m} for m in lists
    )
    res["lists_with_one_move"] = collections.Counter(
        m[0][0] for m in lists if len(m) == 1
    )
    res["lists_with_allin"] = sum(any(x[0] == "allin" for x in m) for m in lists)
    res["list_shapes_top"] = collections.Counter(
        NUMBER_RE.sub("N", r["available_moves"]) for r in rows
    ).most_common(20)

    # where two amounts of one kind are listed, which one is gold?
    pick = collections.Counter()
    for r, m in zip(rows, lists):
        gold = move(r["correct_decision"])
        same = [x for x in m if len(x) == 2 and x[0] == gold[0]]
        if len(gold) == 2 and len(same) >= 2:
            amounts = sorted(x[1] for x in same)
            pick["smaller" if gold[1] == amounts[0] else "larger" if gold[1] == amounts[-1] else "middle"] += 1
        elif len(same) >= 2:
            pick["gold is another kind"] += 1
    res["gold_in_two_amount_lists"] = dict(pick)

    # e. gold answer in the CSV's own list
    res["csv_gold_not_in_own_list"] = sum(
        move(r["correct_decision"]) not in m for r, m in zip(rows, lists)
    )

    # b. line-up: build keys
    jkeys = [json_key(kind, p["instruction"], p["output"]) for p in prompts]
    ckeys = [csv_key(kind, r) for r in rows]
    res["json_prompts_unparsed"] = sum(k is None for k in jkeys)
    res["same_order_key_matches"] = sum(a == b for a, b in zip(jkeys, ckeys))
    jcount = collections.Counter(jkeys)
    ccount = collections.Counter(ckeys)
    res["same_collection_of_keys"] = jcount == ccount
    res["json_keys_missing_from_csv"] = sum((jcount - ccount).values())
    res["csv_keys_missing_from_json"] = sum((ccount - jcount).values())
    res["distinct_keys"] = len(ccount)
    res["keys_shared_by_2plus_csv_rows"] = sum(c for c in ccount.values() if c >= 2)

    # Where a key is shared, do those CSV rows agree on the move list?
    by_key: dict = collections.defaultdict(set)
    for k, r in zip(ckeys, rows):
        by_key[k].add(r["available_moves"])
    res["shared_keys_with_differing_lists"] = sum(len(v) > 1 for v in by_key.values())

    # e. gold answer from the prompt file, checked against the matched list
    json_gold_missing = 0
    unmatched = 0
    for k in jkeys:
        lists_for_k = by_key.get(k)
        if not lists_for_k:
            unmatched += 1
            continue
        moves = [move(x) for x in ast.literal_eval(next(iter(lists_for_k)))]
        json_gold_missing += k[-1] not in moves
    res["json_gold_not_in_matched_list"] = json_gold_missing
    res["json_rows_without_match"] = unmatched

    # Does the order follow any simple rule? Position of each JSON row's match.
    first_index: dict = {}
    for i, k in enumerate(ckeys):
        first_index.setdefault(k, i)
    gaps = [first_index[k] - i for i, k in enumerate(jkeys) if k in first_index]
    res["matched_index_minus_own_index"] = {
        "zero": sum(g == 0 for g in gaps),
        "median_abs": statistics.median(abs(g) for g in gaps) if gaps else None,
    }

    # e. repeated prompts
    texts = [p["instruction"] for p in prompts]
    tcount = collections.Counter(texts)
    res["distinct_prompts"] = len(tcount)
    res["rows_whose_prompt_repeats"] = sum(c for c in tcount.values() if c >= 2)
    res["extra_copies"] = len(texts) - len(tcount)
    answers: dict = collections.defaultdict(set)
    for p in prompts:
        answers[p["instruction"]].add(p["output"])
    res["prompts_with_conflicting_answers"] = sum(len(v) > 1 for v in answers.values())
    res["max_copies_of_one_prompt"] = max(tcount.values())
    pairs = collections.Counter((p["instruction"], p["output"]) for p in prompts)
    res["extra_copies_same_prompt_and_answer"] = len(prompts) - len(pairs)
    csv_rows_no_index = collections.Counter(
        tuple((k, v) for k, v in r.items() if k) for r in rows
    )
    res["csv_extra_copies"] = len(rows) - len(csv_rows_no_index)

    # e. what differs between moves-file rows that share one prompt?
    rows_by_prompt: dict = collections.defaultdict(list)
    row_of_key: dict = collections.defaultdict(list)
    for j, k in enumerate(ckeys):
        row_of_key[k].append(j)
    for i, (p, k) in enumerate(zip(prompts, jkeys)):
        rows_by_prompt[p["instruction"]].extend(row_of_key[k])
    differing = collections.Counter()
    streets = collections.Counter()
    for js in rows_by_prompt.values():
        js = sorted(set(js))
        if len(js) < 2:
            continue
        group = [rows[j] for j in js]
        streets[group[0].get("evaluation_at", "Preflop")] += len(group)
        for col in group[0]:
            if col and any(g[col] != group[0][col] for g in group):
                differing[col] += 1
    res["repeat_groups_columns_that_differ"] = dict(differing)
    res["repeat_rows_by_street"] = dict(streets)

    # Order of moves within lists
    orders: dict = collections.defaultdict(collections.Counter)
    ascending = collections.Counter()
    for m in lists:
        orders[tuple(sorted(x[0] for x in m))][tuple(x[0] for x in m)] += 1
        for kind_ in ("bet", "raise"):
            amounts = [x[1] for x in m if x[0] == kind_]
            if len(amounts) >= 2:
                ascending["ascending" if amounts == sorted(amounts) else "other"] += 1
    res["rows_whose_move_set_appears_in_2plus_orders"] = sum(
        sum(v.values()) for v in orders.values() if len(v) > 1
    )
    res["two_amount_lists_order"] = dict(ascending)

    # Post-flop lists holding both Check and Raise: is the raise all in?
    if kind == "postflop":
        allin = collections.Counter()
        for r, m in zip(rows, lists):
            if not {"check", "raise"} <= {x[0] for x in m}:
                continue
            pre = preflop_csv_actions(r["preflop_action"])
            pre_raises = [a[2] for a in pre if a[1] == "raise"]
            put_in = max(pre_raises) if pre_raises else 1.0
            for street_moves in postflop_csv_streets(r["postflop_action"])[:-1]:
                sizes = [x[1] for x in street_moves if len(x) == 2]
                put_in += max(sizes) if sizes else 0.0
            left = 100.0 - put_in
            for x in m:
                if x[0] == "raise":
                    allin["within 1 chip of chips left" if abs(x[1] - left) < 1 else "not"] += 1
        res["check_and_raise_lists_raise_vs_chips_left"] = dict(allin)

    # Does any prompt already list the moves?
    res["prompts_mentioning_available_or_legal"] = sum(
        bool(re.search(r"available|legal|options", t, re.I)) for t in texts
    )

    # d. prompt length
    chars = [len(t) for t in texts]
    utf8 = [len(t.encode("utf-8")) for t in texts]
    words = [len(t.split()) for t in texts]
    res["prompt_chars"] = quantiles(chars)
    res["prompt_utf8_bytes_mean"] = round(statistics.fmean(utf8), 1)
    res["prompt_words"] = quantiles(words)
    res["non_ascii_prompts"] = sum(c != b for c, b in zip(chars, utf8))
    for cpp in CHARS_PER_PIECE:
        limit_chars = (MEMORY_LIMIT_PIECES - TEMPLATE_PIECES) * cpp
        res[f"prompts_over_426_at_{cpp}_chars_per_piece"] = sum(c > limit_chars for c in chars)
        res[f"char_limit_at_{cpp}"] = limit_chars
    res["_chars"] = chars  # removed before saving; used for the plan's mix

    res["sha256_of_prompt_texts_sorted"] = hashlib.sha256(
        "\n".join(sorted(set(texts))).encode()
    ).hexdigest()
    return res


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    folder, out = Path(sys.argv[1]), Path(sys.argv[2])
    results = {
        "preflop": check_kind(folder, "preflop", "preflop_60k_train_set"),
        "postflop": check_kind(folder, "postflop", "postflop_500k_train_set"),
    }
    # The plan's mix: 500 pre-flop and 4,940 post-flop rows per 5,440.
    pre, post = results["preflop"].pop("_chars"), results["postflop"].pop("_chars")
    results["plan_mix_mean_chars"] = round(
        (500 * statistics.fmean(pre) + 4940 * statistics.fmean(post)) / 5440, 1
    )
    # Training pads each group of 8 prompts to its longest. Simulate 10,000
    # groups drawn from the plan's mix (500 pre-flop in 5,440 rows).
    import random

    rng = random.Random(3407)
    longest = []
    for _ in range(10_000):
        group = [
            rng.choice(pre) if rng.random() < 500 / 5440 else rng.choice(post)
            for _ in range(8)
        ]
        longest.append(max(group))
    results["plan_mix_longest_of_8_chars"] = quantiles(longest)
    for kind in results:
        if isinstance(results[kind], dict):
            for key, value in list(results[kind].items()):
                if isinstance(value, collections.Counter):
                    results[kind][key] = dict(value) if key != "list_shapes_top" else value
    out.write_text(json.dumps(results, indent=1, default=list), encoding="utf-8")
    print(json.dumps(results, indent=1, default=list))
    return 0


if __name__ == "__main__":
    sys.exit(main())
