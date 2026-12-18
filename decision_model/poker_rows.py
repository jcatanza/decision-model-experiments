"""Build batch 5's rows file from PokerBench's four training files, on the laptop. No model runs.

    python3 -I decision_model/poker_rows.py --data <folder of the four files> --out <folder>

writes rows_pokerbench_batch5.jsonl and rows_pokerbench_batch5_summary.json into the out folder,
and prints the rows file's SHA-256 for the notebook builder. PokerBench's evaluation files are never read.

Each prompt file (a JSON list of {"instruction", "output"} records) and its moves file (a CSV with
one row per decision) hold the same decisions in different row orders. The two share no key column,
so each side builds a key from the facts both state: the player's seat and cards, the shared cards
dealt so far, every earlier action, the pot and the gold answer. Rows pair by that key, never by
row number. The post-flop moves file also stores the turn and river cards of decisions made before
they are dealt; the key leaves those out, and no row of the rows file carries them.

The rows builder then
1. drops every row whose prompt appears with two or more different gold answers (202 pre-flop rows,
   101 prompts, adopted on 14 December 2026, request 223);
2. draws with seed 3407 the training rows (500 pre-flop and 4,940 post-flop), the trial's 200
   further training rows (18 and 182) and the validation rows (300 and 3,000), skipping and counting
   any validation row whose prompt is also a training or trial prompt;
3. checks every chosen row: the message the model reads shows exactly the cards dealt at that
   decision, and none that are not yet dealt.
"""

import argparse
import ast
import csv
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __package__ in (None, ""):  # run as a script: python -I puts no folder of ours on the path
    sys.path.insert(0, str(HERE.parent))

from decision_model import poker_build as pb  # noqa: E402
from decision_model import run_metrics as rm  # noqa: E402

DATASET = "RZ412/PokerBench"
REVISION = "7ac61f961c81a50fc0f667820b2fb0e432dfec0d"
# The four training files at REVISION: bytes and SHA-256, as the download of 14 December 2026
# recorded them (MANIFEST.txt beside the files).
FILES = {
    "postflop_500k_train_set_prompt_and_label.json": {
        "bytes": 560607497, "sha256": "89661dc905cbfd7f4610b8a2428b5744aa05ba80886f2c410e3c096930898123"},
    "postflop_500k_train_set_game_scenario_information.csv": {
        "bytes": 84093294, "sha256": "a26f166b6cfbeb4cec5ab497016a1efaae058cd7a955ab0089603af2efb0c0b3"},
    "preflop_60k_train_set_prompt_and_label.json": {
        "bytes": 59245299, "sha256": "dded3b40abf43a2db17f5c4ea721a7fffe272eb59b39f6b018fa101ffe391195"},
    "preflop_60k_train_set_game_scenario_information.csv": {
        "bytes": 5690393, "sha256": "5786fe9b2e34b593cd68e9c426cfce1a0ca845d0c45a27e8471ef3ad38657e69"},
}
STEMS = {"preflop": "preflop_60k_train_set", "postflop": "postflop_500k_train_set"}
ROWS_NAME = "rows_pokerbench_batch5.jsonl"
SUMMARY_NAME = "rows_pokerbench_batch5_summary.json"

RANKS = {
    "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8",
    "nine": "9", "ten": "T", "jack": "J", "queen": "Q", "king": "K", "ace": "A",
}
SUITS = {"spade": "s", "heart": "h", "diamond": "d", "club": "c"}
# A card as the prompts write it: "King of Diamond" in the holding, "King Of Spade" on the board.
CARD_RE = re.compile(r"\b(" + "|".join(RANKS) + r") of (spade|heart|diamond|club)s?\b", re.IGNORECASE)
HOLDING_RE = re.compile(r"your position is (\w+), and your holding is \[([^\]]+)\]")
POT_RE = re.compile(r"current pot size is ([0-9.]+) chips")
PREFLOP_ACTIONS_RE = re.compile(r"Before the flop, (.*?)\. Assume that all other players")
SPLIT_RE = re.compile(r", and |, | and ")
POSTFLOP_ORDER = ["SB", "BB", "UTG", "HJ", "CO", "BTN"]  # first to act after the flop


# ---------------------------------------------------------------------------- cards


def cards_in(text):
    """Every card the text names, as two-character codes such as 'Kd', in order of appearance."""
    return [RANKS[rank.lower()] + SUITS[suit.lower()] for rank, suit in CARD_RE.findall(text)]


def split_cards(text):
    """'JcJh4s' gives ['Jc', 'Jh', '4s']."""
    if len(text) % 2:
        raise ValueError(f"not a run of cards: {text!r}")
    return [text[i:i + 2] for i in range(0, len(text), 2)]


def dealt_and_undealt(kind, csv_row):
    """The cards dealt at the decision (the player's two and the shared cards so far), the cards the
    moves file stores that are not yet dealt there, and whether one of those stored future cards
    repeats a dealt card. In 12,241 of the 500,000 post-flop rows the moves file stores such an
    impossible future card (a turn or river the player or the board already holds). That card is
    dealt, not hidden, so it is not counted as not yet dealt."""
    if kind == "preflop":
        return set(split_cards(csv_row["hero_holding"])), set(), False
    street = csv_row["evaluation_at"]
    if street not in ("Flop", "Turn", "River"):
        raise ValueError(f"unknown street {street!r}")
    dealt = set(split_cards(csv_row["holding"])) | set(split_cards(csv_row["board_flop"]))
    stored = set()
    for card, dealt_from in ((csv_row["board_turn"], ("Turn", "River")), (csv_row["board_river"], ("River",))):
        (dealt if street in dealt_from else stored).update(split_cards(card))
    return dealt, stored - dealt, bool(stored & dealt)


def check_cards(message, kind, csv_row, key):
    """Stop unless the message names exactly the cards dealt at the decision. A card not yet dealt,
    or any other card, stops the build. Returns the cards named and whether the moves file stored
    an impossible future card for this decision."""
    dealt, undealt, impossible = dealt_and_undealt(kind, csv_row)
    shown = set(cards_in(message))
    if shown & undealt:
        raise ValueError(f"{key}: the prompt shows cards not yet dealt: {sorted(shown & undealt)}")
    if shown != dealt:
        raise ValueError(f"{key}: the prompt shows {sorted(shown)}, but the dealt cards are {sorted(dealt)}")
    return len(shown), impossible


# ---------------------------------------------------------------------------- keys for pairing


def _move_key(text):
    kind, amount, _ = pb.parse_move(text)
    return (kind,) if amount is None else (kind, round(amount, 2))


def _preflop_prompt_actions(text):
    """'UTG raise 2.0, CO call, and BTN call' gives (('UTG', 'raise', 2.0), ...)."""
    if text.strip().lower() == "there has been no action yet":
        return ()
    out = []
    for item in SPLIT_RE.split(text):
        seat, _, rest = item.replace(" chips", "").strip().partition(" ")
        out.append((seat,) + _move_key(rest))
    return tuple(out)


def _preflop_file_actions(prev_line):
    """'UTG/2.0bb/CO/call' gives (('UTG', 'raise', 2.0), ('CO', 'call'))."""
    tokens = prev_line.split("/") if prev_line else []
    return tuple((tokens[i],) + _move_key(tokens[i + 1]) for i in range(0, len(tokens) - 1, 2))


def _postflop_prompt_streets(prompt):
    streets = []
    for line in prompt.split("\n"):
        if line.startswith(("The flop comes", "The turn comes", "The river comes")):
            acts = line.partition(", then ")[2].rstrip(".").strip()
            items = [a for a in SPLIT_RE.split(acts) if a] if acts else []
            streets.append(tuple(_move_key(a.replace(" chips", "").partition(" ")[2]) for a in items))
    return tuple(streets)


def _postflop_file_streets(text):
    """'OOP_CHECK/IP_BET_1/OOP_CALL/dealcards/4d/OOP_CHECK' gives each street's moves."""
    streets, tokens, i = [[]], text.split("/") if text else [], 0
    while i < len(tokens):
        if tokens[i] == "dealcards":
            streets.append([])
            i += 2
            continue
        parts = tokens[i].split("_")
        streets[-1].append((parts[1].lower(), round(float(parts[2]), 2)) if len(parts) == 3 else (parts[1].lower(),))
        i += 1
    return tuple(tuple(s) for s in streets)


def prompt_key(kind, prompt, output):
    """The facts of one prompt-file record, as a key; None if the prompt does not parse."""
    holding, pot = HOLDING_RE.search(prompt), POT_RE.search(prompt)
    pre = PREFLOP_ACTIONS_RE.search(prompt)
    if not holding or not pot or not pre:
        return None
    hole = tuple(sorted(cards_in(holding.group(2))))
    actions = _preflop_prompt_actions(pre.group(1))
    gold = _move_key(output)
    if kind == "preflop":
        return (holding.group(1), hole, actions, round(float(pot.group(1)), 2), gold)
    # The shared cards, in the order they were dealt, from the street lines only: the prompt names
    # the player's holding again at its end.
    board = [card for line in prompt.split("\n") if line.startswith(("The flop comes", "The turn comes",
                                                                     "The river comes")) for card in cards_in(line)]
    if len(board) < 3:
        return None
    flop = tuple(sorted(board[:3]))
    turn, river = (board[3] if len(board) > 3 else ""), (board[4] if len(board) > 4 else "")
    return (holding.group(1), hole, flop, turn, river, actions, _postflop_prompt_streets(prompt),
            round(float(pot.group(1)), 2), gold)


def file_key(kind, row):
    """The facts of one moves-file row, as a key. The turn and river enter only once dealt."""
    gold = _move_key(row["correct_decision"])
    if kind == "preflop":
        return (row["hero_pos"], tuple(sorted(split_cards(row["hero_holding"]))),
                _preflop_file_actions(row["prev_line"]), round(float(row["pot_size"]), 2), gold)
    street = row["evaluation_at"]
    turn = row["board_turn"] if street in ("Turn", "River") else ""
    river = row["board_river"] if street == "River" else ""
    pre = _preflop_file_actions(row["preflop_action"])
    # The moves file names the player IP (acts last after the flop) or OOP (acts first); the prompt
    # names the seat. Of the two seats left in the hand, the later one in the post-flop order is IP.
    folded = {a[0] for a in pre if a[1] == "fold"}
    seats = sorted({a[0] for a in pre} - folded, key=POSTFLOP_ORDER.index)
    seat = seats[-1] if row["hero_position"] == "IP" else seats[0]
    return (seat, tuple(sorted(split_cards(row["holding"]))), tuple(sorted(split_cards(row["board_flop"]))),
            turn, river, pre, _postflop_file_streets(row["postflop_action"]), round(float(row["pot_size"]), 2), gold)


def pair_by_content(prompt_keys, file_keys):
    """For each prompt-file record, the moves-file row with the same key. Records that share a key
    (identical decisions) take the rows with that key in order, so within such a group the pairing
    is arbitrary: the rows agree on every fact the model reads, and paired_records stops unless
    they agree on the list of moves too. They may differ only in a stored card not yet dealt.
    Stops unless every record finds a row and every row is used once."""
    if any(key is None for key in prompt_keys):
        raise ValueError(f"{sum(key is None for key in prompt_keys)} prompts do not parse")
    rows_of = defaultdict(list)
    for j, key in enumerate(file_keys):
        rows_of[key].append(j)
    taken = defaultdict(int)
    pairs = []
    for i, key in enumerate(prompt_keys):
        found = rows_of.get(key, [])
        if taken[key] >= len(found):
            raise ValueError(f"prompt record {i} has no unused moves-file row with its facts")
        pairs.append(found[taken[key]])
        taken[key] += 1
    unused = len(file_keys) - len(pairs)
    if unused:
        raise ValueError(f"{unused} moves-file rows pair with no prompt")
    return pairs


# ---------------------------------------------------------------------------- reading and pairing


def check_inputs(folder, files=FILES):
    """Stop unless each training file has its recorded bytes and SHA-256. Returns what was found."""
    found = {}
    for name, pin in files.items():
        path = Path(folder) / name
        fact = {"bytes": path.stat().st_size, "sha256": rm.sha256_file(path)}
        if fact != pin:
            raise ValueError(f"{name}: {fact}, recorded {pin}")
        found[name] = fact
    return found


def read_kind(folder, kind):
    """One kind's prompt records and moves-file rows, as read."""
    stem = STEMS[kind]
    prompts = json.loads((Path(folder) / f"{stem}_prompt_and_label.json").read_text(encoding="utf-8"))
    with (Path(folder) / f"{stem}_game_scenario_information.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return prompts, rows


def paired_records(kind, prompts, rows):
    """Each prompt record with its moves-file row, paired by content, and its gold answer's place in
    the row's list of moves. Stops if moves-file rows that share a key list different moves, or if a
    gold answer is not in its list."""
    file_keys = [file_key(kind, row) for row in rows]
    lists = defaultdict(set)
    for key, row in zip(file_keys, rows):
        lists[key].add(row["available_moves"])
    differing = sum(len(found) > 1 for found in lists.values())
    if differing:
        raise ValueError(f"{kind}: {differing} keys name moves-file rows with different lists of moves")
    pairs = pair_by_content([prompt_key(kind, p["instruction"], p["output"]) for p in prompts], file_keys)
    records = []
    for i, (record, j) in enumerate(zip(prompts, pairs)):
        moves = [str(move) for move in ast.literal_eval(rows[j]["available_moves"])]
        gold = [k for k, move in enumerate(moves) if pb.same_move(move, record["output"])]
        if len(gold) != 1:
            raise ValueError(f"{kind} record {i}: the gold answer {record['output']!r} is in its list {len(gold)} times")
        records.append({"kind": kind, "prompt_row": i, "file_row": j, "prompt": record["instruction"],
                        "output": record["output"], "moves": moves, "gold_index": gold[0]})
    return records


def drop_conflicting(records):
    """Drop every record whose prompt appears with two or more different gold answers. Returns the
    kept records and the count of dropped rows and prompts."""
    answers = defaultdict(set)
    for record in records:
        answers[record["prompt"]].add(_move_key(record["output"]))
    conflicting = {prompt for prompt, found in answers.items() if len(found) > 1}
    kept = [record for record in records if record["prompt"] not in conflicting]
    return kept, {"rows": len(records) - len(kept), "prompts": len(conflicting)}


def street_of(kind, csv_row):
    return "preflop" if kind == "preflop" else csv_row["evaluation_at"].lower()


# ---------------------------------------------------------------------------- the draw


def draw(records_by_kind, seed=pb.DRAW_SEED, sizes=pb.PART_SIZES):
    """Draw the parts with one random generator seeded with seed. For each kind, shuffle the records;
    the first ones are the training rows, the next ones the trial's; walk on for the validation
    rows, skipping any whose prompt is a training or trial prompt. Each part is then shuffled, so
    the trial's first 50 validation rows can hold both kinds; nothing checks that they do. In the
    rows file whose SHA-256 begins 30e07b48 they hold 6 pre-flop and 44 post-flop rows. Returns
    {part: records} and the skips."""
    rng = random.Random(seed)
    order = {}
    for kind in pb.PHASES:
        order[kind] = list(range(len(records_by_kind[kind])))
        rng.shuffle(order[kind])
    parts = {part: [] for part in pb.PARTS}
    skipped = {}
    for kind in pb.PHASES:
        records, at = records_by_kind[kind], 0
        for part in ("train", "trial"):
            take = sizes[part][kind]
            parts[part] += [records[i] for i in order[kind][at:at + take]]
            at += take
        trained = {r["prompt"] for part in ("train", "trial") for r in parts[part] if r["kind"] == kind}
        wanted, skipped[kind] = sizes["validation"][kind], 0
        chosen = []
        for i in order[kind][at:]:
            if len(chosen) == wanted:
                break
            if records[i]["prompt"] in trained:
                skipped[kind] += 1
                continue
            chosen.append(records[i])
        if len(chosen) < wanted:
            raise ValueError(f"only {len(chosen)} {kind} validation rows left, the plan wants {wanted}")
        parts["validation"] += chosen
    for part in pb.PARTS:
        rng.shuffle(parts[part])
    return parts, skipped


def make_row(record, part, csv_row):
    """One row of the rows file. It keeps the moves file's list and nothing else from that file:
    no shared card, dealt or not, leaves the moves file."""
    kind = record["kind"]
    return {
        "key": f"{kind}-{record['prompt_row']:06d}",
        "part": part,
        "phase": kind,
        "street": street_of(kind, csv_row),
        "prompt": record["prompt"],
        "moves": record["moves"],
        "gold_index": record["gold_index"],
        # For identical decisions, moves_file_row names one of their identical rows (pair_by_content).
        "source": {"prompt_file_row": record["prompt_row"], "moves_file_row": record["file_row"]},
    }


def duplicate_prompts(rows):
    counts = Counter(row["prompt"] for row in rows)
    return sum(n - 1 for n in counts.values() if n > 1)


def build(folder, seed=pb.DRAW_SEED, sizes=pb.PART_SIZES, check_files=True):
    """The rows file's rows, in the order train, trial, validation, and its summary."""
    inputs = check_inputs(folder) if check_files else None
    records, csv_rows, dropped, counts = {}, {}, {}, {}
    for kind in pb.PHASES:
        prompts, rows = read_kind(folder, kind)
        paired = paired_records(kind, prompts, rows)
        records[kind], dropped[kind] = drop_conflicting(paired)
        csv_rows[kind] = rows
        counts[kind] = {"prompt records": len(prompts), "moves-file rows": len(rows), "paired": len(paired),
                        "kept after the drop": len(records[kind])}
    parts, skipped = draw(records, seed, sizes)
    out, cards_checked, impossible = [], 0, Counter()
    for part in pb.PARTS:
        for record in parts[part]:
            csv_row = csv_rows[record["kind"]][record["file_row"]]
            row = make_row(record, part, csv_row)
            pb.check_row(row)
            named, odd = check_cards(pb.user_message(row), record["kind"], csv_row, row["key"])
            cards_checked += named
            impossible[part] += odd
            out.append(row)
    found = pb.check_rows(out, sizes)
    messages = [len(pb.user_message(row)) for row in out]
    summary = {
        "dataset": DATASET,
        "revision": REVISION,
        "input files": inputs,
        "evaluation split": "not read",
        "seed": seed,
        "pairing": "by content: seat, cards dealt so far, earlier actions, pot and gold answer; never by row number",
        "records by kind": counts,
        "dropped: prompts with two or more gold answers": dropped,
        "rows by part and phase": found,
        "rows by part and street": {
            part: dict(sorted(Counter(row["street"] for row in out if row["part"] == part).items())) for part in pb.PARTS
        },
        "gold kinds by part and phase": {
            part: {phase: dict(sorted(Counter(pb.action_of(row["moves"][row["gold_index"]]) for row in out
                                              if row["part"] == part and row["phase"] == phase).items()))
                   for phase in pb.PHASES}
            for part in pb.PARTS
        },
        "validation rows skipped: prompt also a training or trial prompt": skipped,
        "extra copies of a prompt within a part": {
            part: duplicate_prompts([row for row in out if row["part"] == part]) for part in pb.PARTS
        },
        "cards checked in the messages": cards_checked,
        "rows whose moves-file row stores an impossible future card, by part": {
            part: impossible[part] for part in pb.PARTS
        },
        "rule": "every message names exactly the cards dealt at its decision, and none not yet dealt",
        "message characters": {"longest": max(messages), "mean": sum(messages) / len(messages)},
        "lists with two amounts of one kind, by part": {
            part: sum(any(kind and kind.endswith("larger") for kind in pb.kinds_of(row["moves"]))
                      for row in out if row["part"] == part)
            for part in pb.PARTS
        },
        "lists with all in, by part": {
            part: sum(any(pb.action_of(m) == "allin" for m in row["moves"]) for row in out if row["part"] == part)
            for part in pb.PARTS
        },
    }
    return out, summary


def rows_text(rows):
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)


def write_rows(rows, path):
    """Write the rows file and return its SHA-256."""
    text = rows_text(rows).encode("utf-8")
    Path(path).write_bytes(text)
    return hashlib.sha256(text).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, required=True, help="the folder of the four training files")
    parser.add_argument("--out", type=Path, required=True, help="the folder for the rows file and its summary")
    args = parser.parse_args(argv)
    rows, summary = build(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    sha = write_rows(rows, args.out / ROWS_NAME)
    summary["rows file"] = {"name": ROWS_NAME, "rows": len(rows), "sha256": sha}
    rm.write_json(args.out / SUMMARY_NAME, summary)
    print(json.dumps(summary, indent=1))
    print("rows file SHA-256:", sha)
    return 0


if __name__ == "__main__":
    sys.exit(main())
