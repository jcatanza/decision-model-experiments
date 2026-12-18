"""Tests for batch 5's rows builder. They run no model.

    uvx --offline --with pandas --with numpy --with matplotlib --with torch python -I -m unittest discover -s tests

Most tests build made-up PokerBench files in PokerBench's own formats: a prompt file and a moves
file per kind, holding the same decisions in different row orders, with the turn and river stored
in the moves file even before they are dealt. RealDataTests read the real rows file and moves files
instead; they skip unless POKERBENCH_DIR names the folder of the four training files and
POKERBENCH_ROWS names the rows file that poker_rows.py wrote from them.
"""

import ast
import csv
import json
import os
import random
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from decision_model import poker_build as pb  # noqa: E402
from decision_model import poker_rows as pr  # noqa: E402

RANK_NAMES = {"2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six", "7": "Seven", "8": "Eight",
              "9": "Nine", "T": "Ten", "J": "Jack", "Q": "Queen", "K": "King", "A": "Ace"}
SUIT_NAMES = {"s": "Spade", "h": "Heart", "d": "Diamond", "c": "Club"}
DECK = [rank + suit for rank in RANK_NAMES for suit in SUIT_NAMES]
HEAD = (
    "\n\nYou are a specialist in playing 6-handed No Limit Texas Holdem. The following will be a game scenario "
    "and you need to make the optimal decision.\n\nHere is a game summary:\n\nThe small blind is 0.5 chips and "
    "the big blind is 1 chips. Everyone started with 100 chips.\nThe player positions involved in this game are "
    "UTG, HJ, CO, BTN, SB, BB.\n"
)
TAIL = (
    "\n\nDecide on an action based on the strength of your hand on this board, your position, and actions "
    "before you. Do not explain your answer.\nYour optimal action is:"
)
PREFLOP_FIELDS = ["", "prev_line", "hero_pos", "hero_holding", "correct_decision", "num_players", "num_bets",
                  "available_moves", "pot_size"]
POSTFLOP_FIELDS = ["", "preflop_action", "board_flop", "board_turn", "board_river", "aggressor_position",
                   "postflop_action", "evaluation_at", "available_moves", "pot_size", "hero_position", "holding",
                   "correct_decision"]
SMALL_SIZES = {
    "train": {"preflop": 4, "postflop": 36},
    "trial": {"preflop": 2, "postflop": 14},
    "validation": {"preflop": 2, "postflop": 18},
}


def holding_name(cards):
    return "[" + " and ".join(f"{RANK_NAMES[c[0]]} of {SUIT_NAMES[c[1]]}" for c in cards) + "]"


def board_name(card):
    return f"{RANK_NAMES[card[0]]} Of {SUIT_NAMES[card[1]]}"


def preflop_decision(rng, hole, gold_choice=None, moves=None):
    """One pre-flop decision: UTG opens to 2.0, CO calls, the player in the big blind decides."""
    shapes = [["call", "fold"], ["7.5bb", "fold"], ["allin", "call", "fold"], ["12.0bb", "7.5bb", "check", "fold"]]
    moves = moves or rng.choice(shapes)
    gold = gold_choice or rng.choice([m for m in moves if m != "allin"])
    holding = holding_name(hole)
    prompt = (
        HEAD + f"In this hand, your position is BB, and your holding is {holding}.\nBefore the flop, UTG raise "
        f"2.0, and CO call. Assume that all other players that is not mentioned folded.\n\nNow it is your turn "
        f"to make a move.\nTo remind you, the current pot size is 5.5 chips, and your holding is {holding}." + TAIL
    )
    output = f"raise {gold[:-2]}" if gold.endswith("bb") else gold
    row = {"prev_line": "UTG/2.0bb/CO/call", "hero_pos": "BB", "hero_holding": "".join(hole), "correct_decision": gold,
           "num_players": "3", "num_bets": "2", "available_moves": str(moves), "pot_size": "5.5"}
    return {"instruction": prompt, "output": output}, row


def postflop_decision(rng, cards, street, gold_choice=None):
    """One post-flop decision: HJ opens, BB calls, BB checks each street, and HJ (the player, in
    position) decides. cards holds the player's two, the flop, the turn and the river, all stored
    in the moves file whatever the street."""
    hole, flop, turn, river = cards[:2], cards[2:5], cards[5], cards[6]
    moves = rng.choice([["Check", "Bet 3"], ["Check", "Bet 2", "Bet 4"], ["Check", "Bet 2", "Raise 90"]])
    gold = gold_choice or rng.choice(moves)
    holding = holding_name(hole)
    lines = [f"The flop comes {board_name(flop[0])}, {board_name(flop[1])}, and {board_name(flop[2])}, then BB check"]
    actions = ["OOP_CHECK"]
    if street in ("Turn", "River"):
        lines[-1] += ", and HJ check"
        lines.append(f"The turn comes {board_name(turn)}, then BB check")
        actions += ["IP_CHECK", "dealcards", turn, "OOP_CHECK"]
    if street == "River":
        lines[-1] += ", and HJ check"
        lines.append(f"The river comes {board_name(river)}, then BB check")
        actions += ["IP_CHECK", "dealcards", river, "OOP_CHECK"]
    prompt = (
        HEAD + f"In this hand, your position is HJ, and your holding is {holding}.\nBefore the flop, HJ raise 2.0 "
        "chips, and BB call. Assume that all other players that is not mentioned folded.\n"
        + "\n".join(line + "." for line in lines)
        + f"\n\n\nNow it is your turn to make a move.\nTo remind you, the current pot size is 5.0 chips, and your "
        f"holding is {holding}." + TAIL
    )
    row = {"preflop_action": "HJ/2.0bb/BB/call", "board_flop": "".join(flop), "board_turn": turn, "board_river": river,
           "aggressor_position": "IP", "postflop_action": "/".join(actions), "evaluation_at": street,
           "available_moves": str(moves), "pot_size": "5", "hero_position": "IP", "holding": "".join(hole),
           "correct_decision": gold}
    return {"instruction": prompt, "output": gold.lower()}, row


def made_up_files(folder, preflop=20, postflop=120, seed=0):
    """Write made-up PokerBench training files to folder. Beyond the random decisions, the pre-flop
    file holds two prompts that each appear twice with two different gold answers (4 rows to drop),
    and the post-flop file holds a flop decision twice with different stored turn and river cards,
    and a turn decision whose stored river is one of the player's own cards. Each moves file is
    written in a shuffled order. Returns the counts."""
    rng = random.Random(seed)
    folder = Path(folder)
    pre = []
    for _ in range(preflop):
        pre.append(preflop_decision(rng, rng.sample(DECK, 2)))
    for _ in range(2):  # one prompt, two different gold answers
        hole = rng.sample(DECK, 2)
        both = ["12.0bb", "7.5bb", "check", "fold"]
        pre.append(preflop_decision(rng, hole, gold_choice="12.0bb", moves=both))
        pre.append(preflop_decision(rng, hole, gold_choice="7.5bb", moves=both))
    post = []
    for _ in range(postflop):
        post.append(postflop_decision(rng, rng.sample(DECK, 7), rng.choice(["Flop", "Turn", "River"])))
    cards = rng.sample(DECK, 7)
    twin = postflop_decision(random.Random(2), cards, "Flop", gold_choice="Check")
    other = [c for c in DECK if c not in cards][:2]
    post.append(twin)
    post.append(postflop_decision(random.Random(2), cards[:5] + other, "Flop", gold_choice="Check"))
    odd = rng.sample(DECK, 7)
    odd[6] = odd[0]  # the stored river repeats the player's first card
    post.append(postflop_decision(rng, odd, "Turn"))
    for kind, decisions, fields in (("preflop", pre, PREFLOP_FIELDS), ("postflop", post, POSTFLOP_FIELDS)):
        stem = pr.STEMS[kind]
        (folder / f"{stem}_prompt_and_label.json").write_text(json.dumps([d[0] for d in decisions], indent=2))
        order = list(range(len(decisions)))
        rng.shuffle(order)
        with (folder / f"{stem}_game_scenario_information.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for index, i in enumerate(order):
                writer.writerow({"": str(index), **decisions[i][1]})
    return {"preflop": len(pre), "postflop": len(post)}


def made_up_rows(folder, sizes=SMALL_SIZES):
    made_up_files(folder)
    return pr.build(folder, sizes=sizes, check_files=False)


class MoveTests(unittest.TestCase):
    def test_the_three_styles_read_as_one(self):
        self.assertEqual(pb.parse_move("Bet 24"), ("bet", 24.0, "24"))
        self.assertEqual(pb.parse_move("bet 24"), ("bet", 24.0, "24"))
        self.assertEqual(pb.parse_move("3.0bb"), ("raise", 3.0, "3.0"))
        self.assertEqual(pb.parse_move("raise 3.0"), ("raise", 3.0, "3.0"))
        self.assertEqual(pb.parse_move("allin"), ("allin", None, None))
        self.assertEqual(pb.move_text("3.0bb"), "Raise 3.0")
        self.assertEqual(pb.move_text("allin"), "All in")
        self.assertEqual(pb.move_text("Fold"), "Fold")
        self.assertTrue(pb.same_move("3.0bb", "raise 3"))
        self.assertFalse(pb.same_move("Bet 5", "Bet 8"))
        self.assertFalse(pb.same_move("Bet 5", "Raise 5"))
        for bad in ("bet", "raise five", "shove", ""):
            with self.assertRaises(ValueError):
                pb.parse_move(bad)


class PairingTests(unittest.TestCase):
    def test_rows_pair_by_content_whatever_their_order(self):
        with tempfile.TemporaryDirectory() as name:
            made_up_files(name)
            for kind in pb.PHASES:
                prompts, rows = pr.read_kind(name, kind)
                records = pr.paired_records(kind, prompts, rows)
                self.assertEqual(len(records), len(prompts))
                self.assertEqual(sorted(r["file_row"] for r in records), list(range(len(rows))))
                self.assertLess(sum(r["prompt_row"] == r["file_row"] for r in records), len(records) // 2)
                for record in records:
                    row = rows[record["file_row"]]
                    self.assertTrue(pb.same_move(row["correct_decision"], record["output"]))
                    hole = row["hero_holding"] if kind == "preflop" else row["holding"]
                    shown = pr.HOLDING_RE.search(record["prompt"]).group(2)
                    self.assertEqual(set(pr.cards_in(shown)), set(pr.split_cards(hole)))

    def test_pairing_by_row_number_would_be_wrong(self):
        with tempfile.TemporaryDirectory() as name:
            made_up_files(name)
            prompts, rows = pr.read_kind(name, "postflop")
            prompt_keys = [pr.prompt_key("postflop", p["instruction"], p["output"]) for p in prompts]
            file_keys = [pr.file_key("postflop", row) for row in rows]
            self.assertLess(sum(a == b for a, b in zip(prompt_keys, file_keys)), len(rows) // 2)
            self.assertEqual(Counter(prompt_keys), Counter(file_keys))

    def test_identical_decisions_take_their_rows_once_each(self):
        keys_prompt = [("a",), ("b",), ("a",)]
        keys_file = [("a",), ("a",), ("b",)]
        self.assertEqual(pr.pair_by_content(keys_prompt, keys_file), [0, 2, 1])

    def test_a_missing_or_spare_row_stops_the_pairing(self):
        with self.assertRaises(ValueError):
            pr.pair_by_content([("a",), ("c",)], [("a",), ("b",)])
        with self.assertRaises(ValueError):
            pr.pair_by_content([("a",)], [("a",), ("b",)])
        with self.assertRaises(ValueError):
            pr.pair_by_content([None], [("a",)])

    def test_identical_decisions_must_list_the_same_moves(self):
        cards = random.Random(6).sample(DECK, 7)
        first = postflop_decision(random.Random(3), cards, "Flop", gold_choice="Check")
        second = postflop_decision(random.Random(3), cards, "Flop", gold_choice="Check")
        self.assertEqual(pr.paired_records("postflop", [first[0], second[0]], [first[1], second[1]])[1]["file_row"], 1)
        other = dict(second[1], available_moves=str(["Check", "Bet 7"]))
        with self.assertRaisesRegex(ValueError, "different lists of moves"):
            pr.paired_records("postflop", [first[0], second[0]], [first[1], other])

    def test_the_key_leaves_out_cards_not_yet_dealt(self):
        rng = random.Random(5)
        cards = rng.sample(DECK, 9)
        first = postflop_decision(random.Random(3), cards[:7], "Flop", gold_choice="Check")
        second = postflop_decision(random.Random(3), cards[:5] + cards[7:9], "Flop", gold_choice="Check")
        self.assertEqual(first[0], second[0])  # the same prompt
        self.assertNotEqual(first[1]["board_turn"], second[1]["board_turn"])
        self.assertEqual(pr.file_key("postflop", first[1]), pr.file_key("postflop", second[1]))
        turn = postflop_decision(random.Random(3), cards[:7], "Turn", gold_choice="Check")
        self.assertEqual(pr.file_key("postflop", turn[1])[3], cards[5])
        self.assertEqual(pr.prompt_key("postflop", turn[0]["instruction"], turn[0]["output"]),
                         pr.file_key("postflop", turn[1]))


class HiddenCardTests(unittest.TestCase):
    def test_every_message_shows_the_dealt_cards_and_none_not_yet_dealt(self):
        with tempfile.TemporaryDirectory() as name:
            rows, summary = made_up_rows(name)
            _, csv_rows = pr.read_kind(name, "postflop")
            _, pre_rows = pr.read_kind(name, "preflop")
            for row in rows:
                csv_row = (pre_rows if row["phase"] == "preflop" else csv_rows)[row["source"]["moves_file_row"]]
                dealt, undealt, _ = pr.dealt_and_undealt(row["phase"], csv_row)
                shown = set(pr.cards_in(pb.user_message(row)))
                self.assertEqual(shown, dealt, row["key"])
                self.assertFalse(shown & undealt, row["key"])
            self.assertGreater(summary["cards checked in the messages"], 0)
            self.assertTrue(any(r["street"] == "flop" for r in rows))

    def test_a_card_not_yet_dealt_stops_the_build(self):
        rng = random.Random(7)
        cards = rng.sample(DECK, 7)
        record, csv_row = postflop_decision(rng, cards, "Turn")
        message = pb.user_message({"key": "x", "prompt": record["instruction"], "moves": ["Check", "Bet 3"]})
        self.assertEqual(pr.check_cards(message, "postflop", csv_row, "x"), (6, False))  # two held, four shared
        leaked = message.replace("Now it is your turn", f"The river comes {board_name(cards[6])}.\nNow it is your turn")
        with self.assertRaisesRegex(ValueError, "not yet dealt"):
            pr.check_cards(leaked, "postflop", csv_row, "x")
        stray = message.replace("Now it is your turn", f"{board_name([c for c in DECK if c not in cards][0])}. Now it is")
        with self.assertRaisesRegex(ValueError, "dealt cards are"):
            pr.check_cards(stray, "postflop", csv_row, "x")

    def test_a_stored_future_card_that_repeats_a_dealt_card_is_not_hidden(self):
        rng = random.Random(9)
        cards = rng.sample(DECK, 7)
        cards[6] = cards[0]
        record, csv_row = postflop_decision(rng, cards, "Turn")
        dealt, undealt, impossible = pr.dealt_and_undealt("postflop", csv_row)
        self.assertIn(cards[0], dealt)
        self.assertEqual(undealt, set())
        self.assertTrue(impossible)
        message = pb.user_message({"key": "x", "prompt": record["instruction"], "moves": ["Check", "Bet 3"]})
        self.assertEqual(pr.check_cards(message, "postflop", csv_row, "x"), (6, True))

    def test_no_row_field_carries_a_shared_card(self):
        with tempfile.TemporaryDirectory() as name:
            rows, _ = made_up_rows(name)
            for row in rows:
                self.assertEqual(sorted(row), sorted(pb.ROW_FIELDS))
                self.assertEqual(sorted(row["source"]), ["moves_file_row", "prompt_file_row"])


class DropTests(unittest.TestCase):
    def test_prompts_with_two_gold_answers_are_dropped_whole(self):
        with tempfile.TemporaryDirectory() as name:
            made_up_files(name)
            prompts, rows = pr.read_kind(name, "preflop")
            records = pr.paired_records("preflop", prompts, rows)
            kept, dropped = pr.drop_conflicting(records)
            self.assertEqual(dropped, {"rows": 4, "prompts": 2})
            answers = {}
            for record in kept:
                answers.setdefault(record["prompt"], set()).add(record["output"])
            self.assertTrue(all(len(found) == 1 for found in answers.values()))
            self.assertEqual(len(kept), len(records) - 4)

    def test_identical_prompts_with_one_answer_stay(self):
        records = [{"prompt": "p", "output": "fold"}, {"prompt": "p", "output": "Fold"}, {"prompt": "q", "output": "call"}]
        kept, dropped = pr.drop_conflicting(records)
        self.assertEqual((len(kept), dropped), (3, {"rows": 0, "prompts": 0}))


class DrawTests(unittest.TestCase):
    def records(self, kind, n, prompt_of=lambda i: None):
        return [{"kind": kind, "prompt_row": i, "file_row": i, "prompt": prompt_of(i) or f"{kind} {i}", "output": "fold",
                 "moves": ["fold"], "gold_index": 0} for i in range(n)]

    def test_the_draw_takes_each_part_s_rows_without_overlap(self):
        records = {"preflop": self.records("preflop", 30), "postflop": self.records("postflop", 200)}
        parts, skipped = pr.draw(records, seed=3407, sizes=SMALL_SIZES)
        for part in pb.PARTS:
            found = Counter(r["kind"] for r in parts[part])
            self.assertEqual(dict(found), SMALL_SIZES[part])
        ids = [(r["kind"], r["prompt_row"]) for part in pb.PARTS for r in parts[part]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(skipped, {"preflop": 0, "postflop": 0})
        again, _ = pr.draw(records, seed=3407, sizes=SMALL_SIZES)
        self.assertEqual(parts, again)
        other, _ = pr.draw(records, seed=3408, sizes=SMALL_SIZES)
        self.assertNotEqual(parts, other)

    def test_a_validation_row_whose_prompt_was_trained_on_is_skipped_and_counted(self):
        # Every post-flop prompt appears four times, so validation rows often repeat a training prompt.
        records = {"preflop": self.records("preflop", 30),
                   "postflop": self.records("postflop", 400, prompt_of=lambda i: f"post {i % 100}")}
        parts, skipped = pr.draw(records, seed=3407, sizes=SMALL_SIZES)
        trained = {r["prompt"] for part in ("train", "trial") for r in parts[part]}
        self.assertFalse(any(r["prompt"] in trained for r in parts["validation"]))
        self.assertGreater(skipped["postflop"], 0)
        self.assertEqual(Counter(r["kind"] for r in parts["validation"])["postflop"], 18)

    def test_too_few_rows_left_stops_the_draw(self):
        records = {"preflop": self.records("preflop", 7), "postflop": self.records("postflop", 200)}
        with self.assertRaisesRegex(ValueError, "validation rows left"):
            pr.draw(records, seed=3407, sizes=SMALL_SIZES)

    def test_the_plan_s_draw(self):
        self.assertEqual(pb.PART_SIZES["train"], {"preflop": 500, "postflop": 4940})
        self.assertEqual(sum(pb.PART_SIZES["train"].values()), 5440)
        self.assertEqual(sum(pb.PART_SIZES["train"].values()) / pb.ROWS_PER_STEP, pb.STEPS)
        self.assertEqual(pb.PART_SIZES["validation"], {"preflop": 300, "postflop": 3000})
        self.assertEqual(sum(pb.PART_SIZES["trial"].values()), 200)
        self.assertEqual(pb.DRAW_SEED, 3407)

    def test_the_made_up_build_draws_mixes_parts_and_writes_a_fingerprint(self):
        with tempfile.TemporaryDirectory() as name:
            rows, summary = made_up_rows(name)
            self.assertEqual(summary["rows by part and phase"], SMALL_SIZES)
            self.assertEqual(summary["dropped: prompts with two or more gold answers"]["preflop"], {"rows": 4, "prompts": 2})
            self.assertEqual([r["part"] for r in rows], sorted((r["part"] for r in rows), key=pb.PARTS.index))
            validation = [r for r in rows if r["part"] == "validation"]
            self.assertNotEqual([r["phase"] for r in validation], sorted(r["phase"] for r in validation))
            sha = pr.write_rows(rows, Path(name) / "rows.jsonl")
            self.assertEqual(len(sha), 64)
            self.assertEqual(pb.read_rows(Path(name) / "rows.jsonl"), rows)
            pb.check_rows(rows, SMALL_SIZES)


@unittest.skipUnless(os.environ.get("POKERBENCH_DIR") and os.environ.get("POKERBENCH_ROWS"),
                     "set POKERBENCH_DIR and POKERBENCH_ROWS to check the real rows file")
class RealDataTests(unittest.TestCase):
    """The real rows file against the real moves files: no training or validation prompt holds a
    card not yet dealt, the parts hold the plan's rows, and the 202 conflicting rows are gone."""

    @classmethod
    def setUpClass(cls):
        cls.folder = Path(os.environ["POKERBENCH_DIR"])
        cls.rows = pb.read_rows(os.environ["POKERBENCH_ROWS"])
        cls.csv = {kind: pr.read_kind(cls.folder, kind)[1] for kind in pb.PHASES}

    def test_no_training_or_validation_prompt_holds_a_card_not_yet_dealt(self):
        checked = Counter()
        for row in self.rows:
            csv_row = self.csv[row["phase"]][row["source"]["moves_file_row"]]
            dealt, undealt, _ = pr.dealt_and_undealt(row["phase"], csv_row)
            shown = set(pr.cards_in(pb.user_message(row)))
            self.assertFalse(shown & undealt, row["key"])
            self.assertEqual(shown, dealt, row["key"])
            self.assertEqual([pb.move_text(m) for m in row["moves"]],
                             [pb.move_text(str(m)) for m in ast.literal_eval(csv_row["available_moves"])])
            self.assertTrue(pb.same_move(row["moves"][row["gold_index"]], csv_row["correct_decision"]))
            checked[row["part"]] += 1
        self.assertEqual(checked, {"train": 5440, "trial": 200, "validation": 3300})

    def test_the_parts_hold_the_plan_s_rows(self):
        self.assertEqual(pb.check_rows(self.rows), {part: dict(pb.PART_SIZES[part]) for part in pb.PARTS})

    def test_the_202_rows_with_two_gold_answers_are_gone(self):
        prompts = json.loads((self.folder / f"{pr.STEMS['preflop']}_prompt_and_label.json").read_text())
        answers = {}
        for record in prompts:
            answers.setdefault(record["instruction"], set()).add(pb.parse_move(record["output"])[:2])
        conflicting = {prompt for prompt, found in answers.items() if len(found) > 1}
        self.assertEqual(len(conflicting), 101)
        self.assertEqual(sum(record["instruction"] in conflicting for record in prompts), 202)
        self.assertFalse(any(row["prompt"] in conflicting for row in self.rows))


if __name__ == "__main__":
    unittest.main()
