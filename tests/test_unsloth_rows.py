"""Tests for turning our rows into Unsloth's rows. They use made-up plays and call no model.

    uvx --offline --with pandas --with numpy --with matplotlib python -I -m unittest discover -s tests
"""

import ast
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from decision_model import unsloth_rows as ur  # noqa: E402

DESCRIPTIONS = {
    "try_for_first_down": "Run or pass to gain the yards needed for a first down.",
    "field_goal": "Kick for three points.",
    "punt": "Kick the ball away to the other team.",
}


def play(key, split, names, gold, train_order, trial=False):
    return {
        "play_key": key,
        "game_id": "2025_01_AAA_BBB",
        "split": split,
        "trial": trial,
        "state": f"Made-up game state for {key}. Success chances: 0.55 and 0.80.",
        "options": [{"name": name, "description": DESCRIPTIONS[name]} for name in names],
        "gold": gold,
        "train_order": train_order,
    }


def made_up_rows():
    """Two training plays and three held-out plays; two of the held-out plays are trial plays."""
    return [
        play("A", "train", ["try_for_first_down", "field_goal", "punt"], "punt", ["punt", "try_for_first_down", "field_goal"]),
        play("B", "train", ["try_for_first_down", "punt"], "try_for_first_down", ["punt", "try_for_first_down"]),
        play("C", "heldout", ["try_for_first_down", "field_goal", "punt"], "field_goal", ["field_goal", "punt", "try_for_first_down"], trial=True),
        play("D", "heldout", ["try_for_first_down", "field_goal"], "try_for_first_down", ["field_goal", "try_for_first_down"]),
        play("E", "heldout", ["try_for_first_down", "punt"], "punt", ["try_for_first_down", "punt"], trial=True),
    ]


def criteria_order(unsloth_row):
    return list(unsloth_row["questions"][ur.QUESTION_NAME]["criteria"])


class UnslothRowTests(unittest.TestCase):
    def test_a_row_has_unsloths_three_fields(self):
        row = made_up_rows()[0]
        out = ur.unsloth_row(row, ["field_goal", "punt", "try_for_first_down"])
        self.assertEqual(set(out), {"state", "questions", "gold"})
        self.assertEqual(out["state"], row["state"])
        question = out["questions"]["action"]
        self.assertEqual(question["type"], "choice")
        self.assertEqual(question["instructions"], ur.QUESTION_INSTRUCTIONS)
        self.assertEqual(question["criteria"]["punt"], DESCRIPTIONS["punt"])
        self.assertEqual(out["gold"], {"action": "punt"})  # the option key, as the guide asks
        json.dumps(out)  # plain JSON, as build_dataset reads it

    def test_the_instructions_are_the_earlier_studys_opening_line(self):
        self.assertEqual(
            ur.QUESTION_INSTRUCTIONS,
            "You are a decision-support assistant for an NFL head coach. "
            "It is a fourth-down play. Choose exactly one action.",
        )
        draft = (
            ROOT.parent / "energy-efficient-ai-nfl-fourth-down-decisions" / "checkpoint7"
            / "nfl-fourth-down" / "football_prompt_draft_2026-11-07.txt"
        )
        if draft.is_file():  # the earlier study's template, when its folder sits beside this one
            base = draft.read_text(encoding="utf-8").split("=== BASE ===\n", 1)[1]
            self.assertEqual(base.split("\n", 1)[0], ur.QUESTION_INSTRUCTIONS)

    def test_training_rows_list_the_options_in_train_order(self):
        out = ur.training_rows(made_up_rows())
        self.assertEqual(len(out), 2)
        self.assertEqual(criteria_order(out[0]), ["punt", "try_for_first_down", "field_goal"])
        self.assertEqual(criteria_order(out[1]), ["punt", "try_for_first_down"])
        self.assertEqual([r["gold"]["action"] for r in out], ["punt", "try_for_first_down"])

    def test_held_out_rows_keep_the_fixed_order_once_per_play(self):
        out = ur.heldout_rows(made_up_rows())
        self.assertEqual(len(out), 3)
        self.assertEqual(criteria_order(out[0]), ["try_for_first_down", "field_goal", "punt"])
        self.assertEqual(criteria_order(out[1]), ["try_for_first_down", "field_goal"])

    def test_every_order_six_for_three_options_two_for_two(self):
        rows = made_up_rows()
        three, two = ur.every_order(rows[0]), ur.every_order(rows[1])
        self.assertEqual(len(three), 6)
        self.assertEqual(len({tuple(order) for order in three}), 6)
        for order in three:
            self.assertEqual(sorted(order), sorted(ur.OPTION_NAMES))
        self.assertEqual(two, [["try_for_first_down", "punt"], ["punt", "try_for_first_down"]])

    def test_full_scoring_covers_every_held_out_play_in_every_order(self):
        labels, out = ur.scoring_rows(made_up_rows(), trial_only=False)
        self.assertEqual(len(labels), 6 + 2 + 2)
        self.assertEqual(len(out), len(labels))
        self.assertEqual([l["play_key"] for l in labels].count("C"), 6)
        self.assertEqual([l["play_key"] for l in labels].count("D"), 2)
        for label, row in zip(labels, out):
            self.assertEqual(criteria_order(row), label["order"])  # the label names the order given
        orders_c = {tuple(l["order"]) for l in labels if l["play_key"] == "C"}
        self.assertEqual(len(orders_c), 6)
        self.assertEqual({r["gold"]["action"] for l, r in zip(labels, out) if l["play_key"] == "C"}, {"field_goal"})

    def test_trial_scoring_keeps_only_the_trial_plays(self):
        labels, out = ur.scoring_rows(made_up_rows(), trial_only=True)
        self.assertEqual({l["play_key"] for l in labels}, {"C", "E"})
        self.assertEqual(len(out), 6 + 2)

    def test_two_option_rows_offer_exactly_two_options(self):
        labels, out = ur.scoring_rows(made_up_rows(), trial_only=False)
        for label, row in zip(labels, out):
            if label["play_key"] in ("D", "E"):
                self.assertEqual(len(criteria_order(row)), 2)

    def test_training_never_includes_held_out_plays(self):
        rows = made_up_rows()
        states = {r["state"] for r in ur.training_rows(rows)}
        self.assertEqual(states, {rows[0]["state"], rows[1]["state"]})

    def test_counts(self):
        self.assertEqual(
            ur.counts(made_up_rows()),
            {"plays": 5, "train": 2, "heldout": 3, "trial": 2, "two_options": 3, "three_options": 2},
        )

    def test_read_rows_skips_blank_lines_and_names_a_bad_line(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rows.jsonl"
            path.write_text("\n".join(json.dumps(r) for r in made_up_rows()) + "\n\n")
            self.assertEqual(ur.read_rows(path), made_up_rows())
            path.write_text(json.dumps(made_up_rows()[0]) + "\n{not json\n")
            with self.assertRaisesRegex(ValueError, "line 2"):
                ur.read_rows(path)


class RowCheckTests(unittest.TestCase):
    def broken(self, change, index=0):
        rows = made_up_rows()
        change(rows[index])
        return rows

    def assert_refused(self, rows, message):
        with self.assertRaisesRegex(ValueError, message):
            ur.check_rows(rows)

    def test_gold_must_be_an_offered_option(self):
        self.assert_refused(self.broken(lambda r: r.update(gold="field_goal"), 1), "gold")

    def test_train_order_must_be_an_order_of_the_options(self):
        self.assert_refused(self.broken(lambda r: r.update(train_order=["punt", "field_goal"])), "train_order")

    def test_unknown_option_names_are_refused(self):
        def rename(row):
            row["options"][0]["name"] = "kneel"

        self.assert_refused(self.broken(rename), "unknown options")

    def test_one_or_four_options_are_refused(self):
        self.assert_refused(self.broken(lambda r: r.update(options=r["options"][:1])), "2 or 3 options")
        self.assert_refused(self.broken(lambda r: r.update(options=r["options"] + r["options"][:1])), "2 or 3 options")

    def test_a_play_may_appear_once(self):
        rows = made_up_rows()
        rows.append(copy.deepcopy(rows[0]))
        self.assert_refused(rows, "appears twice")

    def test_2026_plays_are_refused(self):
        self.assert_refused(self.broken(lambda r: r.update(game_id="2026_01_AAA_BBB")), "2026")

    def test_trial_plays_must_be_held_out(self):
        self.assert_refused(self.broken(lambda r: r.update(trial=True)), "held-out")

    def test_split_and_fields_and_descriptions(self):
        self.assert_refused(self.broken(lambda r: r.update(split="test")), "split")
        self.assert_refused(self.broken(lambda r: r.pop("train_order")), "train_order")

        def blank(row):
            row["options"][1]["description"] = " "

        self.assert_refused(self.broken(blank), "description")

    def test_unsloth_row_refuses_an_order_of_other_options(self):
        with self.assertRaisesRegex(ValueError, "not an order"):
            ur.unsloth_row(made_up_rows()[1], ["punt", "field_goal"])


class StandardLibraryOnlyTests(unittest.TestCase):
    def test_the_module_imports_only_the_standard_library(self):
        tree = ast.parse((ROOT / "decision_model" / "unsloth_rows.py").read_text())
        names = {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
        names |= {node.module.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module}
        self.assertTrue(names <= set(sys.stdlib_module_names), names - set(sys.stdlib_module_names))


if __name__ == "__main__":
    unittest.main()
