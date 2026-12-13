"""Turn our rows into the rows Unsloth's decision model reads.

Our rows file holds one JSON object per play: "play_key", "game_id", "split" ("train" or
"heldout"), "trial", "state" (plain text), "options" (a list of {"name", "description"} in a fixed
order), "gold" (one option name) and "train_order" (the option names in a seeded random order).

Unsloth's FastDecisionModel.build_dataset reads rows with three fields:

    {"state": "...",
     "questions": {"action": {"type": "choice", "instructions": "...",
                              "criteria": {"punt": "description", ...}}},
     "gold": {"action": "punt"}}

This module calls no model and imports only the standard library, so the Colab notebooks carry
it word for word. decision_model/UNSLOTH_NOTES.md records where Unsloth's source says what.

Note: Unsloth sorts a choice question's options by name before it writes the prompt, so the order
of "criteria" below does not reach the model at the pinned commit. The notebooks record the
order the model saw beside the order asked for, and count how many distinct prompts each play
produced.
"""

import itertools
import json

OPTION_NAMES = ("try_for_first_down", "field_goal", "punt")
QUESTION_NAME = "action"
# The opening line of the earlier study's prompts (football_prompt_draft_2026-11-07.txt, which its
# cases/build_cases.py reads, at commit aab8729), so the trained model reads the same words as the
# language models did in Condition B.
QUESTION_INSTRUCTIONS = (
    "You are a decision-support assistant for an NFL head coach. "
    "It is a fourth-down play. Choose exactly one action."
)
SPLITS = ("train", "heldout")


def read_rows(path):
    """Every row of a JSON Lines file, in file order."""
    rows = []
    with open(path, encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise ValueError(f"line {number} is not JSON: {error}") from None
    return rows


def option_names(row):
    """The row's option names, in its fixed order."""
    return [option["name"] for option in row["options"]]


def check_row(row):
    """Raise ValueError naming the play when a row breaks the format."""
    key = row.get("play_key", "<no play_key>")
    for field in ("play_key", "game_id", "split", "trial", "state", "options", "gold", "train_order"):
        if field not in row:
            raise ValueError(f"{key}: has no {field!r}")
    if str(row["game_id"]).startswith("2026"):
        raise ValueError(f"{key}: a 2026 play; the 2026 plays are the held-out test set and stay unused")
    if row["split"] not in SPLITS:
        raise ValueError(f"{key}: split must be one of {SPLITS}, not {row['split']!r}")
    if not isinstance(row["trial"], bool):
        raise ValueError(f"{key}: trial must be true or false")
    if row["trial"] and row["split"] != "heldout":
        raise ValueError(f"{key}: only held-out plays may be trial plays")
    if not isinstance(row["state"], str) or not row["state"].strip():
        raise ValueError(f"{key}: state must be non-empty text")
    names = [option.get("name") for option in row["options"]]
    if not 2 <= len(names) <= 3:
        raise ValueError(f"{key}: needs 2 or 3 options, has {len(names)}")
    if len(set(names)) != len(names):
        raise ValueError(f"{key}: repeats an option")
    unknown = [name for name in names if name not in OPTION_NAMES]
    if unknown:
        raise ValueError(f"{key}: unknown options {unknown}")
    for option in row["options"]:
        if not isinstance(option.get("description"), str) or not option["description"].strip():
            raise ValueError(f"{key}: option {option.get('name')!r} has no description")
    if row["gold"] not in names:
        raise ValueError(f"{key}: gold {row['gold']!r} is not one of its options")
    if sorted(row["train_order"]) != sorted(names):
        raise ValueError(f"{key}: train_order is not an order of its options")


def check_rows(rows):
    """Check every row and that no play appears twice."""
    seen = set()
    for row in rows:
        check_row(row)
        if row["play_key"] in seen:
            raise ValueError(f"{row['play_key']}: appears twice")
        seen.add(row["play_key"])


def unsloth_row(row, order):
    """One Unsloth row for a play, listing its options in the given order."""
    descriptions = {option["name"]: option["description"] for option in row["options"]}
    if sorted(order) != sorted(descriptions):
        raise ValueError(f"{row['play_key']}: {list(order)} is not an order of its options")
    return {
        "state": row["state"],
        "questions": {
            QUESTION_NAME: {
                "type": "choice",
                "instructions": QUESTION_INSTRUCTIONS,
                "criteria": {name: descriptions[name] for name in order},
            }
        },
        "gold": {QUESTION_NAME: row["gold"]},
    }


def every_order(row):
    """Every order of the row's options: 6 for three options, 2 for two."""
    return [list(order) for order in itertools.permutations(option_names(row))]


def training_rows(rows):
    """One Unsloth row per training play, with its options in train_order."""
    check_rows(rows)
    return [unsloth_row(row, row["train_order"]) for row in rows if row["split"] == "train"]


def heldout_rows(rows):
    """One Unsloth row per held-out play, with its options in their fixed order.

    These rows serve Unsloth's held-out evaluation and calibration."""
    check_rows(rows)
    return [unsloth_row(row, option_names(row)) for row in rows if row["split"] == "heldout"]


def scoring_rows(rows, trial_only):
    """The held-out plays to score, each in every order of its options.

    trial_only keeps the trial plays alone. Returns (labels, unsloth_rows), where labels[i]
    is {"play_key", "order"} for unsloth_rows[i]."""
    check_rows(rows)
    labels, out = [], []
    for row in rows:
        if row["split"] != "heldout" or (trial_only and not row["trial"]):
            continue
        for order in every_order(row):
            labels.append({"play_key": row["play_key"], "order": order})
            out.append(unsloth_row(row, order))
    return labels, out


def counts(rows):
    """How many plays fall in each group."""
    return {
        "plays": len(rows),
        "train": sum(row["split"] == "train" for row in rows),
        "heldout": sum(row["split"] == "heldout" for row in rows),
        "trial": sum(bool(row["trial"]) for row in rows),
        "two_options": sum(len(row["options"]) == 2 for row in rows),
        "three_options": sum(len(row["options"]) == 3 for row in rows),
    }
