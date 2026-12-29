"""Tests for tools/data_step_check.py, on made-up rows only. They use the standard library alone.

Each test damages a copy of good data in one way that a careless or overcautious step could, and
checks that the damage is named."""

import contextlib
import copy
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

import data_step_check as dc  # noqa: E402

OPTIONS = ["try_for_first_down", "field_goal"]


def table(n=6):
    return [{"id": f"r{i}", "text": f"row {i}", "label": i % 2} for i in range(n)]


def compare(before, after, declared=None):
    found = dc.differences(dc.snapshot(before, ["id"]), dc.snapshot(after, ["id"]))
    return dc.unexplained(found, declared)


class CompareTests(unittest.TestCase):
    def test_the_same_rows_pass(self):
        self.assertEqual(compare(table(), table()), [])

    def test_a_dropped_row_fails(self):
        problems = compare(table(), table()[:-1])
        self.assertIn("1 rows removed, 0 declared: r5", problems[0])

    def test_a_dropped_row_replaced_by_another_fails_though_the_count_is_equal(self):
        after = table()[:-1] + [{"id": "new", "text": "x", "label": 0}]
        problems = " ".join(compare(table(), after))
        self.assertIn("1 rows removed", problems)
        self.assertIn("1 rows added", problems)

    def test_an_edited_value_fails_and_names_the_field(self):
        after = table()
        after[2]["label"] = 1
        problems = compare(table(), after)
        self.assertEqual(problems[0], "field 'label' changed on 1 rows, 0 declared: r2")

    def test_a_field_removed_or_retyped_counts_as_a_change(self):
        after = table()
        del after[0]["text"]
        after[1]["label"] = "1"
        self.assertEqual(sum("declared: r" in p for p in compare(table(), after)), 2)

    def test_a_new_order_fails(self):
        self.assertIn("order changed", compare(table(), table()[::-1])[0])
        self.assertEqual(compare(table(), table()[::-1], {"reason": "shuffle", "reordered": True}), [])

    def test_a_repeated_id_stops_the_check(self):
        with self.assertRaisesRegex(ValueError, "more than once: r0"):
            dc.snapshot(table() + table()[:1], ["id"])

    def test_a_row_without_an_id_stops_the_check(self):
        with self.assertRaisesRegex(ValueError, "no id"):
            dc.snapshot([{"text": "x"}], ["id"])


class DeclarationTests(unittest.TestCase):
    def test_a_declared_removal_passes_only_with_the_right_rows(self):
        declared = {"reason": "two answers", "removed": 1, "removed_ids_sha256": dc.digest(["r5"])}
        self.assertEqual(compare(table(), table()[:-1], declared), [])
        self.assertIn("IDs hash to", compare(table(), table()[1:], declared)[0])

    def test_a_count_without_the_ids_hash_fails(self):
        problems = compare(table(), table()[:-1], {"reason": "two answers", "removed": 1})
        self.assertEqual(len(problems), 1)
        self.assertIn(dc.digest(["r5"]), problems[0])

    def test_a_declared_edit_passes_only_on_the_right_rows(self):
        right, wrong = table(), table()
        right[0]["label"], wrong[3]["label"] = 9, 9
        declared = {"reason": "fix r0", "changed": {"label": 1}, "changed_ids_sha256": {"label": dc.digest(["r0"])}}
        self.assertEqual(compare(table(), right, declared), [])
        self.assertIn("changed hash to", compare(table(), wrong, declared)[0])

    def test_a_declared_change_that_did_not_happen_fails(self):
        self.assertEqual(len(compare(table(), table(), {"reason": "fix", "changed": {"label": 2}})), 1)
        self.assertEqual(len(compare(table(), table(), {"reason": "fix", "removed": 2})), 1)

    def test_a_change_needs_a_reason_and_known_keys(self):
        with self.assertRaisesRegex(ValueError, "no reason"):
            compare(table(), table()[:-1], {"removed": 1, "reason": " "})
        with self.assertRaisesRegex(ValueError, "unknown keys"):
            compare(table(), table()[:-1], {"reason": "x", "remove": 1})


def football_rows():
    out = []
    for i in range(6):
        out.append({"play_key": f"g{i // 2}:{i}", "game_id": f"g{i // 2}", "split": "train" if i < 2 else "heldout",
                    "trial": i in (2, 3), "state": f"Game situation: {i}\n\nEstimates: {i}%", "gold": OPTIONS[i % 2],
                    "options": [{"name": a, "description": a} for a in OPTIONS], "train_order": OPTIONS})
    return out


def football_predictions(rows):
    return [{"play_key": r["play_key"], "order": order, "probs": dict.fromkeys(OPTIONS, 0.5)}
            for r in rows for order in (OPTIONS, OPTIONS[::-1])]


class ConditionATests(unittest.TestCase):
    def setUp(self):
        self.b = football_rows()
        self.a = [dict(r, state=r["state"].split("\n\n")[0]) for r in self.b]

    def check(self):
        return dc.check_condition_a(self.b, self.a, "x", "x")

    def test_the_good_file_passes(self):
        self.assertEqual(self.check(), [])

    def test_each_kind_of_damage_fails(self):
        for damage in (lambda a: a.pop(), lambda a: a[1].update(gold=OPTIONS[0]),
                       lambda a: a[1].update(split="heldout"),
                       lambda a: a[1].update(state="Game situation: 9"), lambda a: a.reverse()):
            self.setUp()
            damage(self.a)
            self.assertTrue(self.check())

    def test_another_fingerprint_fails(self):
        self.assertIn("SHA-256", dc.check_condition_a(self.b, self.a, "y", "x")[0])


class PredictionTests(unittest.TestCase):
    def setUp(self):
        self.rows = football_rows()
        self.held = football_predictions([r for r in self.rows if r["split"] == "heldout"])

    def test_every_held_out_play_with_or_without_training_plays_passes(self):
        self.assertEqual(dc.check_predictions(self.held, self.rows), ([], "every held-out play"))
        self.assertEqual(dc.check_predictions(football_predictions(self.rows), self.rows)[0], [])

    def test_the_trial_s_plays_pass(self):
        some = football_predictions([r for r in self.rows if r["trial"]])
        self.assertEqual(dc.check_predictions(some, self.rows), ([], "every trial play"))

    def test_a_missing_play_fails(self):
        self.assertIn("1 missing (g2:5)", dc.check_predictions(self.held[:-2], self.rows)[0][0])

    def test_a_play_that_lost_one_of_its_orders_fails(self):
        self.assertIn("lack some of their orders: g2:5", dc.check_predictions(self.held[:-1], self.rows)[0][0])
        one_each = self.held[::2]
        self.assertEqual(dc.check_predictions(one_each, self.rows)[0], [])

    def test_a_repeated_prediction_or_other_choices_fail(self):
        self.assertIn("more than once", " ".join(dc.check_predictions(self.held + self.held[:1], self.rows)[0]))
        self.held[0]["probs"] = {"punt": 1.0}
        self.assertIn("other choices", dc.check_predictions(self.held, self.rows)[0][0])

    def test_no_prediction_fails_and_no_rows_file_is_not_a_pass(self):
        self.assertTrue(dc.check_predictions([], self.rows)[0])
        self.assertIsNone(dc.check_predictions(self.held, football=None))


SIZES = {"train": {"preflop": 2, "postflop": 2}, "validation": {"preflop": 1, "postflop": 1}}


def poker_data():
    """Six prompts of each kind. Pre-flop prompts 4 and 5 are one prompt with two answers."""
    prompts = {kind: [{"instruction": f"{kind} {i}", "output": "raise 3" if i % 2 else "call"} for i in range(6)]
               for kind in ("preflop", "postflop")}
    prompts["preflop"][5]["instruction"] = prompts["preflop"][4]["instruction"]
    rows = []
    for kind in prompts:
        for i, part in enumerate(("train", "train", "validation")):
            rows.append({"key": f"{kind}-{i:06d}", "part": part, "phase": kind, "prompt": f"{kind} {i}",
                         "moves": ["Fold", "Call", "3.0bb"], "gold_index": 1 + i % 2,
                         "source": {"prompt_file_row": i}})
    return rows, prompts


class PokerTests(unittest.TestCase):
    def check(self, rows, prompts, sha="x"):
        return dc.check_poker_rows(rows, prompts, sha, expected_sha256="x", sizes=SIZES,
                                   conflicts={"rows": 2, "prompts": 1}, totals={"preflop": 6, "postflop": 6})

    def test_the_good_file_passes(self):
        self.assertEqual(self.check(*poker_data()), [])

    def test_a_swapped_answer_or_edited_prompt_fails(self):
        rows, prompts = poker_data()
        rows[0]["gold_index"] = 0
        rows[1]["prompt"] += " "
        problems = " ".join(self.check(rows, prompts))
        self.assertIn("another gold answer than their source record: preflop-000000", problems)
        self.assertIn("another prompt than their source record: preflop-000001", problems)

    def test_a_dropped_row_or_source_record_fails(self):
        rows, prompts = poker_data()
        self.assertIn("rows by part and phase", self.check(rows[1:], prompts)[0])
        prompts["postflop"].pop()
        self.assertIn("prompt records", self.check(rows, prompts)[0])

    def test_a_row_with_two_answers_in_the_source_fails(self):
        rows, prompts = poker_data()
        rows[0].update(key="preflop-000004", prompt="preflop 4", gold_index=1, source={"prompt_file_row": 4})
        self.assertIn("carry a prompt with two answers", " ".join(self.check(rows, prompts)))

    def test_poker_predictions(self):
        rows, _ = poker_data()
        good = [{"key": r["key"], "moves": ["Fold", "Call", "Raise 3.0"], "gold_index": r["gold_index"]}
                for r in rows if r["part"] == "validation"]
        self.assertEqual(dc.check_predictions(good, poker=rows), ([], "every validation decision"))
        self.assertIn("1 missing", dc.check_predictions(good[:1], poker=rows)[0][0])
        bad = copy.deepcopy(good)
        bad[0]["gold_index"] = 0
        self.assertIn("other choices or answers", dc.check_predictions(bad, poker=rows)[0][0])


class CommandTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def write(self, name, rows):
        path = self.folder / name
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return str(path)

    def run_main(self, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            status = dc.main(list(argv))
        return status, out.getvalue()

    def test_an_edit_in_place_is_caught_against_the_snapshot(self):
        data, snap = self.write("d.jsonl", table()), str(self.folder / "before.json")
        self.assertEqual(self.run_main("snapshot", data, "--key", "id", "--out", snap)[0], 0)
        self.assertEqual(self.run_main("compare", snap, data, "--key", "id")[0], 0)
        self.write("d.jsonl", table()[:-1])
        status, text = self.run_main("compare", snap, data, "--key", "id")
        self.assertEqual(status, 1)
        self.assertIn("6 before, 5 after", text)

    def test_a_snapshot_is_never_replaced_and_an_edited_one_is_refused(self):
        data, snap = self.write("d.jsonl", table()), self.folder / "before.json"
        self.run_main("snapshot", data, "--key", "id", "--out", str(snap))
        self.assertEqual(self.run_main("snapshot", data, "--key", "id", "--out", str(snap))[0], 1)
        saved = json.loads(snap.read_text())
        saved["ids"].pop()
        snap.write_text(json.dumps(saved))
        status, text = self.run_main("compare", str(snap), data, "--key", "id")
        self.assertEqual(status, 1)
        self.assertIn("does not match its own hashes", text)

    def test_csv_and_jsonl_files_are_read(self):
        path = self.folder / "d.csv"
        path.write_text("id,v\na,1\nb,2\n", encoding="utf-8")
        same = self.write("d.jsonl", [{"id": "a", "v": "1"}, {"id": "b", "v": "2"}])
        self.assertEqual(self.run_main("compare", str(path), same, "--key", "id")[0], 0)

    def test_a_repeated_field_name_is_refused(self):
        path = self.folder / "d.csv"
        path.write_text("id,v,v\na,1,2\n", encoding="utf-8")
        self.assertIn("repeats a field", self.run_main("compare", str(path), str(path), "--key", "id")[1])
        path = self.folder / "d.jsonl"
        path.write_text('{"id": "a", "v": 1, "v": 2}\n', encoding="utf-8")
        self.assertIn("repeats a field", self.run_main("compare", str(path), str(path), "--key", "id")[1])

    def test_every_predictions_file_is_checked_however_it_is_passed(self):
        rows = football_rows()
        b, good = self.write("b.jsonl", rows), self.write("p.jsonl", football_predictions(rows))
        short = self.write("short.jsonl", football_predictions(rows[:-1]))
        text = self.run_main("audit", "--rows-b", b, "--predictions", short, "--predictions", good)[1]
        self.assertIn("1 missing (g2:5)", text)

    def test_an_audit_with_nothing_given_does_not_look_clean(self):
        status, text = self.run_main("audit")
        self.assertEqual(status, 2)
        self.assertEqual(text.count("NOT CHECKED"), 4)
        self.assertNotIn("PASS", text)

    def test_an_audit_of_a_made_up_rows_file_fails_on_its_fingerprint(self):
        rows = football_rows()
        preds = self.write("p.jsonl", football_predictions(rows))
        status, text = self.run_main("audit", "--rows-b", self.write("b.jsonl", rows), "--predictions", preds)
        self.assertEqual(status, 1)
        self.assertIn("FAIL: Condition B's rows file", text)
        self.assertIn("every held-out play; fingerprint stated in no committed record", text)

    def test_the_fingerprints_are_the_notebooks(self):
        text = (ROOT / "decision_model/notebooks/decision_model_batch4_full.ipynb").read_text(encoding="utf-8")
        self.assertIn(dc.ROWS_A_SHA256, text)
        self.assertIn(dc.ROWS_B_SHA256, text)
        text = (ROOT / "decision_model/notebooks/decision_model_batch5_full_part3.ipynb").read_text(encoding="utf-8")
        self.assertIn(dc.POKER_ROWS_SHA256, text)


if __name__ == "__main__":
    unittest.main()
