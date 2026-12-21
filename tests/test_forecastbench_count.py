"""Tests of tools/forecastbench_count.py on made-up files. No network, no real data.

    uvx --offline --with pandas --with numpy --with matplotlib python -I -m unittest discover -s tests

The most important ones prove that the answer of a question outside the practice set
cannot be read.
"""

import ast
import hashlib
import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("forecastbench_count", ROOT / "tools" / "forecastbench_count.py")
fb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fb)

POISON = 77.25   # stands for an answer that nothing may read


def question(i, decided, close, source="manifold", price="0.4", text=None, url=None):
    return {"id": i, "source": source, "question": text or f"Will thing {i} happen?", "background": "",
            "url": url or f"https://example.org/{i}", "freeze_datetime": decided + "T00:00:00+00:00",
            "freeze_datetime_value": price, "market_info_close_datetime": close + "T00:00:00+00:00"}


def answer(i, day, value, source="manifold", resolved=True):
    return {"id": i, "source": source, "resolution_date": day, "resolved_to": value, "resolved": resolved}


def write_data(folder, question_sets, resolution_sets):
    """Made-up ForecastBench files with a MANIFEST.txt."""
    folder = Path(folder)
    rows = ["file name | bytes | SHA-256"]
    for sub, sets, field in (("question_sets", question_sets, "questions"),
                             ("resolution_sets", resolution_sets, "resolutions")):
        (folder / sub).mkdir(parents=True, exist_ok=True)
        for name, content in sets.items():
            raw = json.dumps({"forecast_due_date": name[:10], "question_set": name, field: content}).encode()
            (folder / sub / name).write_bytes(raw)
            rows.append(f"{sub}/{name} | {len(raw)} | {hashlib.sha256(raw).hexdigest()}")
    (folder / "MANIFEST.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return folder


QUESTION_SETS = {
    "2025-03-02-llm.json": [
        question("yes", "2025-02-20", "2025-12-31"),
        question("no", "2025-02-20", "2025-12-31"),
        question("late", "2025-02-20", "2026-02-20"),       # entered, but answered in April
        question("open", "2025-02-20", "2026-02-20"),       # entered, never answered
        question("both", "2025-02-20", "2026-02-20"),       # answered by February, priced again in March
        question("part", "2025-02-20", "2025-12-31"),       # resolved to a share, not a yes or no
        question("sameday", "2025-02-20", "2025-12-31"),    # answered on the day of its price
        question("longclose", "2025-02-20", "2026-06-30"),  # answered early, but listed to close later
        dict(question("x", "2025-02-20", "2025-12-31"), id=["yes", "no"]),
        question("fredseries", "2025-02-20", "2025-12-31", source="fred")],
    "2026-03-15-llm.json": [
        question("new", "2026-03-05", "2026-06-30"),
        question("newer", "2026-03-05", "2027-06-30"),      # listed to close after January 2027
        question("both", "2026-03-05", "2026-06-30"),
        question("late", "2026-03-05", "2026-06-30")]}
RESOLUTION_SETS = {
    "2025-03-02_resolution_set.json": [
        answer("yes", "2025-05-01", 1.0), answer("no", "2025-06-01", 0.0), answer("late", "2026-04-02", POISON),
        answer("open", "2026-12-19", POISON, resolved=False), answer("both", "2026-02-10", 1.0),
        answer("part", "2025-05-01", 0.3), answer("sameday", "2025-02-20", POISON),
        answer("longclose", "2025-05-01", POISON),
        dict(answer("x", "2025-05-01", POISON), id=["yes", "no"], direction=[1, -1]),
        answer("fredseries", "2025-05-01", POISON, source="fred")],
    "2026-03-15_resolution_set.json": [
        answer("new", "2026-05-05", POISON), answer("newer", "2026-05-05", POISON),
        answer("yes", "2025-05-01", 1.0)]}


def k(i):
    return ("manifold", i)


class WithData(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.data = write_data(self._tmp.name, QUESTION_SETS, RESOLUTION_SETS)


class TestTheSeal(WithData):
    def test_practice_answers_can_be_read(self):
        a = fb.PracticeAnswers(self.data)
        self.assertEqual((a.value(k("yes")), a.value(k("no")), a.value(k("both"))), (1, 0, 1))
        self.assertEqual(a.usable(), {k("yes"), k("no"), k("both")})

    def test_any_other_answer_raises(self):
        a = fb.PracticeAnswers(self.data)
        for i in ("new", "newer", "late", "open", "sameday", "longclose", "no such question"):
            with self.subTest(question=i), self.assertRaises(fb.SealedAnswer):
                a.value(k(i))
        with self.assertRaises(fb.SealedAnswer):
            a.value(("fred", "fredseries"))

    def test_an_answer_that_is_neither_yes_nor_no_is_not_given_out(self):
        a = fb.PracticeAnswers(self.data)
        self.assertEqual(a.not_yes_or_no, {k("part")})
        with self.assertRaises(KeyError):
            a.value(k("part"))

    def test_no_other_answer_is_held_anywhere(self):
        rows = list(fb._resolution_rows(self.data))
        self.assertTrue(rows)
        self.assertFalse([r for r in rows if "resolved_to" in r])
        a = fb.PracticeAnswers(self.data)
        read = [r for r in fb._resolution_rows(self.data, with_practice_answers=True) if "resolved_to" in r]
        self.assertEqual({(r["source"], r["id"]) for r in read}, a.admitted)
        self.assertNotIn(str(POISON), repr(vars(a)) + repr(fb.read_answer_dates(self.data)))
        self.assertEqual(set(a._value) | a.not_yes_or_no, a.admitted)

    def test_a_caller_cannot_widen_the_set(self):
        with self.assertRaises(TypeError):
            fb.PracticeAnswers(self.data, [k("new")])
        rows = fb._resolution_rows(self.data, {k("new")})      # a set in place of the flag
        self.assertNotIn(POISON, [r.get("resolved_to") for r in rows])

    def test_only_the_guarded_code_names_the_answer_field(self):
        for name in ("forecastbench_count.py", "forecastbench_practice_check.py"):
            tree = ast.parse((ROOT / "tools" / name).read_text(encoding="utf-8"))
            users = set()
            for top in tree.body:
                for node in ast.walk(top):
                    if isinstance(node, ast.Constant) and node.value == "resolved_to":
                        users.add(top.name)
            allowed = {"_resolution_rows", "PracticeAnswers"} if name == "forecastbench_count.py" else set()
            self.assertEqual(users, allowed, name)

    def test_the_printed_counts_hold_no_answer(self):
        out = io.StringIO()
        with redirect_stdout(out):
            fb.main([str(self.data)])
        self.assertNotIn(str(POISON), out.getvalue())
        self.assertNotIn("answered yes", out.getvalue())


class TestTheSets(WithData):
    def test_counts(self):
        c = fb.count(self.data)
        self.assertEqual(c["different questions"], 10)
        self.assertEqual(c["practice"]["entered"], 7)
        self.assertEqual(c["practice"]["usable"], 3)
        self.assertEqual(c["test, answers unread"]["entered so far"], 2)            # new, late
        self.assertEqual(c["test, answers unread"]["marked resolved so far"], 2)    # new, late
        self.assertEqual(c["usable in practice and also entered in the test set"], 0)

    def test_a_question_answered_by_february_is_in_practice_only(self):
        questions, dates = fb.read_questions(self.data), fb.read_answer_dates(self.data)
        self.assertGreater(questions[k("both")][-1]["decided"], fb.TEST_AFTER)
        self.assertNotIn(k("both"), fb.later_entered(questions, dates))
        self.assertIn(k("both"), fb.practice_by_dates(questions, dates))

    def test_the_first_price_counts(self):
        questions, dates = fb.read_questions(self.data), fb.read_answer_dates(self.data)
        self.assertEqual(fb.practice_entered(questions)[k("late")]["decided"], "2025-02-20")
        self.assertEqual(fb.later_entered(questions, dates)[k("late")]["decided"], "2026-03-05")

    def test_two_answer_dates_stop_the_run(self):
        sets = dict(RESOLUTION_SETS, **{"2025-04-01_resolution_set.json": [answer("yes", "2025-05-02", 1.0)]})
        with tempfile.TemporaryDirectory() as t, self.assertRaises(ValueError):
            fb.read_answer_dates(write_data(t, QUESTION_SETS, sets))

    def test_a_changed_file_stops_the_run(self):
        self.assertEqual(len(fb.check_manifest(self.data)), 4)
        path = self.data / "question_sets" / "2025-03-02-llm.json"
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaises(ValueError):
            fb.check_manifest(self.data)

    def test_a_file_missing_from_the_manifest_stops_the_run(self):
        (self.data / "question_sets" / "2026-09-09-llm.json").write_text('{"questions": []}', encoding="utf-8")
        with self.assertRaises(ValueError):
            fb.check_manifest(self.data)


class TestEvents(unittest.TestCase):
    def groups(self, *qs):
        merged = fb.merged_groups([dict(q, decided="", close="") for q in qs])
        return len(set(merged.values()))

    def test_thresholds_on_one_page_name_join(self):
        a = question("a", "2025-01-01", "2025-02-01", "polymarket", text="Will gold pass $3,000 by May?",
                     url="https://polymarket.com/market/will-gold-pass-3000-by-may")
        b = question("b", "2025-01-01", "2025-02-01", "polymarket", text="Will gold pass $4,000 by May?",
                     url="https://polymarket.com/market/will-gold-pass-4000-by-may")
        self.assertEqual(self.groups(a, b), 1)

    def test_rival_names_join_and_other_sources_do_not(self):
        a = question("a", "2025-01-01", "2025-02-01", text="Will Ann win the 2025 city mayor race?")
        b = question("b", "2025-01-01", "2025-02-01", text="Will Bob win the 2025 city mayor race?")
        c = question("c", "2025-01-01", "2025-02-01", "metaculus", text="Will Bob win the 2025 city mayor race?")
        self.assertEqual(self.groups(a, b), 1)
        self.assertEqual(self.groups(a, b, c), 2)

    def test_an_event_is_named_after_its_first_question_in_any_order(self):
        a = question("a", "2025-01-01", "2025-02-01", text="Will Ann win the 2025 city mayor race?")
        b = question("b", "2025-01-01", "2025-02-01", text="Will Bob win the 2025 city mayor race?")
        for qs in ([a, b], [b, a]):
            self.assertEqual(set(fb.merged_groups(qs).values()), {k("a")})


if __name__ == "__main__":
    unittest.main()
