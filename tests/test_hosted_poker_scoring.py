"""Tests for the hosted models' poker trial: the draw, the message, the reply's letter, the stop
rules, the resume, the key, and the scores. A fake OpenRouter answers every request, so no test
sends one.

    uvx --offline --with pandas --with numpy --with matplotlib --with torch python -I -m unittest discover -s tests
"""

import http.client
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from decision_model import hosted_poker_scoring as hp  # noqa: E402
from decision_model import poker_build as pb  # noqa: E402

FAKE_KEY = "sk-or-made-up-key-0123456789"


def make_row(i, phase="postflop", moves=("check", "bet 10", "bet 24"), gold=1, part="validation"):
    return {
        "key": f"{phase}-{i:06d}",
        "part": part,
        "phase": phase,
        "street": "preflop" if phase == "preflop" else "flop",
        "prompt": f"Made-up decision {i}. Your optimal action is:",
        "moves": list(moves),
        "gold_index": gold,
        "source": "made-up",
    }


def made_up_rows(preflop=3, postflop=30):
    rows = [make_row(i, "preflop", ("fold", "call", "3.0bb"), 2) for i in range(preflop)]
    rows += [make_row(i, "postflop") for i in range(postflop)]
    rows += [make_row(900 + i, "postflop", part="train") for i in range(5)]
    return rows


def reply(content="B", cost=0.0001, reasoning_tokens=0, provider="FakeHost", reasoning=None, status=200,
          prompt_tokens=300, completion_tokens=1):
    message = {"role": "assistant", "content": content}
    if reasoning is not None:
        message["reasoning"] = reasoning
    usage = {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
             "completion_tokens_details": {"reasoning_tokens": reasoning_tokens}}
    if cost is not None:
        usage["cost"] = cost
    return status, {"id": "gen-1", "provider": provider, "model": "made/up",
                    "choices": [{"message": message, "finish_reason": "stop"}], "usage": usage}


class FakeOpenRouter:
    """Answers each POST from a function of (model, request number for that model)."""

    def __init__(self, answer=None, generation=None):
        self.answer = answer or (lambda model, n, body: reply())
        self.generation = generation or (lambda url: (404, {"error": {"message": "none"}}))
        self.bodies, self.keys, self.count = [], [], {}
        self.lock = threading.Lock()

    def post(self, url, body, key):
        assert url == hp.CHAT_URL
        with self.lock:
            self.bodies.append(body)
            self.keys.append(key)
            n = self.count.get(body["model"], 0)
            self.count[body["model"]] = n + 1
        return self.answer(body["model"], n, body)

    def get(self, url, key):
        self.keys.append(key)
        return self.generation(url)


def run_trial(folder, sample, fake, phase="full", cap=hp.COST_CAP_USD, progress=True, workers=1, models=hp.RUN_ORDER):
    trial = hp.Trial(sample, folder, FAKE_KEY, post=fake.post, get=fake.get,
                     progress=Path(folder) / "PROGRESS.txt" if progress else None, cap=cap,
                     sleep=lambda s: None, clock=iter(range(10_000)).__next__, workers=workers, models=models)
    return trial, trial.run(phase)


class TestDraw(unittest.TestCase):
    def test_phase_counts_keep_the_shares(self):
        self.assertEqual(hp.phase_counts({"preflop": 300, "postflop": 3000}, 100), {"preflop": 9, "postflop": 91})
        self.assertEqual(hp.phase_counts({"preflop": 3, "postflop": 30}, 11), {"preflop": 1, "postflop": 10})
        with self.assertRaises(ValueError):
            hp.phase_counts({"preflop": 3, "postflop": 30}, 34)

    def test_draw_is_seeded_in_file_order_and_validation_only(self):
        rows = made_up_rows()
        first, again = hp.draw(rows, 11, 3407), hp.draw(rows, 11, 3407)
        self.assertEqual([r["key"] for r in first], [r["key"] for r in again])
        self.assertEqual(sum(r["phase"] == "preflop" for r in first), 1)
        self.assertTrue(all(r["part"] == "validation" for r in first))
        order = [r["key"] for r in rows]
        self.assertEqual([r["key"] for r in first], sorted((r["key"] for r in first), key=order.index))
        self.assertNotEqual([r["key"] for r in first], [r["key"] for r in hp.draw(rows, 11, 3408)])

    def test_sample_record_and_rows_round_trip(self):
        rows = made_up_rows()
        sample = hp.draw(rows, 11)
        info = hp.sample_record(rows, sample, "abc")
        self.assertEqual(info["drawn by phase"], {"preflop": 1, "postflop": 10})
        self.assertEqual(hp.sample_rows(rows, info), sample)
        with self.assertRaises(ValueError):
            hp.sample_rows(rows[:5], info)


class TestMessageAndReply(unittest.TestCase):
    def test_message_is_our_models_message_plus_one_line(self):
        row = make_row(1)
        message = hp.hosted_message(row)
        self.assertEqual(message, pb.user_message(row) + "\n" + hp.REPLY_LINE)
        self.assertIn("A. Check\nB. Bet 10\nC. Bet 24", message)

    def test_request_body_settings_and_no_key(self):
        body = hp.request_body("google/gemma-4-26b-a4b-it", "hello")
        self.assertEqual(body["temperature"], 0)
        self.assertEqual(body["max_tokens"], 10)
        self.assertEqual(body["reasoning"], {"enabled": False})
        self.assertEqual(body["messages"], [{"role": "user", "content": "hello"}])
        self.assertEqual(body["provider"]["max_price"], hp.MAX_PRICE["google/gemma-4-26b-a4b-it"])
        self.assertEqual(set(hp.MAX_PRICE), set(hp.MODELS))
        self.assertEqual(set(hp.RUN_ORDER), set(hp.MODELS))

    def test_parse_reply(self):
        cases = {"B": 1, "b": 1, " **C** ": 2, "(B)": 1, "B.": 1, "B. Bet 10": 1, "Answer: B": 1,
                 "The answer is C.": 2, "C (Bet 24)": 2, "B - Bet 10": 1, "B\nBet 10": 1, "A": 0,
                 "A call": None, "Bet": None, "D": None, "": None, "I pick B": None, "<think>": None}
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(hp.parse_reply(text, 3), expected)
        self.assertIsNone(hp.parse_reply(None, 3))
        self.assertIsNone(hp.parse_reply("B", 1))


class TestKey(unittest.TestCase):
    def test_environment_first_then_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env"
            path.write_text(f"OTHER=1\nexport {hp.KEY_VARIABLE}='from-file'\n", encoding="utf-8")
            self.assertEqual(hp.read_key({hp.KEY_VARIABLE: "from-env"}, path), "from-env")
            self.assertEqual(hp.read_key({}, path), "from-file")
            self.assertIsNone(hp.read_key({}, Path(tmp) / "missing"))
            self.assertIsNone(hp.read_key({}, None))

    def test_run_without_a_key_sends_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows_path = Path(tmp) / "rows.jsonl"
            rows = made_up_rows()
            rows_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            out = Path(tmp) / "out"
            out.mkdir()
            hp.write_json(out / hp.SAMPLE_NAME, hp.sample_record(rows, hp.draw(rows, 11), hp.sha256_file(rows_path)))
            original = hp.load_rows
            hp.load_rows = lambda path, sha: (rows, hp.sha256_file(path))  # the made-up rows skip the planned sizes
            saved = dict(hp.os.environ)
            hp.os.environ.pop(hp.KEY_VARIABLE, None)
            try:
                status = hp.main(["run", "--rows", str(rows_path), "--out", str(out), "--rows-sha256", ""])
            finally:
                hp.load_rows = original
                hp.os.environ.clear()
                hp.os.environ.update(saved)
            self.assertEqual(status, 2)
            self.assertFalse((out / hp.CALLS_NAME).exists())


class TestTrial(unittest.TestCase):
    def setUp(self):
        self.rows = made_up_rows()
        self.sample = hp.draw(self.rows, 11)
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def records(self):
        return hp.read_jsonl(self.folder / hp.CALLS_NAME)

    def test_full_run_records_every_call_and_never_the_key(self):
        fake = FakeOpenRouter()
        _, summary = run_trial(self.folder, self.sample, fake)
        records = self.records()
        self.assertEqual(len(records), 3 * 11)
        self.assertEqual({r["model"] for r in records}, set(hp.MODELS))
        self.assertTrue(all(r["chosen_index"] == 1 and r["provider"] == "FakeHost" for r in records))
        self.assertAlmostEqual(summary["spent_usd"], 33 * 0.0001)
        self.assertIsNone(summary["stopped everything"])
        # the check's 5 calls on every model come first, then the rest in RUN_ORDER
        order = [b["model"] for b in fake.bodies]
        self.assertEqual(order[:15], [m for m in hp.RUN_ORDER for _ in range(5)])
        self.assertEqual(order[15:], [m for m in hp.RUN_ORDER for _ in range(6)])
        self.assertTrue(all(k == FAKE_KEY for k in fake.keys))
        for path in self.folder.iterdir():
            self.assertNotIn(FAKE_KEY, path.read_text(encoding="utf-8"), path.name)
        progress = (self.folder / "PROGRESS.txt").read_text(encoding="utf-8").splitlines()
        self.assertIn("google/gemma-4-26b-a4b-it: 11/11 calls done, 0.00110 USD so far, 0 invalid replies so far",
                      progress)
        self.assertTrue(progress[-1].startswith("total: 0.00330 USD"))

    def test_check_phase_sends_five_per_model_and_resume_sends_no_decision_twice(self):
        fake = FakeOpenRouter()
        run_trial(self.folder, self.sample, fake, phase="check")
        self.assertEqual(len(self.records()), 15)
        run_trial(self.folder, self.sample, fake, phase="full")
        records = self.records()
        self.assertEqual(len(records), 33)
        pairs = [(r["model"], r["key"]) for r in records]
        self.assertEqual(len(pairs), len(set(pairs)))

    def test_reasoning_stops_that_model_only(self):
        def answer(model, n, body):
            if model == "qwen/qwen3.5-397b-a17b" and n == 2:
                return reply(reasoning_tokens=7)
            return reply()

        _, summary = run_trial(self.folder, self.sample, FakeOpenRouter(answer))
        counts = {m: sum(r["model"] == m for r in self.records()) for m in hp.MODELS}
        self.assertEqual(counts["qwen/qwen3.5-397b-a17b"], 3)
        self.assertEqual(counts["google/gemma-4-26b-a4b-it"], 11)
        self.assertEqual(counts["anthropic/claude-opus-5.5"], 11)
        self.assertIn("reasoning", summary["models"]["qwen/qwen3.5-397b-a17b"]["stopped"])

    def test_reasoning_text_alone_also_stops(self):
        def answer(model, n, body):
            return reply(reasoning="let me think") if model == "google/gemma-4-26b-a4b-it" else reply()

        run_trial(self.folder, self.sample, FakeOpenRouter(answer))
        self.assertEqual(sum(r["model"] == "google/gemma-4-26b-a4b-it" for r in self.records()), 1)

    def test_the_cap_is_never_passed(self):
        fake = FakeOpenRouter(lambda model, n, body: reply(cost=0.004))
        _, summary = run_trial(self.folder, self.sample, fake, cap=0.08)
        self.assertLessEqual(summary["spent_usd"], 0.08)
        self.assertIn("cap", summary["stopped everything"])
        # every model got its 5-call check before the cap stopped the rest
        self.assertTrue(all(sum(r["model"] == m for r in self.records()) >= 5 for m in hp.MODELS))

    def test_errors_in_a_row_stop_a_model_and_401_stops_everything(self):
        def answer(model, n, body):
            if model == "qwen/qwen3.5-397b-a17b":
                return 503, {"error": {"code": 503, "message": "busy"}}
            return reply()

        _, summary = run_trial(self.folder, self.sample, FakeOpenRouter(answer))
        qwen = [r for r in self.records() if r["model"] == "qwen/qwen3.5-397b-a17b"]
        self.assertEqual(len(qwen), hp.ERRORS_IN_A_ROW)
        self.assertIn("failed requests in a row", summary["models"]["qwen/qwen3.5-397b-a17b"]["stopped"])
        self.assertEqual(sum(r["model"] == "anthropic/claude-opus-5.5" for r in self.records()), 11)

        other = Path(self.tmp.name) / "second"
        other.mkdir()
        fake = FakeOpenRouter(lambda model, n, body: (401, {"error": {"code": 401, "message": "bad key"}}))
        _, summary = run_trial(other, self.sample, fake)
        self.assertEqual(len(fake.bodies), 1)
        self.assertIn("401", summary["stopped everything"])

    def test_failed_requests_of_an_earlier_run_do_not_count_against_this_one(self):
        refused = lambda model, n, body: (401, {"error": {"code": 401, "message": "User not found."}})  # noqa: E731
        for _ in range(hp.MAX_ERRORS - 1):
            run_trial(self.folder, self.sample, FakeOpenRouter(refused))
        self.assertEqual(len(self.records()), hp.MAX_ERRORS - 1)

        def answer(model, n, body):  # one failure per model in this run: 3 here, 12 across the runs
            return (500, {"error": {"code": 500, "message": "busy"}}) if n == 0 else reply()

        _, summary = run_trial(self.folder, self.sample, FakeOpenRouter(answer))
        self.assertIsNone(summary["stopped everything"])
        for model in hp.MODELS:
            self.assertEqual(summary["models"][model]["decisions answered"], 11)

    def test_a_model_refused_with_status_400_stays_stopped_on_resume(self):
        def answer(model, n, body):
            if model == "anthropic/claude-opus-5.5":
                return 400, {"error": {"code": 400, "message": "Reasoning is mandatory for this endpoint."}}
            return reply()

        run_trial(self.folder, self.sample, FakeOpenRouter(answer), phase="check")
        fake = FakeOpenRouter(answer)
        _, summary = run_trial(self.folder, self.sample, fake)
        self.assertNotIn("anthropic/claude-opus-5.5", [b["model"] for b in fake.bodies])
        self.assertIn("status 400", summary["models"]["anthropic/claude-opus-5.5"]["stopped"])
        self.assertEqual(summary["models"]["qwen/qwen3.5-397b-a17b"]["decisions answered"], 11)
        retry = hp.Trial(self.sample, self.folder, FAKE_KEY, post=FakeOpenRouter().post, get=None,
                         sleep=lambda s: None, retry_models=("anthropic/claude-opus-5.5",))
        self.assertEqual(retry.run()["models"]["anthropic/claude-opus-5.5"]["decisions answered"], 11)

    def test_a_retried_error_then_a_reply_counts_once(self):
        def answer(model, n, body):
            return (500, {"error": {"message": "oops"}}) if n == 0 else reply()

        _, summary = run_trial(self.folder, self.sample, FakeOpenRouter(answer))
        for model in hp.MODELS:
            self.assertEqual(summary["models"][model]["decisions answered"], 11)
            self.assertEqual(summary["models"][model]["failed requests"], 1)

    def test_cost_from_the_generation_record_or_stop(self):
        generation = lambda url: (200, {"data": {"total_cost": 0.0002, "provider_name": "GenHost"}})  # noqa: E731
        fake = FakeOpenRouter(lambda model, n, body: reply(cost=None, provider=None), generation)
        _, summary = run_trial(self.folder, self.sample, fake)
        records = self.records()
        self.assertEqual(len(records), 33)
        self.assertTrue(all(r["cost_usd"] == 0.0002 and r["cost_source"] == "generation record" for r in records))
        self.assertTrue(all(r["provider"] == "GenHost" for r in records))

        other = Path(self.tmp.name) / "second"
        other.mkdir()
        fake = FakeOpenRouter(lambda model, n, body: reply(cost=None))
        _, summary = run_trial(other, self.sample, fake)
        self.assertEqual(len(fake.bodies), 1)
        self.assertIn("no cost figure", summary["stopped everything"])

    def test_a_failed_check_stops_the_model(self):
        def answer(model, n, body):
            return reply("I would call here") if model == "anthropic/claude-opus-5.5" else reply()

        _, summary = run_trial(self.folder, self.sample, FakeOpenRouter(answer))
        opus = [r for r in self.records() if r["model"] == "anthropic/claude-opus-5.5"]
        self.assertEqual(len(opus), 5)
        self.assertIn("5 invalid replies", summary["models"]["anthropic/claude-opus-5.5"]["stopped"])

    def test_a_request_that_breaks_off_holds_back_its_bound(self):
        def answer(model, n, body):
            if model == "google/gemma-4-26b-a4b-it" and n == 0:
                return None, {"error": {"code": None, "message": "TimeoutError: timed out"}}
            return reply()

        _, summary = run_trial(self.folder, self.sample, FakeOpenRouter(answer))
        broke = [r for r in self.records() if r["status"] is None]
        self.assertEqual(len(broke), 1)
        self.assertEqual(broke[0]["cost_reserve_usd"], hp.FIRST_CALL_BOUND_USD)
        self.assertAlmostEqual(summary["spent_usd"], 33 * 0.0001 + hp.FIRST_CALL_BOUND_USD)
        self.assertIn("held back", (self.folder / "PROGRESS.txt").read_text(encoding="utf-8"))

    def test_a_failed_request_with_a_generation_takes_its_cost(self):
        def answer(model, n, body):
            if n == 0:
                return 200, {"id": "gen-9", "choices": [{"error": {"code": 502, "message": "host failed"}}]}
            return reply()

        generation = lambda url: (200, {"data": {"total_cost": 0.003, "provider_name": "GenHost"}})  # noqa: E731
        _, summary = run_trial(self.folder, self.sample, FakeOpenRouter(answer, generation))
        failed = [r for r in self.records() if r["error"]]
        self.assertEqual(len(failed), 3)
        self.assertTrue(all(r["cost_usd"] == 0.003 and r["cost_reserve_usd"] == 0 for r in failed))
        self.assertAlmostEqual(summary["spent_usd"], 33 * 0.0001 + 3 * 0.003)

    def test_four_at_once_sends_each_decision_once(self):
        rows = made_up_rows(preflop=6, postflop=60)
        sample = hp.draw(rows, 66)
        fake = FakeOpenRouter()
        _, summary = run_trial(self.folder, sample, fake, workers=4,
                               models=("google/gemma-4-26b-a4b-it", "qwen/qwen3.5-397b-a17b"))
        records = self.records()
        self.assertEqual(len(records), 132)
        pairs = [(r["model"], r["key"]) for r in records]
        self.assertEqual(len(pairs), len(set(pairs)))
        self.assertNotIn("anthropic/claude-opus-5.5", [b["model"] for b in fake.bodies])
        self.assertEqual(summary["requests at once"], 4)
        self.assertAlmostEqual(summary["spent_usd"], 132 * 0.0001)
        progress = (self.folder / "PROGRESS.txt").read_text(encoding="utf-8")
        self.assertIn("qwen/qwen3.5-397b-a17b: 66/66 calls done, 0.00660 USD so far, 0 invalid replies so far", progress)

    def test_four_at_once_waits_for_the_first_cost(self):
        rows = made_up_rows(preflop=6, postflop=60)
        sample = hp.draw(rows, 66)
        events, lock = [], threading.Lock()
        counter = iter(range(10_000))

        def answer(model, n, body):
            with lock:
                events.append(("start", model, next(counter)))
            if n == 0:
                time.sleep(0.05)  # a slow first reply, so a second request would have time to start
            result = reply()
            with lock:
                events.append(("end", model, next(counter)))
            return result

        run_trial(self.folder, sample, FakeOpenRouter(answer), workers=4, models=("google/gemma-4-26b-a4b-it",))
        starts = [i for kind, _, i in events if kind == "start"]
        first_end = min(i for kind, _, i in events if kind == "end")
        self.assertEqual(sum(i < first_end for i in starts), 1)  # nothing else started before the first came back
        self.assertEqual(len(starts), 66)

    def test_four_at_once_never_passes_the_cap(self):
        rows = made_up_rows(preflop=6, postflop=60)
        sample = hp.draw(rows, 66)
        fake = FakeOpenRouter(lambda model, n, body: reply(cost=0.004))
        _, summary = run_trial(self.folder, sample, fake, cap=0.1, workers=4)
        self.assertLessEqual(summary["spent_usd"], 0.1)
        self.assertIn("cap", summary["stopped everything"])
        self.assertEqual(len(fake.bodies), len(self.records()))

    def test_workers_must_be_one_to_four(self):
        with self.assertRaises(ValueError):
            hp.Trial(self.sample, self.folder, FAKE_KEY, workers=5)

    def test_check_first_calls_reasons(self):
        good = hp.call_record("m", make_row(1), *reply(), 1.0, "t")
        self.assertEqual(hp.check_first_calls([good] * 5), [])
        long = dict(good, output_tokens=11)
        self.assertTrue(any("output tokens" in r for r in hp.check_first_calls([good] * 4 + [long])))
        invalid = dict(good, chosen_index=None)
        self.assertEqual(hp.check_first_calls([good] * 3 + [invalid] * 2), [])
        self.assertTrue(hp.check_first_calls([good] * 2 + [invalid] * 3))


class TestScores(unittest.TestCase):
    def test_bootstrap_range(self):
        self.assertIsNone(hp.bootstrap_range([]))
        low, high = hp.bootstrap_range([1] * 30 + [0] * 70, samples=2000)
        self.assertLess(low, 0.3)
        self.assertGreater(high, 0.3)
        self.assertEqual(hp.bootstrap_range([1, 1, 1], samples=500), [1.0, 1.0])
        self.assertEqual(hp.bootstrap_range([1, 0] * 10, samples=500), hp.bootstrap_range([1, 0] * 10, samples=500))

    def test_count_redraws_for_many_decisions(self):
        values = [1] * 700 + [0] * 1300
        low, high = hp.bootstrap_range(values, samples=2000)
        self.assertLess(low, 0.35)
        self.assertGreater(high, 0.35)
        self.assertLess(high - low, 0.06)  # about 4 standard errors of 0.0107
        self.assertEqual(hp.bootstrap_range(values, samples=500), hp.bootstrap_range(values, samples=500))
        three = [1.0] * 900 + [0.0] * 900 + [-1.0] * 300
        low, high = hp.bootstrap_range(three, samples=2000)
        self.assertLess(low, 600 / 2100)
        self.assertGreater(high, 600 / 2100)
        self.assertEqual(hp._multinomial(hp.random.Random(1), 50, [0.2, 0.3, 0.5]).__len__(), 3)
        self.assertEqual(sum(hp._multinomial(hp.random.Random(1), 50, [0.2, 0.3, 0.5])), 50)

    def test_group_difference(self):
        self.assertIsNone(hp.group_difference([], [1]))
        result = hp.group_difference([1] * 80 + [0] * 20, [1] * 50 + [0] * 50, samples=1000)
        self.assertAlmostEqual(result["difference"], 0.3)
        self.assertLess(result["range"][0], 0.3)
        self.assertGreater(result["range"][1], 0.3)

    def test_provider_precisions_and_groups(self):
        lists = [{"data": {"id": "google/gemma-4-26b-a4b-it", "endpoints": [
            {"provider_name": "Small", "quantization": "int4"},
            {"provider_name": "Wide", "quantization": "bf16"},
            {"provider_name": "Mixed", "quantization": "fp8"},
            {"provider_name": "Mixed", "quantization": "fp4"},
            {"provider_name": "Quiet", "quantization": "unknown"}]}}]
        precisions = hp.provider_precisions(lists)["google/gemma-4-26b-a4b-it"]
        self.assertEqual(precisions, {"Small": "4-bit", "Wide": "16-bit", "Mixed": "not stated", "Quiet": "not stated"})
        moves, gold = ["Check", "Bet 10"], 1
        entries = ([{"key": f"a{i}", "phase": "postflop", "moves": moves, "gold_index": gold, "chosen_index": 1,
                     "provider": "Wide"} for i in range(6)]
                   + [{"key": f"b{i}", "phase": "postflop", "moves": moves, "gold_index": gold, "chosen_index": i % 2,
                       "provider": "Small"} for i in range(4)])
        result = hp.by_precision(entries, precisions, samples=200)
        self.assertEqual(result["providers"]["Small"], {"calls": 4, "precision": "4-bit"})
        self.assertEqual(result["groups"]["16-bit"]["exact match"], 1.0)
        self.assertEqual(result["groups"]["4-bit"]["exact match"], 0.5)
        self.assertAlmostEqual(result["exact match, 4-bit minus 8-bit or more"]["difference"], -0.5)

    def test_agreement_between_runs(self):
        row = make_row(1)
        a = hp.call_record("google/gemma-4-26b-a4b-it", row, *reply("B"), 1.0, "t")
        b = hp.call_record("google/gemma-4-26b-a4b-it", row, *reply("A"), 1.0, "t")
        c = hp.call_record("google/gemma-4-26b-a4b-it", make_row(2), *reply("B"), 1.0, "t")
        result = hp.agreement([a, c], [b], ["google/gemma-4-26b-a4b-it"])["google/gemma-4-26b-a4b-it"]
        self.assertEqual((result["decisions in both runs"], result["same move"]), (1, 0))
        self.assertEqual((result["exact match, this run"], result["exact match, the earlier run"]), (1, 0))

    def test_outcomes_count_an_invalid_reply_as_wrong(self):
        entry = {"moves": ["Check", "Bet 10", "Bet 24"], "gold_index": 1}
        self.assertEqual(hp.outcomes(dict(entry, chosen_index=1)), {"exact": 1, "action": 1, "invalid": 0})
        self.assertEqual(hp.outcomes(dict(entry, chosen_index=2)), {"exact": 0, "action": 1, "invalid": 0})
        self.assertEqual(hp.outcomes(dict(entry, chosen_index=0)), {"exact": 0, "action": 0, "invalid": 0})
        self.assertEqual(hp.outcomes(dict(entry, chosen_index=None)), {"exact": 0, "action": 0, "invalid": 1})

    def test_score_end_to_end(self):
        rows = made_up_rows()
        sample = hp.draw(rows, 11)
        letters = {"google/gemma-4-26b-a4b-it": "B", "qwen/qwen3.5-397b-a17b": "C", "anthropic/claude-opus-5.5": "nope"}

        def answer(model, n, body):
            return reply(letters[model], cost=0.001)

        with tempfile.TemporaryDirectory() as tmp:
            trial = hp.Trial(sample, tmp, FAKE_KEY, post=FakeOpenRouter(answer).post, get=None,
                             sleep=lambda s: None, check_calls=0)
            trial.run("full")
            records = hp.read_jsonl(Path(tmp) / hp.CALLS_NAME)

        def preds(chosen):
            return [{"key": r["key"], "phase": r["phase"], "street": r["street"],
                     "moves": [pb.move_text(m) for m in r["moves"]], "chosen_index": chosen(r),
                     "gold_index": r["gold_index"], "seconds": 0.4} for r in rows if r["part"] == "validation"]

        ours = {"untrained": preds(lambda r: 0),
                "lora_4bit_seed1": preds(lambda r: r["gold_index"]),
                "lora_4bit_seed2": preds(lambda r: r["gold_index"] if r["phase"] == "postflop" else 0)}
        result = hp.score(sample, records, ours, samples=300)
        gemma = result["hosted models"]["google/gemma-4-26b-a4b-it"]
        # Gemma answers B: right on the 10 post-flop decisions (gold 1), wrong on the pre-flop one (gold 2)
        self.assertEqual(gemma["scores"]["all"]["exact match"], 10 / 11)
        self.assertEqual(gemma["scores"]["preflop"]["exact match"], 0)
        self.assertEqual(gemma["scores"]["preflop"]["action accuracy"], 0)
        qwen = result["hosted models"]["qwen/qwen3.5-397b-a17b"]["scores"]["all"]
        # Qwen answers C: Bet 24 against the gold Bet 10 is the right kind of move, not the right amount
        self.assertEqual(qwen["exact match"], 1 / 11)
        self.assertEqual(qwen["action accuracy"], 1.0)
        opus = result["hosted models"]["anthropic/claude-opus-5.5"]["scores"]["all"]
        self.assertEqual((opus["exact match"], opus["invalid replies"]), (0, 11))
        self.assertAlmostEqual(result["hosted models"]["google/gemma-4-26b-a4b-it"]["cost and time"]["cost_usd"], 0.011)
        mean = result["our models"]["lora_4bit_mean"]["scores"]["all"]
        self.assertAlmostEqual(mean["exact match"], (11 + 10) / 22)
        diff = result["paired differences"]["google/gemma-4-26b-a4b-it"]
        self.assertAlmostEqual(diff["google/gemma-4-26b-a4b-it minus untrained"]["all"]["exact match"], 10 / 11)
        self.assertAlmostEqual(diff["google/gemma-4-26b-a4b-it minus lora_4bit_mean"]["all"]["exact match"],
                               10 / 11 - 21 / 22)
        self.assertIn("EcoLogits", result["energy"])
        self.assertIn("lora_4bit_mean", hp.table(result))

    def test_heuristic_rules_on_the_drawn_decisions(self):
        rows = made_up_rows()
        sample = hp.draw(rows, 11)
        rules = hp.rule_entries(rows, sample)
        # the training rows' solver always bets the smaller amount, so the rule picks Bet 10 after the flop
        self.assertEqual([e["chosen_index"] for e in rules["most-common-move rule"] if e["phase"] == "postflop"], [1] * 10)
        self.assertTrue(all(e["chosen_index"] == 0 for e in rules["first listed move"]))
        result = hp.score(sample, [], {}, samples=200, rules=rules)
        self.assertEqual(result["heuristic rules"]["first listed move"]["scores"]["all"]["exact match"], 0)
        self.assertIn("most-common-move rule", hp.table(result))

    def test_our_entries_stop_on_a_mismatch(self):
        rows = made_up_rows()
        sample = hp.draw(rows, 11)
        good = [{"key": r["key"], "phase": r["phase"], "moves": [pb.move_text(m) for m in r["moves"]],
                 "gold_index": r["gold_index"], "chosen_index": 0} for r in rows]
        self.assertEqual(len(hp.our_entries(good, sample)), 11)
        bad = [dict(p, gold_index=0) if p["key"] == sample[0]["key"] else p for p in good]
        with self.assertRaises(ValueError):
            hp.our_entries(bad, sample)
        with self.assertRaises(ValueError):
            hp.our_entries(good[1:], [r for r in rows if r["key"] == good[0]["key"]])

    def test_a_model_that_stopped_part_way_is_compared_on_the_same_decisions(self):
        rows = made_up_rows()
        sample = hp.draw(rows, 11)

        def answer(model, n, body):
            return reply(reasoning_tokens=5) if model == "qwen/qwen3.5-397b-a17b" and n == 6 else reply()

        with tempfile.TemporaryDirectory() as tmp:
            trial = hp.Trial(sample, tmp, FAKE_KEY, post=FakeOpenRouter(answer).post, get=None,
                             sleep=lambda s: None)
            trial.run("full")
            records = hp.read_jsonl(Path(tmp) / hp.CALLS_NAME)
        preds = [{"key": r["key"], "phase": r["phase"], "moves": [pb.move_text(m) for m in r["moves"]],
                  "gold_index": r["gold_index"], "chosen_index": r["gold_index"]} for r in rows]
        result = hp.score(sample, records, {"untrained": preds, "lora_4bit_seed1": preds}, samples=200,
                          rules=hp.rule_entries(rows, sample))
        qwen = result["hosted models"]["qwen/qwen3.5-397b-a17b"]
        # the reply with reasoning still answered its decision; the model stopped after it
        self.assertEqual((qwen["decisions drawn"], qwen["decisions answered"]), (11, 7))
        self.assertEqual(len(qwen["decisions not answered"]), 4)
        same = qwen["our models on the same decisions"]
        self.assertEqual(same["untrained"]["all"]["decisions"], 7)
        self.assertEqual(same["lora_4bit_mean"]["all"]["decisions"], 7)
        self.assertEqual(qwen["heuristic rules on the same decisions"]["first listed move"]["all"]["decisions"], 7)
        self.assertNotIn("our models on the same decisions", result["hosted models"]["google/gemma-4-26b-a4b-it"])
        diff = result["paired differences"]["qwen/qwen3.5-397b-a17b"]["qwen/qwen3.5-397b-a17b minus untrained"]
        self.assertEqual(diff["all"]["decisions"], 7)
        self.assertIn("answered 7 of 11", hp.table(result))

    def test_send_turns_a_broken_read_into_a_failed_request(self):
        request = hp.urllib.request.Request("https://example.invalid")
        with mock.patch.object(hp.urllib.request, "urlopen", side_effect=http.client.IncompleteRead(b"")):
            status, payload = hp._send(request, 1)
        self.assertIsNone(status)
        self.assertIn("IncompleteRead", payload["error"]["message"])

    def test_manifest_lists_every_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "a.json").write_text("{}", encoding="utf-8")
            manifest = hp.write_manifest(tmp)
            self.assertEqual(list(manifest), ["a.json"])
            self.assertEqual(manifest["a.json"], hp.sha256_file(Path(tmp) / "a.json"))


if __name__ == "__main__":
    unittest.main()
