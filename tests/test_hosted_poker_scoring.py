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
OPUS = "anthropic/claude-opus-5.5"
NO_REASONING = ("google/gemma-4-26b-a4b-it", "qwen/qwen3.5-397b-a17b")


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
          prompt_tokens=300, completion_tokens=1, finish_reason="stop", native=None):
    message = {"role": "assistant", "content": content}
    if reasoning is not None:
        message["reasoning"] = reasoning
    usage = {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
             "completion_tokens_details": {"reasoning_tokens": reasoning_tokens}}
    if cost is not None:
        usage["cost"] = cost
    return status, {"id": "gen-1", "provider": provider, "model": "made/up",
                    "choices": [{"message": message, "finish_reason": finish_reason, "native_finish_reason": native}],
                    "usage": usage}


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

    def test_a_second_draw_leaves_out_the_first_and_keeps_the_shares(self):
        rows = made_up_rows(preflop=300, postflop=3000)
        first = hp.draw(rows, 100)
        keys = {r["key"] for r in first}
        second = hp.draw(rows, 400, exclude=keys)
        self.assertEqual(len(second), 400)
        self.assertFalse(keys & {r["key"] for r in second})
        self.assertEqual(sum(r["phase"] == "preflop" for r in second), 36)
        self.assertEqual(sum(r["phase"] == "preflop" for r in first + second), 45)
        self.assertEqual([r["key"] for r in second], [r["key"] for r in hp.draw(rows, 400, exclude=sorted(keys))])
        self.assertEqual([r["key"] for r in first], [r["key"] for r in hp.draw(rows, 100, exclude=())])
        with self.assertRaises(ValueError):
            hp.draw(rows, 400, exclude={"postflop-900900"})
        with self.assertRaises(ValueError):  # 3,300 decisions less 100 leave too few
            hp.draw(rows, 3300, exclude=keys)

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

    def test_opus_alone_gets_low_effort_no_temperature_and_room_to_reason(self):
        body = hp.request_body(OPUS, "hello")
        self.assertNotIn("temperature", body)
        self.assertEqual(body["reasoning"], {"effort": "low"})
        self.assertEqual(body["max_tokens"], 2000)
        self.assertEqual(body["provider"], {"max_price": {"prompt": 4.0, "completion": 20.0},
                                            "require_parameters": True})
        self.assertEqual(body["messages"], [{"role": "user", "content": "hello"}])
        self.assertEqual(set(hp.REASONING_SETTINGS), {OPUS})
        for model in ("google/gemma-4-26b-a4b-it", "qwen/qwen3.5-397b-a17b"):
            self.assertEqual(hp.request_body(model, "hello"), {
                "model": model, "messages": [{"role": "user", "content": "hello"}], "temperature": 0,
                "max_tokens": 10, "reasoning": {"enabled": False}, "usage": {"include": True},
                "provider": {"max_price": hp.MAX_PRICE[model]}})

    def test_worst_case_counts_every_output_token_and_a_token_per_byte(self):
        # 2,000 output tokens at 20 USD and 500 + 100 input tokens at 4 USD, per million
        self.assertAlmostEqual(hp.worst_case_usd(OPUS, ["x" * 60, "x" * 100]), 0.04 + 600 * 4 / 1e6)

    def test_parse_reply(self):
        cases = {"B": 1, "b": 1, " **C** ": 2, "(B)": 1, "B.": 1, "B. Bet 10": 1, "Answer: B": 1,
                 "The answer is C.": 2, "C (Bet 24)": 2, "B - Bet 10": 1, "B\nBet 10": 1, "A": 0,
                 "A call": None, "Bet": None, "D": None, "": None, "I pick B": None, "<think>": None}
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(hp.parse_reply(text, 3), expected)
                # the start rule alone reads all of these the same, so the steps before it change none of them
                self.assertEqual(hp.start_letter(text, 3), expected)
        self.assertIsNone(hp.parse_reply(None, 3))
        self.assertIsNone(hp.parse_reply("B", 1))


    def test_a_letter_alone_on_the_last_line_then_the_first_then_the_start_rule(self):
        real = ["K high, bluffed river; BB check-raise all-in. Fold.\n\n**A**",  # two of Opus's replies, the second cut
                "Board is Qc Ad Kh 3d 8c, and I hold Q2 for third pair.\n\nChecking for showdown is better.\n\n**A**"]
        for text in real:
            self.assertEqual(hp.read_reply(text, 2), (0, hp.LAST_LINE))
            self.assertIsNone(hp.start_letter(text, 2))
        cases = {"I would bet.\n\n**(B).**\n": 1, "I would bet.\n'C'": 2, "I would bet.\n\u201cB\u201d": 1,
                 "I would bet.\n**D**": None,  # no fourth move
                 "I would bet.\nb": None, "I would bet.\nA call": None, "I would bet.\nAnswer: B": None,
                 "I would bet.\nB or C": None, "B\nbecause it wins": 1, "**B**\n\nbecause it wins": 1, "So B\nbecause it wins": None,
                 "I take B": None, "I would bet.\n\n---": None}
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(hp.parse_reply(text, 3), expected)
        steps = {"B. Bet 10\n\n**A**": (0, hp.LAST_LINE),  # the last line wins over the start
                 "A-high flop, so I bet.\n\n**B**": (1, hp.LAST_LINE), "**C**\n\nNo, wait.\n\n**B**": (1, hp.LAST_LINE),
                 "**B**\n\nThe board pairs, so I bet.": (1, hp.FIRST_LINE),
                 "**B**\n\nI bet.\n\n**D**": (1, hp.FIRST_LINE),  # no fourth move, so the last line names none
                 "B. Bet 10\nbecause it wins": (1, hp.START_RULE), "b": (1, hp.START_RULE), "B": (1, hp.LAST_LINE),
                 "I bet.\n**B**\nIt wins.": (None, None)}  # alone on a line between the first and the last
        for text, expected in steps.items():
            with self.subTest(text=text):
                self.assertEqual(hp.read_reply(text, 3), expected)

    def test_a_cut_off_reply_of_any_model_skips_the_last_line(self):
        text = "B. Bet 10\n\nA"  # the last A may open a sentence that the token limit cut short
        for model in NO_REASONING:
            for limit in ({"finish_reason": "length"}, {"native": "max_tokens"}):
                cut = hp.call_record(model, make_row(1), *reply(text, **limit), 1.0, "t")
                self.assertEqual((cut["chosen_index"], cut["letter_read_by"]), (1, hp.START_RULE))
                self.assertEqual(hp.read_choice(dict(cut, chosen_index=None))["chosen_index"], 1)  # read from a file
            whole = hp.call_record(model, make_row(1), *reply(text), 1.0, "t")
            self.assertEqual((whole["chosen_index"], whole["letter_read_by"]), (0, hp.LAST_LINE))
            unclear = hp.call_record(model, make_row(1), *reply("I would bet.\nA", finish_reason="length"), 1.0, "t")
            self.assertIsNone(unclear["chosen_index"])
            one = hp.call_record(model, make_row(1), *reply("**B**", finish_reason="length"), 1.0, "t")
            self.assertEqual((one["chosen_index"], one["letter_read_by"]), (1, hp.FIRST_LINE))

    def test_a_cut_off_opus_reply_stays_invalid_whatever_its_last_line(self):
        record = hp.call_record(OPUS, make_row(1), *reply("I fold.\n\n**A**", finish_reason="length"), 1.0, "t")
        self.assertEqual((record["chosen_index"], record["letter_read_by"]), (None, None))
        whole = hp.call_record(OPUS, make_row(1), *reply("I fold.\n\n**A**"), 1.0, "t")
        self.assertEqual((whole["chosen_index"], whole["letter_read_by"]), (0, hp.LAST_LINE))


class TestKey(unittest.TestCase):
    def test_the_key_file_wins_whenever_it_is_given(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ".env"
            path.write_text(f"OTHER=1\nexport {hp.KEY_VARIABLE}='from-file'\n", encoding="utf-8")
            environ = {hp.KEY_VARIABLE: "from-env"}
            self.assertEqual(hp.read_key(environ, path), "from-file")
            self.assertEqual(hp.read_key({}, path), "from-file")
            self.assertEqual(hp.read_key(environ, None), "from-env")
            self.assertIsNone(hp.read_key({}, None))
            # a key file that is missing or holds no key never falls back to the environment's key
            self.assertIsNone(hp.read_key(environ, Path(tmp) / "missing"))
            path.write_text("OTHER=1\n", encoding="utf-8")
            self.assertIsNone(hp.read_key(environ, path))
            self.assertEqual((hp.key_source(path), hp.key_source(None)), ("key file", "environment variable"))

    def test_a_run_sends_the_key_files_key_and_says_so(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows_path, out, key_path = Path(tmp) / "rows.jsonl", Path(tmp) / "out", Path(tmp) / "key.env"
            rows = made_up_rows()
            rows_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            key_path.write_text(f"{hp.KEY_VARIABLE}={FAKE_KEY}\n", encoding="utf-8")
            out.mkdir()
            hp.write_json(out / hp.SAMPLE_NAME, hp.sample_record(rows, hp.draw(rows, 11), hp.sha256_file(rows_path)))
            fake = FakeOpenRouter(lambda model, n, body: reply(cost=0.005))
            real_trial = hp.Trial

            def fake_trial(*args, **kwargs):
                return real_trial(*args, post=fake.post, get=fake.get, sleep=lambda s: None, **kwargs)

            with mock.patch.object(hp, "load_rows", lambda path, sha: (rows, hp.sha256_file(path))), \
                    mock.patch.object(hp, "Trial", fake_trial), mock.patch("builtins.print"), \
                    mock.patch.dict(hp.os.environ, {hp.KEY_VARIABLE: "a-different-key"}):
                status = hp.main(["run", "--rows", str(rows_path), "--out", str(out), "--rows-sha256", "", "--model", OPUS,
                                  "--phase", "check", "--key-file", str(key_path), "--progress", str(out / "P.txt")])
            self.assertEqual(status, 0)
            self.assertEqual(fake.keys, [FAKE_KEY] * 5)
            progress = (out / "P.txt").read_text(encoding="utf-8")
            self.assertIn("OpenRouter key from: key file\n", progress)
            self.assertNotIn(FAKE_KEY, progress)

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
        _, summary = run_trial(self.folder, self.sample, fake, cap=0.05, models=NO_REASONING)
        self.assertLessEqual(summary["spent_usd"], 0.05)
        self.assertIn("cap", summary["stopped everything"])
        # every model got its 5-call check before the cap stopped the rest
        self.assertTrue(all(sum(r["model"] == m for r in self.records()) >= 5 for m in NO_REASONING))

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

    def test_opus_reasoning_is_expected_and_recorded(self):
        fake = FakeOpenRouter(lambda model, n, body: reply(cost=0.005, reasoning_tokens=180 + n, completion_tokens=190,
                                                           reasoning="thinking"))
        _, summary = run_trial(self.folder, self.sample, fake, phase="check", cap=1.0, models=(OPUS,))
        self.assertEqual(len(self.records()), 5)
        self.assertIsNone(summary["models"][OPUS]["stopped"])
        self.assertAlmostEqual(summary["models"][OPUS]["projected cost of the draw, USD"], 0.055)
        # a resumed run keeps going after earlier reasoning and sends no decision twice
        _, summary = run_trial(self.folder, self.sample, fake, cap=1.0, models=(OPUS,), workers=4)
        records = self.records()
        self.assertEqual(sorted(r["reasoning_tokens"] for r in records), list(range(180, 191)))
        self.assertEqual(len({r["key"] for r in records}), 11)
        self.assertIsNone(summary["stopped everything"])

    def test_opus_stops_when_its_first_calls_project_a_cost_above_the_cap(self):
        fake = FakeOpenRouter(lambda model, n, body: reply(cost=0.02, reasoning_tokens=900, completion_tokens=910))
        _, summary = run_trial(self.folder, self.sample, fake, cap=0.2, models=(OPUS,))
        self.assertEqual(len(self.records()), 5)  # 11 decisions at 0.02 USD would cost 0.22 USD
        self.assertIn("project 0.2200 USD", summary["models"][OPUS]["stopped"])
        _, summary = run_trial(self.folder, self.sample, fake, cap=0.2, models=(OPUS,))
        self.assertEqual(len(self.records()), 5)  # a resumed run stops there too

    def test_cut_off_and_refused_replies_are_invalid_and_counted_apart(self):
        def answer(model, n, body):
            return {1: reply("", finish_reason="length", native="max_tokens", completion_tokens=2000),
                    2: reply("B", finish_reason="content_filter", native="refusal"),
                    7: reply("I would call"),
                    8: reply("B", finish_reason="length")}.get(n, reply())

        _, summary = run_trial(self.folder, self.sample, FakeOpenRouter(answer), cap=1.0, models=(OPUS,))
        self.assertEqual(summary["models"][OPUS]["decisions answered"], 11)
        self.assertEqual(summary["models"][OPUS]["invalid replies"], 4)
        self.assertEqual(summary["models"][OPUS]["invalid replies by cause"],
                         {hp.CUT_OFF: 2, hp.REFUSED: 1, "no legal letter": 1})
        block = hp.score(self.sample, self.records(), {}, samples=50)["hosted models"][OPUS]
        self.assertEqual(block["scores"]["all"]["invalid replies"], 4)
        self.assertEqual(block["cost and time"]["invalid replies by cause"][hp.CUT_OFF], 2)
        self.assertEqual(block["cost and time"]["output tokens per decision: mean, median, largest"][2], 2000)
        # Gemma's letter still counts when its 10 tokens run out, as before
        gemma = hp.call_record("google/gemma-4-26b-a4b-it", make_row(1), *reply("B", finish_reason="length"), 1.0, "t")
        self.assertEqual((gemma["chosen_index"], gemma["no_letter_cause"]), (1, None))

    def test_a_resumed_run_reads_saved_replies_again_and_leaves_their_lines_alone(self):
        fake = FakeOpenRouter(lambda model, n, body: reply("I check.\n\n**A**", cost=0.005))
        run_trial(self.folder, self.sample, fake, phase="check", cap=1.0, models=(OPUS,))
        path = self.folder / hp.CALLS_NAME
        old = [dict(r, chosen_index=None) for r in self.records()]  # as a run before the last-line rule saved them
        for r in old:
            del r["letter_read_by"]
        path.write_text("".join(json.dumps(r) + "\n" for r in old), encoding="utf-8")
        before = path.read_text(encoding="utf-8")
        _, summary = run_trial(self.folder, self.sample, fake, cap=1.0, models=(OPUS,))
        self.assertTrue(path.read_text(encoding="utf-8").startswith(before))
        self.assertEqual(len(self.records()), 11)
        self.assertEqual(summary["models"][OPUS]["invalid replies"], 0)
        self.assertEqual(summary["models"][OPUS]["replies read by each step"],
                         {"last line": 11, "first line": 0, "start rule": 0})

    def test_scores_under_the_start_rule_alone_and_by_reasoning(self):
        texts = {0: "B. Bet 10\n\n**A**", 1: "I bet.\n\n**B**", 2: "**B**\n\nI bet.", 3: "B. Bet 10"}

        def answer(model, n, body):
            return reply(texts.get(n, "B"), cost=0.001, reasoning_tokens=0 if n < 3 else 50)

        run_trial(self.folder, self.sample, FakeOpenRouter(answer), cap=1.0, models=(OPUS,))
        block = hp.score(self.sample, hp.read_calls(self.folder / hp.CALLS_NAME), {}, samples=50)["hosted models"][OPUS]
        right = block["scores"]["all"]["exact match"] * 11
        read = block["reading"]
        self.assertEqual(read["replies read by each step"], {"last line": 9, "first line": 1, "start rule": 1})
        first = self.sample[0]
        self.assertEqual(read["replies the start rule reads as another move"],
                         [{"key": first["key"], "start rule": 1, "read as": 0, "gold": first["gold_index"],
                           "reply": texts[0]}])
        self.assertEqual(read["scores under the start rule alone"]["all"]["invalid replies"], 2)
        lost = sum(r["phase"] == "postflop" for r in self.sample[1:3])  # gold is B after the flop only
        self.assertEqual(read["replies the start rule cannot read"], {"decisions": 2, "exact matches": lost})
        # the start rule reads B, not A, in the first reply
        gained = (first["gold_index"] == 1) - (first["gold_index"] == 0)
        self.assertAlmostEqual(read["scores under the start rule alone"]["all"]["exact match"] * 11,
                               right - lost + gained)
        self.assertEqual(block["by reasoning"]["no reasoning tokens"]["decisions"], 3)
        self.assertEqual(block["by reasoning"]["some reasoning tokens"]["decisions"], 8)

    def test_three_invalid_opus_replies_in_five_stop_it(self):
        fake = FakeOpenRouter(lambda model, n, body: reply("", finish_reason="length") if n < 3 else reply())
        _, summary = run_trial(self.folder, self.sample, fake, cap=1.0, models=(OPUS,))
        self.assertEqual(len(self.records()), 5)
        self.assertIn("3 invalid replies", summary["models"][OPUS]["stopped"])

    def test_opus_in_flight_holds_back_its_worst_case_and_waits_for_room(self):
        sample = hp.draw(made_up_rows(preflop=6, postflop=60), 66)
        worst = hp.worst_case_usd(OPUS, [hp.hosted_message(r) for r in sample])
        flying, most, lock = [0], [0], threading.Lock()

        def answer(model, n, body):
            with lock:
                flying[0] += 1
                most[0] = max(most[0], flying[0])
            time.sleep(0.005)
            with lock:
                flying[0] -= 1
            return reply(cost=0.0001)

        # room for two worst cases and no third: the run waits for room and still answers everything
        cap = 2.5 * worst
        _, summary = run_trial(self.folder, sample, FakeOpenRouter(answer), cap=cap, workers=4, models=(OPUS,))
        self.assertIsNone(summary["stopped everything"])
        self.assertEqual(summary["models"][OPUS]["decisions answered"], 66)
        self.assertEqual(most[0], 2)

    def test_opus_never_passes_the_cap_even_when_every_later_call_costs_its_worst(self):
        sample = hp.draw(made_up_rows(preflop=6, postflop=60), 66)
        worst = hp.worst_case_usd(OPUS, [hp.hosted_message(r) for r in sample])
        fake = FakeOpenRouter(lambda model, n, body: reply(cost=0.001 if n < 5 else worst))
        _, summary = run_trial(self.folder, sample, fake, cap=1.0, workers=4, models=(OPUS,))
        self.assertLessEqual(summary["spent_usd"], 1.0)
        self.assertGreater(summary["spent_usd"], 1.0 - worst)  # it stopped only when the next call might not fit
        self.assertIn("cap", summary["models"][OPUS]["stopped"])

    def test_a_projection_that_leaves_no_room_for_the_last_call_stops_opus(self):
        sample = hp.draw(made_up_rows(preflop=10, postflop=100), 100)
        fake = FakeOpenRouter(lambda model, n, body: reply(cost=0.00591))
        # 100 calls would cost 0.591 USD, but the last ones could not go out under a 0.60 USD cap
        _, summary = run_trial(self.folder, sample, fake, cap=0.6, models=(OPUS,))
        self.assertEqual(summary["models"][OPUS]["decisions answered"], 5)
        self.assertIn("project 0.5910 USD", summary["models"][OPUS]["stopped"])
        other = Path(self.tmp.name) / "second"
        other.mkdir()
        _, summary = run_trial(other, sample, fake, cap=0.65, models=(OPUS,), workers=4)
        self.assertEqual(summary["models"][OPUS]["decisions answered"], 100)

    def test_opus_does_not_stop_the_cheaper_models_at_the_cap(self):
        for cap in (0.04, 0.05):
            folder = Path(self.tmp.name) / str(cap)
            folder.mkdir()
            fake = FakeOpenRouter(lambda model, n, body: reply(cost=0.0015 if model == OPUS else 0.0001))
            _, summary = run_trial(folder, self.sample, fake, cap=cap)
            self.assertIsNone(summary["stopped everything"])
            self.assertIn("cap", summary["models"][OPUS]["stopped"])
            for model in NO_REASONING:
                self.assertEqual(summary["models"][model]["decisions answered"], 11)

    def test_an_opus_request_that_breaks_off_holds_back_its_worst_case(self):
        def answer(model, n, body):
            return (None, {"error": {"code": None, "message": "TimeoutError"}}) if n == 1 else reply(cost=0.005)

        _, summary = run_trial(self.folder, self.sample, FakeOpenRouter(answer), cap=1.0, models=(OPUS,))
        worst = hp.worst_case_usd(OPUS, [hp.hosted_message(r) for r in self.sample])
        self.assertAlmostEqual(summary["spent_usd"], 11 * 0.005 + worst)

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
        self.assertAlmostEqual(diff["google/gemma-4-26b-a4b-it minus qwen/qwen3.5-397b-a17b"]["all"]["exact match"],
                               9 / 11)
        kinds = result["exact matches by the solver's kind of move"]
        self.assertEqual(kinds["google/gemma-4-26b-a4b-it"]["postflop"], {"bet": {"decisions": 10, "exact matches": 10}})
        self.assertEqual(kinds["qwen/qwen3.5-397b-a17b"]["all"], {"bet": {"decisions": 10, "exact matches": 0},
                                                                  "raise": {"decisions": 1, "exact matches": 1}})
        # one seed of two matches the solver's raise before the flop
        self.assertEqual(kinds["lora_4bit_mean"]["preflop"], {"raise": {"decisions": 1, "exact matches": 0.5}})
        self.assertIn("EcoLogits", result["energy"])
        self.assertIn("lora_4bit_mean", hp.table(result))

    def test_other_calls_fill_in_only_the_models_this_run_lacks(self):
        row = make_row(1)
        mine = hp.call_record(OPUS, row, *reply("B"), 1.0, "t")
        old = hp.call_record(OPUS, row, 400, {"error": {"code": 400, "message": "refused"}}, 1.0, "t")
        gemma = hp.call_record("google/gemma-4-26b-a4b-it", row, *reply("A"), 1.0, "t")
        self.assertEqual(hp.add_other_calls([mine], [old, gemma], [row]), [mine, gemma])
        # a model with nothing but refused requests here takes the other run's replies
        self.assertEqual(hp.add_other_calls([old], [mine, gemma], [row]), [mine, gemma])
        # calls on decisions outside this draw stay out, so cost and time cover the same decisions
        outside = hp.call_record("google/gemma-4-26b-a4b-it", make_row(2), *reply("A"), 1.0, "t")
        self.assertEqual(hp.add_other_calls([mine], [gemma, outside], [row]), [mine, gemma])
        for changed in (dict(gemma, gold_index=0), dict(gemma, moves=["Check", "Bet 24", "Bet 10"])):
            with self.assertRaises(ValueError):
                hp.add_other_calls([mine], [changed], [row])

    def test_two_folders_scored_together_and_apart(self):
        rows = made_up_rows(preflop=10, postflop=100)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            rows_path = tmp / "rows.jsonl"
            rows_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            preds = [{"key": r["key"], "phase": r["phase"], "moves": [pb.move_text(m) for m in r["moves"]],
                      "gold_index": r["gold_index"], "chosen_index": r["gold_index"]} for r in rows]
            (tmp / "ours.jsonl").write_text("".join(json.dumps(p) + "\n" for p in preds), encoding="utf-8")
            common = ["--rows", str(rows_path), "--rows-sha256", ""]
            with mock.patch.object(hp, "load_rows", lambda path, sha: (rows, hp.sha256_file(path))), \
                    mock.patch("builtins.print"):
                hp.main(["draw", *common, "--out", str(tmp / "first"), "--size", "11"])
                hp.main(["draw", *common, "--out", str(tmp / "second"), "--size", "22",
                         "--exclude", str(tmp / "first" / hp.SAMPLE_NAME)])
                for name, letter in (("first", "B"), ("second", "A")):
                    info = json.loads((tmp / name / hp.SAMPLE_NAME).read_text(encoding="utf-8"))
                    fake = FakeOpenRouter(lambda model, n, body: reply(letter, cost=0.001))
                    run_trial(tmp / name, hp.sample_rows(rows, info), fake, cap=1.0, models=(OPUS,))
                # the first folder holds Gemma too; the other calls hold Gemma on every decision
                first_info = json.loads((tmp / "first" / hp.SAMPLE_NAME).read_text(encoding="utf-8"))
                fake = FakeOpenRouter(lambda model, n, body: reply("B"))
                run_trial(tmp / "first", hp.sample_rows(rows, first_info), fake, models=NO_REASONING[:1])
                (tmp / "every").mkdir()
                run_trial(tmp / "every", [r for r in rows if r["part"] == "validation"], fake, models=NO_REASONING[:1])
                score = ["score", *common, "--samples", "50", "--ours", f"lora_4bit_seed1={tmp / 'ours.jsonl'}",
                         "--other-calls", str(tmp / "every" / hp.CALLS_NAME)]
                hp.main([*score, "--out", str(tmp / "second")])
                hp.main([*score, "--out", str(tmp / "second"), "--join", str(tmp / "first")])
                with self.assertRaises(SystemExit):  # a folder cannot join itself
                    hp.main([*score, "--out", str(tmp / "second"), "--join", str(tmp / "second")])
            alone = json.loads((tmp / "second" / hp.SCORES_NAME).read_text(encoding="utf-8"))
            both = json.loads((tmp / "second" / hp.JOINED_SCORES_NAME).read_text(encoding="utf-8"))
        self.assertEqual(alone["decisions"], 22)
        self.assertEqual(both["decisions"], 33)
        self.assertEqual(alone["hosted models"][OPUS]["scores"]["all"]["exact match"], 0)  # A is never the solver's move
        self.assertAlmostEqual(both["hosted models"][OPUS]["scores"]["all"]["exact match"], 10 / 33)
        self.assertAlmostEqual(both["hosted models"][OPUS]["cost and time"]["cost_usd"], 0.033)
        sets = both["exact match, this folder minus the joined folder"]
        self.assertAlmostEqual(sets[OPUS]["difference"], -10 / 11)
        self.assertAlmostEqual(sets[f"{OPUS}, start rule alone"]["difference"], -10 / 11)
        self.assertEqual(sets["lora_4bit_mean"]["difference"], 0)
        self.assertEqual(both["hosted models"][NO_REASONING[0]]["decisions answered"], 33)
        self.assertEqual(sets[NO_REASONING[0]]["decisions"], {"this folder": 22, "the joined folder": 11})
        self.assertIn(f"{OPUS} minus lora_4bit_seed1", both["paired differences"][OPUS])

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
