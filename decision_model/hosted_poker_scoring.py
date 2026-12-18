"""Score large hosted models, untrained, on a draw of batch 5's poker validation decisions.

Batch 5 trains Qwen3.5-4B on PokerBench. This script asks large models on OpenRouter the same
questions, with no training, so that their scores can sit beside ours. Each hosted model reads the
message our models read (PokerBench's prompt, the legal moves as letters A to D and the line asking
for the letter of the best move) with one more line asking for the letter of one move only. It
writes a reply; the reply's letter is its move. A reply that names no legal move is an invalid
reply, and it counts as wrong.

Three steps, from the repository root:

    python3 -I decision_model/hosted_poker_scoring.py draw --rows <rows file> --out <folder>
    python3 -I decision_model/hosted_poker_scoring.py run --rows <rows file> --out <folder> \\
        --progress <progress file> [--phase check|full] [--key-file <file holding OPENROUTER_API_KEY=...>]
    uvx --offline --with ecologits python -I decision_model/hosted_poker_scoring.py score \\
        --rows <rows file> --out <folder> --ours untrained=<predictions.jsonl> \\
        --ours lora_4bit_seed3407=<predictions.jsonl> ...

draw picks the decisions: DRAW_SIZE validation decisions, drawn with seed 3407 within pre-flop and
post-flop, so the draw keeps the validation set's share of each. It writes sample.json.

run sends the drawn decisions to each model, one request at a time, with temperature 0, at most
10 output tokens and OpenRouter's reasoning setting off. --phase check sends only the first 5 to
each model and checks them; --phase full (the default) also sends the rest. A model goes first
through its 5-call check, then the models run in RUN_ORDER, cheapest first, so that the spending
cap would stop the dearest model and not the others. Every call, failed or not, goes into
calls.jsonl as it ends, so a second run resumes where the first stopped and never sends again a
decision that got a reply; a failed request is retried, up to ERRORS_IN_A_ROW in a row. A model
that an earlier run left with ERRORS_IN_A_ROW refusals with status 400 stays stopped, unless
--retry-model names it. The run stops:

- a model, at its first reply that bills any reasoning tokens or returns any reasoning text;
- a model, when its first 5 replies fail the check (an error, reasoning, no cost figure, more than
  10 output tokens, or 3 or more invalid replies);
- a model, after ERRORS_IN_A_ROW failed requests in a row;
- everything, when a request is refused for the key or for credit (status 401 or 402), when a
  call's cost cannot be read from OpenRouter, after MAX_ERRORS failed requests in one run, or before a
  call that could carry the running cost past COST_CAP_USD.

The cost of each call is OpenRouter's own figure, the usage's cost in the reply, or the generation
record when the reply lacks it. A request that breaks off with no reply (a timeout or a dropped
connection) may still be billed, so it holds back the bound of its model's next call against the
cap. The key comes from the environment variable OPENROUTER_API_KEY or from --key-file; it is sent
only in the request's header and never written or printed.

score scores each hosted model, and our own models from their saved predictions, on the same
decisions, beside two heuristic rules (batch 5's most-common-move rule and the first listed move):
exact match (the move and its amount), action accuracy (the kind of move) and invalid
replies, over all decisions and for pre-flop and post-flop apart, each with a 95% range from 10,000
bootstrap samples (redraws of the decisions with replacement). It adds paired differences against
our untrained model and the mean of our LoRA seeds, each hosted model's cost, tokens and seconds,
what all 3,300 validation decisions would cost at the same rates and, where EcoLogits is installed,
its energy estimate for each call. It writes scores.json and sha256.json, the SHA-256 of every file
in the folder.
"""

import argparse
import hashlib
import http.client
import json
import os
import random
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if __package__ in (None, ""):  # run as a script: python -I puts no folder of ours on the path
    sys.path.insert(0, str(ROOT))

from decision_model import poker_build as pb  # noqa: E402

# ---------------------------------------------------------------------------- the settings

ROWS_SHA256 = "30e07b483c7b67bbb50084746f802306e92a631f1ed92fee848812c4626f979f"  # batch 5's rows file
DRAW_SEED = 3407
DRAW_SIZE = 100
VALIDATION_SIZE = sum(pb.PART_SIZES["validation"].values())  # 3,300

MODELS = ("anthropic/claude-opus-5.5", "qwen/qwen3.5-397b-a17b", "google/gemma-4-26b-a4b-it")
RUN_ORDER = ("google/gemma-4-26b-a4b-it", "qwen/qwen3.5-397b-a17b", "anthropic/claude-opus-5.5")
# The dearest offer each model may use, in USD per million input and output tokens, read on
# OpenRouter's endpoint lists on 18 December 2026. It keeps Opus off its fast offer (8 and 40).
MAX_PRICE = {
    "anthropic/claude-opus-5.5": {"prompt": 4.0, "completion": 20.0},
    "qwen/qwen3.5-397b-a17b": {"prompt": 0.675, "completion": 4.5},
    "google/gemma-4-26b-a4b-it": {"prompt": 0.15, "completion": 0.6},
}

REPLY_LINE = "Reply with the letter of one move only."
TEMPERATURE = 0
MAX_TOKENS = 10
REASONING = {"enabled": False}
CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
GENERATION_URL = "https://openrouter.ai/api/v1/generation?id="
REQUEST_TIMEOUT = 120  # seconds

CHECK_CALLS = 5
CHECK_MAX_INVALID = 2  # the check fails at 3 or more invalid replies in 5
COST_CAP_USD = 0.30
FIRST_CALL_BOUND_USD = 0.01  # what a model's first call may cost, before any is seen
ERRORS_IN_A_ROW = 3
MAX_ERRORS = 10
STOP_ALL_STATUSES = (401, 402)  # the key or the credit refused
GENERATION_TRIES = 3

BOOTSTRAP_SAMPLES = 10_000
L4_USD_PER_HOUR = 2.73 * 0.10  # our models' cost: Colab's L4 at 2.73 compute units an hour, 0.10 USD a unit

SAMPLE_NAME = "sample.json"
CALLS_NAME = "calls.jsonl"
RUN_SUMMARY_NAME = "run_summary.json"
SCORES_NAME = "scores.json"
MANIFEST_NAME = "sha256.json"
KEY_VARIABLE = "OPENROUTER_API_KEY"


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=1, sort_keys=False) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------- the draw


def phase_counts(available, size):
    """How many decisions to draw from each phase so that the draw keeps the phases' shares:
    pre-flop gets its share rounded, post-flop the rest (9 and 91 of 100 from 300 and 3,000)."""
    total = sum(available.values())
    if not 0 < size <= total:
        raise ValueError(f"cannot draw {size} of {total} decisions")
    first = round(size * available[pb.PHASES[0]] / total)
    counts = {pb.PHASES[0]: first, pb.PHASES[1]: size - first}
    for phase, count in counts.items():
        if count > available[phase]:
            raise ValueError(f"{count} {phase} decisions wanted, {available[phase]} available")
    return counts


def draw(rows, size=DRAW_SIZE, seed=DRAW_SEED):
    """The drawn validation rows, in the rows file's order: a draw within each phase, seeded."""
    validation = pb.chosen_rows(rows, "validation")
    by_phase = {phase: [row for row in validation if row["phase"] == phase] for phase in pb.PHASES}
    counts = phase_counts({phase: len(group) for phase, group in by_phase.items()}, size)
    rng = random.Random(seed)
    keys = set()
    for phase in pb.PHASES:
        keys.update(row["key"] for row in rng.sample(by_phase[phase], counts[phase]))
    return [row for row in validation if row["key"] in keys]


def sample_record(rows, sample, rows_sha256, seed=DRAW_SEED):
    validation = pb.chosen_rows(rows, "validation")
    return {
        "seed": seed,
        "size": len(sample),
        "rows_sha256": rows_sha256,
        "validation decisions": len(validation),
        "validation decisions by phase": dict(Counter(row["phase"] for row in validation)),
        "drawn by phase": {phase: sum(row["phase"] == phase for row in sample) for phase in pb.PHASES},
        "keys": [row["key"] for row in sample],
    }


def sample_rows(rows, sample_info):
    """The rows the sample names, in its order; stops on a key the rows lack."""
    by_key = {row["key"]: row for row in rows}
    missing = [key for key in sample_info["keys"] if key not in by_key]
    if missing:
        raise ValueError(f"{len(missing)} drawn keys are not in the rows, such as {missing[0]}")
    return [by_key[key] for key in sample_info["keys"]]


# ---------------------------------------------------------------------------- the message and the reply


def hosted_message(row):
    """Our models' message with one more line asking for the letter of one move only."""
    return pb.user_message(row) + "\n" + REPLY_LINE


def request_body(model, message):
    return {
        "model": model,
        "messages": [{"role": "user", "content": message}],
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "reasoning": dict(REASONING),
        "usage": {"include": True},
        "provider": {"max_price": dict(MAX_PRICE[model])},
    }


_EDGES = " \t\r\n*_`'\""
_LEAD = re.compile(
    r"(?i:(?:the\s+)?(?:answer|best move|move|option|letter)\s*(?:is)?\s*[:\-]?\s*)?"  # an optional lead-in
    r"\(?([A-D])\)?"  # a capital letter, perhaps in brackets
    r"(?=$|[.):,]|\s*[-\u2013\u2014(]|\s*\n)"  # then the end, a stop, a dash, a bracket or a new line
)


def parse_reply(text, move_count):
    """The index of the move a reply names, or None for an invalid reply.

    A reply names a move when, once spaces, quotes and bold marks are stripped, it is one letter
    ('B', 'b', '(B)', 'B.'), or it opens with a capital letter that a stop, a bracket, a dash or a
    new line ends ('B. Call', 'C (Raise 10)', 'Answer: B'), and that letter is one of the
    decision's letters. 'A call' and 'Bet' name no letter."""
    if not isinstance(text, str):
        return None
    core = text.strip(_EDGES)
    bare = core.strip("().[]:")
    if len(bare) == 1:
        letter = bare.upper()
    else:
        match = _LEAD.match(core)
        letter = match.group(1) if match else None
    if letter is None or letter not in pb.LETTERS[:move_count]:
        return None
    return pb.LETTERS.index(letter)


# ---------------------------------------------------------------------------- the requests


def http_post(url, body, key, timeout=REQUEST_TIMEOUT):
    """One POST; returns (status, the reply's JSON). A network failure gives status None."""
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    return _send(request, timeout)


def http_get(url, key, timeout=REQUEST_TIMEOUT):
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"}, method="GET")
    return _send(request, timeout)


def _send(request, timeout):
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        try:
            payload = json.loads(error.read().decode("utf-8"))
        except (ValueError, OSError, http.client.HTTPException):
            payload = {"error": {"code": error.code, "message": str(error.reason)}}
        return error.code, payload
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, http.client.HTTPException) as error:
        return None, {"error": {"code": None, "message": f"{type(error).__name__}: {error}"}}


def read_key(environ=None, key_file=None):
    """The OpenRouter key from the environment, else from a file of NAME=value lines; None if neither."""
    environ = os.environ if environ is None else environ
    if environ.get(KEY_VARIABLE, "").strip():
        return environ[KEY_VARIABLE].strip()
    if key_file and Path(key_file).is_file():
        for line in Path(key_file).read_text(encoding="utf-8").splitlines():
            name, sep, value = line.strip().removeprefix("export ").partition("=")
            if sep and name.strip() == KEY_VARIABLE and value.strip().strip("'\""):
                return value.strip().strip("'\"")
    return None


def _error_of(status, payload, choice):
    error = payload.get("error") or choice.get("error")
    if error is None and status != 200:
        error = {"code": status, "message": "no error text"}
    if error is None:
        return None
    if not isinstance(error, dict):
        return {"code": status, "message": str(error)[:500]}
    return {"code": error.get("code", status), "message": str(error.get("message", ""))[:500]}


def call_record(model, row, status, payload, seconds, start_utc):
    """One line of calls.jsonl: the decision, what was billed and what came back."""
    payload = payload if isinstance(payload, dict) else {}
    choices = payload.get("choices") or [{}]
    choice = choices[0] if isinstance(choices[0], dict) else {}
    message = choice.get("message") or {}
    usage = payload.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    reply = message.get("content")
    reasoning_text = message.get("reasoning") or ""
    moves = [pb.move_text(move) for move in row["moves"]]
    error = _error_of(status, payload, choice)
    return {
        "key": row["key"],
        "model": model,
        "phase": row["phase"],
        "street": row["street"],
        "moves": moves,
        "gold_index": row["gold_index"],
        "start_utc": start_utc,
        "seconds": seconds,
        "status": status,
        "error": error,
        "generation_id": payload.get("id"),
        "provider": payload.get("provider"),
        "served_model": payload.get("model"),
        "input_tokens": usage.get("prompt_tokens"),
        "output_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": details.get("reasoning_tokens"),
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "cost_usd": usage.get("cost"),
        "cost_source": "reply" if usage.get("cost") is not None else None,
        "cost_reserve_usd": 0.0,
        "finish_reason": choice.get("finish_reason"),
        "reply": reply,
        "reasoning_text_chars": len(reasoning_text) if isinstance(reasoning_text, str) else 0,
        "chosen_index": None if error else parse_reply(reply, len(moves)),
    }


def fill_from_generation(record, key, get, sleep, tries=GENERATION_TRIES):
    """When the reply lacks its cost or provider, read them from OpenRouter's generation record."""
    if record["generation_id"] is None:
        return record
    for attempt in range(tries):
        sleep(1.0 + attempt)
        status, payload = get(GENERATION_URL + str(record["generation_id"]), key)
        data = (payload or {}).get("data") if status == 200 else None
        if data and data.get("total_cost") is not None:
            if record["cost_usd"] is None:
                record["cost_usd"] = data["total_cost"]
                record["cost_source"] = "generation record"
            if record["provider"] is None:
                record["provider"] = data.get("provider_name")
            if record["reasoning_tokens"] is None and data.get("native_tokens_reasoning") is not None:
                record["reasoning_tokens"] = data["native_tokens_reasoning"]
            return record
    return record


def succeeded(record):
    return record["error"] is None


def reasoning_seen(record):
    return (record.get("reasoning_tokens") or 0) > 0 or (record.get("reasoning_text_chars") or 0) > 0


def check_first_calls(records, check_calls=CHECK_CALLS, max_invalid=CHECK_MAX_INVALID):
    """The reasons a model's first replies fail the check; empty when they pass."""
    reasons = []
    good = [r for r in records if succeeded(r)]
    if len(good) < check_calls:
        reasons.append(f"{check_calls - len(good)} of the first {check_calls} decisions got no reply")
    if any(reasoning_seen(r) for r in records):
        reasons.append("reasoning billed or returned")
    if any(r["cost_usd"] is None for r in good):
        reasons.append("a reply without a cost figure")
    if any((r["output_tokens"] or 0) > MAX_TOKENS for r in good):
        reasons.append(f"more than {MAX_TOKENS} output tokens")
    invalid = sum(r["chosen_index"] is None for r in good)
    if invalid > max_invalid:
        reasons.append(f"{invalid} invalid replies in {len(good)}")
    return reasons


# ---------------------------------------------------------------------------- the run


class Trial:
    """Sends the drawn decisions, one request at a time, under the stop rules; resumable."""

    def __init__(self, sample, out, key, *, post=http_post, get=http_get, progress=None, models=RUN_ORDER,
                 cap=COST_CAP_USD, check_calls=CHECK_CALLS, sleep=time.sleep, clock=time.perf_counter,
                 retry_models=()):
        self.sample, self.out, self.key = sample, Path(out), key
        self.post, self.get, self.sleep, self.clock = post, get, sleep, clock
        self.progress = Path(progress) if progress else None
        self.models, self.cap, self.check_calls = tuple(models), cap, check_calls
        self.calls_path = self.out / CALLS_NAME
        self.records = read_jsonl(self.calls_path) if self.calls_path.exists() else []
        self.stopped = {}  # model -> why it stopped
        self.stopped_all = None
        self.errors_in_a_row = Counter()
        self.errors_this_run = 0  # failed requests in earlier runs stay in the record but do not count here
        for model in self.models:
            mine = self.model_records(model)
            last = mine[-ERRORS_IN_A_ROW:]
            if any(reasoning_seen(r) for r in mine):
                self.stopped[model] = "reasoning billed or returned (an earlier run)"
            elif model not in retry_models and len(last) == ERRORS_IN_A_ROW and all(r["status"] == 400 for r in last):
                # the request itself was refused, so the same request would be refused again
                self.stopped[model] = f"{ERRORS_IN_A_ROW} requests refused with status 400 (an earlier run): {last[-1]['error']}"

    # the running figures
    def spent(self):
        """Billed cost, plus a reserve for each request that broke off and may have been billed."""
        return sum((r["cost_usd"] or 0.0) + (r.get("cost_reserve_usd") or 0.0) for r in self.records)

    def model_records(self, model):
        return [r for r in self.records if r["model"] == model]

    def done_keys(self, model):
        return {r["key"] for r in self.model_records(model) if succeeded(r)}

    def next_call_bound(self, model):
        costs = [r["cost_usd"] for r in self.model_records(model) if r["cost_usd"]]
        return 2 * max(costs) if costs else FIRST_CALL_BOUND_USD

    def write_progress(self, note=""):
        if self.progress is None:
            return
        lines = [f"{utc_now()} large-model poker trial{': ' + note if note else ''}"]
        for model in self.models:
            mine = [r for r in self.model_records(model) if succeeded(r)]
            invalid = sum(r["chosen_index"] is None for r in mine)
            cost = sum(r["cost_usd"] or 0.0 for r in self.model_records(model))
            line = (f"{model}: {len(mine)}/{len(self.sample)} calls done, {cost:.5f} USD so far, "
                    f"{invalid} invalid replies so far")
            if model in self.stopped:
                line += f"; stopped: {self.stopped[model]}"
            lines.append(line)
        total = f"total: {self.spent():.5f} USD of the {self.cap:.2f} USD cap"
        reserve = sum(r.get("cost_reserve_usd") or 0.0 for r in self.records)
        if reserve:
            total += f", {reserve:.5f} USD of it held back for requests that broke off"
        if self.stopped_all:
            total += f"; everything stopped: {self.stopped_all}"
        lines.append(total)
        self.progress.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.progress.with_suffix(self.progress.suffix + ".tmp")
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        tmp.replace(self.progress)

    def _append(self, record):
        self.records.append(record)
        with open(self.calls_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def may_call(self, model):
        if self.stopped_all or model in self.stopped:
            return False
        bound = self.next_call_bound(model)
        if self.spent() + bound > self.cap:
            self.stopped_all = (f"the running cost {self.spent():.5f} USD and the next call's bound "
                                f"{bound:.5f} USD would pass the {self.cap:.2f} USD cap")
            return False
        return True

    def send(self, model, row):
        """One decision, retried after failures until ERRORS_IN_A_ROW in a row; True if it got a reply."""
        while self.may_call(model):
            start_utc = utc_now()
            started = self.clock()
            status, payload = self.post(CHAT_URL, request_body(model, hosted_message(row)), self.key)
            seconds = self.clock() - started
            record = call_record(model, row, status, payload, seconds, start_utc)
            if record["cost_usd"] is None or (succeeded(record) and record["provider"] is None):
                record = fill_from_generation(record, self.key, self.get, self.sleep)
            if status is None and record["cost_usd"] is None:
                # the request broke off (a timeout or a dropped connection) and may still be billed
                record["cost_reserve_usd"] = self.next_call_bound(model)
            self._append(record)
            if succeeded(record):
                self.errors_in_a_row[model] = 0
                if record["cost_usd"] is None:
                    self.stopped_all = f"no cost figure for {model} on {row['key']}"
                elif reasoning_seen(record):
                    self.stopped[model] = (f"reasoning on {row['key']}: {record['reasoning_tokens']} reasoning tokens, "
                                           f"{record['reasoning_text_chars']} characters of reasoning text")
                self.write_progress()
                return True
            self.errors_in_a_row[model] += 1
            self.errors_this_run += 1
            errors = self.errors_this_run
            if status in STOP_ALL_STATUSES:
                self.stopped_all = f"status {status} from OpenRouter: {record['error']['message']}"
            elif errors >= MAX_ERRORS:
                self.stopped_all = f"{errors} failed requests in this run"
            elif self.errors_in_a_row[model] >= ERRORS_IN_A_ROW:
                self.stopped[model] = f"{ERRORS_IN_A_ROW} failed requests in a row; the last: {record['error']}"
            self.write_progress()
            if not (self.stopped_all or model in self.stopped):
                self.sleep(2.0 * self.errors_in_a_row[model])
        return False

    def run_model(self, model, rows):
        for row in rows:
            if row["key"] in self.done_keys(model):
                continue
            if not self.may_call(model):
                return
            self.send(model, row)

    def run(self, phase="full"):
        """The 5-call check on every model, then, for phase 'full', the rest in RUN_ORDER."""
        if phase not in ("check", "full"):
            raise ValueError(f"phase must be check or full, not {phase!r}")
        started = self.clock()
        self.write_progress("starting")
        first = self.sample[: self.check_calls]
        for model in self.models:
            self.run_model(model, first)
            if model in self.stopped or self.stopped_all:
                continue
            firsts = [r for r in self.model_records(model) if r["key"] in {row["key"] for row in first}]
            reasons = check_first_calls(firsts, self.check_calls)
            if reasons:
                self.stopped[model] = "the check of the first replies failed: " + "; ".join(reasons)
            self.write_progress(f"{model}: check done")
        if phase == "full":
            for model in self.models:
                self.run_model(model, self.sample)
                self.write_progress(f"{model}: finished")
        summary = self.summary(phase, self.clock() - started)
        write_json(self.out / RUN_SUMMARY_NAME, summary)
        self.write_progress("check phase finished" if phase == "check" else "finished")
        return summary

    def summary(self, phase, seconds):
        out = {"phase": phase, "finished_utc": utc_now(), "seconds this run": seconds, "cap_usd": self.cap,
               "spent_usd": self.spent(), "stopped everything": self.stopped_all, "models": {}}
        for model in self.models:
            mine = self.model_records(model)
            good = [r for r in mine if succeeded(r)]
            out["models"][model] = {
                "requests": len(mine),
                "decisions answered": len(good),
                "failed requests": len(mine) - len(good),
                "invalid replies": sum(r["chosen_index"] is None for r in good),
                "cost_usd": sum(r["cost_usd"] or 0.0 for r in mine),
                "reasoning tokens": sum(r["reasoning_tokens"] or 0 for r in mine),
                "providers": dict(Counter(r["provider"] for r in good)),
                "stopped": self.stopped.get(model),
            }
        return out


# ---------------------------------------------------------------------------- the scores

_INDEX_CACHE = {}


def _indices(n, samples, seed):
    """The bootstrap samples' redraws of n positions, the same for every model, so the ranges pair."""
    cache_key = (n, samples, seed)
    if cache_key not in _INDEX_CACHE:
        rng = random.Random(seed)
        _INDEX_CACHE[cache_key] = [[rng.randrange(n) for _ in range(n)] for _ in range(samples)]
    return _INDEX_CACHE[cache_key]


def bootstrap_range(values, samples=BOOTSTRAP_SAMPLES, seed=DRAW_SEED, level=0.95):
    """The mean's percentile range over bootstrap samples, as [low, high]; None when values is empty."""
    n = len(values)
    if n == 0:
        return None
    means = sorted(sum(values[i] for i in draw_) / n for draw_ in _indices(n, samples, seed))
    tail = round((1 - level) / 2 * samples)  # 250 of 10,000 samples cut from each end
    return [means[tail], means[samples - tail - 1]]


def outcomes(entry):
    """Exact match, action accuracy and invalid reply for one decision, as 1s and 0s."""
    chosen, gold, moves = entry["chosen_index"], entry["gold_index"], entry["moves"]
    if chosen is None:
        return {"exact": 0, "action": 0, "invalid": 1}
    return {"exact": int(chosen == gold), "action": int(pb.action_of(moves[chosen]) == pb.action_of(moves[gold])),
            "invalid": 0}


def score_entries(entries, samples=BOOTSTRAP_SAMPLES, seed=DRAW_SEED):
    """Exact match, action accuracy and invalid replies over all entries and by phase, with ranges."""
    out = {}
    for group in ("all",) + pb.PHASES:
        chosen = [e for e in entries if group == "all" or e["phase"] == group]
        scores = [outcomes(e) for e in chosen]
        block = {"decisions": len(chosen), "invalid replies": sum(s["invalid"] for s in scores)}
        for name, field in (("exact match", "exact"), ("action accuracy", "action")):
            values = [s[field] for s in scores]
            block[name] = sum(values) / len(values) if values else None
            block[name + " range"] = bootstrap_range(values, samples, seed)
        out[group] = block
    return out


def mean_entries(runs):
    """Per decision, the mean of several runs' exact match and action accuracy (the LoRA seeds)."""
    keys = [e["key"] for e in runs[0]]
    by_run = [{e["key"]: e for e in run} for run in runs]
    out = []
    for key in keys:
        parts = [outcomes(run[key]) for run in by_run]
        first = by_run[0][key]
        out.append({"key": key, "phase": first["phase"],
                    "exact": statistics.fmean(p["exact"] for p in parts),
                    "action": statistics.fmean(p["action"] for p in parts)})
    return out


def score_means(entries, samples=BOOTSTRAP_SAMPLES, seed=DRAW_SEED):
    out = {}
    for group in ("all",) + pb.PHASES:
        chosen = [e for e in entries if group == "all" or e["phase"] == group]
        block = {"decisions": len(chosen), "invalid replies": 0}
        for name, field in (("exact match", "exact"), ("action accuracy", "action")):
            values = [e[field] for e in chosen]
            block[name] = sum(values) / len(values) if values else None
            block[name + " range"] = bootstrap_range(values, samples, seed)
        out[group] = block
    return out


def paired_difference(hosted, reference, samples=BOOTSTRAP_SAMPLES, seed=DRAW_SEED):
    """A hosted model minus a reference on the decisions both answered, with ranges.

    hosted holds entries with chosen and gold indices; reference holds per-decision 'exact' and
    'action' values (a single run's 1s and 0s, or the seeds' means)."""
    ref = {e["key"]: e for e in reference}
    out = {}
    for group in ("all",) + pb.PHASES:
        chosen = [e for e in hosted if (group == "all" or e["phase"] == group) and e["key"] in ref]
        block = {"decisions": len(chosen)}
        for name, field in (("exact match", "exact"), ("action accuracy", "action")):
            values = [outcomes(e)[field] - ref[e["key"]][field] for e in chosen]
            block[name] = sum(values) / len(values) if values else None
            block[name + " range"] = bootstrap_range(values, samples, seed)
        out[group] = block
    return out


def hosted_entries(records, sample):
    """Each drawn decision's last successful reply from one model, in the sample's order."""
    last = {}
    for record in records:
        if succeeded(record):
            last[record["key"]] = record
    return [last[row["key"]] for row in sample if row["key"] in last]


def our_entries(predictions, sample):
    """Our model's predictions on the drawn decisions; stops unless each matches its row."""
    by_key = {p["key"]: p for p in predictions}
    out = []
    for row in sample:
        p = by_key.get(row["key"])
        if p is None:
            raise ValueError(f"{row['key']} is missing from the predictions")
        moves = [pb.move_text(move) for move in row["moves"]]
        if p["moves"] != moves or p["gold_index"] != row["gold_index"] or p["phase"] != row["phase"]:
            raise ValueError(f"{row['key']}: the predictions' moves or gold answer differ from the rows file")
        out.append(p)
    return out


def rule_entries(rows, sample):
    """Two heuristic rules on the drawn decisions, as entries: batch 5's most-common-move rule (the
    listed move whose kind the solver chose most often in the training draw) and the first listed
    move, letter A."""
    counts = pb.kind_counts(pb.examples(pb.chosen_rows(rows, "train")))
    out = {"most-common-move rule": [], "first listed move": []}
    for row in sample:
        moves = [pb.move_text(move) for move in row["moves"]]
        base = {"key": row["key"], "phase": row["phase"], "moves": moves, "gold_index": row["gold_index"]}
        out["most-common-move rule"].append(dict(base, chosen_index=pb.rule_choice(moves, counts)))
        out["first listed move"].append(dict(base, chosen_index=0))
    return out


def as_reference(entries):
    return [{"key": e["key"], "phase": e["phase"], **outcomes(e)} for e in entries]


def cost_and_time(records, decisions_total=VALIDATION_SIZE):
    """One hosted model's tokens, cost and seconds, and what all 3,300 decisions would take."""
    good = [r for r in records if succeeded(r)]
    if not good:
        return {"decisions answered": 0}
    cost = sum(r["cost_usd"] or 0.0 for r in records)
    seconds = [r["seconds"] for r in good]
    per_decision = cost / len(good)
    mean_seconds = statistics.fmean(seconds)
    return {
        "decisions answered": len(good),
        "failed requests": len(records) - len(good),
        "cost_usd": cost,
        "cost per decision, USD": per_decision,
        "cost per 1,000 decisions, USD": 1000 * per_decision,
        "input tokens": sum(r["input_tokens"] or 0 for r in good),
        "input tokens per decision": statistics.fmean(r["input_tokens"] or 0 for r in good),
        "output tokens": sum(r["output_tokens"] or 0 for r in good),
        "output tokens per decision": statistics.fmean(r["output_tokens"] or 0 for r in good),
        "reasoning tokens": sum(r["reasoning_tokens"] or 0 for r in records),
        "seconds per decision, mean": mean_seconds,
        "seconds per decision, median": statistics.median(seconds),
        "seconds per decision, longest": max(seconds),
        "providers": dict(Counter(r["provider"] for r in good)),
        "cost sources": dict(Counter(r["cost_source"] for r in good)),
        "finish reasons": dict(Counter(r["finish_reason"] for r in good)),
        f"all {decisions_total:,} decisions at these rates": {
            "cost_usd": per_decision * decisions_total,
            "minutes, one request at a time": mean_seconds * decisions_total / 60,
            "minutes, 4 requests at a time": mean_seconds * decisions_total / 60 / 4,
        },
    }


def our_cost_and_time(entries):
    seconds = [e["seconds"] for e in entries if e.get("seconds") is not None]
    if not seconds:
        return {}
    mean_seconds = statistics.fmean(seconds)
    return {"seconds per decision, mean": mean_seconds,
            "cost per 1,000 decisions, USD (L4 time)": 1000 * mean_seconds * L4_USD_PER_HOUR / 3600}


# EcoLogits names: the model as EcoLogits lists it and its host. EcoLogits 0.12.0 does not list
# Qwen3.5 397B A17B; its estimate uses EcoLogits' own formula with the model's published sizes,
# 17 billion weights used per word piece of 397 billion, and EcoLogits' defaults for open models.
ECOLOGITS_NAMES = {
    "anthropic/claude-opus-5.5": ("anthropic/claude-opus-5-5", "anthropic"),
    "google/gemma-4-26b-a4b-it": ("google/gemma-4-26b-a4b-it", "google"),
}
ECOLOGITS_SIZES = {"qwen/qwen3.5-397b-a17b": (17, 397)}  # billions of weights: used per word piece, in all


def energy_estimator():
    """A function (model, output tokens, seconds) -> (kWh low, kWh high), or None without EcoLogits."""
    try:
        import warnings

        from ecologits.electricity_mix_repository import electricity_mixes
        from ecologits.estimations import text_impacts
        from ecologits.impacts.llm import compute_llm_impacts
        from ecologits.tracers.utils import PROVIDER_CONFIG_MAP
    except ImportError:
        return None

    def bounds(value):
        return (getattr(value, "min", value), getattr(value, "max", value))

    def estimate(model, output_tokens, seconds):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if model in ECOLOGITS_NAMES:
                name, provider = ECOLOGITS_NAMES[model]
                result = text_impacts(name, 0, int(output_tokens or 0), provider=provider,
                                      request_latency=seconds if seconds and seconds > 0 else None)
                if result.energy is None:
                    return None
                return bounds(result.energy.value)
            if model in ECOLOGITS_SIZES:
                active, total = ECOLOGITS_SIZES[model]
                config = PROVIDER_CONFIG_MAP["huggingface_hub"]
                mix = electricity_mixes.find_electricity_mix(zone=config.datacenter_location)
                impacts = compute_llm_impacts(
                    model_active_parameter_count=active, model_total_parameter_count=total,
                    output_token_count=int(output_tokens or 0), request_latency=seconds if seconds and seconds > 0 else None,
                    if_electricity_mix_adpe=mix.adpe, if_electricity_mix_pe=mix.pe, if_electricity_mix_gwp=mix.gwp,
                    if_electricity_mix_wue=mix.wue, datacenter_pue=config.datacenter_pue,
                    datacenter_wue=config.datacenter_wue)
                return bounds(impacts.energy.value)
        return None

    return estimate


def energy_of(records, estimate):
    if estimate is None:
        return None
    lows, highs, missing = [], [], 0
    for record in records:
        if not succeeded(record):
            continue
        value = estimate(record["model"], record["output_tokens"], record["seconds"])
        if value is None:
            missing += 1
            continue
        lows.append(value[0])
        highs.append(value[1])
    if not lows:
        return {"calls estimated": 0, "calls without an estimate": missing}
    return {"calls estimated": len(lows), "calls without an estimate": missing,
            "kWh, all calls": [sum(lows), sum(highs)],
            "Wh per 1,000 decisions": [1e6 * statistics.fmean(lows), 1e6 * statistics.fmean(highs)]}


def score(sample, records, ours, *, samples=BOOTSTRAP_SAMPLES, seed=DRAW_SEED, estimate=None, models=MODELS,
          rules=None):
    """Every number of the trial's report. ours maps a name to its predictions on the whole set.

    A hosted model that stopped part way is scored on the decisions it answered. Its block then
    lists the decisions it did not answer and scores our models on the decisions it did, so that
    every comparison uses the same decisions; its paired differences use them too."""
    out = {"decisions": len(sample), "bootstrap samples": samples, "seed": seed,
           "drawn by phase": dict(Counter(row["phase"] for row in sample)),
           "hosted models": {}, "our models": {}, "heuristic rules": {}, "paired differences": {}}
    hosted = {}
    for model in models:
        mine = [r for r in records if r["model"] == model]
        entries = hosted_entries(mine, sample)
        hosted[model] = entries
        answered = {e["key"] for e in entries}
        block = {"decisions drawn": len(sample), "decisions answered": len(entries),
                 "decisions not answered": [row["key"] for row in sample if row["key"] not in answered],
                 "scores": score_entries(entries, samples, seed), "cost and time": cost_and_time(mine)}
        if estimate is not None:
            block["energy (EcoLogits estimate)"] = energy_of(mine, estimate)
        out["hosted models"][model] = block
    refs = {}
    lora = []
    for name, predictions in ours.items():
        entries = our_entries(predictions, sample)
        out["our models"][name] = {"scores": score_entries(entries, samples, seed),
                                   "cost and time": our_cost_and_time(entries)}
        refs[name] = as_reference(entries)
        if name.startswith("lora_4bit_seed"):
            lora.append(entries)
    for name, entries in (rules or {}).items():
        out["heuristic rules"][name] = {"scores": score_entries(entries, samples, seed)}
        refs[name] = as_reference(entries)
    if lora:
        means = mean_entries(lora)
        out["our models"]["lora_4bit_mean"] = {"seeds": len(lora), "scores": score_means(means, samples, seed)}
        refs["lora_4bit_mean"] = means
    for model, entries in hosted.items():
        if len(entries) < len(sample):
            same = [row for row in sample if row["key"] in {e["key"] for e in entries}]
            block = out["hosted models"][model]["our models on the same decisions"] = {}
            for name, predictions in ours.items():
                block[name] = score_entries(our_entries(predictions, same), samples, seed)
            if lora:
                block["lora_4bit_mean"] = score_means([m for m in refs["lora_4bit_mean"] if m["key"] in
                                                       {row["key"] for row in same}], samples, seed)
            same_keys = {row["key"] for row in same}
            out["hosted models"][model]["heuristic rules on the same decisions"] = {
                name: score_entries([e for e in rule if e["key"] in same_keys], samples, seed)
                for name, rule in (rules or {}).items()
            }
        out["paired differences"][model] = {
            f"{model} minus {name}": paired_difference(entries, refs[name], samples, seed)
            for name in ("untrained", "lora_4bit_mean", "most-common-move rule") if name in refs
        }
    if estimate is None:
        out["energy"] = "EcoLogits is not installed in this Python; no energy estimate"
    return out


def write_manifest(folder):
    folder = Path(folder)
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.name != MANIFEST_NAME and not p.name.endswith(".tmp"))
    manifest = {p.name: sha256_file(p) for p in files}
    write_json(folder / MANIFEST_NAME, manifest)
    return manifest


def table(scores):
    """A plain-text table of exact match, action accuracy and invalid replies, in percent."""
    lines = [f"{'model':42} {'n':>4} {'exact match, 95% range':>26} {'action accuracy, 95% range':>28} {'invalid':>8}"]

    def row(name, block):
        b = block["all"]
        if not b["decisions"]:
            return f"{name:42} {0:>4}"
        e, er, a, ar = b["exact match"], b["exact match range"], b["action accuracy"], b["action accuracy range"]
        return (f"{name:42} {b['decisions']:>4} {100 * e:>8.1f} ({100 * er[0]:5.1f} to {100 * er[1]:5.1f})"
                f" {100 * a:>10.1f} ({100 * ar[0]:5.1f} to {100 * ar[1]:5.1f}) {b['invalid replies']:>8}")

    for name, block in scores["hosted models"].items():
        lines.append(row(name, block["scores"]))
    for name, block in scores["our models"].items():
        lines.append(row(name, block["scores"]))
    for name, block in scores.get("heuristic rules", {}).items():
        lines.append(row(name, block["scores"]))
    for name, block in scores["hosted models"].items():
        if block["decisions answered"] < block["decisions drawn"]:
            lines.append(f"{name} answered {block['decisions answered']} of {block['decisions drawn']} drawn "
                         "decisions; scores.json scores our models and the heuristic rules on the same ones")
    return "\n".join(lines)


# ---------------------------------------------------------------------------- the command line


def load_rows(path, expected_sha256):
    digest = sha256_file(path)
    if expected_sha256 and digest != expected_sha256:
        raise SystemExit(f"the rows file's SHA-256 is {digest}, not batch 5's {expected_sha256}")
    rows = pb.read_rows(path)
    pb.check_rows(rows)
    return rows, digest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("draw", "run", "score"):
        p = sub.add_parser(name)
        p.add_argument("--rows", required=True, help="batch 5's rows file")
        p.add_argument("--out", required=True, help="the trial's results folder, outside git")
        p.add_argument("--rows-sha256", default=ROWS_SHA256, help="the rows file's expected SHA-256")
    draw_p = sub.choices["draw"]
    draw_p.add_argument("--size", type=int, default=DRAW_SIZE)
    draw_p.add_argument("--seed", type=int, default=DRAW_SEED)
    run_p = sub.choices["run"]
    run_p.add_argument("--progress", help="a file the run overwrites with one line per model after every call")
    run_p.add_argument("--phase", choices=("check", "full"), default="full")
    run_p.add_argument("--key-file", help=f"a file holding {KEY_VARIABLE}=..., read when the variable is unset")
    run_p.add_argument("--cap", type=float, default=COST_CAP_USD, help="the spending cap in USD for all calls")
    run_p.add_argument("--retry-model", action="append", default=[], choices=MODELS,
                       help="send again to a model that an earlier run left refused with status 400")
    score_p = sub.choices["score"]
    score_p.add_argument("--ours", action="append", default=[], metavar="NAME=PREDICTIONS",
                         help="our model's predictions.jsonl; names starting lora_4bit_seed are averaged")
    score_p.add_argument("--samples", type=int, default=BOOTSTRAP_SAMPLES)
    args = ap.parse_args(argv)

    out = Path(args.out)
    rows, digest = load_rows(args.rows, args.rows_sha256)
    if args.command == "draw":
        out.mkdir(parents=True, exist_ok=True)
        if (out / SAMPLE_NAME).exists():
            raise SystemExit(f"{out / SAMPLE_NAME} exists; the draw is made once")
        sample = draw(rows, args.size, args.seed)
        info = sample_record(rows, sample, digest, args.seed)
        write_json(out / SAMPLE_NAME, info)
        print(json.dumps({k: v for k, v in info.items() if k != "keys"}, indent=1))
        return 0

    info = json.loads((out / SAMPLE_NAME).read_text(encoding="utf-8"))
    if info["rows_sha256"] != digest:
        raise SystemExit("the sample was drawn from another rows file")
    sample = sample_rows(rows, info)

    if args.command == "run":
        if args.cap > COST_CAP_USD:
            raise SystemExit(f"the cap may not exceed {COST_CAP_USD} USD")
        key = read_key(key_file=args.key_file)
        if not key:
            print(f"no OpenRouter key: set {KEY_VARIABLE} or pass --key-file; no request was sent", file=sys.stderr)
            return 2
        summary = Trial(sample, out, key, progress=args.progress, cap=args.cap,
                        retry_models=tuple(args.retry_model)).run(args.phase)
        print(json.dumps(summary, indent=1))
        return 0 if not summary["stopped everything"] else 1

    records = read_jsonl(out / CALLS_NAME) if (out / CALLS_NAME).exists() else []
    ours = {}
    for item in args.ours:
        name, sep, path = item.partition("=")
        if not sep:
            raise SystemExit(f"--ours takes NAME=PREDICTIONS, not {item!r}")
        ours[name] = read_jsonl(path)
    estimate = energy_estimator()
    result = score(sample, records, ours, samples=args.samples, estimate=estimate, rules=rule_entries(rows, sample))
    result["inputs"] = {"rows_sha256": digest, "calls_sha256": sha256_file(out / CALLS_NAME) if records else None,
                        "predictions_sha256": {item.partition("=")[0]: sha256_file(item.partition("=")[2])
                                               for item in args.ours}}
    write_json(out / SCORES_NAME, result)
    write_manifest(out)
    print(table(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
