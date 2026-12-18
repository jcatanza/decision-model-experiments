"""Score large hosted models, untrained, on a draw of batch 5's poker validation decisions.

Batch 5 trains Qwen3.5-4B on PokerBench. This script asks large models on OpenRouter the same
questions, with no training, so that their scores can sit beside ours. Each hosted model reads the
message our models read (PokerBench's prompt, the legal moves as letters A to D and the line asking
for the letter of the best move) with one more line asking for the letter of one move only. It
writes a reply; the reply's letter is its move. Three steps read the letter, and the first that finds a
legal one settles it: a letter alone on the last line, a letter alone on the first line, then the
start rule, which takes a letter that opens the reply. A reply that the token limit cut off skips the
first step, because its last line may be a sentence cut short. A reply that names no legal move is an
invalid reply, and it counts as wrong.

Three steps, from the repository root:

    python3 -I decision_model/hosted_poker_scoring.py draw --rows <rows file> --out <folder>
    python3 -I decision_model/hosted_poker_scoring.py run --rows <rows file> --out <folder> \\
        --progress <progress file> [--phase check|full] [--key-file <file holding OPENROUTER_API_KEY=...>]
    uvx --offline --with ecologits python -I decision_model/hosted_poker_scoring.py score \\
        --rows <rows file> --out <folder> --ours untrained=<predictions.jsonl> \\
        --ours lora_4bit_seed3407=<predictions.jsonl> ...

draw picks the decisions: DRAW_SIZE validation decisions, drawn with seed 3407 within pre-flop and
post-flop, so the draw keeps the validation set's share of each. It writes sample.json. --exclude
names an earlier draw's sample.json, whose decisions the new draw leaves out.

run sends the drawn decisions to each model, one request at a time, with temperature 0, at most
10 output tokens and OpenRouter's reasoning setting off. Claude Opus 5.5 is the exception, because
OpenRouter refuses it with reasoning off: it runs at reasoning effort low, with at most 2,000 output
tokens (its reasoning and its answer together) and no temperature, which it does not take.

--phase check sends only the first 5 to each model and checks them; --phase full (the default) also
sends the rest. A model goes first through its 5-call check, then the models run in RUN_ORDER,
cheapest first, so that the spending cap would stop the dearest model and not the others. Every
call, failed or not, goes into calls.jsonl as it ends, so a second run resumes where the first
stopped and never sends again a decision that got a reply; a failed request is retried, up to
ERRORS_IN_A_ROW in a row. A model that an earlier run left with ERRORS_IN_A_ROW refusals with status
400 stays stopped, unless --retry-model names it. The run stops:

- a model other than Opus, at its first reply that bills any reasoning tokens or returns any
  reasoning text;
- a model, when its first 5 replies fail the check (an error, reasoning from a model other than
  Opus, no cost figure, more output tokens than its limit, or 3 or more invalid replies);
- Opus, when its first 5 calls project that the draw would not fit under the cap, so that it does not
  score only part of the draw; the projection adds the spending so far, the calls to come of every
  model in the run and the most one Opus call could cost;
- Opus alone, when the most its next call could cost does not fit under the cap;
- a model, after ERRORS_IN_A_ROW failed requests in a row;
- everything, when a request is refused for the key or for credit (status 401 or 402), when a
  call's cost cannot be read from OpenRouter, after MAX_ERRORS failed requests in one run, or before a
  call that could carry the running cost past COST_CAP_USD.

Opus's reasoning is billed as output tokens, so one call's cost can vary widely. Each Opus request
in flight therefore holds back the most it could cost: 2,000 output tokens and one input token for
each byte of the longest message, at the dearest price it may use. When those amounts leave no room
under the cap, the next Opus request waits for one in flight to come back. An Opus reply that the
token limit cut off, or that Opus refused, is an invalid reply; the run counts each kind apart.

The cost of each call is OpenRouter's own figure, the usage's cost in the reply, or the generation
record when the reply lacks it. A request that breaks off with no reply (a timeout or a dropped
connection) may still be billed, so it holds back the bound of its model's next call against the
cap. The key comes from --key-file whenever it is given, and otherwise from the environment variable
OPENROUTER_API_KEY. The progress file says which of the two it was. The key is sent only in the
request's header and never written or printed.

score scores each hosted model, and our own models from their saved predictions, on the same
decisions, beside two heuristic rules (batch 5's most-common-move rule and the first listed move):
exact match (the move and its amount), action accuracy (the kind of move) and invalid
replies, over all decisions and for pre-flop and post-flop apart, each with a 95% range from 10,000
bootstrap samples (redraws of the decisions with replacement). It reads every letter again from the
reply's saved text, never from the calls file's own reading, counts the replies each step read and
scores each hosted model under the start rule alone too. For Opus it scores the replies with no
reasoning tokens apart from the rest. It counts exact matches by the solver's kind of move, such as
fold or bet. It adds paired differences against
our untrained model, the mean of our LoRA seeds, the heuristic rules and the other hosted models,
each hosted model's cost, tokens and seconds, what all 3,300 validation decisions would cost at the
same rates and, where EcoLogits is installed, its energy estimate for each call. It writes
scores.json and sha256.json, the SHA-256 of every file in the folder. --other-calls names another
run's calls.jsonl on the same decisions; the hosted models that answered nothing in this folder are then
scored from it. --join names another folder of this script, with decisions that this folder lacks. It
scores both folders' decisions as one set into scores_joined.json, and sets this folder's exact match
beside the other's.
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
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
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
# Models that OpenRouter refuses with reasoning off. Each gets these settings in place of the three
# above; its reasoning is expected, is billed as output tokens and counts toward max_tokens.
REASONING_SETTINGS = {"anthropic/claude-opus-5.5": {"reasoning": {"effort": "low"}, "max_tokens": 2000}}
MESSAGE_OVERHEAD_TOKENS = 500  # allowed on top of the message's bytes when bounding a call's input tokens
CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
GENERATION_URL = "https://openrouter.ai/api/v1/generation?id="
REQUEST_TIMEOUT = 120  # seconds

CHECK_CALLS = 5
CHECK_MAX_INVALID = 2  # the check fails at 3 or more invalid replies in 5
COST_CAP_USD = 0.30  # the trial's cap
MAX_CAP_USD = 2.80  # Joseph's cap for Opus on 400 more decisions (18 December 2026, request 365)
MAX_WORKERS = 4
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
JOINED_SCORES_NAME = "scores_joined.json"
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


def draw(rows, size=DRAW_SIZE, seed=DRAW_SEED, exclude=()):
    """The drawn validation rows, in the rows file's order: a draw within each phase, seeded. The draw
    keeps the whole validation set's phase shares and leaves out the keys in exclude."""
    validation = pb.chosen_rows(rows, "validation")
    exclude = set(exclude)
    if not exclude <= {row["key"] for row in validation}:
        raise ValueError("the excluded keys are not all validation decisions of these rows")
    counts = phase_counts(Counter(row["phase"] for row in validation), size)
    rng = random.Random(seed)
    keys = set()
    for phase in pb.PHASES:
        left = [row["key"] for row in validation if row["phase"] == phase and row["key"] not in exclude]
        if counts[phase] > len(left):
            raise ValueError(f"{counts[phase]} {phase} decisions wanted, {len(left)} left")
        keys.update(rng.sample(left, counts[phase]))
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
    if model in REASONING_SETTINGS:
        settings = REASONING_SETTINGS[model]
        return {
            "model": model,
            "messages": [{"role": "user", "content": message}],
            "max_tokens": settings["max_tokens"],
            "reasoning": dict(settings["reasoning"]),
            "usage": {"include": True},
            "provider": {"max_price": dict(MAX_PRICE[model]), "require_parameters": True},
        }
    return {
        "model": model,
        "messages": [{"role": "user", "content": message}],
        "temperature": TEMPERATURE,
        "max_tokens": MAX_TOKENS,
        "reasoning": dict(REASONING),
        "usage": {"include": True},
        "provider": {"max_price": dict(MAX_PRICE[model])},
    }


def output_limit(model):
    return REASONING_SETTINGS[model]["max_tokens"] if model in REASONING_SETTINGS else MAX_TOKENS


def worst_case_usd(model, messages):
    """The most one request could cost: every output token used, and one input token for each byte of
    the longest message (a token covers at least one byte), at the dearest price the model may use."""
    input_tokens = max((len(m.encode("utf-8")) for m in messages), default=0) + MESSAGE_OVERHEAD_TOKENS
    price = MAX_PRICE[model]
    return (input_tokens * price["prompt"] + output_limit(model) * price["completion"]) / 1e6


_EDGES = " \t\r\n*_`'\""
_LEAD = re.compile(
    r"(?i:(?:the\s+)?(?:answer|best move|move|option|letter)\s*(?:is)?\s*[:\-]?\s*)?"  # an optional lead-in
    r"\(?([A-D])\)?"  # a capital letter, perhaps in brackets
    r"(?=$|[.):,]|\s*[-\u2013\u2014(]|\s*\n)"  # then the end, a stop, a dash, a bracket or a new line
)


def parse_reply(text, move_count):
    """The index of the move a reply names, or None for an invalid reply."""
    return read_reply(text, move_count)[0]


def read_reply(text, move_count, cut_off=False):
    """The move's index and the step that read it, the first of READING_STEPS to find a legal letter. A
    reply that the token limit cut off skips the last-line step: its last line may be a cut sentence."""
    for step, read in READING_STEPS.items():
        index = None if cut_off and step == LAST_LINE else read(text, move_count)
        if index is not None:
            return index, step
    return None, None


def _letter_alone(text, line, move_count):
    """The move whose capital letter stands alone on a line, once spaces, quotes, bold marks, brackets
    and end punctuation are stripped; None otherwise. line counts the lines that are not empty."""
    lines = [each for each in text.splitlines() if each.strip()] if isinstance(text, str) else []
    letter = lines[line].strip(_EDGES + "\u201c\u201d\u2018\u2019()[].,:;!") if lines else ""
    return pb.LETTERS.index(letter) if len(letter) == 1 and letter in pb.LETTERS[:move_count] else None


def last_line_letter(text, move_count):
    return _letter_alone(text, -1, move_count)


def first_line_letter(text, move_count):
    return _letter_alone(text, 0, move_count)


def start_letter(text, move_count):
    """The index of the move that the reply's start names, or None.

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


LAST_LINE, FIRST_LINE, START_RULE = "last line", "first line", "start rule"
# The order in which the steps read a reply, fixed before the 400 further decisions (request 365).
READING_STEPS = {LAST_LINE: last_line_letter, FIRST_LINE: first_line_letter, START_RULE: start_letter}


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
    """The OpenRouter key: from key_file, a file of NAME=value lines, whenever one is given, else from
    the environment. None when the source holds no key: a key file that lacks one never falls back to
    the environment, which may hold a different key."""
    if key_file:
        for line in Path(key_file).read_text(encoding="utf-8").splitlines() if Path(key_file).is_file() else []:
            name, sep, value = line.strip().removeprefix("export ").partition("=")
            if sep and name.strip() == KEY_VARIABLE and value.strip().strip("'\""):
                return value.strip().strip("'\"")
        return None
    environ = os.environ if environ is None else environ
    return environ.get(KEY_VARIABLE, "").strip() or None


def key_source(key_file):
    return "key file" if key_file else "environment variable"


def _error_of(status, payload, choice):
    error = payload.get("error") or choice.get("error")
    if error is None and status != 200:
        error = {"code": status, "message": "no error text"}
    if error is None:
        return None
    if not isinstance(error, dict):
        return {"code": status, "message": str(error)[:500]}
    return {"code": error.get("code", status), "message": str(error.get("message", ""))[:500]}


CUT_OFF, REFUSED = "cut off at the token limit", "refused by the model"


def _no_letter_cause(finish_reason, native, message):
    """Why a reasoning model's reply can hold no letter: the token limit cut it off, or it refused."""
    if "refusal" in (finish_reason, native) or finish_reason == "content_filter" or message.get("refusal"):
        return REFUSED
    return CUT_OFF if hit_token_limit(finish_reason, native) else None


def hit_token_limit(finish_reason, native):
    return finish_reason == "length" or native == "max_tokens"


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
    native = choice.get("native_finish_reason")
    cause = _no_letter_cause(choice.get("finish_reason"), native, message) if model in REASONING_SETTINGS else None
    return read_choice({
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
        "native_finish_reason": native,
        "reply": reply,
        "reasoning_text_chars": len(reasoning_text) if isinstance(reasoning_text, str) else 0,
        "no_letter_cause": cause,
    })


def read_choice(record):
    """The record with the move its saved reply names and the step that read it."""
    if record["error"] or record.get("no_letter_cause"):
        index, step = None, None
    else:
        cut_off = hit_token_limit(record.get("finish_reason"), record.get("native_finish_reason"))
        index, step = read_reply(record["reply"], len(record["moves"]), cut_off)
    return dict(record, chosen_index=index, letter_read_by=step)


def read_calls(path):
    """A calls file's records, each letter read again from its saved reply; the file stays as it is."""
    return [read_choice(record) for record in read_jsonl(path)]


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


def unwanted_reasoning(record):
    return reasoning_seen(record) and record["model"] not in REASONING_SETTINGS


def invalid_causes(records):
    """Invalid replies by cause; older calls files hold no cause."""
    causes = Counter(r.get("no_letter_cause") or "no legal letter" for r in records
                     if succeeded(r) and r["chosen_index"] is None)
    return {cause: causes[cause] for cause in (CUT_OFF, REFUSED, "no legal letter")}


def step_counts(records):
    counts = Counter(r.get("letter_read_by") for r in records)
    return {step: counts[step] for step in READING_STEPS}


def check_first_calls(records, check_calls=CHECK_CALLS, max_invalid=CHECK_MAX_INVALID):
    """The reasons a model's first replies fail the check; empty when they pass."""
    reasons = []
    good = [r for r in records if succeeded(r)]
    if len(good) < check_calls:
        reasons.append(f"{check_calls - len(good)} of the first {check_calls} decisions got no reply")
    if any(unwanted_reasoning(r) for r in records):
        reasons.append("reasoning billed or returned")
    if any(r["cost_usd"] is None for r in good):
        reasons.append("a reply without a cost figure")
    over = {output_limit(r["model"]) for r in good if (r["output_tokens"] or 0) > output_limit(r["model"])}
    if over:
        reasons.append(f"more than {max(over)} output tokens")
    invalid = sum(r["chosen_index"] is None for r in good)
    if invalid > max_invalid:
        reasons.append(f"{invalid} invalid replies in {len(good)}")
    return reasons


# ---------------------------------------------------------------------------- the run


class Trial:
    """Sends the drawn decisions, one request at a time or up to MAX_WORKERS at once, under the stop
    rules; resumable. With several at once, a model's first request goes out alone, so its cost is
    known before more follow; after that, each request in flight holds back twice the model's
    dearest call so far against the cap. A model in REASONING_SETTINGS holds back its worst case
    from the first call on, and waits for a request in flight rather than stop at the cap."""

    def __init__(self, sample, out, key, *, post=http_post, get=http_get, progress=None, models=RUN_ORDER,
                 cap=COST_CAP_USD, check_calls=CHECK_CALLS, sleep=time.sleep, clock=time.perf_counter,
                 retry_models=(), workers=1, key_from="not stated"):
        if not 1 <= workers <= MAX_WORKERS:
            raise ValueError(f"workers must be 1 to {MAX_WORKERS}, not {workers}")
        self.sample, self.out, self.key, self.key_from = sample, Path(out), key, key_from
        self.post, self.get, self.sleep, self.clock = post, get, sleep, clock
        self.progress = Path(progress) if progress else None
        self.models, self.cap, self.check_calls, self.workers = tuple(models), cap, check_calls, workers
        self.calls_path = self.out / CALLS_NAME
        self.lock = threading.RLock()
        self.came_back = threading.Condition(self.lock)  # told each time a request is back
        self.worst_case = {model: worst_case_usd(model, [hosted_message(row) for row in sample])
                           for model in REASONING_SETTINGS}
        self.projected = {}  # model in REASONING_SETTINGS -> the draw's cost at its first calls' rate
        self.in_flight = Counter()  # model -> requests sent and not yet back
        self.records = []
        self.answered = {model: set() for model in MODELS}
        self.tally = {model: {"answered": 0, "invalid": 0, "cost": 0.0, "max cost": 0.0} for model in MODELS}
        self.spent_total = 0.0
        self.reserve_total = 0.0
        for record in read_calls(self.calls_path) if self.calls_path.exists() else []:
            self._count(record)
        self.stopped = {}  # model -> why it stopped
        self.stopped_all = None
        self.errors_in_a_row = Counter()
        self.errors_this_run = 0  # failed requests in earlier runs stay in the record but do not count here
        for model in self.models:
            mine = self.model_records(model)
            last = mine[-ERRORS_IN_A_ROW:]
            if any(unwanted_reasoning(r) for r in mine):
                self.stopped[model] = "reasoning billed or returned (an earlier run)"
            elif model not in retry_models and len(last) == ERRORS_IN_A_ROW and all(r["status"] == 400 for r in last):
                # the request itself was refused, so the same request would be refused again
                self.stopped[model] = f"{ERRORS_IN_A_ROW} requests refused with status 400 (an earlier run): {last[-1]['error']}"

    # the running figures, kept as running sums so that thousands of calls stay quick
    def _count(self, record):
        self.records.append(record)
        cost = record["cost_usd"] or 0.0
        tally = self.tally[record["model"]]
        tally["cost"] += cost
        tally["max cost"] = max(tally["max cost"], cost)
        self.spent_total += cost
        self.reserve_total += record.get("cost_reserve_usd") or 0.0
        if succeeded(record) and record["key"] not in self.answered[record["model"]]:
            self.answered[record["model"]].add(record["key"])
            tally["answered"] += 1
            tally["invalid"] += record["chosen_index"] is None

    def spent(self):
        """Billed cost, plus a reserve for each request that broke off and may have been billed."""
        return self.spent_total + self.reserve_total

    def model_records(self, model):
        return [r for r in self.records if r["model"] == model]

    def done_keys(self, model):
        return set(self.answered[model])

    def next_call_bound(self, model):
        if model in self.worst_case:
            return self.worst_case[model]
        top = self.tally[model]["max cost"]
        return 2 * top if top else FIRST_CALL_BOUND_USD

    def cost_to_come(self, model):
        """What a model's unanswered decisions would cost at its mean cost per answer so far."""
        tally = self.tally[model]
        return tally["cost"] / tally["answered"] * (len(self.sample) - tally["answered"]) if tally["answered"] else 0.0

    def write_progress(self, note=""):
        if self.progress is None:
            return
        with self.lock:
            lines = [f"{utc_now()} large-model poker run{': ' + note if note else ''}",
                     f"OpenRouter key from: {self.key_from}"]
            for model in self.models:
                tally = self.tally[model]
                line = (f"{model}: {tally['answered']}/{len(self.sample)} calls done, {tally['cost']:.5f} USD so far, "
                        f"{tally['invalid']} invalid replies so far")
                if model in self.stopped:
                    line += f"; stopped: {self.stopped[model]}"
                lines.append(line)
            total = f"total: {self.spent():.5f} USD of the {self.cap:.2f} USD cap"
            if self.reserve_total:
                total += f", {self.reserve_total:.5f} USD of it held back for requests that broke off"
            if self.stopped_all:
                total += f"; everything stopped: {self.stopped_all}"
            lines.append(total)
            self.progress.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.progress.with_suffix(self.progress.suffix + ".tmp")
            tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
            tmp.replace(self.progress)

    def _append(self, record):
        with self.lock:
            self._count(record)
            with open(self.calls_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
                handle.flush()
                os.fsync(handle.fileno())

    def _claim(self, model):
        """Whether a request to model may go out now; if so, it counts as in flight until it is back."""
        with self.lock:
            while True:
                if self.stopped_all or model in self.stopped:
                    return False
                bound = self.next_call_bound(model)
                held = sum(n * self.next_call_bound(m) for m, n in self.in_flight.items())
                if self.spent() + held + bound <= self.cap or model not in REASONING_SETTINGS or not held:
                    break
                self.came_back.wait()
            if self.spent() + held + bound > self.cap:
                reason = (f"the running cost {self.spent():.5f} USD, {held:.5f} USD held for requests in "
                          f"flight and the next call's bound {bound:.5f} USD would pass the {self.cap:.2f} USD cap")
                if model in REASONING_SETTINGS:  # its worst case is large; a cheaper model's next call may still fit
                    self.stopped[model] = reason
                else:
                    self.stopped_all = reason
                return False
            self.in_flight[model] += 1
            return True

    def may_call(self, model):
        with self.lock:
            if not self._claim(model):
                return False
            self.in_flight[model] -= 1
            return True

    def send(self, model, row):
        """One decision, retried after failures until ERRORS_IN_A_ROW in a row; True if it got a reply."""
        while self._claim(model):
            try:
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
            finally:
                with self.lock:
                    self.in_flight[model] -= 1
                    self.came_back.notify_all()
            with self.lock:
                if succeeded(record):
                    self.errors_in_a_row[model] = 0
                    if record["cost_usd"] is None:
                        self.stopped_all = f"no cost figure for {model} on {row['key']}"
                    elif unwanted_reasoning(record):
                        self.stopped[model] = (f"reasoning on {row['key']}: {record['reasoning_tokens']} reasoning "
                                               f"tokens, {record['reasoning_text_chars']} characters of reasoning text")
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
                pause = 0 if (self.stopped_all or model in self.stopped) else 2.0 * self.errors_in_a_row[model]
            if pause:
                self.sleep(pause)
        return False

    def run_model(self, model, rows):
        rows = [row for row in rows if row["key"] not in self.answered[model]]
        if self.workers == 1:
            for row in rows:
                if not self.may_call(model):
                    return
                self.send(model, row)
            return
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            pending = set()
            for row in rows:
                # one request at a time until a cost for this model is known, then up to self.workers
                while pending and len(pending) >= (self.workers if self.tally[model]["max cost"] else 1):
                    finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in finished:
                        future.result()
                if not self.may_call(model):
                    break
                pending.add(pool.submit(self.send, model, row))
            for future in pending:
                future.result()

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
            elif model in REASONING_SETTINGS and firsts:
                self.projected[model] = sum(r["cost_usd"] or 0.0 for r in firsts) / len(first) * len(self.sample)
                to_come = sum(self.cost_to_come(m) for m in self.models if m not in self.stopped)
                needed = self.spent() + to_come + self.worst_case[model]
                if self.cost_to_come(model) and needed > self.cap:
                    self.stopped[model] = (f"the first {len(first)} decisions project {self.projected[model]:.4f} USD "
                                           f"for all {len(self.sample)}; with the other spending and room for one "
                                           f"call's worst case the run needs {needed:.4f} USD, above the "
                                           f"{self.cap:.2f} USD cap")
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
               "key from": self.key_from, "requests at once": self.workers, "spent_usd": self.spent(),
               "stopped everything": self.stopped_all, "models": {}}
        for model in self.models:
            mine = self.model_records(model)
            good = [r for r in mine if succeeded(r)]
            out["models"][model] = {
                "requests": len(mine),
                "decisions answered": self.tally[model]["answered"],
                "failed requests": len(mine) - len(good),
                "invalid replies": self.tally[model]["invalid"],
                "invalid replies by cause": invalid_causes(good),
                "replies read by each step": step_counts(good),
                "cost_usd": self.tally[model]["cost"],
                "projected cost of the draw, USD": self.projected.get(model),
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


INDEX_REDRAW_LIMIT = 1000  # above this many decisions, the redraws' indices would fill gigabytes


def _multinomial(rng, n, probs):
    """Counts of n draws over len(probs) outcomes, drawn as a chain of binomials."""
    counts, remaining, rest = [], n, 1.0
    for p in probs[:-1]:
        share = min(1.0, max(0.0, p / rest)) if rest > 0 else 0.0
        count = rng.binomialvariate(remaining, share) if remaining else 0
        counts.append(count)
        remaining -= count
        rest -= p
    counts.append(remaining)
    return counts


def _count_redraw_means(values, samples, seed):
    """Bootstrap means drawn through counts: redrawing n decisions with replacement gives each
    distinct value a multinomial count, so drawing the counts gives the same distribution of means
    without holding n indices per sample."""
    n = len(values)
    tally = Counter(values)
    levels = sorted(tally)
    probs = [tally[v] / n for v in levels]
    rng = random.Random(seed)
    return [sum(c * v for c, v in zip(_multinomial(rng, n, probs), levels)) / n for _ in range(samples)]


def bootstrap_means(values, samples=BOOTSTRAP_SAMPLES, seed=DRAW_SEED):
    """The mean of each bootstrap sample. Up to INDEX_REDRAW_LIMIT values, each sample redraws
    positions, the same positions for every model; above it, each sample draws the counts of each
    distinct value (_count_redraw_means)."""
    n = len(values)
    if n <= INDEX_REDRAW_LIMIT:
        return [sum(values[i] for i in draw_) / n for draw_ in _indices(n, samples, seed)]
    return _count_redraw_means(values, samples, seed)


def _percentiles(means, level=0.95):
    means = sorted(means)
    tail = round((1 - level) / 2 * len(means))  # 250 of 10,000 samples cut from each end
    return [means[tail], means[len(means) - tail - 1]]


def bootstrap_range(values, samples=BOOTSTRAP_SAMPLES, seed=DRAW_SEED, level=0.95):
    """The mean's percentile range over bootstrap samples, as [low, high]; None when values is empty."""
    if not values:
        return None
    return _percentiles(bootstrap_means(values, samples, seed), level)


def group_difference(a, b, samples=BOOTSTRAP_SAMPLES, seed=DRAW_SEED, level=0.95):
    """Mean of a minus mean of b, for two groups of different decisions, with a range from
    bootstrap samples drawn apart for each group; None when either group is empty."""
    if not a or not b:
        return None
    diffs = [x - y for x, y in zip(bootstrap_means(a, samples, seed), bootstrap_means(b, samples, seed + 1))]
    return {"difference": sum(a) / len(a) - sum(b) / len(b), "range": _percentiles(diffs, level)}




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


def _spread(values):
    values = list(values)
    return [statistics.fmean(values), statistics.median(values), max(values)]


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
        "reasoning tokens per decision: mean, median, largest": _spread(r["reasoning_tokens"] or 0 for r in good),
        "output tokens per decision: mean, median, largest": _spread(r["output_tokens"] or 0 for r in good),
        "invalid replies by cause": invalid_causes(good),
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


PRECISION_GROUPS = {"int4": "4-bit", "fp4": "4-bit", "fp8": "8-bit", "int8": "8-bit", "bf16": "16-bit",
                    "fp16": "16-bit", "fp32": "32-bit"}


def provider_precisions(endpoint_lists):
    """model -> provider name -> the precision of its offers on OpenRouter's endpoint lists: 4-bit,
    8-bit, 16-bit or 32-bit, or 'not stated' when an offer gives none or two offers differ."""
    out = {}
    for data in endpoint_lists:
        model = data["data"]["id"]
        found = {}
        for endpoint in data["data"]["endpoints"]:
            group = PRECISION_GROUPS.get(endpoint.get("quantization"), "not stated")
            found.setdefault(endpoint["provider_name"], set()).add(group)
        out[model] = {name: groups.pop() if len(groups) == 1 else "not stated" for name, groups in found.items()}
    return out


def by_precision(entries, precisions, samples=BOOTSTRAP_SAMPLES, seed=DRAW_SEED):
    """One hosted model's providers, calls and scores by the precision its providers run, and
    exact match of 4-bit providers minus 8-bit and 16-bit ones."""
    groups = {}
    for e in entries:
        groups.setdefault(precisions.get(e["provider"], "not stated"), []).append(e)
    out = {"providers": {name: {"calls": sum(e["provider"] == name for e in entries),
                                "precision": precisions.get(name, "not stated")}
                         for name in sorted({e["provider"] for e in entries}, key=str)},
           "groups": {}}
    for group, members in sorted(groups.items()):
        out["groups"][group] = score_entries(members, samples, seed)["all"]
    four = [outcomes(e)["exact"] for e in entries if precisions.get(e["provider"]) == "4-bit"]
    more = [outcomes(e)["exact"] for e in entries if precisions.get(e["provider"]) in ("8-bit", "16-bit", "32-bit")]
    out["exact match, 4-bit minus 8-bit or more"] = group_difference(four, more, samples, seed)
    return out


def agreement(records, earlier, models):
    """For each model, how often two runs chose the same move on the decisions both answered."""
    out = {}
    for model in models:
        now = {r["key"]: r for r in records if r["model"] == model and succeeded(r)}
        before = {r["key"]: r for r in earlier if r["model"] == model and succeeded(r)}
        both = [key for key in now if key in before]
        same = sum(now[k]["chosen_index"] == before[k]["chosen_index"] for k in both)
        out[model] = {"decisions in both runs": len(both), "same move": same,
                      "share": same / len(both) if both else None,
                      "exact match, this run": sum(outcomes(now[k])["exact"] for k in both),
                      "exact match, the earlier run": sum(outcomes(before[k])["exact"] for k in both)}
    return out


def reading_block(entries, samples=BOOTSTRAP_SAMPLES, seed=DRAW_SEED):
    """How one hosted model's replies were read: the replies each step read, the scores under the start
    rule alone, the replies that rule cannot read, and each reply it reads as another move."""
    start_only = start_rule_entries(entries)
    pairs = [(e, s["chosen_index"]) for e, s in zip(entries, start_only)]
    unread = [e for e, start in pairs if start is None and e["chosen_index"] is not None]
    return {"replies read by each step": step_counts(entries),
            "replies the start rule cannot read": {"decisions": len(unread),
                                                   "exact matches": sum(outcomes(e)["exact"] for e in unread)},
            "replies the start rule reads as another move": [
                {"key": e["key"], "start rule": start, "read as": e["chosen_index"], "gold": e["gold_index"],
                 "reply": e["reply"]} for e, start in pairs if start not in (None, e["chosen_index"])],
            "scores under the start rule alone": score_entries(start_only, samples, seed)}


def start_rule_entries(entries):
    """The entries as the start rule alone reads them."""
    return [dict(e, chosen_index=None if e.get("no_letter_cause") else start_letter(e["reply"], len(e["moves"])))
            for e in entries]


def own_minus_joined(references, own_keys, samples=BOOTSTRAP_SAMPLES, seed=DRAW_SEED):
    """name -> mean exact match on this folder's decisions, on the joined folder's, and their difference,
    with how many decisions each mean covers: a model that stopped part way covers fewer."""
    out = {}
    for name, entries in references.items():
        own = [e["exact"] for e in entries if e["key"] in own_keys]
        joined = [e["exact"] for e in entries if e["key"] not in own_keys]
        if own and joined:
            out[name] = {"decisions": {"this folder": len(own), "the joined folder": len(joined)},
                         "this folder": statistics.fmean(own), "the joined folder": statistics.fmean(joined),
                         **group_difference(own, joined, samples, seed)}
    return out


def by_reasoning(entries, samples=BOOTSTRAP_SAMPLES, seed=DRAW_SEED):
    """Scores of the replies with no reasoning tokens, and of the rest."""
    return {name: score_entries([e for e in entries if bool(e["reasoning_tokens"]) == reasoned], samples, seed)["all"]
            for name, reasoned in (("no reasoning tokens", False), ("some reasoning tokens", True))}


def by_solver_kind(sample, references):
    """name -> phase group -> the solver's kind of move -> its decisions and how many were exact
    matches. references maps a name to per-decision 'exact' values (a seeds' mean may be a fraction)."""
    kinds = {row["key"]: pb.action_of(row["moves"][row["gold_index"]]) for row in sample}
    out = {}
    for name, entries in references.items():
        groups = out[name] = {group: {} for group in ("all",) + pb.PHASES}
        for e in entries:
            for group in ("all", e["phase"]):
                block = groups[group].setdefault(kinds[e["key"]], {"decisions": 0, "exact matches": 0})
                block["decisions"] += 1
                block["exact matches"] += e["exact"]
    return out


def add_other_calls(records, others, sample):
    """This run's calls, plus another run's calls on the same decisions for each model that answered
    nothing in this run. Stops when a call's moves, gold answer or phase differ from its decision's row."""
    answered = {r["model"] for r in records if succeeded(r)}
    rows = {row["key"]: row for row in sample}
    taken = [r for r in others if r["model"] not in answered and r["key"] in rows]
    for r in taken:
        row = rows[r["key"]]
        if (r["moves"] != [pb.move_text(move) for move in row["moves"]]
                    or r["gold_index"] != row["gold_index"] or r["phase"] != row["phase"]):
            raise ValueError(f"{r['key']}: the other calls' moves or gold answer differ from the rows file")
    replaced = {r["model"] for r in taken}
    return [r for r in records if r["model"] not in replaced] + taken


def score(sample, records, ours, *, samples=BOOTSTRAP_SAMPLES, seed=DRAW_SEED, estimate=None, models=None,
          rules=None, precisions=None, earlier=None, own_keys=None):
    """Every number of the trial's report. ours maps a name to its predictions on the whole set.

    A hosted model that stopped part way is scored on the decisions it answered. Its block then
    lists the decisions it did not answer and scores our models on the decisions it did, so that
    every comparison uses the same decisions; its paired differences use them too. own_keys names this
    folder's decisions when the sample joins two folders."""
    if models is None:  # the models the calls name, in MODELS order
        models = [m for m in MODELS if any(r["model"] == m for r in records)]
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
                 "scores": score_entries(entries, samples, seed), "cost and time": cost_and_time(mine),
                 "reading": reading_block(entries, samples, seed)}
        if model in REASONING_SETTINGS:
            block["by reasoning"] = by_reasoning(entries, samples, seed)
        if estimate is not None:
            block["energy (EcoLogits estimate)"] = energy_of(mine, estimate)
        if precisions is not None and model in precisions:
            block["by provider precision"] = by_precision(entries, precisions[model], samples, seed)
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
            for name in refs
        }
        for other, others in hosted.items():
            if other != model and others:
                out["paired differences"][model][f"{model} minus {other}"] = paired_difference(
                    entries, as_reference(others), samples, seed)
    everyone = {**{model: as_reference(entries) for model, entries in hosted.items()}, **refs}
    out["exact matches by the solver's kind of move"] = by_solver_kind(sample, everyone)
    if own_keys is not None:
        start_only = {f"{model}, start rule alone": as_reference(start_rule_entries(entries))
                      for model, entries in hosted.items() if model in REASONING_SETTINGS}
        out["exact match, this folder minus the joined folder"] = own_minus_joined(
            {**everyone, **start_only}, own_keys, samples, seed)
    if estimate is None:
        out["energy"] = "EcoLogits is not installed in this Python; no energy estimate"
    if earlier is not None:
        out["agreement with an earlier run"] = agreement(records, earlier, models)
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
    draw_p.add_argument("--exclude", action="append", default=[], metavar="SAMPLE",
                        help="an earlier draw's sample.json, whose decisions this draw leaves out")
    run_p = sub.choices["run"]
    run_p.add_argument("--progress", help="a file the run overwrites with one line per model after every call")
    run_p.add_argument("--phase", choices=("check", "full"), default="full")
    run_p.add_argument("--key-file", help=f"a file holding {KEY_VARIABLE}=...; it wins over the variable")
    run_p.add_argument("--cap", type=float, default=COST_CAP_USD,
                       help=f"the spending cap in USD for all calls in the folder, at most {MAX_CAP_USD}")
    run_p.add_argument("--workers", type=int, default=1, help=f"requests at once, 1 to {MAX_WORKERS}")
    run_p.add_argument("--model", action="append", default=[], choices=MODELS,
                       help="send to this model only; repeat for several (default: all, in RUN_ORDER)")
    run_p.add_argument("--retry-model", action="append", default=[], choices=MODELS,
                       help="send again to a model that an earlier run left refused with status 400")
    score_p = sub.choices["score"]
    score_p.add_argument("--ours", action="append", default=[], metavar="NAME=PREDICTIONS",
                         help="our model's predictions.jsonl; names starting lora_4bit_seed are averaged")
    score_p.add_argument("--samples", type=int, default=BOOTSTRAP_SAMPLES)
    score_p.add_argument("--endpoints", nargs="*", default=[],
                         help="OpenRouter's endpoint lists for the models, to group the calls by precision")
    score_p.add_argument("--other-calls", help="another run's calls.jsonl on the same decisions, for the hosted "
                                               "models that answered nothing in this folder")
    score_p.add_argument("--join", metavar="FOLDER", help="another folder of this script, with other decisions, "
                                                          "to score together with this one")
    score_p.add_argument("--earlier-calls", help="an earlier run's calls.jsonl, to count how often the moves agree")
    args = ap.parse_args(argv)

    out = Path(args.out)
    rows, digest = load_rows(args.rows, args.rows_sha256)
    if args.command == "draw":
        out.mkdir(parents=True, exist_ok=True)
        if (out / SAMPLE_NAME).exists():
            raise SystemExit(f"{out / SAMPLE_NAME} exists; the draw is made once")
        earlier_keys = []
        for path in args.exclude:
            earlier_info = json.loads(Path(path).read_text(encoding="utf-8"))
            if earlier_info["rows_sha256"] != digest:
                raise SystemExit(f"{path} was drawn from another rows file")
            earlier_keys += earlier_info["keys"]
        sample = draw(rows, args.size, args.seed, earlier_keys)
        info = sample_record(rows, sample, digest, args.seed)
        if args.exclude:
            info["decisions left out"] = len(set(earlier_keys))
            info["left-out samples_sha256"] = [sha256_file(path) for path in args.exclude]
        write_json(out / SAMPLE_NAME, info)
        print(json.dumps({k: v for k, v in info.items() if k != "keys"}, indent=1))
        return 0

    info = json.loads((out / SAMPLE_NAME).read_text(encoding="utf-8"))
    if info["rows_sha256"] != digest:
        raise SystemExit("the sample was drawn from another rows file")
    sample = sample_rows(rows, info)

    if args.command == "run":
        if args.cap > MAX_CAP_USD:
            raise SystemExit(f"the cap may not exceed {MAX_CAP_USD} USD")
        key = read_key(key_file=args.key_file)
        if not key:
            print(f"no OpenRouter key in the {key_source(args.key_file)}: pass --key-file or set {KEY_VARIABLE}; "
                  "no request was sent", file=sys.stderr)
            return 2
        models = [m for m in RUN_ORDER if m in args.model] if args.model else list(RUN_ORDER)
        summary = Trial(sample, out, key, progress=args.progress, cap=args.cap, models=models,
                        retry_models=tuple(args.retry_model), workers=args.workers,
                        key_from=key_source(args.key_file)).run(args.phase)
        print(json.dumps(summary, indent=1))
        return 0 if not summary["stopped everything"] else 1

    records = read_calls(out / CALLS_NAME) if (out / CALLS_NAME).exists() else []
    calls_sha256 = sha256_file(out / CALLS_NAME) if records else None
    others = read_calls(args.other_calls) if args.other_calls else []
    records = add_other_calls(records, others, sample)
    own_keys = None
    if args.join:
        joined = Path(args.join)
        joined_info = json.loads((joined / SAMPLE_NAME).read_text(encoding="utf-8"))
        if joined_info["rows_sha256"] != digest or set(joined_info["keys"]) & set(info["keys"]):
            raise SystemExit(f"{joined} holds decisions of another rows file or of this folder")
        own_keys = set(info["keys"])
        joined_sample = sample_rows(rows, joined_info)
        # each folder takes the other calls for itself, so a model that one folder holds is not left out of the other
        records = add_other_calls(read_calls(joined / CALLS_NAME), others, joined_sample) + records
        both = own_keys | set(joined_info["keys"])
        sample = [row for row in rows if row["key"] in both]
    ours = {}
    for item in args.ours:
        name, sep, path = item.partition("=")
        if not sep:
            raise SystemExit(f"--ours takes NAME=PREDICTIONS, not {item!r}")
        ours[name] = read_jsonl(path)
    estimate = energy_estimator()
    precisions = provider_precisions([json.loads(Path(f).read_text(encoding="utf-8")) for f in args.endpoints]) \
        if args.endpoints else None
    earlier = read_calls(args.earlier_calls) if args.earlier_calls else None
    result = score(sample, records, ours, samples=args.samples, estimate=estimate, rules=rule_entries(rows, sample),
                   precisions=precisions, earlier=earlier, own_keys=own_keys)
    result["inputs"] = {"rows_sha256": digest, "calls_sha256": calls_sha256,
                        "joined calls_sha256": sha256_file(Path(args.join) / CALLS_NAME) if args.join else None,
                        "other calls_sha256": sha256_file(args.other_calls) if args.other_calls else None,
                        "predictions_sha256": {item.partition("=")[0]: sha256_file(item.partition("=")[2])
                                               for item in args.ours},
                        "endpoint lists_sha256": {Path(f).name: sha256_file(f) for f in args.endpoints},
                        "earlier calls_sha256": sha256_file(args.earlier_calls) if args.earlier_calls else None}
    write_json(out / (JOINED_SCORES_NAME if args.join else SCORES_NAME), result)
    write_manifest(out)
    print(table(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
