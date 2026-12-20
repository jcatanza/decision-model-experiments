"""Batch 5: four ways of training a decision model, on PokerBench.

PokerBench holds poker decisions labelled by solvers, programs that compute the best play. Each row
of batch 5's rows file is one decision: PokerBench's prompt, the legal moves from its side file in
that file's order, and the solver's move, the gold answer. poker_rows.py builds the rows file on the
laptop; no row holds a card that is not yet dealt at its decision.

The prompt lists the legal moves as letters A to D, and the model's own probability for each letter
is its choice, as in batch 3's letter design. Four methods make a decision model from Qwen3.5-4B:

- head only: the model loads as 4-bit numbers and stays as downloaded. The notebook records its
  hidden numbers at the prompt's last word piece at eight layers; the laptop fits a head on them,
  with one weight per hidden number for each of seven kinds of move, plus seven offsets.
- 4-bit LoRA, 16-bit LoRA and rsLoRA at rank 64 add LoRA matrices and train them with cross entropy
  over each decision's letters.

The batch 5 notebooks carry this module word for word. It imports only the standard library at the
top; the parts that need torch, transformers or peft import them inside the function, so the
laptop's tests can import the rest without them.
"""

import gc
import json
import math
import random
import re
import statistics
import time
from collections import Counter
from pathlib import Path

try:  # in the notebook, the modules sit beside this file
    import layer_record as lr
    import own_build as ob
    import run_metrics as rm
except ImportError:  # on the laptop
    from decision_model import layer_record as lr
    from decision_model import own_build as ob
    from decision_model import run_metrics as rm

# ---------------------------------------------------------------------------- the rows

LETTERS = ("A", "B", "C", "D")  # no decision lists more than four moves (the data check, finding 8)
PROMPT_END = "Your optimal action is:"  # how every PokerBench prompt ends; the letters replace it
MOVES_HEADING = "Moves:"
INSTRUCTION = "Answer with the letter of the best move."
PHASES = ("preflop", "postflop")  # before and after the first shared cards; scored apart and together
STREETS = ("preflop", "flop", "turn", "river")
PARTS = ("train", "trial", "validation")
ROW_FIELDS = ("key", "part", "phase", "street", "prompt", "moves", "gold_index", "source")
# The draw (the plan, section 3, item 6, with seed 3407): 5,440 training rows, 170 steps of 32;
# 3,300 validation rows in the one-to-ten mix of PokerBench's evaluation split. The plan gives the trial "200 further
# training rows" and no mix, so they take the training draw's mix, 500 in 5,440, rounded: 18 and 182.
DRAW_SEED = 3407
PART_SIZES = {
    "train": {"preflop": 500, "postflop": 4940},
    "trial": {"preflop": 18, "postflop": 182},
    "validation": {"preflop": 300, "postflop": 3000},
}
TRIAL_VALIDATION_ROWS = 50  # the trial scores and records the first 50 validation rows

MOVE_LABELS = {"fold": "Fold", "check": "Check", "call": "Call", "bet": "Bet", "raise": "Raise", "allin": "All in"}
_NUMBER = re.compile(r"[0-9]+(?:\.[0-9]+)?")


def parse_move(text):
    """One move in any of PokerBench's three styles, as (kind, amount, amount as written).

    'Bet 24' and 'bet 24' give ('bet', 24.0, '24'); '3.0bb' (the pre-flop moves file) and
    'raise 3.0' give ('raise', 3.0, '3.0'); 'allin' and 'all in' give ('allin', None, None)."""
    t = " ".join(str(text).strip().lower().split())
    if t.endswith("bb") and _NUMBER.fullmatch(t[:-2]):
        return ("raise", float(t[:-2]), t[:-2])
    if t in ("allin", "all in"):
        return ("allin", None, None)
    parts = t.split(" ")
    if len(parts) == 2 and parts[0] in ("bet", "raise") and _NUMBER.fullmatch(parts[1]):
        return (parts[0], float(parts[1]), parts[1])
    if len(parts) == 1 and parts[0] in ("fold", "check", "call"):
        return (parts[0], None, None)
    raise ValueError(f"not a move: {text!r}")


def move_text(text):
    """A move in the one style the prompts show: 'Fold', 'Bet 24', 'Raise 3.0', 'All in'."""
    kind, _, amount = parse_move(text)
    return MOVE_LABELS[kind] if amount is None else f"{MOVE_LABELS[kind]} {amount}"


def same_move(a, b):
    """Whether two moves, in any style, are the same kind and the same amount."""
    (kind_a, amount_a, _), (kind_b, amount_b, _) = parse_move(a), parse_move(b)
    if kind_a != kind_b:
        return False
    return amount_a is None and amount_b is None or (
        amount_a is not None and amount_b is not None and round(amount_a, 2) == round(amount_b, 2)
    )


def action_of(move):
    """The kind of move, for action accuracy: fold, check, call, bet, raise or allin."""
    return parse_move(move)[0]


def user_message(row):
    """What the model reads: PokerBench's prompt without its last line, then the moves as letters."""
    text = row["prompt"].strip()
    if not text.endswith(PROMPT_END):
        raise ValueError(f"{row['key']}: the prompt does not end with {PROMPT_END!r}")
    text = text[: -len(PROMPT_END)].rstrip()
    moves = row["moves"]
    if not 1 <= len(moves) <= len(LETTERS):
        raise ValueError(f"{row['key']}: {len(moves)} moves; the letters cover 1 to {len(LETTERS)}")
    lines = [f"{letter}. {move_text(move)}" for letter, move in zip(LETTERS, moves)]
    return f"{text}\n\n{MOVES_HEADING}\n" + "\n".join(lines) + f"\n\n{INSTRUCTION}"


def check_row(row):
    """Stop on a row with missing or extra fields, a wrong part, phase or street, a bad move list, or
    a gold answer outside its list."""
    if tuple(sorted(row)) != tuple(sorted(ROW_FIELDS)):
        raise ValueError(f"{row.get('key')}: fields {sorted(row)}, expected {sorted(ROW_FIELDS)}")
    if row["part"] not in PARTS:
        raise ValueError(f"{row['key']}: part {row['part']!r}")
    if row["street"] not in STREETS or row["phase"] != ("preflop" if row["street"] == "preflop" else "postflop"):
        raise ValueError(f"{row['key']}: phase {row['phase']!r} and street {row['street']!r} disagree")
    kinds_of(row["moves"])  # stops on a move it cannot read or a kind listed twice
    if not 0 <= row["gold_index"] < len(row["moves"]):
        raise ValueError(f"{row['key']}: gold index {row['gold_index']} outside {len(row['moves'])} moves")
    user_message(row)


def read_rows(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def check_rows(rows, sizes=PART_SIZES):
    """Stop unless every row is sound, every key is unique, each part holds its planned rows in each
    phase, and no validation prompt is also a training or trial prompt. Returns the counts."""
    for row in rows:
        check_row(row)
    keys = [row["key"] for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("a row key repeats")
    counts = Counter((row["part"], row["phase"]) for row in rows)
    found = {part: {phase: counts.get((part, phase), 0) for phase in PHASES} for part in PARTS}
    if found != {part: dict(sizes[part]) for part in PARTS}:
        raise ValueError(f"rows per part and phase {found}, the plan's {sizes}")
    trained = {row["prompt"] for row in rows if row["part"] != "validation"}
    shared = sum(row["prompt"] in trained for row in rows if row["part"] == "validation")
    if shared:
        raise ValueError(f"{shared} validation rows repeat a training or trial prompt")
    return found


def chosen_rows(rows, part, limit=None):
    """One part's rows, in file order; limit keeps the first ones (the trial's 50 validation rows)."""
    if part not in PARTS:
        raise ValueError(f"part must be one of {PARTS}, not {part!r}")
    chosen = [row for row in rows if row["part"] == part]
    return chosen if limit is None else chosen[:limit]


def examples(rows):
    """The rows as the runs use them, each with the message the model reads."""
    return [
        {
            "key": row["key"],
            "part": row["part"],
            "phase": row["phase"],
            "street": row["street"],
            "moves": [move_text(move) for move in row["moves"]],
            "gold_index": row["gold_index"],
            "message": user_message(row),
        }
        for row in rows
    ]


def letter_allowed(example):
    """Which of the letters A to D the decision lists."""
    return [i < len(example["moves"]) for i in range(len(LETTERS))]


# ---------------------------------------------------------------------------- seven kinds of move

# Seven kinds, not five (adopted on 14 December 2026, request 223): 19.54% of post-flop lists hold
# two bet or two raise amounts. A lone bet or raise counts as the smaller. "All in" (18.0% of
# pre-flop lists, never the gold answer in the training files) has no kind, so the head gives it no
# probability.
KINDS = ("fold", "check", "call", "bet, smaller", "bet, larger", "raise, smaller", "raise, larger")
HIDDEN_4B = 2560  # the hidden numbers per layer of Qwen3.5-4B


def kinds_of(moves):
    """Each listed move's kind among KINDS, or None for all in. Stops on a move listed twice, a kind
    listed twice, or three amounts of one kind."""
    parsed = [parse_move(move) for move in moves]
    if len({(kind, None if amount is None else round(amount, 2)) for kind, amount, _ in parsed}) != len(parsed):
        raise ValueError(f"a move is listed twice: {moves}")
    out = []
    for kind, amount, _ in parsed:
        if kind in ("fold", "check", "call"):
            out.append(kind)
        elif kind == "allin":
            out.append(None)
        else:
            amounts = sorted(a for k, a, _ in parsed if k == kind)
            if len(amounts) > 2:
                raise ValueError(f"{len(amounts)} amounts of {kind}: {moves}")
            out.append(f"{kind}, {'smaller' if amount == amounts[0] else 'larger'}")
    listed = [kind for kind in out if kind is not None]
    if len(set(listed)) != len(listed):
        raise ValueError(f"a kind of move is listed twice: {moves}")
    return out


def head_weight_count(hidden=HIDDEN_4B, kinds=len(KINDS)):
    """The head's weights: one per hidden number for each kind, plus one offset per kind."""
    return hidden * kinds + kinds


def kind_mask(moves):
    """Which of the seven kinds the decision lists."""
    listed = set(kinds_of(moves)) - {None}
    return [kind in listed for kind in KINDS]


def gold_kind(example):
    """The gold answer's kind, as an index into KINDS."""
    kind = kinds_of(example["moves"])[example["gold_index"]]
    if kind is None:
        raise ValueError(f"{example['key']}: the gold answer is all in, which has no kind")
    return KINDS.index(kind)


def move_probs_from_kinds(kind_scores, moves):
    """The head's probability for each listed move, from its seven scores: a softmax over the listed
    moves' kinds. A move with no kind (all in) gets 0, and an unlisted kind gets nothing."""
    kinds = kinds_of(moves)
    scored = [kind_scores[KINDS.index(kind)] for kind in kinds if kind is not None]
    if not scored:
        raise ValueError(f"no listed move has a kind: {moves}")
    probs = iter(ob.softmax(scored))
    return [0.0 if kind is None else next(probs) for kind in kinds]


def row_folds(n, folds, seed):
    """A fold number for each training row, dealt at random with the seed: PokerBench rows have no
    games to keep together."""
    order = list(range(n))
    random.Random(seed).shuffle(order)
    fold = [0] * n
    for position, row in enumerate(order):
        fold[row] = position % folds
    return fold


def fit_head(x, masks, gold, strength, iterations=ob.HEAD_ITERATIONS):
    """One head on standardized numbers x (rows x hidden): 7 x hidden weights and 7 offsets, fitted by
    L-BFGS on the mean cross entropy over each row's listed kinds plus strength x the sum of the
    squared weights. It starts from zero and the loss has one minimum, so no seed enters."""
    import torch
    import torch.nn.functional as F

    weight = torch.zeros((len(KINDS), x.shape[1]), device=x.device, requires_grad=True)
    bias = torch.zeros(len(KINDS), device=x.device, requires_grad=True)
    target = torch.tensor(gold, device=x.device)
    optimizer = torch.optim.LBFGS([weight, bias], lr=1.0, max_iter=iterations, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(ob.masked_scores(x @ weight.T + bias, masks), target) + strength * (weight ** 2).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return weight.detach(), bias.detach()


def train_head(features, masks, gold, seed=DRAW_SEED, strengths=ob.HEAD_STRENGTHS, folds=ob.HEAD_FOLDS,
               iterations=ob.HEAD_ITERATIONS):
    """Standardize the numbers, pick the shrinkage strength by a five-fold cross-check within the
    training rows (the seed deals the rows), then fit the head on every training row."""
    import torch
    import torch.nn.functional as F

    features = torch.as_tensor(features, dtype=torch.float32)
    mean, std = features.mean(0), features.std(0).clamp_min(1e-6)
    x = (features - mean) / std
    fold = row_folds(len(gold), folds, seed)
    by_strength = {}
    for strength in strengths:
        total = 0.0
        for k in range(folds):
            fit = [i for i, f in enumerate(fold) if f != k]
            held = [i for i, f in enumerate(fold) if f == k]
            if not fit or not held:
                raise ValueError(f"fold {k} is empty: too few training rows for {folds} folds")
            w, b = fit_head(x[fit], [masks[i] for i in fit], [gold[i] for i in fit], strength, iterations)
            with torch.no_grad():
                scores = ob.masked_scores(x[held] @ w.T + b, [masks[i] for i in held])
                total += float(F.cross_entropy(scores, torch.tensor([gold[i] for i in held]), reduction="sum"))
        by_strength[strength] = total / len(fold)
    best = min(strengths, key=by_strength.get)
    weight, bias = fit_head(x, masks, gold, best, iterations)
    return {
        "kinds": list(KINDS), "weight": weight, "bias": bias, "mean": mean, "std": std, "strength": best,
        "strength at an end of the range": best in (min(strengths), max(strengths)),
        "cross-check loss by strength": {f"{s:g}": v for s, v in by_strength.items()},
        "folds": folds, "weights": int(weight.numel() + bias.numel()),
    }


def head_kind_scores(head, features):
    """Each row's seven scores, in KINDS order, as lists."""
    import torch

    x = (torch.as_tensor(features, dtype=torch.float32) - head["mean"]) / head["std"]
    return (x @ head["weight"].T + head["bias"]).tolist()


# ---------------------------------------------------------------------------- the most-common-move rule


def kind_counts(training_examples):
    """How often the solver chose each of the seven kinds in the training draw."""
    return Counter(KINDS[gold_kind(example)] for example in training_examples)


def rule_choice(moves, counts):
    """The listed move whose kind the solver chose most often in the training draw; ties go to the
    earlier kind in KINDS. All in, which has no kind, is never chosen."""
    kinds = kinds_of(moves)
    candidates = [i for i, kind in enumerate(kinds) if kind is not None]
    return max(candidates, key=lambda i: (counts.get(kinds[i], 0), -KINDS.index(kinds[i])))


# ---------------------------------------------------------------------------- scores


def prediction(example, scores, seconds, prompt_tokens):
    """One line of predictions.jsonl: the decision, its moves in letter order, the probabilities
    over its letters, and its seconds and word pieces."""
    moves = example["moves"]
    if len(scores) != len(moves):
        raise ValueError(f"{example['key']}: {len(scores)} scores for {len(moves)} moves")
    probs = ob.softmax(scores)
    return {
        "key": example["key"],
        "phase": example["phase"],
        "street": example["street"],
        "moves": list(moves),
        "probs": probs,
        "chosen_index": max(range(len(probs)), key=probs.__getitem__),
        "gold_index": example["gold_index"],
        "seconds": float(seconds),
        "prompt_tokens": int(prompt_tokens),
    }


def _shares(predictions):
    if not predictions:
        return {"decisions": 0, "exact match": None, "action accuracy": None}
    exact = [p["chosen_index"] == p["gold_index"] for p in predictions]
    action = [action_of(p["moves"][p["chosen_index"]]) == action_of(p["moves"][p["gold_index"]]) for p in predictions]
    return {"decisions": len(predictions), "exact match": sum(exact) / len(exact), "action accuracy": sum(action) / len(action)}


def accuracy_summary(predictions):
    """Exact match (the move, amount included) and action accuracy (the kind of move), over every
    decision and for pre-flop and post-flop apart, and by the solver's kind of move."""
    out = {"all": _shares(predictions)}
    for phase in PHASES:
        out[phase] = _shares([p for p in predictions if p["phase"] == phase])
    by_gold = {}
    for p in predictions:
        by_gold.setdefault(action_of(p["moves"][p["gold_index"]]), []).append(p)
    out["by the solver's kind of move"] = {kind: _shares(group) for kind, group in sorted(by_gold.items())}
    return out


# ---------------------------------------------------------------------------- the methods and the runs

# LoRA trains rank x this many weights on Unsloth's ten kinds of matrix in the 32 text layers:
# batch 3 counted 30,474,240 at rank 16. The notebook stops if a model trains another count.
LORA_WEIGHTS_PER_RANK = 1_904_640
METHODS = {
    "head_only": {"label": "Head only", "load_in_4bit": True, "rank": None, "alpha": None, "use_rslora": False},
    "lora_4bit": {"label": "4-bit LoRA", "load_in_4bit": True, "rank": 16, "alpha": 16, "use_rslora": False},
    "lora_16bit": {"label": "16-bit LoRA", "load_in_4bit": False, "rank": 16, "alpha": 16, "use_rslora": False},
    "rslora_64": {"label": "rsLoRA at rank 64", "load_in_4bit": False, "rank": 64, "alpha": 16, "use_rslora": True},
}
SEEDS = (3407, 3408, 3409)
# The runs, in order: (method, seed). Head only has no seed: it records numbers and trains nothing
# on Colab. The full run comes in three parts, each its own Colab session (the plan, section 8).
RUNS = {
    "trial": (("head_only", None), ("lora_4bit", 3407), ("lora_16bit", 3407), ("rslora_64", 3407)),
    "full": {
        1: (("head_only", None),) + tuple(("lora_4bit", seed) for seed in SEEDS),
        2: tuple(("lora_16bit", seed) for seed in SEEDS),
        3: tuple(("rslora_64", seed) for seed in SEEDS),
    },
}
FULL_PARTS = (1, 2, 3)

# Training (the plan, section 3): 170 steps of 32 rows, one pass over the 5,440 training rows. Each
# step adds up groups of 8 rows (or 4, if the trial finds 8 too big for the card) before one update.
ROWS_PER_STEP = 32
STEPS = 170
TRIAL_STEPS = 10
GROUP_SIZES = (8, 4)
DEFAULT_GROUP_SIZE = 8
LEARNING_RATE = 2e-4
WARMUP_STEPS = 10
LR_SCHEDULER = "cosine"
WEIGHT_DECAY = 0.01
LORA_DROPOUT = 0
MAX_GRAD_NORM = 1.0
RECORD_BATCH = 8  # rows per forward pass while recording head only's numbers
WARMUP_CALLS = 5  # untimed calls before each one-at-a-time scoring
# Above this much card memory, the LoRA methods switch to groups of 4 (the plan, section 7). GB here
# is 10^9 bytes, as in the plan; the L4 holds 24.15 GB.
MEMORY_LIMIT_BYTES = 21e9
# The batch's cap in compute units: 40 in request 219, raised to 45 by Joseph on 15 December 2026
# (request 300), because every forecast of the full run from the trial passed 40, and raised to 48
# by Joseph on 20 December 2026 (request 373), so that part 3 can finish. A run checks it before
# every phase and every forward pass, and stops at the first check that finds the batch at the cap.
COMPUTE_UNIT_CAP = 48.0


def run_name(method, seed):
    return method if seed is None else f"{method}_seed{seed}"


def runs_for(mode, part=None):
    """The runs of the trial, or of one part of the full run."""
    if mode == "trial":
        if part is not None:
            raise ValueError("the trial has no parts")
        return RUNS["trial"]
    if mode == "full":
        if part not in FULL_PARTS:
            raise ValueError(f"the full run's part must be one of {FULL_PARTS}, not {part!r}")
        return RUNS["full"][part]
    raise ValueError(f"mode must be 'trial' or 'full', not {mode!r}")


def check_runs(runs):
    """Stop on an unknown method, a missing or stray seed, or a repeat."""
    names = []
    for method, seed in runs:
        if method not in METHODS:
            raise ValueError(f"unknown method {method!r}; the methods are {tuple(METHODS)}")
        if (method == "head_only") != (seed is None):
            raise ValueError(f"{method}: only head only has no seed")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise ValueError(f"{method}: the seed {seed!r} is not a whole number")
        names.append(run_name(method, seed))
    if len(set(names)) != len(names):
        raise ValueError(f"a run repeats: {names}")
    return names


def check_group_size(group_size):
    """Rows per forward pass while training: 8 or 4, so that the groups of a step add up to 32 rows.
    Returns the groups per step."""
    if isinstance(group_size, bool) or group_size not in GROUP_SIZES:
        raise ValueError(f"the group size must be one of {GROUP_SIZES}, not {group_size!r}")
    return ROWS_PER_STEP // group_size


def trial_group_sizes(group_size):
    """The group sizes the trial tries in turn: the chosen size, then 4 if the chosen size is 8 and
    the card's memory passes the limit or runs out."""
    check_group_size(group_size)
    return (group_size,) if group_size == 4 else (group_size, 4)


def lora_scale(method):
    """The number LoRA multiplies B times A by: alpha / rank, or alpha / sqrt(rank) for rsLoRA."""
    spec = METHODS[method]
    if spec["rank"] is None:
        return None
    return spec["alpha"] / (math.sqrt(spec["rank"]) if spec["use_rslora"] else spec["rank"])


def check_cap(start, cu_per_hour, *, spent_before=0.0, cap=COMPUTE_UNIT_CAP, clock=time.time):
    """The batch's compute units so far, stopping the run once they reach the cap (layer_record's
    check, at batch 5's cap)."""
    return lr.check_cap(start, cu_per_hour, spent_before=spent_before, cap=cap, clock=clock)


def check_spent_before(value, cap=COMPUTE_UNIT_CAP):
    """The compute units the batch spent before this run: a number from 0 up to below the cap."""
    value = float(value)
    if not 0 <= value < cap:
        raise ValueError(f"the units spent before must be from 0 up to below the cap of {cap:g}, not {value}")
    return value


# ---------------------------------------------------------------------------- the model (torch)


def load_model_16bit(model_dir):
    """The model in 16-bit numbers (bfloat16), in the class its config names, and its tokenizer:
    the same files as the 4-bit load, with no conversion."""
    import torch
    import transformers

    config = transformers.AutoConfig.from_pretrained(model_dir)
    architecture = config.architectures[0]
    model = getattr(transformers, architecture).from_pretrained(model_dir, dtype=torch.bfloat16, device_map={"": 0})
    model.config.use_cache = False
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_dir)
    return model, tokenizer, architecture


def load_for(method, model_dir):
    """The model for a method: 4-bit numbers for head only and 4-bit LoRA, 16-bit for the others."""
    return (ob.load_model if METHODS[method]["load_in_4bit"] else load_model_16bit)(model_dir)


def add_lora(model, seed, method):
    """LoRA adapters on Unsloth's layers at the method's rank, alpha and scale rule, seeded as
    batch 3 seeded them. Stops unless the model trains rank x LORA_WEIGHTS_PER_RANK weights."""
    from peft import LoraConfig, get_peft_model
    from transformers import set_seed

    spec = METHODS[method]
    set_seed(seed)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    config = LoraConfig(
        r=spec["rank"], lora_alpha=spec["alpha"], lora_dropout=LORA_DROPOUT, bias="none",
        target_modules=ob.LORA_TARGET_MODULES, use_rslora=spec["use_rslora"],
    )
    peft_model = get_peft_model(model, config)
    scales = {
        float(module.scaling["default"]) for _, module in peft_model.named_modules()
        if hasattr(module, "scaling") and isinstance(module.scaling, dict) and "default" in module.scaling
    }
    facts = {
        "rank": spec["rank"], "alpha": spec["alpha"], "use_rslora": spec["use_rslora"],
        "scale, expected": lora_scale(method), "scales found": sorted(scales),
        "lora modules": sum(1 for _, m in peft_model.named_modules() if hasattr(m, "lora_A") and len(m.lora_A)),
        "trainable parameters": sum(p.numel() for p in peft_model.parameters() if p.requires_grad),
        "all parameters": sum(p.numel() for p in peft_model.parameters()),
    }
    expected = spec["rank"] * LORA_WEIGHTS_PER_RANK
    if facts["trainable parameters"] != expected:
        raise RuntimeError(f"{method} trains {facts['trainable parameters']} weights, the plan {expected}")
    if len(scales) != 1 or not math.isclose(scales.pop(), lora_scale(method), rel_tol=1e-9):
        raise RuntimeError(f"{method}: LoRA scales {facts['scales found']}, the plan {lora_scale(method)}")
    return peft_model, facts


# The reading checks use layer_record's code and limits, the same as batch 4's (pull request 7): the
# bfloat16 checks are lr.check_letter_reading, held to lr.KEPT_AGAINST_EVERYWHERE_LIMIT (0.5 logits)
# and lr.BATCH_AGAINST_ALONE_LIMIT (1.0); the trial's float32 proof is lr.proof_reading, which holds
# both comparisons to lr.PROOF_LIMIT (0.01).
# The proof loads the model in float32, 18.64 GB of the L4's 24.15 GB. It loads only if the card has
# the weights plus FLOAT32_MARGIN_BYTES free. Its read at every position then holds the 8 decisions'
# scores for every word piece of the vocabulary, 4 bytes each: with Qwen3.5's 248,320 word pieces,
# about 2.4 GB at 300 word pieces per prompt and 3.2 GB at 400. It reads only if, after loading, the
# card has those bytes plus READ_MARGIN_BYTES free. Otherwise the trial records why and goes on.
FLOAT32_MARGIN_BYTES = 3e9
READ_MARGIN_BYTES = 1e9
# The start of lr.proof_reading's message when a difference passes its limit.
PROOF_FAILED = "32-bit proof reading failed"


class ReadingMismatch(RuntimeError):
    """The float32 proof found two readings of the same scores further apart than its limit."""


def float32_need_bytes(model_dir):
    """The float32 model's weights in bytes: twice the stored bfloat16 files."""
    return 2 * sum(path.stat().st_size for path in Path(model_dir).glob("*.safetensors"))


def float32_proof(model_dir, batch_ids, pad_id, letter_ids, *, margin=FLOAT32_MARGIN_BYTES, load=None, free=None):
    """The trial's float32 proof reading: lr.load_float32 loads the model with every weight in
    float32, and lr.proof_reading reads the same decisions at the kept positions, at every position
    and alone, with no bfloat16 and no TF32. It loads only if the card has the weights plus margin
    free, and reads only if the card then has room for the scores at every position (a batch as
    wide as its longest prompt, times the output layer's rows, 4 bytes each) plus READ_MARGIN_BYTES.
    Each reading of the free bytes first empties the cache, so it counts what the cache holds
    unused as free. A difference past lr.PROOF_LIMIT stops the run (ReadingMismatch); a card too
    full returns a record that says so. load(model_dir) returns the model and its tokenizer, as
    lr.load_float32 does; free() returns the card's free and total bytes, as
    torch.cuda.mem_get_info does."""
    import torch

    def card_free():
        """The card's free and total bytes, once the cache has handed back what it holds unused."""
        gc.collect()
        torch.cuda.empty_cache()
        return (free or torch.cuda.mem_get_info)()

    need = float32_need_bytes(model_dir)
    free_bytes, total_bytes = card_free()
    record = {"float32 weights, bytes": need, "card free bytes before": free_bytes, "card total bytes": total_bytes,
              "margin asked, bytes": margin, "ran": False}
    if free_bytes < need + margin:
        record["reason"] = "the card lacks the float32 weights plus the margin; the proof reading did not run"
        return record
    model, _ = (load or lr.load_float32)(model_dir)
    try:
        rows = model.get_output_embeddings().weight.shape[0]
        scores_bytes = len(batch_ids) * max(len(ids) for ids in batch_ids) * rows * 4
        free_after = card_free()[0]
        record |= {"scores at every position, bytes": scores_bytes, "card free bytes after loading": free_after,
                   "read margin asked, bytes": READ_MARGIN_BYTES}
        if free_after < scores_bytes + READ_MARGIN_BYTES:
            record["reason"] = ("the card lacks room for the scores at every position plus the read margin; "
                                "the proof reading did not run")
            return record
        record["comparison"] = lr.proof_reading(model, batch_ids, pad_id, letter_ids)
    except RuntimeError as error:
        if str(error).startswith(PROOF_FAILED):
            raise ReadingMismatch(str(error)) from error
        raise
    finally:
        del model
    record["ran"] = True
    record["card peak allocated bytes, torch"] = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None
    return record


# The texts of CUDA memory failures that reach Python as a plain RuntimeError rather than
# torch.cuda.OutOfMemoryError, such as cuBLAS's or cuDNN's own allocations.
OUT_OF_MEMORY_TEXTS = ("out of memory", "ALLOC_FAILED")


def ran_out_of_memory(error):
    """Whether error is the card running out of memory: torch's OutOfMemoryError, or a
    RuntimeError whose text names an allocation that failed."""
    if type(error).__name__ == "OutOfMemoryError":
        return True
    return isinstance(error, RuntimeError) and any(text in str(error) for text in OUT_OF_MEMORY_TEXTS)


def letter_token_ids(tokenizer, example):
    """The word piece of each letter A to D right after the prompt. Stops unless each letter is
    exactly one word piece added to the prompt's own word pieces."""
    prompt = ob.prompt_text(tokenizer, example)
    base = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    ids = []
    for letter in LETTERS:
        full = tokenizer(prompt + letter, add_special_tokens=False)["input_ids"]
        if len(full) != len(base) + 1 or full[: len(base)] != base:
            raise RuntimeError(f"the letter {letter} is not one word piece after the prompt")
        ids.append(full[-1])
    if len(set(ids)) != len(ids):
        raise RuntimeError(f"two letters share a word piece: {ids}")
    return ids


def longest_rows(word_pieces, count):
    """The indices of the count longest prompts, longest first: the group that pads widest."""
    return sorted(range(len(word_pieces)), key=lambda i: (-word_pieces[i], i))[:count]


def _call(run, phase, number, keys, batch, seconds, start_unix, end_unix, energy_start, energy_end, memory, **extra):
    return {
        "run": run,
        "phase": phase,
        "call": number,
        "start_unix": start_unix,
        "end_unix": end_unix,
        "seconds": seconds,
        "play_keys": list(keys),
        "batch_size": len(batch),
        "word_pieces": [len(one) for one in batch],
        "word pieces, total": sum(len(one) for one in batch),
        "word pieces with padding, total": len(batch) * max(len(one) for one in batch),
        "card_energy_mj_start": energy_start,
        "card_energy_mj_end": energy_end,
        "card_energy_mj, counter": lr.energy_mj(energy_start, energy_end),
        **extra,
        **({} if memory is None else memory()),
    }


def _group_loss(model, ids, allowed, gold, letter_ids, pad_id, rows_in_step):
    """The summed cross entropy of one group's gold letters over its listed letters, divided by the
    step's rows, so a step's groups add up to the step's mean."""
    import torch
    import torch.nn.functional as F

    with ob._bfloat16(ob._device(model)):
        scores, _ = ob.read_last(model, ids, pad_id, letter_ids)
    target = torch.tensor(gold, device=scores.device)
    return F.cross_entropy(ob.masked_scores(scores, allowed), target, reduction="sum") / rows_in_step


def train_letters(model, ids, allowed, gold, letter_ids, pad_id, keys, *, seed, group_size, steps, learning_rate,
                  warmup_steps, weight_decay, max_grad_norm, counter, run, memory=None, guard=None, longest=None,
                  record=None):
    """Train the LoRA adapters with cross entropy over each decision's letters: AdamW, a cosine
    schedule with warm-up and gradient clipping, as batch 3. Each step adds up groups of group_size
    rows to 32 rows before one update; the seed shuffles the rows on each pass. A planned step whose
    gradient is not finite stops training (RuntimeError) before its update.

    guard() runs before every group's forward pass and may stop the run (the cost cap). Each group
    is one call, with its seconds, word pieces, card energy and memory. longest, if given, is one
    more group ({"ids", "allowed", "gold", "keys"}: the widest prompts) put through a training step
    after the planned steps, at a learning rate of 0, so the card's peak includes the optimizer's
    state and the adapters do not change (with a gradient that is not finite, the optimizer does
    not step); the trial uses it to measure the peak.

    record ({"log", "seconds", "calls"}) fills as training goes, so a run that runs out of memory
    keeps what it measured. Returns it: the log in the trainer's format, each step's seconds and
    the calls."""
    import torch

    accumulation = check_group_size(group_size)
    record = {"log": [], "seconds": {}, "calls": []} if record is None else record
    log, seconds, calls = record["log"], record["seconds"], record["calls"]
    device = ob._device(model)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=learning_rate, weight_decay=weight_decay)
    plan = ob.step_plan(len(ids), group_size, accumulation, 1, seed, max_steps=steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: ob.cosine_with_warmup(step, warmup_steps, len(plan)))

    def one_group(group_ids, group_allowed, group_gold, group_keys, rows_in_step, phase, number):
        if guard is not None:
            guard()
        ob._sync(device)
        energy_start, start_unix, began = counter.read(), time.time(), time.perf_counter()
        loss = _group_loss(model, group_ids, group_allowed, group_gold, letter_ids, pad_id, rows_in_step)
        loss.backward()
        ob._sync(device)
        elapsed, end_unix = time.perf_counter() - began, time.time()
        calls.append(_call(run, phase, number, group_keys, group_ids, elapsed, start_unix, end_unix, energy_start,
                           counter.read(), memory))
        return float(loss.detach())

    for number, step in enumerate(plan, start=1):
        ob._sync(device)
        began = time.time()
        optimizer.zero_grad(set_to_none=True)
        rows_in_step = sum(len(batch) for batch in step["batches"])
        total = sum(
            one_group([ids[i] for i in batch], [allowed[i] for i in batch], [gold[i] for i in batch],
                      [keys[i] for i in batch], rows_in_step, "training", number)
            for batch in step["batches"]
        )
        grad_norm = torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
        rate = scheduler.get_last_lr()[0]
        # A gradient that is not finite would write NaN into every adapter (AdamW adds the rate
        # times NaN), and the steps after it would spend units on NaN; stop before the update.
        finite = bool(torch.isfinite(grad_norm))
        if finite:
            optimizer.step()
            scheduler.step()
        ob._sync(device)
        seconds[number] = time.time() - began
        log.append({"step": number, "epoch": step["epoch"], "loss": total, "learning_rate": rate, "grad_norm": float(grad_norm)})
        if not finite:
            raise RuntimeError(f"training stopped at step {number}: the gradient's norm is {float(grad_norm)}, not "
                               f"finite, so the adapters keep step {number - 1}'s weights")
    if longest is not None:
        # The optimizer steps with a learning rate of 0: the card's peak is the same, and the
        # adapters stay as the planned steps left them, so the trial's scores follow those steps.
        # A gradient that is not finite would still write NaN into them (0 times NaN is NaN), so
        # then the optimizer does not step; the call records the gradient's norm either way.
        optimizer.zero_grad(set_to_none=True)
        one_group(longest["ids"], longest["allowed"], longest["gold"], longest["keys"], len(longest["ids"]),
                  "longest prompts", len(plan) + 1)
        grad_norm = torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
        finite = bool(torch.isfinite(grad_norm))
        if finite:
            for group in optimizer.param_groups:
                group["lr"] = 0.0
            optimizer.step()
        calls[-1] |= {"grad_norm": float(grad_norm), "optimizer step at a learning rate of 0": finite}
    optimizer.zero_grad(set_to_none=True)
    model.eval()
    return record


def score_calls(model, ids, keys, pad_id, letter_ids, *, warmup, counter, run, memory=None, guard=None):
    """Read each decision alone, as one decision is made, after warmup untimed calls on the first
    ones. guard() runs before every call. Returns each decision's letter scores and every call."""
    import torch

    device = ob._device(model)
    model.eval()
    scores, calls = [], []
    with torch.no_grad(), ob._bfloat16(device):
        for phase, chosen in (("warm-up", range(min(warmup, len(ids)))), ("scoring", range(len(ids)))):
            for number, i in enumerate(chosen, start=1):
                if guard is not None:
                    guard()
                ob._sync(device)
                energy_start, start_unix, began = counter.read(), time.time(), time.perf_counter()
                found, _ = ob.read_last(model, [ids[i]], pad_id, letter_ids)
                ob._sync(device)
                elapsed, end_unix = time.perf_counter() - began, time.time()
                calls.append(_call(run, phase, number, [keys[i]], [ids[i]], elapsed, start_unix, end_unix,
                                   energy_start, counter.read(), memory))
                if phase == "scoring":
                    scores.append(found[0].tolist())
    return scores, calls


def card_peak_bytes(calls):
    """The card's memory peak over some calls: the most that NVML saw in use, or that torch held
    reserved, just after any call. torch keeps what it reserved until asked to free it, so either
    reading after a call covers that call's peak."""
    values = [
        call.get(field) for call in calls
        for field in ("card_used_bytes, nvml", "card_peak_reserved_bytes, torch, phase so far")
    ]
    values = [value for value in values if value is not None]
    return max(values) if values else None


def save_numbers(folder, keys, parts, word_pieces, numbers, *, rows_sha256, layer_meaning=lr.LAYER_MEANING):
    """Each layer's numbers as a float32 .npy file, with index.json: the row keys in order, their
    parts and word pieces, and each file's shape and SHA-256."""
    import numpy as np

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    files = {}
    for layer, tensor in sorted(numbers.items()):
        array = np.ascontiguousarray(tensor.numpy(), dtype=np.float32)
        if array.shape[0] != len(keys):
            raise ValueError(f"layer {layer}: {array.shape[0]} rows for {len(keys)} keys")
        path = folder / f"layer{layer:02d}.npy"
        np.save(path, array, allow_pickle=False)
        files[str(layer)] = {"file": path.name, "shape": list(array.shape), "dtype": "float32",
                             "bytes": path.stat().st_size, "sha256": rm.sha256_file(path)}
    index = {
        "model": "4B", "repo": lr.MODELS["4B"]["repo"], "revision": lr.MODELS["4B"]["revision"],
        "loaded as": "4-bit numbers", "rows_sha256": rows_sha256, "layers": sorted(numbers),
        "layer meaning": layer_meaning, "rows": len(keys), "keys": list(keys), "parts": list(parts),
        "word_pieces": list(word_pieces), "files": files,
    }
    rm.write_json(folder / "index.json", index)
    return index


# ---------------------------------------------------------------------------- metrics


def _losses(log):
    losses = [entry["loss"] for entry in log]
    if not losses:
        return {"steps": 0}
    finite = all(math.isfinite(loss) for loss in losses)
    head, tail = losses[: min(3, len(losses))], losses[-min(3, len(losses)):]
    return {
        "steps": len(losses), "first": losses[0], "last": losses[-1], "every loss a number": finite,
        "mean of the first three": statistics.fmean(head) if finite else None,
        "mean of the last three": statistics.fmean(tail) if finite else None,
    }


def seconds_per_training_row(calls, step_seconds):
    """The training steps' seconds per row, after the first step (which also warms up). The trial's
    steps are not all full: 200 rows make six steps of 32 and one of 8 on each pass, so a mean per
    step would understate a full step."""
    rows = Counter()
    for call in calls:
        if call["phase"] == "training":
            rows[call["call"]] += call["batch_size"]
    later = [step for step in step_seconds if step != 1 and rows[step]]
    if not later:
        return None
    return sum(step_seconds[step] for step in later) / sum(rows[step] for step in later)


def attempt_record(group_size, calls, log, step_seconds, error=None, limit=MEMORY_LIMIT_BYTES):
    """One training attempt at one group size: its card peak against the limit, its step times and
    losses, and any out-of-memory error. fits is True only with no error and a peak at or under the
    limit."""
    peak = card_peak_bytes(calls)
    return {
        "group size": group_size,
        "groups per step": check_group_size(group_size),
        "out of memory": error,
        "card peak bytes": peak,
        "card peak, GB of 10^9 bytes": None if peak is None else peak / 1e9,
        "limit, GB": limit / 1e9,
        "fits": error is None and peak is not None and peak <= limit,
        "step seconds": rm.step_seconds_summary(step_seconds),
        "seconds per training row, after the first step": seconds_per_training_row(calls, step_seconds),
        "losses": _losses(log),
    }


def group_size_advice(runs):
    """From the trial's LoRA runs: the group size for the full run. 8 if every method fits in groups
    of 8, 4 if some method needs 4 and every method fits in 4; otherwise None, and the batch stops
    and asks Joseph (the plan, section 11, item 3)."""
    fits = {}
    for run in runs:
        attempts = run.get("attempts")
        if not attempts:
            continue
        fits[run["run"]] = {attempt["group size"]: attempt["fits"] for attempt in attempts}
    if not fits:
        return {"group size": None, "reason": "no LoRA run in this notebook"}
    if all(found.get(8) for found in fits.values()):
        return {"group size": 8, "reason": "every LoRA method fits in groups of 8", "fits by run": fits}
    if all(found.get(8) or found.get(4) for found in fits.values()):
        return {"group size": 4, "reason": "a LoRA method passes the limit in groups of 8; all fit in groups of 4",
                "fits by run": fits}
    return {"group size": None, "reason": "a LoRA method passes the limit even in groups of 4: ask Joseph",
            "fits by run": fits}


def run_metrics(*, mode, part, run, method, seed, phases, samples, calls, codecarbon, cu_per_hour, usd_per_cu,
                setup, data, not_recorded, energy_counter, log=None, step_seconds=None, attempts=None,
                predictions=None):
    """One run's metrics.json: its phases, its calls by phase, its training, its card peak, its
    scores on the validation rows, and its cost and CO2."""
    missing = dict(not_recorded)
    if not energy_counter.get("available"):
        missing["card energy, NVML counter"] = energy_counter.get("reason unavailable") or "unavailable"
    missing.setdefault("output_tokens", lr.OUTPUT_TOKENS)
    for name in phases:
        if not (codecarbon or {}).get(name):
            missing.setdefault(f"codecarbon, {name}", "CodeCarbon gave no figures")
    by_phase = {}
    for phase in sorted({call["phase"] for call in calls}):
        chosen = [call for call in calls if call["phase"] == phase]
        summary = lr.calls_summary(chosen)
        card_j = summary["card_j, counter, total"] if summary["calls the counter measured"] == summary["calls"] else None
        if card_j is None:
            card_j = summary["card_j, power trace, total"]
        by_phase[phase] = {
            "calls": summary,
            "cost and co2": lr.usd_and_co2(summary["seconds, total"], card_j, summary["plays"],
                                           summary["word pieces, total"], cu_per_hour, usd_per_cu),
            "card peak bytes": card_peak_bytes(chosen),
        }
    first_phase = min(phases.values(), key=lambda record: record["start"])
    last_phase = max(phases.values(), key=lambda record: record["end"])
    whole = last_phase["end"] - first_phase["start"]
    whole_counter_mj = lr.energy_mj(first_phase.get("card_energy_mj_start"), last_phase.get("card_energy_mj_end"))
    whole_trace_j = rm.integrate_joules(samples, "card_watts", first_phase["start"], last_phase["end"])
    whole_card_j = whole_counter_mj / 1000 if whole_counter_mj is not None else whole_trace_j
    scored = [call for call in calls if call["phase"] == "scoring"]
    return rm.json_safe({
        "mode": mode,
        "part": part,
        "run": run,
        "method": {"key": method, **METHODS[method], "scale": lora_scale(method)},
        "seed": seed,
        "setup": setup,
        "data": data,
        "phases": lr.phase_report(phases, samples, codecarbon, cu_per_hour, usd_per_cu),
        "calls by phase": by_phase,
        "training": None if log is None else {
            "steps": len(log),
            "step seconds": rm.step_seconds_summary(step_seconds or {}),
            "losses": _losses(log),
            "attempts": attempts,
        },
        "card peak bytes, every call": card_peak_bytes(calls),
        "validation scores": None if predictions is None else accuracy_summary(predictions),
        "decisions": None if predictions is None else {
            "decisions": len(predictions),
            "seconds per decision, mean": statistics.fmean(p["seconds"] for p in predictions) if predictions else None,
            "word pieces per decision, mean": statistics.fmean(p["prompt_tokens"] for p in predictions) if predictions else None,
        },
        "this run, all phases": {
            "seconds": whole,
            "card_wh, counter": None if whole_counter_mj is None else whole_counter_mj / 3.6e6,
            "card_wh, power trace": rm.watt_hours(whole_trace_j),
            "co2 from": "the counter" if whole_counter_mj is not None else "the power trace",
            **lr.usd_and_co2(whole, whole_card_j, len(scored), sum(c["word pieces, total"] for c in scored),
                             cu_per_hour, usd_per_cu),
        },
        "energy counter": energy_counter,
        "output tokens": 0,
        "cost method": "hours x CU_PER_HOUR x USD_PER_CU",
        "co2 factor, g per kWh": rm.CO2_G_PER_KWH,
        "not_recorded": missing,
    })


def run_summary(metrics):
    """One line per run for the batch's metrics and the notebook's printout."""
    whole = metrics["this run, all phases"]
    scores = metrics.get("validation scores") or {}
    training = metrics.get("training") or {}
    return {
        "run": metrics["run"],
        "method": metrics["method"]["key"],
        "seed": metrics["seed"],
        "seconds": whole["seconds"],
        "compute_units": whole["compute_units"],
        "usd": whole["usd"],
        "card_wh, counter": whole["card_wh, counter"],
        "card_wh, power trace": whole["card_wh, power trace"],
        "co2_g, card": whole["co2_g, card"],
        "card peak bytes": metrics["card peak bytes, every call"],
        "training steps": training.get("steps"),
        "seconds per step, mean after the first": (training.get("step seconds") or {}).get("mean_after_first"),
        "losses": training.get("losses"),
        "attempts": training.get("attempts"),
        "exact match": (scores.get("all") or {}).get("exact match"),
        "exact match, preflop": (scores.get("preflop") or {}).get("exact match"),
        "exact match, postflop": (scores.get("postflop") or {}).get("exact match"),
        "action accuracy": (scores.get("all") or {}).get("action accuracy"),
        "phase seconds": {name: phase["seconds"] for name, phase in metrics["phases"].items()},
        "calls by phase, seconds per row": {
            name: block["calls"].get("seconds per play") for name, block in metrics["calls by phase"].items()
        },
        "rows by phase": {name: block["calls"].get("plays") for name, block in metrics["calls by phase"].items()},
    }


# The plan's allowance for saving one LoRA model's adapters (section 8: "loading and saving (1)").
SAVE_SECONDS = 30.0


def _measured_per_row(run, group_size):
    attempt = next((a for a in run.get("attempts") or [] if a["group size"] == group_size), None)
    per_row = None if attempt is None else attempt["seconds per training row, after the first step"]
    return per_row, attempt


def predict_full_run(trial_runs, *, setup_seconds, cu_per_hour, group_size, trial_units, rows=None):
    """The full run's expected minutes and compute units per part, from the trial's measurements.

    Each part costs the trial's setup (mount, install, download, the prompts' word pieces). Part 1
    adds head only's loading and reading check, its recording of every training and validation row
    at the trial's seconds per row, the saving of those numbers scaled by rows, and its one-at-a-time
    scoring of the validation rows. Each LoRA model adds its loading, 170 steps of 32 rows at the
    trial's seconds per training row at the chosen group size (after the first step), the first
    step's extra seconds, the reading check after training, the validation rows one at a time, and
    SAVE_SECONDS for saving. rows defaults to the plan's 5,440 training and 3,300 validation rows.

    A method that fit in groups of 8 never tried 4 in the trial. When the advice is 4, its seconds
    per row are its groups-of-8 seconds times the slowdown that the methods which tried both sizes
    showed (their median ratio), or times 1 if none did; the forecast names each such estimate."""
    rows = rows or {"train": sum(PART_SIZES["train"].values()), "validation": sum(PART_SIZES["validation"].values())}
    by_method = {run["method"]: run for run in trial_runs}
    missing = [method for method in METHODS if method not in by_method]
    if missing:
        raise ValueError(f"the trial has no run for {missing}")

    def phase(run, name):
        return run["phase seconds"].get(name, 0.0)

    head = by_method["head_only"]
    recorded = (head.get("rows by phase") or {}).get("recording")
    head_seconds = (
        phase(head, "load") + phase(head, "reading_check")
        + head["calls by phase, seconds per row"]["recording"] * (rows["train"] + rows["validation"])
        + (phase(head, "save_numbers") * (rows["train"] + rows["validation"]) / recorded if recorded else 0.0)
        + head["calls by phase, seconds per row"]["scoring"] * (rows["validation"] + WARMUP_CALLS)
    )
    lora_methods = ("lora_4bit", "lora_16bit", "rslora_64")
    ratios = []
    for method in lora_methods:
        at8, at4 = _measured_per_row(by_method[method], 8)[0], _measured_per_row(by_method[method], 4)[0]
        if at8 and at4:
            ratios.append(at4 / at8)
    slowdown = statistics.median(ratios) if ratios else 1.0
    per_model, how, assumed = {}, {}, []
    for method in lora_methods:
        run = by_method[method]
        per_row, attempt = _measured_per_row(run, group_size)
        how[method] = f"measured in groups of {group_size}"
        if per_row is None and group_size == 4:
            per_row, attempt = _measured_per_row(run, 8)
            if per_row is not None:
                per_row *= slowdown
                how[method] = (f"groups of 8 x {slowdown:.3f}, the slowdown in groups of 4 "
                               + ("of the methods that tried both" if ratios else "assumed, none tried both"))
                if not ratios:
                    assumed.append(method)
        if per_row is None:
            raise ValueError(f"the trial has no step time for {method} in groups of {group_size}")
        first = (attempt["step seconds"] or {}).get("first")
        first_extra = max(0.0, first - ROWS_PER_STEP * per_row) if first is not None else 0.0
        per_model[method] = (
            phase(run, "load") + STEPS * ROWS_PER_STEP * per_row + first_extra
            + phase(run, "reading_check_after_training")
            + run["calls by phase, seconds per row"]["scoring"] * (rows["validation"] + WARMUP_CALLS) + SAVE_SECONDS
        )
    parts = {
        1: setup_seconds + head_seconds + len(SEEDS) * per_model["lora_4bit"],
        2: setup_seconds + len(SEEDS) * per_model["lora_16bit"],
        3: setup_seconds + len(SEEDS) * per_model["rslora_64"],
    }
    units = {part: rm.compute_units(seconds, cu_per_hour) for part, seconds in parts.items()}
    total = sum(units.values())
    return {
        "group size": group_size,
        "minutes by part": {part: seconds / 60 for part, seconds in parts.items()},
        "compute units by part": units,
        "compute units, full run": total,
        "compute units, trial": trial_units,
        "compute units, trial and full run": total + trial_units,
        "cap": COMPUTE_UNIT_CAP,
        # Groups of 4 run slower per row than groups of 8; with that slowdown assumed, the total
        # comes out low, so whether the run stays within the cap is not known.
        "within the cap": None if assumed else total + trial_units < COMPUTE_UNIT_CAP,
        **({"within the cap, why not known": (
            f"{', '.join(assumed)} ran only in groups of 8, and no method measured the slowdown in groups of 4, "
            "so their times assume none and the total comes out low")} if assumed else {}),
        "minutes per model": {"head_only": head_seconds / 60, **{m: s / 60 for m, s in per_model.items()}},
        "seconds per training row, how found": how,
        "method": "the trial's measured seconds, scaled to the full run's rows and steps",
    }


def batch_metrics(*, mode, part, times, runs, samples, cu_per_hour, usd_per_cu, compute_units_at_start, spent_before,
                  energy, not_recorded, prompts, download, prediction=None, advice=None, setup_phases=None, proof=None):
    """batch_metrics.json: the whole run's time, card energy and cost, the cap, each run's line, the
    prompts' word pieces, the setup's phases and, after the trial, the float32 proof reading, the
    group-size advice and the full run's forecast."""
    wall = times["end"] - times["start"]
    missing = dict(not_recorded)
    if compute_units_at_start is None:
        missing["compute_units_at_start"] = "COMPUTE_UNITS_AT_START was left empty"
    used = lr.energy_mj(energy.get("start"), energy.get("end"))
    units = rm.compute_units(wall, cu_per_hour)
    return rm.json_safe({
        "mode": mode,
        "part": part,
        "runs": runs,
        "seconds": {
            "wall, settings cell to the last run": wall,
            "setup: mount, install, rows, download and word pieces": times["setup_end"] - times["start"],
            "runs": sum(run["seconds"] for run in runs),
        },
        "prompts": prompts,
        "download": {k: v for k, v in download.items() if k != "files"},
        "card_energy": {
            "wh, counter, setup end to the end": None if used is None else used / 3.6e6,
            "wh, power trace, whole run": rm.watt_hours(rm.integrate_joules(samples, "card_watts", times["start"], times["end"])),
            "readings": len(samples),
        },
        "cost": {
            "method": "hours x CU_PER_HOUR x USD_PER_CU",
            "cu_per_hour": cu_per_hour,
            "usd_per_cu": usd_per_cu,
            "compute_units_at_start": compute_units_at_start,
            "compute_units_run": units,
            "usd_run": rm.cost_usd(wall, cu_per_hour, usd_per_cu),
            "compute_units_setup": rm.compute_units(times["setup_end"] - times["start"], cu_per_hour),
            "compute units spent before this run": spent_before,
            "compute units, batch so far": spent_before + units,
            "cap": COMPUTE_UNIT_CAP,
        },
        "setup phases": setup_phases,
        "float32 proof reading": proof,
        "group size advice": advice,
        "full run forecast": prediction,
        "output tokens": 0,
        "not_recorded": missing,
    })


def word_piece_summary(pieces_by_part, streets_by_part, cap):
    """The prompts' word pieces, measured with the real tokenizer: per part, per street and overall,
    with the longest and the 8 longest training prompts (the widest group of 8)."""
    def stats(values):
        values = sorted(values)
        if not values:
            return {"rows": 0}
        return {"rows": len(values), "median": statistics.median(values), "mean": statistics.fmean(values),
                "95th percentile": values[min(len(values) - 1, math.ceil(0.95 * len(values)) - 1)], "longest": values[-1]}

    every = [n for values in pieces_by_part.values() for n in values]
    by_street = {}
    for part, values in pieces_by_part.items():
        for n, street in zip(values, streets_by_part[part]):
            by_street.setdefault(street, []).append(n)
    train = sorted(pieces_by_part.get("train", []), reverse=True)
    return {
        "by part": {part: stats(values) for part, values in pieces_by_part.items()},
        "by street": {street: stats(values) for street, values in sorted(by_street.items())},
        "every row": stats(every),
        "the 8 longest training prompts": train[:8],
        "MAX_SEQ_LENGTH": cap,
    }
