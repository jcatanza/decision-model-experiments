"""Batch 3: our own decision model, built with the Hugging Face libraries and no Unsloth code.

Both designs read Qwen3.5-4B at the same place. The prompt lists a play's actions as A, B and C,
in the order Unsloth showed them (sorted by name), and ends where the model's answer begins.

- The letter design reads the model's own probability for each letter there. The untrained run
  reads the model as downloaded; the trained runs add LoRA adapters and train them with cross
  entropy over the play's letters.
- The frozen-model design keeps the model as downloaded, records its last list of 2,560 numbers
  at the same place (the output layer's input), and trains one layer on them: 2,560 x 3 weights
  and 3 biases, one score for each of the three actions.

The batch 3 notebooks carry this module word for word. It imports only the standard library at
the top; the parts that need torch, transformers or peft import them inside the function, so the
laptop's tests can import the rest without them.
"""

import math
import random
import time

LETTERS = ("A", "B", "C")
ACTION_NAMES = ("field_goal", "punt", "try_for_first_down")  # sorted, as Unsloth shows them
ACTION_LABELS = {
    "field_goal": "Field goal",
    "punt": "Punt",
    "try_for_first_down": "Try for a first down",
}
INSTRUCTION = "Answer with the letter of the best action."
# How the chat template ends the prompt with thinking switched off (chat_template.jinja at the
# pinned revision, lines 150 to 153). The answer's first word piece comes next.
THINKING_OFF_TAIL = "<|im_start|>assistant\n<think>\n\n</think>\n\n"

# Unsloth's choices at commit af8f6be, copied so that only the design changes.
# The layers LoRA trains: unsloth/models/decision.py, line 816.
LORA_TARGET_MODULES = (
    r"model\.(?:language_model\.)?layers\.\d+\..*\."
    r"(q_proj|k_proj|v_proj|o_proj|in_proj_qkv|in_proj_z|out_proj|gate_proj|up_proj|down_proj)"
)
# The layers kept in 16-bit numbers when the rest load in 4-bit: unsloth_zoo's
# SKIP_QUANTIZATION_MODULES (unsloth_zoo/peft_utils.py, lines 133 to 154, commit 751675f) and
# unsloth's CLEF_4BIT_SKIP_MODULES (unsloth/models/decision.py, lines 625 to 631).
KEEP_16_BIT = (
    "lm_head", "multi_modal_projector", "merger", "modality_projection", "mm_projector", "router",
    "mlp.gate", "block_sparse_moe.gate", "moe.gate", "shared_expert_gate", "mamba", "audio_tower",
    "vision_tower", "visual", "vision_embedder", "embed_vision", "embed_audio", "score",
    "classifier", "qa_outputs",
    "model.visual", r".*\.visual\..*", "in_proj_a", "in_proj_b", "in_proj_qkv",
)

DESIGNS = ("untrained", "letter", "frozen")
# The runs, in order: (design, seed). The untrained run has no seed and comes first, because it
# records the numbers the frozen-model runs train on.
RUNS = {
    "trial": (("untrained", None), ("letter", 3407), ("frozen", 3407)),
    "full": (
        ("untrained", None),
        ("letter", 3407), ("letter", 3408), ("letter", 3409),
        ("frozen", 3407), ("frozen", 3408), ("frozen", 3409),
    ),
}
# The frozen-model layer's shrinkage strengths. A 5-fold cross-check within the training games
# picks one; the held-out plays never take part. The trial of 14 December 2026 picked 1.0, the top
# of the first range (1e-4 to 1.0), with the cross-check loss still falling, so the range now runs
# to 1,000; the result says when the pick sits at either end.
HEAD_STRENGTHS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)
HEAD_FOLDS = 5
HEAD_ITERATIONS = 200
TRIAL_HEAD_TRAIN_PLAYS = 200  # the trial trains the layer on this many training plays
# Two readings of the same letter scores must agree this closely, in logits. A wrong position or a
# padding fault shows up as several units.
CHECK_TOLERANCE = 0.5


# ---------------------------------------------------------------------------- runs


def run_name(design, seed):
    return design if seed is None else f"{design}_seed{seed}"


def check_runs(runs):
    """Stop on an unknown design, a missing or stray seed, a repeat, or an untrained run not first."""
    names = []
    for design, seed in runs:
        if design not in DESIGNS:
            raise ValueError(f"unknown design {design!r}; the designs are {DESIGNS}")
        if (design == "untrained") != (seed is None):
            raise ValueError(f"{design}: only the untrained run has no seed")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise ValueError(f"{design}: the seed {seed!r} is not a whole number")
        names.append(run_name(design, seed))
    if len(set(names)) != len(names):
        raise ValueError(f"a run repeats: {names}")
    if not names or runs[0][0] != "untrained":
        raise ValueError("the untrained run must come first: it records the frozen model's numbers")
    return names


# ---------------------------------------------------------------------------- prompts


def sorted_names(row):
    """The play's actions, sorted by name, as Unsloth showed them."""
    names = sorted(option["name"] for option in row["options"])
    if not 2 <= len(names) <= len(LETTERS):
        raise ValueError(f"{row['play_key']}: {len(names)} actions; the letters cover 2 or 3")
    unknown = [name for name in names if name not in ACTION_LABELS]
    if unknown:
        raise ValueError(f"{row['play_key']}: unknown actions {unknown}")
    return names


def user_message(row):
    """The play's state, its actions with letters, and the instruction."""
    descriptions = {option["name"]: option["description"] for option in row["options"]}
    lines = [
        f"{letter}. {ACTION_LABELS[name]}: {descriptions[name]}"
        for letter, name in zip(LETTERS, sorted_names(row))
    ]
    return f"{row['state']}\n\nActions:\n" + "\n".join(lines) + f"\n\n{INSTRUCTION}"


def examples(rows, part, trial_only=False, limit=None):
    """The plays of one part ("train" or "heldout"), in file order, as the runs use them."""
    if part not in ("train", "heldout"):
        raise ValueError(f"part must be 'train' or 'heldout', not {part!r}")
    chosen = [row for row in rows if row["split"] == part and (row["trial"] or not trial_only)]
    if limit is not None:
        chosen = chosen[:limit]
    out = []
    for row in chosen:
        names = sorted_names(row)
        if row["gold"] not in names:
            raise ValueError(f"{row['play_key']}: the gold action {row['gold']!r} is not offered")
        out.append({
            "play_key": row["play_key"],
            "game_id": row["game_id"],
            "names": names,
            "gold_index": names.index(row["gold"]),
            "message": user_message(row),
        })
    return out


def letter_allowed(example):
    """Which of the letters A, B and C the play offers."""
    return [i < len(example["names"]) for i in range(len(LETTERS))]


def action_allowed(example):
    """Which of the three actions, in ACTION_NAMES order, the play offers."""
    return [name in example["names"] for name in ACTION_NAMES]


def action_gold(example):
    return ACTION_NAMES.index(example["names"][example["gold_index"]])


def by_letter(example, action_scores):
    """The play's scores in its own order (its letters), from scores in ACTION_NAMES order."""
    return [action_scores[ACTION_NAMES.index(name)] for name in example["names"]]


# ---------------------------------------------------------------------------- training plan


def steps_per_pass(plays, batch_size, accumulation):
    return math.ceil(math.ceil(plays / batch_size) / accumulation)


def step_plan(plays, batch_size, accumulation, passes, seed, max_steps=None):
    """The optimizer steps, each a list of batches of play indices, with a fresh shuffle on each
    pass, as the Hugging Face trainer does. max_steps cuts the plan short (the trial)."""
    total = steps_per_pass(plays, batch_size, accumulation) * passes if max_steps is None else max_steps
    rng = random.Random(seed)
    steps, done = [], 0
    while len(steps) < total:
        order = list(range(plays))
        rng.shuffle(order)
        batches = [order[i:i + batch_size] for i in range(0, plays, batch_size)]
        for start in range(0, len(batches), accumulation):
            end = min(start + accumulation, len(batches))
            steps.append({"epoch": done + end / len(batches), "batches": batches[start:end]})
            if len(steps) == total:
                break
        done += 1
    return steps


def cosine_with_warmup(step, warmup_steps, total_steps):
    """The learning rate's multiplier after step steps: a straight rise over the warm-up, then half a
    cosine down to 0. It is the Hugging Face trainer's "cosine" schedule
    (transformers.get_cosine_schedule_with_warmup, one half cycle), written out here."""
    if step < warmup_steps:
        return step / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))


def game_folds(games, folds, seed):
    """A fold number for each play, dealing whole games, so no game sits in two folds."""
    unique = sorted(set(games))
    random.Random(seed).shuffle(unique)
    fold_of = {game: i % folds for i, game in enumerate(unique)}
    return [fold_of[game] for game in games]


# ---------------------------------------------------------------------------- probabilities


def softmax(scores, temperature=1.0):
    if not temperature > 0:
        raise ValueError(f"the temperature must be positive, not {temperature}")
    scaled = [z / temperature for z in scores]
    top = max(scaled)
    weights = [math.exp(z - top) for z in scaled]
    total = sum(weights)
    return [w / total for w in weights]


def mean_nll(score_rows, gold, temperature):
    """The mean negative log likelihood of the gold actions."""
    total = 0.0
    for scores, g in zip(score_rows, gold):
        scaled = [z / temperature for z in scores]
        top = max(scaled)
        total += top + math.log(sum(math.exp(z - top) for z in scaled)) - scaled[g]
    return total / len(score_rows)


def fit_temperature(score_rows, gold, low=0.05, high=20.0, iterations=100):
    """The temperature in [low, high] that minimizes mean_nll, as Unsloth's calibration does. The
    likelihood is convex in 1 / temperature, so a golden-section search on that finds it."""
    if not score_rows:
        raise ValueError("no plays to fit a temperature on")
    a, b = 1 / high, 1 / low
    phi = (math.sqrt(5) - 1) / 2

    def loss(beta):
        return mean_nll(score_rows, gold, 1 / beta)

    c, d = b - phi * (b - a), a + phi * (b - a)
    fc, fd = loss(c), loss(d)
    for _ in range(iterations):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = loss(c)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = loss(d)
    return 2 / (a + b)


def calibration_error(top_probs, correct, bins=10):
    """The gap between confidence and accuracy, averaged over 10 equal-width bins, weighted by plays."""
    n = len(top_probs)
    groups = {}
    for p, ok in zip(top_probs, correct):
        groups.setdefault(min(int(p * bins), bins - 1), []).append((p, ok))
    return sum(
        abs(sum(ok for _, ok in members) / len(members) - sum(p for p, _ in members) / len(members))
        * len(members) / n
        for members in groups.values()
    )


def cross_check(score_rows, gold, minimum=10):
    """Unsloth's check of a temperature: deal the plays alternately into two groups, fit a
    temperature on each group and score the other group with it. Returns the pooled accuracy and
    calibration error, and the temperature fitted on every play; None below minimum plays, where
    Unsloth fits nothing (unsloth/models/_decision_common.py, line 604)."""
    n = len(score_rows)
    if n < minimum:
        return None
    groups = (list(range(0, n, 2)), list(range(1, n, 2)))
    top, correct, temperatures = [], [], []
    for scored, fitted in ((0, 1), (1, 0)):
        t = fit_temperature([score_rows[i] for i in groups[fitted]], [gold[i] for i in groups[fitted]])
        temperatures.append(t)
        for i in groups[scored]:
            p = softmax(score_rows[i], t)
            best = max(range(len(p)), key=p.__getitem__)
            top.append(p[best])
            correct.append(best == gold[i])
    return {
        "items": n,
        "accuracy": sum(correct) / n,
        "ece": calibration_error(top, correct),
        "temperatures, cross-check": temperatures,
        "temperature": fit_temperature(score_rows, gold),
    }


def prediction(example, scores, seconds, prompt_tokens, temperature=None):
    """One line of predictions.jsonl, in the format the scorer reads. scores are in the play's
    own order, its letters."""
    names = example["names"]
    if len(scores) != len(names):
        raise ValueError(f"{example['play_key']}: {len(scores)} scores for {len(names)} actions")
    return {
        "play_key": example["play_key"],
        "order": list(names),
        "order_seen": list(names),
        "probs": dict(zip(names, softmax(scores))),
        "probs_calibrated": None if temperature is None else dict(zip(names, softmax(scores, temperature))),
        "seconds": float(seconds),
        "prompt_tokens": int(prompt_tokens),
    }


def run_summary(design, seed, metrics):
    """One line per run for the batch's metrics and the notebook's printout."""
    calibration = metrics["data"].get("calibration") or {}
    return {
        "run": run_name(design, seed),
        "design": design,
        "seed": seed,
        "seconds": metrics["seconds"]["wall, this run: load to metrics"],
        "training_steps": metrics["training"]["steps"],
        "decisions": metrics["decisions"].get("decisions"),
        "compute_units": metrics["cost"]["compute_units_run"],
        "usd": metrics["cost"]["usd_run"],
        "card_wh_training": metrics["card_energy"]["wh_training"],
        "card_wh_prediction": metrics["card_energy"]["wh_prediction"],
        "last_train_loss": metrics["data"].get("last_train_loss"),
        "calibrated_accuracy": calibration.get("accuracy"),
    }


# ---------------------------------------------------------------------------- the model (torch)


def quantization_config():
    """Unsloth's 4-bit settings (unsloth/models/decision.py, lines 634 to 647), for a bfloat16 card."""
    import torch
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_skip_modules=list(KEEP_16_BIT),
    )


def load_model(model_dir):
    """The model in 4-bit numbers, in the class its config names, and its tokenizer."""
    import torch
    import transformers

    config = transformers.AutoConfig.from_pretrained(model_dir)
    architecture = config.architectures[0]
    model = getattr(transformers, architecture).from_pretrained(
        model_dir,
        quantization_config=quantization_config(),
        dtype=torch.bfloat16,
        device_map={"": 0},
    )
    model.config.use_cache = False
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_dir)
    return model, tokenizer, architecture


def layer_census(model):
    """How many linear layers loaded in 4-bit and in 16-bit numbers, by part of the model."""
    counts = {}
    for name, module in model.named_modules():
        kind = type(module).__name__
        if kind not in ("Linear", "Linear4bit"):
            continue
        part = "vision" if ".visual." in f".{name}." else "language" if ".layers." in name else "other"
        key = f"{part}, {kind}"
        counts[key] = counts.get(key, 0) + 1
    return {"linear layers by part and kind": counts, "memory_footprint_bytes": model.get_memory_footprint()}


def add_lora(model, seed, r, alpha, dropout):
    """LoRA adapters on Unsloth's layers, seeded as Unsloth seeds them (transformers.set_seed)."""
    from peft import LoraConfig, get_peft_model
    from transformers import set_seed

    set_seed(seed)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    peft_model = get_peft_model(
        model,
        LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, bias="none", target_modules=LORA_TARGET_MODULES),
    )
    return peft_model, {
        "lora modules": sum(1 for _, module in peft_model.named_modules() if hasattr(module, "lora_A") and len(module.lora_A)),
        "trainable parameters": sum(p.numel() for p in peft_model.parameters() if p.requires_grad),
        "all parameters": sum(p.numel() for p in peft_model.parameters()),
    }


def prompt_text(tokenizer, example):
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": example["message"]}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if not text.endswith(THINKING_OFF_TAIL):
        raise RuntimeError(f"the chat template did not end the prompt with thinking off: {text[-80:]!r}")
    return text


def encode(tokenizer, examples_):
    return [tokenizer(prompt_text(tokenizer, ex), add_special_tokens=False)["input_ids"] for ex in examples_]


def letter_token_ids(tokenizer, example):
    """The word piece of each letter right after the prompt. Stops unless each letter is exactly
    one word piece added to the prompt's own word pieces."""
    prompt = prompt_text(tokenizer, example)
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


def _device(model):
    return model.get_input_embeddings().weight.device


def _sync(device):
    import torch

    if device.type == "cuda":
        torch.cuda.synchronize()


def _bfloat16(device):
    """bfloat16 autocast on the card; off elsewhere (the laptop's tests), so those run in float32."""
    import torch

    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


def _batch(batch_ids, pad_id, device):
    import torch

    width = max(len(ids) for ids in batch_ids)
    input_ids = torch.full((len(batch_ids), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch_ids), width), dtype=torch.long)
    for i, ids in enumerate(batch_ids):  # padding on the right: a prompt's last word piece is unchanged
        input_ids[i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        mask[i, : len(ids)] = 1
    last = torch.tensor([len(ids) - 1 for ids in batch_ids], dtype=torch.long)
    return input_ids.to(device), mask.to(device), last


def read_last(model, batch_ids, pad_id, letter_ids, features=False, every_position=False):
    """Each prompt's letter scores at its last word piece, as float32 (plays x 3), and, if asked,
    the model's last list of numbers there: the input of the output layer.

    The model computes scores only at the prompts' last positions (logits_to_keep). every_position
    computes them everywhere instead; check_reading compares the two."""
    import torch

    device = _device(model)
    input_ids, mask, last = _batch(batch_ids, pad_id, device)
    if every_position:
        keep, column = 0, last
    else:
        positions = torch.unique(last)  # sorted
        keep, column = positions.to(device), torch.searchsorted(positions, last)
    captured = []
    handle = None
    if features:
        handle = model.get_output_embeddings().register_forward_pre_hook(lambda module, args: captured.append(args[0]))
    try:
        out = model(input_ids=input_ids, attention_mask=mask, logits_to_keep=keep, use_cache=False)
    finally:
        if handle is not None:
            handle.remove()
    rows = torch.arange(len(batch_ids), device=device)
    column = column.to(device)
    scores = out.logits[rows, column][:, letter_ids].float()
    hidden = captured[-1][rows, column].float() if features else None
    return scores, hidden


def check_reading(model, batch_ids, pad_id, letter_ids):
    """Two checks on one batch, as the largest differences in logits: the scores at the kept
    positions against the scores computed everywhere, and each play read in the batch against
    the same play read alone."""
    import torch

    with torch.no_grad(), _bfloat16(_device(model)):
        kept, _ = read_last(model, batch_ids, pad_id, letter_ids)
        everywhere, _ = read_last(model, batch_ids, pad_id, letter_ids, every_position=True)
        alone = torch.cat([read_last(model, [ids], pad_id, letter_ids)[0] for ids in batch_ids])
    result = {
        "plays": len(batch_ids),
        "kept positions against every position": float((kept - everywhere).abs().max()),
        "in a batch against alone": float((kept - alone).abs().max()),
    }
    for check, value in result.items():
        if check != "plays" and not value <= CHECK_TOLERANCE:
            raise RuntimeError(f"reading check failed: {check} differ by {value} logits")
    return result


def masked_scores(scores, allowed):
    """Scores with the actions a play does not offer set to minus infinity."""
    import torch

    allowed = torch.tensor(allowed, dtype=torch.bool, device=scores.device)
    return scores.masked_fill(~allowed, float("-inf"))


def train_letters(model, ids, allowed, gold, letter_ids, pad_id, *, seed, batch_size, accumulation,
                  passes, learning_rate, warmup_steps, weight_decay, max_steps=None, max_grad_norm=1.0):
    """Train the LoRA adapters with cross entropy over each play's letters.

    Batch 1's settings: AdamW, a cosine schedule with warm-up and gradient clipping at 1.0, the
    Hugging Face trainer's defaults. The loss is averaged over the plays of each step. Returns the
    log in the trainer's format and each step's seconds."""
    import torch
    import torch.nn.functional as F

    device = _device(model)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=learning_rate, weight_decay=weight_decay)
    plan = step_plan(len(ids), batch_size, accumulation, passes, seed, max_steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: cosine_with_warmup(step, warmup_steps, len(plan))
    )
    log, seconds = [], {}
    for number, step in enumerate(plan, start=1):
        _sync(device)
        began = time.time()
        optimizer.zero_grad(set_to_none=True)
        plays = sum(len(batch) for batch in step["batches"])
        total = 0.0
        for batch in step["batches"]:
            with _bfloat16(device):
                scores, _ = read_last(model, [ids[i] for i in batch], pad_id, letter_ids)
            target = torch.tensor([gold[i] for i in batch], device=scores.device)
            loss = F.cross_entropy(masked_scores(scores, [allowed[i] for i in batch]), target, reduction="sum") / plays
            loss.backward()
            total += float(loss.detach())
        grad_norm = torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
        rate = scheduler.get_last_lr()[0]
        optimizer.step()
        scheduler.step()
        _sync(device)
        seconds[number] = time.time() - began
        log.append({"step": number, "epoch": step["epoch"], "loss": total, "learning_rate": rate, "grad_norm": float(grad_norm)})
    model.eval()
    return log, seconds


def score_one_by_one(model, ids, pad_id, letter_ids, features=False):
    """Read each play alone, as one decision is made, and time each read."""
    import torch

    device = _device(model)
    model.eval()
    out = []
    with torch.no_grad(), _bfloat16(device):
        for play_ids in ids:
            _sync(device)
            began = time.perf_counter()
            scores, hidden = read_last(model, [play_ids], pad_id, letter_ids, features=features)
            _sync(device)
            out.append({
                "scores": scores[0].tolist(),
                "seconds": time.perf_counter() - began,
                "prompt_tokens": len(play_ids),
                "hidden": None if hidden is None else hidden[0].cpu(),
            })
    return out


def read_batched(model, ids, pad_id, letter_ids, batch_size=8):
    """The last lists of numbers for many plays, in batches, untimed: a plays x 2,560 tensor."""
    import torch

    model.eval()
    parts = []
    with torch.no_grad(), _bfloat16(_device(model)):
        for start in range(0, len(ids), batch_size):
            _, hidden = read_last(model, ids[start:start + batch_size], pad_id, letter_ids, features=True)
            parts.append(hidden.cpu())
    return torch.cat(parts)


def fit_layer(x, allowed, gold, strength, iterations=HEAD_ITERATIONS):
    """One layer of 3 x 2,560 weights and 3 biases, fitted by L-BFGS: the mean cross entropy over
    each play's actions plus strength x the sum of the squared weights. It starts from zero and the
    loss has one minimum, so the fit does not depend on a seed."""
    import torch
    import torch.nn.functional as F

    weight = torch.zeros((len(ACTION_NAMES), x.shape[1]), device=x.device, requires_grad=True)
    bias = torch.zeros(len(ACTION_NAMES), device=x.device, requires_grad=True)
    target = torch.tensor(gold, device=x.device)
    optimizer = torch.optim.LBFGS([weight, bias], lr=1.0, max_iter=iterations, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(masked_scores(x @ weight.T + bias, allowed), target) + strength * (weight ** 2).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return weight.detach(), bias.detach()


def train_frozen_layer(features, allowed, gold, games, seed, strengths=HEAD_STRENGTHS, folds=HEAD_FOLDS,
                       iterations=HEAD_ITERATIONS):
    """Standardize the numbers, pick the shrinkage strength by a cross-check over folds of whole
    training games (the seed deals the games), then fit the layer on every training play."""
    import torch
    import torch.nn.functional as F

    device = "cuda" if torch.cuda.is_available() else "cpu"
    features = features.to(device)
    mean = features.mean(0)
    std = features.std(0).clamp_min(1e-6)
    x = (features - mean) / std
    fold = game_folds(games, folds, seed)
    by_strength = {}
    for strength in strengths:
        total = 0.0
        for k in range(folds):
            fit = [i for i, f in enumerate(fold) if f != k]
            held = [i for i, f in enumerate(fold) if f == k]
            if not fit or not held:
                raise ValueError(f"fold {k} is empty: too few training games for {folds} folds")
            w, b = fit_layer(x[fit], [allowed[i] for i in fit], [gold[i] for i in fit], strength, iterations)
            with torch.no_grad():
                scores = masked_scores(x[held] @ w.T + b, [allowed[i] for i in held])
                total += float(F.cross_entropy(scores, torch.tensor([gold[i] for i in held], device=device), reduction="sum"))
        by_strength[strength] = total / len(fold)
    best = min(strengths, key=by_strength.get)
    weight, bias = fit_layer(x, allowed, gold, best, iterations)
    return {
        "weight": weight.cpu(), "bias": bias.cpu(), "mean": mean.cpu(), "std": std.cpu(),
        "strength": best,
        "strength at an end of the range": best in (min(strengths), max(strengths)),
        "cross-check loss by strength": {f"{s:g}": v for s, v in by_strength.items()},
        "folds": folds,
    }


def layer_scores(layer, features):
    """Each play's three scores, in ACTION_NAMES order, as lists."""
    x = (features - layer["mean"]) / layer["std"]
    return (x @ layer["weight"].T + layer["bias"]).tolist()


def layer_record(layer):
    """The fitted layer as plain lists, for head.json."""
    return {
        "actions": list(ACTION_NAMES),
        "weight": layer["weight"].tolist(),
        "bias": layer["bias"].tolist(),
        "mean": layer["mean"].tolist(),
        "std": layer["std"].tolist(),
        "strength": layer["strength"],
        "strength at an end of the range": layer["strength at an end of the range"],
        "cross-check loss by strength": layer["cross-check loss by strength"],
        "folds": layer["folds"],
    }
