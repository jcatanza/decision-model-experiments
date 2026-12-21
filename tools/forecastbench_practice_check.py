#!/usr/bin/env python3
"""The practice check of the ForecastBench design: does a question's text help a simple rule?

This is step 1 of records/forecastbench_test_design_decision_models_12-21-2026-rev01.md.
ForecastBench collects yes-or-no questions from prediction markets and forecasting
sites, with the crowd's price for each. Two simple rules correct that price: one sees
the price alone, and one also sees numbers that summarize the question's text. No
language model runs here. A small text model on the laptop makes the numbers.

ANSWERS. This script gets every answer from PracticeAnswers in
tools/forecastbench_count.py, which raises an error when it is asked for the answer of
any question that is not a practice question. The test questions' answers stay unread
until after 31 January 2027.

THE CHOICES, fixed on 21 December 2026 (request 403), and committed before any price in
this data was compared with an answer:
  1. Questions: the usable practice questions of the design. Each was first priced, was
     listed to close and was answered by 28 February 2026, and its answer is dated after
     the day of that first price. Each counts once, at its first price.
  2. Events: two questions belong to one event when any of the count's three estimates
     joins them (merged_groups in tools/forecastbench_count.py), over the usable
     practice questions. Every fold and every bootstrap sample keeps whole events.
  3. Price rule: q = sigmoid(a * logit(p) + b), the recalibration curve of
     tools/crowd_forecast_check.py. It clips p to 0.0001 and 0.9999, and a tiny penalty
     (0.000001) on a and b keeps its fit finite.
  4. Text rule: q = sigmoid(a * logit(p) + b + w . z). The 384 numbers z come from the
     text model all-MiniLM-L6-v2, for the question's text, a line break and its
     background. An empty background adds nothing. The model reads the first 256 word
     pieces. Each number is standardized (its mean taken away, then divided by its
     standard deviation) with the training part's own mean and deviation. The fit
     minimizes the summed log loss plus penalty / 2 times the sum of the squared w. The
     tiny penalty of choice 3 stays on a and b, and no other penalty touches them.
  5. Penalties tried: 1, 3, 10, 30, 100, 300, 1,000, 3,000, 10,000, 30,000, 100,000,
     300,000 and 1,000,000, and "text weights exactly zero", which is the price rule. The
     lowest mean Brier score in the inner cross-check wins. A tie goes to the stronger
     penalty.
  6. Folds: 5. The events are shuffled with numpy's generator and a seed, and each event
     in turn joins the fold that holds the fewest questions so far (the first such fold in
     a tie). The inner 5-fold cross-check deals the events of each outer training part the
     same way, with the pair (seed, number of the outer fold, from 1) as its seed.
  7. Margins tried: 0.00 to 0.20 in steps of 0.01. For each rule, the margin with the
     highest mean gain per question in the inner cross-check wins, on the forecasts that
     the inner cross-check held out (for the text rule, those of the chosen penalty). A
     tie goes to the larger margin.
  8. Bets: one share at the crowd's price p. A rule bets yes when q - p is more than the
     margin, bets no when p - q is more than the margin, and otherwise does not bet. A yes
     bet gains 1 - p or loses p. A no bet gains p or loses 1 - p. Fees and the way a bet
     moves the price are ignored.
  9. The main deal has seed 3407. Twenty other deals, with seeds 1 to 20, repeat the whole
     nested cross-check. They show how far the main difference moves with the deal, and
     they decide nothing.
 10. Ranges: the 2.5th and 97.5th percentiles of 10,000 bootstrap samples, seed 3407. Each
     sample redraws whole events with replacement, and every figure of one table uses the
     same redraws. The held-out forecasts are not fitted again inside a sample.
 11. Main difference: the text rule's Brier score minus the price rule's, on held-out
     folds of the main deal. The smallest difference the check could find is 2.80
     (1.96 + 0.84) times its bootstrap standard error.
 12. The reading, from the design:
       the difference is zero or more: "the text adds little beyond the price";
       it is below zero and its range includes zero: "not separated";
       it is below zero and so is its whole range: "the text improves on the price".
 13. Repeats, which decide nothing: each source site alone, with the forecasts and bets of
     the main deal; and two sets that leave out questions whose answers may have been known
     early. The narrow set leaves out a question whose wording sets a deadline on or before
     the day of its price, or whose listed close is on or before that day. These are the
     count's two warning signs, moved from 1 March 2026 to the day of the price. The wide
     set also leaves out a question whose recorded answer date is later than its wording's
     deadline or its listed close.
     One more repeat runs the main deal again with wider events. It also joins two
     questions when the cosine similarity of their text numbers is 0.80 or more. The
     count's estimates miss some rival outcomes of one contest, and pairs asked on two
     sites. If related questions leaked between folds, the text rule would do worse here.
 14. A wording's deadline is read by code from the question's text. It is the end of the
     latest year named, or the latest day or month named with that year. "Before 2026"
     means the end of 2025, and "2024-25" means 2025. A text that names no year has no deadline here.
 15. Final rules: both rules are fitted once more on all the usable practice questions. The
     penalty and the margins are chosen by one 5-fold cross-check over the main deal's
     folds, in the way of choices 5 and 7. The fitted numbers are rounded to 10 significant
     digits and saved, so the later test uses rules fixed today.
 16. The best simple rule is the bettor with the highest held-out mean gain per question in
     the main deal, among never betting, always betting no, the price rule and the text
     rule. A tie goes to the one named first.

ADDED AFTER THE RESULTS were seen, on 21 December 2026. These figures sit under
"added after the results" in results.json. They are outside the choices above, and they do
not decide the reading:
  - the text rule's mean Brier score at every penalty, from the one cross-check of choice 15;
  - the mean loss per question, on the practice questions that entered and are not usable,
    that would cancel the gain of always betting no.
The charts' labels were also moved. No other figure changed.

HOW TO RUN. DATA is the folder of tools/forecastbench_count.py. MODEL holds the text
model's files. EMB is a folder outside every repository for the text model's numbers. OUT
is a results folder under runs/. Run the script from the repository, never from DATA.

  Make the text model's numbers (about a minute; no price is compared with an answer):
      UV_CONSTRAINT=<file holding torch<2.15> HF_HUB_OFFLINE=1 \\
      uvx --offline --python 3.13 --with torch --with transformers --with numpy \\
          --with pyarrow --with pandas python -I tools/forecastbench_practice_check.py \\
          embed ~/data/forecasting/forecastbench_2026-12-21 \\
          ~/data/models/all-MiniLM-L6-v2 ~/data/forecasting/forecastbench_embeddings
  Fit, score and draw the charts:
      uvx --offline --with numpy --with matplotlib python -I \\
          tools/forecastbench_practice_check.py check \\
          ~/data/forecasting/forecastbench_2026-12-21 \\
          ~/data/forecasting/forecastbench_embeddings --out OUT

The check writes results.json, fitted_rules.json, two charts and forecasts.jsonl, which
holds each question's id, held-out forecasts and bets, and no text and no answer.
"""

from __future__ import annotations

import argparse
import calendar
import datetime as dt
import hashlib
import json
import re
import sys
import time
from pathlib import Path

# Python's -I flag leaves the script's own folder off the import path. Add back this
# tools folder only.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import crowd_forecast_check as crowd  # noqa: E402
import forecastbench_count as fb  # noqa: E402

SEED = 3407
OTHER_DEALS = tuple(range(1, 21))
N_FOLDS = 5
N_BOOT = 10_000
PENALTIES = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6, float("inf"))
MARGINS = tuple(round(0.01 * i, 2) for i in range(21))
TINY = 1e-6                      # the penalty on a and b, as in crowd.fit_recalibration
TIE = 1e-12
EMBED_NAME = "forecastbench_practice"
MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MAX_PIECES = 256
ALIKE = 0.80                     # cosine similarity that joins two questions in the wider events
BETTORS = ("never betting", "always betting no", "price rule", "text rule")


# --------------------------------------------------------------------------
# The questions
# --------------------------------------------------------------------------

def question_text(record: dict) -> str:
    """The question's text, then a line break and its background when it has one."""
    background = record["background"].strip()
    return record["question"].strip() + ("\n" + background if background else "")


_YEAR = re.compile(r"\b(20[0-4]\d)\b")
_MONTH = {name[:3].lower(): i for i, name in enumerate(calendar.month_name) if name}
_MONTH_RE = (r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
             r"sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")


def wording_deadline(text: str) -> str | None:
    """The deadline that a question's wording names, as choice 14 reads it, or None."""
    t = re.sub(r"\b(20[0-4]\d)-(0[1-9]|1[0-2])-([0-3]\d)\b",
               lambda m: f"{calendar.month_name[int(m.group(2))]} {m.group(3)}, {m.group(1)}", text).lower()
    t = re.sub(r"\b20(\d\d)\s*[-–/]\s*(\d\d)\b(?!\s*[-–/]\s*\d)",
               lambda m: "20" + m.group(2) if int(m.group(2)) == int(m.group(1)) + 1 else m.group(0), t)
    years = [int(y) for y in _YEAR.findall(t)]
    if not years:
        return None
    year = max(years)
    if re.search(rf"\bbefore {year}\b", t):
        return f"{year - 1}-12-31"
    named = []
    for before, month, after in re.findall(
            rf"(?:\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?)?\b{_MONTH_RE}\b\.?\s*"
            rf"(\d{{1,2}})?(?:st|nd|rd|th)?,?\s*(?:of )?{year}\b", t):
        m, day = _MONTH[month[:3]], after or before
        last = calendar.monthrange(year, m)[1]
        named.append(f"{year}-{m:02d}-{min(int(day), last) if day and int(day) else last:02d}")
    return max(named) if named else f"{year}-12-31"


def known_early(record: dict, answered: str) -> tuple[bool, bool]:
    """Whether a question carries a warning sign: (narrow, wide), as in choice 13."""
    ends = [d for d in (wording_deadline(record["question"]), record["close"]) if d]
    narrow = any(end <= record["decided"] for end in ends)
    return narrow, narrow or any(end < answered for end in ends)


def practice_records(data: Path) -> tuple[list[dict], dict]:
    """The usable practice questions in the order of their keys, and their events."""
    questions, dates = fb.read_questions(data), fb.read_answer_dates(data)
    usable = fb.PracticeAnswers(data).usable()
    admitted = fb.practice_by_dates(questions, dates)
    records = [dict(admitted[k], answered=dates[k]) for k in sorted(usable)]
    return records, fb.merged_groups(records)


def wider_events(events, x, np, alike=ALIKE):
    """Join events further: two questions whose text numbers are this alike share one (choice 13)."""
    unit = x / np.linalg.norm(x, axis=1, keepdims=True)
    _, event = np.unique(events, return_inverse=True)
    joined = np.zeros((event.max() + 1,) * 2, dtype=bool)
    for i, j in zip(*np.nonzero(unit @ unit.T >= alike)):
        joined[event[i], event[j]] = True
    name = np.arange(len(joined))
    while True:                              # each event takes the lowest number that it can reach
        lowest = np.array([name[row].min() for row in joined])
        if (lowest == name).all():
            return name[event]
        name = lowest


def text_keys(records: list[dict]) -> list[str]:
    """One line per question that changes when its id or its text changes."""
    return [f"{r['source']}|{r['id']}|{hashlib.sha256(question_text(r).encode()).hexdigest()}" for r in records]


def embed(data: Path, model_dir: Path, emb_dir: Path) -> dict:
    """Make or reuse the text model's numbers for the practice questions. Uses no price and no answer."""
    import numpy as np
    import sprout_knn_check as knn
    if (knn.MODEL_ID, knn.MODEL_REVISION, knn.MAX_TOKENS) != (MODEL_ID, MODEL_REVISION, MAX_PIECES):
        raise ValueError("the text model differs from the one that this check names")
    fb.check_manifest(data)
    records, _ = practice_records(data)
    emb_dir.mkdir(parents=True, exist_ok=True)
    texts, box = [question_text(r) for r in records], {}
    emb, pieces, meta = knn.get_embeddings(EMBED_NAME, np.array(text_keys(records)), texts, emb_dir, box, model_dir)
    embedder = box.get("e") or knn.Embedder(model_dir)
    alone = embedder.encode(texts[:100], batch=1)
    return {"questions": len(texts), "numbers per question": int(emb.shape[1]),
            "word pieces, median": float(np.median(pieces)),
            "texts longer than 256 word pieces": int((pieces > MAX_PIECES).sum()),
            "largest difference when 100 texts are read alone": float(np.abs(alone - emb[:100]).max()),
            "sha256": meta["emb_sha256"]}


def load_embeddings(emb_dir: Path, records: list[dict], np):
    """The saved numbers, checked against the questions' own texts and the file's SHA-256."""
    stem = emb_dir / f"minilm_l6_v2_{EMBED_NAME}"
    meta = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
    want = {"model": MODEL_ID, "revision": MODEL_REVISION, "max_tokens": MAX_PIECES, "rows": len(records),
            "keys_sha256": hashlib.sha256("\n".join(text_keys(records)).encode()).hexdigest()}
    if any(meta.get(k) != v for k, v in want.items()):
        raise ValueError("the saved text numbers are for other questions or another model; run embed again")
    path = Path(f"{stem}_emb.npy")
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta["emb_sha256"]:
        raise ValueError("the saved text numbers do not match their SHA-256")
    pieces = np.load(f"{stem}_lengths.npy", allow_pickle=False)
    return np.load(path, allow_pickle=False).astype(float), pieces, meta


# --------------------------------------------------------------------------
# The two rules
# --------------------------------------------------------------------------

def sigmoid(z, np):
    return 1 / (1 + np.exp(-np.clip(z, -700, 700)))


def deal(events, seed, np, k=N_FOLDS):
    """Fold number of each question, 0 to k - 1. Whole events stay together (choice 6)."""
    _, event = np.unique(events, return_inverse=True)
    size = np.bincount(event)
    fold_of, held = np.empty(len(size), dtype=int), np.zeros(k, dtype=int)
    for e in np.random.default_rng(seed).permutation(len(size)):
        f = int(np.argmin(held))
        fold_of[e] = f
        held[f] += size[e]
    return fold_of[event]


def standardizer(x, np):
    """The mean and standard deviation of each column. A column that never varies gets 1."""
    mean, sd = x.mean(axis=0), x.std(axis=0)
    return mean, np.where(sd > 1e-12, sd, 1.0)


def fit_text_curve(z, p, y, penalty, np, start=None, iters=200):
    """The text rule's weights w, then a and b, by Newton's method (choice 4).

    Each step is halved until the penalized loss does not rise. A fit that has not
    settled after iters steps stops the run."""
    n, k = z.shape
    x = np.column_stack([z, crowd.logit(p, np), np.ones(n)])
    shrink = np.concatenate([np.full(k, float(penalty)), [TINY, TINY]])

    def loss(w):
        t = x @ w
        return float((np.logaddexp(0, t) - y * t).sum() + 0.5 * (shrink * w * w).sum())

    w = np.concatenate([np.zeros(k), [1.0, 0.0]]) if start is None else start.copy()
    now = loss(w)
    for _ in range(iters):
        q = sigmoid(x @ w, np)
        g = x.T @ (q - y) + shrink * w
        h = (x * (q * (1 - q))[:, None]).T @ x
        h[np.diag_indices_from(h)] += shrink
        step = np.linalg.solve(h, g)
        new = loss(w - step)
        halvings = 0
        while new > now + 1e-12 * (1 + abs(now)) and halvings < 60:
            step, halvings = step / 2, halvings + 1
            new = loss(w - step)
        w, now = w - step, new
        if np.max(np.abs(step)) < 1e-8:
            return w
    raise RuntimeError("the text rule's curve did not settle")


def text_path(x, p, y, penalties, np):
    """The text rule fitted at several penalties: a function that forecasts with each.

    The strongest penalty is fitted first and each fit starts from the last, which only
    saves time. An infinite penalty gives the price rule itself."""
    mean, sd = standardizer(x, np)
    z, fits, start = (x - mean) / sd, {}, None
    for penalty in sorted(penalties, reverse=True):
        if penalty == float("inf"):
            a, b = crowd.fit_recalibration(p, y, np)
            fits[penalty] = np.concatenate([np.zeros(x.shape[1]), [a, b]])
        else:
            start = fits[penalty] = fit_text_curve(z, p, y, penalty, np, start)

    def forecast(penalty, x_new, p_new):
        w = fits[penalty]
        return sigmoid(((x_new - mean) / sd) @ w[:-2] + w[-2] * crowd.logit(p_new, np) + w[-1], np)
    return forecast, fits, (mean, sd)


def choose_penalty(scores: dict[float, float]) -> float:
    """The penalty with the lowest mean Brier score. A tie goes to the stronger one."""
    best = min(scores.values())
    return max(penalty for penalty, s in scores.items() if s <= best + TIE)


def choose_margin(q, p, y, np) -> tuple[float, dict[float, float]]:
    """The margin with the highest mean gain per question. A tie goes to the larger one."""
    scores = {m: float(crowd.payoff(crowd.decide_from_estimate(q, p, m, np), p, y).mean()) for m in MARGINS}
    best = max(scores.values())
    return max(m for m, s in scores.items() if s >= best - TIE), scores


def cross_forecasts(x, p, y, fold, np):
    """Held-out forecasts of the price rule, and of the text rule at every penalty."""
    q_price, q_text = np.empty(len(p)), {penalty: np.empty(len(p)) for penalty in PENALTIES}
    for f in np.unique(fold):
        out, fit = fold == f, fold != f
        a, b = crowd.fit_recalibration(p[fit], y[fit], np)
        q_price[out] = crowd.apply_recalibration(a, b, p[out], np)
        forecast, _, _ = text_path(x[fit], p[fit], y[fit], PENALTIES, np)
        for penalty in PENALTIES:
            q_text[penalty][out] = forecast(penalty, x[out], p[out])
    return q_price, q_text


def choose_settings(x, p, y, fold, np) -> dict:
    """The penalty and both margins, from one cross-check over the given folds."""
    q_price, q_text = cross_forecasts(x, p, y, fold, np)
    brier = {penalty: float(((q - y) ** 2).mean()) for penalty, q in q_text.items()}
    penalty = choose_penalty(brier)
    price_margin, price_gain = choose_margin(q_price, p, y, np)
    text_margin, text_gain = choose_margin(q_text[penalty], p, y, np)
    return {"penalty": penalty, "price_margin": price_margin, "text_margin": text_margin,
            "brier_by_penalty": brier, "price_gain_by_margin": price_gain, "text_gain_by_margin": text_gain}


def nested(x, p, y, events, seed, np) -> dict:
    """The whole nested cross-check for one deal: held-out forecasts, bets and settings."""
    n = len(p)
    fold = deal(events, seed, np)
    out = {"fold": fold, "settings": [], "q_price": np.empty(n), "q_text": np.empty(n),
           "d_price": np.zeros(n, dtype=int), "d_text": np.zeros(n, dtype=int)}
    for f in range(N_FOLDS):
        held, fit = fold == f, fold != f
        inner = deal(events[fit], (seed, f + 1), np)
        chosen = choose_settings(x[fit], p[fit], y[fit], inner, np)
        a, b = crowd.fit_recalibration(p[fit], y[fit], np)
        forecast, _, _ = text_path(x[fit], p[fit], y[fit], [chosen["penalty"]], np)
        out["q_price"][held] = crowd.apply_recalibration(a, b, p[held], np)
        out["q_text"][held] = forecast(chosen["penalty"], x[held], p[held])
        for rule in ("price", "text"):
            out[f"d_{rule}"][held] = crowd.decide_from_estimate(
                out[f"q_{rule}"][held], p[held], chosen[f"{rule}_margin"], np)
        out["settings"].append({
            "fold": f + 1, "questions held out": int(held.sum()), "questions fitted on": int(fit.sum()),
            "penalty": label(chosen["penalty"]), "price rule's margin": chosen["price_margin"],
            "text rule's margin": chosen["text_margin"], "a": a, "b": b})
    return out


def label(penalty: float) -> float | str:
    return "text weights exactly zero" if penalty == float("inf") else penalty


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------

def per_question(p, y, deal_result: dict, np) -> dict:
    """Every figure whose mean is reported, one value per question."""
    crowd_b, price_b, text_b = ((q - y) ** 2 for q in (p, deal_result["q_price"], deal_result["q_text"]))
    never, always_no = np.zeros(len(p)), crowd.payoff(-np.ones(len(p)), p, y)
    price_g, text_g = (crowd.payoff(deal_result[d], p, y) for d in ("d_price", "d_text"))
    return {
        "brier": {"crowd's price": crowd_b, "price rule": price_b, "text rule": text_b},
        "brier_differences": {"text rule minus price rule": text_b - price_b,
                              "price rule minus crowd's price": price_b - crowd_b,
                              "text rule minus crowd's price": text_b - crowd_b},
        "gain": dict(zip(BETTORS, (never, always_no, price_g, text_g))),
        "gain_minus_always_no": {"never betting": never - always_no, "price rule": price_g - always_no,
                                 "text rule": text_g - always_no}}


def score(p, y, events, deal_result: dict, np, n_boot=N_BOOT, keep=None) -> dict:
    """Means over the kept questions, with ranges from redrawing whole events."""
    keep = np.ones(len(p), dtype=bool) if keep is None else keep
    n = int(keep.sum())
    tables = per_question(p, y, deal_result, np)
    flat = [(t, name, values[keep]) for t, columns in tables.items() for name, values in columns.items()]
    kept_events = events[keep]
    totals = crowd.resampled_totals([np.ones(n)] + [v for _, _, v in flat], kept_events, np, n_boot, SEED)
    out: dict = {"questions": n, "events": int(len(np.unique(kept_events))),
                 "answered yes": int(y[keep].sum()), "mean price": float(p[keep].mean())}
    for i, (table, name, values) in enumerate(flat, start=1):
        out.setdefault(table, {})[name] = crowd.ratio_summary(totals[:, i], totals[:, 0], float(values.mean()), np)
    out["bets"] = {rule: {"yes": int((d[keep] > 0).sum()), "no": int((d[keep] < 0).sum()),
                          "none": int((d[keep] == 0).sum())}
                   for rule, d in (("price rule", deal_result["d_price"]), ("text rule", deal_result["d_text"]))}
    return out


def calibration_table(p, y, events, np, n_boot=N_BOOT) -> list[dict]:
    """The crowd's price against the share answered yes, in ten equal parts of the price scale."""
    bins = crowd.bin_index(p, np)
    columns = []
    for b in range(crowd.N_BINS):
        inside = (bins == b).astype(float)
        columns += [inside, inside * y, inside * (y - p)]
    totals = crowd.resampled_totals(columns, events, np, n_boot, SEED)
    rows = []
    for b in range(crowd.N_BINS):
        inside = bins == b
        n = int(inside.sum())
        row = {"from": b / crowd.N_BINS, "to": (b + 1) / crowd.N_BINS, "questions": n}
        if n:
            size = totals[:, 3 * b]
            row |= {"mean price": float(p[inside].mean()),
                    "share answered yes": crowd.ratio_summary(totals[:, 3 * b + 1], size, float(y[inside].mean()), np),
                    "share minus price": crowd.ratio_summary(
                        totals[:, 3 * b + 2], size, float((y - p)[inside].mean()), np)}
        rows.append(row)
    return rows


def reading(difference: dict) -> str:
    """The reading fixed in the design, from the text rule's Brier score minus the price rule's."""
    if difference["mean"] >= 0:
        return "the text adds little beyond the price"
    if difference["high"] < 0:
        return "the text improves on the price"
    return "not separated"


def best_simple_rule(gains: dict[str, dict]) -> str:
    """The bettor with the highest held-out mean gain. A tie goes to the one named first."""
    best = max(gains[name]["mean"] for name in BETTORS)
    return next(name for name in BETTORS if gains[name]["mean"] >= best - TIE)


# --------------------------------------------------------------------------
# The rules for the later test
# --------------------------------------------------------------------------

def rounded(values) -> list[float]:
    return [float(f"{v:.10g}") for v in values]


def fit_final(x, p, y, chosen, np) -> dict:
    """Both rules fitted on every usable practice question, with the settings of choice 15."""
    _, fits, (mean, sd) = text_path(x, p, y, {chosen["penalty"], float("inf")}, np)
    a, b = fits[float("inf")][-2:]
    w = fits[chosen["penalty"]]
    text = {"margin": chosen["text_margin"], "penalty": label(chosen["penalty"]),
            "a": rounded([w[-2]])[0], "b": rounded([w[-1]])[0]}
    if chosen["penalty"] != float("inf"):
        text |= {"means": rounded(mean), "standard deviations": rounded(sd), "weights": rounded(w[:-2])}
    return {"fitted on": len(p), "price is clipped to": [1e-4, 1 - 1e-4],
            "text model": {"name": MODEL_ID, "revision": MODEL_REVISION, "word pieces read": MAX_PIECES,
                           "text": "the question, a line break and its background; no line break without a background"},
            "price rule": {"a": rounded([a])[0], "b": rounded([b])[0], "margin": chosen["price_margin"]},
            "text rule": text}


def apply_final(rules: dict, p, x, np) -> dict:
    """Forecasts and bets of the saved rules, for later prices p and text numbers x."""
    price, text = rules["price rule"], rules["text rule"]
    q_price = crowd.apply_recalibration(price["a"], price["b"], p, np)
    z = text["a"] * crowd.logit(p, np) + text["b"]
    if "weights" in text:
        z = z + ((x - np.array(text["means"])) / np.array(text["standard deviations"])) @ np.array(text["weights"])
    q_text = sigmoid(z, np)
    return {"q_price": q_price, "q_text": q_text,
            "d_price": crowd.decide_from_estimate(q_price, p, price["margin"], np),
            "d_text": crowd.decide_from_estimate(q_text, p, text["margin"], np)}


# --------------------------------------------------------------------------
# The check
# --------------------------------------------------------------------------

def analyse(x, p, y, events, sources, narrow, wide, np, n_boot=N_BOOT,
            other_deals=OTHER_DEALS) -> tuple[dict, dict, dict]:
    """Every figure of the report. Returns the results, the final rules and the main deal."""
    main = nested(x, p, y, events, SEED, np)
    overall = score(p, y, events, main, np, n_boot)
    difference = overall["brier_differences"]["text rule minus price rule"]
    deals = []
    for seed in other_deals:
        other = nested(x, p, y, events, seed, np)
        t = per_question(p, y, other, np)
        deals.append({"seed": seed,
                      "text rule's Brier score minus the price rule's":
                          float(t["brier_differences"]["text rule minus price rule"].mean()),
                      "price rule's Brier score minus the crowd's":
                          float(t["brier_differences"]["price rule minus crowd's price"].mean()),
                      "gain of the price rule": float(t["gain"]["price rule"].mean()),
                      "gain of the text rule": float(t["gain"]["text rule"].mean()),
                      "penalties chosen": [s["penalty"] for s in other["settings"]]})
    moved = sorted(d["text rule's Brier score minus the price rule's"] for d in deals)
    wider = wider_events(events, x, np)
    results = {
        "reading": reading(difference),
        "smallest difference the check could find": crowd.detectable(difference["se"]),
        "best simple rule by held-out mean gain": best_simple_rule(overall["gain"]),
        "main deal": overall,
        "settings by outer fold": main["settings"],
        "other deals": {"deals": deals, "summary of the text rule's Brier score minus the price rule's": {
            "lowest": moved[0], "median": float(np.median(moved)), "highest": moved[-1],
            "deals below zero": sum(v < 0 for v in moved), "deals": len(moved)}} if deals else {},
        "calibration of the crowd's price": calibration_table(p, y, events, np, n_boot),
        "by source site": {s: score(p, y, events, main, np, n_boot, sources == s) for s in sorted(set(sources))},
        "without the narrow set of early answers": score(p, y, events, main, np, n_boot, ~narrow),
        "without the wide set of early answers": score(p, y, events, main, np, n_boot, ~wide),
        "with wider events": score(p, y, wider, nested(x, p, y, wider, SEED, np), np, n_boot),
    }
    chosen = choose_settings(x, p, y, main["fold"], np)
    results["added after the results"] = {"text rule's Brier score by penalty, one cross-check": {
        str(label(penalty)): brier for penalty, brier in chosen["brier_by_penalty"].items()}}
    return results, fit_final(x, p, y, chosen, np), main


INK, MUTED, GRID, BLUE = "#191919", "#666666", "#e3e3e3", "#257de0"


def _bare_axes(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)


def draw_calibration(results: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [r for r in results["calibration of the crowd's price"] if r["questions"]]
    fig, ax = plt.subplots(figsize=(6.2, 6.2))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, zorder=1)
    for r in rows:
        share = r["share answered yes"]
        ax.plot([r["mean price"]] * 2, [share["low"], share["high"]], color=BLUE, lw=2, zorder=2)
        ax.scatter([r["mean price"]], [share["mean"]], s=64, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(str(r["questions"]), (r["mean price"], share["mean"]), textcoords="offset points",
                    xytext=(8, -4), fontsize=9, color=INK)
    ax.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02), aspect="equal")
    ax.set_xlabel("crowd's price (mean of each tenth of the scale)", color=INK, fontsize=10)
    ax.set_ylabel("share answered yes", color=INK, fontsize=10)
    ax.set_title(f"{results['main deal']['questions']} practice questions, by the crowd's price",
                 color=INK, fontsize=11, loc="left")
    _bare_axes(ax)
    fig.text(0.02, 0.012, "Each number counts the questions at that dot. Each bar is the 95% range.\n"
             "On the line, price and share are equal.",
             fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.055, 1, 1))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def draw_scores(results: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    main = results["main deal"]
    panels = (("Brier score minus the crowd's (left is better)",
               [("price rule", main["brier_differences"]["price rule minus crowd's price"]),
                ("text rule", main["brier_differences"]["text rule minus crowd's price"])]),
              ("Mean gain per question, in shares (right is better)",
               [(name, main["gain"][name]) for name in BETTORS]))
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.8), gridspec_kw={"height_ratios": [2, 4]})
    for ax, (title, rows) in zip(axes, panels):
        ax.axvline(0, color=MUTED, lw=1, zorder=1)
        for i, (name, v) in enumerate(rows):
            ax.plot([v["low"], v["high"]], [-i, -i], color=BLUE, lw=2, zorder=2)
            ax.scatter([v["mean"]], [-i], s=64, color=BLUE, edgecolor="white", linewidth=1.5, zorder=3)
            ax.annotate(f"{v['mean']:+.4f}" if v["mean"] else "0", (v["mean"], -i), textcoords="offset points",
                        xytext=(0, 9) if v["mean"] else (8, 6), ha="center", fontsize=9, color=INK)
        ax.set_yticks([-i for i in range(len(rows))], [name for name, _ in rows])
        ax.set_ylim(-len(rows) + 0.5, 0.75)
        ax.margins(x=0.12)
        ax.xaxis.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_title(title, color=INK, fontsize=10.5, loc="left")
        _bare_axes(ax)
        ax.tick_params(axis="y", colors=INK, length=0)
        ax.spines["left"].set_visible(False)
    fig.text(0.02, 0.012, "Each bar is the 95% range from 10,000 bootstrap samples of whole events.",
             fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def check(data: Path, emb_dir: Path, out_dir: Path) -> dict:
    import numpy as np
    began = time.time()
    fingerprints = fb.check_manifest(data)
    records, events_of = practice_records(data)
    answers = fb.PracticeAnswers(data)
    keys = [(r["source"], r["id"]) for r in records]
    x, pieces, meta = load_embeddings(emb_dir, records, np)
    p = np.array([r["price"] for r in records])
    if not ((p > 0) & (p < 1)).all():
        raise ValueError("a practice question has no price strictly between 0 and 1")
    y = np.array([float(answers.value(k)) for k in keys])
    events = np.array(["|".join(events_of[k]) for k in keys])
    sources = np.array([r["source"] for r in records])
    signs = [known_early(r, r["answered"]) for r in records]
    narrow, wide = (np.array([s[i] for s in signs]) for i in (0, 1))
    results, rules, main = analyse(x, p, y, events, sources, narrow, wide, np)
    counts = fb.count(data)
    if counts["practice"]["not usable"]:
        results["added after the results"]["loss per unusable question that cancels always betting no"] = (
            results["main deal"]["gain"]["always betting no"]["mean"] * len(records) / counts["practice"]["not usable"])

    out_dir.mkdir(parents=True, exist_ok=True)
    rules_text = json.dumps(rules, indent=1) + "\n"
    (out_dir / "fitted_rules.json").write_text(rules_text, encoding="utf-8")
    today = dt.datetime.now(dt.timezone.utc)
    results = {
        "made": today.strftime("%Y-%m-%d %H:%M UTC"),
        "data": {"source": "ForecastBench, Forecasting Research Institute, CC BY-SA 4.0",
                 "files matched to their SHA-256": len(fingerprints),
                 "MANIFEST.txt sha256": hashlib.sha256((data / "MANIFEST.txt").read_bytes()).hexdigest()},
        "counts": counts,
        "text": {"model": MODEL_ID, "revision": MODEL_REVISION, "numbers sha256": meta["emb_sha256"],
                 "texts longer than 256 word pieces": int((pieces > MAX_PIECES).sum()),
                 "word pieces, median": float(np.median(pieces)),
                 "questions without a background": sum(not r["background"].strip() for r in records)},
        "early answers": {"left out of the narrow set": int(narrow.sum()), "left out of the wide set": int(wide.sum())},
        **results,
        "fitted rules": {"sha256": hashlib.sha256(rules_text.encode()).hexdigest(), "bytes": len(rules_text.encode()),
                         "price rule": rules["price rule"],
                         "text rule": {k: v for k, v in rules["text rule"].items() if not isinstance(v, list)}},
        "seconds": round(time.time() - began),
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    with open(out_dir / "forecasts.jsonl", "w", encoding="utf-8") as f:
        for i, k in enumerate(keys):
            f.write(json.dumps({"source": k[0], "id": k[1], "fold": int(main["fold"][i]) + 1, "price": float(p[i]),
                                "price rule": float(main["q_price"][i]), "text rule": float(main["q_text"][i]),
                                "price rule's bet": int(main["d_price"][i]),
                                "text rule's bet": int(main["d_text"][i])}) + "\n")
    draw_calibration(results, out_dir / "calibration.png")
    draw_scores(results, out_dir / "scores.png")
    return results


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    e = sub.add_parser("embed", help="make the text model's numbers")
    e.add_argument("data", type=Path)
    e.add_argument("model_dir", type=Path)
    e.add_argument("emb_dir", type=Path)
    c = sub.add_parser("check", help="fit, score and draw the charts")
    c.add_argument("data", type=Path)
    c.add_argument("emb_dir", type=Path)
    c.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    if args.command == "embed":
        print(json.dumps(embed(args.data, args.model_dir, args.emb_dir), indent=1))
        return
    r = check(args.data, args.emb_dir, args.out)
    print(json.dumps({k: r[k] for k in ("reading", "best simple rule by held-out mean gain", "seconds")}, indent=1))
    print("wrote", args.out / "results.json")


if __name__ == "__main__":
    main()
