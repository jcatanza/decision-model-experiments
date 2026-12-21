"""Gather every number of batch 5's report from its saved records, and draw its charts.

From the repository root, after decision_model/fit_poker_heads.py has fitted head only:

    uvx --offline --with numpy --with matplotlib python -I decision_model/batch5_report.py \\
        --runs <part 1's folder> <seed 3409's folder> <part 2's folder> <part 3's folder> \\
        --fit <the fitter's --out folder> --rows runs/batch5/rows_pokerbench_batch5.jsonl \\
        --hosted-calls <the 3,300-decision run's calls.jsonl> \\
        --opus-calls <the first 100's calls.jsonl> <the new 400's calls.jsonl> \\
        --billed "trial=0.74" --billed "part 1=17.12" ... --results <results.json> --scores-chart <png> --betting-chart <png>

No model runs. Before any score, it checks that the nine LoRA runs of the full batch are there once
each with status ok, and that every version scored exactly the 3,300 validation rows, with the rows
file's moves and gold answers. Then it writes one results file:

- exact match and action accuracy per version and per method, overall, pre-flop, post-flop and by
  the solver's kind of move, beside the untrained model, two heuristic rules and the hosted models;
- paired differences on the same decisions, each marked as fixed in the plan or added later, with
  two 95% ranges: one from bootstrap samples that redraw the decisions with the seeds held fixed,
  one from a t-interval that treats each trained version's score as one sample (training luck);
- betting where Check is listed: how much probability each version gives it, and what it picks;
- training loss, time, card energy, memory, compute units and the reading checks.

--billed gives the compute units of each run that Joseph's balances settled. Their sum must equal
the units that part 3's notebook counted as spent before it, unless part 3 is billed too; until
then part 3's units come from its notebook's clock.
"""

import argparse
import csv
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if __package__ in (None, ""):  # run as a script: python -I puts no folder of ours on the path
    sys.path.insert(0, str(ROOT))

from decision_model import hosted_poker_scoring as hs  # noqa: E402
from decision_model import poker_build as pb  # noqa: E402
from decision_model import run_metrics as rm  # noqa: E402

HEAD_ONLY = "head_only"
UNTRAINED = "untrained"
METHODS = (HEAD_ONLY, "lora_4bit", "lora_16bit", "rslora_64")
LORA_METHODS = METHODS[1:]
MOST_COMMON, FIRST_LISTED = "most-common-move rule", "first listed move"
GEMMA, QWEN = "google/gemma-4-26b-a4b-it", "qwen/qwen3.5-397b-a17b"
OPUS = "anthropic/claude-opus-5.5"
PART_3 = "part 3"  # the name --billed uses for part 3's rerun
LAST_STEPS = 17  # a tenth of the 170 steps
DIFFERENCES = (  # the first, the second, and whether the plan's section 5 fixed the comparison
    ("lora_4bit", HEAD_ONLY, True), ("lora_16bit", HEAD_ONLY, True), ("rslora_64", HEAD_ONLY, True),
    ("lora_16bit", "lora_4bit", True), ("rslora_64", "lora_16bit", True), ("rslora_64", "lora_4bit", False),
    (HEAD_ONLY, MOST_COMMON, True), ("lora_4bit", MOST_COMMON, True), ("lora_16bit", MOST_COMMON, True),
    ("rslora_64", MOST_COMMON, True), (HEAD_ONLY, UNTRAINED, True), ("lora_4bit", UNTRAINED, True),
    ("rslora_64", UNTRAINED, True), (HEAD_ONLY, FIRST_LISTED, False), ("rslora_64", FIRST_LISTED, False),
)


# ---------------------------------------------------------------------------- the inputs


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def find_runs(folders):
    """Each of the full batch's runs, by name, in the one folder where it finished with status ok."""
    found = {}
    for name in [HEAD_ONLY] + [pb.run_name(m, s) for m in LORA_METHODS for s in pb.SEEDS]:
        places = [Path(f) / name for f in folders if (Path(f) / name / "finished.json").is_file()]
        if len(places) != 1:
            raise ValueError(f"{name}: finished in {len(places)} of the folders given, not in one")
        status = read_json(places[0] / "finished.json").get("status")
        if status != "ok":
            raise ValueError(f"{places[0]}: status {status!r}")
        found[name] = places[0]
    return found


def version_entries(path, sample):
    """One version's predictions, checked: exactly the sample's rows, each once, with their moves and
    gold answers, probabilities that add up to 1, and the likeliest move as the pick."""
    predictions = hs.read_jsonl(path)
    if sorted(p["key"] for p in predictions) != sorted(row["key"] for row in sample):
        raise ValueError(f"{path}: its {len(predictions)} decisions are not the {len(sample)} validation rows")
    for p in predictions:
        probs = p["probs"]
        if len(probs) != len(p["moves"]) or abs(sum(probs) - 1) > 1e-6 or probs[p["chosen_index"]] < max(probs):
            raise ValueError(f"{path}: {p['key']}: probabilities {probs} do not fit the pick {p['chosen_index']}")
    return hs.our_entries(predictions, sample)


# ---------------------------------------------------------------------------- scores


def kind_shares(entries):
    """By phase group and the solver's kind of move: decisions, and the mean count with the exact
    move and with the right kind. entries hold per-decision 'exact' and 'action' values."""
    out = {}
    for group in ("all",) + pb.PHASES:
        kinds = out[group] = {}
        for e in entries:
            if group in ("all", e["phase"]):
                block = kinds.setdefault(e["kind"], {"decisions": 0, "exact matches": 0, "right kind of move": 0})
                block["decisions"] += 1
                block["exact matches"] += e["exact"]
                block["right kind of move"] += e["action"]
        for block in kinds.values():
            block["exact match"] = block["exact matches"] / block["decisions"]
            block["action accuracy"] = block["right kind of move"] / block["decisions"]
    return out


def score_table(references, kinds):
    """name -> scores with ranges, and shares by the solver's kind of move."""
    out = {}
    for name, entries in references.items():
        out[name] = hs.score_means(entries)
        for block in out[name].values():
            del block["invalid replies"]  # score_means writes a fixed 0; hosted models report their own
        out[name]["by the solver's kind of move"] = kind_shares([dict(e, kind=kinds[e["key"]]) for e in entries])
    return out


def t_cdf(t, df, steps=2000):
    """Student's t distribution function for t >= 0, by Simpson's rule."""
    scale = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    width = t / steps
    total = sum((1 if i in (0, steps) else 4 if i % 2 else 2) * (1 + (i * width) ** 2 / df) ** (-(df + 1) / 2)
                for i in range(steps + 1))
    return 0.5 + scale * total * width / 3


def t_quantile(p, df):
    """The t value below which a share p (above 0.5) of Student's t distribution lies."""
    low, high = 0.0, 1.0
    while t_cdf(high, df) < p:
        low, high = high, high * 2
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (middle, high) if t_cdf(middle, df) < p else (low, middle)
    return (low + high) / 2


def training_luck_range(a, b, level=0.95):
    """A t-interval (Welch's) for the mean of a minus the mean of b, each version's score one sample.
    A single score has no training luck and adds no spread; None when neither side has any."""
    parts = [statistics.variance(x) / len(x) if len(x) > 1 else 0.0 for x in (a, b)]
    if sum(parts) == 0:
        return None
    df = sum(parts) ** 2 / sum(part ** 2 / (len(x) - 1) for part, x in zip(parts, (a, b)) if part)
    middle, half = statistics.fmean(a) - statistics.fmean(b), t_quantile(0.5 + level / 2, df) * math.sqrt(sum(parts))
    return [middle - half, middle + half]


def paired(first, second, scores_first=None, scores_second=None):
    """The first minus the second on the decisions both hold, with a bootstrap range per phase group;
    the versions' own exact-match scores, if given, add the range that counts training luck."""
    ref = {e["key"]: e for e in second}
    out = {}
    for group in ("all",) + pb.PHASES:
        pairs = [(e, ref[e["key"]]) for e in first if e["key"] in ref and group in ("all", e["phase"])]
        block = out[group] = {"decisions": len(pairs)}
        for name, field in (("exact match", "exact"), ("action accuracy", "action")):
            # rounded so that equal differences of thirds count as one level in the bootstrap
            values = [round(a[field] - b[field], 9) for a, b in pairs]
            block[name] = sum(values) / len(values) if values else None
            block[name + " range"] = hs.bootstrap_range(values)
        if pairs:
            block["exact match of each"] = [statistics.fmean(side) for side in zip(*((a["exact"], b["exact"]) for a, b in pairs))]
    if scores_first and scores_second:
        luck = training_luck_range(scores_first, scores_second)
        if luck:
            out["all"]["exact match range, training luck"] = luck
    return out


# ---------------------------------------------------------------------------- betting


def is_bet(move):
    """Whether a move is a bet or a raise, the two that put more chips in where Check is listed."""
    return pb.action_of(move) in ("bet", "raise")


def free_to_check(row):
    return any(pb.action_of(move) == "check" for move in row["moves"])


def pair_share(high, low):
    """The share of all pairs, one value from each list, where the first list's value is higher; a tie
    counts half."""
    values = sorted([(v, True) for v in high] + [(v, False) for v in low])
    ranks, i = 0.0, 0
    while i < len(values):
        j = i
        while j < len(values) and values[j][0] == values[i][0]:
            j += 1
        ranks += sum(is_high for _, is_high in values[i:j]) * (i + 1 + j) / 2
        i = j
    return (ranks - len(high) * (len(high) + 1) / 2) / (len(high) * len(low))


def bet_probability(entry):
    """The probability of betting, rounded so that equal ones compare as equal."""
    return round(sum(p for move, p in zip(entry["moves"], entry["probs"]) if is_bet(move)) / sum(entry["probs"]), 12)


def forced_to_bet(chosen, count):
    """What a version would score if it bet on its count most bet-like decisions and checked on the
    rest. chosen holds (probability of betting, whether the solver bets, entry). The probabilities
    tie often, so the figures are means over every way to break the ties at the cut."""
    groups = {}
    for p, bet, entry in chosen:
        groups.setdefault(p, []).append((bet, entry))
    left, matched, exact = count, 0.0, 0.0
    for p in sorted(groups, reverse=True):
        share = min(1.0, left / len(groups[p]))
        left -= share * len(groups[p])
        for bet, e in groups[p]:
            best = max((i for i, move in enumerate(e["moves"]) if is_bet(move)), key=e["probs"].__getitem__)
            matched += share * bet
            exact += share * (best == e["gold_index"]) + (1 - share) * (pb.action_of(e["moves"][e["gold_index"]]) == "check")
    return {"bets": count, "solver also bets": matched, "exact matches": exact}


def betting(entries, free, solver_bets):
    """One version on the decisions where Check is listed: the probability it gives betting (any
    listed bet or raise), its picks, and what forcing as many bets as the solver's would do."""
    chosen = [(bet_probability(e), e["key"] in solver_bets, e) for e in entries if e["key"] in free]
    bets, checks = [p for p, bet, _ in chosen if bet], [p for p, bet, _ in chosen if not bet]
    picks = [(bet, e) for _, bet, e in chosen if is_bet(e["moves"][e["chosen_index"]])]
    return {
        "decisions": len(chosen),
        "mean probability of betting": statistics.fmean(bets + checks),
        "mean probability of betting, where the solver bets": statistics.fmean(bets),
        "mean probability of betting, where the solver checks": statistics.fmean(checks),
        "highest probability of betting": max(bets + checks),
        "decisions with betting above one half": sum(p > 0.5 for p in bets + checks),
        "pairs ordered rightly": pair_share(bets, checks),
        "picks a bet": len(picks),
        "picks a bet where the solver bets": sum(bet for bet, _ in picks),
        "picks the solver's exact bet": sum(bet and e["chosen_index"] == e["gold_index"] for bet, e in picks),
        "exact matches": sum(e["chosen_index"] == e["gold_index"] for _, _, e in chosen),
        "forced to bet as often as the solver": forced_to_bet(chosen, len(bets)),
    }


def betting_choices(entries, free, solver_bets):
    """The picks alone, for a hosted model that gives no probabilities or a rule."""
    chosen = [e for e in entries if e["key"] in free]
    bets = [e for e in chosen if e["chosen_index"] is not None and is_bet(e["moves"][e["chosen_index"]])]
    return {"decisions": len(chosen), "picks a bet": len(bets),
            "picks a bet where the solver bets": sum(e["key"] in solver_bets for e in bets),
            "exact matches": sum(e["chosen_index"] == e["gold_index"] for e in chosen)}


def solver_betting(rows):
    """How often the solver bets or raises where Check is listed."""
    free = [row for row in rows if free_to_check(row)]
    bets = [row for row in free if is_bet(row["moves"][row["gold_index"]])]
    return {"decisions with Check listed": len(free), "solver bets or raises": len(bets), "share": len(bets) / len(free)}


# ---------------------------------------------------------------------------- training and cost


def training_loss(path):
    with open(path, encoding="utf-8", newline="") as handle:
        losses = [float(row["loss"]) for row in csv.DictReader(handle)]
    top = max(range(len(losses)), key=losses.__getitem__)
    return {"steps": len(losses), f"mean over the first {LAST_STEPS} steps": statistics.fmean(losses[:LAST_STEPS]),
            f"mean over the last {LAST_STEPS} steps": statistics.fmean(losses[-LAST_STEPS:]),
            "highest": losses[top], "step of the highest": top + 1}


def phase_cost(phase):
    return {"seconds": phase["seconds"], "card Wh": phase["card_wh, counter"], "compute units": phase["compute_units"]}


def run_cost(metrics):
    """One run's training (or recording) and scoring: time, card energy and compute units, the card's
    peak memory, and one decision's seconds, card joules and price."""
    phases, calls = metrics["phases"], metrics["calls by phase"]
    scoring = calls["scoring"]
    out = {"scoring": phase_cost(phases["scoring"]), "card peak bytes, every call": metrics["card peak bytes, every call"],
           "one decision": {"seconds": scoring["calls"]["seconds per play"],
                            "card joules": scoring["calls"]["card_j per play, counter"],
                            "usd per 1,000": scoring["cost and co2"]["usd per 1,000 decisions"]}}
    for name, phase in phases.items():
        if name == "recording" or name.startswith("training"):
            out["recording" if name == "recording" else "training"] = phase_cost(phase)
    return out


def method_costs(costs, rows_trained, rows_recorded):
    """Each method's mean cost of training one version. Head only trains on a laptop, so its Colab
    cost is the recording's, taken in proportion to the training rows among the rows recorded."""
    out = {}
    for method in METHODS:
        runs = [costs[HEAD_ONLY]] if method == HEAD_ONLY else [costs[pb.run_name(method, s)] for s in pb.SEEDS]
        part, share = ("recording", rows_trained / rows_recorded) if method == HEAD_ONLY else ("training", 1.0)
        out[method] = {
            "training one version, minutes on the card": share * statistics.fmean(r[part]["seconds"] for r in runs) / 60,
            "training one version, card Wh": share * statistics.fmean(r[part]["card Wh"] for r in runs),
            "training one version, compute units": share * statistics.fmean(r[part]["compute units"] for r in runs),
            "card peak GB, every call": max(r["card peak bytes, every call"] for r in runs) / 1e9,
            "one decision": {key: statistics.fmean(r["one decision"][key] for r in runs) for key in runs[0]["one decision"]}}
    for method in METHODS[1:]:
        for name in ("minutes on the card", "card Wh"):
            name = f"training one version, {name}"
            out[HEAD_ONLY][f"{name}, share of {method}"] = out[HEAD_ONLY][name] / out[method][name]
    return out


def reading_checks(metrics):
    """The run's own reading checks, which its notebook compared with these limits before scoring."""
    record = metrics["data"]
    checks = record.get("reading check, after training") or record["reading check"]["letter scores"]
    limits = checks["limits, logits"]
    out = {"largest letter score": checks["largest letter score, in the batch"]}
    for name in ("in a batch against alone", "kept positions against every position"):
        out[name] = {"difference": checks[name], "limit": limits[name], "within the limit": checks[name] <= limits[name]}
    return out


def units_summary(folders, billed):
    """The batch's compute units: the billed ones, and part 3's by its notebook's clock until billed."""
    part_3 = [m for m in (read_json(p) for p in (Path(f) / "batch_metrics.json" for f in folders) if p.is_file())
              if m.get("part") == 3]
    if len(part_3) != 1:
        raise ValueError(f"{len(part_3)} of the folders hold part 3's batch_metrics.json, not one")
    cost = part_3[0]["cost"]
    before = sum(units for name, units in billed.items() if name != PART_3)
    if abs(before - cost["compute units spent before this run"]) > 0.005:
        raise ValueError(f"the billed units before part 3 add up to {before:.2f}; its notebook counted "
                         f"{cost['compute units spent before this run']}")
    part = billed.get(PART_3, cost["compute_units_run"])
    return {"billed": billed, "billed before part 3's rerun": before, "part 3's rerun, by its notebook's clock":
            cost["compute_units_run"], "part 3's rerun counted from": "the balance" if PART_3 in billed else "the clock",
            "batch 5 in all": before + part, "cap": cost["cap"], "usd per unit": cost["usd_per_cu"],
            "units an hour": cost["cu_per_hour"]}


# ---------------------------------------------------------------------------- everything


def one_decision(versions, key):
    """One decision's moves, the solver's move and each version's probabilities, for a worked example."""
    picked = {name: next(e for e in entries if e["key"] == key) for name, entries in versions.items()}
    first = next(iter(picked.values()))
    return {"key": key, "moves": first["moves"], "solver's move": first["moves"][first["gold_index"]],
            "probabilities": {name: e["probs"] for name, e in picked.items()}}


def gather(rows, runs, fit_folder, hosted_calls, opus_calls, units, example=None):
    """Every number of the report. Returns the results and what the charts need."""
    sample = pb.chosen_rows(rows, "validation")
    kinds = {row["key"]: pb.action_of(row["moves"][row["gold_index"]]) for row in sample}
    fit = read_json(Path(fit_folder) / "comparison.json")
    layer = fit["head only, the layer the cross-check chose"]["layer"]
    paths = {HEAD_ONLY: Path(fit_folder) / "heads" / f"layer{layer:02d}_predictions.jsonl",
             UNTRAINED: runs[HEAD_ONLY] / "predictions_untrained.jsonl"}
    paths.update({name: path / "predictions.jsonl" for name, path in runs.items() if name != HEAD_ONLY})
    versions = {name: version_entries(path, sample) for name, path in paths.items()}
    rules = hs.rule_entries(rows, sample)
    by_method = {method: [versions[pb.run_name(method, s)] for s in pb.SEEDS] for method in LORA_METHODS}

    references = {name: hs.as_reference(entries) for name, entries in {**versions, **rules}.items()}
    references.update({method: hs.mean_entries(entries) for method, entries in by_method.items()})
    hosted = {model: hs.hosted_entries([r for r in hosted_calls if r["model"] == model], sample) for model in (GEMMA, QWEN)}
    hosted[OPUS] = hs.hosted_entries([r for r in opus_calls if r["model"] == OPUS], sample)
    for model in (GEMMA, QWEN):
        if len(hosted[model]) != len(sample):
            raise ValueError(f"{model} answered {len(hosted[model])} of the {len(sample)} validation decisions")
    hosted_references = {model: hs.as_reference(entries) for model, entries in hosted.items()}

    scores = score_table({**references, **hosted_references}, kinds)
    own = {name: [scores[name]["all"]["exact match"]] for name in (HEAD_ONLY, UNTRAINED, *rules)}
    own.update({m: [scores[pb.run_name(m, s)]["all"]["exact match"] for s in pb.SEEDS] for m in LORA_METHODS})

    differences = [{"first": a, "second": b, "fixed in the plan": planned,
                    **paired(references[a], references[b], own[a], own[b])} for a, b, planned in DIFFERENCES]
    against_hosted = [{"first": method, "second": model, "fixed in the plan": False,
                       **paired(references[method], hosted_references[model])}
                      for method in METHODS for model in (GEMMA, QWEN, OPUS)]

    free = {row["key"] for row in sample if free_to_check(row)}
    solver_bets = {key for key in free if kinds[key] in ("bet", "raise")}
    opus_free = free & {e["key"] for e in hosted[OPUS]}
    on_opus = {name: betting_choices(entries, opus_free, solver_bets)
               for name, entries in {OPUS: hosted[OPUS], **versions}.items()}
    rule_picks = {rule: {e["key"]: e["chosen_index"] for e in entries} for rule, entries in rules.items()}
    metrics = {name: read_json(path / "metrics.json") for name, path in runs.items()}
    costs = {name: run_cost(m) for name, m in metrics.items()}
    trained = len(pb.chosen_rows(rows, "train"))

    results = {
        "validation decisions": {"all": len(sample), **Counter(row["phase"] for row in sample)},
        "training decisions": trained,
        "ranges": {
            "bootstrap": f"95% range from {hs.BOOTSTRAP_SAMPLES:,} bootstrap samples (seed {hs.DRAW_SEED}); each redraws the "
                         "decisions with replacement and holds the three trained versions fixed",
            "training luck": "Welch's 95% t-interval; each trained version's exact match is one sample"},
        "scores": scores,
        "spread over the seeds, exact match": {
            m: {"lowest": min(own[m]), "highest": max(own[m]), "standard deviation": statistics.stdev(own[m])} for m in LORA_METHODS},
        "differences": differences,
        "differences from the hosted models, on the decisions both answered": against_hosted,
        "decisions with the same pick as each heuristic rule": {
            rule: {name: sum(e["chosen_index"] == picks[e["key"]] for e in entries) for name, entries in versions.items()}
            for rule, picks in rule_picks.items()},
        "head only, every layer": [{key: head[key] for key in ("layer", "strength", "cross-check loss", "exact match", "action accuracy")}
                                   for head in sorted(fit["heads"], key=lambda head: head["layer"])],
        "head only, chosen": {**{key: fit["head only, the layer the cross-check chose"][key] for key in ("layer", "strength", "weights")},
                              "warnings": fit["warnings"], "fitting, laptop": fit["fitting"],
                              "seconds, scoring every validation row on the laptop": next(
                                  head.get("wall seconds, scoring the validation rows") for head in fit["heads"] if head["layer"] == layer)},
        "betting where Check is listed": {
            "solver, training": solver_betting(pb.chosen_rows(rows, "train")), "solver, validation": solver_betting(sample),
            "versions": {name: betting(entries, free, solver_bets) for name, entries in versions.items()},
            "on Opus's decisions": {"decisions": len(opus_free), "solver bets or raises": len(opus_free & solver_bets),
                                    "always checking, exact matches": sum(kinds[key] == "check" for key in opus_free), "picks": on_opus}},
        "training loss": {name: training_loss(path / "train_log.csv") for name, path in runs.items() if name != HEAD_ONLY},
        "cost per method": method_costs(costs, trained, trained + len(sample)),
        "cost per run": costs,
        "reading checks": {name: reading_checks(m) for name, m in metrics.items()},
        "compute units": units,
        "run folders": {name: path.parent.name for name, path in runs.items()},
        "worked example": one_decision(versions, example or sample[0]["key"]),
        "predictions, SHA-256": {name: rm.sha256_file(path) for name, path in paths.items()},
    }
    probabilities = {name: ([bet_probability(e) for e in versions[name] if e["key"] in solver_bets],
                            [bet_probability(e) for e in versions[name] if e["key"] in free - solver_bets])
                     for name in (pb.run_name("lora_4bit", s) for s in pb.SEEDS)}
    return results, probabilities


# ---------------------------------------------------------------------------- the charts

BLUE, ORANGE, GRAY, INK, SOFT_INK, GRID = "#257de0", "#f47230", "#8a8a8a", "#191919", "#666666", "#e4e4e4"
LABEL_BOX = {"facecolor": "white", "edgecolor": "none", "pad": 1.5}  # keeps the grid out of the text
CHART_ROWS = (
    ("lora_4bit", "4-bit LoRA", BLUE), ("lora_16bit", "16-bit LoRA", BLUE), (HEAD_ONLY, "Head only", BLUE),
    ("rslora_64", "rsLoRA, rank 64", BLUE), (GEMMA, "Gemma 4 26B A4B, hosted", ORANGE),
    (QWEN, "Qwen3.5 397B A17B, hosted", ORANGE), (FIRST_LISTED, "First listed move", GRAY),
    (MOST_COMMON, "Most-common-move rule", GRAY), (UNTRAINED, "Our model, untrained", GRAY),
)


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": SOFT_INK, "xtick.color": SOFT_INK,
                         "ytick.color": INK, "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def plot_scores(results, path):
    """Exact match on the 3,300 validation decisions: a dot and a 95% range per way of choosing, best
    first within our methods, and a hollow dot per trained version."""
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(8.2, 4.9))
    for y, (name, _, colour) in enumerate(CHART_ROWS):
        block = results["scores"][name]["all"]
        low, high = (100 * v for v in block["exact match range"])
        ax.plot([low, high], [y, y], color=colour, linewidth=2, solid_capstyle="round", zorder=2)
        for seed in pb.SEEDS if name in LORA_METHODS else ():
            version = 100 * results["scores"][pb.run_name(name, seed)]["all"]["exact match"]
            ax.plot(version, y + 0.27, "o", markersize=5, markerfacecolor="white", markeredgecolor=colour, zorder=3)
        ax.plot(100 * block["exact match"], y, "o", markersize=9, color=colour, markeredgecolor="white", markeredgewidth=1.5, zorder=4)
        ax.annotate(f"{100 * block['exact match']:.1f}%", (high, y), xytext=(8, 0), textcoords="offset points", va="center", bbox=LABEL_BOX)
    ax.set_yticks(range(len(CHART_ROWS)), [label for _, label, _ in CHART_ROWS])
    ax.invert_yaxis()
    ax.set_xlim(20, 80)
    ax.set_xticks(range(20, 81, 10), [f"{x}%" for x in range(20, 81, 10)])
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Exact match on the 3,300 validation decisions (the axis starts at 20%)")
    marks = [plt.Line2D([], [], color=c, marker="o", markersize=8, linewidth=2, markeredgecolor="white", label=t)
             for c, t in ((BLUE, "Trained in batch 5"), (ORANGE, "Hosted, not trained here"), (GRAY, "Not trained"))]
    marks.append(plt.Line2D([], [], color=BLUE, marker="o", markersize=5, linewidth=0, markerfacecolor="white", label="One seed"))
    ax.legend(handles=marks, frameon=False, ncols=4, loc="lower left", bbox_to_anchor=(-0.32, 1.0), fontsize=9, handletextpad=0.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_betting(probabilities, path):
    """How much probability each 4-bit version gives betting, where the solver bets and where it checks."""
    plt = _pyplot()
    fig, axes = plt.subplots(1, len(probabilities), figsize=(9.2, 3.5), sharex=True, sharey=True)
    edges = [0.05 * i for i in range(17)]
    for ax, (name, (bets, checks)) in zip(axes, probabilities.items()):
        for values, colour, label in ((checks, ORANGE, "Solver checks"), (bets, BLUE, "Solver bets or raises")):
            shares = [100 * sum(low <= v < high for v in values) / len(values) for low, high in zip(edges, edges[1:])]
            ax.stairs(shares, edges, color=colour, linewidth=2, label=f"{label} ({len(values)} decisions)")
        ax.axvline(0.5, color=SOFT_INK, linewidth=1, linestyle=(0, (3, 3)))
        ax.set_title(f"Trained with seed {name[-4:]}", fontsize=10, loc="left", color=INK)
        ax.set_xticks([0, 0.25, 0.5, 0.75], ["0%", "25%", "50%", "75%"])
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelcolor=SOFT_INK)
    axes[0].set_ylabel("Share of each group's decisions, %")
    axes[1].set_xlabel("Probability that the 4-bit LoRA version gives to betting")
    axes[-1].annotate("Above 50%,\nbetting is likelier\nthan checking", (0.5, 0.97), xycoords=("data", "axes fraction"),
                      xytext=(5, 0), textcoords="offset points", va="top", fontsize=8, color=SOFT_INK, bbox=LABEL_BOX)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncols=2, loc="upper center", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------- the command


def billed_units(texts):
    out = {}
    for text in texts:
        name, _, units = text.rpartition("=")
        if not name or name in out:
            raise ValueError(f"--billed {text!r}: expected a new name=units")
        out[name] = float(units)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", nargs="+", required=True, help="the run folders of parts 1 to 3 from Google Drive")
    ap.add_argument("--fit", required=True, help="the --out folder of fit_poker_heads.py")
    ap.add_argument("--rows", required=True, help="batch 5's rows file")
    ap.add_argument("--hosted-calls", required=True, help="the calls of Gemma and Qwen on all 3,300 decisions")
    ap.add_argument("--opus-calls", nargs="+", required=True, help="Claude Opus 5.5's calls")
    ap.add_argument("--billed", action="append", default=[], metavar="NAME=UNITS",
                    help=f"compute units billed for one run, from the balances; '{PART_3}=...' replaces the clock's figure")
    ap.add_argument("--example", help="the key of the validation decision to show in full; the first one if not given")
    ap.add_argument("--results", required=True, help="the results JSON to write")
    ap.add_argument("--scores-chart", required=True, help="the chart of exact match to write, a PNG")
    ap.add_argument("--betting-chart", required=True, help="the chart of the probability given to betting to write, a PNG")
    args = ap.parse_args(argv)
    try:
        rows = pb.read_rows(args.rows)
        pb.check_rows(rows, pb.PART_SIZES)
        if args.example and args.example not in {row["key"] for row in pb.chosen_rows(rows, "validation")}:
            raise ValueError(f"--example {args.example}: no validation decision has this key")
        rows_sha256 = rm.sha256_file(args.rows)
        fit_rows = read_json(Path(args.fit) / "comparison.json")["rows file SHA-256"]
        if fit_rows != rows_sha256:
            raise ValueError(f"the fit read the rows file {fit_rows}, not {rows_sha256}")
        results, probabilities = gather(rows, find_runs(args.runs), args.fit, hs.read_calls(args.hosted_calls),
                                        [r for path in args.opus_calls for r in hs.read_calls(path)],
                                        units_summary(args.runs, billed_units(args.billed)), args.example)
    except (ValueError, KeyError, OSError) as error:
        ap.error(f"{type(error).__name__}: {error}")
    results = {"rows file, SHA-256": rows_sha256, **results,
               "hosted calls, SHA-256": {Path(p).parent.name: rm.sha256_file(p) for p in [args.hosted_calls, *args.opus_calls]}}
    rm.write_json(args.results, results)
    plot_scores(results, args.scores_chart)
    plot_betting(probabilities, args.betting_chart)
    for name in (*METHODS, UNTRAINED, MOST_COMMON, FIRST_LISTED):
        block = results["scores"][name]["all"]
        print(f"{name}: exact match {100 * block['exact match']:.2f}% ({100 * block['exact match range'][0]:.2f} to "
              f"{100 * block['exact match range'][1]:.2f})")
    print(f"compute units: {results['compute units']['batch 5 in all']:.2f} of {results['compute units']['cap']:g}")
    failed = [name for name, checks in results["reading checks"].items()
              if not all(c["within the limit"] for c in checks.values() if isinstance(c, dict))]
    if failed:
        print(f"READING CHECKS OVER THEIR LIMIT: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
